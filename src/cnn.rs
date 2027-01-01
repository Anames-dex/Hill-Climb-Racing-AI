use crate::dqn::Action;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::Path;

pub const IMG_W: usize = 64;
pub const IMG_H: usize = 36;
pub const IMG_LEN: usize = IMG_W * IMG_H;
pub const FRAME_STACK: usize = 2; // [prev_frame, curr_frame] -> gives CNN velocity & spin direction
pub const HUD_DIM: usize = 6; // [fuel, prev_gas, prev_brake, progress, air_height, motion]

// Conv1: 64x36x2 -> 31x17x8 (k=3, s=2)
const C1_OUT: usize = 8;
const C1_W: usize = (IMG_W - 3) / 2 + 1; // 31
const C1_H: usize = (IMG_H - 3) / 2 + 1; // 17
const C1_LEN: usize = C1_W * C1_H * C1_OUT;

// Conv2: 31x17x8 -> 15x8x16 (k=3, s=2)
const C2_OUT: usize = 16;
const C2_W: usize = (C1_W - 3) / 2 + 1; // 15
const C2_H: usize = (C1_H - 3) / 2 + 1; // 8
const C2_LEN: usize = C2_W * C2_H * C2_OUT;

// AvgPool2x2: 15x8x16 -> 7x4x16 = 448 + 6 HUD = 454
const P_W: usize = C2_W / 2; // 7
const P_H: usize = C2_H / 2; // 4
const FLAT_DIM: usize = P_W * P_H * C2_OUT + HUD_DIM; // 454

const FC1_DIM: usize = 32;
const OUT_DIM: usize = 5;

#[derive(Debug, Clone)]
pub struct CnnObs {
    /// Two stacked 64x36 grayscale play-area frames [prev, curr] in [0.0, 1.0].
    pub img: Vec<f32>,
    /// Compact HUD scalars: [fuel, prev_gas, prev_brake, progress, air_height, motion].
    pub hud: [f32; HUD_DIM],
}

impl CnnObs {
    pub fn from_stacked(prev: &[f32; IMG_LEN], curr: &[f32; IMG_LEN], hud: [f32; HUD_DIM]) -> Self {
        let mut img = Vec::with_capacity(FRAME_STACK * IMG_LEN);
        img.extend_from_slice(prev);
        img.extend_from_slice(curr);
        Self { img, hud }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CnnNet {
    c1_w: Vec<f32>, // [C1_OUT * FRAME_STACK * 3 * 3] = 144
    c1_b: Vec<f32>, // [C1_OUT] = 8
    c2_w: Vec<f32>, // [C2_OUT * C1_OUT * 3 * 3] = 1152
    c2_b: Vec<f32>, // [C2_OUT] = 16
    fc1_w: Vec<f32>, // [FC1_DIM * FLAT_DIM] = 14528
    fc1_b: Vec<f32>, // [FC1_DIM] = 32
    fc2_w: Vec<f32>, // [OUT_DIM * FC1_DIM] = 96
    fc2_b: Vec<f32>, // [OUT_DIM] = 3
}

struct CnnCache {
    c1: Vec<f32>,
    c2: Vec<f32>,
    flat: Vec<f32>,
    h1: [f32; FC1_DIM],
    q: [f32; OUT_DIM],
}

impl CnnNet {
    fn random() -> Self {
        let mut rng = rand::thread_rng();
        let mut init = |n: usize, fan_in: usize, mult: f32| -> Vec<f32> {
            let s = (2.0 / fan_in as f32).sqrt() * mult;
            (0..n).map(|_| rng.gen_range(-s..s)).collect()
        };
        Self {
            c1_w: init(C1_OUT * FRAME_STACK * 9, FRAME_STACK * 9, 1.0),
            c1_b: vec![0.0; C1_OUT],
            c2_w: init(C2_OUT * C1_OUT * 9, C1_OUT * 9, 1.0),
            c2_b: vec![0.0; C2_OUT],
            fc1_w: init(FC1_DIM * FLAT_DIM, FLAT_DIM, 1.0),
            fc1_b: vec![0.0; FC1_DIM],
            fc2_w: init(OUT_DIM * FC1_DIM, FC1_DIM, 0.5),
            // Slight optimistic prior on GAS (tap & hold) so early exploration moves forward.
            fc2_b: vec![0.0, 0.08, 0.12, 0.0, 0.0],
        }
    }

    fn forward_cache(&self, obs: &CnnObs) -> CnnCache {
        let mut c1 = vec![0.0f32; C1_LEN];
        for oc in 0..C1_OUT {
            let b = self.c1_b[oc];
            let oc_w = oc * FRAME_STACK * 9;
            for oy in 0..C1_H {
                let iy0 = oy * 2;
                for ox in 0..C1_W {
                    let ix0 = ox * 2;
                    let mut sum = b;
                    for ic in 0..FRAME_STACK {
                        let ic_base = ic * IMG_LEN;
                        let w_ic = oc_w + ic * 9;
                        for ky in 0..3 {
                            let row = ic_base + (iy0 + ky) * IMG_W + ix0;
                            let kw = w_ic + ky * 3;
                            sum += obs.img[row] * self.c1_w[kw]
                                + obs.img[row + 1] * self.c1_w[kw + 1]
                                + obs.img[row + 2] * self.c1_w[kw + 2];
                        }
                    }
                    c1[(oc * C1_H + oy) * C1_W + ox] = sum.max(0.0);
                }
            }
        }

        let mut c2 = vec![0.0f32; C2_LEN];
        for oc in 0..C2_OUT {
            let b = self.c2_b[oc];
            let oc_w = oc * C1_OUT * 9;
            for oy in 0..C2_H {
                let iy0 = oy * 2;
                for ox in 0..C2_W {
                    let ix0 = ox * 2;
                    let mut sum = b;
                    for ic in 0..C1_OUT {
                        let ic_base = ic * C1_H * C1_W;
                        let w_ic = oc_w + ic * 9;
                        for ky in 0..3 {
                            let row = ic_base + (iy0 + ky) * C1_W + ix0;
                            let kw = w_ic + ky * 3;
                            sum += c1[row] * self.c2_w[kw]
                                + c1[row + 1] * self.c2_w[kw + 1]
                                + c1[row + 2] * self.c2_w[kw + 2];
                        }
                    }
                    c2[(oc * C2_H + oy) * C2_W + ox] = sum.max(0.0);
                }
            }
        }

        // AvgPool 2x2 -> flatten + append HUD scalars.
        let mut flat = vec![0.0f32; FLAT_DIM];
        let mut f_idx = 0;
        for oc in 0..C2_OUT {
            let base = oc * C2_H * C2_W;
            for py in 0..P_H {
                let y0 = py * 2;
                for px in 0..P_W {
                    let x0 = px * 2;
                    let v = 0.25
                        * (c2[base + y0 * C2_W + x0]
                            + c2[base + y0 * C2_W + x0 + 1]
                            + c2[base + (y0 + 1) * C2_W + x0]
                            + c2[base + (y0 + 1) * C2_W + x0 + 1]);
                    flat[f_idx] = v;
                    f_idx += 1;
                }
            }
        }
        flat[FLAT_DIM - HUD_DIM..].copy_from_slice(&obs.hud);

        let mut h1 = [0.0f32; FC1_DIM];
        for i in 0..FC1_DIM {
            let mut sum = self.fc1_b[i];
            let row = i * FLAT_DIM;
            for j in 0..FLAT_DIM {
                sum += self.fc1_w[row + j] * flat[j];
            }
            h1[i] = sum.max(0.0);
        }

        let mut q = [0.0f32; OUT_DIM];
        for i in 0..OUT_DIM {
            let mut sum = self.fc2_b[i];
            let row = i * FC1_DIM;
            for j in 0..FC1_DIM {
                sum += self.fc2_w[row + j] * h1[j];
            }
            q[i] = sum;
        }

        CnnCache { c1, c2, flat, h1, q }
    }

    fn predict(&self, obs: &CnnObs) -> [f32; OUT_DIM] {
        self.forward_cache(obs).q
    }

    fn soft_update_from(&mut self, other: &CnnNet, tau: f32) {
        let inv = 1.0 - tau;
        let blend = |dst: &mut [f32], src: &[f32]| {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = inv * *d + tau * *s;
            }
        };
        blend(&mut self.c1_w, &other.c1_w);
        blend(&mut self.c1_b, &other.c1_b);
        blend(&mut self.c2_w, &other.c2_w);
        blend(&mut self.c2_b, &other.c2_b);
        blend(&mut self.fc1_w, &other.fc1_w);
        blend(&mut self.fc1_b, &other.fc1_b);
        blend(&mut self.fc2_w, &other.fc2_w);
        blend(&mut self.fc2_b, &other.fc2_b);
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_grad(
        &self,
        obs: &CnnObs,
        action: usize,
        target: f32,
        g: &mut CnnNet,
    ) -> f32 {
        let cache = self.forward_cache(obs);
        let raw_err = cache.q[action] - target;
        let err = raw_err.clamp(-2.0, 2.0);
        let loss = if raw_err.abs() <= 1.0 {
            0.5 * raw_err * raw_err
        } else {
            raw_err.abs() - 0.5
        };

        // Backprop FC2
        let mut d_h1 = [0.0f32; FC1_DIM];
        let row2 = action * FC1_DIM;
        for j in 0..FC1_DIM {
            g.fc2_w[row2 + j] += err * cache.h1[j];
            if cache.h1[j] > 0.0 {
                d_h1[j] = err * self.fc2_w[row2 + j];
            }
        }
        g.fc2_b[action] += err;

        // Backprop FC1
        let mut d_flat = vec![0.0f32; FLAT_DIM];
        for i in 0..FC1_DIM {
            let gh = d_h1[i];
            if gh == 0.0 {
                continue;
            }
            let row1 = i * FLAT_DIM;
            for j in 0..FLAT_DIM {
                g.fc1_w[row1 + j] += gh * cache.flat[j];
                d_flat[j] += gh * self.fc1_w[row1 + j];
            }
            g.fc1_b[i] += gh;
        }

        // Backprop AvgPool 2x2 -> d_c2
        let mut d_c2 = vec![0.0f32; C2_LEN];
        let mut f_idx = 0;
        for oc in 0..C2_OUT {
            let base = oc * C2_H * C2_W;
            for py in 0..P_H {
                let y0 = py * 2;
                for px in 0..P_W {
                    let x0 = px * 2;
                    let gv = d_flat[f_idx] * 0.25;
                    f_idx += 1;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let idx = base + (y0 + dy) * C2_W + (x0 + dx);
                            if cache.c2[idx] > 0.0 {
                                d_c2[idx] += gv;
                            }
                        }
                    }
                }
            }
        }

        // Backprop Conv2 -> d_c1
        let mut d_c1 = vec![0.0f32; C1_LEN];
        for oc in 0..C2_OUT {
            let oc_w = oc * C1_OUT * 9;
            for oy in 0..C2_H {
                let iy0 = oy * 2;
                for ox in 0..C2_W {
                    let ix0 = ox * 2;
                    let go = d_c2[(oc * C2_H + oy) * C2_W + ox];
                    if go == 0.0 {
                        continue;
                    }
                    g.c2_b[oc] += go;
                    for ic in 0..C1_OUT {
                        let ic_base = ic * C1_H * C1_W;
                        let w_ic = oc_w + ic * 9;
                        for ky in 0..3 {
                            let row = ic_base + (iy0 + ky) * C1_W + ix0;
                            let kw = w_ic + ky * 3;
                            for kx in 0..3 {
                                let ci = row + kx;
                                g.c2_w[kw + kx] += go * cache.c1[ci];
                                if cache.c1[ci] > 0.0 {
                                    d_c1[ci] += go * self.c2_w[kw + kx];
                                }
                            }
                        }
                    }
                }
            }
        }

        // Backprop Conv1 (stacked frames)
        for oc in 0..C1_OUT {
            let oc_w = oc * FRAME_STACK * 9;
            for oy in 0..C1_H {
                let iy0 = oy * 2;
                for ox in 0..C1_W {
                    let ix0 = ox * 2;
                    let go = d_c1[(oc * C1_H + oy) * C1_W + ox];
                    if go == 0.0 {
                        continue;
                    }
                    g.c1_b[oc] += go;
                    for ic in 0..FRAME_STACK {
                        let ic_base = ic * IMG_LEN;
                        let w_ic = oc_w + ic * 9;
                        for ky in 0..3 {
                            let row = ic_base + (iy0 + ky) * IMG_W + ix0;
                            let kw = w_ic + ky * 3;
                            for kx in 0..3 {
                                g.c1_w[kw + kx] += go * obs.img[row + kx];
                            }
                        }
                    }
                }
            }
        }

        loss
    }

    fn zeros_like(&self) -> Self {
        Self {
            c1_w: vec![0.0; self.c1_w.len()],
            c1_b: vec![0.0; self.c1_b.len()],
            c2_w: vec![0.0; self.c2_w.len()],
            c2_b: vec![0.0; self.c2_b.len()],
            fc1_w: vec![0.0; self.fc1_w.len()],
            fc1_b: vec![0.0; self.fc1_b.len()],
            fc2_w: vec![0.0; self.fc2_w.len()],
            fc2_b: vec![0.0; self.fc2_b.len()],
        }
    }

    fn scale(&mut self, s: f32) {
        for v in self
            .c1_w
            .iter_mut()
            .chain(self.c1_b.iter_mut())
            .chain(self.c2_w.iter_mut())
            .chain(self.c2_b.iter_mut())
            .chain(self.fc1_w.iter_mut())
            .chain(self.fc1_b.iter_mut())
            .chain(self.fc2_w.iter_mut())
            .chain(self.fc2_b.iter_mut())
        {
            *v *= s;
        }
    }
}

struct AdamMoments {
    m: CnnNet,
    v: CnnNet,
    t: u32,
}

impl AdamMoments {
    fn new(template: &CnnNet) -> Self {
        Self {
            m: template.zeros_like(),
            v: template.zeros_like(),
            t: 0,
        }
    }

    fn step_slice(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, b1c: f32, b2c: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        for i in 0..p.len() {
            let gi = g[i];
            m[i] = B1 * m[i] + (1.0 - B1) * gi;
            v[i] = B2 * v[i] + (1.0 - B2) * gi * gi;
            p[i] -= lr * (m[i] / b1c) / ((v[i] / b2c).sqrt() + EPS);
        }
    }

    fn apply(&mut self, p: &mut CnnNet, g: &CnnNet, lr: f32) {
        self.t += 1;
        let b1c = 1.0 - 0.9f32.powi(self.t as i32);
        let b2c = 1.0 - 0.999f32.powi(self.t as i32);
        Self::step_slice(&mut p.c1_w, &g.c1_w, &mut self.m.c1_w, &mut self.v.c1_w, lr, b1c, b2c);
        Self::step_slice(&mut p.c1_b, &g.c1_b, &mut self.m.c1_b, &mut self.v.c1_b, lr, b1c, b2c);
        Self::step_slice(&mut p.c2_w, &g.c2_w, &mut self.m.c2_w, &mut self.v.c2_w, lr, b1c, b2c);
        Self::step_slice(&mut p.c2_b, &g.c2_b, &mut self.m.c2_b, &mut self.v.c2_b, lr, b1c, b2c);
        Self::step_slice(&mut p.fc1_w, &g.fc1_w, &mut self.m.fc1_w, &mut self.v.fc1_w, lr, b1c, b2c);
        Self::step_slice(&mut p.fc1_b, &g.fc1_b, &mut self.m.fc1_b, &mut self.v.fc1_b, lr, b1c, b2c);
        Self::step_slice(&mut p.fc2_w, &g.fc2_w, &mut self.m.fc2_w, &mut self.v.fc2_w, lr, b1c, b2c);
        Self::step_slice(&mut p.fc2_b, &g.fc2_b, &mut self.m.fc2_b, &mut self.v.fc2_b, lr, b1c, b2c);
    }
}

#[derive(Debug, Clone)]
pub struct CnnTransition {
    pub state: CnnObs,
    pub action: usize,
    pub reward: f32,
    pub next_state: CnnObs,
    pub done: bool,
}

#[derive(Serialize, Deserialize)]
struct SavedCnn {
    episodes_done: usize,
    epsilon: f32,
    policy: CnnNet,
}

/// CPU-only, single-thread tiny CNN Q-agent designed to run with zero GPU impact alongside games.
pub struct CnnAgent {
    policy: CnnNet,
    target: CnnNet,
    adam: AdamMoments,
    replay: VecDeque<CnnTransition>,
    max_replay: usize,
    pub lr: f32,
    pub gamma: f32,
    pub epsilon: f32,
    pub episodes_done: usize,
}

impl CnnAgent {
    pub fn new(epsilon: f32, lr: f32, gamma: f32) -> Self {
        let policy = CnnNet::random();
        let target = policy.clone();
        let adam = AdamMoments::new(&policy);
        Self {
            policy,
            target,
            adam,
            replay: VecDeque::with_capacity(2048),
            max_replay: 2048, // ~20 MB RAM total for 64x36 float frames.
            lr,
            gamma,
            epsilon,
            episodes_done: 0,
        }
    }

    pub fn load_or_new(path: &Path, epsilon: f32, lr: f32, gamma: f32) -> Self {
        if path.exists() {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(saved) = serde_json::from_str::<SavedCnn>(&raw) {
                    if saved.policy.fc1_w.len() == FC1_DIM * FLAT_DIM
                        && saved.policy.fc2_w.len() == OUT_DIM * FC1_DIM
                        && saved.policy.c1_w.len() == C1_OUT * FRAME_STACK * 9
                        && saved.policy.c2_w.len() == C2_OUT * C1_OUT * 9
                    {
                        let target = saved.policy.clone();
                        let adam = AdamMoments::new(&saved.policy);
                        let mut agent = Self {
                            policy: saved.policy,
                            target,
                            adam,
                            replay: VecDeque::with_capacity(2048),
                            max_replay: 2048,
                            lr,
                            gamma,
                            epsilon: saved.epsilon,
                            episodes_done: saved.episodes_done,
                        };
                        let replay_path = path.with_extension("replay.bin");
                        let _ = agent.load_replay_bin(&replay_path);
                        return agent;
                    }
                }
            }
        }
        Self::new(epsilon, lr, gamma)
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let payload = SavedCnn {
            episodes_done: self.episodes_done,
            epsilon: self.epsilon,
            policy: self.policy.clone(),
        };
        let json = serde_json::to_string(&payload)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(path, json)?;
        // Also persist latest 1024 transitions in compact binary u8 format (~9.5 MB).
        let replay_path = path.with_extension("replay.bin");
        let _ = self.save_replay_bin(&replay_path, 1024);
        Ok(())
    }

    pub fn load_replay_bin(&mut self, path: &Path) -> usize {
        let Ok(bytes) = fs::read(path) else { return 0 };
        let img_bytes = FRAME_STACK * IMG_LEN;
        // Record layout: state(img_bytes u8) + hud(6 f32) + action(1 u8) + reward(1 f32)
        //              + next_state(img_bytes u8) + next_hud(6 f32) + done(1 u8)
        let rec_len = img_bytes + HUD_DIM * 4 + 1 + 4 + img_bytes + HUD_DIM * 4 + 1;
        if bytes.len() < 4 || (bytes.len() - 4) % rec_len != 0 {
            return 0;
        }
        let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        if 4 + count * rec_len != bytes.len() {
            return 0;
        }
        let mut off = 4usize;
        let read_f32 = |buf: &[u8], o: &mut usize| -> f32 {
            let v = f32::from_le_bytes([buf[*o], buf[*o + 1], buf[*o + 2], buf[*o + 3]]);
            *o += 4;
            v
        };
        let read_obs = |buf: &[u8], o: &mut usize| -> CnnObs {
            let img: Vec<f32> = buf[*o..*o + img_bytes]
                .iter()
                .map(|&b| b as f32 / 255.0)
                .collect();
            *o += img_bytes;
            let mut hud = [0.0f32; HUD_DIM];
            for slot in hud.iter_mut() {
                *slot = read_f32(buf, o);
            }
            CnnObs { img, hud }
        };
        self.replay.clear();
        for _ in 0..count {
            let state = read_obs(&bytes, &mut off);
            let action = bytes[off] as usize;
            off += 1;
            let reward = read_f32(&bytes, &mut off);
            let next_state = read_obs(&bytes, &mut off);
            let done = bytes[off] != 0;
            off += 1;
            self.push(CnnTransition {
                state,
                action,
                reward,
                next_state,
                done,
            });
        }
        count
    }

    pub fn save_replay_bin(&self, path: &Path, max_items: usize) -> std::io::Result<()> {
        let skip = self.replay.len().saturating_sub(max_items);
        let items: Vec<&CnnTransition> = self.replay.iter().skip(skip).collect();
        let img_bytes = FRAME_STACK * IMG_LEN;
        let rec_len = img_bytes + HUD_DIM * 4 + 1 + 4 + img_bytes + HUD_DIM * 4 + 1;
        let mut buf = Vec::with_capacity(4 + items.len() * rec_len);
        buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
        let write_obs = |dst: &mut Vec<u8>, obs: &CnnObs| {
            for &v in &obs.img {
                dst.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            for &h in &obs.hud {
                dst.extend_from_slice(&h.to_le_bytes());
            }
        };
        for t in items {
            write_obs(&mut buf, &t.state);
            buf.push(t.action as u8);
            buf.extend_from_slice(&t.reward.to_le_bytes());
            write_obs(&mut buf, &t.next_state);
            buf.push(if t.done { 1 } else { 0 });
        }
        fs::write(path, buf)
    }

    pub fn replay_len(&self) -> usize {
        self.replay.len()
    }

    pub fn select_action(&self, obs: &CnnObs) -> Action {
        let mut rng = rand::thread_rng();
        if rng.gen::<f32>() < self.epsilon {
            return Action::from_index(rng.gen_range(0..OUT_DIM));
        }
        let q = self.policy.predict(obs);
        let mut best = 0;
        for i in 1..OUT_DIM {
            if q[i] > q[best] {
                best = i;
            }
        }
        Action::from_index(best)
    }

    pub fn push(&mut self, t: CnnTransition) {
        if self.replay.len() >= self.max_replay {
            self.replay.pop_front();
        }
        self.replay.push_back(t);
    }

    pub fn train_batch(&mut self, batch_size: usize) -> f32 {
        if self.replay.len() < batch_size {
            return 0.0;
        }
        let mut rng = rand::thread_rng();
        let len = self.replay.len();
        let mut grads = self.policy.zeros_like();
        let mut total_loss = 0.0;
        for _ in 0..batch_size {
            let t = &self.replay[rng.gen_range(0..len)];
            let next_max = if t.done {
                0.0
            } else {
                let qn = self.target.predict(&t.next_state);
                qn[0].max(qn[1]).max(qn[2])
            };
            let target = t.reward + self.gamma * next_max;
            total_loss += self.policy.accumulate_grad(&t.state, t.action, target, &mut grads);
        }
        let inv = 1.0 / batch_size as f32;
        grads.scale(inv);
        self.adam.apply(&mut self.policy, &grads, self.lr);
        self.target.soft_update_from(&self.policy, 0.05);
        total_loss * inv
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn param_count() -> usize {
        C1_OUT * FRAME_STACK * 9 + C1_OUT + C2_OUT * C1_OUT * 9 + C2_OUT + FC1_DIM * FLAT_DIM + FC1_DIM + OUT_DIM * FC1_DIM + OUT_DIM
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cnn_learns_positive_reward_action_and_persists() {
        let mut agent = CnnAgent::new(0.0, 0.008, 0.9);
        let prev = [0.1f32; IMG_LEN];
        let mut curr = [0.2f32; IMG_LEN];
        for x in 10..40 {
            curr[20 * IMG_W + x] = 0.9;
        }
        let obs = CnnObs::from_stacked(&prev, &curr, [0.8, 1.0, 0.0, 0.1, 0.0, 0.3]);
        for _ in 0..16 {
            agent.push(CnnTransition {
                state: obs.clone(),
                action: Action::GasHold as usize,
                reward: 1.0,
                next_state: obs.clone(),
                done: true,
            });
            agent.push(CnnTransition {
                state: obs.clone(),
                action: Action::BrakeHold as usize,
                reward: -1.0,
                next_state: obs.clone(),
                done: true,
            });
        }
        for _ in 0..25 {
            agent.train_batch(8);
        }
        assert_eq!(agent.select_action(&obs), Action::GasHold);

        let path = std::env::temp_dir().join("hcr_cnn_test_weights.json");
        agent.episodes_done = 3;
        agent.save(&path).unwrap();
        let loaded = CnnAgent::load_or_new(&path, 1.0, 0.008, 0.9);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(path.with_extension("replay.bin"));
        assert_eq!(loaded.episodes_done, 3);
        assert_eq!(loaded.replay_len(), 32);
        assert_eq!(CnnAgent::param_count(), 16_045);
    }
}
