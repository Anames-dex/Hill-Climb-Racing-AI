use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::Path;

pub const STATE_DIM: usize = 21;
pub const HIDDEN_DIM: usize = 32;
pub const ACTION_DIM: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Coast = 0,
    GasTap = 1,
    GasHold = 2,
    BrakeTap = 3,
    BrakeHold = 4,
}

impl Action {
    pub fn from_index(idx: usize) -> Self {
        match idx {
            1 => Action::GasTap,
            2 => Action::GasHold,
            3 => Action::BrakeTap,
            4 => Action::BrakeHold,
            _ => Action::Coast,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Action::Coast => "COAST",
            Action::GasTap => "GAS_T",
            Action::GasHold => "GAS_H",
            Action::BrakeTap => "BRK_T",
            Action::BrakeHold => "BRK_H",
        }
    }

    pub fn is_gas(self) -> bool {
        matches!(self, Action::GasTap | Action::GasHold)
    }

    pub fn is_brake(self) -> bool {
        matches!(self, Action::BrakeTap | Action::BrakeHold)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Mlp {
    w1: Vec<f32>, // [HIDDEN_DIM * STATE_DIM]
    b1: Vec<f32>, // [HIDDEN_DIM]
    w2: Vec<f32>, // [HIDDEN_DIM * HIDDEN_DIM]
    b2: Vec<f32>, // [HIDDEN_DIM]
    w3: Vec<f32>, // [ACTION_DIM * HIDDEN_DIM]
    b3: Vec<f32>, // [ACTION_DIM]
}

impl Mlp {
    fn random() -> Self {
        let mut rng = rand::thread_rng();
        let s1 = (2.0 / STATE_DIM as f32).sqrt();
        let s2 = (2.0 / HIDDEN_DIM as f32).sqrt();
        let mut init = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| rng.gen_range(-scale..scale)).collect()
        };
        Self {
            w1: init(HIDDEN_DIM * STATE_DIM, s1),
            b1: vec![0.0; HIDDEN_DIM],
            w2: init(HIDDEN_DIM * HIDDEN_DIM, s2),
            b2: vec![0.0; HIDDEN_DIM],
            w3: init(ACTION_DIM * HIDDEN_DIM, s2 * 0.5),
            // Small optimistic prior on GAS (tap & hold) so early exploration drives forward.
            b3: vec![0.0, 0.08, 0.12, 0.0, 0.0],
        }
    }

    fn forward_with_cache(&self, x: &[f32; STATE_DIM]) -> ([f32; HIDDEN_DIM], [f32; HIDDEN_DIM], [f32; ACTION_DIM]) {
        let mut h1 = [0.0f32; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            let mut sum = self.b1[i];
            let row = i * STATE_DIM;
            for j in 0..STATE_DIM {
                sum += self.w1[row + j] * x[j];
            }
            h1[i] = sum.max(0.0);
        }
        let mut h2 = [0.0f32; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            let mut sum = self.b2[i];
            let row = i * HIDDEN_DIM;
            for j in 0..HIDDEN_DIM {
                sum += self.w2[row + j] * h1[j];
            }
            h2[i] = sum.max(0.0);
        }
        let mut out = [0.0f32; ACTION_DIM];
        for i in 0..ACTION_DIM {
            let mut sum = self.b3[i];
            let row = i * HIDDEN_DIM;
            for j in 0..HIDDEN_DIM {
                sum += self.w3[row + j] * h2[j];
            }
            out[i] = sum;
        }
        (h1, h2, out)
    }

    fn predict(&self, x: &[f32; STATE_DIM]) -> [f32; ACTION_DIM] {
        self.forward_with_cache(x).2
    }

    fn soft_update_from(&mut self, other: &Mlp, tau: f32) {
        let inv = 1.0 - tau;
        let blend = |dst: &mut [f32], src: &[f32]| {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = inv * *d + tau * *s;
            }
        };
        blend(&mut self.w1, &other.w1);
        blend(&mut self.b1, &other.b1);
        blend(&mut self.w2, &other.w2);
        blend(&mut self.b2, &other.b2);
        blend(&mut self.w3, &other.w3);
        blend(&mut self.b3, &other.b3);
    }

    fn accumulate_grad(
        &self,
        x: &[f32; STATE_DIM],
        action: usize,
        target: f32,
        gw1: &mut [f32],
        gb1: &mut [f32],
        gw2: &mut [f32],
        gb2: &mut [f32],
        gw3: &mut [f32],
        gb3: &mut [f32],
    ) -> f32 {
        let (h1, h2, q) = self.forward_with_cache(x);
        // Smooth Huber-style clipped error.
        let raw_err = q[action] - target;
        let err = raw_err.clamp(-2.0, 2.0);
        let loss = if raw_err.abs() <= 1.0 {
            0.5 * raw_err * raw_err
        } else {
            raw_err.abs() - 0.5
        };

        let mut d_h2 = [0.0f32; HIDDEN_DIM];
        let row3 = action * HIDDEN_DIM;
        for j in 0..HIDDEN_DIM {
            d_h2[j] = err * self.w3[row3 + j] * if h2[j] > 0.0 { 1.0 } else { 0.0 };
            gw3[row3 + j] += err * h2[j];
        }
        gb3[action] += err;

        let mut d_h1 = [0.0f32; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            let g2 = d_h2[i];
            if g2 == 0.0 {
                continue;
            }
            let row2 = i * HIDDEN_DIM;
            for j in 0..HIDDEN_DIM {
                d_h1[j] += g2 * self.w2[row2 + j];
                gw2[row2 + j] += g2 * h1[j];
            }
            gb2[i] += g2;
        }
        for j in 0..HIDDEN_DIM {
            if h1[j] <= 0.0 {
                d_h1[j] = 0.0;
            }
        }

        for i in 0..HIDDEN_DIM {
            let g1 = d_h1[i];
            if g1 == 0.0 {
                continue;
            }
            let row1 = i * STATE_DIM;
            for j in 0..STATE_DIM {
                gw1[row1 + j] += g1 * x[j];
            }
            gb1[i] += g1;
        }

        loss
    }
}

struct AdamMoments {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamMoments {
    fn zeros(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn apply(&mut self, param: &mut [f32], grad: &[f32], lr: f32, t: u32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let b1_corr = 1.0 - B1.powi(t as i32);
        let b2_corr = 1.0 - B2.powi(t as i32);
        for i in 0..param.len() {
            let g = grad[i];
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g;
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            param[i] -= lr * m_hat / (v_hat.sqrt() + EPS);
        }
    }
}

struct AdamState {
    w1: AdamMoments,
    b1: AdamMoments,
    w2: AdamMoments,
    b2: AdamMoments,
    w3: AdamMoments,
    b3: AdamMoments,
    t: u32,
}

impl AdamState {
    fn new() -> Self {
        Self {
            w1: AdamMoments::zeros(HIDDEN_DIM * STATE_DIM),
            b1: AdamMoments::zeros(HIDDEN_DIM),
            w2: AdamMoments::zeros(HIDDEN_DIM * HIDDEN_DIM),
            b2: AdamMoments::zeros(HIDDEN_DIM),
            w3: AdamMoments::zeros(ACTION_DIM * HIDDEN_DIM),
            b3: AdamMoments::zeros(ACTION_DIM),
            t: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Transition {
    pub state: [f32; STATE_DIM],
    pub action: usize,
    pub reward: f32,
    pub next_state: [f32; STATE_DIM],
    pub done: bool,
}

#[derive(Serialize, Deserialize)]
struct SavedWeights {
    episodes_done: usize,
    epsilon: f32,
    policy: Mlp,
    #[serde(default)]
    replay_tail: Vec<Transition>,
}

/// Pure Rust Deep Q-Network with Adam optimizer, Huber loss, replay buffer, and soft target updates.
pub struct DqnAgent {
    policy: Mlp,
    target: Mlp,
    adam: AdamState,
    replay: VecDeque<Transition>,
    max_replay: usize,
    pub lr: f32,
    pub gamma: f32,
    pub epsilon: f32,
    pub episodes_done: usize,
}

impl DqnAgent {
    pub fn new(epsilon: f32, lr: f32, gamma: f32) -> Self {
        let policy = Mlp::random();
        let target = policy.clone();
        Self {
            policy,
            target,
            adam: AdamState::new(),
            replay: VecDeque::with_capacity(4096),
            max_replay: 4096,
            lr,
            gamma,
            epsilon,
            episodes_done: 0,
        }
    }

    pub fn load_or_new(path: &Path, epsilon: f32, lr: f32, gamma: f32) -> Self {
        if path.exists() {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(saved) = serde_json::from_str::<SavedWeights>(&raw) {
                    if saved.policy.w1.len() == HIDDEN_DIM * STATE_DIM
                        && saved.policy.w2.len() == HIDDEN_DIM * HIDDEN_DIM
                        && saved.policy.w3.len() == ACTION_DIM * HIDDEN_DIM
                    {
                        let target = saved.policy.clone();
                        let mut replay = VecDeque::with_capacity(4096);
                        for t in saved.replay_tail {
                            replay.push_back(t);
                        }
                        return Self {
                            policy: saved.policy,
                            target,
                            adam: AdamState::new(),
                            replay,
                            max_replay: 4096,
                            lr,
                            gamma,
                            epsilon: saved.epsilon,
                            episodes_done: saved.episodes_done,
                        };
                    }
                }
            }
        }
        Self::new(epsilon, lr, gamma)
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        // Persist up to the latest 512 transitions so restarts avoid cold-start replay amnesia.
        let skip = self.replay.len().saturating_sub(512);
        let replay_tail: Vec<Transition> = self.replay.iter().skip(skip).copied().collect();
        let payload = SavedWeights {
            episodes_done: self.episodes_done,
            epsilon: self.epsilon,
            policy: self.policy.clone(),
            replay_tail,
        };
        let json = serde_json::to_string(&payload)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(path, json)
    }

    pub fn select_action(&self, state: &[f32; STATE_DIM]) -> Action {
        let mut rng = rand::thread_rng();
        if rng.gen::<f32>() < self.epsilon {
            return Action::from_index(rng.gen_range(0..ACTION_DIM));
        }
        let q = self.policy.predict(state);
        let mut best_idx = 0;
        let mut best_val = q[0];
        for (i, &v) in q.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        Action::from_index(best_idx)
    }

    pub fn push(&mut self, t: Transition) {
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
        let mut gw1 = vec![0.0f32; HIDDEN_DIM * STATE_DIM];
        let mut gb1 = vec![0.0f32; HIDDEN_DIM];
        let mut gw2 = vec![0.0f32; HIDDEN_DIM * HIDDEN_DIM];
        let mut gb2 = vec![0.0f32; HIDDEN_DIM];
        let mut gw3 = vec![0.0f32; ACTION_DIM * HIDDEN_DIM];
        let mut gb3 = vec![0.0f32; ACTION_DIM];
        let mut total_loss = 0.0;

        for _ in 0..batch_size {
            let t = self.replay[rng.gen_range(0..len)];
            let next_max = if t.done {
                0.0
            } else {
                let qn = self.target.predict(&t.next_state);
                qn[0].max(qn[1]).max(qn[2])
            };
            let target = t.reward + self.gamma * next_max;
            total_loss += self.policy.accumulate_grad(
                &t.state,
                t.action,
                target,
                &mut gw1,
                &mut gb1,
                &mut gw2,
                &mut gb2,
                &mut gw3,
                &mut gb3,
            );
        }

        let inv_bs = 1.0 / batch_size as f32;
        for g in gw1.iter_mut().chain(gb1.iter_mut()).chain(gw2.iter_mut()).chain(gb2.iter_mut()).chain(gw3.iter_mut()).chain(gb3.iter_mut()) {
            *g *= inv_bs;
        }
        self.adam.t += 1;
        let t = self.adam.t;
        self.adam.w1.apply(&mut self.policy.w1, &gw1, self.lr, t);
        self.adam.b1.apply(&mut self.policy.b1, &gb1, self.lr, t);
        self.adam.w2.apply(&mut self.policy.w2, &gw2, self.lr, t);
        self.adam.b2.apply(&mut self.policy.b2, &gb2, self.lr, t);
        self.adam.w3.apply(&mut self.policy.w3, &gw3, self.lr, t);
        self.adam.b3.apply(&mut self.policy.b3, &gb3, self.lr, t);

        // Soft Polyak target update for smooth Q-value targets.
        self.target.soft_update_from(&self.policy, 0.05);
        total_loss * inv_bs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dqn_learns_gas_for_positive_reward_state() {
        let mut agent = DqnAgent::new(0.0, 0.02, 0.9);
        let s = [
            0.8, 0.3, 0.0, 1.0, 0.0,
            0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6,
            0.0, 0.0, 1.0,
            0.4, 0.1, 0.7, 0.5, 0.2,
        ];
        for _ in 0..32 {
            agent.push(Transition {
                state: s,
                action: Action::GasHold as usize,
                reward: 1.0,
                next_state: s,
                done: true,
            });
            agent.push(Transition {
                state: s,
                action: Action::BrakeHold as usize,
                reward: -1.0,
                next_state: s,
                done: true,
            });
        }
        for _ in 0..60 {
            agent.train_batch(16);
        }
        assert_eq!(agent.select_action(&s), Action::GasHold);
    }

    #[test]
    fn dqn_saves_and_reloads_weights() {
        let path = std::env::temp_dir().join("hcr_dqn_test_weights.json");
        let mut a = DqnAgent::new(0.42, 0.005, 0.95);
        a.episodes_done = 7;
        a.save(&path).unwrap();
        let b = DqnAgent::load_or_new(&path, 1.0, 0.005, 0.95);
        let _ = fs::remove_file(&path);
        assert_eq!(b.episodes_done, 7);
        assert!((b.epsilon - 0.42).abs() < 1e-5);
    }
}
