use crate::config::BridgeConfig;
use image::RgbImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameScreen {
    Racing,
    GameOver,
    PopupAdOffer,
    Menu,
    Unknown,
}

impl GameScreen {
    pub fn name(self) -> &'static str {
        match self {
            GameScreen::Racing => "RACING",
            GameScreen::GameOver => "GAME_OVER",
            GameScreen::PopupAdOffer => "POPUP_AD_OFFER",
            GameScreen::Menu => "MENU",
            GameScreen::Unknown => "UNKNOWN",
        }
    }
}

/// Compact observation extracted from a single Android frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameFeatures {
    pub screen: GameScreen,
    /// Estimated fuel fraction in [0.0, 1.0].
    pub fuel_ratio: f32,
    /// Mean luminance delta vs. the previous frame (proxy for forward motion/activity).
    pub motion_score: f32,
    /// Brightness ratio in the configured game-over ROI (debug metric).
    #[allow(dead_code)]
    pub banner_bright_ratio: f32,
    /// Normalized vertical position (0=top, 1=bottom) of the sky->ground edge at 8 x-slices.
    pub terrain_y: [f32; 8],
    /// Estimated height above the ground slice under the car (0 = grounded, >0.05 = airborne).
    pub air_height: f32,
    /// Estimated car pitch angle in radians [-PI, PI] (for wheelie/flip detection).
    pub car_pitch: f32,
    /// True if a vehicle silhouette/chassis was confidently detected in the frame.
    pub car_detected: bool,
    /// Normalized RPM dial needle reading [0.0, 1.0].
    pub rpm_norm: f32,
    /// Normalized Boost dial needle reading [0.0, 1.0].
    pub boost_norm: f32,
    /// Normalized position of nearest golden coin cluster ahead of the car (1.0, 1.0 if none).
    pub coin_ahead_x: f32,
    pub coin_ahead_y: f32,
    /// Approximate progress across the top-center stage/checkpoint bar [0.0, 1.0].
    pub checkpoint_progress: f32,
    /// Downsampled grayscale frame for next-step motion comparison.
    pub signature: [f32; 64],
}

impl FrameFeatures {
    /// Builds the 21-dimensional state vector fed into the DQN.
    pub fn to_state_vec(&self, prev_action: usize) -> [f32; 21] {
        let mut s = [0.0f32; 21];
        s[0] = self.fuel_ratio;
        s[1] = (self.motion_score * 10.0).clamp(0.0, 1.0);
        if prev_action < 3 {
            s[2 + prev_action] = 1.0;
        }
        s[5..13].copy_from_slice(&self.terrain_y);
        s[13] = (self.air_height * 4.0).clamp(0.0, 1.0);
        s[14] = self.car_pitch.sin();
        s[15] = self.car_pitch.cos();
        s[16] = self.rpm_norm;
        s[17] = self.boost_norm;
        s[18] = self.coin_ahead_x;
        s[19] = self.coin_ahead_y;
        s[20] = self.checkpoint_progress;
        s
    }
}

/// Estimates a dial needle reading in [0.0, 1.0] from white needle pixels around a gauge center.
/// Sweeps clockwise from 140 deg (bottom-left/idle) through 270 deg (top) to 400 deg (redline).
fn read_dial_needle(frame: &RgbImage, cx_n: f32, cy_n: f32) -> f32 {
    let (w, h) = frame.dimensions();
    let cx = cx_n * w as f32;
    let cy = cy_n * h as f32;
    // Tight inner sweep around gauge center (excludes the outer white dial ring and tick marks).
    let r_min = 0.018 * h as f32;
    let r_max = 0.068 * h as f32;
    let mut best_angle = 0.0f32;
    let mut best_hits = 0u32;

    // Sample 45 candidate angles across the gauge sweep (135 deg -> 405 deg in screen coords where +Y is down).
    for step in 0..45u32 {
        let deg = 135.0 + (step as f32) * (270.0 / 44.0);
        let rad = deg.to_radians();
        let mut hits = 0u32;
        for rs in 0..10u32 {
            let r = r_min + (rs as f32 / 9.0) * (r_max - r_min);
            let x = (cx + r * rad.cos()).round() as i32;
            let y = (cy + r * rad.sin()).round() as i32;
            if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                let p = frame.get_pixel(x as u32, y as u32);
                if p[0] > 225 && p[1] > 225 && p[2] > 225 {
                    hits += 1;
                }
            }
        }
        if hits > best_hits {
            best_hits = hits;
            best_angle = step as f32 / 44.0;
        }
    }
    if best_hits >= 3 {
        best_angle.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Extracts a compact 64x36 grayscale play-area patch (y=0.14..0.78) for the CPU-only CNN.
pub fn extract_cnn_patch(frame: &RgbImage) -> [f32; 64 * 36] {
    let (w, h) = frame.dimensions();
    let mut out = [0.0f32; 64 * 36];
    let y0 = 0.14f32;
    let y_span = 0.64f32;
    for gy in 0..36u32 {
        let ny = y0 + ((gy as f32 + 0.5) / 36.0) * y_span;
        let sy = (ny * (h.saturating_sub(1) as f32)).round() as u32;
        for gx in 0..64u32 {
            let nx = (gx as f32 + 0.5) / 64.0;
            let sx = (nx * (w.saturating_sub(1) as f32)).round() as u32;
            let p = frame.get_pixel(sx, sy);
            out[(gy * 64 + gx) as usize] =
                (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0;
        }
    }
    out
}

/// Computes normalized mean absolute pixel difference inside a rectangular ROI (0.0..=1.0).
#[cfg_attr(not(test), allow(dead_code))]
pub fn roi_pixel_diff(a: &RgbImage, b: &RgbImage, roi: crate::config::NormRect) -> f32 {
    let (w, h) = a.dimensions();
    if b.dimensions() != (w, h) {
        return 0.0;
    }
    let (x0, y0, x1, y1) = roi.to_px(w, h);
    let mut sum = 0u64;
    let mut count = 0u64;
    for y in (y0..y1).step_by(2) {
        for x in (x0..x1).step_by(2) {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            sum += (pa[0] as i32 - pb[0] as i32).unsigned_abs() as u64
                + (pa[1] as i32 - pb[1] as i32).unsigned_abs() as u64
                + (pa[2] as i32 - pb[2] as i32).unsigned_abs() as u64;
            count += 3;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum as f32) / (count as f32 * 255.0)
    }
}

pub fn decode_png_rgb(png_bytes: &[u8]) -> Result<RgbImage, String> {
    let img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
        .map_err(|e| format!("PNG decode failed: {e}"))?;
    Ok(img.to_rgb8())
}

fn px_rgb(frame: &RgbImage, nx: f32, ny: f32) -> (u8, u8, u8) {
    let (w, h) = frame.dimensions();
    let x = (nx.clamp(0.0, 1.0) * (w.saturating_sub(1) as f32)).round() as u32;
    let y = (ny.clamp(0.0, 1.0) * (h.saturating_sub(1) as f32)).round() as u32;
    let p = frame.get_pixel(x, y);
    (p[0], p[1], p[2])
}

fn luminance(rgb: (u8, u8, u8)) -> f32 {
    0.299 * rgb.0 as f32 + 0.587 * rgb.1 as f32 + 0.114 * rgb.2 as f32
}

/// Classifies the current HCR1 screen (Racing vs GameOver vs Menu).
pub fn classify_screen(frame: &RgbImage, cfg: &BridgeConfig) -> GameScreen {
    // 1. In-race: BOTH medium-gray brushed metal GAS and BRAKE pedals at bottom corners.
    // Reject pure white (max_c >= 225) so Play Store / web ad pages never fool this check.
    let is_gray_pedal = |c: (u8, u8, u8)| {
        let max_c = c.0.max(c.1).max(c.2) as i32;
        let min_c = c.0.min(c.1).min(c.2) as i32;
        (110..225).contains(&max_c) && (max_c - min_c) < 35
    };
    let gas_is_gray = is_gray_pedal(px_rgb(frame, cfg.gas_pedal.x, cfg.gas_pedal.y));
    let brake_is_gray = is_gray_pedal(px_rgb(frame, cfg.brake_pedal.x, cfg.brake_pedal.y));
    let is_bright_sky = |c: (u8, u8, u8)| c.2 > 180 && c.1 > 160;
    let sky_r = px_rgb(frame, 0.80, 0.12);
    let sky_m = px_rgb(frame, 0.55, 0.18);

    let is_green_btn = |c: (u8, u8, u8)| {
        c.1 as i32 > 70 && (c.1 as i32 - c.0 as i32) > 20 && (c.1 as i32 - c.2 as i32) > 25
    };
    let start_samples = [
        px_rgb(frame, 0.722, 0.675),
        px_rgb(frame, 0.722, 0.710),
        px_rgb(frame, 0.832, 0.675),
        px_rgb(frame, 0.832, 0.710),
        px_rgb(frame, 0.778, 0.618),
    ];
    let start_is_green = start_samples.into_iter().filter(|&c| is_green_btn(c)).count() >= 2;

    if (gas_is_gray && brake_is_gray)
        || ((is_bright_sky(sky_r) || is_bright_sky(sky_m)) && (gas_is_gray || brake_is_gray))
    {
        return GameScreen::Racing;
    }

    // 2. Centered blue popup / ad-offer modal (e.g. "BONUS REWARD! watch a short video").
    // Check blue card chrome + white 'X' close button BEFORE GameOver so we never tap Get Reward!
    let blue_samples = [
        px_rgb(frame, 0.35, 0.16),
        px_rgb(frame, 0.60, 0.16),
        px_rgb(frame, 0.35, 0.68),
        px_rgb(frame, 0.60, 0.68),
    ];
    let is_modal_blue = |c: (u8, u8, u8)| c.2 as i32 > 110 && (c.2 as i32 - c.0 as i32) > 55;
    let blue_hits = blue_samples.into_iter().filter(|&c| is_modal_blue(c)).count();
    let close_x = px_rgb(frame, 0.663, 0.153);
    let close_is_white = close_x.0 > 200 && close_x.1 > 200 && close_x.2 > 200;
    if blue_hits >= 3 || (blue_hits >= 2 && close_is_white) {
        return GameScreen::PopupAdOffer;
    }

    // 2b. "EXIT?" confirmation dialog (white 'X' at top-right of centered slate box).
    let exit_x = px_rgb(frame, 0.695, 0.088);
    let exit_is_white = exit_x.0 > 200 && exit_x.1 > 200 && exit_x.2 > 200;
    let exit_border_l = px_rgb(frame, 0.273, 0.45);
    let exit_border_r = px_rgb(frame, 0.725, 0.45);
    let is_slate_border = |c: (u8, u8, u8)| c.2 as i32 > 120 && c.2 as i32 >= c.0 as i32 && (c.2 as i32 - c.0 as i32) < 60;
    if exit_is_white && is_slate_border(exit_border_l) && is_slate_border(exit_border_r) {
        return GameScreen::PopupAdOffer;
    }

    // 2c. Centered event/promo modal (e.g. "FINGERSPORTS", "I WANNA BE YOUR SANTA!")
    // Check BEFORE Menu so green START button peeking behind the modal never fools us.
    let promo_x = px_rgb(frame, 0.737, 0.125);
    let promo_is_white = promo_x.0 > 200 && promo_x.1 > 200 && promo_x.2 > 200;
    let promo_border_l = px_rgb(frame, 0.226, 0.45);
    let promo_border_r = px_rgb(frame, 0.773, 0.45);
    if promo_is_white && (is_slate_border(promo_border_l) || is_slate_border(promo_border_r)) {
        return GameScreen::PopupAdOffer;
    }

    // 3. Garage / main menu: green START button (works on Vehicle, Tune, Stage tabs).
    if start_is_green {
        return GameScreen::Menu;
    }

    // 4. Game Over (OUT OF FUEL / DRIVER DOWN): dimmed dark top-right + white polaroid border.
    let polaroid_top = px_rgb(frame, 0.25, 0.06);
    let polaroid_bot = px_rgb(frame, 0.25, 0.61);
    let polaroid_left = px_rgb(frame, 0.15, 0.35);
    let is_white = |c: (u8, u8, u8)| c.0 > 215 && c.1 > 215 && c.2 > 215;
    let white_hits = [polaroid_top, polaroid_bot, polaroid_left]
        .into_iter()
        .filter(|&c| is_white(c))
        .count();

    if !is_bright_sky(sky_r) && white_hits >= 2 {
        return GameScreen::GameOver;
    }

    if is_bright_sky(sky_r) {
        GameScreen::Racing
    } else {
        GameScreen::Unknown
    }
}

pub fn extract_features(
    frame: &RgbImage,
    cfg: &BridgeConfig,
    prev_signature: Option<&[f32; 64]>,
) -> FrameFeatures {
    let (w, h) = frame.dimensions();
    let screen = classify_screen(frame, cfg);

    // 1. Fuel bar midline scan: crisp 0.0..=1.0 estimate inside fuel_bar_roi.
    let (fx0, fy0, fx1, fy1) = cfg.fuel_bar_roi.to_px(w, h);
    let mid_y = (fy0 + fy1) / 2;
    let cols = fx1.saturating_sub(fx0);
    let mut filled_cols = 0u32;
    if cols > 0 && mid_y < h {
        for x in fx0..fx1 {
            let p = frame.get_pixel(x, mid_y);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            // Green, yellow, or red fuel fill (excludes dark/gray empty track and white border).
            let is_fuel = (g > 110 && g - b > 40) || (r > 150 && r - b > 60 && r - g > 10);
            if is_fuel {
                filled_cols += 1;
            }
        }
    }
    let fuel_ratio = if cols > 0 && screen == GameScreen::Racing {
        (filled_cols as f32 / cols as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 2. General sky-to-ground terrain edge across 8 horizontal slices.
    // Compares pixels against the sampled sky color so it works on Desert, Moon, Mars, etc.
    let sky_ref = {
        let s1 = px_rgb(frame, 0.45, 0.14);
        let s2 = px_rgb(frame, 0.72, 0.14);
        (
            (s1.0 as i32 + s2.0 as i32) / 2,
            (s1.1 as i32 + s2.1 as i32) / 2,
            (s1.2 as i32 + s2.2 as i32) / 2,
        )
    };
    let color_dist_sky = |r: i32, g: i32, b: i32| -> i32 {
        (r - sky_ref.0).abs() + (g - sky_ref.1).abs() + (b - sky_ref.2).abs()
    };

    let mut terrain_y = [0.60f32; 8];
    let y_start = (h as f32 * 0.22) as u32;
    let y_end = (h as f32 * 0.85) as u32;
    for (i, slot) in terrain_y.iter_mut().enumerate() {
        let nx = 0.12 + (i as f32) * (0.76 / 7.0);
        let x = (nx * (w.saturating_sub(1) as f32)).round() as u32;
        let mut found_y = 0.60f32;
        let mut streak = 0u32;
        for y in (y_start..y_end).step_by(2) {
            let p = frame.get_pixel(x, y);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let is_car_red = r > 155 && (r - g) > 70 && (r - b) > 70;
            if is_car_red {
                streak = 0;
                continue;
            }
            let is_grass = g > 115 && g - b > 45 && g >= r;
            let is_non_sky = color_dist_sky(r, g, b) > 95;
            if is_grass || is_non_sky {
                streak += 1;
                if streak >= 3 {
                    found_y = y as f32 / h as f32;
                    break;
                }
            } else {
                streak = 0;
            }
        }
        *slot = found_y;
    }

    // 2b. Car chassis centroid + principal pitch angle inside the left-center play region.
    // Targets strong red/warm chassis pixels first (Hill Climber / Jeep & many vehicles).
    let cx0 = (w as f32 * 0.08) as u32;
    let cx1 = (w as f32 * 0.45) as u32;
    let cy0 = (h as f32 * 0.18) as u32;
    let cy1 = (h as f32 * 0.72) as u32;
    let mut n = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut syy = 0.0f64;
    let mut sxy = 0.0f64;
    for y in (cy0..cy1).step_by(3) {
        for x in (cx0..cx1).step_by(3) {
            let p = frame.get_pixel(x, y);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let is_car_red = r > 155 && (r - g) > 70 && (r - b) > 70;
            if is_car_red {
                let fx = x as f64 / w as f64;
                let fy = y as f64 / h as f64;
                n += 1.0;
                sx += fx;
                sy += fy;
                sxx += fx * fx;
                syy += fy * fy;
                sxy += fx * fy;
            }
        }
    }
    let (car_detected, car_pitch, air_height) = if n >= 20.0 {
        let mx = sx / n;
        let my = sy / n;
        let var_x = (sxx / n) - mx * mx;
        let var_y = (syy / n) - my * my;
        let cov_xy = (sxy / n) - mx * my;
        let pitch = 0.5 * (2.0 * cov_xy).atan2(var_x - var_y) as f32;
        // Ground height right below the car (roughly slice index 1..2).
        let ground_y = terrain_y[1].min(terrain_y[2]);
        let air = (ground_y - my as f32 - 0.06).max(0.0);
        (true, pitch, air)
    } else {
        // Vehicle-agnostic fallback for non-red cars (blue, yellow, dark, new Android vehicles):
        // find non-sky pixels hovering above the detected ground line in the car region.
        let mut fn_ = 0.0f64;
        let mut fsx = 0.0f64;
        let mut fsy = 0.0f64;
        let mut fsxx = 0.0f64;
        let mut fsyy = 0.0f64;
        let mut fsxy = 0.0f64;
        let g_limit = (terrain_y[1].min(terrain_y[2]) * h as f32) as u32;
        let fy_end = g_limit.min(cy1).max(cy0);
        for y in (cy0..fy_end).step_by(3) {
            for x in (cx0..cx1).step_by(3) {
                let p = frame.get_pixel(x, y);
                if color_dist_sky(p[0] as i32, p[1] as i32, p[2] as i32) > 105 {
                    let fx = x as f64 / w as f64;
                    let fy = y as f64 / h as f64;
                    fn_ += 1.0;
                    fsx += fx;
                    fsy += fy;
                    fsxx += fx * fx;
                    fsyy += fy * fy;
                    fsxy += fx * fy;
                }
            }
        }
        if fn_ >= 25.0 {
            let mx = fsx / fn_;
            let my = fsy / fn_;
            let var_x = (fsxx / fn_) - mx * mx;
            let var_y = (fsyy / fn_) - my * my;
            let cov_xy = (fsxy / fn_) - mx * my;
            let pitch = 0.5 * (2.0 * cov_xy).atan2(var_x - var_y) as f32;
            let ground_y = terrain_y[1].min(terrain_y[2]);
            let air = (ground_y - my as f32 - 0.06).max(0.0);
            (true, pitch, air)
        } else {
            (false, 0.0, 0.0)
        }
    };

    // 2c. RPM & Boost dial needle angles (gives momentum / throttle / acceleration state).
    let (rpm_norm, boost_norm) = if screen == GameScreen::Racing {
        (
            read_dial_needle(frame, 0.402, 0.878),
            read_dial_needle(frame, 0.600, 0.878),
        )
    } else {
        (0.0, 0.0)
    };

    // 2d. Nearest bright golden coin cluster ahead of the car.
    let mut coin_ahead_x = 1.0f32;
    let mut coin_ahead_y = 0.5f32;
    if screen == GameScreen::Racing {
        let gx0 = (w as f32 * 0.25) as u32;
        let gx1 = (w as f32 * 0.90) as u32;
        let gy0 = (h as f32 * 0.20) as u32;
        let gy1 = (h as f32 * 0.78) as u32;
        'coin_scan: for x in (gx0..gx1).step_by(6) {
            for y in (gy0..gy1).step_by(6) {
                let p = frame.get_pixel(x, y);
                let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
                if r > 220 && g > 175 && b < 90 && (r - b) > 140 {
                    coin_ahead_x = x as f32 / w as f32;
                    coin_ahead_y = y as f32 / h as f32;
                    break 'coin_scan;
                }
            }
        }
    }

    // 2e. Top-center stage/checkpoint progress marker.
    let mut checkpoint_progress = 0.0f32;
    if screen == GameScreen::Racing {
        let px0 = (w as f32 * 0.265) as u32;
        let px1 = (w as f32 * 0.735) as u32;
        let py = (h as f32 * 0.038) as u32;
        let mut best_x = None;
        for x in (px0..px1).step_by(2) {
            let p = frame.get_pixel(x, py);
            if p[0] > 215 && p[1] > 215 && p[2] > 215 {
                best_x = Some(x);
                break;
            }
        }
        if let Some(bx) = best_x {
            let span = px1.saturating_sub(px0).max(1) as f32;
            checkpoint_progress = ((bx - px0) as f32 / span).clamp(0.0, 1.0);
        }
    }

    // 3. Banner ROI brightness heuristic (useful for debugging / tuning).
    let (bx0, by0, bx1, by1) = cfg.game_over_roi.to_px(w, h);
    let mut bright = 0u64;
    let mut total = 0u64;
    for y in by0..by1 {
        for x in bx0..bx1 {
            let p = frame.get_pixel(x, y);
            if luminance((p[0], p[1], p[2])) > 205.0 {
                bright += 1;
            }
            total += 1;
        }
    }
    let banner_bright_ratio = if total > 0 {
        bright as f32 / total as f32
    } else {
        0.0
    };

    // 4. 8x8 grayscale signature for fast motion scoring (cropped to play area y=0.12..0.72).
    let mut signature = [0.0f32; 64];
    for gy in 0..8u32 {
        for gx in 0..8u32 {
            let nx = (gx as f32 + 0.5) / 8.0;
            let ny = 0.12 + ((gy as f32 + 0.5) / 8.0) * 0.60;
            let rgb = px_rgb(frame, nx, ny);
            signature[(gy * 8 + gx) as usize] = luminance(rgb) / 255.0;
        }
    }

    let motion_score = match prev_signature {
        Some(prev) => {
            let sum: f32 = signature
                .iter()
                .zip(prev.iter())
                .map(|(a, b)| (a - b).abs())
                .sum();
            sum / 64.0
        }
        None => 0.0,
    };

    FrameFeatures {
        screen,
        fuel_ratio,
        motion_score,
        banner_bright_ratio,
        terrain_y,
        air_height,
        car_pitch,
        car_detected,
        rpm_norm,
        boost_norm,
        coin_ahead_x,
        coin_ahead_y,
        checkpoint_progress,
        signature,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn estimates_half_full_fuel_bar() {
        let mut img = RgbImage::from_pixel(100, 100, Rgb([20, 20, 20]));
        let mut cfg = BridgeConfig::default();
        // Make it look like Racing (bright sky + gray gas pedal).
        let (skx, sky) = crate::config::NormPoint { x: 0.80, y: 0.12 }.to_px(100, 100);
        let (gx, gy) = cfg.gas_pedal.to_px(100, 100);
        img.put_pixel(skx, sky, Rgb([140, 225, 255]));
        img.put_pixel(gx, gy, Rgb([175, 175, 175]));
        cfg.fuel_bar_roi = crate::config::NormRect {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 0.1,
        };
        for y in 0..10 {
            for x in 0..50 {
                img.put_pixel(x, y, Rgb([40, 210, 40]));
            }
        }
        let f = extract_features(&img, &cfg, None);
        assert_eq!(f.screen, GameScreen::Racing);
        assert!((f.fuel_ratio - 0.5).abs() < 0.02, "got {}", f.fuel_ratio);
    }

    #[test]
    fn detects_motion_between_frames() {
        let a = RgbImage::from_pixel(64, 64, Rgb([0, 0, 0]));
        let b = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
        let cfg = BridgeConfig::default();
        let fa = extract_features(&a, &cfg, None);
        let fb = extract_features(&b, &cfg, Some(&fa.signature));
        assert!((fb.motion_score - 1.0).abs() < 1e-4);
    }

    #[test]
    fn classifies_menu_screen_from_green_start() {
        let mut img = RgbImage::from_pixel(100, 100, Rgb([25, 30, 40]));
        let cfg = BridgeConfig::default();
        for &(nx, ny) in &[(0.722, 0.675), (0.832, 0.675)] {
            let (sx, sy) = crate::config::NormPoint { x: nx, y: ny }.to_px(100, 100);
            img.put_pixel(sx, sy, Rgb([48, 86, 30]));
        }
        assert_eq!(classify_screen(&img, &cfg), GameScreen::Menu);
    }

    #[test]
    fn classifies_blue_popup_ad_offer() {
        let mut img = RgbImage::from_pixel(100, 100, Rgb([25, 30, 40]));
        let cfg = BridgeConfig::default();
        for &(nx, ny) in &[(0.35, 0.16), (0.60, 0.16), (0.35, 0.68), (0.60, 0.68)] {
            let (x, y) = crate::config::NormPoint { x: nx, y: ny }.to_px(100, 100);
            img.put_pixel(x, y, Rgb([15, 110, 165]));
        }
        let (cx, cy) = crate::config::NormPoint { x: 0.663, y: 0.153 }.to_px(100, 100);
        img.put_pixel(cx, cy, Rgb([245, 245, 245]));
        assert_eq!(classify_screen(&img, &cfg), GameScreen::PopupAdOffer);
    }

    #[test]
    fn classifies_dark_map_racing_via_dual_pedals() {
        // Moon/Cave-style dark sky where bright-cyan heuristic would fail.
        let mut img = RgbImage::from_pixel(100, 100, Rgb([15, 18, 25]));
        let cfg = BridgeConfig::default();
        let (gx, gy) = cfg.gas_pedal.to_px(100, 100);
        let (bx, by) = cfg.brake_pedal.to_px(100, 100);
        img.put_pixel(gx, gy, Rgb([170, 170, 170]));
        img.put_pixel(bx, by, Rgb([165, 165, 165]));
        assert_eq!(classify_screen(&img, &cfg), GameScreen::Racing);
    }

    #[test]
    fn rejects_pure_white_play_store_page_as_racing() {
        let img = RgbImage::from_pixel(100, 100, Rgb([255, 255, 255]));
        let cfg = BridgeConfig::default();
        assert_ne!(classify_screen(&img, &cfg), GameScreen::Racing);
    }

    #[test]
    fn detects_red_car_air_height_and_roi_diff() {
        let mut img = RgbImage::from_pixel(200, 100, Rgb([140, 225, 255]));
        // Draw flat ground at y = 75..100.
        for y in 75..100 {
            for x in 0..200 {
                img.put_pixel(x, y, Rgb([110, 80, 50]));
            }
        }
        // Draw airborne red car body at x = 35..65, y = 30..45.
        for y in 30..45 {
            for x in 35..65 {
                img.put_pixel(x, y, Rgb([220, 40, 40]));
            }
        }
        let cfg = BridgeConfig::default();
        let f = extract_features(&img, &cfg, None);
        assert!(f.car_detected);
        assert!(f.air_height > 0.15, "expected airborne, got {}", f.air_height);

        let mut img2 = img.clone();
        img2.put_pixel(10, 10, Rgb([255, 255, 255]));
        let d = roi_pixel_diff(&img, &img2, crate::config::NormRect { x: 0.0, y: 0.0, w: 0.2, h: 0.2 });
        assert!(d > 0.0);
    }
}
