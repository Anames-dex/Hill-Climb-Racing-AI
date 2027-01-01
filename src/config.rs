use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Normalized (0.0..=1.0) point on the Android landscape screen.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NormPoint {
    pub x: f32,
    pub y: f32,
}

impl NormPoint {
    pub fn to_px(&self, width: u32, height: u32) -> (u32, u32) {
        let px = (self.x.clamp(0.0, 1.0) * (width.saturating_sub(1) as f32)).round() as u32;
        let py = (self.y.clamp(0.0, 1.0) * (height.saturating_sub(1) as f32)).round() as u32;
        (px, py)
    }
}

/// Normalized (0.0..=1.0) rectangle for HUD/region-of-interest checks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NormRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl NormRect {
    pub fn to_px(&self, width: u32, height: u32) -> (u32, u32, u32, u32) {
        let x0 = (self.x.clamp(0.0, 1.0) * width as f32).round() as u32;
        let y0 = (self.y.clamp(0.0, 1.0) * height as f32).round() as u32;
        let x1 = ((self.x + self.w).clamp(0.0, 1.0) * width as f32).round() as u32;
        let y1 = ((self.y + self.h).clamp(0.0, 1.0) * height as f32).round() as u32;
        (x0, y0, x1.max(x0), y1.max(y0))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeConfig {
    /// Optional adb device serial (e.g. "emulator-5554"). If None, uses default connected device.
    pub device_serial: Option<String>,
    /// Landscape screen resolution override (auto-detected via `adb shell wm size` if None).
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Touch coordinates in normalized [0..1] screen space.
    pub gas_pedal: NormPoint,
    pub brake_pedal: NormPoint,
    pub start_button: NormPoint,
    pub retry_button: NormPoint,
    /// HUD regions of interest in normalized [0..1] screen space.
    pub fuel_bar_roi: NormRect,
    pub game_over_roi: NormRect,
    /// How long (ms) each pedal hold swipe lasts per decision step.
    pub hold_ms: u32,
    /// Optional Android package name for Hill Climb Racing.
    pub package_name: String,
    /// Stage/event tiles the meta-agent must ignore (never select or grind).
    pub ignored_stages: Vec<String>,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            device_serial: None,
            width: None,
            height: None,
            // Typical HCR1 landscape pedal layout (fine-tune via calibrate command).
            gas_pedal: NormPoint { x: 0.88, y: 0.84 },
            brake_pedal: NormPoint { x: 0.12, y: 0.84 },
            start_button: NormPoint { x: 0.86, y: 0.86 },
            retry_button: NormPoint { x: 0.50, y: 0.80 },
            // Top-left fuel bar & center game-over banner ROIs.
            fuel_bar_roi: NormRect {
                x: 0.06,
                y: 0.03,
                w: 0.22,
                h: 0.05,
            },
            game_over_roi: NormRect {
                x: 0.30,
                y: 0.20,
                w: 0.40,
                h: 0.18,
            },
            hold_ms: 180,
            package_name: "com.fingersoft.hillclimb".to_string(),
            ignored_stages: vec![
                "garage".to_string(),
                "more from us".to_string(),
                "daily challenge".to_string(),
                "country roads".to_string(),
                "daily event".to_string(),
                "fingersports".to_string(),
                "i wanna be your santa!".to_string(),
                "retro mission".to_string(),
                "space mission".to_string(),
            ],
        }
    }
}

impl BridgeConfig {
    pub fn is_ignored_stage(&self, name: &str) -> bool {
        let lower = name.trim().to_lowercase();
        self.ignored_stages
            .iter()
            .any(|s| lower == s.trim().to_lowercase())
    }
    pub fn load_or_default(path: &Path) -> Self {
        if path.exists() {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(cfg) = serde_json::from_str::<BridgeConfig>(&raw) {
                    return cfg;
                }
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(path, json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_ignored_stages_case_insensitively() {
        let cfg = BridgeConfig::default();
        assert!(cfg.is_ignored_stage("Garage"));
        assert!(cfg.is_ignored_stage("I Wanna Be Your Santa!"));
        assert!(cfg.is_ignored_stage("SPACE MISSION"));
        assert!(!cfg.is_ignored_stage("Countryside"));
    }
}
