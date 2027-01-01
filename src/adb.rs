use crate::config::NormPoint;
use image::RgbImage;
use std::io::{self, Write};
use std::process::{Child, ChildStdin, Command, Stdio};

/// Keeps a single `adb shell` session open so pedal holds don't pay process-spawn overhead every step.
pub struct PersistentShell {
    _child: Child,
    stdin: ChildStdin,
}

impl PersistentShell {
    pub fn spawn(client: &AdbClient) -> io::Result<Self> {
        let mut c = client.cmd();
        c.arg("shell")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = c.spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "no stdin on adb shell"))?;
        Ok(Self {
            _child: child,
            stdin,
        })
    }

    /// Releases any active background `input swipe` hold using exact PID tracking (never `pkill -f`).
    pub fn release(&mut self) -> io::Result<()> {
        writeln!(self.stdin, "if [ -n \"$HP\" ]; then kill \"$HP\" 2>/dev/null; unset HP; fi")?;
        self.stdin.flush()
    }

    /// Starts a continuous background hold swipe (stays down until `release()` or `max_hold_ms`).
    pub fn start_hold(&mut self, pt: NormPoint, width: u32, height: u32, max_hold_ms: u32) -> io::Result<()> {
        let (x, y) = pt.to_px(width, height);
        writeln!(
            self.stdin,
            "if [ -n \"$HP\" ]; then kill \"$HP\" 2>/dev/null; fi; input swipe {x} {y} {x} {y} {max_hold_ms} </dev/null >/dev/null 2>&1 & HP=$!"
        )?;
        self.stdin.flush()
    }

    /// Releases any active hold and fires a short tap pulse (for feathering gas or mid-air brake taps).
    pub fn tap_pulse(&mut self, pt: NormPoint, width: u32, height: u32, tap_ms: u32) -> io::Result<()> {
        let (x, y) = pt.to_px(width, height);
        writeln!(
            self.stdin,
            "if [ -n \"$HP\" ]; then kill \"$HP\" 2>/dev/null; unset HP; fi; input swipe {x} {y} {x} {y} {tap_ms} </dev/null >/dev/null 2>&1 &"
        )?;
        self.stdin.flush()
    }
}

#[derive(Debug, Clone)]
pub struct AdbClient {
    adb_bin: String,
    serial: Option<String>,
}

impl AdbClient {
    pub fn new(serial: Option<String>) -> Self {
        let adb_bin = find_adb_binary().unwrap_or_else(|| "adb".to_string());
        Self { adb_bin, serial }
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(&self.adb_bin);
        if let Some(ref s) = self.serial {
            c.arg("-s").arg(s);
        }
        c
    }

    pub fn adb_path(&self) -> &str {
        &self.adb_bin
    }

    pub fn list_devices(&self) -> io::Result<Vec<String>> {
        let out = Command::new(&self.adb_bin).arg("devices").output()?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("adb devices failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let devices = text
            .lines()
            .skip(1)
            .filter_map(|line| {
                let mut parts = line.split_whitespace();
                let id = parts.next()?;
                let state = parts.next()?;
                if state == "device" {
                    Some(id.to_string())
                } else {
                    None
                }
            })
            .collect();
        Ok(devices)
    }

    /// Reads the physical screen size (width, height) from `adb shell wm size`.
    pub fn screen_size(&self) -> io::Result<(u32, u32)> {
        let out = self.cmd().args(["shell", "wm", "size"]).output()?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("wm size failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        parse_wm_size(&text).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Could not parse wm size output: {text}"),
            )
        })
    }

    /// Captures a PNG frame directly over stdout via `adb exec-out screencap -p`.
    pub fn screencap_png(&self) -> io::Result<Vec<u8>> {
        let out = self.cmd().args(["exec-out", "screencap", "-p"]).output()?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("screencap failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }
        if out.stdout.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "screencap returned empty output",
            ));
        }
        Ok(out.stdout)
    }

    /// Captures an uncompressed frame via `adb exec-out screencap` (much faster than PNG).
    /// Handles both 12-byte (legacy) and 16-byte (Android 11+ colorspace) headers.
    pub fn screencap_rgb(&self) -> io::Result<RgbImage> {
        let out = self.cmd().args(["exec-out", "screencap"]).output()?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("raw screencap failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }
        decode_raw_screencap(&out.stdout).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Could not decode raw screencap ({} bytes)", out.stdout.len()),
            )
        })
    }

    /// Single tap at normalized screen coordinates.
    pub fn tap(&self, pt: NormPoint, width: u32, height: u32) -> io::Result<()> {
        let (x, y) = pt.to_px(width, height);
        let status = self
            .cmd()
            .args(["shell", "input", "tap", &x.to_string(), &y.to_string()])
            .status()?;
        if !status.success() {
            return Err(io::Error::new(io::ErrorKind::Other, "adb tap failed"));
        }
        Ok(())
    }

    /// Holds a touch at normalized coordinates for `duration_ms` using a zero-distance swipe.
    pub fn hold(&self, pt: NormPoint, width: u32, height: u32, duration_ms: u32) -> io::Result<()> {
        let (x, y) = pt.to_px(width, height);
        let xs = x.to_string();
        let ys = y.to_string();
        let ds = duration_ms.to_string();
        let status = self
            .cmd()
            .args(["shell", "input", "swipe", &xs, &ys, &xs, &ys, &ds])
            .status()?;
        if !status.success() {
            return Err(io::Error::new(io::ErrorKind::Other, "adb hold swipe failed"));
        }
        Ok(())
    }

    /// Sends Android hardware BACK (`KEYCODE_BACK` = 4) to dismiss ads/popups safely.
    pub fn press_back(&self) -> io::Result<()> {
        let status = self
            .cmd()
            .args(["shell", "input", "keyevent", "4"])
            .status()?;
        if !status.success() {
            return Err(io::Error::new(io::ErrorKind::Other, "adb keyevent BACK failed"));
        }
        Ok(())
    }

    /// Returns true if the game's real activity (not an external app or embedded ad SDK activity
    /// like `com.facebook.ads.AudienceNetworkActivity`) currently holds window focus on Android.
    pub fn is_package_in_foreground(&self, package: &str) -> io::Result<bool> {
        let out = self
            .cmd()
            .args(["shell", "dumpsys", "window"])
            .output()?;
        if !out.status.success() {
            return Ok(true); // Fail open only if dumpsys is unavailable on a custom ROM.
        }
        let text = String::from_utf8_lossy(&out.stdout);
        Ok(is_game_focus_line(&text, package))
    }

    /// Opens a persistent `adb shell` pipe for low-latency repeated pedal inputs.
    pub fn open_shell(&self) -> io::Result<PersistentShell> {
        PersistentShell::spawn(self)
    }

    /// Force-stops a package (used as a last-resort universal recovery if stuck on an ad/modal).
    pub fn force_stop(&self, package: &str) -> io::Result<()> {
        let status = self
            .cmd()
            .args(["shell", "am", "force-stop", package])
            .status()?;
        if !status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("Failed to force-stop {package}"),
            ));
        }
        Ok(())
    }

    /// Launches the game package on the connected Android device/emulator.
    pub fn launch_package(&self, package: &str) -> io::Result<()> {
        let status = self
            .cmd()
            .args([
                "shell",
                "monkey",
                "-p",
                package,
                "-c",
                "android.intent.category.LAUNCHER",
                "1",
            ])
            .status()?;
        if !status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("Failed to launch package {package}"),
            ));
        }
        Ok(())
    }
}

/// Decodes raw RGBA_8888 output from `adb exec-out screencap`.
pub fn decode_raw_screencap(bytes: &[u8]) -> Option<RgbImage> {
    if bytes.len() < 16 {
        return None;
    }
    let w = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
    let h = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return None;
    }
    let expected = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
    let header_len = if bytes.len() == expected + 12 {
        12
    } else if bytes.len() == expected + 16 {
        16
    } else {
        return None;
    };
    let rgba = &bytes[header_len..header_len + expected];
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    RgbImage::from_raw(w, h, rgb)
}

/// Parses `wm size` output such as `Physical size: 1080x2400` or `Override size: 1920x1080`.
pub fn parse_wm_size(text: &str) -> Option<(u32, u32)> {
    let mut best = None;
    for line in text.lines() {
        if let Some((_, rhs)) = line.split_once(':') {
            let trimmed = rhs.trim();
            if let Some((w_str, h_str)) = trimmed.split_once('x') {
                if let (Ok(w), Ok(h)) = (w_str.trim().parse::<u32>(), h_str.trim().parse::<u32>()) {
                    best = Some((w, h));
                }
            }
        }
    }
    best
}

/// Pure helper: returns true iff `mCurrentFocus` is inside `package` and NOT an embedded ad SDK activity.
fn is_game_focus_line(dumpsys_output: &str, package: &str) -> bool {
    let focus_lines: Vec<&str> = dumpsys_output
        .lines()
        .filter(|l| l.contains("mCurrentFocus"))
        .collect();
    if focus_lines.is_empty() {
        return true;
    }
    const AD_ACTIVITY_MARKERS: &[&str] = &[
        "AudienceNetworkActivity",
        "com.facebook.ads",
        "com.google.android.gms.ads",
        "AdActivity",
        "com.unity3d.ads",
        "com.applovin",
        "com.ironsource",
        "com.vungle",
        "com.chartboost",
        "com.inmobi",
        "com.bytedance",
        "Interstitial",
        "FullScreenAd",
    ];
    focus_lines.iter().any(|line| {
        line.contains(package) && !AD_ACTIVITY_MARKERS.iter().any(|m| line.contains(m))
    })
}

fn find_adb_binary() -> Option<String> {
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let p = std::path::PathBuf::from(local_app_data)
            .join("Android")
            .join("Sdk")
            .join("platform-tools")
            .join("adb.exe");
        if p.exists() {
            return Some(p.to_string_lossy().to_string());
        }
    }
    if let Ok(android_home) = std::env::var("ANDROID_HOME") {
        let p = std::path::PathBuf::from(android_home)
            .join("platform-tools")
            .join(if cfg!(windows) { "adb.exe" } else { "adb" });
        if p.exists() {
            return Some(p.to_string_lossy().to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_physical_and_override_wm_size() {
        assert_eq!(parse_wm_size("Physical size: 1920x1080\n"), Some((1920, 1080)));
        assert_eq!(
            parse_wm_size("Physical size: 1080x2400\nOverride size: 1280x720\n"),
            Some((1280, 720))
        );
        assert_eq!(parse_wm_size("no dimensions here"), None);
    }

    #[test]
    fn decodes_raw_screencap_12_byte_header() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&2u32.to_le_bytes()); // w
        buf.extend_from_slice(&2u32.to_le_bytes()); // h
        buf.extend_from_slice(&1u32.to_le_bytes()); // RGBA_8888
        for _ in 0..4 {
            buf.extend_from_slice(&[10, 20, 30, 255]);
        }
        let img = decode_raw_screencap(&buf).unwrap();
        assert_eq!(img.dimensions(), (2, 2));
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30]);
    }

    #[test]
    fn rejects_embedded_ad_sdk_activity_inside_game_package() {
        let ad = "  mCurrentFocus=Window{fa5bdce u0 com.fingersoft.hillclimb/com.facebook.ads.AudienceNetworkActivity}\n";
        let game = "  mCurrentFocus=Window{f6b66a3 u0 com.fingersoft.hillclimb/com.fingersoft.game.MainActivity}\n";
        assert!(!is_game_focus_line(ad, "com.fingersoft.hillclimb"));
        assert!(is_game_focus_line(game, "com.fingersoft.hillclimb"));
    }
}
