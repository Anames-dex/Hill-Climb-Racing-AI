use crate::config::NormRect;
use image::RgbImage;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EndRunStats {
    pub distance_m: Option<u32>,
    pub coins: Option<u32>,
    pub diamonds: Option<u32>,
    pub flips: Option<u32>,
    pub back_flips: Option<u32>,
    pub air_time: Option<u32>,
    pub driver_down: bool,
}

const WIN_OCR_WORKER_SCRIPT: &str = r#"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Foundation, ContentType = WindowsRuntime]
function Await($op, $type) {
  $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
  })[0]
  $task = $asTask.MakeGenericMethod($type).Invoke($null, @($op))
  $task.Wait(2500) | Out-Null
  if (-not $task.IsCompleted) { throw "OCR WinRT timeout" }
  return $task.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
while ($null -ne ($line = [Console]::In.ReadLine())) {
  if ($line -eq "__EXIT__") { break }
  $stream = $null
  try {
    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($line)) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $joined = ($res.Lines | ForEach-Object { $_.Text -replace "\r|\n", " " }) -join "<<NL>>"
    [Console]::Out.WriteLine("OK:$joined")
  } catch {
    $msg = ($_.Exception.Message -replace "\r|\n", " ")
    [Console]::Out.WriteLine("ERR:$msg")
  } finally {
    if ($null -ne $stream) { $stream.Dispose() }
  }
  [Console]::Out.Flush()
}
"#;

struct OcrWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl OcrWorker {
    fn spawn() -> Result<Self, String> {
        let mut child = Command::new("powershell")
            .args(["-NoProfile", "-Command", WIN_OCR_WORKER_SCRIPT])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed spawning Windows OCR worker: {e}"))?;
        let stdin = child.stdin.take().ok_or("OCR worker stdin missing")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("OCR worker stdout missing")?);
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn recognize(&mut self, path_str: &str) -> Result<String, String> {
        writeln!(self.stdin, "{path_str}").map_err(|e| format!("OCR worker write error: {e}"))?;
        self.stdin.flush().map_err(|e| format!("OCR worker flush error: {e}"))?;
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|e| format!("OCR worker read error: {e}"))?;
        if n == 0 {
            return Err("OCR worker closed stdout".to_string());
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if let Some(rest) = trimmed.strip_prefix("OK:") {
            Ok(rest.replace("<<NL>>", "\n").trim().to_string())
        } else if let Some(err) = trimmed.strip_prefix("ERR:") {
            Err(format!("Windows OCR error: {err}"))
        } else {
            Ok(trimmed.to_string())
        }
    }
}

impl Drop for OcrWorker {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "__EXIT__");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn win_ocr_worker() -> &'static Mutex<Option<OcrWorker>> {
    static WORKER: OnceLock<Mutex<Option<OcrWorker>>> = OnceLock::new();
    WORKER.get_or_init(|| Mutex::new(None))
}

/// Runs local OCR on an image file (persistent Windows Media OCR worker on Windows, `tesseract` on Linux/macOS).
pub fn ocr_image_file(path: &Path) -> Result<String, String> {
    if cfg!(windows) {
        let full = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let path_str = full.to_string_lossy().trim_start_matches(r"\\?\").to_string();
        let mut guard = win_ocr_worker()
            .lock()
            .map_err(|_| "OCR worker mutex poisoned".to_string())?;
        if guard.is_none() {
            *guard = Some(OcrWorker::spawn()?);
        }
        if let Some(worker) = guard.as_mut() {
            match worker.recognize(&path_str) {
                Ok(text) => return Ok(text),
                Err(_) => {
                    // Respawn once in case the worker exited unexpectedly.
                    *guard = Some(OcrWorker::spawn()?);
                    return guard.as_mut().unwrap().recognize(&path_str);
                }
            }
        }
        Err("OCR worker unavailable".to_string())
    } else {
        let out = Command::new("tesseract")
            .args([&path.to_string_lossy(), "stdout", "--psm", "6"])
            .output()
            .map_err(|e| format!("tesseract failed (install tesseract-ocr on Linux): {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "tesseract error: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
}

/// Crops an ROI to a temp PNG and runs OCR on it (optional upscale helps small HUD digits).
pub fn ocr_roi(frame: &RgbImage, roi: NormRect) -> Result<String, String> {
    let (w, h) = frame.dimensions();
    let (x0, y0, x1, y1) = roi.to_px(w, h);
    let cw = x1.saturating_sub(x0).max(1);
    let ch = y1.saturating_sub(y0).max(1);
    let cropped = image::imageops::crop_imm(frame, x0, y0, cw, ch).to_image();
    let tmp = std::env::temp_dir().join("hcr_ocr_crop.png");
    cropped
        .save(&tmp)
        .map_err(|e| format!("Failed saving OCR crop: {e}"))?;
    let res = ocr_image_file(&tmp);
    let _ = std::fs::remove_file(&tmp);
    res
}

/// Runs OCR on a full frame (saves to a temp PNG).
pub fn ocr_full_frame(frame: &RgbImage) -> Result<String, String> {
    let tmp = std::env::temp_dir().join("hcr_ocr_full.png");
    frame
        .save(&tmp)
        .map_err(|e| format!("Failed saving OCR frame: {e}"))?;
    let res = ocr_image_file(&tmp);
    let _ = std::fs::remove_file(&tmp);
    res
}

/// Normalizes common OCR digit confusions ('O'/'o' -> '0', 'l'/'I' -> '1') and parses an integer.
pub fn parse_ocr_int(raw: &str) -> Option<u32> {
    if !raw.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut digits = String::new();
    let mut started = false;
    for ch in raw.chars() {
        let mapped = match ch {
            '0'..='9' => Some(ch),
            'O' | 'o' => Some('0'),
            'I' | 'l' => Some('1'),
            ' ' | ',' if started => continue,
            _ if started => break,
            _ => continue,
        };
        if let Some(d) = mapped {
            started = true;
            digits.push(d);
        }
    }
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u32>().ok()
    }
}

/// Extracts the last integer token (normalizing 'O'/'o'->'0', 'I'/'l'->'1') from OCR text.
/// Useful for modal boxes like "1 UPGRADE ? ENGINE ... 0 4000" where the coin cost is at the end.
pub fn parse_last_ocr_int(raw: &str) -> Option<u32> {
    raw.split_whitespace()
        .rev()
        .filter_map(|tok| parse_ocr_int(tok))
        .find(|&v| v > 0)
}

/// Parses the coin cost from an `UPGRADE ?` / `UNLOCK ?` modal.
/// Prefers the space-separated integer right after `"COST"` (e.g. `"Upgrade cost: 9 000 coins"` -> `9000`)
/// and falls back to `parse_last_ocr_int` for button-only modals like `"0 4000"`.
pub fn parse_upgrade_cost(raw: &str) -> Option<u32> {
    let upper = raw.to_uppercase();
    if let Some(pos) = upper.find("COST") {
        let after = upper[pos + 4..].trim_start_matches(|c: char| c == ':' || c.is_whitespace());
        let mut combined = String::new();
        for tok in after.split_whitespace() {
            if tok.chars().all(|c| c.is_ascii_digit() || matches!(c, 'O' | 'I' | ',')) {
                combined.push_str(tok);
            } else {
                break;
            }
        }
        if let Some(val) = parse_ocr_int(&combined) {
            if val > 0 {
                return Some(val);
            }
        }
    }
    parse_last_ocr_int(&upper)
}

/// Finds the integer immediately before a keyword token (e.g. "+425 COINS" -> 425).
fn number_before_keyword(upper: &str, keyword: &str) -> Option<u32> {
    let idx = upper.find(keyword)?;
    let before = upper[..idx].trim_end();
    // Grab the last 1..=2 tokens before the keyword (handles "+425" or "4 000").
    let tokens: Vec<&str> = before.split_whitespace().collect();
    if let Some(last) = tokens.last() {
        let clean = last.trim_start_matches('+').trim_end_matches('m');
        if let Some(val) = parse_ocr_int(clean) {
            return Some(val);
        }
    }
    None
}

/// Finds the integer immediately after a keyword token (e.g. "RECORD: 172m" -> 172).
fn number_after_keyword(upper: &str, keyword: &str) -> Option<u32> {
    let idx = upper.find(keyword)?;
    let after = upper[idx + keyword.len()..].trim_start_matches(|c: char| c == ':' || c.is_whitespace());
    let first = after.split_whitespace().next()?;
    let clean = first.trim_end_matches(|c: char| c == 'M' || c == 'm' || c == ',');
    parse_ocr_int(clean)
}

/// Strips `(best: 244m)` style record text and ad-banner tails so fallback matching
/// never confuses the all-time best or an ad with the current run's distance.
/// NOTE: Does NOT truncate at "SHARE" because HCR's left Polaroid places "SHARE"
/// before "OUT OF FUEL DISTANCE: 107m" in OCR reading order.
fn strip_best_and_ads(upper: &str) -> String {
    let mut s = upper.to_string();
    for cut in ["LEARN MORE", "ADS SERVED", "GET QUOTE", "BOOK NOW"] {
        if let Some(pos) = s.find(cut) {
            s.truncate(pos);
        }
    }
    // Remove "(BEST: 244M)" segments.
    while let Some(start) = s.find("BEST") {
        let end = s[start..]
            .find(')')
            .map(|rel| start + rel + 1)
            .unwrap_or_else(|| (start + 12).min(s.len()));
        s.replace_range(start..end, " ");
    }
    s
}

/// Finds the integer immediately before any matching keyword token.
fn number_before_any(upper: &str, keywords: &[&str]) -> Option<u32> {
    for kw in keywords {
        if let Some(v) = number_before_keyword(upper, kw) {
            return Some(v);
        }
    }
    None
}

/// Parses end-of-run `OUT OF FUEL` / `DRIVER DOWN` summary OCR text.
pub fn parse_end_of_run_stats(raw: &str) -> EndRunStats {
    let upper = raw.to_uppercase();
    let cleaned = strip_best_and_ads(&upper);
    let distance_m = number_after_keyword(&cleaned, "DISTANCE")
        .or_else(|| number_after_keyword(&cleaned, "RECORD"))
        .or_else(|| {
            // Fallback: only search the cleaned summary text (no "(best: ...)" or ad tails).
            cleaned.split_whitespace().find_map(|tok| {
                let t = tok.trim_matches(|c: char| !c.is_alphanumeric());
                if t.len() >= 2 && t.ends_with('M') {
                    let val = parse_ocr_int(&t[..t.len() - 1])?;
                    if (1..=50_000).contains(&val) { Some(val) } else { None }
                } else {
                    None
                }
            })
        });
    let coins = number_before_any(&upper, &["COINS", "COIN", "C0INS", "C0IN"]);
    let diamonds = number_before_any(&upper, &["GEMS", "GEM", "DIAMONDS", "DIAMOND", "6EMS"]);
    let flips = number_before_any(&upper, &["XFLIP", "FLIP"]);
    let back_flips = number_before_any(&upper, &["XBACK FLIP", "BACK FLIP"]);
    let air_time = number_before_any(&upper, &["XAIR TIME", "AIR TIME"]);
    let driver_down = upper.contains("DRIVER DOWN");

    EndRunStats {
        distance_m,
        coins,
        diamonds,
        flips,
        back_flips,
        air_time,
        driver_down,
    }
}

/// Reads the Garage top-left coin balance (first number) from the HUD coin ROI.
pub fn read_coin_balance(frame: &RgbImage) -> Option<u32> {
    let coin_roi = NormRect {
        x: 0.035,
        y: 0.01,
        w: 0.14,
        h: 0.07,
    };
    let text = ocr_roi(frame, coin_roi).ok()?;
    parse_ocr_int(&text)
}

/// Reads the Garage top-left diamond balance from the HUD gem ROI.
pub fn read_diamond_balance(frame: &RgbImage) -> Option<u32> {
    let gem_roi = NormRect {
        x: 0.035,
        y: 0.07,
        w: 0.12,
        h: 0.07,
    };
    let text = ocr_roi(frame, gem_roi).ok()?;
    parse_ocr_int(&text)
}

/// Reads the centered stage/vehicle title above the carousel on the Garage screen.
pub fn read_carousel_title(frame: &RgbImage) -> Option<String> {
    let title_roi = NormRect {
        x: 0.25,
        y: 0.10,
        w: 0.50,
        h: 0.10,
    };
    let text = ocr_roi(frame, title_roi).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_out_of_fuel_ocr_text() {
        let sample = "OUT OF FUEL RECORD: 172m +2 GEMS O +425 COINS TIME FLIP OxNECK FLIP TOUCH TO CONTINUE";
        let s = parse_end_of_run_stats(sample);
        assert_eq!(s.distance_m, Some(172));
        assert_eq!(s.coins, Some(425));
        assert_eq!(s.diamonds, Some(2));
    }

    #[test]
    fn ignores_best_record_and_ad_tail_for_distance() {
        let sample = "HILLCLIMB RACING 29m IN COUNTRYSIDE (best: 244m) SHARE Book now 999m";
        let s = parse_end_of_run_stats(sample);
        assert_eq!(s.distance_m, Some(29));
    }

    #[test]
    fn parses_distance_even_after_share_token() {
        let sample = "MiLLCLiMB RACING (best. BOOSTER SHARE OUT OF FUEL DISTANCE: 107m +1 GEMS O COINS TIME OxBACK FLIP OxNECK FLIP TOUCH TO CONTINUE";
        let s = parse_end_of_run_stats(sample);
        assert_eq!(s.distance_m, Some(107));
        assert_eq!(s.diamonds, Some(1));
    }

    #[test]
    fn parses_last_int_as_upgrade_modal_cost() {
        let modal = "1 UPGRADE ? SUSPENSION Lower weight point improves stability 0 4000";
        assert_eq!(parse_last_ocr_int(modal), Some(4000));
        let get_coins_modal = "UPGRADE ? TIRES Upgrade cost: 9 000 coins You need 1 280 more coins GET COINS";
        assert_eq!(parse_upgrade_cost(get_coins_modal), Some(9000));
    }

    #[test]
    fn handles_ocr_typo_variants_for_coins_and_gems() {
        let sample = "OUT OF FUEL RECORD: 88m +3 6EMS +150 C0INS";
        let s = parse_end_of_run_stats(sample);
        assert_eq!(s.distance_m, Some(88));
        assert_eq!(s.coins, Some(150));
        assert_eq!(s.diamonds, Some(3));
    }

    #[test]
    fn parses_ocr_int_with_spaces_and_letter_o() {
        assert_eq!(parse_ocr_int("04 ooo"), Some(4000));
        assert_eq!(parse_ocr_int("425"), Some(425));
        assert_eq!(parse_ocr_int("+1 250"), Some(1250));
        assert_eq!(parse_ocr_int("no digits"), None);
    }
}
