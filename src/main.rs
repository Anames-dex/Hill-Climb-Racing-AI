mod adb;
mod cnn;
mod config;
mod dqn;
mod meta_agent;
mod ocr;
mod vision;

use adb::AdbClient;
use cnn::{CnnAgent, CnnObs, CnnTransition};
use config::{BridgeConfig, NormPoint};
use dqn::{Action, DqnAgent, Transition};
use meta_agent::{MetaAction, MetaAgent};
use image::RgbImage;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};
use vision::GameScreen;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "hcr_android_bridge")]
#[command(about = "End-to-end Rust ADB + vision + DQN trainer for Hill Climb Racing on Android")]
struct Cli {
    /// Path to JSON calibration/config file.
    #[arg(long, default_value = "android_bridge.json")]
    config: PathBuf,

    /// Optional adb device serial (overrides config).
    #[arg(long)]
    serial: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Check ADB binary and list connected Android devices/emulators.
    Status,
    /// Save config file and capture a calibration screenshot with live vision stats.
    Calibrate {
        #[arg(long, default_value = "android_calibration.png")]
        out: PathBuf,
    },
    /// Launch Hill Climb Racing on the connected Android emulator/device.
    Launch,
    /// Test a single action: coast, gas, brake, start, or retry.
    Input { action: String },
    /// Run OCR on a saved screenshot and print parsed HCR stats (distance, coins, diamonds).
    OcrTest { image: PathBuf },
    /// End-to-end autonomous DQN training across multiple episodes (auto-start & auto-retry).
    Train {
        /// Max episodes to run (defaults to unlimited if --minutes/--until is set, else 10).
        #[arg(long)]
        episodes: Option<usize>,
        /// Optional time limit in minutes (finishes the current episode cleanly, saves, and exits).
        #[arg(long)]
        minutes: Option<f32>,
        /// Optional local clock time to stop at (e.g. "22:30", "10:30pm", "7am").
        #[arg(long)]
        until: Option<String>,
        #[arg(long, default_value_t = 350)]
        max_steps: usize,
        /// RL model architecture: "dqn" (21-dim MLP) or "cnn" (CPU-only 64x36 grayscale CNN).
        #[arg(long, default_value = "dqn")]
        model: String,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long, default_value = "episodes.csv")]
        log: PathBuf,
        #[arg(long, default_value = "meta_state.json")]
        meta: PathBuf,
        #[arg(long, default_value_t = false)]
        no_meta: bool,
        #[arg(long, default_value_t = 0.85)]
        epsilon_start: f32,
        #[arg(long, default_value_t = 0.06)]
        epsilon_min: f32,
        #[arg(long, default_value_t = 0.97)]
        epsilon_decay: f32,
        #[arg(long, default_value_t = 0.005)]
        lr: f32,
        #[arg(long, default_value_t = 0.95)]
        gamma: f32,
    },
}

fn capture_frame(client: &AdbClient) -> Result<RgbImage, String> {
    if let Ok(img) = client.screencap_rgb() {
        return Ok(img);
    }
    let png = client.screencap_png().map_err(|e| e.to_string())?;
    vision::decode_png_rgb(&png)
}

fn resolve_size(client: &AdbClient, cfg: &BridgeConfig) -> Result<(u32, u32), String> {
    if let (Some(w), Some(h)) = (cfg.width, cfg.height) {
        return Ok((w, h));
    }
    client.screen_size().map_err(|e| e.to_string())
}

/// Hard guard against tapping banner ads, video-reward buttons, or purchase prompts.
fn is_forbidden_zone(pt: NormPoint) -> bool {
    // Bottom banner ad strip (e.g. Temu/game banner in HCR1).
    if pt.y > 0.90 {
        return true;
    }
    // Centered video-ad / promo confirm buttons ("Get Reward!", "Get Revived!", "PLAY NOW", "GET SPONSORED!").
    if pt.x > 0.30 && pt.x < 0.70 && pt.y > 0.66 && pt.y < 0.95 {
        return true;
    }
    // Garage top-right video-for-coins & nitro/shop icon cluster.
    if pt.x > 0.56 && pt.x < 0.76 && pt.y < 0.16 {
        return true;
    }
    // Garage "UPGRADE ALL $7.99" real-money purchase button.
    if pt.x > 0.35 && pt.x < 0.57 && pt.y < 0.16 {
        return true;
    }
    false
}

/// Saves visually distinct unknown screens to `discovered_screens/` for mapping the UI.
fn save_if_novel_screen(
    img: &RgbImage,
    sig: &[f32; 64],
    seen: &mut Vec<[f32; 64]>,
    dir: &PathBuf,
) {
    let is_novel = seen.iter().all(|prev| {
        let diff: f32 = sig.iter().zip(prev.iter()).map(|(a, b)| (a - b).abs()).sum();
        (diff / 64.0) > 0.08
    });
    if !is_novel || seen.len() >= 200 {
        return;
    }
    let _ = fs::create_dir_all(dir);
    let idx = seen.len() + 1;
    let out = dir.join(format!("screen_{idx:02}.png"));
    if img.save(&out).is_ok() {
        let preview = ocr::ocr_full_frame(img)
            .unwrap_or_default()
            .replace(['\r', '\n', ','], " ");
        let short: String = preview.chars().take(120).collect();
        println!("  [discover] saved novel screen -> {} | ocr=\"{short}\"", out.display());
        let idx_path = dir.join("index.csv");
        let write_hdr = !idx_path.exists();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&idx_path) {
            if write_hdr {
                let _ = writeln!(f, "file,ocr_preview");
            }
            let _ = writeln!(f, "screen_{idx:02}.png,\"{short}\"");
        }
    }
    seen.push(*sig);
}

/// Parses "22:30", "10:30pm", "10:30 pm", "7am", "19:00" into 24-hour (hour, minute).
fn parse_clock_time(raw: &str) -> Result<(u32, u32), String> {
    let s = raw.trim().to_lowercase().replace(' ', "");
    let (digits, mer) = if let Some(prefix) = s.strip_suffix("am") {
        (prefix, Some("am"))
    } else if let Some(prefix) = s.strip_suffix("pm") {
        (prefix, Some("pm"))
    } else {
        (s.as_str(), None)
    };
    let (h_str, m_str) = match digits.split_once(':') {
        Some((h, m)) => (h, m),
        None => (digits, "0"),
    };
    let mut h: u32 = h_str.parse().map_err(|_| "expected hour digits".to_string())?;
    let m: u32 = m_str.parse().map_err(|_| "expected minute digits".to_string())?;
    if m >= 60 {
        return Err("minutes must be 00..59".to_string());
    }
    match mer {
        Some("am") => {
            if h == 0 || h > 12 {
                return Err("12-hour AM hour must be 1..12".to_string());
            }
            if h == 12 {
                h = 0;
            }
        }
        Some("pm") => {
            if h == 0 || h > 12 {
                return Err("12-hour PM hour must be 1..12".to_string());
            }
            if h != 12 {
                h += 12;
            }
        }
        _ => {
            if h >= 24 {
                return Err("24-hour time must be 0..23".to_string());
            }
        }
    }
    Ok((h, m))
}

/// Converts a local wall-clock stop time into a Duration from now (rolls to tomorrow if already passed).
fn parse_until_duration(raw: &str) -> Result<(Duration, String), String> {
    use chrono::{Local, Timelike};
    let (target_h, target_m) = parse_clock_time(raw)?;
    let now = Local::now();
    let now_secs = now.hour() * 3600 + now.minute() * 60 + now.second();
    let target_secs = target_h * 3600 + target_m * 60;
    let delta_secs = if target_secs > now_secs {
        target_secs - now_secs
    } else {
        (24 * 3600 - now_secs) + target_secs
    };
    let label = format!("{target_h:02}:{target_m:02}");
    Ok((Duration::from_secs(delta_secs as u64), label))
}

/// Inspects a modal/unknown frame with OCR and handles coin-only UPGRADE?/UNLOCK? confirmations
/// (never clicks ads, video rewards, or real-money purchases).
fn try_handle_coin_modal_ocr(
    frame: &RgbImage,
    _full_text_upper: &str,
    client: &AdbClient,
    w: u32,
    h: u32,
    last_coins_balance: &mut Option<u32>,
) -> Option<bool> {
    // OCR only the centered modal card so background Garage buttons ("SHOP", "$7.99")
    // never block legitimate coin-only UPGRADE? / UNLOCK? confirmations.
    let modal_roi = config::NormRect { x: 0.28, y: 0.06, w: 0.44, h: 0.74 };
    let modal_text_upper = ocr::ocr_roi(frame, modal_roi)
        .unwrap_or_default()
        .to_uppercase();
    let is_ad_or_iap = modal_text_upper.contains('$')
        || modal_text_upper.contains("VIDEO")
        || modal_text_upper.contains("SPONSOR")
        || modal_text_upper.contains("REWARD")
        || modal_text_upper.contains("REAL")
        || modal_text_upper.contains("BUY")
        || modal_text_upper.contains("SHOP");
    if !(modal_text_upper.contains("UPGRADE") || modal_text_upper.contains("UNLOCK")) || is_ad_or_iap {
        return None;
    }
    // Never tap the "GET COINS" button on an unaffordable upgrade modal (it opens the real-money store).
    if modal_text_upper.contains("GET COINS")
        || modal_text_upper.contains("YOU NEED")
        || modal_text_upper.contains("MORE COINS")
    {
        let close_x = NormPoint { x: 0.695, y: 0.088 };
        println!("  [meta] modal shows GET COINS (unaffordable) -> closing X ({:.3}, {:.3})", close_x.x, close_x.y);
        let _ = client.tap(close_x, w, h);
        thread::sleep(Duration::from_millis(500));
        return Some(false);
    }
    // Parse the upgrade/unlock coin cost (handles "Upgrade cost: 9 000 coins" and "0 4000").
    let cost = ocr::parse_upgrade_cost(&modal_text_upper);
    let bal = ocr::read_coin_balance(frame).or(*last_coins_balance);
    if let Some(c) = cost {
        let can_try = match bal {
            Some(b) => b >= c && c > 0,
            None => c > 0, // Fallback if the dimmed HUD coin text wasn't readable; modal is already verified coin-only.
        };
        if can_try {
            let confirm_pt = NormPoint { x: 0.50, y: 0.74 };
            println!(
                "  [meta] coin modal confirmed: buying for {c} coins (balance {:?})",
                bal
            );
            let _ = client.tap(confirm_pt, w, h);
            thread::sleep(Duration::from_millis(800));
            if let Ok(after_img) = capture_frame(client) {
                if let Some(ac) = ocr::read_coin_balance(&after_img) {
                    if let Some(b) = bal {
                        if ac < b {
                            *last_coins_balance = Some(ac);
                            println!(
                                "  [meta] REAL purchase verified! coins {b} -> {ac} (spent {})",
                                b - ac
                            );
                            return Some(true);
                        }
                    } else {
                        *last_coins_balance = Some(ac);
                    }
                }
            }
            return Some(false);
        }
        println!("  [meta] cannot afford modal item (cost={c}, balance={:?}) -> closing X", bal);
    }
    None
}

fn append_episode_log(
    path: &PathBuf,
    episode: usize,
    steps: usize,
    total_reward: f32,
    mean_motion: f32,
    final_fuel: f32,
    distance_m: Option<u32>,
    coins: Option<u32>,
    diamonds: Option<u32>,
    epsilon: f32,
    duration_s: f32,
) -> std::io::Result<()> {
    let write_header = !path.exists();
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    if write_header {
        writeln!(
            f,
            "episode,steps,total_reward,mean_motion,final_fuel,distance_m,coins,diamonds,epsilon,duration_s"
        )?;
    }
    let fmt_opt = |o: Option<u32>| o.map_or(String::new(), |v| v.to_string());
    writeln!(
        f,
        "{episode},{steps},{total_reward:.3},{mean_motion:.4},{final_fuel:.3},{},{},{},{epsilon:.3},{duration_s:.1}",
        fmt_opt(distance_m),
        fmt_opt(coins),
        fmt_opt(diamonds),
    )
}

fn main() {
    let cli = Cli::parse();
    let cfg = BridgeConfig::load_or_default(&cli.config);
    let serial = cli.serial.or_else(|| cfg.device_serial.clone());
    let client = AdbClient::new(serial);

    match cli.command {
        Commands::Status => {
            println!("adb binary: {}", client.adb_path());
            match client.list_devices() {
                Ok(devs) if devs.is_empty() => {
                    println!("No Android devices connected yet.");
                    println!("Start BlueStacks/emulator or connect a phone with USB debugging.");
                }
                Ok(devs) => {
                    println!("Connected devices:");
                    for d in devs {
                        println!("  - {d}");
                    }
                    if let Ok((w, h)) = client.screen_size() {
                        println!("Screen size: {w}x{h}");
                    }
                }
                Err(e) => eprintln!("Error: {e}"),
            }
        }
        Commands::Calibrate { out } => {
            if let Err(e) = cfg.save(&cli.config) {
                eprintln!("Failed to write config {}: {e}", cli.config.display());
                std::process::exit(1);
            }
            let t0 = Instant::now();
            match capture_frame(&client) {
                Ok(img) => {
                    let f = vision::extract_features(&img, &cfg, None);
                    if let Err(e) = img.save(&out) {
                        eprintln!("Failed to save screenshot: {e}");
                        std::process::exit(1);
                    }
                    println!(
                        "Captured {} ({}x{}) in {}ms | screen={} fuel={:.2} rpm={:.2} boost={:.2} coin=({:.2},{:.2}) prog={:.2}",
                        out.display(),
                        img.width(),
                        img.height(),
                        t0.elapsed().as_millis(),
                        f.screen.name(),
                        f.fuel_ratio,
                        f.rpm_norm,
                        f.boost_norm,
                        f.coin_ahead_x,
                        f.coin_ahead_y,
                        f.checkpoint_progress,
                    );
                }
                Err(e) => {
                    eprintln!("Screenshot failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Commands::Launch => {
            if let Err(e) = client.launch_package(&cfg.package_name) {
                eprintln!("Launch failed: {e}");
                std::process::exit(1);
            }
            println!("Launched {}", cfg.package_name);
        }
        Commands::Input { action } => {
            let (w, h) = match resolve_size(&client, &cfg) {
                Ok(sz) => sz,
                Err(e) => {
                    eprintln!("Screen size lookup failed: {e}");
                    std::process::exit(1);
                }
            };
            let res = match action.to_lowercase().as_str() {
                "gas" => client.hold(cfg.gas_pedal, w, h, cfg.hold_ms),
                "brake" => client.hold(cfg.brake_pedal, w, h, cfg.hold_ms),
                "start" => client.tap(cfg.start_button, w, h),
                "retry" => client.tap(cfg.retry_button, w, h),
                "coast" => {
                    thread::sleep(Duration::from_millis(cfg.hold_ms as u64));
                    Ok(())
                }
                other => {
                    eprintln!("Unknown action '{other}'. Use: coast, gas, brake, start, retry");
                    std::process::exit(1);
                }
            };
            if let Err(e) = res {
                eprintln!("Input failed: {e}");
                std::process::exit(1);
            }
            println!("Sent '{action}' on {w}x{h}");
        }
        Commands::OcrTest { image } => {
            match ocr::ocr_image_file(&image) {
                Ok(text) => {
                    let stats = ocr::parse_end_of_run_stats(&text);
                    println!("Raw OCR: {text}");
                    println!(
                        "Parsed -> distance_m={:?} coins={:?} diamonds={:?} flips={:?} back_flips={:?} air_time={:?}",
                        stats.distance_m, stats.coins, stats.diamonds, stats.flips, stats.back_flips, stats.air_time
                    );
                    if let Ok(img) = image::open(&image) {
                        let rgb = img.to_rgb8();
                        println!(
                            "HUD -> coins_balance={:?} diamonds_balance={:?} title={:?}",
                            ocr::read_coin_balance(&rgb),
                            ocr::read_diamond_balance(&rgb),
                            ocr::read_carousel_title(&rgb),
                        );
                    }
                }
                Err(e) => {
                    eprintln!("OCR failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Commands::Train {
            episodes,
            minutes,
            until,
            max_steps,
            model,
            weights,
            log,
            meta,
            no_meta,
            epsilon_start,
            epsilon_min,
            epsilon_decay,
            lr,
            gamma,
        } => {
            let (w, h) = match resolve_size(&client, &cfg) {
                Ok(sz) => sz,
                Err(e) => {
                    eprintln!("Screen size lookup failed: {e}");
                    std::process::exit(1);
                }
            };
            let use_cnn = model.trim().eq_ignore_ascii_case("cnn");
            let weights = weights.unwrap_or_else(|| {
                if use_cnn {
                    PathBuf::from("cnn_weights.json")
                } else {
                    PathBuf::from("dqn_weights.json")
                }
            });
            let mut agent = DqnAgent::load_or_new(&weights, epsilon_start, lr, gamma);
            let mut cnn_agent = CnnAgent::load_or_new(&weights, epsilon_start, lr, gamma);
            let mut meta_agent = MetaAgent::load_or_default(&meta);
            let catalog_path = PathBuf::from("catalog.json");
            let mut catalog = meta_agent::GameCatalog::load_or_default(&catalog_path);
            if !catalog.vehicles.is_empty() || !catalog.stages.is_empty() {
                println!("{}", catalog.summary_line(None));
            }
            let active_eps = if use_cnn { cnn_agent.epsilon } else { agent.epsilon };
            let active_done = if use_cnn { cnn_agent.episodes_done } else { agent.episodes_done };
            let continue_pt = NormPoint { x: 0.70, y: 0.63 };
            let popup_close_pt = NormPoint { x: 0.663, y: 0.153 };
            let discover_dir = PathBuf::from("discovered_screens");
            let mut seen_unknown_sigs: Vec<[f32; 64]> = Vec::new();
            let mut last_coins_balance: Option<u32> = None;

            let session_start = Instant::now();
            let mut time_limit = minutes.map(|m| Duration::from_secs_f32((m.max(0.0)) * 60.0));
            if let Some(ref until_str) = until {
                match parse_until_duration(until_str) {
                    Ok((dur, label)) => {
                        println!(
                            "Running until {label} (~{:.1} min from now, wraps up after the current episode)",
                            dur.as_secs_f32() / 60.0
                        );
                        time_limit = Some(match time_limit {
                            Some(existing) => existing.min(dur),
                            None => dur,
                        });
                    }
                    Err(e) => {
                        eprintln!("Invalid --until value '{until_str}': {e}");
                        std::process::exit(1);
                    }
                }
            }
            if let Some(m) = minutes {
                println!("Session time limit: {m:.1} minute(s) (wraps up cleanly after the current episode)");
            }

            let episodes = match episodes {
                Some(n) => n,
                None if time_limit.is_some() => usize::MAX,
                None => 10,
            };
            let ep_total_label = if episodes == usize::MAX {
                "inf".to_string()
            } else {
                episodes.to_string()
            };

            let model_label = if use_cnn {
                format!("CNN (16.0k params, replay={})", cnn_agent.replay_len())
            } else {
                "DQN (21-dim MLP)".to_string()
            };
            println!(
                "{model_label} training on {w}x{h} (CPU-only, background ADB) | target_episodes={ep_total_label} resumed_from={active_done} eps={active_eps:.3} weights={}",
                weights.display()
            );

            for ep_offset in 1..=episodes {
                if let Some(limit) = time_limit {
                    if session_start.elapsed() >= limit {
                        println!(
                            "Time limit reached ({:.1}m) — wrapping up cleanly. Progress saved to {} and {}.",
                            session_start.elapsed().as_secs_f32() / 60.0,
                            weights.display(),
                            meta.display()
                        );
                        break;
                    }
                }
                let ep_num = (if use_cnn { cnn_agent.episodes_done } else { agent.episodes_done }) + 1;
                let ep_start = Instant::now();
                let mut chosen_meta: Option<MetaAction> = None;
                let mut meta_purchase_verified = false;

                // 1. Auto-navigate POPUP_AD_OFFER / EXTERNAL_AD / GAME_OVER / MENU until RACING.
                // On MENU, optionally let the MetaAgent pick a safe coin-only progression action once per episode.
                let mut ready = false;
                let mut popup_close_attempts = 0u32;
                let mut start_attempts = 0u32;
                let mut locked_escape_step = 0u32;
                let mut unknown_streak = 0u32;
                let mut low_fuel_wait = 0u32;
                for nav_attempt in 0..45 {
                    // Universal stuck-screen recovery: if still stuck after 14 tries, force-restart HCR cleanly.
                    if nav_attempt == 14 {
                        println!("  [recover] stuck in navigation after 14 attempts -> force-restarting {}", cfg.package_name);
                        let _ = client.press_back();
                        thread::sleep(Duration::from_millis(400));
                        let _ = client.force_stop(&cfg.package_name);
                        thread::sleep(Duration::from_millis(700));
                        let _ = client.launch_package(&cfg.package_name);
                        thread::sleep(Duration::from_millis(5000));
                        continue;
                    }
                    if let Ok(in_game) = client.is_package_in_foreground(&cfg.package_name) {
                        if !in_game {
                            println!("  [ad-guard] left {} — pressing BACK", cfg.package_name);
                            let _ = client.press_back();
                            thread::sleep(Duration::from_millis(900));
                            if matches!(client.is_package_in_foreground(&cfg.package_name), Ok(false)) {
                                let _ = client.launch_package(&cfg.package_name);
                                thread::sleep(Duration::from_millis(1500));
                            }
                            continue;
                        }
                    }

                    let frame = match capture_frame(&client) {
                        Ok(img) => img,
                        Err(e) => {
                            eprintln!("[ep {ep_num}] capture error: {e}");
                            thread::sleep(Duration::from_millis(500));
                            continue;
                        }
                    };
                    let feat = vision::extract_features(&frame, &cfg, None);
                    match feat.screen {
                        GameScreen::Racing => {
                            unknown_streak = 0;
                            if feat.fuel_ratio > 0.20 || low_fuel_wait >= 3 {
                                ready = true;
                                break;
                            }
                            low_fuel_wait += 1;
                            thread::sleep(Duration::from_millis(450));
                        }
                        GameScreen::PopupAdOffer => {
                            unknown_streak = 0;
                            let modal_text = ocr::ocr_full_frame(&frame).unwrap_or_default().to_uppercase();
                            if let Some(bought) = try_handle_coin_modal_ocr(
                                &frame,
                                &modal_text,
                                &client,
                                w,
                                h,
                                &mut last_coins_balance,
                            ) {
                                if bought {
                                    meta_purchase_verified = true;
                                }
                                continue;
                            }
                            if modal_text.contains("OUT OF FUEL") || modal_text.contains("DRIVER DOWN") {
                                println!("  [nav] modal OCR saw GAME_OVER -> tapping CONTINUE");
                                let _ = client.tap(continue_pt, w, h);
                                thread::sleep(Duration::from_millis(900));
                                continue;
                            }
                            popup_close_attempts += 1;
                            match popup_close_attempts % 5 {
                                1 => {
                                    let second_chance_x = NormPoint { x: 0.710, y: 0.130 };
                                    println!("  [nav] POPUP_AD_OFFER -> tapping SECOND_CHANCE X ({:.3}, {:.3})", second_chance_x.x, second_chance_x.y);
                                    let _ = client.tap(second_chance_x, w, h);
                                }
                                2 => {
                                    let promo_x = NormPoint { x: 0.737, y: 0.130 };
                                    println!("  [nav] POPUP_AD_OFFER -> tapping PROMO X ({:.3}, {:.3})", promo_x.x, promo_x.y);
                                    let _ = client.tap(promo_x, w, h);
                                }
                                3 => {
                                    println!("  [nav] POPUP_AD_OFFER -> tapping X ({:.3}, {:.3})", popup_close_pt.x, popup_close_pt.y);
                                    let _ = client.tap(popup_close_pt, w, h);
                                }
                                4 => {
                                    let exit_x = NormPoint { x: 0.695, y: 0.088 };
                                    println!("  [nav] POPUP_AD_OFFER -> tapping EXIT X ({:.3}, {:.3})", exit_x.x, exit_x.y);
                                    let _ = client.tap(exit_x, w, h);
                                }
                                _ => {
                                    println!("  [nav] POPUP_AD_OFFER -> pressing BACK");
                                    let _ = client.press_back();
                                }
                            }
                            thread::sleep(Duration::from_millis(850));
                        }
                        GameScreen::GameOver => {
                            unknown_streak = 0;
                            if !is_forbidden_zone(continue_pt) {
                                println!("  [nav] GAME_OVER -> tapping CONTINUE ({:.2}, {:.2})", continue_pt.x, continue_pt.y);
                                let _ = client.tap(continue_pt, w, h);
                            }
                            thread::sleep(Duration::from_millis(900));
                        }
                        GameScreen::Menu => {
                            unknown_streak = 0;
                            if !no_meta && chosen_meta.is_none() {
                                let act = meta_agent.select_action_with_catalog(last_coins_balance, &catalog);
                                chosen_meta = Some(act);
                                println!("  [meta] {} (combo={})", act.label(), meta_agent.current_combo());
                                let before_img = capture_frame(&client).ok();
                                let coins_before = before_img.as_ref().and_then(ocr::read_coin_balance);
                                if coins_before.is_some() {
                                    last_coins_balance = coins_before;
                                }
                                if let Some(tab) = act.tab_point() {
                                    if !is_forbidden_zone(tab) {
                                        let _ = client.tap(tab, w, h);
                                        thread::sleep(Duration::from_millis(900));
                                    }
                                }
                                if let Some(pt) = act.action_point() {
                                    if !is_forbidden_zone(pt) {
                                        let _ = client.tap(pt, w, h);
                                        thread::sleep(Duration::from_millis(650));
                                        if matches!(act, MetaAction::NextStage | MetaAction::PrevStage) {
                                            if let Ok(after_img) = capture_frame(&client) {
                                                if let Some(title) = ocr::read_carousel_title(&after_img) {
                                                    if cfg.is_ignored_stage(&title) {
                                                        let undo = if act == MetaAction::NextStage {
                                                            NormPoint { x: 0.16, y: 0.40 }
                                                        } else {
                                                            NormPoint { x: 0.84, y: 0.40 }
                                                        };
                                                        println!("  [meta] OCR saw ignored stage '{title}' -> reverting");
                                                        let _ = client.tap(undo, w, h);
                                                        thread::sleep(Duration::from_millis(600));
                                                    } else {
                                                        println!("  [meta] stage now '{title}'");
                                                        meta_agent.record_cursor_move(act);
                                                        if catalog.mark_stage_unlocked(&title, None) {
                                                            let _ = catalog.save(&catalog_path);
                                                            println!("  [catalog] updated unlocked stage '{title}'");
                                                        }
                                                    }
                                                }
                                            }
                                        } else if matches!(act, MetaAction::NextVehicle | MetaAction::PrevVehicle) {
                                            meta_agent.record_cursor_move(act);
                                        }
                                        // Real purchase check: coins MUST actually decrease (zero animation false positives).
                                        if let (Some(before_c), Ok(after_img)) = (coins_before, capture_frame(&client)) {
                                            let after_c = ocr::read_coin_balance(&after_img);
                                            if let Some(ac) = after_c {
                                                last_coins_balance = Some(ac);
                                                if ac < before_c {
                                                    meta_purchase_verified = true;
                                                    println!(
                                                        "  [meta] REAL purchase verified! coins {before_c} -> {ac} (spent {})",
                                                        before_c - ac
                                                    );
                                                    if catalog.record_upgrade(meta_agent.vehicle_cursor.max(0) as usize, act) {
                                                        let _ = catalog.save(&catalog_path);
                                                        println!("  [catalog] recorded {} upgrade -> saved catalog.json", act.label());
                                                    }
                                                } else {
                                                    println!("  [meta] no purchase yet (coins still {ac})");
                                                }
                                                if let Some(s) = catalog.next_affordable_stage(ac) {
                                                    println!("  [catalog] affordable stage unlock available: {} ({} coins)", s.name, s.cost.unwrap_or(0));
                                                }
                                                if let Some(v) = catalog.next_affordable_vehicle(ac) {
                                                    println!("  [catalog] affordable vehicle unlock available: {} ({} coins)", v.name, v.cost.unwrap_or(0));
                                                }
                                            }
                                        }
                                    }
                                }
                                continue;
                            }
                            start_attempts += 1;
                            if start_attempts > 2 {
                                // OCR-guided carousel escape: read the visible tile title and step directly
                                // back toward unlocked starter items instead of blindly sweeping past them.
                                let title = ocr::read_carousel_title(&frame)
                                    .unwrap_or_default()
                                    .to_uppercase();
                                let step_right = title.contains("FAST BIKE")
                                    || title.contains("GARAGE")
                                    || title.contains("MORE FROM");
                                let (tab_name, tab_pt) = if title.contains("COUNTRYSIDE") || title.contains("HILL CLIMBER") {
                                    // Current tab is already on a starter item, so switch to the other tab.
                                    if locked_escape_step % 2 == 0 {
                                        ("STAGE", NormPoint { x: 0.36, y: 0.68 })
                                    } else {
                                        ("VEHICLE", NormPoint { x: 0.50, y: 0.68 })
                                    }
                                } else if locked_escape_step % 2 == 0 {
                                    ("VEHICLE", NormPoint { x: 0.50, y: 0.68 })
                                } else {
                                    ("STAGE", NormPoint { x: 0.36, y: 0.68 })
                                };
                                let (dir_name, dir_pt) = if step_right {
                                    ("right", NormPoint { x: 0.84, y: 0.40 })
                                } else {
                                    ("left", NormPoint { x: 0.16, y: 0.40 })
                                };
                                println!(
                                    "  [nav] locked item ('{title}') -> {tab_name} tab + step {dir_name} ({:.2}, {:.2})",
                                    dir_pt.x, dir_pt.y
                                );
                                let _ = client.tap(tab_pt, w, h);
                                thread::sleep(Duration::from_millis(650));
                                let _ = client.tap(dir_pt, w, h);
                                thread::sleep(Duration::from_millis(650));
                                locked_escape_step += 1;
                                start_attempts = 0;
                                continue;
                            }
                            if !is_forbidden_zone(cfg.start_button) {
                                println!("  [nav] MENU -> tapping START ({:.3}, {:.3})", cfg.start_button.x, cfg.start_button.y);
                                let _ = client.tap(cfg.start_button, w, h);
                            }
                            thread::sleep(Duration::from_millis(1200));
                        }
                        GameScreen::Unknown => {
                            unknown_streak += 1;
                            save_if_novel_screen(&frame, &feat.signature, &mut seen_unknown_sigs, &discover_dir);
                            let txt = ocr::ocr_full_frame(&frame).unwrap_or_default().to_uppercase();
                            if let Some(bought) = try_handle_coin_modal_ocr(
                                &frame,
                                &txt,
                                &client,
                                w,
                                h,
                                &mut last_coins_balance,
                            ) {
                                if bought {
                                    meta_purchase_verified = true;
                                }
                                unknown_streak = 0;
                                continue;
                            }
                            if txt.contains("PAUSED") && txt.contains("RESUME") {
                                let resume_pt = NormPoint { x: 0.50, y: 0.28 };
                                println!("  [nav] UNKNOWN OCR saw PAUSED -> tapping RESUME ({:.2}, {:.2})", resume_pt.x, resume_pt.y);
                                let _ = client.tap(resume_pt, w, h);
                                thread::sleep(Duration::from_millis(500));
                                unknown_streak = 0;
                            } else if txt.contains("EXIT?") || (txt.contains("EXIT") && txt.contains("YES") && txt.contains("NO")) {
                                let no_pt = NormPoint { x: 0.60, y: 0.58 };
                                println!("  [nav] UNKNOWN OCR saw EXIT? -> tapping NO ({:.2}, {:.2})", no_pt.x, no_pt.y);
                                let _ = client.tap(no_pt, w, h);
                                thread::sleep(Duration::from_millis(500));
                                unknown_streak = 0;
                            } else if txt.contains("OUT OF FUEL") || txt.contains("DRIVER DOWN") {
                                println!("  [nav] UNKNOWN OCR saw GAME_OVER -> tapping CONTINUE");
                                let _ = client.tap(continue_pt, w, h);
                                thread::sleep(Duration::from_millis(900));
                                unknown_streak = 0;
                            } else if unknown_streak < 2 {
                                // Wait 1 frame first so transitions/animations settle instead of spamming BACK.
                                println!("  [nav] UNKNOWN screen -> waiting for animation to settle");
                                thread::sleep(Duration::from_millis(800));
                            } else {
                                println!("  [nav] UNKNOWN screen persists -> pressing BACK safely (no ad taps)");
                                let _ = client.press_back();
                                thread::sleep(Duration::from_millis(800));
                                unknown_streak = 0;
                            }
                        }
                    }
                }
                if !ready {
                    eprintln!("[ep {ep_num}] Could not reach RACING screen; stopping.");
                    break;
                }

                // Briefly boost exploration when driving a brand-new / low-run (vehicle, stage) combo
                // so the CNN adapts to new terrain & physics instead of overfitting to Countryside.
                if meta_agent.current_combo_runs() < 3 {
                    let target_eps = 0.25f32;
                    if use_cnn && cnn_agent.epsilon < target_eps {
                        cnn_agent.epsilon = target_eps;
                        println!("  [adapt] new combo {} -> boosted eps to {target_eps:.2}", meta_agent.current_combo());
                    } else if !use_cnn && agent.epsilon < target_eps {
                        agent.epsilon = target_eps;
                        println!("  [adapt] new combo {} -> boosted eps to {target_eps:.2}", meta_agent.current_combo());
                    }
                }

                // 2. Drive the episode with the DQN/CNN.
                let mut prev_action: usize = Action::Coast as usize;
                let mut prev_sig: Option<[f32; 64]> = None;
                let mut prev_state: Option<[f32; 21]> = None;
                let mut prev_cnn_obs: Option<CnnObs> = None;
                let mut prev_cnn_patch: Option<[f32; cnn::IMG_LEN]> = None;
                let mut prev_fuel_ratio: Option<f32> = None;
                let mut prev_progress: Option<f32> = None;
                let mut live_coins: Option<u32> = None;
                let mut live_gems: Option<u32> = None;
                let mut run_coins_earned = 0u32;
                let mut run_gems_earned = 0u32;
                let mut prev_pitch: Option<f32> = None;
                let mut cumulative_rot = 0.0f32;
                let mut flips_count = 0u32;
                let mut air_steps = 0u32;
                let mut non_race_streak = 0u32;
                let mut total_reward = 0.0f32;
                let mut motion_sum = 0.0f32;
                let mut last_fuel = 1.0f32;
                let mut fuel_zero_streak = 0u32;
                let mut last_valid_rpm = 0.0f32;
                let mut rpm_zero_streak = 0u32;
                let mut steps_done = 0usize;
                let mut last_loss = 0.0f32;
                let mut end_stats = ocr::EndRunStats::default();
                let mut zero_motion_streak = 0u32;
                let mut left_game_abort = false;
                let mut shell = client.open_shell().ok();
                let mut held_pedal: Option<(Action, Instant)> = None;

                for step in 1..=max_steps {
                    let t0 = Instant::now();
                    // Check foreground game activity on step 1, every 10 steps, or immediately if frozen.
                    if step == 1 || step % 10 == 0 || zero_motion_streak >= 3 {
                        if let Ok(in_game) = client.is_package_in_foreground(&cfg.package_name) {
                            if !in_game {
                                println!("  [ad-guard] left {} during race -> aborting episode & pressing BACK", cfg.package_name);
                                let _ = client.press_back();
                                left_game_abort = true;
                                break;
                            }
                        }
                    }
                    let frame = match capture_frame(&client) {
                        Ok(img) => img,
                        Err(e) => {
                            eprintln!("[ep {ep_num} step {step}] capture error: {e}");
                            break;
                        }
                    };
                    let mut feat = vision::extract_features(&frame, &cfg, prev_sig.as_ref());
                    // Debounce transient single-frame HUD flickers (fuel=0.00 / rpm=0.00 while still driving).
                    if feat.fuel_ratio <= 0.005 {
                        fuel_zero_streak += 1;
                        if fuel_zero_streak < 3 && last_fuel > 0.02 {
                            feat.fuel_ratio = last_fuel;
                        }
                    } else {
                        fuel_zero_streak = 0;
                        last_fuel = feat.fuel_ratio;
                    }
                    if feat.rpm_norm <= 0.005 {
                        rpm_zero_streak += 1;
                        if rpm_zero_streak < 3 && last_valid_rpm > 0.01 {
                            feat.rpm_norm = last_valid_rpm;
                        }
                    } else {
                        rpm_zero_streak = 0;
                        last_valid_rpm = feat.rpm_norm;
                    }
                    let state = feat.to_state_vec(prev_action);
                    let cnn_obs = if use_cnn {
                        let curr_patch = vision::extract_cnn_patch(&frame);
                        let prev_patch = prev_cnn_patch.unwrap_or(curr_patch);
                        prev_cnn_patch = Some(curr_patch);
                        let hud = [
                            feat.fuel_ratio,
                            if Action::from_index(prev_action).is_gas() { 1.0 } else { 0.0 },
                            if Action::from_index(prev_action).is_brake() { 1.0 } else { 0.0 },
                            feat.checkpoint_progress,
                            (feat.air_height * 4.0).clamp(0.0, 1.0),
                            (feat.motion_score * 10.0).clamp(0.0, 1.0),
                        ];
                        Some(CnnObs::from_stacked(&prev_patch, &curr_patch, hud))
                    } else {
                        None
                    };
                    prev_sig = Some(feat.signature);
                    if feat.motion_score < 0.010 && feat.fuel_ratio <= 0.01 {
                        zero_motion_streak += 1;
                    } else {
                        zero_motion_streak = 0;
                    }

                    // Strict episode-end check: end on MENU or OCR-confirmed GAME_OVER / ad modal
                    // (never split a single drive into multiple episodes on transient flashes).
                    let is_terminal = matches!(
                        feat.screen,
                        GameScreen::GameOver | GameScreen::PopupAdOffer | GameScreen::Menu
                    );
                    if is_terminal {
                        non_race_streak += 1;
                    } else {
                        non_race_streak = 0;
                    }
                    let mut done = false;
                    if zero_motion_streak >= 10 {
                        println!("  [nav] screen frozen (fuel=0, mot<0.010 for 10 steps) -> ending drive safely");
                        done = true;
                    } else if non_race_streak >= 2 {
                        let confirmed = if feat.screen == GameScreen::Menu {
                            true
                        } else {
                            let check_txt = ocr::ocr_full_frame(&frame).unwrap_or_default().to_uppercase();
                            check_txt.contains("OUT OF FUEL")
                                || check_txt.contains("DRIVER DOWN")
                                || check_txt.contains("TOUCH TO CONTINUE")
                                || check_txt.contains("RECORD")
                                || check_txt.contains("BONUS REWARD")
                                || check_txt.contains("SECOND CHANCE")
                                || check_txt.contains("GET REVIVED")
                                || check_txt.contains("SHORT VIDEO")
                                || check_txt.contains("COMMERCIAL BREAK")
                                || check_txt.contains("SHARE")
                        };
                        if confirmed {
                            done = true;
                        } else {
                            // Transient pixel glitch mid-drive — keep driving!
                            non_race_streak = 0;
                        }
                    }

                    if done {
                        // Dismiss SECOND CHANCE! overlay first so we OCR the real OUT OF FUEL / DRIVER DOWN summary.
                        if feat.screen == GameScreen::PopupAdOffer {
                            let _ = client.tap(NormPoint { x: 0.710, y: 0.130 }, w, h);
                            thread::sleep(Duration::from_millis(1800));
                        } else {
                            thread::sleep(Duration::from_millis(1500));
                        }
                        for attempt in 0..2 {
                            let summary_frame = capture_frame(&client).unwrap_or_else(|_| frame.clone());
                            if let Ok(raw_text) = ocr::ocr_full_frame(&summary_frame) {
                                let parsed = ocr::parse_end_of_run_stats(&raw_text);
                                if parsed.distance_m.is_some()
                                    || parsed.coins.is_some()
                                    || parsed.diamonds.is_some()
                                {
                                    end_stats = parsed;
                                }
                            }
                            if end_stats.distance_m.is_some()
                                && (end_stats.coins.is_some() || end_stats.diamonds.is_some())
                            {
                                break;
                            }
                            if attempt == 0 {
                                thread::sleep(Duration::from_millis(1200));
                            }
                        }
                        if end_stats.distance_m.is_some()
                            || end_stats.coins.is_some()
                            || end_stats.diamonds.is_some()
                        {
                            println!(
                                "  [stats] dist={:?}m coins={:?} diamonds={:?} flips={:?} back_flips={:?} air={:?}",
                                end_stats.distance_m,
                                end_stats.coins,
                                end_stats.diamonds,
                                end_stats.flips,
                                end_stats.back_flips,
                                end_stats.air_time
                            );
                        }
                    }

                    // Track air time and full pitch flips (rewarded in step reward!).
                    let mut flip_bonus = 0.0f32;
                    if feat.car_detected && feat.air_height > 0.03 {
                        air_steps += 1;
                    }
                    if feat.car_detected {
                        if let Some(pp) = prev_pitch {
                            let mut delta = feat.car_pitch - pp;
                            while delta > std::f32::consts::PI {
                                delta -= 2.0 * std::f32::consts::PI;
                            }
                            while delta < -std::f32::consts::PI {
                                delta += 2.0 * std::f32::consts::PI;
                            }
                            cumulative_rot += delta;
                            if cumulative_rot.abs() >= std::f32::consts::TAU * 0.65 {
                                flips_count += 1;
                                flip_bonus = 3.0;
                                cumulative_rot = 0.0;
                                println!("  [stunt] FLIP detected! (total={flips_count})");
                            }
                        }
                        prev_pitch = Some(feat.car_pitch);
                    }

                    // Track live coin/diamond deltas directly from separate in-race HUD ROIs every 12 steps
                    // using the persistent OCR worker (prevents coins/diamonds row swaps when one row is missed).
                    let mut live_coin_bonus = 0.0f32;
                    let mut live_gem_bonus = 0.0f32;
                    if feat.screen == GameScreen::Racing && (step == 1 || step % 12 == 0) {
                        let coin_roi = config::NormRect { x: 0.045, y: 0.075, w: 0.14, h: 0.08 };
                        let gem_roi = config::NormRect { x: 0.045, y: 0.165, w: 0.11, h: 0.085 };
                        if let Ok(coin_txt) = ocr::ocr_roi(&frame, coin_roi) {
                            if let Some(c) = ocr::parse_ocr_int(&coin_txt) {
                                if let Some(pc) = live_coins {
                                    if c > pc && (c - pc) <= 5000 {
                                        let dc = c - pc;
                                        run_coins_earned += dc;
                                        live_coin_bonus = dc as f32 * 0.02;
                                        println!("  [reward] +{dc} coins (HUD {pc} -> {c})");
                                    }
                                }
                                live_coins = Some(c);
                            }
                        }
                        if let Ok(gem_txt) = ocr::ocr_roi(&frame, gem_roi) {
                            if let Some(g) = ocr::parse_ocr_int(&gem_txt) {
                                if let Some(pg) = live_gems {
                                    if g > pg && (g - pg) <= 50 {
                                        let dg = g - pg;
                                        run_gems_earned += dg;
                                        live_gem_bonus = dg as f32 * 1.5;
                                        println!("  [reward] +{dg} gems (HUD {pg} -> {g})");
                                    }
                                }
                                live_gems = Some(g);
                            }
                        }
                    }

                    if let Some(ps) = prev_state {
                        let reward = if done {
                            // Real post-run reward from OCR distance plus any coins/diamonds not already credited mid-run.
                            let d_r = end_stats.distance_m.unwrap_or(0) as f32 * 0.05;
                            let extra_c = end_stats.coins.unwrap_or(0).saturating_sub(run_coins_earned);
                            let extra_g = end_stats.diamonds.unwrap_or(0).saturating_sub(run_gems_earned);
                            let c_r = extra_c as f32 * 0.02;
                            let g_r = extra_g as f32 * 1.5;
                            let terminal_penalty = if end_stats.driver_down { -3.0 } else { -1.0 };
                            d_r + c_r + g_r + terminal_penalty
                        } else {
                            // Dense progress signals: live HUD coins/gems, fuel pickups, forward checkpoint delta, air/flips, stall penalty.
                            let fuel_pickup = match prev_fuel_ratio {
                                Some(pf) if pf > 0.05 && feat.fuel_ratio > 0.65 && (feat.fuel_ratio - pf) > 0.20 => {
                                    println!("  [reward] FUEL pickup ({pf:.2} -> {:.2}) +2.5", feat.fuel_ratio);
                                    2.5
                                }
                                _ => 0.0,
                            };
                            let progress_bonus = match prev_progress {
                                Some(pp) => {
                                    let dp = feat.checkpoint_progress - pp;
                                    if dp > 0.0 && dp < 0.25 { dp * 15.0 } else { 0.0 }
                                }
                                None => 0.0,
                            };
                            let stall_penalty = if feat.motion_score < 0.008 { -0.08 } else { 0.0 };
                            let gas_bonus = if Action::from_index(prev_action).is_gas() { 0.02 } else { 0.0 };
                            let air_bonus = if feat.air_height > 0.03 { 0.08 } else { 0.0 };
                            feat.motion_score * 1.5
                                + live_coin_bonus
                                + live_gem_bonus
                                + fuel_pickup
                                + progress_bonus
                                + gas_bonus
                                + air_bonus
                                + flip_bonus
                                + stall_penalty
                                - 0.02
                        };
                        total_reward += reward;
                        motion_sum += feat.motion_score;
                        if use_cnn {
                            if let (Some(po), Some(co)) = (prev_cnn_obs.take(), cnn_obs.clone()) {
                                cnn_agent.push(CnnTransition {
                                    state: po,
                                    action: prev_action,
                                    reward,
                                    next_state: co,
                                    done,
                                });
                                last_loss = cnn_agent.train_batch(8);
                            }
                        } else {
                            agent.push(Transition {
                                state: ps,
                                action: prev_action,
                                reward,
                                next_state: state,
                                done,
                            });
                            last_loss = agent.train_batch(16);
                        }
                    }

                    if done {
                        println!(
                            "  [ep {ep_num} step {step}] ended ({}) | dist={:?}m coins={:?} gems={:?} | r_tot={total_reward:+.2} | flips={flips_count} | air={air_steps} | loss={last_loss:.4}",
                            feat.screen.name(),
                            end_stats.distance_m,
                            end_stats.coins,
                            end_stats.diamonds
                        );
                        break;
                    }

                    let action = if use_cnn {
                        cnn_agent.select_action(cnn_obs.as_ref().unwrap())
                    } else {
                        agent.select_action(&state)
                    };
                    let input_res = match action {
                        Action::GasHold | Action::BrakeHold => {
                            let pt = if action == Action::GasHold {
                                cfg.gas_pedal
                            } else {
                                cfg.brake_pedal
                            };
                            let already_holding = matches!(
                                held_pedal,
                                Some((held_act, since)) if held_act == action && since.elapsed() < Duration::from_millis(1500)
                            );
                            if already_holding {
                                Ok(())
                            } else {
                                let sent = if let Some(ref mut sh) = shell {
                                    sh.start_hold(pt, w, h, 2200).is_ok()
                                } else {
                                    false
                                };
                                if sent {
                                    held_pedal = Some((action, Instant::now()));
                                    Ok(())
                                } else {
                                    shell = client.open_shell().ok();
                                    held_pedal = Some((action, Instant::now()));
                                    if let Some(ref mut sh) = shell {
                                        sh.start_hold(pt, w, h, 2200)
                                    } else {
                                        client.hold(pt, w, h, 2200)
                                    }
                                }
                            }
                        }
                        Action::GasTap | Action::BrakeTap => {
                            let pt = if action == Action::GasTap {
                                cfg.gas_pedal
                            } else {
                                cfg.brake_pedal
                            };
                            held_pedal = None;
                            let sent = if let Some(ref mut sh) = shell {
                                sh.tap_pulse(pt, w, h, 85).is_ok()
                            } else {
                                false
                            };
                            if sent {
                                Ok(())
                            } else {
                                shell = client.open_shell().ok();
                                client.hold(pt, w, h, 85)
                            }
                        }
                        Action::Coast => {
                            if held_pedal.take().is_some() {
                                if let Some(ref mut sh) = shell {
                                    let _ = sh.release();
                                }
                            }
                            Ok(())
                        }
                    };
                    if let Err(e) = input_res {
                        eprintln!("[ep {ep_num} step {step}] input error: {e}");
                        break;
                    }

                    prev_state = Some(state);
                    prev_cnn_obs = cnn_obs;
                    prev_fuel_ratio = Some(feat.fuel_ratio);
                    prev_progress = Some(feat.checkpoint_progress);
                    prev_action = action as usize;
                    last_fuel = feat.fuel_ratio;
                    steps_done = step;

                    if step % 10 == 0 || step == 1 {
                        println!(
                            "  ep {ep_num:2} | step {step:3} | {:5} | fuel={:.2} | rpm={:.2} | mot={:.3} | r={:+.2} | {}ms",
                            action.name(),
                            feat.fuel_ratio,
                            feat.rpm_norm,
                            feat.motion_score,
                            total_reward,
                            t0.elapsed().as_millis()
                        );
                    }
                }

                // Always release any held pedal when leaving the driving loop (done, abort, or error).
                if let Some(ref mut sh) = shell {
                    let _ = sh.release();
                }

                // 3. Persist weights & episode metrics (skip junk aborted ad-redirect episodes).
                if left_game_abort {
                    println!("  [ad-guard] discarded aborted ad-redirect episode");
                    continue;
                }
                let next_eps = if use_cnn {
                    cnn_agent.episodes_done = ep_num;
                    cnn_agent.epsilon = (cnn_agent.epsilon * epsilon_decay).max(epsilon_min);
                    if let Err(e) = cnn_agent.save(&weights) {
                        eprintln!("[ep {ep_num}] failed to save CNN weights: {e}");
                    }
                    cnn_agent.epsilon
                } else {
                    agent.episodes_done = ep_num;
                    agent.epsilon = (agent.epsilon * epsilon_decay).max(epsilon_min);
                    if let Err(e) = agent.save(&weights) {
                        eprintln!("[ep {ep_num}] failed to save weights: {e}");
                    }
                    agent.epsilon
                };
                let dur = ep_start.elapsed().as_secs_f32();
                let mean_motion = if steps_done > 0 {
                    motion_sum / steps_done as f32
                } else {
                    0.0
                };
                let final_coins = end_stats.coins.or(if run_coins_earned > 0 { Some(run_coins_earned) } else { None });
                let final_gems = end_stats.diamonds.or(if run_gems_earned > 0 { Some(run_gems_earned) } else { None });
                meta_agent.record_run_stats(end_stats.distance_m, final_coins, final_gems, dur);
                if ep_num % 5 == 0 {
                    if let Some((best_combo, cpm, best_d)) = meta_agent.best_earning_combo() {
                        println!("  [strategy] best earner: {best_combo} ({cpm:.0} coins/min, best={best_d}m)");
                    }
                }
                if let Some(act) = chosen_meta {
                    let verified_bonus = if meta_purchase_verified { 0.40 } else { 0.0 };
                    let meta_score = (total_reward / dur.max(1.0)) + verified_bonus;
                    meta_agent.update(act, meta_score);
                    if let Err(e) = meta_agent.save(&meta) {
                        eprintln!("[ep {ep_num}] failed to save meta state: {e}");
                    }
                }
                if let Err(e) = append_episode_log(
                    &log,
                    ep_num,
                    steps_done,
                    total_reward,
                    mean_motion,
                    last_fuel,
                    end_stats.distance_m,
                    final_coins,
                    final_gems,
                    next_eps,
                    dur,
                ) {
                    eprintln!("[ep {ep_num}] failed to write log: {e}");
                }
                println!(
                    "=== Episode {ep_num} ({ep_offset}/{ep_total_label}) | steps={steps_done} | total_r={total_reward:+.2} | mean_mot={mean_motion:.3} | next_eps={next_eps:.3} | {dur:.1}s ==="
                );
            }
    let _ = fs::metadata(&weights);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_clock_time;

    #[test]
    fn parses_12h_and_24h_until_times() {
        assert_eq!(parse_clock_time("22:30").unwrap(), (22, 30));
        assert_eq!(parse_clock_time("10:30pm").unwrap(), (22, 30));
        assert_eq!(parse_clock_time("10:30 PM").unwrap(), (22, 30));
        assert_eq!(parse_clock_time("12:00am").unwrap(), (0, 0));
        assert_eq!(parse_clock_time("12:15pm").unwrap(), (12, 15));
        assert_eq!(parse_clock_time("7am").unwrap(), (7, 0));
        assert!(parse_clock_time("25:00").is_err());
    }
}
