# Hill Climb Racing AI

A Rust tool that plays *Hill Climb Racing* on an **Android emulator** (or a physical Android phone over USB) via ADB, reads the screen directly, and trains a two-layer reinforcement learning agent in the background.

It exists because the Windows desktop build of *Hill Climb Racing* is a Microsoft Store (UWP) package whose save is tied to your user account. Running against an isolated Android emulator keeps your Windows save completely untouched, needs no root, and does not require the emulator window to stay focused.

![Trained CNN agent driving in Countryside](docs/demo.gif)

## What it actually does

- Captures frames over `adb exec-out screencap` (raw uncompressed RGBA, falling back to PNG).
- Detects the current game screen (`RACING`, `MENU`, `GAME_OVER`, `POPUP_AD_OFFER`, or `UNKNOWN`).
- Drives each run with either a **2-frame stacked CPU-only CNN** (`src/cnn.rs`, `64×36×2`, `16,045` params, 0% GPU) or a **21-input MLP DQN** (`src/dqn.rs`), both using Adam, Huber loss, experience replay (`2048` RAM / `1024` persisted binary `*.replay.bin` for CNN), and soft target updates.
- Uses a **5-action Hold + Tap control space** (`COAST`, `GAS_T`, `GAS_H`, `BRK_T`, `BRK_H`): `GAS_H` / `BRK_H` hold continuously via exact PID tracking in a persistent `adb shell` pipe until the agent switches actions (~`242–342 ms/step`, ~3.4–4.1 Hz), while `GAS_T` / `BRK_T` send crisp `85 ms` tap pulses for feathering pitch.
- Tracks rewards directly from the current screen using a **persistent Windows OCR worker** (`src/ocr.rs`) with separate `coin_roi` / `gem_roi` mid-run HUD deltas, debounced fuel/RPM readings, fuel pickups, flips, air time, and `SECOND CHANCE!`-dismissed end-of-run summary OCR (`DRIVER DOWN` `-3.0` vs. `OUT OF FUEL` `-1.0`).
- Between runs, a **UCB1 + staleness-bonus meta-agent** (`src/meta_agent.rs`) chooses safe coin-only Garage actions (upgrades, vehicles, stages) and verifies purchases by checking that the OCR coin balance actually dropped.
- Avoids ads, video-reward popups (`BONUS REWARD!`, `SECOND CHANCE!`, promo modals), and real-money purchases by dismissing modals via `X` or Android `BACK`, handling `PAUSED → RESUME` and `EXIT? → NO`, hard-blocking forbidden tap regions (`y=0.66..0.95` center + bottom banner), rejecting both external redirects and in-process ad SDK activities (`AudienceNetworkActivity`, `AdActivity`, etc.) via `mCurrentFocus`, ending cleanly if returned to `MENU`, force-restarting HCR if stuck on an unskippable ad, and reverting if the stage carousel lands on an ignored map/event.

```text
Android emulator / device (isolated save)
   ▲  ADB continuous holds / taps / BACK │  raw screencap frames
   │  (no window focus required)         ▼
hcr_android_bridge (Rust)
   ├── adb.rs          device control, PID-tracked hold shell, raw capture, ad-SDK focus guard
   ├── vision.rs       screen state, fuel, terrain, car/pitch, gauges, coins, 64x36 patch
   ├── ocr.rs          persistent Windows OCR worker (or tesseract on Linux) + stat parsers
   ├── cnn.rs          64x36x2 -> Conv8 -> Conv16 -> AvgPool -> FC32 -> 5 (CPU-only, Adam, replay.bin)
   ├── dqn.rs          21 -> 32 -> 32 -> 5 Q-network, Adam, persisted replay tail
   ├── meta_agent.rs   between-episode upgrade / vehicle / stage selection
   └── config.rs       normalized [0..1] layout and ignored_stages list
```

## Setup Guide

### 1. Prerequisites
- **Rust toolchain** (`cargo` and `rustc`): install via [rustup.rs](https://rustup.rs/).
- **ADB (`platform-tools`)**: install the Android SDK platform-tools (or use your emulator's built-in ADB). On Windows, the bridge automatically checks `%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe` and `%ANDROID_HOME%\platform-tools\adb.exe` before falling back to `adb` on `PATH`.
- **OCR backend:**
  - **Windows 10/11:** uses the built-in `Windows.Media.Ocr.OcrEngine` (nothing extra to install).
  - **Linux (including Arch):** install Tesseract:
    ```bash
    sudo pacman -S tesseract tesseract-data-eng
    ```

### 2. Emulator setup (BlueStacks 5 recommended on Windows)
1. Enable hardware virtualization in BIOS/UEFI (**SVM Mode** on AMD, **VT-x** on Intel).
2. Install **BlueStacks 5**.
3. Open **BlueStacks Multi-Instance Manager** and create a **Fresh instance** using **Android 11 (64-bit)** or **Pie 64-bit**. *(Avoid the older 32-bit Android 7 `Nougat32` image; its `adbd` tends to stall in `offline` mode.)*
4. Inside that instance:
   - Open **Settings → Advanced** and turn **Enable Android Debug Bridge (ADB)** on (note the port, usually `5555`).
   - Optionally disable BlueStacks ads/banners under **Settings → Preferences**.
   - Install **Hill Climb Racing** from the Google Play Store.
   - Launch it once so it starts in landscape mode (default calibration assumes `1600×900`, though coordinates are normalized to `[0..1]`).

*(A physical Android phone with **USB Debugging** enabled works too; just skip BlueStacks and plug it in.)*

### 3. Build and test

```powershell
cargo test
cargo build --release
```

### 4. Connect and calibrate

```powershell
# Connect to BlueStacks (replace port if yours differs)
adb connect 127.0.0.1:5555

# Verify the device shows up and is online
.\target\release\hcr_android_bridge.exe status

# Capture a frame and inspect detected screen / HUD metrics
.\target\release\hcr_android_bridge.exe calibrate
```

If you use a different aspect ratio or resolution, adjust the normalized `[0..1]` points and ROIs in `android_bridge.json`. You can test OCR parsing on any saved screenshot with:

```powershell
.\target\release\hcr_android_bridge.exe ocr-test screen_check.png
```

## Running training

Progress saves at the end of every episode to `cnn_weights.json` / `cnn_weights.replay.bin` (or `dqn_weights.json`), `meta_state.json`, and `episodes.csv`. Re-running `train` resumes from where it stopped.

```powershell
# Run 20 episodes with the CPU-only CNN (default 5-action Hold + Tap)
.\target\release\hcr_android_bridge.exe train --model cnn --episodes 20 --weights cnn_weights.json

# Run for 30 minutes (unlimited episodes; finishes the current run cleanly)
.\target\release\hcr_android_bridge.exe train --model cnn --minutes 30 --weights cnn_weights.json

# Run until a local wall-clock time (12h or 24h; rolls to tomorrow if passed)
.\target\release\hcr_android_bridge.exe train --model cnn --until 10:30pm --weights cnn_weights.json
```

Press **`Ctrl + C`** to stop early. All completed episodes are already saved. See [COMMANDS.md](COMMANDS.md) for the full list of commands and reset steps.

## Benchmarks (Hill Climber / Countryside, CPU-only CNN)

Measured on BlueStacks 5 (`Rvc64`, Android 11 64-bit, `1600×900`, 2 CPU cores / 3 GB RAM / 30 FPS cap) with the 16,045-param CNN running at **`~231–350 ms/step`** (~3–4 Hz, 0% GPU):

![Training progression chart](docs/learning_curve.svg)

| Phase | Logged runs | Avg Reward | Avg Distance | Max Distance | Avg Coins | Mean Motion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ep 1–20` (early)* | 32 | `+9.26` | `62.6 m` | `311 m` | `48` | `0.0241` |
| `ep 21–40` (mid) | 20 | `+33.03` | `141.4 m` | `360 m` | `940` | `0.0332` |
| `ep 41–60` (late) | 20 | `+50.14` | `206.4 m` | `360 m` | `1,087` | `0.0413` |
| `ep 61–83` (final) | 23 | `+54.52` | `231.6 m` | `391 m` | `1,282` | `0.0415` |

*\*`ep 1–20` includes 12 earlier 3-action `70 ms` tap baseline rows (`avg_dist=46.2 m`, `avg_r=+11.46`) retained in `episodes.csv` before resetting to the 5-action Hold + Tap policy.*

- **5.9× higher average reward** (`+9.26` → `+54.52`) and **3.7× farther average distance** (`62.6 m` → `231.6 m`).
- **Peak distance:** `391 m` (surpassing the earlier `244 m` human-assisted high score by `+147 m`).
- **Peak earning rate:** `4,978 coins/min` logged during the final `ep 79–83` run (`eps: 0.095 → 0.082`, exit code `0`, zero hangs, zero ad clicks).
- **Verified autonomous upgrades:** `UPGRADE_TIRES` (`4,000`), `UPGRADE_SPECIAL` / `4WD` (`9,000`), and additional upgrades verified via real OCR coin drops while blocking `GET COINS` real-money store modals.

## Project layout

```text
.gitignore
README.md
COMMANDS.md            Copy-paste CLI commands
VEHICLES.md            Notes on HCR1 vehicle shapes, colors, and dual-pedal mechanics
Cargo.toml / Cargo.lock
android_bridge.json    Normalized coordinates, package name, and ignored_stages
src/
  main.rs              CLI, episode loop, ad/stage safety guards
  adb.rs               ADB wrapper, PID-tracked hold shell, raw RGBA screencap, ad-SDK focus guard
  vision.rs            Screen classifier, fuel bar, terrain edge, car/pitch, gauges, coins
  ocr.rs               Persistent Windows OCR worker / Tesseract wrapper and stat parsers
  cnn.rs               CPU-only 2-frame stacked CNN (16,045 params, Adam, Huber, replay.bin)
  dqn.rs               21-dim DQN with 5-action Hold + Tap, Adam, soft target updates
  meta_agent.rs        UCB1 + staleness-bonus progression agent, coins/min, GameCatalog integration
  config.rs            Config struct and ignored_stages matcher
catalog.json           Allowed HCR1 roster (40 vehicles, 36 stages), unlock costs, upgrade tracking
```

## Ignored files and how to recreate them

Nothing required to build or run the project is missing from git. Everything listed in `.gitignore` is generated locally:

| Path | What it is | How to recreate |
| :--- | :--- | :--- |
| `target/` | Compiled Rust binaries and build cache | `cargo build --release` |
| `cnn_weights.json` / `dqn_weights.json` | Saved model weights, `epsilon`, and `episodes_done` (plus last 512 replay transitions for DQN) | Created automatically by `train --model cnn` / `dqn` |
| `*.replay.bin` | Compact binary `u8` replay buffer (latest `1024` CNN transitions, ~9.5 MB) | Created and reloaded automatically by `train --model cnn` |
| `meta_state.json` | Saved UCB1 stats and per-`(vehicle, stage)` records | Created automatically by `train` |
| `episodes.csv` | Per-episode log (`steps`, `reward`, `motion`, `fuel`, `distance_m`, `coins`, `diamonds`, `epsilon`, `duration_s`) | Created automatically by `train` |
| `*.png` | Local calibration/debug screenshots | Created by `calibrate` |
| `discovered_screens/` | Unique `UNKNOWN` screens saved during navigation | Created automatically by `train` when an unfamiliar screen appears |

## Current limitations

- Control rate over ADB `screencap` is ~`242–342 ms/step` (~3.4–4.1 Hz), which limits fast twitch corrections compared to a human.
- Vision uses lightweight heuristics alongside the `64×36×2` CNN patch, so visually unusual maps (very low contrast, caves with ceilings, heavy foreground props) may need threshold tuning once unlocked.
- OCR accuracy depends on the game's stylized font and animation timing; if a stat isn't read cleanly on a given frame, it records `None` instead of crashing.
- Unlocking brand-new maps and vehicles via coin modals is wired up, though only upgrade purchases (`UPGRADE ?`) have been live-verified so far.
- The vehicle tracker prefers red chassis pixels first and falls back to a sky-contrast silhouette for other colors.
- `android_bridge.json` coordinates were calibrated at `1600×900` (16:9 landscape); non-16:9 displays may need minor tweaks.
- Dual-pedal special mechanics (such as Moonlander thrusters) are documented in [VEHICLES.md](VEHICLES.md) but not yet exposed as a separate action.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

Licensed under the [MIT License](LICENSE).
