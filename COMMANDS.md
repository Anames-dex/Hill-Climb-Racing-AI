# Commands

Run these from **PowerShell** in the repo root with your Android emulator (e.g. BlueStacks 5 Android 11 64-bit) open and ADB enabled on `127.0.0.1:5555`.

The bridge runs in the background over ADB; the emulator window does not need focus.

## 1. Connect ADB

```powershell
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
& $adb connect 127.0.0.1:5555
```

If `adb` is already on your `PATH`, you can just run `adb connect 127.0.0.1:5555`.

## 2. Training

Runs resume automatically from `cnn_weights.json` + `cnn_weights.replay.bin` (or `dqn_weights.json`), `meta_state.json`, and `episodes.csv`.

```powershell
# Run with the CPU-only CNN (5-action Hold + Tap, 0% GPU, persistent replay.bin)
.\target\release\hcr_android_bridge.exe train --model cnn --episodes 20 --weights cnn_weights.json

# Run for a fixed duration in minutes
.\target\release\hcr_android_bridge.exe train --model cnn --minutes 30 --weights cnn_weights.json

# Run until a local wall-clock time (12h or 24h; rolls to tomorrow if passed)
.\target\release\hcr_android_bridge.exe train --model cnn --until 10:30pm --weights cnn_weights.json

# Or use the lighter 21-dim MLP DQN (default)
.\target\release\hcr_android_bridge.exe train --model dqn --episodes 20
```

When `--until` or `--minutes` is set, `--episodes` defaults to unlimited and the run stops cleanly after the episode in progress when the time limit is reached.

## 3. Stop training

Press **`Ctrl + C`** in the terminal. Progress is saved after every episode, so only the single interrupted episode is discarded.

## 4. Reset saved progress

```powershell
Remove-Item cnn_weights.json, cnn_weights.replay.bin, dqn_weights.json, meta_state.json, episodes.csv -ErrorAction SilentlyContinue
```

## 5. Diagnostics and calibration

```powershell
# Check connected devices and screen resolution
.\target\release\hcr_android_bridge.exe status

# Capture a frame and print detected screen, fuel, RPM, boost, coin, and progress
.\target\release\hcr_android_bridge.exe calibrate --out screen_check.png

# Test OCR parsing on a saved screenshot
.\target\release\hcr_android_bridge.exe ocr-test screen_check.png

# Launch Hill Climb Racing
.\target\release\hcr_android_bridge.exe launch

# Send a single input (coast | gas | brake | start | retry)
.\target\release\hcr_android_bridge.exe input gas
```

## 6. Rebuild and test

```powershell
cargo test
cargo build --release
```