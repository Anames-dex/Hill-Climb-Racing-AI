# Contributing

Contributions, bug reports, and calibration configs for other Android resolutions are welcome.

## Before opening a pull request

1. Run the test suite and build in release mode:
   ```bash
   cargo test
   cargo build --release
   ```
2. Keep changes focused and free of compiler warnings.
3. Do not commit local runtime artifacts (`cnn_weights.json`, `dqn_weights.json`, `*.replay.bin`, `meta_state.json`, `episodes.csv`, `discovered_screens/`, or debug screenshots). These are already covered by `.gitignore`.
4. If you add or update OCR parsing rules, add a unit test in `src/ocr.rs` using the raw OCR text snippet.
5. If you add a screen-handling rule for an unrecognized modal or ad SDK activity, include the activity name or OCR marker and keep all forbidden tap zones (ads, video rewards, and real-money buttons) strictly blocked.

## Good areas to help with

- Calibration presets for non-16:9 Android devices and tablets.
- Live-verified unlock prices for `null` entries in `catalog.json`.
- Dual-pedal support for vehicles with special thruster mechanics (see `VEHICLES.md`).
- Higher-level curriculum or multi-map generalization strategies.
