# Security Policy

## Scope

This project runs entirely locally. It communicates only with an Android emulator or USB-connected Android device over ADB, reads local screenshots with built-in OS OCR (Windows Media OCR or Tesseract), and does not run a network server or collect telemetry.

## Safety guarantees

- The bridge avoids tapping ads, video-reward prompts, and real-money purchase screens.
- Only coin-only upgrade and unlock confirmations are allowed, verified by checking that the OCR coin balance decreases.
- It never modifies game binaries, saves, or APKs, and does not require root access.

## Reporting a vulnerability

If you find a bug that could cause unintended real-money interactions, bypass ad guards, or affect host security, please open a private security advisory on GitHub rather than a public issue with reproduction details.
