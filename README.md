<div align="center">
  <img src="public/icons/icon128.png" width="88" alt="Auto Spatializer icon" />
  <h1>Auto Spatializer</h1>
  <p><strong>Local 2D-to-3D &amp; WebXR Chrome Extension powered by Depth Anything, WebGL2 Two-Layer Rendering, and WebGPU/WASM</strong></p>
  <p>Turn any web <code>&lt;video&gt;</code>, <code>&lt;img&gt;</code>, <code>&lt;canvas&gt;</code>, <code>&lt;svg&gt;</code>, or CSS background into stereoscopic 3D &mdash; 100% locally, without modifying host DOM or media streams.</p>

  <p>
    <a href="https://chromewebstore.google.com/detail/auto-spatializer-%E2%80%94-local/cdnfdpedhgepllbfikcohajmbfahnmgl"><img src="https://img.shields.io/badge/Chrome%20Web%20Store-Install%20Extension-4285F4?style=flat-square&logo=googlechrome&logoColor=white" alt="Install from Chrome Web Store" /></a>
    <img src="https://img.shields.io/badge/Manifest-V3%20(Split%20Incognito)-2563eb?style=flat-square" alt="Manifest V3 Split Incognito" />
    <img src="https://img.shields.io/badge/WebXR-OpenXR%20VR%20%7C%20AR%20Fallback-0ea5e9?style=flat-square" alt="WebXR Support" />
    <img src="https://img.shields.io/badge/Inference-Depth%20Anything%20V2%20%7C%20V3%20%7C%20MoGe--2-8b5cf6?style=flat-square" alt="Commercial Depth Models" />
    <img src="https://img.shields.io/badge/Compute-WebGPU%20%2B%20WASM%20SIMD-10b981?style=flat-square" alt="WebGPU and WASM SIMD" />
    <img src="https://img.shields.io/badge/Tracing-Perfetto%20(.pftrace)-f59e0b?style=flat-square" alt="Perfetto Traceable" />
    <img src="https://img.shields.io/badge/TypeScript-5.8-3178c6?style=flat-square" alt="TypeScript 5.8" />
    <img src="https://img.shields.io/badge/License-AGPL--3.0%20%7C%20Commercial-22c55e?style=flat-square" alt="License: AGPL-3.0 or Commercial" />
  </p>

  <p>
    <a href="https://chromewebstore.google.com/detail/auto-spatializer-%E2%80%94-local/cdnfdpedhgepllbfikcohajmbfahnmgl">Chrome Web Store</a> &middot;
    <a href="#screenshots">Screenshots</a> &middot;
    <a href="#features">Features</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="#how-it-works">How It Works</a> &middot;
    <a href="#platform--webxr-support">Platforms</a> &middot;
    <a href="#perfetto-tracing--profiling">Perfetto</a> &middot;
    <a href="#verification--benchmarks">Benchmarks</a> &middot;
    <a href="#release-process">Release</a> &middot;
    <a href="#security--privacy">Security</a> &middot;
    <a href="#license">License</a> &middot;
    <a href="docs/depth-spatialization-overview.md">Depth Overview</a> &middot;
    <a href="docs/video-upscaling-overview.md">Upscaling Overview</a> &middot;
    <a href="ARCHITECTURE.md">Architecture</a>
  </p>
</div>

---

## Screenshots

Generated directly with Linux Chrome (`npm run screenshots`, `1280×800` PNG — Chrome Web Store ready):

| Non-Breaking 3D WebXR Hover Pill | Live 3D Parallax & Local AI Depth |
| --- | --- |
| ![Hover 3D WebXR launcher pill](docs/screenshots/01-hover-launcher.png) | ![Live 3D Parallax overlay](docs/screenshots/02-spatial-3d-parallax.png) |

| Stereoscopic Side-by-Side (SBS) + GPU SR | 4K 360° Panorama Spatialization |
| --- | --- |
| ![Stereoscopic Side-by-Side view](docs/screenshots/03-stereoscopic-sbs.png) | ![4K 360 Panorama in 3D Parallax](docs/screenshots/04-360-panorama-spatial.png) |

| Material 3 Expressive Popup & What's New |
| --- |
| ![Material 3 Expressive extension popup](docs/screenshots/05-extension-popup.png) |

---

## Features

| Capability | Highlights |
| --- | --- |
| **Non-Breaking Media Detection** | Finds `<video>`, `<img>`/`<picture>`, `<canvas>`, `<svg><image>`, CSS backgrounds, Shadow DOM, and `<iframe>` players without touching host DOM. |
| **Local Commercial-Safe Depth** | On-demand `CacheStorage` models (Incognito memory fallback): **DA-V2 Small** FP16/Q4 default (Apache-2.0), **MoGe-2 ViT-S** (MIT), **Distill-Any-Depth** (MIT), and **DA-V3** (Apache-2.0). |
| **Hybrid `< 1080p → 1080p` Upscaling** | Live 90fps noise-gated **2-pass WebGL2 Catmull-Rom + RCAS** upscales `< 1080p` media to `1080p` (`1.0315×` flat-noise suppression, `0%` ringing, depth-cliff noise-gate bypass, zero-flush `gl.LINEAR` in WebXR, auto-mipmapped on minified desktop/SBS); single-pass SGSR / direct SR on constrained tiers; keeps `>= 1080p` untouched; paused/still **Swin2SR 4×/2×** & **Real-ESRGAN 4×**. |
| **Zero-Dizziness 6DoF WebXR** | Direct `immersive-vr` / `immersive-ar` entry at native HMD resolution (`90Hz`), `2.7 m` distance (`78° × 49°` 16:9 FOV, `54°` portrait), `+1.05 m` foreground pop ahead of screen (`20.9 cm` face roundness), `1.34°` vergence span, `0.107 D` VAC, and `0.000°` 6DoF ray error. |
| **90Hz Tear-Free Silhouettes & Adaptive GPU Tiers** | Three adaptive GPU tiers (`high`: `192×108` mesh, `1024×576 RGBA16F` JBU, 2-pass Layer 1 + 8-tap Double-RGSS; `balanced`: `96×54` mesh, `384×216 RGBA8` fast JBU, 1-pass inpaint/Layer 1 + 4-tap Tent-RGSS, `10.03×` fewer fetches / `0.54 MB`; `low`: `64×36` mesh, `224×126 RGBA8` fast JBU, `15.43×` fewer fetches / `0.13 MB`), thermal adaptation, static-frame ONNX skip, consensus optical flow. |
| **VR Environments & Spatial Audio** | **Ambient Mood** (`2.2 s` EMA halo), **Cinema Void**, and CC0 **Venice Twilight** with 6DoF stereo floor + HMD-tracked Web Audio HRTF. |
| **Material 3 Expressive UI & XR HUD** | Unified **Material 3 Expressive** dark spatial theme across Popup, On-Page Trigger, 3D Stage, XR Tab Viewer, and elevated WebXR dock (`-20.8°` top, `2200 px/m`, spatial hover lift, 3s auto-hide, recenter, thumbstick `-10s`/`+10s` seek with hold auto-repeat, auto-exit WebXR on new page navigation, same-page episode resume). |
| **Fallbacks & Audio Focus** | Visible-tab crop and `1080p` `viewer.html` (`chrome.tabCapture`) for CORS-protected streams; mutes overlapping page/tab audio and restores cleanly on exit. |

---

## Quick Start

### Install from Chrome Web Store (Recommended)

Install the latest release directly from the [**Chrome Web Store**](https://chromewebstore.google.com/detail/auto-spatializer-%E2%80%94-local/cdnfdpedhgepllbfikcohajmbfahnmgl).

### Prerequisites

- **Node.js 20+** and **npm** (uses project-local `.npm-env` via `./scripts/build-venv.sh`)
- **Chrome / Chromium 124+** (WebGPU or WebGL2)

### Build from Source

```bash
cd auto-spatializer-extension
./scripts/build-venv.sh
# Or directly with the lockfile:
# npm ci && npm run build
```

Outputs `dist/` with ONNX Runtime WebGPU/WASM assets in `dist/ort/` and **zero bundled weights**.

### Load in Chrome / Chromium (Developer Mode)

- **From a GitHub Release ZIP:** Download and unzip `auto-spatializer-extension-*.zip` to a permanent folder.
- **From Source:** Build `dist/` with `./scripts/build-venv.sh` (or `npm ci && npm run build`).
- **Install Unpacked:**
  1. Open `chrome://extensions` and toggle **Developer mode** ON (top-right).
  2. Click **Load unpacked** and select `dist/` (or the unzipped release folder).
  3. *(Optional)* Click **Details** → enable **Allow in Incognito** (isolated `"incognito": "split"`) and **Allow access to file URLs** (for local [`tests/test_page.html`](tests/test_page.html)).
- **Use & Reload During Development:**
  - Hover any web `<video>`, `<img>`, `<canvas>`, or `<svg>` and click **`3D WebXR`** (models cache locally on first use or via popup **Download**).
  - After code edits, run `npm run build`, click **Reload (`↻`)** on the extension card in `chrome://extensions`, and refresh the page.
  - Use the **service worker** / **offscreen** links on `chrome://extensions` to inspect background and ONNX DevTools logs.

### Controls & Modes

| Control | Behavior |
| --- | --- |
| **`3D Parallax`** | Pointer/orbit monoscopic 3D view on desktop or mobile. |
| **`Side-by-Side` / `Anaglyph`** | Stereo SBS (AR glasses / 3D displays) or red/cyan anaglyph. |
| **`Enter WebXR`** | Enters `immersive-vr` (or `immersive-ar` fallback) directly on click. |
| **`Open in XR Tab`** | Opens muted `1080p` `chrome.tabCapture` viewer when CORS/`Permissions-Policy` blocks direct capture. |
| **`3D Style` / `Focus` / `Dist`** | Presets (`Subtle`..`Extreme 3D`, default `People / Portrait`), `FOCUS: POP / MID / DEEP`, and distance (`1.1–4.5 m`, default `2.7 m`). |
| **`ENV` (`Ambient` / `Void` / `Venice`)** | Switches VR backdrop + true 6DoF stereo theater floor. |
| **`SR` (`Off` / `GPU` / `AI`)** | Default `GPU` upscales `< 1080p → 1080p` (keeps `>= 1080p` original quality); `AI` runs paused/still ONNX SR. |
| **Recenter & 3s HUD Auto-Hide** | Recenter via OpenXR hardware reset, HUD `RECENTER`, or thumbstick click (`buttons[3]`); click empty space to wake HUD. |
| **Thumbstick Seek (`← / →`)** | Rewind/fast-forward `-10s` / `+10s` with `0.60`/`0.30` hysteresis and auto-repeat on sustained hold in WebXR video playback. |
| **`Esc` / `Exit Spatialize`** | Exits 3D / WebXR cleanly (auto-exits WebXR on full-page / SPA navigation while preserving same-page episodes) and restores original page audio. |

---

## How It Works

```mermaid
flowchart TB
  subgraph HostPage["Host Page (Top Frame & Iframes)"]
    Media["Media Elements\n(video, img, canvas, svg, css-bg)"]
    Detector["MediaDetector\n& DomVisibility"]
    Stage["SpatialOverlay\n& FrameSource"]
    RenderPage["SpatialRenderer\n(WebGL2 + WebXR)"]
    Media --> Detector
    Detector --> Stage
    Stage --> RenderPage
  end

  subgraph Extension["Extension Contexts (Split Incognito Safe)"]
    SW["service_worker.ts\nIPC & Fallbacks"]
    Popup["popup.html\nSettings"]
    Offscreen["Offscreen ORT\n(WebGPU / WASM)"]
    Cache["CacheStorage\n& LRU Cache"]
    Viewer["viewer.html\n(tabCapture Fallback)"]
    RenderViewer["SpatialRenderer\n(WebGL2 + WebXR)"]
    SW <--> Popup
    SW <--> Offscreen
    Offscreen <--> Cache
    SW <--> Viewer
    Viewer --> RenderViewer
  end

  SW <-->|"chrome.runtime"| Stage
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams, shader passes, stereo math, and security boundaries.

---

## Platform & WebXR Support

| Platform | WebGL2 Preview | WebXR Runtime | Notes |
| --- | --- | --- | --- |
| **Linux / SteamOS (Steam Frame)** | Supported | OpenXR (`immersive-vr`) | Adaptive `192×108` high / `96×54` balanced / `64×36` low mesh with thermal downgrade, Chromium + SteamVR / Monado / WiVRn (incl. Adreno/Turnip Vulkan). |
| **Windows** | Supported | OpenXR (`immersive-vr`) | Adaptive `192×108` / `96×54` / `64×36` mesh tiers, native WebXR scale up to `4.0×` (GPU-limit guarded). |
| **Android** | Supported | WebXR (`immersive-vr` / `immersive-ar`) | Adaptive `96×54` / `64×36` mobile mesh tiers, thermal auto-stepdown, native scale up to `2.0×`, touch controls. |

---

## Perfetto Tracing & Profiling

Opt-in cross-process `blink.user_timing` tracing with **zero overhead when disabled**:

- **Interactive:** Enable **`Perfetto Tracing (blink.user_timing)`** in the popup, then record at [ui.perfetto.dev](https://ui.perfetto.dev) (`blink.user_timing` category) or Chrome DevTools Performance.
- **Automated `.pftrace`:** Run `node tests/e2e/perfetto_trace_e2e.mjs --out trace.pftrace` to verify all `AS:*` spans across Renderer, Service Worker, and Offscreen ORT.

---

## Verification & Benchmarks

| Check | Command | Coverage |
| --- | --- | --- |
| **Lint, Typecheck, Build & Unit** | `npm run lint && npm run typecheck && npm test && npm run build:release` | Also runs automatically on push/PR via [`.github/workflows/ci.yml`](.github/workflows/ci.yml): Biome + 110-char lint, `tsc`, esbuild `dist/`, **CWS ZIP check** (`verify:cws`), **16 Vitest suites (121 tests)**, **12-gate Objective Eval (`100/100 A+`, 12/12 PASS, `78.7/100` optical headroom)**. |
| **Visual Quality & 480p SR E2E** | `node tests/e2e/visual_quality_eval.mjs` | 5 real-media Chrome cases (**`93.9/100 A`**, `0` runtime errors): `100` stereo, `100` ghost/cut, `1.475` orbit spike excess, `89.4` SBS GPU, Case 5 H.264 480p→HD (`+0.018 dB` PSNR, `+0.0024` SSIM, `+0.0031` edge corr, `0.00008` ringing). |
| **Multi-Pattern Video Eval** | `npm run test:eval:videos` (`node tests/e2e/video_patterns_eval.mjs`) | **10/10** licensed real-world video patterns (pans, dolly-ins, crossing subjects, dissolves, letterbox subtitles, night noise, occluders). |
| **Objective Pixel Eval** | `node tests/e2e/objective_eval.mjs` | Sub-pixel center-eye linearity, foreground SBS disparity, edge feathering, and comfort bounds. |
| **RSI Performance & Roofline Bench** | `npm run bench:rsi` (`node tests/bench/rsi_perf_bench.mjs`) | Runs all 12 objective gates, CPU hot-path micro-benchmarks, and analytical tile-GPU roofline (`balanced 10.03×` / `low 15.43×` fetch savings). |
| **Headless Chrome MV3 E2E** | `npm run test:e2e` | [`spatial_e2e.mjs`](tests/e2e/spatial_e2e.mjs) (media patterns, stereo modes, WebXR, mobile) + [`common_ui_e2e.mjs`](tests/e2e/common_ui_e2e.mjs) (UI, Incognito, audio, video continuity). |
| **Local ONNX & Perfetto E2E** | `npm run verify-model` / `node tests/e2e/perfetto_trace_e2e.mjs` | Validates local ONNX tensor output and cross-process `AS:*` Perfetto spans. |
| **Commercial Depth Benchmark** | `npm run bench:models:setup && npm run bench:models` | Benchmarks commercial (Apache-2.0 / MIT) depth models in `.benchmark-models/` on VR stereo & temporal metrics. |
| **Commercial 480p SR Benchmark** | `npm run bench:sr:setup && npm run bench:sr` | Benchmarks commercial (MIT / Apache-2.0 / BSD-3-Clause) upscalers on H.264 CRF-26 480p → 720p/1080p quality & speed. |

### Commercial Depth Model VR Benchmark

```bash
npm run bench:models:setup   # Downloads weights into .benchmark-models/ (gitignored)
npm run bench:models         # Runs VR stereo & temporal benchmark on real fixtures
```

Measured on 4-thread `onnxruntime-web` WASM (`336×196`, `distill-small` at `518×518`, `2.7 m` VR screen, `63 mm` IPD):

| Model | License | Size | WASM ms | VR Pop | Face Round | Edge Align | Halo ↓ | Multi-Plane | Breathe ↓ | Jitter ↓ | Wake ↓ | 360° Sky | **VR Score** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **MoGe-2 ViT-S (`t=800`)** | MIT | 140.9 MB | 1626 ms | 0.43 m | 3.3 cm | 86.1% | 0.028 | 0.850 | **0.8 cm** | **0.4 cm** | **0.127** | Pass | **89.5** |
| **MoGe-2 ViT-S (`t=400`)** | MIT | 140.9 MB | 856 ms | 0.43 m | 2.4 cm | 82.5% | **0.009** | 0.853 | **0.7 cm** | **0.3 cm** | 0.139 | Pass | **88.2** |
| **DA-V2 Small Q4** | Apache-2.0 | **27.7 MB** | **189 ms** | **0.43 m** | **13.9 cm** | 86.6% | 0.021 | 0.878 | 1.2 cm | 1.3 cm | 0.228 | Pass | **87.3** |
| **DA-V2 Small FP16** | Apache-2.0 | **50.6 MB** | **201 ms** | **0.42 m** | **17.4 cm** | **86.7%** | 0.021 | 0.876 | **1.0 cm** | 1.2 cm | 0.251 | Pass | **86.8** |
| **DA-V3 Base FP32** | Apache-2.0 | 412.7 MB | 649 ms | 0.31 m | 6.3 cm | 85.8% | 0.018 | 0.924 | 2.3 cm | 1.5 cm | 0.175 | Pass | **85.8** |
| **Distill-Any-Depth Small** | MIT | 99.0 MB | 942 ms | 0.38 m | **19.0 cm** | **88.2%** | 0.063 | 0.880 | 1.7 cm | 0.5 cm | 0.231 | Pass | **85.6** |
| **DA-V3 Small FP32** | Apache-2.0 | 105.3 MB | 197 ms | 0.25 m | 14.4 cm | 81.1% | 0.014 | **0.960** | 2.0 cm | 1.7 cm | 0.155 | Fail | **79.0** |
| **DA-V3 Small FP16** | Apache-2.0 | 53.0 MB | 215 ms | 0.25 m | 14.4 cm | 81.1% | 0.014 | **0.960** | 2.0 cm | 1.7 cm | 0.155 | Fail | **79.0** |
| **DA-V3 Small INT8** | Apache-2.0 | 28.9 MB | **129 ms** | 0.19 m | 16.0 cm | 79.4% | 0.015 | 0.950 | 2.3 cm | 1.7 cm | 0.152 | Fail | **76.8** |

- **Default live VR (`Apache-2.0`):** **DA-V2 Small** (`FP16` WebGPU / `Q4` WASM) — `86.8–87.3`, `~190–200 ms`, `13.9–17.4 cm` face roundness, clean 360° sky ordering.
- **Best stability (`MIT`):** **MoGe-2 ViT-S** — `88.2–89.5`, explicit sky mask, `0.7 cm` breathing, `0.009` halo bleed (best on WebGPU).
- **Sharpest stills (`MIT`):** **Distill-Any-Depth Small** — `88.2%` edge alignment and `19.0 cm` face volume (`518×518` fixed input).

### Commercial 480p → 720p / 1080p Upscaling Benchmark

```bash
npm run bench:sr:setup       # Downloads commercial ONNX SR models into .benchmark-models/sr/
npm run bench:sr             # Runs H.264 CRF-26 480p -> 720p/1080p quality & speed benchmark
```

| Method | License | Size | PSNR 720p | SSIM 720p | PSNR 1080p | SSIM 1080p | Acuity | Ring ↓ | Deblock | Flicker ↓ | Tiles | 854×480 Time | Live 30fps? | **Score** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Swin2SR RealWorld 4×** | Apache-2.0 | 28.28 MB | **26.79 dB** | **0.8556** | **25.47 dB** | **0.7846** | 1.024× | 1.52% | 42.8% | 0.01 | 24 | 178,595 ms | No (WASM) | **54.2** |
| **ESPCN 3× (Luma Y)** | Apache-2.0 | **0.24 MB** | 25.81 dB | 0.8328 | 24.56 dB | 0.7523 | 1.049× | 1.32% | **81.9%** | 0.00 | 15 | 631 ms | No (WASM) | **51.8** |
| **Swin2SR Light 2× Q4** | Apache-2.0 | 5.68 MB | 25.99 dB | 0.8464 | 24.74 dB | 0.7712 | 1.211× | 3.16% | 0.0% | 0.00 | 24 | 26,723 ms | No (WASM) | **50.5** |
| **GPU 2-Pass Catmull-Rom + RCAS** | MIT | **0 MB** | 26.17 dB | 0.8466 | 24.87 dB | **0.7687** | **1.067×** | **0.00%** | 0.0% | **0.00** | 1 | **< 0.5 ms (GPU)** | **Yes (90fps)** | **50.2** |
| **GPU 1-Pass EASU + RCAS** | MIT | 0 MB | 26.21 dB | 0.8469 | 24.89 dB | 0.7686 | 1.058× | **0.00%** | 0.0% | **0.00** | 1 | < 0.3 ms (GPU) | Yes (90fps) | 50.1 |
| **Bicubic Baseline** | Built-in | 0 MB | 26.26 dB | 0.8445 | 24.92 dB | 0.7666 | 1.000× | 0.00% | 0.0% | 0.00 | 1 | < 0.2 ms (GPU) | Yes (90fps) | 48.8 |
| **GPU Deblock+EASU+RCAS** | MIT | 0 MB | 26.27 dB | 0.8416 | 24.93 dB | 0.7627 | 0.958× | 0.00% | 11.2% | 0.00 | 1 | < 0.7 ms (GPU) | Yes (90fps) | 48.4 |
| **Real-ESRGAN 2× FP16** | BSD-3-Clause | 36.15 MB | 25.42 dB | 0.8244 | 24.40 dB | 0.7554 | 1.220× | 7.24% | 49.7% | 0.28 | 24 | 35,636 ms | No (WASM) | 48.0 |
| **Real-ESRGAN General 4×v3** | BSD-3-Clause | 4.87 MB | 23.30 dB | 0.8085 | 22.52 dB | 0.7411 | **1.369×** | 15.94% | 46.4% | 0.00 | 24 | 10,454 ms | No (WASM) | 37.4 |
| **Swin2SR Light 2× FP16** | Apache-2.0 | 7.52 MB | — | — | — | — | — | — | — | — | — | *ORT crash* | Broken | — |

- **Live 90fps playback:** Noise-gated **2-pass WebGL2 Catmull-Rom (`TEXTURE14`, mipmapped + 8× aniso) + RCAS** upscales `< 1080p` video (360p/480p/720p/900p) to `1080p` (`+1.56 dB` 1080p PSNR over bilinear, `1.0315×` flat-noise ratio, `0%` ringing, zero extra fetches), low-end single-pass SGSR adds `+0.969 dB` with `0%` ringing, and `>= 1080p` media bypasses (`0 ms`).
- **WASM neural bottleneck:** Even 240 KB **ESPCN 3×** takes `631 ms/frame` on WASM CPU; neural SR runs only on paused frames and stills.
- **Paused/still AI SR:** **Swin2SR RealWorld 4×** leads true 720p/1080p fidelity; production adds WebP `captureForSr`, `256/384` WebGPU tiles, WASM tile caps, and 1080p WebP IPC output.
- **GAN & ONNX guards:** `applySoftAntiRingingClamp()` tames **Real-ESRGAN** halos (`15.94%` raw); `swin2sr-light-2x` uses verified `model_q4.onnx` (avoiding upstream `model_fp16.onnx` ORT crash).

---

## Release Process

Cut a release with a **single command** passing only your target version (Chrome Web Store format: 1–4 integers `0..65535`, non-zero):

```bash
npm run release -- 0.0.4
# Optional flags: --no-push (commit & tag locally first), --no-agent, --agent "<cmd>", --dry-run
```

What [`scripts/release.mjs`](scripts/release.mjs) does automatically:
1. Validates the version, clean git working tree, and unused `vX.Y.Z` tag.
2. Generates `release-notes/vX.Y.Z.md` via `agy` (important features, bugfixes, and breaking changes only).
3. Bumps [`package.json`](package.json), `package-lock.json`, and [`public/manifest.json`](public/manifest.json).
4. Runs `npm run lint`, `npm run typecheck`, `npm test`, `npm run build:release`, and Chrome Web Store ZIP validation (`verify:cws`).
5. Commits `chore(release): vX.Y.Z`, tags `vX.Y.Z`, and pushes branch + tag to trigger [`.github/workflows/release.yml`](.github/workflows/release.yml).

Manual release steps (if you want to edit `release-notes/vX.Y.Z.md` before tagging):
1. `npm version X.Y.Z --no-git-tag-version` and update `"version"` in [`public/manifest.json`](public/manifest.json).
2. `npm run release:notes:agent -- --tag vX.Y.Z` (then review/edit `release-notes/vX.Y.Z.md`).
3. `git add package.json package-lock.json public/manifest.json release-notes/vX.Y.Z.md && git commit -m "chore(release): vX.Y.Z" && git tag vX.Y.Z && git push origin main --tags`.

What [`.github/workflows/release.yml`](.github/workflows/release.yml) publishes:
- Uses **only** the matching version-prefixed `release-notes/vX.Y.Z*.md` file for GitHub Release notes, `CWS_RELEASE_NOTES.txt`, `$GITHUB_STEP_SUMMARY`, and the bundled **recent 5 versions'** `dist/release-notes.json` (auto-shown in the popup's **"What's New"** card).
- Produces CWS-validated `auto-spatializer-extension-vX.Y.Z.zip` (`~8.6 MB`, zero `.map` / `sourceMappingURL`), signed `.crx`, and `SHA256SUMS.txt`.
- Upload `auto-spatializer-extension-vX.Y.Z.zip` in the Chrome Web Store Developer Dashboard (paste `CWS_RELEASE_NOTES.txt` into **Store Listing → Detailed Description** and use [`docs/cws-privacy-justifications.md`](docs/cws-privacy-justifications.md) for the **Privacy practices** tab).

---

## Security & Privacy

- **100% local:** All frames and depth maps stay on-device with zero telemetry — see [`PRIVACY.md`](PRIVACY.md).
- **Strict IPC:** [`service_worker.ts`](src/background/service_worker.ts) enforces `sender.id === chrome.runtime.id`, restricts capture/cache actions to extension pages, and expires capture tokens after `60s`.
- **Network hardening:** Image proxy blocks private/metadata IPs pre- and post-redirect, requires `image/*` (`15 MB` cap), and restricts custom model/Ollama endpoints to HTTPS or loopback HTTP.
- **Prompt safety:** Media titles are sanitized via [`sanitizePromptTitle()`](src/shared/security.ts) before optional LLM tuning.

---

## Project Layout

```text
auto-spatializer-extension/
├── docs/
│   ├── cws-privacy-justifications.md  # Chrome Web Store single-purpose & permission justifications
│   ├── depth-spatialization-overview.md  # 2D-to-3D spatialization survey with Mermaid diagrams
│   ├── video-upscaling-overview.md    # 2021-2026 image & video upscaling industry/research survey
│   ├── screenshots/        # 1280x800 Linux Chrome showcase & Chrome Web Store screenshots
│   └── store/              # 440x280 Chrome Web Store small promo tile
├── public/                 # MV3 manifest, venice_sunrise_ibl.jpg (+ .license), popup/offscreen/viewer HTML, icons
├── scripts/                # Build, lint, CWS ZIP verifier, screenshot generator, release & CRX3 scripts
├── src/
│   ├── background/         # Offscreen lifecycle, CORS proxy, tabCapture/crop fallback, video resume, audio sync
│   ├── content/            # MediaDetector, DomVisibility, FrameSource, VideoController, SpatialAudio, Overlay
│   ├── offscreen/          # ONNX Runtime Web (WebGPU/WASM) depth + SR inference, LRU caches, scene tuning
│   ├── popup/              # Settings UI, model selectors & caches, VR environment, Perfetto toggle
│   ├── shared/             # SpatialRenderer (WebGL2/WebXR), IBL, 12-gate eval, depth/SR preprocess, security
│   └── viewer/             # Protected-stream chrome.tabCapture XR viewer
├── tests/
│   ├── bench/              # rsi_perf_bench.mjs (roofline + 12-gate), VR depth benchmark, 480p SR benchmark
│   ├── e2e/                # MV3 E2E, UI/Incognito E2E, Visual Quality & 10-video Pattern E2E, fixtures/videos/
│   └── *.test.{ts,mjs}     # 16 Vitest unit test suites (121 tests)
├── AGENTS.md               # Repository rules (mandatory asset .license sidecars, fixtures, verification)
├── ARCHITECTURE.md         # Diagrams, shader passes, stereo math, and subsystem reference
├── LICENSE                 # GNU Affero General Public License v3.0 (AGPL-3.0)
├── LICENSE-COMMERCIAL.md   # Commercial dual-license terms
├── PRIVACY.md              # Privacy Policy (Chrome Web Store privacy policy URL)
└── README.md
```

---

## License

Dual-licensed under the **[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)** and a **[Commercial License](LICENSE-COMMERCIAL.md)**:
- **Open-source (AGPL-3.0):** Free to use, modify, and distribute under AGPL-3.0 copyleft terms.
- **Commercial:** Available for proprietary/closed-source integration or redistribution without AGPL-3.0 obligations — see [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md).
- External/media assets include co-located `<filename>.license` sidecars.
- All cataloged AI models use commercial-safe permissive licenses (`Apache-2.0`, `MIT`, or `BSD-3-Clause`).
