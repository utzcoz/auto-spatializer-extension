<div align="center">
  <img src="public/icons/icon128.png" width="88" alt="Auto Spatializer icon" />
  <h1>Auto Spatializer</h1>
  <p><strong>Local 2D-to-3D &amp; WebXR Chrome Extension powered by Depth Anything V3/V2, WebGL2 Two-Layer Rendering, and WebGPU/WASM</strong></p>
  <p>Convert any web <code>&lt;video&gt;</code>, <code>&lt;img&gt;</code>, <code>&lt;canvas&gt;</code>, <code>&lt;svg&gt;</code>, or CSS background image into real-time stereoscopic 3D &mdash; 100% locally in your browser without altering host DOM trees or intercepting media streams.</p>

  <p>
    <img src="https://img.shields.io/badge/Manifest-V3%20(Split%20Incognito)-2563eb?style=flat-square" alt="Manifest V3 Split Incognito" />
    <img src="https://img.shields.io/badge/WebXR-OpenXR%20VR%20%7C%20AR%20Fallback-0ea5e9?style=flat-square" alt="WebXR Support" />
    <img src="https://img.shields.io/badge/Inference-Depth%20Anything%20V3%20%7C%20V2-8b5cf6?style=flat-square" alt="Depth Anything V3 and V2" />
    <img src="https://img.shields.io/badge/Compute-WebGPU%20%2B%20WASM%20SIMD-10b981?style=flat-square" alt="WebGPU and WASM SIMD" />
    <img src="https://img.shields.io/badge/Tracing-Perfetto%20(.pftrace)-f59e0b?style=flat-square" alt="Perfetto Traceable" />
    <img src="https://img.shields.io/badge/TypeScript-5.8-3178c6?style=flat-square" alt="TypeScript 5.8" />
    <img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="License: MIT" />
  </p>

  <p>
    <a href="#features">Features</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="#how-it-works">How It Works</a> &middot;
    <a href="#platform--webxr-support">Platforms</a> &middot;
    <a href="#perfetto-tracing--profiling">Perfetto Tracing</a> &middot;
    <a href="#verification--benchmarks">Verification</a> &middot;
    <a href="#security--privacy">Security</a> &middot;
    <a href="#license">License</a> &middot;
    <a href="ARCHITECTURE.md">Architecture</a>
  </p>
</div>

---

## Features

| Capability | Highlights |
| --- | --- |
| **Non-Breaking Media Detection** | Discovers `<video>`, `<img>`, `<picture>` / lazy `data-src` / `srcset`, `<canvas>`, `<svg><image>`, CSS `background-image`, open Shadow DOM elements, and `<iframe>` players without moving DOM nodes or rewriting streaming manifests. Resists player click-shield/danmaku false occlusions, monitors `loadedmetadata`/`playing`/`resize`, deduplicates overlapping video posters, and ignores hidden, overflow-clipped, or decorative strip banners. |
| **100% Local Commercial-Safe AI Depth & Super-Resolution** | Downloads **Depth Anything V2 Small** (`FP16 ~48 MB` default on `shader-f16` WebGPU, auto-selecting `Q4 ~26 MB` on WASM/non-F16, Apache-2.0) &mdash; or optional **MoGe-2 ViT-S** (MIT, metric depth + sky mask), **Distill-Any-Depth Small** (MIT/Apache-2.0, 518px crisp photos), and **Depth Anything V3 Small / Base** (Apache-2.0) &mdash; plus commercial AI super-resolution (**Swin2SR 4x/2x** Apache-2.0, **Real-ESRGAN General 4x** BSD-3-Clause) on demand into `CacheStorage` (with automatic in-memory fallback for restricted Incognito sessions). Runs inside an MV3 offscreen document via **WebGPU** with automatic **WASM SIMD** fallback, zero-JPEG raw RGB video transport, RGB-guided bilateral + pan-compensated temporal EMA, **16-bit `R16F`/`RGBA16F` GPU depth**, 90Hz GPU optical-flow depth advection, and a **2-pass WebGL2 Catmull-Rom + AMD FSR 1.0 RCAS** live upscaler. |
| **Zero-Dizziness 6DoF WebXR Cinema** | Enters WebXR directly on click (`immersive-vr` / `immersive-ar`) at full device native resolution (`getNativeFramebufferScaleFactor` + `requestViewportScale(1.0)` + up to `90Hz`), deferring heavy ONNX warm-up until after OpenXR swapchain setup and auto-retrying cold 0-frame resets. Tuned to a clinical low-strain viewing envelope: **`2.7 m`** relaxed cinema distance (`68° × 48°` FOV), **`0.84°`** total vergence span, **`0.023 D`** foreground vergence-accommodation conflict (people centered near the `~2.0 m` VR lens focal plane), **two-layer 1024×576 `RGBA16F` RGB-guided JBU + coherent-side directional background disocclusion inpainting**, **4× Tent-RGSS sub-pixel silhouette anti-aliasing** with view-invariant cliff rejection, **6DoF cyclopean ray alignment** (zero waving), and adaptive C0-continuous GPU depth crossfade (`0 ms` cut snap / `85–165 ms` smooth). |
| **3 Selectable VR Environments & Spatial Audio** | Switch in-headset or in the popup between **Adaptive Ambient Mood** (default, `2.2 s` ultra-calm GPU EMA halo), **Obsidian Cinema Void**, and **Venice Twilight** (packaged CC0 [`venice_sunrise_ibl.jpg`](public/assets/venice_sunrise_ibl.jpg)), all paired with a grounded **true 6DoF binocular stereo** world-locked theater floor (`uEyeRelPos`) and single-pass soft portal edges. Routes CORS-safe videos through **HMD-tracked Web Audio HRTF spatial audio** anchored to the 3D screen. |
| **Auto-Hide XR HUD, Reliable Recenter & Video Continuity** | High-DPI, zero-clip frosted-glass HUD (`Play/Pause`, seek bar with hover time preview, `-10s`/`+10s`, `Prev`/`Next`, `SR`, `ENV`, depth style/focus/relief, `Recenter`, `Exit`) auto-dismisses after **3s** of non-input and wakes on empty-space click. Supports OpenXR hardware recenter (`reset`), HUD `RECENTER`, thumbstick click (`buttons[3]`), and automatic re-anchoring on cold-start emulated poses. Continuously auto-spatializes next-video switches across SPAs and cross-page redirects without interrupting playback. |
| **Protected-Stream Fallback & Audio Focus** | Automatically falls back to visible-tab crop (for tainted static `<img>`/`<canvas>`) or isolated [`viewer.html`](public/viewer.html) (`chrome.tabCapture`) when CORS or `Permissions-Policy` blocks direct capture. Mutes overlapping page audio, sibling iframes, and prior spatialized tabs cleanly and restores state on exit (`Esc` or **`Exit Spatialize`**). |
| **Optional Local AI Scene Tuning** | Uses Chrome Built-in AI (`LanguageModel`), optional local Ollama (`gemma3:4b`), or deterministic depth-histogram tuning to adjust relief scale, screen curvature, and convergence plane within safe comfort bounds. |

---

## Quick Start

### Prerequisites

- **Node.js 20+** and **npm** (uses project-local `.npm-env` via `./scripts/build-venv.sh` to keep your lockfile and global environment clean)
- **Chrome / Chromium 124+** (with WebGPU or WebGL2 enabled)

### Build from Source

```bash
cd auto-spatializer-extension
./scripts/build-venv.sh
# Or build directly in a clean environment using the locked lockfile:
# npm ci && npm run build
```

This bundles the extension cleanly into `dist/` with ONNX Runtime WebGPU/WASM assets in `dist/ort/` and **zero bundled weights**.

### Load in Chrome / Chromium

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `auto-spatializer-extension/dist`.
3. *(Optional for Incognito windows)* Open **Details** and enable **Allow in Incognito** (runs in isolated `"incognito": "split"` mode).
4. Visit any site with images or video (or open [`tests/test_page.html`](tests/test_page.html)), hover over media, and click **`3D WebXR`**.
5. On first run (or via **Download** in the popup), the extension fetches and caches the selected Depth Anything model once into browser storage.

### Controls & Modes

| Control | Behavior |
| --- | --- |
| **`3D Parallax`** | Head/pointer-orbit monoscopic 3D mesh on any desktop or mobile viewport. |
| **`Side-by-Side` / `Anaglyph`** | Stereo SBS (for XREAL/Rokid/VR desktop displays) or red/cyan anaglyph output. |
| **`Enter WebXR`** | Starts native `immersive-vr` (or `immersive-ar` passthrough when VR is unavailable). Clicking **`3D WebXR`** on media enters WebXR directly when a runtime is active. |
| **`Open in XR Tab`** | Opens a muted `chrome.tabCapture` extension viewer when site CORS/`Permissions-Policy` blocks direct readback or in-page WebXR. |
| **`3D Style` / `Focus` / `Dist`** | Choose `Subtle`, `Cinema 3D`, `People / Portrait` (default), `Pop-Out`, or `Extreme 3D`, adjust `FOCUS: POP / MID / DEEP`, and tune VR screen distance (`1.1m–4.5m`, default `2.7m`). |
| **`ENV` (`Ambient` / `Void` / `Venice`)** | Switch between `Adaptive Ambient Mood` (default), `Obsidian Cinema Void`, and `Venice Twilight` sky dome with true 6DoF stereo theater floor. |
| **`SR` (`Off` / `GPU` / `AI`)** | Real-time 2-pass WebGL2 5-tap Catmull-Rom FBO + AMD FSR 1.0 RCAS upscaling for sub-HD live playback (`GPU`, default; bypasses Pass 1 at `0 ms` on native `>= 1080p`), plus local commercial ONNX restoration (`Swin2SR 4x` / `Real-ESRGAN 4x` / `Swin2SR 2x`) via WebP capture on images and paused video frames (`AI`). |
| **XR Recenter & HUD Auto-Hide (3s)** | Recenter anytime via OpenXR controller system recenter, HUD `RECENTER`, or thumbstick click (`buttons[3]`). Panels dismiss automatically after 3 seconds without controller hover/click; click empty space or press grip/trigger to bring them back. |
| **`Esc` / `Exit Spatialize`** | Closes the 3D overlay or ends the active WebXR session and restores original page audio. |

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

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams, two-layer disocclusion shader details, clinical stereo math, module responsibilities, and security boundaries.

---

## Platform & WebXR Support

| Platform | WebGL2 3D Preview | WebXR Runtime | Notes |
| --- | --- | --- | --- |
| **Linux / SteamOS (Steam Frame)** | Supported | OpenXR (`immersive-vr`) | Tested with Chromium + SteamVR / Monado / WiVRn OpenXR (including Adreno/Turnip Mesa Vulkan) and headless E2E suites. |
| **Windows** | Supported | OpenXR (`immersive-vr`) | Standard Windows OpenXR runtimes + `192x108` mesh and full native WebXR scale up to `4.0x` (GPU-limit guarded). |
| **Android** | Supported | WebXR (`immersive-vr` / `immersive-ar`) | Automatically adapts to `128x72` mobile mesh, native WebXR scale up to `2.0x`, and touch-friendly controls on Chromium browsers supporting MV3 extensions. |

---

## Perfetto Tracing & Profiling

Auto Spatializer includes opt-in cross-process Perfetto instrumentation (`blink.user_timing` + Chrome DevTools custom track metadata) guarded behind a module boolean so there is **zero Performance API overhead when disabled**:

- **Interactive UI Recording:** Open the extension popup and toggle **`Perfetto Tracing (blink.user_timing)`**, then record a trace from [ui.perfetto.dev](https://ui.perfetto.dev) (enable the **`blink.user_timing`** category) or Chrome DevTools Performance panel. All extension contexts automatically subscribe to live toggles (and the service worker forwards the flag into offscreen ORT requests).
- **Automated `.pftrace` Capture:** Run:
  ```bash
  node tests/e2e/perfetto_trace_e2e.mjs --out trace.pftrace
  ```
  Opens Chrome, enables tracing, exercises image and video 3D pipelines, verifies all `AS:*` spans across Content Renderer, Service Worker, and Offscreen ORT, and writes a native `.pftrace` binary ready for `ui.perfetto.dev`.

---

## Verification & Benchmarks

| Check | Command | What It Verifies |
| --- | --- | --- |
| **Lint, Typecheck, Build & Unit Tests** | `npm run lint && npm run typecheck && npm test && npm run build` | Runs Biome lint/format check, 110-char line check, `tsc --noEmit`, esbuild production bundle into `dist/`, and **15 Vitest suites (81 tests)**: depth & SR preprocessing, cache/Incognito fallback, scene tuning, VR comfort & depth presets, media patterns, platform compat, security, audio isolation, HRTF spatial audio, world-locked IBL ray math, video controller, WebXR stereo/max-res/recenter/2-pass GPU SR/3s auto-hide HUD & button fitting, Perfetto tracing, and the **8-category Objective Spatializer Evaluation (97.6/100 Grade A+)** including Silhouette Anti-Aliasing and 480p → 720p/1080p Upscaling Quality. |
| **Real-Media Visual Quality & 480p SR E2E** | `node tests/e2e/visual_quality_eval.mjs` | Runs Chrome WebGL2 + Depth Anything across 5 real-media cases (portrait orbit/SBS aliasing, architecture, 4K 360° panorama, 12-frame continuous moving-person video with hard scene cut, and H.264 CRF-26 480p → HD upscaling) scoring **97.7/100 (Grade A+)**. |
| **Objective Live Pixel Eval** | `node tests/e2e/objective_eval.mjs` | Runs Chrome WebGL2 + Depth Anything on a synthetic portrait + straight-grid reference scene to verify sub-pixel center-eye straight-line non-waving linearity, foreground SBS stereo disparity, edge feathering, and comfort reduction. |
| **Local ONNX Model Check** | `npm run download-model && npm run verify-model` | Downloads a local Depth Anything ONNX model into `models/` and validates real ONNX tensor output. |
| **Headless Chrome MV3 E2E** | `npm run test:e2e` | Runs [`spatial_e2e.mjs`](tests/e2e/spatial_e2e.mjs) (Suites 1–4: all media patterns, pixel SBS disparity, parallax orbit, anaglyph separation, stereo-window edge feathering, portal vignette, direct WebXR entry/exit & `RECENTER`/`EXIT` laser panels, mobile `390x844` layout) and [`common_ui_e2e.mjs`](tests/e2e/common_ui_e2e.mjs) (Suites A–G: nav/forms, modal/tabs/accordions, popup live toggle, audio isolation, split Incognito, and cross-page video Next/Prev auto-resume). |
| **Perfetto Cross-Process Trace E2E** | `node tests/e2e/perfetto_trace_e2e.mjs` | Asserts real `blink.user_timing` `AS:*` spans across Renderer (`AS:dom.*`, `AS:gl.*`, `AS:depth.*`), Service Worker (`AS:sw.*`), and Offscreen ORT (`AS:ort.*`) via CDP. |
| **CPU & Chrome Benchmarks** | `node tests/bench/spatializer_bench.mjs` | Measures CPU hot-path micro-benchmarks (NCHW LUTs, normalize/EMA, Base64) plus real Chrome MV3/WebGL2/ORT media latencies (`--out <json>`). |
| **Commercial Depth Model VR Benchmark** | `npm run bench:models:setup && npm run bench:models` | Downloads commercial-licensed (Apache-2.0 / MIT) ONNX depth models into `.benchmark-models/` (gitignored) and evaluates physical VR depth experience across real portrait, architecture, 4K 360° panorama, and 12-frame moving-person video fixtures. |
| **Commercial 480p -> 720p/1080p SR Benchmark** | `npm run bench:sr:setup && npm run bench:sr` | Downloads commercial-licensed (Apache-2.0 / BSD-3-Clause) ONNX super-resolution models into `.benchmark-models/sr/` (gitignored) and benchmarks H.264 CRF-26 480p -> 720p/1080p fidelity (`PSNR`, `SSIM`), edge acuity, anti-ringing, deblocking, temporal flicker, and full-frame `854×480` latency. |

### Commercial Depth Model VR Experience Benchmark

To evaluate depth models strictly eligible for commercial products (permissive **Apache-2.0** / **MIT** licenses; excluding non-commercial `CC-BY-NC-4.0` and `apple-amlr` weights), run:

```bash
npm run bench:models:setup   # Downloads ONNX weights into .benchmark-models/ (gitignored)
npm run bench:models         # Runs VR stereo physics & temporal benchmark on real fixtures
```

Measured on `onnxruntime-web` (4-thread WASM at `336×196`, `distill-small` at fixed `518×518`, projected through our `2.7 m` VR screen / `63 mm` IPD stereo camera model):

| Model | License | Size | WASM Latency | VR Pop | Face Roundness | Edge Align | Halo Bleed ↓ | Multi-Plane Richness | Wall Breathing ↓ | Wall Jitter ↓ | Wake Leak ↓ | 360° Sky Order | **VR Score** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **MoGe-2 ViT-S (`t=800`)** | MIT | 140.9 MB | 1626 ms | 0.43 m | 3.3 cm | 86.1% | 0.028 | 0.850 | **0.8 cm** | **0.4 cm** | **0.127** | Pass | **89.5** |
| **MoGe-2 ViT-S (`t=400`)** | MIT | 140.9 MB | 856 ms | 0.43 m | 2.4 cm | 82.5% | **0.009** | 0.853 | **0.7 cm** | **0.3 cm** | 0.139 | Pass | **88.2** |
| **DA-V2 Small Q4** | Apache-2.0 | **27.7 MB** | **189 ms** | **0.43 m** | **13.9 cm** | 86.6% | 0.021 | 0.878 | 1.2 cm | 1.3 cm | 0.228 | Pass | **87.3** |
| **DA-V2 Small FP16** | Apache-2.0 | **50.6 MB** | **201 ms** | **0.42 m** | **17.4 cm** | **86.7%** | 0.021 | 0.876 | **1.0 cm** | 1.2 cm | 0.251 | Pass | **86.8** |
| **DA-V3 Base FP32** | Apache-2.0 | 412.7 MB | 649 ms | 0.31 m | 6.3 cm | 85.8% | 0.018 | 0.924 | 2.3 cm | 1.5 cm | 0.175 | Pass | **85.8** |
| **Distill-Any-Depth Small** | MIT/Apache-2.0 | 99.0 MB | 942 ms | 0.38 m | **19.0 cm** | **88.2%** | 0.063 | 0.880 | 1.7 cm | 0.5 cm | 0.231 | Pass | **85.6** |
| **DA-V3 Small FP32** | Apache-2.0 | 105.3 MB | 197 ms | 0.25 m | 14.4 cm | 81.1% | 0.014 | **0.960** | 2.0 cm | 1.7 cm | 0.155 | Fail | **79.0** |
| **DA-V3 Small FP16** | Apache-2.0 | 53.0 MB | 215 ms | 0.25 m | 14.4 cm | 81.1% | 0.014 | **0.960** | 2.0 cm | 1.7 cm | 0.155 | Fail | **79.0** |
| **DA-V3 Small INT8** | Apache-2.0 | 28.9 MB | **129 ms** | 0.19 m | 16.0 cm | 79.4% | 0.015 | 0.950 | 2.3 cm | 1.7 cm | 0.152 | Fail | **76.8** |

**Key findings:**
- **Best live VR video default (`Apache-2.0`):** **DA-V2 Small (`FP16` on WebGPU `shader-f16` / `Q4` on WASM)** scores **86.8–87.3/100** at **~190–200 ms** and **28–51 MB**, delivering **5.1×** portrait separation, rich **13.9–17.4 cm** non-cardboard 3D face roundness, clean 360° sky depth ordering, and **2× lower wall breathing** than DA-V3 Small.
- **Best temporal stability & anti-halo (`MIT`):** **MoGe-2 ViT-S** scores **88.2–89.5/100** with explicit sky masking, **0.7 cm** wall breathing, **0.3 cm** jitter, and **0.009** halo bleed (best for WebGPU / desktop / high-quality scenes; 4–8× slower on WASM CPU).
- **Sharpest still-photo silhouettes (`MIT/Apache-2.0`):** **Distill-Any-Depth Small** achieves **88.2%** RGB-edge alignment and **19.0 cm** sculptural face volume (fixed `518×518` input, best for still images).

### Commercial 480p → 720p / 1080p Video Upscaling Benchmark

To evaluate commercial-licensed upscalers (**MIT** / **Apache-2.0** / **BSD-3-Clause**) on realistic H.264 CRF-26 compressed `480p` video inputs against exact integer-aligned `720p` and `1080p` ground truth (from `venice_sunrise_ibl.jpg`, `portrait_person.jpg`, `architecture_detail.jpg`, and 4 consecutive compressed frames of `moving_person.mp4`), run:

```bash
npm run bench:sr:setup       # Downloads commercial ONNX SR models into .benchmark-models/sr/ (gitignored)
npm run bench:sr             # Runs 480p -> 720p/1080p quality & 854x480 latency benchmark locally
```

Measured locally (`onnxruntime-web` 4-thread WASM for ONNX models vs. real-time WebGL2 shader math reference):

| Method | License | Size | PSNR 720p | SSIM 720p | PSNR 1080p | SSIM 1080p | Acuity Gain | Ringing ↓ | Deblock | Flicker ↓ | 480p Tiles | 854×480 WASM Time | Live 30fps? | **Quality Score** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Swin2SR RealWorld 4×** | Apache-2.0 | 28.28 MB | **26.79 dB** | **0.8556** | **25.47 dB** | **0.7846** | 1.024× | 1.52% | 42.8% | 0.01 | 24 | 178,595 ms | No (WASM) | **54.2** |
| **ESPCN 3× (Luma Y)** | Apache-2.0 | **0.24 MB** | 25.81 dB | 0.8328 | 24.56 dB | 0.7523 | 1.049× | 1.32% | **81.9%** | 0.00 | 15 | 631 ms | No (WASM) | **51.8** |
| **Swin2SR Light 2× Q4** | Apache-2.0 | 5.68 MB | 25.99 dB | 0.8464 | 24.74 dB | 0.7712 | 1.211× | 3.16% | 0.0% | 0.00 | 24 | 26,723 ms | No (WASM) | **50.5** |
| **GPU 2-Pass Catmull-Rom + RCAS (Live)** | MIT | **0 MB** | 26.17 dB | 0.8466 | 24.87 dB | **0.7687** | **1.067×** | **0.00%** | 0.0% | **0.00** | 1 | **< 0.5 ms (GPU)** | **Yes (90fps)** | **50.2** |
| **GPU 1-Pass EASU + RCAS (Prev)** | MIT | **0 MB** | 26.21 dB | 0.8469 | 24.89 dB | 0.7686 | 1.058× | **0.00%** | 0.0% | **0.00** | 1 | < 0.3 ms (GPU) | Yes (90fps) | 50.1 |
| **Bicubic Baseline** | Built-in | 0 MB | 26.26 dB | 0.8445 | 24.92 dB | 0.7666 | 1.000× | 0.00% | 0.0% | 0.00 | 1 | < 0.2 ms (GPU) | Yes (90fps) | 48.8 |
| **GPU Deblock+EASU+RCAS** | MIT | 0 MB | 26.27 dB | 0.8416 | 24.93 dB | 0.7627 | 0.958× | 0.00% | 11.2% | 0.00 | 1 | < 0.7 ms (GPU) | Yes (90fps) | 48.4 |
| **Real-ESRGAN 2× FP16** | BSD-3-Clause | 36.15 MB | 25.42 dB | 0.8244 | 24.40 dB | 0.7554 | 1.220× | 7.24% | 49.7% | 0.28 | 24 | 35,636 ms | No (WASM) | 48.0 |
| **Real-ESRGAN General 4×v3** | BSD-3-Clause | 4.87 MB | 23.30 dB | 0.8085 | 22.52 dB | 0.7411 | **1.369×** | 15.94% | 46.4% | 0.00 | 24 | 10,454 ms | No (WASM) | 37.4 |
| **Swin2SR Light 2× FP16** | Apache-2.0 | 7.52 MB | — | — | — | — | — | — | — | — | — | *ORT crash* | Broken | — |

**Key findings & real performance issues (all addressed in production):**
- **Live 30–90fps 480p → 720p/1080p playback:** Production live video uses our **2-pass WebGL2 5-tap Catmull-Rom FBO (TEXTURE14) + AMD FSR 1.0 RCAS** pipeline (`< 0.5 ms` GPU, **0.00% ringing**, **0.00 flicker**, **`0.7687` 1080p SSIM**, **`1.067×` acuity** over bicubic / **`+1.67 dB` PSNR & `1.132×` acuity** over hardware bilinear), running once per sub-HD frame and bypassed completely on native `>= 1080p` media. By contrast, even the 240 KB **ESPCN 3×** CNN takes **631 ms/frame** (~1.6 fps) on 4-thread WASM CPU, **Real-ESRGAN General 4×v3** takes **10.5 s**, and **Swin2SR RealWorld 4×** takes **178.6 s**.
- **Best paused-frame / still-image AI restoration:** **Swin2SR RealWorld 4× (BSRGAN-PSNR, Apache-2.0)** achieves the highest true `720p` (`26.79 dB / 0.8556 SSIM`) and `1080p` (`25.47 dB / 0.7846 SSIM`) reconstruction with `42.8%` H.264 deblocking and low `1.52%` ringing. Production AI SR now captures native 480p via dedicated WebP `captureForSr` (no pre-downscaling or double-lossy JPEG), cuts WebGPU tiles by ~2.5× (`256/384` tiles), bounds WASM CPU tiling safely, and caps IPC output to 1080p WebP (~40–60% smaller transfers).
- **GAN hallucination & ringing guard:** **Real-ESRGAN General 4×v3** boosts edge acuity (`1.369×`) but creates **15.94% overshoot ringing** (`-2.4 dB` below bicubic); production applies `applySoftAntiRingingClamp()` to tame GAN halo spikes while keeping live video on flicker-free GPU SR.
- **Upstream ONNX compatibility bug:** `Xenova/swin2SR-lightweight-x2-64/onnx/model_fp16.onnx` crashes ORT WASM with `Shape mismatch attempting to re-use buffer {1,3,160,288} != {1,3,320,576}` due to shared symbolic dim names across 1× input and 2× output; the extension catalog uses the verified working `model_q4.onnx` (`5.7 MB`) and evicts failed WASM sessions cleanly.

---

## Security & Privacy

- **Local execution only:** All video frames, media captures, and depth maps stay on-device; zero analytics or external telemetry.
- **Strict IPC validation:** [`service_worker.ts`](src/background/service_worker.ts) validates `sender.id === chrome.runtime.id`, limits `GET_CAPTURE_SESSION` / `CLOSE_VIEWER_AND_RETURN` to `viewer.html` (expiring capture tokens after `60s`), and restricts cache management to extension pages.
- **Network hardening:** Proxied image fetches block private/metadata hosts pre- and post-redirect, require `image/*` MIME headers, enforce a `15 MB` cap, and attach credentials only same-origin; custom `modelBaseUrl`/`srModelBaseUrl` and Ollama endpoints require `https://` or loopback `http://` (with streamed model size caps).
- **Prompt sanitization:** Media titles are stripped of control characters and bounded via [`sanitizePromptTitle()`](src/shared/security.ts) before optional LLM scene tuning.

---

## Project Layout

```text
auto-spatializer-extension/
├── public/                 # MV3 manifest (split incognito), packaged venice_sunrise_ibl.jpg (+ .license), popup.html, offscreen.html, viewer.html, icons
├── scripts/                # Isolated .npm-env build, line-length lint, CRX3 packer, IBL generator, depth & SR benchmark model setup scripts
├── src/
│   ├── background/         # Service worker: offscreen lifecycle, CORS proxy, static crop / tabCapture fallback, video resume, audio sync
│   ├── content/            # MediaDetector, DomVisibility, FrameSource (raw RGB + WebP SR capture), VideoController, SpatialAudio, SpatialOverlay, AudioFocus
│   ├── offscreen/          # ONNX Runtime Web (WebGPU + WASM SIMD) for commercial Depth V2/V3/MoGe-2/Distill + Swin2SR/Real-ESRGAN, LRU caches, scene tuning
│   ├── popup/              # Extension popup settings, depth/SR model selectors & cache controls, VR environment, Perfetto toggle
│   ├── shared/             # WebGL2/WebXR SpatialRenderer (2-pass Catmull-Rom + RCAS, Tent-RGSS AA, 1024x576 JBU, flow, inpainting, stereo floor), IBL, 8-gate evaluator, depth & SR preprocessing, security, tracing
│   └── viewer/             # Protected-stream chrome.tabCapture extension viewer
├── tests/
│   ├── bench/              # CPU/Chrome micro-benchmarks, commercial VR depth benchmark, and 480p->720p/1080p SR benchmark
│   ├── e2e/                # Desktop MV3 E2E, UI/Incognito/Next-Prev E2E, Visual Quality & 480p SR E2E, Objective Pixel Eval, Perfetto trace E2E (+ .license sidecars)
│   └── *.test.ts           # 15 Vitest unit test suites (81 tests)
├── ARCHITECTURE.md         # Context/sequence diagrams & subsystem deep-dive
├── LICENSE                 # MIT License
└── README.md
```

---

## License

Released under the [MIT License](LICENSE). External and media assets include co-located `<filename>.license` sidecar files, and all cataloged AI depth/super-resolution models use commercial-safe permissive licenses (`Apache-2.0`, `MIT`, or `BSD-3-Clause`).
