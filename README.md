# Auto Spatializer Chrome Extension

Manifest V3 Chrome extension that converts 2D `<video>` and `<img>` elements into 3D WebXR experiences using **Depth Anything V2 Small (Q4)** (`WebGPU` + `WASM` fallback) and optional **Chrome Built-in AI / local Gemma** scene tuning.

## Features

- **Automatic whole-page spatialization + status toggle:** Enable **"Auto-spatialize entire page on load"** in the extension popup to automatically convert the page to 3D using local Depth Anything V2 on load, alongside a persistent bottom-right **`Spatialize Page (3D)` / `Disable 3D`** status toggle button whenever the extension is enabled.
- **Multi-pattern & non-breaking in-page spatializer:** Injects a lightweight Shadow DOM `"3D WebXR"` button over eligible `<video>`, `<img>`, `<picture>`/lazy `data-src`, `<canvas>`, `<svg><image>`, CSS `background-image`, open Shadow DOM components, and embedded `<iframe>` media (with overlapping poster+video deduplication) without moving DOM nodes, altering site video elements, or intercepting streaming manifests/URLs.
- **Tab-capture XR fallback (`viewer.html`):** If a site blocks `navigator.xr` via `Permissions-Policy` or restricts canvas readback, **"Open in XR Tab"** captures the active tab via `chrome.tabCapture` into `chrome-extension://.../viewer.html` so WebXR still works without touching the original stream.
- **Default Exit button everywhere:** **"Exit Spatialize"** button (`Esc` hotkey) in the overlay/viewer plus an interactive 3D **`EXIT SPATIALIZE`** panel inside the WebXR scene.
- **Download on first use + local browser cache:** Keeps `dist/` compact without bundling 26 MB weights inside the package; on first use (or via **Download** in the popup), fetches `Depth Anything V2 Small (Q4)` (~26.4 MB) once into browser `CacheStorage` and runs completely locally inside an MV3 offscreen document (`WebGPU`, automatic `WASM` fallback).
- **VR comfort & cross-platform WebXR (Linux, Windows, Android):** World-anchored at your actual eye height and gaze yaw (`local-floor`), window-into-the-world depth tapering (edge depth fades smoothly to 0 so edges never violate the stereo window), rounded portal edge feathering, subtle horizon floor grid, temporal depth smoothing on video, responsive `immersive-vr` / Android `immersive-ar` passthrough support with WebGPU-to-WASM fallback, touch-safe mobile controls, and in-VR controller laser pointers for **`RECENTER`** and **`EXIT SPATIALIZE`**.
- **Optional Gemma / Chrome AI scene tuning:** Uses Chrome Built-in AI (`LanguageModel`), optional local Ollama (`gemma3:4b`), or deterministic depth-histogram tuning to adjust relief depth, screen curvature, and convergence.

## Setup & Build

```bash
cd auto-spatializer-extension
npm install
npm run build
```

## Load in Chrome / Chromium

1. Open `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked** and select `auto-spatializer-extension/dist`
4. Open any page with images or video (or `tests/test_page.html`), hover over media, and click **`3D WebXR`**
5. On first use, the extension downloads and caches the local depth model (~26 MB) into browser storage (you can also pre-download or clear cache from the extension popup)
6. Click **`Enter WebXR`** inside the spatializer overlay (or choose `3D Parallax` / `Side-by-Side` / `Anaglyph` on desktop), and click **`Exit Spatialize`** (or press `Esc`) to return cleanly.

## Verification

```bash
npm run typecheck
npm test
# Optional offline ONNX & headless Chrome spatial/VR-comfort E2E verification:
npm run download-model && npm run verify-model
npm run test:e2e
```
