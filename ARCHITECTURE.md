# Auto Spatializer — Architecture

Manifest V3 Chrome extension (`"incognito": "split"`) turning web media into local real-time 3D WebXR across Linux/SteamOS, Windows, and Android.

## Design Principles

- **Non-invasive DOM:** Host DOM nodes and streaming manifests stay untouched.
- **Commercial-safe local AI:** On-demand `CacheStorage` models (Incognito memory fallback):
  - Depth: **DA-V2 Small** FP16/Q4 default (Apache-2.0), **MoGe-2 ViT-S** (MIT), **Distill-Any-Depth** (MIT), **DA-V3 Small/Base** (Apache-2.0).
  - Super-Resolution: **Swin2SR RealWorld 4×** default (Apache-2.0), **Real-ESRGAN 4×v3** (BSD-3-Clause), **Swin2SR 2× Classical / Light Q4** (Apache-2.0).
- **Zero-dizziness stereo:** `2.7 m` screen (`68° × 48°` FOV), explicit `+0.84 m` people pop (`1.58 m` span, `0.905°` vergence, `0.037 D` VAC), `0.000°` 6DoF rays, and `R16F` depth.
- **90Hz tear-free silhouettes:** GPU-capability `192×108` (`128×72` constrained) mesh, `1024×576 RGBA16F` JBU (`8.8%` bg envelope), 2-ring `~9.5%` inpainting, **1-ring topological cliff discard**, and **background-gated 4-tap Tent-RGSS AA**.
- **90Hz WebXR pipeline:** Isolated `TEXTURE0..14`, raw RGB video transport, GPU optical-flow advection, pan-compensated EMA, C0 depth crossfade, 2-pass GPU upscaling, and OpenXR/controller recentering.

---

## 1. Extension Contexts

- **Content Scripts:** Media scan, frame capture, playback continuity, HRTF spatial audio, and Shadow DOM WebGL2/WebXR stage.
- **Service Worker (`background`):** Settings storage, offscreen lifecycle, CORS proxy, `tabCapture`/crop fallback, cross-page video resume, and audio focus.
- **Offscreen Document (`offscreen.html`):** Serialized ONNX Runtime Web (`WebGPU` → `WASM SIMD`) for depth, AI SR, and scene tuning.

```mermaid
flowchart TB
  subgraph Page["Host Page (Top Frame & Iframes)"]
    Media["Media Elements"]
    Detector["MediaDetector\n& DomVisibility"]
    Overlay["SpatialOverlay\n& FrameSource"]
    Controllers["VideoController,\nSpatialAudio & AudioFocus"]
    RenderA["SpatialRenderer\n(WebGL2 + WebXR)"]
    Media --> Detector
    Detector --> Overlay
    Overlay --> RenderA
    Overlay <--> Controllers
  end

  subgraph Ext["Extension Contexts"]
    SW["service_worker.ts"]
    Popup["popup.html\nSettings"]
    Offscreen["offscreen.html\n(Depth V2/V3/MoGe-2 + AI SR)"]
    Cache["CacheStorage\n(ONNX Weights)"]
    Tuner["scene_tuner.ts"]
    Viewer["viewer.html\n(tabCapture Fallback)"]
    RenderB["SpatialRenderer\n(WebGL2 + WebXR)"]

    SW <--> Popup
    SW <--> Offscreen
    Offscreen <--> Cache
    Offscreen --> Tuner
    SW <--> Viewer
    Viewer --> RenderB
  end

  SW <-->|"chrome.runtime"| Overlay
```

---

## 2. Runtime Flow

```mermaid
sequenceDiagram
  autonumber
  participant Page as Content Script
  participant SW as Service Worker
  participant Offscreen as Offscreen ORT

  Page->>SW: SPATIAL_AUDIO_FOCUS (active)
  SW-->>Page: SYNC_FRAME_AUDIO_FOCUS (mute sibling frames & tabs)

  Page->>Page: Mount WebGL2 canvas & enter WebXR
  Note right of Page: Defer WebGPU ONNX 320ms until XR swapchain is ready

  Page->>Page: Capture frame via FrameSource
  alt Direct capture succeeds
    Note right of Page: Use direct canvas or video frame
  else Static image or canvas CORS-tainted
    Page->>SW: CAPTURE_VISIBLE_TAB
    SW-->>Page: Tab JPEG cropped to element rect
  else Protected live video or Permissions-Policy blocked XR
    Page->>SW: OPEN_TAB_CAPTURE_VIEWER
    SW-->>Page: Opens muted viewer.html with tabCapture streamId
  end

  Page->>SW: ESTIMATE_DEPTH (raw RGB or frame + maxDim)
  SW->>Offscreen: Forward with modelBaseUrl & depthModel
  Offscreen-->>SW: Stabilized 16-bit disparity map (WebGPU or WASM)
  SW-->>Page: Depth map response

  opt Super-Resolution AI mode (static media or paused video)
    Page->>SW: SUPER_RESOLVE_FRAME (WebP frame via captureForSr)
    SW->>Offscreen: Forward with srModelBaseUrl & srModel
    Offscreen-->>SW: Swin2SR / Real-ESRGAN 1080p-capped WebP frame
    SW-->>Page: Upscaled frame response
  end

  opt First frame with gemmaAutoTune enabled
    Page->>SW: TUNE_SCENE
    SW->>Offscreen: Built-in AI, Ollama Gemma, or histogram heuristic
    Offscreen-->>SW: Bounded tuning preserving preset relief & VAC comfort
    SW-->>Page: Scene tuning response
  end

  opt Cross-page video Prev, Next, or autoplay redirect
    Page->>SW: SET_PENDING_VIDEO_RESUME
    SW-->>Page: Auto-resumes spatializer on next page load
  end
```

---

## 3. Code Layout

| Layer | Files | Responsibility |
| --- | --- | --- |
| **Manifest & Assets** | `public/manifest.json`, `public/assets/venice_sunrise_ibl.jpg` (+ `.license`) | MV3 permissions, split Incognito, WASM CSP, CC0 IBL sky dome + `.license` sidecars. |
| **Popup & Viewer** | `src/popup/popup.ts`, `src/viewer/viewer.ts` | Settings/model/cache UI and `1080p` `tabCapture` XR viewer (`Crop: Media` / `Full Tab`, preset-safe auto-tune). |
| **Service Worker** | `src/background/service_worker.ts` | Offscreen lifecycle, CORS proxy, visible-tab crop, capture tokens (`60s`), video resume (`20s`), audio sync. |
| **Offscreen ORT** | `src/offscreen/inference.ts` | Serialized `WebGPU`/`WASM` queue for depth + tiled AI SR, LRU caches, buffer reuse, tensor disposal, scene tuning. |
| **Content Discovery** | `src/content/index.ts`, `media_detector.ts`, `dom_visibility.ts` | Open-Shadow DOM scan, occlusion/overflow filtering, video lifecycle hooks, cross-page auto-resume. |
| **Content Stage** | `src/content/spatial_overlay.ts`, `frame_source.ts`, `video_controller.ts`, `spatial_audio.ts`, `audio_focus.ts` | Shadow DOM stage, direct XR entry + cold retry, raw RGB & WebP SR capture, playback/Next-Prev, HRTF audio, mute focus. |
| **Preprocessing** | `src/shared/depth_preprocess.ts`, `sr_preprocess.ts`, `media_patterns.ts` | NCHW LUTs, `1/z` & sky-mask decoding, pan-compensated EMA, `computeOptimalSrPlan()`, `applySoftAntiRingingClamp()`. |
| **XR Renderer** | `src/shared/spatial_renderer.ts`, `vr_comfort.ts`, `ibl_env.ts`, `platform_compat.ts` | Capability-sized `192×108`/`128×72` mesh, zero-flush WebXR `1080p` GPU SR, optical flow, `1024×576` JBU + 2-ring inpainting, 1-ring topological cliff discard + 4-tap Tent-RGSS AA, 6DoF stereo, IBL floor, recenter, HUD. |
| **Infra & Eval** | `model_cache.ts`, `scene_tuner.ts`, `security.ts`, `spatial_eval.ts`, `storage.ts`, `perf_trace.ts` | Streaming model cache, people-pop scene tuner, SSRF/MIME/prompt guards, 8-gate evaluator, `v13` settings, opt-in `AS:*` Perfetto tracing. |

---

## 4. Core Subsystems

### 4.1 Media Detection & Capture

- **Discovery (`MediaDetector` + `dom_visibility.ts`):** Scans `<video>`, `<img>`/`<picture>`, `<canvas>`, `<svg><image>`, and CSS backgrounds across `document` and open Shadow DOM (`<= 450` style checks/scan).
- **Resilient `<video>` hooks:** Tolerates player click-shields/captions (`ancestor depth <= 6`), reacts to `loadedmetadata`/`playing`/`resize`, deduplicates posters, and ignores hidden/clipped banners.
- **Fallback chain (`FrameSource`):** Direct draw → `FETCH_IMAGE_DATA_URL` → cropped `CAPTURE_VISIBLE_TAB` (static tainted) → `viewer.html` (`chrome.tabCapture`).

### 4.2 Depth Inference, Stabilization & Hybrid Super-Resolution

- **Fast transport:** Video depth `<= 336×224` sends zero-JPEG raw RGB (`rawRgbBase64`); larger frames use `OffscreenCanvas.convertToBlob`.
- **Adaptive resolution:** WebGPU runs full resolution (`336px` video / `392px` stills); WASM video adapts within `154..224px` (`10s` cooldown).
- **Temporal stability (`depth_preprocess.ts`):**
  - Supports native V3 `S=2` temporal attention on fast WebGPU and **MoGe-2** metric + sky-mask outputs.
  - Asymmetric damped `floorZ` prevents room-breathing; RGB+depth cut detector snaps EMA & GPU crossfade (`0 ms`).
  - RGB-guided, pan-compensated EMA + LUT-accelerated shaping (`shapeLut`) & bilateral filter (`EXP_NEG_LUT`) + 16-bit `depth16Base64` (`R16F`) eliminates trailing ghosts and banding while cutting CPU post-processing overhead.
- **Live GPU SR (`gpu` default, 90fps):**
  - Pass 1 (`easuProgram` → `TEXTURE14`): 5-tap soft-clamped Catmull-Rom upscales any `< 1080p` media (360p/480p/720p/900p, orientation-aware) to `1080p` using zero-mipmap-flush `gl.LINEAR` in WebXR (auto-switches to `LINEAR_MIPMAP_LINEAR` + 8× anisotropy only on minified `< 85%` desktop/SBS views); `>= 1080p` media bypasses (`0 ms`) to preserve original quality.
  - Pass 2 (`SCREEN_FRAG`): full-footprint AMD FSR 1.0 RCAS (`0.68` upscaled with `-0.40` mip bias / `0.42` native) with `NaN`-safe white clamping.
- **Paused/Still AI SR (`ai` mode):**
  - WebP `q=0.95` `captureForSr()` preserves native 480p without ViT 14-px distortion or double-lossy JPEG.
  - `computeOptimalSrPlan()`: `960/640` WebGPU input with `384/256` tiles, safe WASM tile caps, `1920×1080` WebP `q=0.92` IPC output.
  - `applySoftAntiRingingClamp()` tames GAN halos (`realesr-general-x4v3`); failed WASM sessions are evicted cleanly.

### 4.3 WebGL2 / WebXR Two-Layer Stereo & GPU Layout

- **Render passes (once per frame before stereo eyes):**
  - **Pass 0 (`flowProgram`):** `128×72` texture-gated `±2` diamond optical flow (`2.2`-texel cap) + 5-tap confidence-weighted consensus in Pass A prevents false depth advection across flat shirts/faces.
  - **Pass A (`jbuProgram`):** Fast 8-tap `1024×576 RGBA16F` RGB-guided JBU + 12-tap 2-ring horizontal bg envelope (~33% fewer fetches) with identical-color bilateral self-healing, full `r1+r2` outer bokeh masking (`fgMask`), and `< 0.035` crossfade tail coalescing.
  - **Pass B1/B2 (`inpaintProgram`):** `512×288` 2-step ping-pong 2-ring (20-tap) coherent-side directional fill (`~10.3%` reach, stepping past 2–3px bokeh rims).
  - **Pass C (`easuProgram`):** Default `1920×1080` (`1080×1920` portrait) 5-tap Catmull-Rom FBO (`TEXTURE14`, `< 1080p` only; zero-flush `gl.LINEAR` in WebXR on both `colorTex` `<= 1080p` and `srUpscaleTex`, mipmapped on 4K & minified desktop/SBS).
- **Eye pass (`screenProgram` on GPU-capability `192×108` / `128×72` mesh):**
  - **Layer 0:** Watertight background sheet with `polygonOffset(2, 4)`, branched RCAS/inpaint skip (~35% less fragment bandwidth), and rim-muted sharpening.
  - **Layer 1:** Exact 1-ring (`gs = uGridStep`) binary topological cliff partition with wide-subject `rBg3` boundary guard, double-locked zero-derivative outer-cliff discard (`vIsRealFg < 0.001 && vCliffLift > 0.001 && (gPix.r - gPix.b) < 0.08`), **one-sided background-gated 4-tap Tent-RGSS** (`0.30`/`0.78` taps, zero interior body/nose holes), `0.35px` rim decontamination, and mip-bias-scaled rim RCAS mute.
  - **Projection (`SCREEN_VERT`):** Diopter-bounded `tanh` inverse-depth along live 6DoF mid-eye rays (`uHeadLocalPos`, `0.000°` ray error).
- **Clinical stereo envelope (`v13` defaults: `People / Portrait`, `2.7 m`, `depthScale 0.30`, `convergence 0.49`):**

| Layer | Default Z | Role / Metric |
| --- | --- | --- |
| **Peak Foreground (`POP`)** | `~ -1.86 m` | `+0.84 m` pop (`+0.34 m` ahead of HUD), `0.037 D` VAC (`1.97°` vergence). |
| **XR HUD Panel** | `-2.20 m` | Below `68° × 48°` screen, cleanly behind peak pop-out. |
| **Virtual Screen** | `-2.70 m` | Relaxed cinema plane (`1.1–4.5 m` adjustable). |
| **Deep Background** | `~ -3.44 m` | `0.74 m` recession; `0.905°` total vergence span (`<= 1.0°` comfort cap). |

- **Isolated texture units (`TEXTURE0..14`):**

| Unit | Texture | Purpose |
| --- | --- | --- |
| `TEXTURE0` | `colorTex` | Mipmapped, 8×-anisotropic source video/image color. |
| `TEXTURE1` | `depthTex` | Current `R16F` (16-bit, `R8` fallback) depth map. |
| `TEXTURE2` | HUD panels | Mipmapped, 8×-anisotropic Canvas 2D buttons & reticle. |
| `TEXTURE3` | `prevDepthTex` | Previous `R16F` depth map for C0-continuous GPU crossfade. |
| `TEXTURE4` | `envTex` | Packaged CC0 `venice_sunrise_ibl.jpg` equirectangular panorama. |
| `TEXTURE5` | `guidedDepthTex` | `1024×576` `RGBA16F` RGB-guided JBU depth/cliff/envelope/mask. |
| `TEXTURE6..7` | `bgInpaintTexA/B` | `512×288` ping-pong 2-ring directional background inpainting buffers. |
| `TEXTURE8..9` | `envAmbTexA/B` | `16×8` ping-pong `2.2 s` EMA ambient mood buffers. |
| `TEXTURE10..13` | `flowRef/Live/Field` | `128×72` GPU optical-flow snapshot & motion field buffers. |
| `TEXTURE14` | `srUpscaleTex` | Default `1080p` Pass-1 Catmull-Rom FBO (`< 1080p` only; zero-flush `gl.LINEAR` in WebXR, mipmapped on minified desktop/SBS). |

- **WebXR entry, native scale & recenter:**
  - Synchronous `requestSession` inside click stack; defers WebGPU ONNX by `320 ms`; auto-retries cold 0-frame resets.
  - Uses full `getNativeFramebufferScaleFactor` (up to `4.0×` desktop / `2.0×` Android), `requestViewportScale(1.0)`, and up to `90Hz`.
  - Handles `xrRefSpace` `'reset'` (OpenXR hardware recenter), HUD `RECENTER`, thumbstick click (`buttons[3]`), and cold-start emulated/zero-pose auto-reanchoring (`<= 15` frames).

### 4.4 VR Environments & 6DoF Stereo Floor

- **Modes (`envProgram` + `ibl_env.ts`):** `ambient` (`2.2 s` EMA halo, default), `void` (obsidian), and `venice` (CC0 twilight dome via `R^T` world-locked rays).
- **Stereo floor (`uEyeRelPos`):** Per-eye ray intersection with `y = -1.45 m` gives true binocular parallax and subtle acoustic grid cues (disabled in `immersive-ar`).

### 4.5 Material 3 Expressive UI, Auto-Hide XR HUD & Video Continuity

- **Unified Material 3 Expressive UI:** Shared obsidian-lavender tonal surface tokens, full stadium pills, M3 pill switches, vertical-handle sliders, and M3 Primary/Error containers across Popup, On-Page Trigger, 3D Stage Overlay, XR Tab Viewer, and WebXR dock.
- **Elevated XR HUD:** Dock top anchored at `-20.8°` (`-0.38 × absZ`, ~7° closer to FOV center), `2200 px/m` (`minFontPx: 40`) aspect-matched canvases with `-0.55` LOD bias, spatial hover pop (`+10mm` Z lift, `1.045×` scale), vertical-handle M3 seek slider, and uncapped laser hit distance.
- **Auto-hide & Continuity:** Dismisses after `3s` (`XR_HUD_AUTO_HIDE_MS = 3000`); empty-space click or grip/trigger wakes without firing hidden buttons; rebinds SPA `<video>` swaps and arms `SET_PENDING_VIDEO_RESUME` (`20s` TTL) across full-page `Next`/`Prev` redirects.

### 4.6 Audio Focus & HRTF Spatial Audio

- **Audio isolation (`audio_focus.ts`):** Mutes sibling media, iframes (`SYNC_FRAME_AUDIO_FOCUS`), and prior spatialized tabs (`SPATIAL_AUDIO_FOCUS`); restores on exit.
- **HRTF (`spatial_audio.ts`):** Routes CORS-safe videos through `WeakMap`-cached `MediaElementAudioSourceNode → PannerNode` (`HRTF`) updated every XR/orbit frame.

### 4.7 Security & Perfetto Tracing

- **Guards:** `sender.id === chrome.runtime.id`, extension-only capture/cache IPC, `60s` token TTL, SSRF-safe `image/*` proxy (`15 MB` cap), HTTPS/loopback model URLs, and `sanitizePromptTitle()`.
- **Perfetto (`perf_trace.ts`):** Disabled by default (`0` overhead); emits cross-process `AS:*` `blink.user_timing` spans when enabled.

---

## 5. Build, Verification & Evaluation

| Suite | Command | Coverage |
| --- | --- | --- |
| **Lint, Typecheck, Build & Unit** | `npm run lint && npm run typecheck && npm test && npm run build` | Biome + 110-char lint, `tsc`, esbuild `dist/`, **15 Vitest suites (81 tests)**. |
| **Objective Math Eval** | `npm test` (`tests/spatial_eval.test.ts`) | **8-category scorecard (`97.8/100 A+`, 5/8 at `100/100`)**: stereo/VAC, `100/100` 1-ring cliff + 4-tap Tent-RGSS AA, anti-waving, anti-flicker, HUD, HRTF audio, XR max-res, 480p → 1080p SR. |
| **Visual Quality & 480p SR E2E** | `node tests/e2e/visual_quality_eval.mjs` | 5 real-media Chrome cases (**`93.3/100 A`**, 38% tear/silhouette weight): `100` stereo, `100` ghost/cut, `99.8` SR, rim comb/slit, interior body tear, detached Layer-0 ghost-arc, spike gates, 4K 360°, 12-frame moving video, H.264 480p → 1080p. |
| **Objective Pixel Eval** | `node tests/e2e/objective_eval.mjs` | Live Chrome linearity, foreground SBS disparity, edge feathering, and comfort bounds. |
| **Full Chrome MV3 E2E** | `npm run test:e2e` | `spatial_e2e.mjs` (media patterns, stereo, WebXR, mobile) + `common_ui_e2e.mjs` (UI, Incognito, audio, video continuity). |
| **Model & Perfetto Checks** | `npm run verify-model` / `node tests/e2e/perfetto_trace_e2e.mjs` | Local ONNX tensor check and cross-process `AS:*` Perfetto trace capture. |
| **Benchmarks** | `npm run bench:models` / `npm run bench:sr` / `spatializer_bench.mjs` | Commercial VR depth benchmark, commercial 480p → 720p/1080p SR benchmark, and CPU/Chrome latency suite. |
