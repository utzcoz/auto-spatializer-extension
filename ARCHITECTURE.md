# Auto Spatializer — Architecture

Manifest V3 Chrome extension (`"incognito": "split"`) turning web media into local real-time 3D WebXR across Linux/SteamOS, Windows, and Android.

*Companion research surveys: [Depth Spatialization Survey](docs/depth-spatialization-overview.md) · [Image & Video Upscaling Survey](docs/video-upscaling-overview.md).*

## Design Principles

- **Non-invasive DOM:** Host DOM nodes and streaming manifests stay untouched.
- **Commercial-safe local AI:** On-demand `CacheStorage` models (Incognito memory fallback):
  - Depth: **DA-V2 Small** FP16/Q4 default (Apache-2.0), **MoGe-2 ViT-S** (MIT), **Distill-Any-Depth** (MIT), **DA-V3 Small/Base** (Apache-2.0).
  - Super-Resolution: **Swin2SR RealWorld 4×** default (Apache-2.0), **Real-ESRGAN 4×v3** (BSD-3-Clause), **Swin2SR 2× Classical / Light Q4** (Apache-2.0).
- **Zero-dizziness stereo:** `2.7 m` screen (`78° × 49°` 16:9 FOV, `54°` portrait), explicit `+1.05 m` people pop (`2.48 m` span, `1.34°` vergence span, `0.107 D` VAC), `0.000°` 6DoF rays, and `R16F` depth.
- **90Hz tear-free silhouettes & adaptive tiers:** Three GPU tiers (`high` `192×108` / `1024×576 RGBA16F` / 2-pass Layer 1 + 8-tap Double-RGSS; `balanced` `96×54` / `384×216 RGBA8` / `10.03×` fetch savings; `low` `64×36` / `224×126 RGBA8` / `15.43×` fetch savings) with runtime thermal auto-downgrade.
- **90Hz WebXR pipeline:** Isolated `TEXTURE0..14`, raw RGB video transport + static-frame ONNX skip, GPU optical-flow advection, pan-compensated EMA, C0 depth crossfade, noise-gated 2-pass / single-pass GPU upscaling, thumbstick seek, and OpenXR/controller recentering.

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
| **XR Renderer** | `src/shared/spatial_renderer.ts`, `vr_comfort.ts`, `ibl_env.ts`, `platform_compat.ts` | 3-tier adaptive presets (`192×108`/`96×54`/`64×36`), noise-gated 2-pass & single-pass SR, optical flow, JBU + inpainting, 1-ring cliff discard + 8-tap Double-RGSS / 4-tap Tent-RGSS, 6DoF stereo, IBL floor, recenter, thumbstick seek, HUD. |
| **Infra & Eval** | `model_cache.ts`, `scene_tuner.ts`, `security.ts`, `spatial_eval.ts`, `storage.ts`, `perf_trace.ts` | Streaming model cache, people-pop scene tuner, SSRF/MIME/prompt guards, 12-gate evaluator, `v17` settings, opt-in `AS:*` Perfetto tracing. |

---

## 4. Core Subsystems

### 4.1 Media Detection & Capture

- **Discovery (`MediaDetector` + `dom_visibility.ts`):** Scans `<video>`, `<img>`/`<picture>`, `<canvas>`, `<svg><image>`, and CSS backgrounds across `document` and open Shadow DOM (`<= 450` style checks/scan).
- **Resilient `<video>` hooks:** Tolerates player click-shields/captions (`ancestor depth <= 6`), reacts to `loadedmetadata`/`playing`/`resize`, deduplicates posters, and ignores hidden/clipped banners.
- **Fallback chain (`FrameSource`):** Direct draw → `FETCH_IMAGE_DATA_URL` → cropped `CAPTURE_VISIBLE_TAB` (static tainted) → `viewer.html` (`chrome.tabCapture`).

### 4.2 Depth Inference, Stabilization & Hybrid Super-Resolution

- **Fast transport:** Video depth `<= 336×224` sends zero-JPEG raw RGB (`rawRgbBase64`) with aligned 32-bit word `preSharpenRgbaInPlace` (`~0.23 ms`); larger frames use `OffscreenCanvas.convertToBlob`.
- **Adaptive resolution & pacing:** WebGPU runs full resolution (`336px` video / `392px` stills, `140px` adaptive floor); WASM video starts at tier `initialDepthMaxDim` (`154px` low, `182px` balanced, `252px` high) and adapts down to `126px`, with tier-aware depth pacing (`~15 Hz` low, `~24 Hz` balanced) and static-frame ONNX skip when settled frames match.
- **Temporal stability (`depth_preprocess.ts`):**
  - Supports native V3 `S=2` temporal attention on fast WebGPU and **MoGe-2** metric + sky-mask outputs.
  - Asymmetric damped `floorZ` prevents room-breathing; RGB+depth cut detector snaps EMA & GPU crossfade (`0 ms`).
  - RGB-guided, pan-compensated EMA + LUT-accelerated shaping (`shapeLut`) & bilateral filter (`EXP_NEG_LUT`) + 16-bit `depth16Base64` (`R16F`) eliminates trailing ghosts and banding while cutting CPU post-processing overhead.
- **Live GPU SR (`gpu` default, 90fps) with `SR_UPSCALER_CONSTANTS` / `SPATIAL_EASU_FRAG_SOURCE` TS↔GLSL parity:**
  - Pass 1 (`easuProgram` → `TEXTURE14`): 5-tap Catmull-Rom (`pass1KeysAlpha = 0.50`, `pass1MidDevMax = 0.16`) with 5-tap cross-span noise gating (`pass1NoiseSpanLo/Hi = 0.032 / 0.072`, `pass1NoiseDevMin = 0.0`) upscales `< 1080p` media (360p/480p/720p/900p, orientation-aware) to `1080p` using zero-flush `gl.LINEAR` in WebXR (auto-switching to `LINEAR_MIPMAP_LINEAR` + 8× anisotropy only on minified `< 85%` desktop/SBS views); `>= 1080p` bypasses (`0 ms`).
  - Pass 2 (`SCREEN_FRAG`): full-footprint AMD FSR 1.0 RCAS (`rcasLobeMin = -0.22`) and balanced 3-tap SR with local luma-span noise gating (`rcasNoiseSpanLo/Hi = 0.012 / 0.028`) and depth-cliff bypass (`rcasNoiseDepthBypassLo/Hi = 0.06 / 0.16`) so `edgeAtten` governs silhouettes cleanly (`1.0315×` flat-noise ratio vs `1.6253×` ungated, `0%` ringing), plus low-end single-pass green-gated SGSR (`+0.969 dB`, `0%` ringing).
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
- **Eye pass (`screenProgram` on adaptive `192×108` / `96×54` / `64×36` mesh):**
  - **Layer 0:** Watertight background sheet with `polygonOffset(2, 4)`, branched RCAS/inpaint skip (`layer0FastPath`), and rim-muted sharpening.
  - **Layer 1:** Exact 1-ring (`gs = uGridStep`) binary topological cliff partition with wide-subject `rBg3` boundary guard, double-locked zero-derivative outer-cliff discard (`vIsRealFg < 0.001 && vCliffLift > 0.001 && (gPix.r - gPix.b) < 0.08`), **8-tap Double-RGSS** (`high`) or **4-tap Tent-RGSS** (`balanced`/`low`), `0.75px` rim decontamination, and mip-bias-scaled rim RCAS mute.
  - **Projection (`SCREEN_VERT`):** Diopter-bounded `tanh` inverse-depth along live 6DoF mid-eye rays (`uHeadLocalPos`, `0.000°` ray error).
- **Adaptive 3-tier tile-GPU roofline (`RENDER_TIER_PRESETS`, per 90Hz stereo frame):**

| Tier | Mesh | Guided JBU | Inpaint | SR / Layer 1 | VRAM | Tex Fetches / Frame |
| --- | --- | --- | --- | --- | ---: | ---: |
| **`high`** | `192×108` | `1024×576 RGBA16F` | `512×288` (2-pass) | 2-pass EASU+RCAS, 2-pass L1 (8-tap RGSS) | `13.68 MB` | `65.59M` (`1.0×`) |
| **`balanced`** | `96×54` | `384×216 RGBA8` | `192×108` (1-pass) | 1-pass 3-tap SR, 1-pass L1 (4-tap RGSS) | `0.54 MB` | `6.54M` (**`10.03×`** fewer) |
| **`low`** | `64×36` | `224×126 RGBA8` | `112×63` (1-pass) | 1-pass 1-tap SR, 1-pass L1 (4-tap RGSS) | `0.13 MB` | `4.25M` (**`15.43×`** fewer) |

- **Clinical stereo envelope (`v17` defaults: `People / Portrait`, `FOCUS: POP`, `2.7 m`):**

| Layer | Default Z | Role / Metric |
| --- | --- | --- |
| **Peak Foreground (`POP`)** | `~ -1.65 m` | `+1.05 m` pop (`+0.55 m` ahead of HUD), `0.107 D` VAC (`2.23°` vergence). |
| **XR HUD Panel** | `-2.20 m` | Below `78° × 49°` screen, cleanly behind peak pop-out. |
| **Virtual Screen** | `-2.70 m` | Relaxed cinema plane (`1.1–4.5 m` adjustable). |
| **Deep Background** | `~ -4.12 m` | `1.42 m` recession; `1.34°` total vergence span (`0.257` comfort disparity ratio). |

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

- **WebXR entry, native scale, seek & recenter:**
  - Synchronous `requestSession` inside click stack; defers WebGPU ONNX by `320 ms`; auto-retries cold 0-frame resets.
  - Uses full `getNativeFramebufferScaleFactor` (up to `4.0×` desktop / `2.0×` Android), `requestViewportScale(1.0)`, and up to `90Hz`.
  - Handles `xrRefSpace` `'reset'` (OpenXR hardware recenter), HUD `RECENTER`, thumbstick click (`buttons[3]`), thumbstick left/right `±10s` video seek (`XR_STICK_SEEK_CONSTANTS`: `0.60`/`0.30` hysteresis, `1.4×` horizontal dominance, `420ms`/`220ms` hold repeat), and cold-start emulated/zero-pose auto-reanchoring (`<= 15` frames).

### 4.4 VR Environments & 6DoF Stereo Floor

- **Modes (`envProgram` + `ibl_env.ts`):** `ambient` (`2.2 s` EMA halo, default), `void` (obsidian), and `venice` (CC0 twilight dome via `R^T` world-locked rays).
- **Stereo floor (`uEyeRelPos`):** Per-eye ray intersection with `y = -1.45 m` gives true binocular parallax and subtle acoustic grid cues (disabled in `immersive-ar`).

### 4.5 Material 3 Expressive UI, Auto-Hide XR HUD & Video Continuity

- **Unified Material 3 Expressive UI:** Shared obsidian-lavender tonal surface tokens, full stadium pills, M3 pill switches, vertical-handle sliders, and M3 Primary/Error containers across Popup, On-Page Trigger, 3D Stage Overlay, XR Tab Viewer, and WebXR dock.
- **Elevated XR HUD:** Dock top anchored at `-20.8°` (`-0.38 × absZ`, ~7° closer to FOV center), `2200 px/m` (`minFontPx: 40`) aspect-matched canvases with `-0.55` LOD bias, spatial hover pop (`+10mm` Z lift, `1.045×` scale), vertical-handle M3 seek slider, and uncapped laser hit distance.
- **Auto-hide & Continuity:** Dismisses after `3s` (`XR_HUD_AUTO_HIDE_MS = 3000`); empty-space click or grip/trigger wakes without firing hidden buttons; rebinds same-page multi-episode `<video>` swaps seamlessly while cleanly auto-exiting WebXR when full-page or SPA navigation occurs.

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
| **Lint, Typecheck, Build & Unit** | `npm run lint && npm run typecheck && npm test && npm run build` | Biome + 110-char lint, `tsc`, esbuild `dist/`, **16 Vitest suites (121 tests)**. |
| **Objective Math Eval** | `npm test` (`tests/spatial_eval.test.ts`) | **12-category scorecard (`100/100 A+`, 12/12 PASS, `78.7/100` headroom)**: stereo/VAC, people-in-video 3D, geometric linearity, silhouette AA, temporal stability, anti-flicker, HUD, HRTF audio, XR max-res, 480p → 1080p SR (`1.0315×` flat-noise, `0%` ringing, SGSR `+0.969 dB`), low-end performance budget, wild-media boundaries. |
| **Visual Quality & 480p SR E2E** | `node tests/e2e/visual_quality_eval.mjs` | 5 real-media Chrome cases (**`93.9/100 A`**, `0` runtime errors): `100` stereo, `100` ghost/cut, `1.475` orbit spike excess, `89.4` SBS GPU, 4K 360°, 12-frame moving video, Case 5 H.264 480p → HD (`+0.018 dB` PSNR, `+0.0024` SSIM, `+0.0031` edge corr). |
| **Multi-Pattern Video Eval** | `npm run test:eval:videos` (`node tests/e2e/video_patterns_eval.mjs`) | **10/10** licensed real-world video patterns under continuous playback. |
| **Objective Pixel Eval** | `node tests/e2e/objective_eval.mjs` | Live Chrome linearity, foreground SBS disparity, edge feathering, and comfort bounds. |
| **Full Chrome MV3 E2E** | `npm run test:e2e` | `spatial_e2e.mjs` (media patterns, stereo, WebXR + thumbstick seek, mobile, auto-exit on new page) + `common_ui_e2e.mjs` (UI, Incognito, audio, continuity). |
| **Model & Perfetto Checks** | `npm run verify-model` / `node tests/e2e/perfetto_trace_e2e.mjs` | Local ONNX tensor check and cross-process `AS:*` Perfetto trace capture. |
| **Benchmarks** | `npm run bench:rsi` / `bench:models` / `bench:sr` | 12-gate RSI perf + CPU/tile-GPU roofline (`10.03×` balanced / `15.43×` low), commercial VR depth & 480p → 720p/1080p SR benchmarks. |
