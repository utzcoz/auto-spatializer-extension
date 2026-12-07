# Auto Spatializer — Architecture

Auto Spatializer is a Manifest V3 Chrome extension (`"incognito": "split"`) that
converts 2D web videos, images, canvases, SVGs, and CSS background images into
real-time 3D WebXR views locally across Linux/SteamOS, Windows, and Android.

**Key Design Principles**
- **Non-invasive DOM:** Host DOM nodes stay untouched and media streams are never intercepted.
- **100% local commercial-safe AI:** Depth (**Depth Anything V2 Small** `FP16 ~48 MB` default on
  `shader-f16` WebGPU with automatic `Q4 ~26 MB` WASM/non-F16 selection, Apache-2.0; plus optional
  **MoGe-2 ViT-S** MIT, **Distill-Any-Depth Small** MIT/Apache-2.0, and **Depth Anything V3 Small /
  Base** Apache-2.0) and optional Super-Resolution (**Swin2SR RealWorld 4×** default ~28 MB
  Apache-2.0, **Real-ESRGAN General 4×v3** ~4.9 MB BSD-3-Clause, **Swin2SR 2× Classical**, and
  **Swin2SR Light 2× Q4** ~5.7 MB Apache-2.0) download on demand into `CacheStorage` (with an
  in-memory fallback for restricted Incognito sessions).
- **Clinical zero-dizziness stereo geometry:** Two-layer 1024×576 `RGBA16F` RGB-guided JBU +
  coherent-side directional background disocclusion inpainting, **4× Tent-RGSS sub-pixel silhouette
  anti-aliasing** with view-invariant cliff rejection, **16-bit `R16F` depth precision**, cyclopean
  6DoF ray alignment (`0.000°` ray error), `2.7 m` relaxed theater distance (`68° × 48°` FOV),
  `0.84°` total vergence span, and `0.023 D` foreground VAC centered near the VR optical focal plane.
- **Flicker-free 90Hz WebXR:** Dedicated texture units (`TEXTURE0..14`), zero-JPEG raw RGB video
  transport, 90Hz GPU coarse optical-flow depth advection, RGB-guided pan-compensated temporal EMA,
  adaptive C0-continuous GPU depth crossfade (`0 ms` cut snap / `85–165 ms` smooth), **2-pass
  WebGL2 5-tap Catmull-Rom + AMD FSR 1.0 RCAS** live upscaling, `requestVideoFrameCallback`-gated
  uploads, true 6DoF binocular stereo floor, reliable OpenXR/controller recentering, and maximum
  native XR resolution.

---

## 1. Extension Contexts

- **Content Scripts (Host Page):** Media discovery, overflow-clipped/occlusion-aware visibility
  checks, frame capture, video playback/continuity, HRTF spatial audio, and WebGL2/WebXR
  rendering inside closed Shadow DOM hosts.
- **Service Worker (`background`):** Brokers `chrome.storage.local` settings, offscreen
  lifecycle, CORS image fetches, static crop / `tabCapture` fallback sessions, cross-page
  video resume state, and cross-frame/tab audio focus.
- **Offscreen Document (`offscreen.html`):** Runs serialized ONNX Runtime Web
  (`WebGPU` -> `WASM SIMD` fallback) inference for commercial Depth V2/V3/MoGe-2/Distill,
  Swin2SR/Real-ESRGAN, and optional Gemma/heuristic scene tuning.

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
| **Manifest & Assets** | `public/manifest.json`<br>`public/assets/venice_sunrise_ibl.jpg` (+ `.license`) | MV3 permissions (`storage`, `offscreen`, `tabCapture`, `activeTab`), split Incognito, WASM CSP, and packaged CC0 twilight equirectangular panorama (`web_accessible_resources`) with `.license` sidecars. |
| **Popup & Viewer UI** | `public/popup.html`, `src/popup/popup.ts`<br>`public/viewer.html`, `src/viewer/viewer.ts` | Settings UI (commercial depth/SR model selectors & caches, presets, VR environment, distance, comfort, Perfetto toggle) and isolated `tabCapture` XR viewer tab (`Crop: Media` / `Full Tab`). |
| **Service Worker** | `src/background/service_worker.ts` | Offscreen lifecycle & model config caching (`modelBaseUrl`, `srModelBaseUrl`, `depthModel`, `srModel`), CORS image proxy, visible-tab crop capture, `tabCapture` tokens, cross-page video resume (`20s` TTL), and audio sync. |
| **Offscreen ORT** | `public/offscreen.html`<br>`src/offscreen/inference.ts` | Serialized `onnxruntime-web` queue (`WebGPU` with permanent `WASM SIMD` fallback) for Depth V2/V3/MoGe-2/Distill + Swin2SR/Real-ESRGAN, metric-to-disparity + sky-mask handling, optimal tiled SR (`256/384` WebGPU tiles, WASM cap, 1080p WebP IPC cap, GAN anti-ringing), LRU caches, reused buffers, tensor disposal, and scene tuning. |
| **Content Discovery** | `src/content/index.ts`<br>`src/content/media_detector.ts`<br>`src/content/dom_visibility.ts` | Open-`ShadowRoot` media scan (`<video>`, `<img>`/`<picture>`, `<canvas>`, `<svg><image>`, CSS `background-image`), overflow-clipped/occlusion-aware visibility (tolerant of video player chrome/click-shields within ancestor depth `<= 6`), video lifecycle listeners, and cross-page video auto-resume. |
| **Content Stage & Media** | `src/content/spatial_overlay.ts`<br>`src/content/frame_source.ts`<br>`src/content/video_controller.ts`<br>`src/content/spatial_audio.ts`<br>`src/content/audio_focus.ts` | Fullscreen Shadow DOM 3D stage, synchronous direct XR entry with 0-frame cold auto-retry and deferred ONNX warm-up, `requestVideoFrameCallback`-gated GPU uploads, zero-JPEG raw RGB depth capture + dedicated WebP `captureForSr()`, playback/seek/Prev/Next controller, continuous video-switch monitor, HMD-tracked HRTF spatial audio, and mute/restore focus. |
| **Shared Preprocessing** | `src/shared/depth_preprocess.ts`<br>`src/shared/sr_preprocess.ts`<br>`src/shared/media_patterns.ts` | ImageNet/unit LUT NCHW conversion, `1/z` inverse-depth & sky-mask normalization, pan-compensated temporal/spatial depth stabilization, `computeOptimalSrPlan()` tiling & `applySoftAntiRingingClamp()`, Base64 table codec, and URL/rect deduplication. |
| **Shared XR & Rendering** | `src/shared/spatial_renderer.ts`<br>`src/shared/vr_comfort.ts`<br>`src/shared/ibl_env.ts`<br>`src/shared/platform_compat.ts` | WebGL2/WebXR stereo renderer, 2-pass 5-tap Catmull-Rom FBO + AMD FSR 1.0 RCAS live upscaler, 128×72 GPU optical-flow depth advection, 1024×576 `RGBA16F` RGB-guided JBU + 2-step background inpainting, 4× Tent-RGSS silhouette AA, two-layer cyclopean ray-aligned displacement, C0-continuous GPU depth crossfade, 3 selectable VR environments with true 6DoF stereo floor, OpenXR/controller recenter, auto-hiding HUD + `fitButtonLayout`, and native XR scale/mesh adaptation. |
| **Shared Infra & Eval** | `src/shared/model_cache.ts`<br>`src/shared/scene_tuner.ts`<br>`src/shared/security.ts`<br>`src/shared/spatial_eval.ts`<br>`src/shared/storage.ts`, `types.ts`, `webxr.d.ts`, `perf_trace.ts` | Commercial-safe streaming ONNX model registry & cache with Incognito memory fallback, Gemma/histogram tuner, SSRF/MIME/prompt validators, 8-category Objective Spatializer Evaluator, `v10` settings migration/IPC types, and zero-overhead opt-in Perfetto tracing (`AS:*`). |

---

## 4. Core Subsystems

### 4.1 Media Detection & Capture Fallback
- **Multi-pattern discovery (`MediaDetector` + `dom_visibility.ts`):** Tracks `<video>`,
  `<img>`/`<picture>`, `<canvas>`, `<svg><image>`, and CSS `background-image` across
  `document` and open `ShadowRoot`s (`<= 450` style checks/scan).
- **Resilient `<video>` detection:** Never drops `<video>` elements on stale
  `IntersectionObserver` state; tolerates sibling player click-shields, captions/danmaku
  overlays, and fixed player bars sharing an ancestor within `depth <= 6`; reacts to
  `loadedmetadata`/`playing`/`resize` events; rescues offscreen-positioned overlays; and
  deduplicates video posters while ignoring hidden, overflow-clipped, or decorative strip banners.
- **Capture fallback chain:** `FrameSource` gates GPU uploads via
  `getColorTextureSourceIfChanged()` + `requestVideoFrameCallback` and falls back across
  direct canvas draw -> CORS/`FETCH_IMAGE_DATA_URL` -> cropped `CAPTURE_VISIBLE_TAB` (for
  static tainted images/canvases) -> `viewer.html` (`chrome.tabCapture`).

### 4.2 Depth Inference, Video Stabilization & Hybrid Super-Resolution
- **Commercial-safe on-demand model registry (`model_cache.ts`):** Streams selected permissive-license
  depth (`v2-small-fp16` / `v2-small-q4` default, `moge2-vits`, `distill-small`, `v3-small*`,
  `v3-base`) and SR (`swin2sr-realworld-4x` default, `realesr-general-x4v3`, `swin2sr-classical-2x`,
  `swin2sr-light-2x` Q4) weights into `CacheStorage`, falling back to an in-memory cache when
  `CacheStorage` is restricted in Incognito.
- **Zero-JPEG raw RGB & off-main-thread video capture (`frame_source.ts`):** Video depth frames
  `<= 336×224` use zero-JPEG raw RGB transport (`rawRgbBase64`) to eliminate JPEG ringing and
  encode/decode latency; larger frames offload encoding via `OffscreenCanvas.convertToBlob`. Paused
  frames and stills use dedicated aspect-preserving WebP `q=0.95` `captureForSr()`.
- **Adaptive WASM latency control (`inference.ts`):** WebGPU runs at full requested resolution
  (default `336px` quality for video, `392px` for images); WASM video adapts within `154..224px`
  (14px steps) using a 4-frame rolling window and a `10s` cooldown.
- **Anti-waving & anti-ghosting temporal depth (`depth_preprocess.ts` + `inference.ts`):**
  - Supports native Depth Anything V3 **`S=2` multi-frame temporal attention** (`[1, 2, 3, H, W]`)
    on fast WebGPU adapters and **MoGe-2** metric-depth + sky-mask decoding.
  - Converts linear metric depth (`z`) to inverse disparity (`1/z`) with asymmetric temporally damped
    `floorZ` to eliminate room-breathing when near objects enter frame corners.
  - Detects hard editorial cuts via **RGB luma diff + depth diff** (`sceneCut: true`) and snaps both
    CPU EMA and GPU `uDepthLerp` (`0 ms`) immediately without smear.
  - Applies **RGB-guided per-pixel motion-adaptive, pan-compensated EMA** (locks static pixels
    tightly while snapping moving RGB silhouettes cleanly), temporally stabilized percentile bounds,
    and edge-preserving RGB-guided spatial smoothing (`spatialSmooth`).
  - Packs output at **16-bit precision** (`depth16Base64` -> WebGL2 hardware-filtered `R16F`) to
    eliminate 8-bit contour banding on smooth faces and walls.
- **Hybrid 2-Tier Super-Resolution (`spatial_renderer.ts` + `sr_preprocess.ts` + `inference.ts`):**
  - `gpu` mode (default, 90fps live playback): **2-pass WebGL2 pipeline** — Pass 1
    (`easuProgram` -> `srUpscaleTex`, `TEXTURE14`) runs 5-tap soft-clamped Catmull-Rom
    reconstruction once per sub-HD frame (`<= 720p`, `gl.LINEAR` with zero mipmap box-blur, capped
    to active display/VR viewport, bypassed at `0 ms` on native `>= 1080p`); Pass 2 (`SCREEN_FRAG`)
    runs full-footprint **AMD FSR 1.0 RCAS** (`0.50` on upscaled sub-HD / `0.42` on native HD/4K)
    with `NaN`-safe white clamping and strict local 5-tap anti-ringing.
  - `ai` mode (images and paused video frames): Local tiled ONNX restoration (`Swin2SR RealWorld 4×`
    default, `Real-ESRGAN General 4×v3`, `Swin2SR 2× Classical/Light Q4`, 8-entry LRU cache) using
    `computeOptimalSrPlan()` (`960/640` WebGPU native-480p capture with `384/256` tiles, safe WASM
    tiling caps, `1920×1080` WebP `q=0.92` IPC cap, `applySoftAntiRingingClamp()` for GAN halos, and
    poisoned session eviction).

### 4.3 WebGL2 / WebXR Two-Layer Stereo Geometry, Anti-Aliasing & GPU Resource Layout
- **90Hz GPU Optical-Flow Advection + RGB-Guided JBU + Two-Layer Disocclusion:**
  - Pass 0 (`flowDownsampleProgram` + `flowProgram` -> `flowFieldTex`, `TEXTURE10..13`): 128×72
    coarse block-matching optical flow between the depth-reference snapshot and live video advects
    depth cleanly at 90Hz between neural depth updates.
  - Pass A (`jbuProgram` -> `guidedDepthTex`, `TEXTURE5`): **1024×576 `RGBA16F`** (`RGBA8` fallback)
    RGB-guided joint bilateral upsampling blends `prevDepthTex` and `depthTex` at 90Hz
    (`uDepthLerp`), outputting crisp guided foreground depth (`r`), depth gradient (`g`), smooth
    background envelope (`b`), and overhang support mask (`a`).
  - Pass B1/B2 (`inpaintProgram` -> `bgInpaintTexA/B`, `TEXTURE6..7`): 2-step ping-pong
    coherent-side directional background fill prevents contrasting left/right backgrounds from
    bleeding into grey halos behind foreground overhangs.
  - Main Eye Pass (`screenProgram`): draws Layer 0 (watertight background sheet with polygon offset
    + inpainted occluded strips) followed by Layer 1 (crisp overhanging foreground cutout using
    **4× Tent-RGSS sub-pixel silhouette coverage** and **view-invariant UV-space cliff slope
    rejection** `vertUvSlope`, eliminating staircase aliasing, comb-streak tears, and 1px confetti
    speckles along hair and shoulders).
- **Head-tracked cyclopean ray-aligned projection:** `SCREEN_VERT` maps disparity into
  diopter-bounded soft-knee (`tanh`) `1 / -Z` displacement along the ray from the live 6DoF
  mid-eye position (`uHeadLocalPos`), achieving `0.000°` ray angular error under off-center
  head translation while preserving full binocular parallax.
- **Clinical zero-dizziness stereo envelope (`v10` defaults: `People / Portrait`, `screenDistance = 2.7 m`):**

| Layer | Default Z Position | Clinical Metric / Role |
| --- | --- | --- |
| **Peak Foreground (`POP`)** | `~ -1.91 m` | `+0.79 m` pop ahead of screen (`+0.29 m` ahead of HUD), **`0.023 D` VAC** right at the `~2.0 m` VR lens focal plane (`1.92°` vergence). |
| **XR HUD Control Panel** | `-2.20 m` | Floats below the `68° × 48°` cinema screen, cleanly behind peak pop-out. |
| **Virtual Cinema Screen** | `-2.70 m` | Relaxed theater viewing plane (`1.1..4.5 m` adjustable). |
| **Deep Background** | `~ -3.39 m` | Gentle `0.69 m` recession behind screen; **`0.836°` total vergence span** (`<= 1.0°` clinical comfort cap). |

- **Dedicated texture unit isolation (`TEXTURE0..14`):**

| Unit | Texture | Purpose |
| --- | --- | --- |
| `TEXTURE0` | `colorTex` | Mipmapped, 8x-anisotropic live video / image color texture. |
| `TEXTURE1` | `depthTex` | Current `R16F` (16-bit, `R8` fallback) depth map. |
| `TEXTURE2` | HUD panel textures | Mipmapped, 8x-anisotropic Canvas 2D buttons & reticle. |
| `TEXTURE3` | `prevDepthTex` | Previous `R16F` depth map for adaptive C0-continuous GPU crossfade (`0 ms` cut snap / `85–165 ms` smooth). |
| `TEXTURE4` | `envTex` | Packaged CC0 `venice_sunrise_ibl.jpg` equirectangular panorama. |
| `TEXTURE5` | `guidedDepthTex` | 1024×576 `RGBA16F` RGB-guided JBU depth, gradient, background envelope, overhang mask. |
| `TEXTURE6..7` | `bgInpaintTexA/B` | 512×288 ping-pong directional background disocclusion inpainting targets. |
| `TEXTURE8..9` | `envAmbTexA/B` | 16×8 ping-pong `2.2 s` EMA ambient mood color buffers. |
| `TEXTURE10..13` | `flowRef/Live/Field` | 128×72 GPU coarse optical-flow depth advection snapshot and motion field buffers. |
| `TEXTURE14` | `srUpscaleTex` | On-demand viewport-capped `gl.LINEAR` 5-tap Catmull-Rom Pass-1 upscaled surface for sub-HD media. |

- **Maximum WebXR resolution, synchronous direct entry & reliable recentering:**
  - Creates the `xrCompatible` WebGL2 context and calls `navigator.xr.requestSession`
    synchronously inside the click event stack (zero prior `await`), deferring heavy WebGPU
    ONNX loading by `320 ms` so Vulkan swapchain init never contends with model weights.
  - Automatically retries once if a cold OpenXR runtime aborts at `xrFramesRendered === 0`.
  - Listens for `xrRefSpace` `'reset'` events (OpenXR/SteamVR hardware controller recenter),
    re-anchors immediately on the same frame after HUD `RECENTER` or thumbstick click (`buttons[3]`),
    and automatically re-centers if startup frames deliver an `emulatedPosition` or uncalibrated
    zero-origin identity pose (`<= 15` frames).
  - Uses full `XRWebGLLayer.getNativeFramebufferScaleFactor(session)` (up to `4.0x`
    desktop / `2.0x` Android, bounded by `gl.MAX_RENDERBUFFER_SIZE`), calls
    `view.requestViewportScale(1.0)` per view, and requests up to `90Hz`.

### 4.4 World-Locked VR Environments & True 6DoF Stereo Theater Floor
- **3 selectable environments (`envProgram` + `ibl_env.ts`):**
  - `ambient` (default): Ultra-slow `2.2 s` GPU EMA halo (`envAmbTexA/B`) softly illuminating
    a dark serene dome so fast video cuts never pulse peripheral brightness.
  - `void`: Deep obsidian cinema void for pure foreground pop-out.
  - `venice`: Packaged CC0 [`venice_sunrise_ibl.jpg`](public/assets/venice_sunrise_ibl.jpg)
    twilight panorama rendered via world-locked `R^T` sky rays (`writeSkyRayMatrixInto()`).
- **Grounded 6DoF binocular stereo floor (`uEyeRelPos`):** Intersects each eye's true
  per-eye world ray (`eyePos - anchorPos`) with the horizontal rest-frame plane at
  `y = -1.45 m`, producing exact natural binocular floor parallax and subtle acoustic grid
  horizon cues to anchor vestibular balance (skipped in `immersive-ar` passthrough).

### 4.5 Auto-Hiding XR HUD & Seamless Video Continuity
- **Guaranteed-fit high-DPI HUD:** Exact-aspect canvases (`computePanelCanvasSize()`),
  `measureText`-driven auto-fitting (`fitButtonLayout()`), `texSubImage2D` reuse,
  `depthMask(false)` translucency, frosted dock backdrop (`dock-bg`), hover timestamp
  preview pill, and glowing ray reticle with uncapped ray hit distance (`bestHitT = Infinity`).
- **3-second auto-dismiss (`XR_HUD_AUTO_HIDE_MS = 3000`):** Panels automatically hide
  after 3s with no hover/select. Clicking empty space or pressing grip/trigger wakes the
  panels immediately without firing hidden buttons.
- **Continuous next-video spatialization:**
  - *In-page / SPA switches:* Continuous monitor detects `src`/`currentSrc` swaps,
    detached `<video>` replacements, and sibling autoplay takeovers, seamlessly rebinding
    video, temporal depth, and spatial audio **inside the active WebXR session**.
  - *Cross-page navigation:* `VideoController` (`Prev`/`Next`) and `ended`/`pagehide`
    arm `SET_PENDING_VIDEO_RESUME` (`20s` TTL) so full-page redirects automatically resume
    spatialization on the next video (cleared when the user explicitly clicks `Exit`/`Esc`).

### 4.6 Audio Isolation & HMD-Tracked HRTF Spatial Audio
- **Audio isolation (`audio_focus.ts`):** Saves and mutes all other `<video>`/`<audio>`
  elements across the page, open shadow roots, sibling iframes (`SYNC_FRAME_AUDIO_FOCUS`),
  and prior spatialized tabs (`SPATIAL_AUDIO_FOCUS`), restoring original state on exit.
- **HRTF spatial audio (`spatial_audio.ts`):** Routes CORS-safe videos (same-origin,
  `blob:` MSE streams such as YouTube/Bilibili/Twitch, `data:`, `srcObject`, or
  `crossOrigin`) through a `WeakMap`-cached `MediaElementAudioSourceNode -> PannerNode`
  (`panningModel = 'HRTF'`) anchored at the virtual screen world position, updating
  `AudioListener` pose every XR/orbit frame via `setTargetAtTime`.

### 4.7 Security Boundaries & Perfetto Tracing
- **IPC & network hardening:** `service_worker.ts` enforces `sender.id === chrome.runtime.id`,
  limits `GET_CAPTURE_SESSION`/`CLOSE_VIEWER_AND_RETURN` to `viewer.html`, restricts cache
  actions to extension pages, and expires capture tokens after `60s`.
  `fetchImageAsDataUrl()` blocks private/metadata hosts pre- and post-redirect, requires
  `image/*` MIME headers (`15 MB` cap), and sends credentials only same-origin. Custom
  `modelBaseUrl`/`srModelBaseUrl`/Ollama URLs require HTTPS or loopback HTTP; titles are
  sanitized via `sanitizePromptTitle()`.
- **Opt-in Perfetto tracing (`perf_trace.ts`):** Guarded by `perfettoTracing` (default
  `false`) for zero overhead when disabled. When enabled, emits `AS:*` `blink.user_timing`
  spans (`AutoSpatializer: DOM`, `Pipeline`, `Renderer`, `Worker`, `Inference`) across
  all extension processes and clears mark/measure buffers immediately.

---

## 5. Build, Verification & Objective Evaluation

| Suite | Command | What It Verifies |
| --- | --- | --- |
| **Lint, Typecheck, Build & Unit Tests** | `npm run lint && npm run typecheck && npm test && npm run build` | Biome lint/format, 110-char line check, `tsc --noEmit`, esbuild -> `dist/` (ORT assets + packaged IBL, zero bundled weights), and **15 Vitest suites (81 tests)**. |
| **Objective Math Eval** | `npm test` (`tests/spatial_eval.test.ts`) | 8-category `0–100` scorecard (`spatial_eval.ts`, **97.6/100 Grade A+**): clinical VAC/vergence comfort & cinema FOV, Tent-RGSS silhouette anti-aliasing, zero-waving 6DoF ray alignment, anti-flicker & RCAS white-safety, zero-clip HUD legibility, HMD spatial audio lateralization, WebXR max-resolution utilization, and 480p → 720p/1080p upscaling quality. |
| **Real-Media Visual Quality & 480p SR E2E** | `node tests/e2e/visual_quality_eval.mjs` | Live Chrome WebGL2 + Depth Anything evaluation across portrait orbit/SBS aliasing, architecture, 4K 360° panorama, 12-frame moving-person video with hard scene cut, and H.264 CRF-26 480p → HD upscaling (**97.7/100 Grade A+**). |
| **Objective Pixel Eval** | `node tests/e2e/objective_eval.mjs` | Live Chrome WebGL2 + Depth Anything pixel evaluation: sub-pixel straight-line linearity, foreground SBS disparity, edge feathering, and comfort cap. |
| **Full Chrome MV3 E2E** | `npm run test:e2e` | `spatial_e2e.mjs` (Suites 1–4: media patterns, pixel SBS/orbit/anaglyph, comfort bounds, direct WebXR VR/AR entry & exit, mobile `390x844`) + `common_ui_e2e.mjs` (Suites A–G: nav/forms/modals/tabs, popup toggle, split Incognito, audio isolation, cross-page Next/Prev auto-resume). |
| **Model Check** | `npm run verify-model` | Validates local `models/model_q4.onnx` tensor output. |
| **Perfetto Trace E2E** | `node tests/e2e/perfetto_trace_e2e.mjs` | Verifies cross-process `AS:*` `blink.user_timing` spans across Renderer, Service Worker, and Offscreen ORT (`--out` writes `.pftrace`). |
| **Benchmarks** | `npm run bench:models` / `npm run bench:sr` / `node tests/bench/spatializer_bench.mjs` | Commercial VR depth model benchmark, commercial 480p → 720p/1080p SR benchmark, and CPU/Chrome MV3 latency suite (`--out <json>`). |
