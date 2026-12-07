# Auto Spatializer — Architecture

Auto Spatializer is a Manifest V3 Chrome extension (`"incognito": "split"`) that
converts 2D web videos, images, canvases, SVGs, and CSS background images into
real-time 3D WebXR views locally across Linux/SteamOS, Windows, and Android.

**Key Design Principles**
- **Non-invasive DOM:** Host DOM nodes stay untouched and media streams are never intercepted.
- **100% local AI:** Depth (`Depth Anything V3 Small` FP32 default ~101 MB, plus single-file
  `V3 Small FP16` ~51 MB, `V3 Small INT8` ~28 MB, `V3 Base`, and V2 Large/Base/Small variants)
  and optional Super-Resolution (`Swin2SR 4x RealWorld` default ~27 MB, plus `APISR 2x` and
  `Swin2SR 2x` variants) download on demand into `CacheStorage` (with an in-memory fallback
  for restricted Incognito sessions).
- **Clinical zero-dizziness stereo geometry:** Two-layer RGB-guided JBU + coherent-side
  directional background disocclusion inpainting, **16-bit `R16F` depth precision**,
  cyclopean 6DoF ray alignment (`0.000°` ray error), `2.7 m` relaxed theater distance
  (`68° × 48°` FOV), `0.84°` total vergence span, and `0.023 D` foreground VAC centered near
  the VR optical focal plane.
- **Flicker-free 90Hz WebXR:** Dedicated texture units (`TEXTURE0..9`), RGB-guided temporal
  EMA + native V3 `S=2` multi-frame attention on fast WebGPU, adaptive C0-continuous GPU
  depth crossfade (`0 ms` cut snap / `85–165 ms` smooth), `requestVideoFrameCallback`-gated
  uploads, off-main-thread video frame encoding, true 6DoF binocular stereo floor, and maximum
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
  (`WebGPU` -> `WASM SIMD` fallback) inference for Depth Anything V3/V2, Swin2SR/APISR,
  and optional Gemma/heuristic scene tuning.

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
    Offscreen["offscreen.html\n(Depth V3/V2 + AI SR)"]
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

  Page->>SW: ESTIMATE_DEPTH (frame + maxDim)
  SW->>Offscreen: Forward with modelBaseUrl & depthModel
  Offscreen-->>SW: Stabilized 8-bit disparity map (WebGPU or WASM)
  SW-->>Page: Depth map response

  opt Super-Resolution AI mode (static media or paused video)
    Page->>SW: SUPER_RESOLVE_FRAME (frame)
    SW->>Offscreen: Forward with srModelBaseUrl & srModel
    Offscreen-->>SW: Swin2SR / APISR upscaled frame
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
| **Manifest & Assets** | `public/manifest.json`<br>`public/assets/venice_sunrise_ibl.jpg` | MV3 permissions (`storage`, `offscreen`, `tabCapture`, `activeTab`), split Incognito, WASM CSP, and packaged CC0 twilight equirectangular panorama (`web_accessible_resources`). |
| **Popup & Viewer UI** | `public/popup.html`, `src/popup/popup.ts`<br>`public/viewer.html`, `src/viewer/viewer.ts` | Settings UI (depth/SR model selectors & caches, presets, VR environment, distance, comfort, Perfetto toggle) and isolated `tabCapture` XR viewer tab (`Crop: Media` / `Full Tab`). |
| **Service Worker** | `src/background/service_worker.ts` | Offscreen lifecycle & model config caching (`modelBaseUrl`, `srModelBaseUrl`, `depthModel`, `srModel`), CORS image proxy, visible-tab crop capture, `tabCapture` tokens, cross-page video resume (`20s` TTL), and audio sync. |
| **Offscreen ORT** | `public/offscreen.html`<br>`src/offscreen/inference.ts` | Serialized `onnxruntime-web` queue (`WebGPU` with permanent `WASM SIMD` fallback) for Depth Anything V3/V2 + Swin2SR/APISR, V3 metric-to-disparity conversion, tiled SR, LRU caches, reused `OffscreenCanvas`/`Float32Array`, tensor disposal, and scene tuning. |
| **Content Discovery** | `src/content/index.ts`<br>`src/content/media_detector.ts`<br>`src/content/dom_visibility.ts` | Open-`ShadowRoot` media scan (`<video>`, `<img>`/`<picture>`, `<canvas>`, `<svg><image>`, CSS `background-image`), overflow-clipped/occlusion-aware visibility (tolerant of video player chrome/click-shields within ancestor depth `<= 6`), video lifecycle listeners, and cross-page video auto-resume. |
| **Content Stage & Media** | `src/content/spatial_overlay.ts`<br>`src/content/frame_source.ts`<br>`src/content/video_controller.ts`<br>`src/content/spatial_audio.ts`<br>`src/content/audio_focus.ts` | Fullscreen Shadow DOM 3D stage, synchronous direct XR entry with 0-frame cold auto-retry and deferred ONNX warm-up, `requestVideoFrameCallback`-gated GPU uploads + off-main-thread `OffscreenCanvas.convertToBlob` capture, playback/seek/Prev/Next controller, continuous video-switch monitor, HMD-tracked HRTF spatial audio, and mute/restore focus. |
| **Shared Preprocessing** | `src/shared/depth_preprocess.ts`<br>`src/shared/sr_preprocess.ts`<br>`src/shared/media_patterns.ts` | ImageNet LUT NCHW conversion, V3 `1/z` inverse-depth normalization, scene-cut-aware temporal/spatial depth stabilization, tiled SR padding/blending, Base64 table codec, and URL/rect deduplication. |
| **Shared XR & Rendering** | `src/shared/spatial_renderer.ts`<br>`src/shared/vr_comfort.ts`<br>`src/shared/ibl_env.ts`<br>`src/shared/platform_compat.ts` | WebGL2/WebXR stereo renderer, RGB-guided JBU + 2-step background disocclusion inpainting, two-layer cyclopean ray-aligned displacement, C0-continuous GPU depth crossfade, zero-blur AMD FSR 1.0 RCAS sharpening, 3 selectable VR environments with true 6DoF stereo theater floor, auto-hiding HUD + `fitButtonLayout`, and native XR scale/mesh adaptation. |
| **Shared Infra & Eval** | `src/shared/model_cache.ts`<br>`src/shared/scene_tuner.ts`<br>`src/shared/security.ts`<br>`src/shared/spatial_eval.ts`<br>`src/shared/storage.ts`, `types.ts`, `webxr.d.ts`, `perf_trace.ts` | Streaming ONNX model registry & cache with Incognito memory fallback, Gemma/histogram tuner, SSRF/MIME/prompt validators, 6-category Objective Spatializer Evaluator, `v9` settings migration/IPC types, and zero-overhead opt-in Perfetto tracing (`AS:*`). |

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

### 4.2 Depth Inference, Video Stabilization & Local Super-Resolution
- **On-demand model registry (`model_cache.ts`):** Streams selected Depth Anything V3/V2
  and optional Swin2SR/APISR weights into `CacheStorage`, falling back to an in-memory
  cache when `CacheStorage` is restricted in Incognito.
- **Off-main-thread video capture (`frame_source.ts`):** Once a video is proven non-blank,
  `captureVideoFrame()` skips periodic `getImageData` stalls and encodes JPEG frames off
  the 90Hz XR main thread via `OffscreenCanvas.convertToBlob`, leaving ~40% GPU headroom
  between dispatches so WebGPU inference never starves the WebXR render pass.
- **Adaptive WASM latency control (`inference.ts`):** WebGPU runs at full requested
  resolution (default `336px` quality for video, `392px` for images); WASM video adapts
  within `154..224px` (14px steps) using a 4-frame rolling window and a `10s` cooldown.
- **Anti-waving & anti-ghosting temporal depth (`depth_preprocess.ts` + `inference.ts`):**
  - Supports native Depth Anything V3 **`S=2` multi-frame temporal attention** (`[1, 2, 3, H, W]`)
    on fast WebGPU adapters (auto-disables gracefully on slow GPUs, scene cuts, or fixed-`S=1`
    exports).
  - Converts Depth Anything V3 metric depth (`z`) to inverse disparity (`1/z`) with
    asymmetric temporally damped `floorZ` to eliminate room-breathing when near objects enter
    frame corners.
  - Detects hard editorial cuts via **RGB luma diff + depth diff** (`sceneCut: true`) and
    snaps both CPU EMA and GPU `uDepthLerp` (`0 ms`) immediately without smear.
  - Applies **RGB-guided per-pixel motion-adaptive EMA** (locks static pixels tightly at
    `alpha >= 0.06` while snapping moving RGB silhouettes up to `0.92` to eliminate trailing
    depth ghosts), temporally stabilized percentile bounds (`alpha = 0.14`), and 3-tap
    edge-preserving spatial smoothing (`spatialSmooth`).
  - Packs output at **16-bit precision** (`depth16Base64` -> WebGL2 hardware-filtered
    `R16F`) to eliminate 8-bit contour banding on smooth faces and walls.
- **Hybrid Super-Resolution:**
  - `gpu` mode (default): Real-time zero-blur **AMD FSR 1.0 RCAS** 5-tap edge-adaptive
    sharpening in WebGL2 with `NaN`-safe white clamping and local color-envelope anti-ringing.
  - `ai` mode: Local tiled ONNX upscaling (`Swin2SR 4x RealWorld`, `APISR 2x FP16`,
    `Swin2SR 2x Classical/Light`, 8-entry LRU cache) for images and paused video frames,
    running SR **before** depth estimation on static images for crisper silhouettes.

### 4.3 WebGL2 / WebXR Two-Layer Stereo Geometry & GPU Resource Layout
- **RGB-Guided JBU + Two-Layer Disocclusion Inpainting:**
  - Pass A (`jbuProgram` -> `guidedDepthTex`, `TEXTURE5`): 512×288 RGB-guided joint
    bilateral upsampling blends `prevDepthTex` and `depthTex` at 90Hz (`uDepthLerp`),
    outputting crisp guided foreground depth (`r`), depth gradient (`g`), smooth background
    envelope (`b`), and overhang support mask (`a`).
  - Pass B1/B2 (`inpaintProgram` -> `bgInpaintTexA/B`, `TEXTURE6..7`): 2-step ping-pong
    coherent-side directional background fill weights samples by horizontal background slope
    and color coherence to the nearest background anchor, preventing contrasting left/right
    backgrounds from bleeding into grey halos behind foreground overhangs.
  - Main Eye Pass (`screenProgram`): draws Layer 0 (watertight background sheet with
    polygon offset + inpainted occluded strips) followed by Layer 1 (crisp overhanging
    foreground cutout that discards steep stretched cliff triangles), eliminating
    rubber-sheet edge stretching cleanly.
- **Head-tracked cyclopean ray-aligned projection:** `SCREEN_VERT` maps disparity into
  diopter-bounded soft-knee (`tanh`) `1 / -Z` displacement along the ray from the live 6DoF
  mid-eye position (`uHeadLocalPos`), achieving `0.000°` ray angular error under off-center
  head translation while preserving full binocular parallax.
- **Clinical zero-dizziness stereo envelope (`v9` defaults: `People / Portrait`, `screenDistance = 2.7 m`):**

| Layer | Default Z Position | Clinical Metric / Role |
| --- | --- | --- |
| **Peak Foreground (`POP`)** | `~ -1.91 m` | `+0.79 m` pop ahead of screen (`+0.29 m` ahead of HUD), **`0.023 D` VAC** right at the `~2.0 m` VR lens focal plane (`1.92°` vergence). |
| **XR HUD Control Panel** | `-2.20 m` | Floats below the `68° × 48°` cinema screen, cleanly behind peak pop-out. |
| **Virtual Cinema Screen** | `-2.70 m` | Relaxed theater viewing plane (`1.1..4.5 m` adjustable). |
| **Deep Background** | `~ -3.39 m` | Gentle `0.69 m` recession behind screen; **`0.836°` total vergence span** (`<= 1.0°` clinical comfort cap). |

- **Dedicated texture unit isolation (`TEXTURE0..9`):**

| Unit | Texture | Purpose |
| --- | --- | --- |
| `TEXTURE0` | `colorTex` | Mipmapped, 8x-anisotropic live video / image color texture. |
| `TEXTURE1` | `depthTex` | Current `R16F` (16-bit, `R8` fallback) depth map. |
| `TEXTURE2` | HUD panel textures | Mipmapped, 8x-anisotropic Canvas 2D buttons & reticle. |
| `TEXTURE3` | `prevDepthTex` | Previous `R16F` depth map for adaptive C0-continuous GPU crossfade (`0 ms` cut snap / `85–165 ms` smooth). |
| `TEXTURE4` | `envTex` | Packaged CC0 `venice_sunrise_ibl.jpg` equirectangular panorama. |
| `TEXTURE5` | `guidedDepthTex` | 512×288 RGB-guided JBU depth, gradient, background envelope, overhang mask. |
| `TEXTURE6..7` | `bgInpaintTexA/B` | 512×288 ping-pong directional background disocclusion inpainting targets. |
| `TEXTURE8..9` | `envAmbTexA/B` | 16×8 ping-pong `2.2 s` EMA ambient mood color buffers. |

- **Maximum WebXR resolution & synchronous direct entry:**
  - Creates the `xrCompatible` WebGL2 context and calls `navigator.xr.requestSession`
    synchronously inside the click event stack (zero prior `await`), deferring heavy WebGPU
    ONNX loading by `320 ms` so Vulkan swapchain init never contends with 100 MB weights.
  - Automatically retries once if a cold OpenXR runtime aborts at `xrFramesRendered === 0`.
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
| **Lint, Typecheck, Build & Unit Tests** | `npm run lint && npm run typecheck && npm test && npm run build` | Biome lint/format, `tsc --noEmit`, esbuild -> `dist/` (ORT assets + packaged IBL, zero bundled weights), and **15 Vitest suites (65 tests)**. |
| **Objective Math Eval** | `npm test` (`tests/spatial_eval.test.ts`) | 6-category `0–100` scorecard (`spatial_eval.ts`, **97.9/100 Grade A+**): clinical VAC/vergence comfort & cinema FOV, zero-waving 6DoF ray alignment, anti-flicker & RCAS white-safety, zero-clip HUD legibility, HMD spatial audio lateralization, and WebXR max-resolution utilization. |
| **Objective Pixel Eval** | `node tests/e2e/objective_eval.mjs` | Live Chrome WebGL2 + Depth Anything pixel evaluation: sub-pixel straight-line linearity, foreground SBS disparity, edge feathering, and comfort cap. |
| **Full Chrome MV3 E2E** | `npm run test:e2e` | `spatial_e2e.mjs` (Suites 1–4: media patterns, pixel SBS/orbit/anaglyph, comfort bounds, direct WebXR VR/AR entry & exit, mobile `390x844`) + `common_ui_e2e.mjs` (Suites A–G: nav/forms/modals/tabs, popup toggle, split Incognito, audio isolation, cross-page Next/Prev auto-resume). |
| **Model Check** | `npm run verify-model` | Validates local `models/model_q4.onnx` tensor output. |
| **Perfetto Trace E2E** | `node tests/e2e/perfetto_trace_e2e.mjs` | Verifies cross-process `AS:*` `blink.user_timing` spans across Renderer, Service Worker, and Offscreen ORT (`--out` writes `.pftrace`). |
| **Benchmarks** | `node tests/bench/spatializer_bench.mjs` | CPU hot-path micro-benchmarks + real Chrome MV3/WebGL2/ORT media latency suite (`--out <json>`). |
