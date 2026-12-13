export const XR_SCALE_FACTOR_BOUNDS = {
  /** Android mobile XR framebuffer minimum/maximum scale factor bounds. */
  androidMin: 0.75,
  androidMax: 2.0,
  /** Desktop VR runtime framebuffer minimum/maximum scale factor bounds. */
  desktopMin: 0.8,
  desktopMax: 4.0,
  /** Renderbuffer size threshold/divisor capping max scale on memory-constrained GPUs. */
  smallRenderbufferThresh: 4096,
  renderbufferScaleDivisor: 2048,
} as const;

export const RENDER_TIER_THRESHOLDS = {
  /** Default hardware assumptions when navigator fields are unavailable. */
  defaultCores: 8,
  defaultMaxTextureSize: 8192,
  /** Target frame budget (ms -> 90Hz) used to trigger mild vs severe thermal downshift. */
  defaultTargetFrameMs: 11.1,
  /** Cores/texture capability cutoffs gating low vs balanced tiers. */
  lowCapabilityMaxCores: 4,
  balancedMaxCores: 6,
  minHighCapabilityTexSize: 8192,
  /** Thermal frame-time overshoot ratios triggering 'balanced' (1.05x) vs 'low' (1.25x). */
  mildThermalRatio: 1.05,
  severeThermalRatio: 1.25,
} as const;

export const RENDER_TIER_PRESETS: Record<
  'low' | 'balanced' | 'high',
  {
    meshCols: number;
    meshRows: number;
    guidedFboW: number;
    guidedFboH: number;
    guidedFormat: 'rgba8' | 'rgba16f';
    jbuFastMode: boolean;
    inpaintFboW: number;
    inpaintFboH: number;
    inpaintPasses: 1 | 2;
    enableOpticalFlow: boolean;
    srPasses: 1 | 2;
    srMaxTargetW: number;
    srMaxTargetH: number;
    layer1Passes: 1 | 2;
    rgssTaps: 4 | 8;
    layer0FastPath: boolean;
    layer1FastSr: boolean;
    layer1SrTaps: 1 | 3 | 5;
    xrViewportScale: number;
    desktopMaxDpr: number;
    jbuCrossfadeStepThresh: number;
    preferDepth8: boolean;
    initialDepthMaxDim: number;
  }
> = {
  /** Low-end tier: 224x126 RGBA8 fast JBU, 1-pass inpaint, direct SR, no optical flow (~0.13 MB). */
  low: {
    meshCols: 64,
    meshRows: 36,
    guidedFboW: 224,
    guidedFboH: 126,
    guidedFormat: 'rgba8',
    jbuFastMode: true,
    inpaintFboW: 112,
    inpaintFboH: 63,
    inpaintPasses: 1,
    enableOpticalFlow: false,
    srPasses: 1,
    srMaxTargetW: 1280,
    srMaxTargetH: 720,
    layer1Passes: 1,
    rgssTaps: 4,
    layer0FastPath: true,
    layer1FastSr: true,
    layer1SrTaps: 1,
    xrViewportScale: 0.68,
    desktopMaxDpr: 1.0,
    jbuCrossfadeStepThresh: 0.05,
    preferDepth8: true,
    initialDepthMaxDim: 154,
  },
  /** Balanced mid-tier: 384x216 RGBA8 JBU, 192x108 1-pass inpaint, direct SR, flow (~0.54 MB). */
  balanced: {
    meshCols: 96,
    meshRows: 54,
    guidedFboW: 384,
    guidedFboH: 216,
    guidedFormat: 'rgba8',
    jbuFastMode: true,
    inpaintFboW: 192,
    inpaintFboH: 108,
    inpaintPasses: 1,
    enableOpticalFlow: true,
    srPasses: 1,
    srMaxTargetW: 1280,
    srMaxTargetH: 720,
    layer1Passes: 1,
    rgssTaps: 4,
    layer0FastPath: true,
    layer1FastSr: true,
    layer1SrTaps: 1,
    xrViewportScale: 0.78,
    desktopMaxDpr: 1.5,
    jbuCrossfadeStepThresh: 0.02,
    preferDepth8: false,
    initialDepthMaxDim: 182,
  },
  /** High-tier desktop VR: 1024x576 RGBA16F JBU, 1080p EASU SR, 2-pass Layer 1, 8-tap RGSS. */
  high: {
    meshCols: 192,
    meshRows: 108,
    guidedFboW: 1024,
    guidedFboH: 576,
    guidedFormat: 'rgba16f',
    jbuFastMode: false,
    inpaintFboW: 512,
    inpaintFboH: 288,
    inpaintPasses: 2,
    enableOpticalFlow: true,
    srPasses: 2,
    srMaxTargetW: 1920,
    srMaxTargetH: 1080,
    layer1Passes: 2,
    rgssTaps: 8,
    layer0FastPath: false,
    layer1FastSr: false,
    layer1SrTaps: 5,
    xrViewportScale: 1.0,
    desktopMaxDpr: 2.0,
    jbuCrossfadeStepThresh: 0.008,
    preferDepth8: false,
    initialDepthMaxDim: 252,
  },
} as const;

export const ROOFLINE_MODEL_CONSTANTS = {
  /** Byte costs per pixel for guided RGBA16F (8B), RGBA8 FBOs (4B), and flow textures. */
  rgba16fBytesPerPx: 8,
  rgba8BytesPerPx: 4,
  inpaintBufferCount: 2,
  flowGridW: 128,
  flowGridH: 72,
  flowBufferCount: 4,
  bytesPerMiB: 1024 * 1024,
  /** Analytical per-pixel fetch costs for full/fast JBU, Inpaint, SR, Layer 0, and Layer 1 passes. */
  jbuFetchesPerPx: 28,
  jbuFastFetchesPerPx: 14,
  inpaintFetchesPerPx: 40,
  inpaintSinglePassFetchesPerPx: 20,
  srPass1FetchesPerPx: 5,
  eyeScreenFillFrac: 0.55,
  eyeSilhouetteRimFrac: 0.04,
  layer0FetchesPerPx: 4.5,
  layer0FastFetchesPerPx: 1.2,
  layer1CoreDirectFetches: 2.0,
  layer1CoreFastSrFetches: 3.0,
  layer1CoreSinglePassFetches: 5.5,
  layer1CoreTwoPassFetches: 6.0,
  rimBaseExtraFetches: 2,
  vertexAttribReadsPerPass: 9,
} as const;

export type PlatformKind = 'linux' | 'windows' | 'android' | 'other';
export type XrSessionMode = 'immersive-vr' | 'immersive-ar';

export interface PlatformRuntimeInfo {
  platform: PlatformKind;
  isMobile: boolean;
  hardwareConcurrency: number;
}

/**
 * Classifies host OS from a User-Agent string. Checks Android before Linux
 * because Android Chrome User-Agents include `"Linux; Android"`.
 */
export function detectPlatformKind(userAgent: string): PlatformKind {
  const ua = userAgent || '';
  if (/android/i.test(ua)) {
    return 'android';
  }
  if (/windows/i.test(ua)) {
    return 'windows';
  }
  if (/linux|x11|cros/i.test(ua)) {
    return 'linux';
  }
  return 'other';
}

/**
 * Chooses the best immersive WebXR session mode supported by the runtime:
 * prefers `immersive-vr` (Linux/Windows OpenXR & Quest/Cardboard) and falls
 * back to `immersive-ar` (Android ARCore Chrome).
 */
export function selectPreferredXrMode(supported: { vr: boolean; ar: boolean }): XrSessionMode | null {
  if (supported.vr) {
    return 'immersive-vr';
  }
  if (supported.ar) {
    return 'immersive-ar';
  }
  return null;
}

/**
 * Leverages the maximum native XRWebGLLayer framebuffer scale factor reported by
 * the WebXR runtime while keeping framebuffer allocation within GPU limits.
 */
export function computeSafeXrScaleFactor(
  nativeScale: number | undefined,
  platform: PlatformKind,
  maxRenderbufferSize?: number,
): number {
  const S = XR_SCALE_FACTOR_BOUNDS;
  const raw =
    typeof nativeScale === 'number' && Number.isFinite(nativeScale) && nativeScale > 0 ? nativeScale : 1.0;
  const lower = platform === 'android' ? S.androidMin : S.desktopMin;
  let upper: number = platform === 'android' ? S.androidMax : S.desktopMax;
  if (
    typeof maxRenderbufferSize === 'number' &&
    Number.isFinite(maxRenderbufferSize) &&
    maxRenderbufferSize > 0 &&
    maxRenderbufferSize < S.smallRenderbufferThresh
  ) {
    upper = Math.min(upper, Math.max(1.0, maxRenderbufferSize / S.renderbufferScaleDivisor));
  }
  return Math.max(lower, Math.min(upper, raw));
}

/**
 * Picks a displacement mesh tessellation purely from runtime GPU / WebXR capability
 * (no device-model or CPU-architecture sniffing). Silhouettes are carved per-pixel in
 * SCREEN_FRAG at 1024x576 RGB-guided resolution, so 192x108 delivers identical edge
 * fidelity with 2.8x lower vertex overhead for smooth 90Hz WebXR on every headset.
 */
export function computeOptimalMeshGrid(
  platform: PlatformKind,
  hardwareConcurrency?: number,
  maxTextureSize?: number,
): { cols: number; rows: number } {
  const T = RENDER_TIER_THRESHOLDS;
  const cores =
    typeof hardwareConcurrency === 'number' && Number.isFinite(hardwareConcurrency) && hardwareConcurrency > 0
      ? hardwareConcurrency
      : T.defaultCores;
  const maxTex =
    typeof maxTextureSize === 'number' && Number.isFinite(maxTextureSize) && maxTextureSize > 0
      ? maxTextureSize
      : T.defaultMaxTextureSize;

  if (platform === 'android' || cores <= T.lowCapabilityMaxCores || maxTex < T.minHighCapabilityTexSize) {
    return { cols: RENDER_TIER_PRESETS.low.meshCols, rows: RENDER_TIER_PRESETS.low.meshRows };
  }
  return { cols: RENDER_TIER_PRESETS.high.meshCols, rows: RENDER_TIER_PRESETS.high.meshRows };
}

export type RenderQualityTier = 'low' | 'balanced' | 'high';

export interface AdaptiveRenderTierConfig {
  tier: RenderQualityTier;
  meshCols: number;
  meshRows: number;
  guidedFboW: number;
  guidedFboH: number;
  /** Guided FBO format: RGBA16F for high precision or RGBA8 for low-end mobile bandwidth savings. */
  guidedFormat: 'rgba8' | 'rgba16f';
  /** True uses fast 4-tap cardinal JBU + 2-tap horizontal bg envelope + 1-tap flow. */
  jbuFastMode: boolean;
  inpaintFboW: number;
  inpaintFboH: number;
  /** 1 = single-pass combined directional inpaint FBO; 2 = two-pass ping-pong ray-march + diffusion. */
  inpaintPasses: 1 | 2;
  /** False disables GPU coarse optical flow FBO allocations and passes on low-end GPUs. */
  enableOpticalFlow: boolean;
  /** 1 = SGSR-inspired single-pass edge-directed upscaling (zero intermediate FBO write). */
  srPasses: 1 | 2;
  srMaxTargetW: number;
  srMaxTargetH: number;
  /** 1 = single-pass Layer 1 (saves 1 full mesh draw/eye on tile-based low-end GPUs); 2 = core + AA rim. */
  layer1Passes: 1 | 2;
  /** 4 = fast 4-tap Tent-RGSS; 8 = full 8-tap Double-RGSS on silhouette rim pixels. */
  rgssTaps: 4 | 8;
  /** True uses direct bilinear sampling + inpaint mix on Layer 0 instead of 5-tap RCAS. */
  layer0FastPath: boolean;
  /** True skips 5-tap RCAS + EASU on Layer 1 (uses 3-tap diagonal or 1-tap direct sample). */
  layer1FastSr: boolean;
  /** Layer 1 color taps: 1 = direct mip-biased tap, 3 = 3-tap diagonal sharpen, 5 = full EASU+RCAS. */
  layer1SrTaps: 1 | 3 | 5;
  /** WebXR framebuffer viewport scale factor requested on XRView for fill-rate savings. */
  xrViewportScale: number;
  /** Upper devicePixelRatio clamp for desktop preview canvas. */
  desktopMaxDpr: number;
  /** Minimum depth crossfade delta before re-running guided JBU FBO pass. */
  jbuCrossfadeStepThresh: number;
  /** Prefer compact 8-bit depth maps for IPC/upload on low-end GPUs. */
  preferDepth8: boolean;
  /** Initial WebGPU/WASM video depth long-edge dimension (multiple of 14). */
  initialDepthMaxDim: number;
}

export interface RenderTierRoofline {
  offscreenVramMb: number;
  estimatedTexFetchesPerFrameM: number;
  verticesPerEye: number;
  drawCallsPerEye: number;
}

/**
 * Selects an adaptive GPU/CPU render tier purely from runtime capabilities and optional
 * observed frame time (no device-model or CPU-architecture sniffing).
 */
export function computeAdaptiveRenderTier(opts: {
  platform: PlatformKind;
  hardwareConcurrency?: number;
  maxTextureSize?: number;
  avgFrameMs?: number;
  targetFrameMs?: number;
}): AdaptiveRenderTierConfig {
  const T = RENDER_TIER_THRESHOLDS;
  const cores =
    typeof opts.hardwareConcurrency === 'number' &&
    Number.isFinite(opts.hardwareConcurrency) &&
    opts.hardwareConcurrency > 0
      ? opts.hardwareConcurrency
      : T.defaultCores;
  const maxTex =
    typeof opts.maxTextureSize === 'number' && Number.isFinite(opts.maxTextureSize) && opts.maxTextureSize > 0
      ? opts.maxTextureSize
      : T.defaultMaxTextureSize;
  const targetMs =
    typeof opts.targetFrameMs === 'number' && Number.isFinite(opts.targetFrameMs) && opts.targetFrameMs > 0
      ? opts.targetFrameMs
      : T.defaultTargetFrameMs;
  const avgMs =
    typeof opts.avgFrameMs === 'number' && Number.isFinite(opts.avgFrameMs) && opts.avgFrameMs > 0
      ? opts.avgFrameMs
      : 0;

  const isLowCapability =
    opts.platform === 'android' || cores <= T.lowCapabilityMaxCores || maxTex < T.minHighCapabilityTexSize;
  const isSevereThermal = avgMs > targetMs * T.severeThermalRatio;
  const isMildThermal = avgMs > targetMs * T.mildThermalRatio;

  if (isLowCapability || isSevereThermal) {
    return { tier: 'low', ...RENDER_TIER_PRESETS.low };
  }

  if (isMildThermal || cores <= T.balancedMaxCores) {
    return { tier: 'balanced', ...RENDER_TIER_PRESETS.balanced };
  }

  const grid = computeOptimalMeshGrid(opts.platform, cores, maxTex);
  return {
    ...RENDER_TIER_PRESETS.high,
    tier: 'high',
    meshCols: grid.cols,
    meshRows: grid.rows,
  };
}

/**
 * Analytical tile-GPU roofline estimator (offscreen FBO VRAM in MB, millions of offscreen +
 * dual-eye stereo texture fetches per frame, and per-eye vertex/draw count) for benchmarking
 * low-end mobile/integrated GPU budgets against high-end desktop/VR headsets.
 */
export function estimateRenderTierRoofline(
  cfg: AdaptiveRenderTierConfig,
  eyeW = 1440,
  eyeH = 1440,
): RenderTierRoofline {
  const R = ROOFLINE_MODEL_CONSTANTS;
  // Guided (RGBA16F or RGBA8) + 1x/2x RGBA8 inpaint + optional SR FBO + flow FBOs
  const guidedBytes =
    cfg.guidedFboW *
    cfg.guidedFboH *
    (cfg.guidedFormat === 'rgba16f' ? R.rgba16fBytesPerPx : R.rgba8BytesPerPx);
  const inpaintBytes = cfg.inpaintFboW * cfg.inpaintFboH * R.rgba8BytesPerPx * cfg.inpaintPasses;
  const srBytes = cfg.srPasses === 2 ? cfg.srMaxTargetW * cfg.srMaxTargetH * R.rgba8BytesPerPx : 0;
  const flowBytes = cfg.enableOpticalFlow
    ? R.flowGridW * R.flowGridH * R.rgba8BytesPerPx * R.flowBufferCount
    : 0;
  const offscreenVramMb = Number(
    ((guidedBytes + inpaintBytes + srBytes + flowBytes) / R.bytesPerMiB).toFixed(2),
  );

  const jbuFetches =
    cfg.guidedFboW * cfg.guidedFboH * (cfg.jbuFastMode ? R.jbuFastFetchesPerPx : R.jbuFetchesPerPx);
  const inpaintFetches =
    cfg.inpaintFboW *
    cfg.inpaintFboH *
    (cfg.inpaintPasses === 1
      ? R.inpaintSinglePassFetchesPerPx
      : R.inpaintFetchesPerPx * R.inpaintBufferCount);
  const srPass1Fetches = cfg.srPasses === 2 ? cfg.srMaxTargetW * cfg.srMaxTargetH * R.srPass1FetchesPerPx : 0;
  // Dual-eye stereo screen draws scaled by xrViewportScale^2 over active fill fraction
  const vpScale = cfg.xrViewportScale;
  const screenPxBothEyes = eyeW * eyeH * 2 * R.eyeScreenFillFrac * vpScale * vpScale;
  const layer0Fetches =
    screenPxBothEyes * (cfg.layer0FastPath ? R.layer0FastFetchesPerPx : R.layer0FetchesPerPx);
  const layer1CoreFetches =
    screenPxBothEyes *
    (cfg.layer1SrTaps === 1
      ? R.layer1CoreDirectFetches
      : cfg.layer1SrTaps === 3
        ? R.layer1CoreFastSrFetches
        : cfg.srPasses === 1
          ? R.layer1CoreSinglePassFetches
          : R.layer1CoreTwoPassFetches);
  const layer1RimFetches =
    screenPxBothEyes * R.eyeSilhouetteRimFrac * (cfg.rgssTaps + R.rimBaseExtraFetches) * cfg.layer1Passes;
  const vertFetches =
    (cfg.meshCols + 1) * (cfg.meshRows + 1) * R.vertexAttribReadsPerPass * (1 + cfg.layer1Passes) * 2;
  const totalFetchesM =
    (jbuFetches +
      inpaintFetches +
      srPass1Fetches +
      layer0Fetches +
      layer1CoreFetches +
      layer1RimFetches +
      vertFetches) /
    1e6;

  return {
    offscreenVramMb,
    estimatedTexFetchesPerFrameM: Number(totalFetchesM.toFixed(2)),
    verticesPerEye: (cfg.meshCols + 1) * (cfg.meshRows + 1),
    drawCallsPerEye: 1 + cfg.layer1Passes,
  };
}

/** Reads platform runtime characteristics safely across DOM, worker, and test envs. */
export function getPlatformRuntimeInfo(): PlatformRuntimeInfo {
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const hc =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : RENDER_TIER_THRESHOLDS.defaultCores;
  const platform = detectPlatformKind(ua);
  return {
    platform,
    isMobile: platform === 'android',
    hardwareConcurrency: hc,
  };
}
