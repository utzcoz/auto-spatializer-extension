const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
const IMAGENET_STD = [0.229, 0.224, 0.225] as const;
const PATCH_MULTIPLE = 14;

const LUT_R = new Float32Array(256);
const LUT_G = new Float32Array(256);
const LUT_B = new Float32Array(256);
for (let v = 0; v < 256; v++) {
  const f = v / 255;
  LUT_R[v] = (f - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
  LUT_G[v] = (f - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
  LUT_B[v] = (f - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
}

let sampleScratch = new Float32Array(2048);
let smoothScratch = new Float32Array(0);
let smoothRowWScratch = new Float32Array(0);
let frameScratch = new Float32Array(0);
let panPrevScratch = new Float32Array(0);
let sharpenRowPrev = new Uint8Array(0);
let sharpenRowCur = new Uint8Array(0);
let sharpenRowPrevU32 = new Uint32Array(0);
let sharpenRowCurU32 = new Uint32Array(0);
let disparityScratch = new Float32Array(0);
let rawDepthScratch = new Float32Array(0);
let subtitleRowYScratch = new Int32Array(0);
let subtitleRowMinXScratch = new Int32Array(0);
let subtitleRowMaxXScratch = new Int32Array(0);
let resizeX0Scratch = new Int32Array(0);
let resizeX1Scratch = new Int32Array(0);
let resizeWxScratch = new Float32Array(0);
const SHAPE_LUT_SIZE = 512;
const shapeLut = new Float32Array(SHAPE_LUT_SIZE);
// 2048-entry reciprocal LUT for 1/(2 + wSum), wSum in [0, 2], replaces fdiv in bilateral passes.
const INV_2_PLUS_W_LUT_SIZE = 2048;
const INV_2_PLUS_W_LUT_SCALE = (INV_2_PLUS_W_LUT_SIZE - 1) / 2;
const INV_2_PLUS_W_LUT = new Float32Array(INV_2_PLUS_W_LUT_SIZE);
for (let i = 0; i < INV_2_PLUS_W_LUT_SIZE; i++) {
  INV_2_PLUS_W_LUT[i] = 1 / (2 + i / INV_2_PLUS_W_LUT_SCALE);
}
// 256-entry LUT for exp(-x) over x in [0, 8] (1 KB L1-resident), guarded by edge & RGB cutoffs.
const EXP_NEG_LUT_SIZE = 256;
/** LUT input domain `[0, 8]` for `exp(-x)`; must bound depth & RGB cutoffs safely. */
const EXP_NEG_LUT_DOMAIN = 8;
const EXP_NEG_LUT_SCALE = (EXP_NEG_LUT_SIZE - 1) / EXP_NEG_LUT_DOMAIN;
const EXP_NEG_LUT = new Float32Array(EXP_NEG_LUT_SIZE);
for (let i = 0; i < EXP_NEG_LUT_SIZE; i++) {
  EXP_NEG_LUT[i] = Math.exp(-i / EXP_NEG_LUT_SCALE);
}
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
let lastShapeLutMed = Number.NaN;
let lastShapeLutIqr = Number.NaN;
let lastShapeLutPropExcess = Number.NaN;
let lastShapeLutPropKnee = Number.NaN;
let shapeLutWarm = false;

export const BASE64_CODING_CONSTANTS = {
  /** Byte slice chunk passed to String.fromCharCode.apply without overflowing JS arg stack. */
  btoaChunkBytes: 8192,
} as const;

export const RGB_SCENE_STATS_CONSTANTS = {
  /** Target strided RGB pixel sample count; higher gives finer motion stats at slight CPU cost. */
  sampleTarget: 1024,
  /** Per-pixel max-channel delta (u8) counting as changed; paired with TEMPORAL_SCENE_CUT_CONSTANTS. */
  changedPixelMaxChThresh: 28,
} as const;

export const LETTERBOX_DETECT_CONSTANTS = {
  /** Minimum frame width/height before attempting bar detection. */
  minFrameDim: 16,
  /** Maximum R/G/B value (u8) still considered a black framing bar (covers compression noise). */
  darkPixelMaxU8: 24,
  /** Fraction of row/col pixels <= darkPixelMaxU8 required to treat a border line as bar. */
  darkRowCoverageMin: 0.98,
  /** Minimum detected bar depth in px and frame fraction to ignore thin vignette edges. */
  minBarThicknessPx: 4,
  minBarThicknessFrac: 0.05,
  /** Minimum fraction of height/width that must stay active so pure-black fade frames are rejected. */
  minActivePictureFrac: 0.35,
} as const;

export const LINEAR_DEPTH_DISPARITY_CONSTANTS = {
  /** Strided samples used to estimate the 1st-percentile positive depth floor. */
  sampleTarget: 2048,
  /** Minimum finite positive depth included in quantile estimation. */
  minValidDepth: 1e-4,
  /** Confidence mask cutoffs for quantile sampling vs per-pixel disparity inversion. */
  validMaskSampleThresh: 0.3,
  validMaskPixelThresh: 0.25,
  /** Low quantile (1%) and multiplier (0.25) setting floorZ = max(minFloorZ, p01 * scale). */
  floorQuantile: 0.01,
  floorQuantileScale: 0.25,
  minFloorZ: 1e-3,
  /** Asymmetric damping alphas: resists near-edge hand intrusions (0.12) while recovering smoothly (0.22). */
  downwardSpikeAlpha: 0.12,
  recoveryAlpha: 0.22,
  /** Fallback depth multiplier (floorZ * 40) for invalid/non-positive raw samples. */
  fallbackFloorMultiplier: 40,
} as const;

export const SUBTITLE_STABILIZE_CONSTANTS = {
  /** Minimum active width/height for subtitle band search. */
  minActiveDim: 24,
  /** Top boundary of subtitle search region (bottom 28% of active picture). */
  searchTopFrac: 0.72,
  /** Horizontal pixel sample stride across candidate subtitle rows. */
  scanStepX: 2,
  /** Minimum active-row hit fraction and floor to confirm a subtitle glyph row. */
  minHitFrac: 0.03,
  minHitsFloor: 6,
  /** Bright white/yellow glyph RGB thresholds and high-contrast stroke outline cutoff. */
  whiteMinCh: 165,
  whiteMaxChromaSpan: 45,
  yellowMinR: 180,
  yellowMinG: 170,
  yellowMaxB: 110,
  darkOutlineMaxU8: 65,
  /** Centered horizontal span [0.45..0.55] crossing, minimum normalized width, and edge transitions. */
  minSpanFrac: 0.25,
  centerLeftMaxFrac: 0.45,
  centerRightMinFrac: 0.55,
  minTransitions: 10,
  /** Vertical gap (px) allowed inside a single multi-line subtitle band and pad radii. */
  maxRowGapPx: 2,
  corePadY: 2,
  featherPadY: 2,
  padX: 6,
  /** Target plane depth (selected from 75th percentile inside box) and temporal EMA smoothing alpha. */
  sampleQuantile: 0.75,
  p75HighThresh: 0.72,
  targetHighDepth: 0.62,
  targetStdDepth: 0.58,
  temporalAlpha: 0.15,
  /** Blending weights at dist=0, dist=1, and dist=2 from the core subtitle box. */
  featherWeightDist1: 0.65,
  featherWeightDist2: 0.33,
} as const;

export const BILATERAL_SMOOTH_CONSTANTS = {
  /** Depth discontinuity cutoff above which neighbor weights snap to 0; dd2 < thresh^2 keeps LUT safe. */
  edgeDepthThresh: 0.08,
  /** Depth similarity sigma (0..1); raising smooths steeper gradients, paired with EXP_NEG_LUT_DOMAIN. */
  depthSigma: 0.048,
  /** Per-channel RGB similarity sigma (u8); lower preserves sharper color boundaries. */
  rgbSigmaPerChannel: 26,
  /** Precomputed RGB squared-distance cutoff corresponding to EXP_NEG_LUT_DOMAIN (8 * 3 * 26^2). */
  maxRgbDistSq: 16224,
} as const;

export const GLOBAL_PAN_ESTIMATE_CONSTANTS = {
  /** Minimum frame dimensions and border margins for shifted block SAD search. */
  minDim: 28,
  marginX: 6,
  marginY: 4,
  /** Coarse sampling grid target counts along X and Y. */
  gridCols: 20,
  gridRows: 14,
  /** Skip pan search when frame SAD at (0,0) is already below static-camera noise floor. */
  staticSadSkipThresh: 0.015,
  /** Coarse step-2 search window [-maxShift..maxShift] followed by +/-1 refinement. */
  maxShiftX: 6,
  maxShiftY: 4,
  coarseStep: 2,
  /** Best shifted SAD must beat zero-shift by >=30% (< 0.7*sad0) and stay below residual ceiling. */
  improvementRatioMax: 0.7,
  maxResidualSad: 0.065,
} as const;

export const DEPTH_NORM_QUANTILES = {
  /** Target strided depth samples used for per-frame robust min/max and IQR normalization. */
  sampleTarget: 1024,
  /** Background floor quantile (2%), upper-body quantile (93%), Tukey fence (98%/99.8%), IQR. */
  loQuantile: 0.02,
  p25Quantile: 0.25,
  medQuantile: 0.5,
  p75Quantile: 0.75,
  p93Quantile: 0.93,
  p98Quantile: 0.98,
  p998TailFrac: 0.002,
  /** Caps isolated 2%-tail spikes to p98 + 0.22*(p98 - curLo) while keeping faces/noses intact. */
  tukeyUpperHeadroomFrac: 0.22,
  /** Smoothly compresses small-area foreground prop outliers when (p98-p93)/(p93-lo) exceeds lo..hi. */
  propTailRatioLo: 0.34,
  propTailRatioHi: 0.46,
  /** Requires a real subject plateau ((p75 - med)/range >= lo..hi) so small solo subjects aren't gated. */
  propSubjectPlateauLo: 0.36,
  propSubjectPlateauHi: 0.42,
  /** Target normalized depth ceiling reserved for main subjects, keeping [0.76..1.0] for prop relief. */
  propTargetBodyTop: 0.76,
  /** Hyperbolic soft-knee width ensuring smooth positive slope into saturated foreground props. */
  propSoftKneeEps: 0.26,
  propKneeMin: 0.48,
  propKneeMax: 0.84,
  /** Clamps for normalized median and IQR passed into SUBJECT_SHAPE_LUT_CONSTANTS. */
  medNormMin: 0.2,
  medNormMax: 0.8,
  iqrNormMin: 0.1,
  iqrNormMax: 0.9,
} as const;

export const SUBJECT_SHAPE_LUT_CONSTANTS = {
  /** IQR transition range mapping continuous scenes (<=0.36) to bimodal portraits (>=0.62). */
  iqrContinuousMax: 0.36,
  iqrBimodalMin: 0.62,
  /** Power gamma parameters (0.96 continuous -> 0.99 bimodal) preserving highlight/face gradients. */
  baseGamma: 0.96,
  bimodalGammaDelta: 0.03,
  /** Midtone S-curve slope (3.2 continuous -> 2.0 bimodal) and mix (0.12 -> 0.04). */
  baseSlope: 3.2,
  bimodalSlopeDelta: 1.2,
  baseSigmoidMix: 0.12,
  bimodalSigmoidMixDelta: 0.08,
} as const;

export const TEMPORAL_SCENE_CUT_CONSTANTS = {
  /** Strided samples for fast depth sceneDiff check before full-res pass. */
  diffSampleTarget: 512,
  /** Thresholds confirming a static-camera shot (<25% changed pixels, <0.095 mean max-ch diff). */
  sameShotMeanDiffMax: 0.095,
  sameShotChangedFracMax: 0.25,
  /** Cut triggers: unconfirmed depth jump, hard RGB cut, or continuous zoom guard. */
  depthOnlyCutSceneDiffMin: 0.22,
  hardCutVisualDiffMin: 0.18,
  hardCutChangedFracMin: 0.52,
  combinedCutVisualDiffMin: 0.16,
  combinedCutSceneDiffMin: 0.14,
  /** Histogram descriptor smoothing alpha across dynamic motion vs confirmed static shots. */
  shapeAlphaDynamic: 0.42,
  shapeAlphaDynamicVisualMin: 0.045,
  shapeAlphaCalm: 0.05,
  shapeAlphaCalmSceneMax: 0.055,
  shapeAlphaModerate: 0.1,
  /** Asymmetric fallback EMA alphas for non-static shots: damps surges, releases wakes promptly. */
  nonStaticLoUpAlpha: 0.48,
  nonStaticLoDownAlpha: 0.65,
  nonStaticHiUpAlpha: 0.24,
  nonStaticHiDownAlpha: 0.55,
  dissolveBoundsAlpha: 0.75,
  dissolveVisualDiffMin: 0.08,
} as const;

export const RMA_AFFINE_ALIGN_CONSTANTS = {
  /** Target samples for static-background linear fit between prev smoothed depth and cur raw depth. */
  sampleTarget: 256,
  /** Max per-channel RGB delta (u8) to treat a sample pixel as background-stationary for regression. */
  staticRgbChannelMaxDiff: 12,
  /** Exclude saturated foreground pixels (>=0.995) from background regression fit. */
  prevDepthClipCeiling: 0.995,
  /** Minimum stationary samples, raw depth variance factor, smoothed variance, and R^2 (>0.36 -> r>0.6). */
  minStaticSamples: 32,
  minVarXRangeFracSq: 0.0005,
  minVarY: 1e-4,
  minCorrR2: 0.36,
  /** Sanity bounds keeping RMA-aligned depth span within [0.12x, 3.5x] of current frame span. */
  alignedRangeMinMul: 0.12,
  alignedRangeMaxMul: 3.5,
  /** Strong background anchor blend (0.8 alignedLo + 0.2 curLo); paired with capped hi extrapolation. */
  loAnchorWeight: 0.8,
  /** Symmetric lower bound preventing RMA from collapsing alignedHi below curHi when subjects exit. */
  alignedHiMinRangeMul: 0.9,
  /**
   * Absorbs up to ~32% raw ViT range contraction as occluders exit borders, keeping wakes
   * aligned with static backgrounds while bounding distant extrapolation to protect pop.
   */
  alignedHiMaxRangeMul: 1.32,
  /** Blend factor toward curHi when foreground enters closer vs recedes. */
  hiExpandWhenApproaching: 0.25,
  hiExpandDefault: 0.2,
} as const;

export const PIXEL_EMA_CONSTANTS = {
  /** Very slow drift alpha when pixel is both RGB-static and depth-quiet (eliminates wall shimmer). */
  staticAlphaMin: 0.015,
  staticAlphaScale: 0.075,
  /** Mild alpha floor/ceiling for gentle depth transitions and static-camera unchanged-RGB drift cap. */
  mildAlphaMin: 0.05,
  mildAlphaScale: 0.25,
  /** Instant 1-frame snap thresholds for moving pixels and departing foreground wakes. */
  rgbSnapDelta: 13,
  wakeDropMin: 0.085,
  wakeRgbDeltaMin: 6,
  largeDeltaMin: 0.15,
  largeDeltaRgbMin: 5,
  /** Piecewise delta-driven EMA breakpoints linking static lock, ramp, and 1-frame snap. */
  deltaStaticMax: 0.028,
  deltaMildMax: 0.052,
  deltaRampStart: 0.045,
  deltaRampSlope: 1.4,
  deltaRampCap: 0.62,
  deltaHighStart: 0.12,
  deltaSnapMin: 0.22,
  /** Static-camera unchanged-RGB cap: damps rising halo bleed while releasing positive wake drops. */
  staticCameraRgbMax: 4,
  staticCameraDropSnapMin: 0.1,
  staticWakeDropFullSnapMin: 0.22,
  staticWakeDropAlphaBase: 0.55,
  staticWakeDropAlphaSpan: 0.45,
  /** Sub-threshold RGB motion alpha ramp [rgbMotionRampStart .. rgbSnapDelta]. */
  rgbMotionRampStart: 7,
  rgbMotionAlphaBase: 0.68,
  rgbMotionAlphaSpan: 0.32,
  /** Max RGB/luma delta along pan-warped lookup keeping staticAlpha lock. */
  panStaticRgbMax: 5,
} as const;

export interface ActivePictureBounds {
  left: number;
  top: number;
  right: number;
  bottom: number;
  hasBars: boolean;
}

export interface LinearDepthFloorState {
  prevFloorZ?: number;
  skipDamping?: boolean;
  outFloorZ?: number;
}

export interface RgbSceneStats {
  meanDiff: number;
  changedFrac: number;
}

/**
 * Extracts compact 3-channel RGB (`0..255`, length = `3 * width * height`) from an RGBA frame
 * for hue-aware per-pixel motion gating and editorial scene-cut detection.
 */
export function extractRgbU8(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  out?: Uint8Array,
): Uint8Array {
  const count = width * height;
  const needed = count * 3;
  const dst = out && out.length === needed ? out : new Uint8Array(needed);
  // 32-bit aligned little-endian word load avoids 3 separate bounds-checked byte reads/pixel.
  const src =
    rgba instanceof Uint8ClampedArray ? new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength) : rgba;
  if (IS_LITTLE_ENDIAN && (src.byteOffset & 3) === 0 && src.byteLength >= count * 4) {
    const words = new Uint32Array(src.buffer, src.byteOffset, count);
    for (let i = 0, d = 0; i < count; i++, d += 3) {
      const px = words[i];
      dst[d] = px & 0xff;
      dst[d + 1] = (px >>> 8) & 0xff;
      dst[d + 2] = (px >>> 16) & 0xff;
    }
    return dst;
  }
  for (let i = 0, s = 0, d = 0; i < count; i++, s += 4, d += 3) {
    dst[d] = src[s];
    dst[d + 1] = src[s + 1];
    dst[d + 2] = src[s + 2];
  }
  return dst;
}

/**
 * Exact byte-for-byte equality check using 32-bit word loads on aligned views.
 * Lets live video depth inference skip duplicate paused/repeated frames losslessly.
 */
export function areUint8ArraysEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a === b) {
    return true;
  }
  const len = a.length;
  if (len !== b.length) {
    return false;
  }
  if ((a.byteOffset & 3) === 0 && (b.byteOffset & 3) === 0) {
    const wordCount = len >> 2;
    const wa = new Uint32Array(a.buffer, a.byteOffset, wordCount);
    const wb = new Uint32Array(b.buffer, b.byteOffset, wordCount);
    for (let i = 0; i < wordCount; i++) {
      if (wa[i] !== wb[i]) {
        return false;
      }
    }
    for (let i = wordCount << 2; i < len; i++) {
      if (a[i] !== b[i]) {
        return false;
      }
    }
    return true;
  }
  for (let i = 0; i < len; i++) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Computes strided max-channel RGB difference stats (`meanDiff` in `0..1` and `changedFrac`
 * = fraction of pixels with `max(|ΔR|,|ΔG|,|ΔB|) > 28`) to catch hard editorial cuts and
 * rapid pans reliably even when luma stays similar across different hues.
 */
export function computeRgbSceneStats(curRgb: Uint8Array, prevRgb: Uint8Array): RgbSceneStats {
  const pixelCount = Math.floor(Math.min(curRgb.length, prevRgb.length) / 3);
  if (pixelCount <= 0) {
    return { meanDiff: 0, changedFrac: 0 };
  }
  const { sampleTarget, changedPixelMaxChThresh } = RGB_SCENE_STATS_CONSTANTS;
  const stride = Math.max(1, (pixelCount / sampleTarget) | 0);
  let sum = 0;
  let changed = 0;
  let n = 0;
  for (let i = 0; i < pixelCount; i += stride) {
    const o = i * 3;
    const dr = Math.abs(curRgb[o] - prevRgb[o]);
    const dg = Math.abs(curRgb[o + 1] - prevRgb[o + 1]);
    const db = Math.abs(curRgb[o + 2] - prevRgb[o + 2]);
    const maxCh = Math.max(dr, dg, db);
    sum += maxCh;
    if (maxCh > changedPixelMaxChThresh) {
      changed++;
    }
    n++;
  }
  return {
    meanDiff: n > 0 ? sum / (n * 255) : 0,
    changedFrac: n > 0 ? changed / n : 0,
  };
}

function isDarkBarRow(rgb: Uint8Array, width: number, y: number): boolean {
  const { darkPixelMaxU8, darkRowCoverageMin } = LETTERBOX_DETECT_CONSTANTS;
  let dark = 0;
  const rowBase = y * width * 3;
  for (let x = 0, o = rowBase; x < width; x++, o += 3) {
    if (rgb[o] <= darkPixelMaxU8 && rgb[o + 1] <= darkPixelMaxU8 && rgb[o + 2] <= darkPixelMaxU8) {
      dark++;
    }
  }
  return dark / Math.max(1, width) >= darkRowCoverageMin;
}

function isDarkBarCol(rgb: Uint8Array, width: number, x: number, top: number, bottom: number): boolean {
  const { darkPixelMaxU8, darkRowCoverageMin } = LETTERBOX_DETECT_CONSTANTS;
  const span = bottom - top;
  if (span <= 0) return false;
  let dark = 0;
  const stride = width * 3;
  for (let y = top, o = (top * width + x) * 3; y < bottom; y++, o += stride) {
    if (rgb[o] <= darkPixelMaxU8 && rgb[o + 1] <= darkPixelMaxU8 && rgb[o + 2] <= darkPixelMaxU8) {
      dark++;
    }
  }
  return dark / span >= darkRowCoverageMin;
}

/**
 * Detects uniform black letterbox (top/bottom) or pillarbox (left/right) framing bars on
 * packed `width x height` RGB frames while rejecting pure-black fade frames.
 */
export function detectLetterboxBounds(rgb: Uint8Array, width: number, height: number): ActivePictureBounds {
  const L = LETTERBOX_DETECT_CONSTANTS;
  const full: ActivePictureBounds = { left: 0, top: 0, right: width, bottom: height, hasBars: false };
  if (width < L.minFrameDim || height < L.minFrameDim || rgb.length < width * height * 3) {
    return full;
  }
  let top = 0;
  while (top < height && isDarkBarRow(rgb, width, top)) {
    top++;
  }
  let bottom = height;
  while (bottom > top && isDarkBarRow(rgb, width, bottom - 1)) {
    bottom--;
  }
  const minBarY = Math.max(L.minBarThicknessPx, Math.floor(height * L.minBarThicknessFrac));
  if (top < minBarY && height - bottom < minBarY) {
    top = 0;
    bottom = height;
  }
  if (bottom - top < height * L.minActivePictureFrac) {
    return full;
  }

  let left = 0;
  while (left < width && isDarkBarCol(rgb, width, left, top, bottom)) {
    left++;
  }
  let right = width;
  while (right > left && isDarkBarCol(rgb, width, right - 1, top, bottom)) {
    right--;
  }
  const minBarX = Math.max(L.minBarThicknessPx, Math.floor(width * L.minBarThicknessFrac));
  if (left < minBarX && width - right < minBarX) {
    left = 0;
    right = width;
  }
  if (right - left < width * L.minActivePictureFrac) {
    return full;
  }

  const hasBars = top > 0 || bottom < height || left > 0 || right < width;
  return hasBars ? { left, top, right, bottom, hasBars: true } : full;
}

/** Copies the active-picture crop `[left, top, cropW, cropH)` from packed RGB bytes. */
export function cropRgbU8(
  srcRgb: Uint8Array,
  srcW: number,
  left: number,
  top: number,
  cropW: number,
  cropH: number,
  out?: Uint8Array,
): Uint8Array {
  const needed = cropW * cropH * 3;
  const dst = out && out.length === needed ? out : new Uint8Array(needed);
  const srcStride = srcW * 3;
  const rowBytes = cropW * 3;
  const leftBytes = left * 3;
  for (let y = 0; y < cropH; y++) {
    const srcOff = (top + y) * srcStride + leftBytes;
    dst.set(srcRgb.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
  }
  return dst;
}

/**
 * Places active-picture depth `(activeW x activeH)` into a full `(fullW x fullH)` buffer,
 * clamp-filling bar regions with nearest active border depth so downstream disparity conversion
 * never reads invalid zeros or boundary NaNs.
 */
export function scatterActiveFloat32ToFrame(
  active: Float32Array,
  activeW: number,
  activeH: number,
  bounds: ActivePictureBounds,
  fullW: number,
  fullH: number,
  out?: Float32Array,
): Float32Array {
  const needed = fullW * fullH;
  const dst = out && out.length >= needed ? out.subarray(0, needed) : new Float32Array(needed);
  const { left, top, right, bottom } = bounds;
  for (let y = 0; y < fullH; y++) {
    const sy = y < top ? 0 : y >= bottom ? activeH - 1 : y - top;
    const srcRow = sy * activeW;
    const dstRow = y * fullW;
    if (left > 0) {
      dst.fill(active[srcRow], dstRow, dstRow + left);
    }
    dst.set(active.subarray(srcRow, srcRow + activeW), dstRow + left);
    if (right < fullW) {
      dst.fill(active[srcRow + activeW - 1], dstRow + right, dstRow + fullW);
    }
  }
  return dst;
}

/**
 * Extracts fast integer BT.601 luma (`0..255`) from an RGBA frame for RGB-guided
 * temporal EMA stabilization and true editorial scene-cut detection (< 0.1ms).
 */
export function extractLumaU8(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  out?: Uint8Array,
): Uint8Array {
  const count = width * height;
  const dst = out && out.length === count ? out : new Uint8Array(count);
  for (let i = 0, p = 0; i < count; i++, p += 4) {
    dst[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
  }
  return dst;
}

/**
 * Computes strided mean absolute normalized luma difference (`0..1`) between two
 * matching frames to detect hard editorial video cuts even when geometry stays similar.
 */
export function computeLumaSceneDiff(curLuma: Uint8Array, prevLuma: Uint8Array): number {
  const count = Math.min(curLuma.length, prevLuma.length);
  if (count <= 0) {
    return 0;
  }
  const stride = Math.max(1, (count / 1024) | 0);
  let sum = 0;
  let n = 0;
  for (let i = 0; i < count; i += stride) {
    sum += Math.abs(curLuma[i] - prevLuma[i]);
    n++;
  }
  return n > 0 ? sum / (n * 255) : 0;
}

function quickselectFloat32(arr: Float32Array, left: number, right: number, k: number): number {
  let l = left;
  let r = right;
  while (r - l > 16) {
    const mid = (l + r) >>> 1;
    // Median-of-three pivot
    if (arr[mid] < arr[l]) {
      const t = arr[l];
      arr[l] = arr[mid];
      arr[mid] = t;
    }
    if (arr[r] < arr[l]) {
      const t = arr[l];
      arr[l] = arr[r];
      arr[r] = t;
    }
    if (arr[mid] < arr[r]) {
      const t = arr[mid];
      arr[mid] = arr[r];
      arr[r] = t;
    }
    const pivot = arr[r];
    let i = l;
    for (let j = l; j < r; j++) {
      if (arr[j] <= pivot) {
        const t = arr[i];
        arr[i] = arr[j];
        arr[j] = t;
        i++;
      }
    }
    arr[r] = arr[i];
    arr[i] = pivot;
    if (i === k) return arr[k];
    if (i < k) l = i + 1;
    else r = i - 1;
  }
  for (let i = l + 1; i <= r; i++) {
    const x = arr[i];
    let j = i - 1;
    while (j >= l && arr[j] > x) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = x;
  }
  return arr[k];
}

/**
 * Converts positive linear ray depth `z` (smaller = closer, larger = farther, as predicted
 * by Depth Anything V3) into physically proportional optical disparity `1 / max(z, floorZ)`
 * (larger = closer, smaller = farther) for stereo projection.
 * Uses a robust 1st-percentile positive depth floor (`0.25 * p01`, min `1e-3`) with optional
 * asymmetric temporal damping (`floorState`) so brief near-corner intrusions cannot make the
 * whole room "breathe" in disparity space.
 */
export function convertLinearDepthToDisparity(
  rawDepth: Float32Array | number[],
  count = rawDepth.length,
  out?: Float32Array,
  floorState?: LinearDepthFloorState,
  validMask?: Float32Array,
): Float32Array {
  const dst =
    out && out.length >= count
      ? out.length === count
        ? out
        : out.subarray(0, count)
      : (() => {
          if (disparityScratch.length < count) {
            disparityScratch = new Float32Array(count);
          }
          return disparityScratch.subarray(0, count);
        })();
  if (count <= 0) {
    return dst;
  }

  const D = LINEAR_DEPTH_DISPARITY_CONSTANTS;
  // Estimate robust positive 1st-percentile floor so near-zero artifacts never blow up 1/z.
  const stride = Math.max(1, (count / D.sampleTarget) | 0);
  let posN = 0;
  if (sampleScratch.length < Math.ceil(count / stride)) {
    sampleScratch = new Float32Array(Math.ceil(count / stride));
  }
  const minValidDepth = D.minValidDepth;
  const maskSampleThresh = D.validMaskSampleThresh;
  for (let i = 0; i < count; i += stride) {
    const v = rawDepth[i];
    if (Number.isFinite(v) && v > minValidDepth && (!validMask || validMask[i] > maskSampleThresh)) {
      sampleScratch[posN++] = v;
    }
  }
  let floorZ: number = D.minFloorZ;
  if (posN > 0) {
    const view = sampleScratch.subarray(0, posN);
    const qIdx = Math.min(posN - 1, (posN * D.floorQuantile) | 0);
    const p01 = quickselectFloat32(view, 0, posN - 1, qIdx) ?? view[0];
    floorZ = Math.max(D.minFloorZ, p01 * D.floorQuantileScale);
  }
  if (
    floorState &&
    !floorState.skipDamping &&
    floorState.prevFloorZ !== undefined &&
    floorState.prevFloorZ > 0
  ) {
    // Asymmetric damping: resist sudden downward spikes (a hand briefly entering a corner)
    // more strongly while recovering smoothly back to steady state.
    const alpha = floorZ < floorState.prevFloorZ ? D.downwardSpikeAlpha : D.recoveryAlpha;
    floorZ = floorState.prevFloorZ + (floorZ - floorState.prevFloorZ) * alpha;
  }
  if (floorState) {
    floorState.outFloorZ = floorZ;
  }
  const fallbackZ = floorZ * D.fallbackFloorMultiplier;
  const maskPixThresh = D.validMaskPixelThresh;
  for (let i = 0; i < count; i++) {
    if (validMask && validMask[i] < maskPixThresh) {
      dst[i] = 0;
    } else {
      const v = rawDepth[i];
      const safeZ = Number.isFinite(v) && v > 0 ? Math.max(floorZ, v) : fallbackZ;
      dst[i] = 1 / safeZ;
    }
  }
  return dst;
}

/**
 * Unpacks big-endian 16-bit depth (`hi, lo` bytes per pixel) into normalized `[0, 1]`
 * `Float32Array` suitable for hardware-filtered WebGL2 `R16F` textures.
 */
export function unpackDepth16ToFloat32(depth16: Uint8Array, out?: Float32Array): Float32Array {
  const pixelCount = depth16.length >> 1;
  const dst =
    out && out.length >= pixelCount
      ? out.length === pixelCount
        ? out
        : out.subarray(0, pixelCount)
      : new Float32Array(pixelCount);
  const inv65535 = 1 / 65535;
  for (let i = 0, b = 0; i < pixelCount; i++, b += 2) {
    dst[i] = ((depth16[b] << 8) | depth16[b + 1]) * inv65535;
  }
  return dst;
}

/**
 * Lightweight 5-tap edge-clamped pre-sharpening pass run on RGBA input right before
 * ViT depth normalization (< 0.2ms). Restores soft/compressed video silhouette detail
 * ("SR-sharpen before depth") strictly within the local 5-tap min/max envelope so
 * Depth Anything V2 predicts crisper, less jittery edges without ringing halos.
 */
export function preSharpenRgbaInPlace(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  strength = 0.28,
): void {
  const count = width * height;
  if (width < 3 || height < 3 || count === 0 || strength <= 0) {
    return;
  }
  const needed = count * 4;
  if (rgba.length < needed) {
    return;
  }
  const k = Math.min(0.45, strength);
  const kInt = Math.round(k * 256);
  // Zero-copy Uint8Array view avoids Uint8ClampedArray clamp checks on already-bounded [lo, hi] writes.
  const pix =
    rgba instanceof Uint8ClampedArray ? new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength) : rgba;

  // Aligned little-endian 32-bit word path: 1 word load + shift/mask instead of 3 byte loads.
  if (IS_LITTLE_ENDIAN && (pix.byteOffset & 3) === 0) {
    const words = new Uint32Array(pix.buffer, pix.byteOffset, count);
    if (sharpenRowPrevU32.length < width) {
      sharpenRowPrevU32 = new Uint32Array(width);
      sharpenRowCurU32 = new Uint32Array(width);
    }
    let prevW = sharpenRowPrevU32;
    let curW = sharpenRowCurU32;
    prevW.set(words.subarray(0, width));
    const endX = width - 1;
    for (let y = 1; y < height - 1; y++) {
      const rowOff = y * width;
      const nextOff = rowOff + width;
      curW.set(words.subarray(rowOff, nextOff));
      const px0 = curW[0];
      let pxC = curW[1];
      let rL = px0 & 255;
      let gL = (px0 >>> 8) & 255;
      let bL = (px0 >>> 16) & 255;
      let rC = pxC & 255;
      let gC = (pxC >>> 8) & 255;
      let bC = (pxC >>> 16) & 255;
      for (let x = 1; x < endX; x++) {
        const pxR = curW[x + 1];
        const pxU = prevW[x];
        const pxD = words[nextOff + x];
        const rR = pxR & 255;
        const rU = pxU & 255;
        const rD = pxD & 255;
        const gR = (pxR >>> 8) & 255;
        const gU = (pxU >>> 8) & 255;
        const gD = (pxD >>> 8) & 255;
        const bR = (pxR >>> 16) & 255;
        const bU = (pxU >>> 16) & 255;
        const bD = (pxD >>> 16) & 255;
        let rO = rC;
        let gO = gC;
        let bO = bC;

        let diff = (rC << 2) - (rL + rR + rU + rD);
        if (diff > 0) {
          const s = rC + ((diff * kInt + 512) >> 10);
          let hi = rC > rL ? rC : rL;
          if (rR > hi) hi = rR;
          if (rU > hi) hi = rU;
          if (rD > hi) hi = rD;
          rO = s > hi ? hi : s;
        } else if (diff < 0) {
          const s = rC + ((diff * kInt + 512) >> 10);
          let lo = rC < rL ? rC : rL;
          if (rR < lo) lo = rR;
          if (rU < lo) lo = rU;
          if (rD < lo) lo = rD;
          rO = s < lo ? lo : s;
        }

        diff = (gC << 2) - (gL + gR + gU + gD);
        if (diff > 0) {
          const s = gC + ((diff * kInt + 512) >> 10);
          let hi = gC > gL ? gC : gL;
          if (gR > hi) hi = gR;
          if (gU > hi) hi = gU;
          if (gD > hi) hi = gD;
          gO = s > hi ? hi : s;
        } else if (diff < 0) {
          const s = gC + ((diff * kInt + 512) >> 10);
          let lo = gC < gL ? gC : gL;
          if (gR < lo) lo = gR;
          if (gU < lo) lo = gU;
          if (gD < lo) lo = gD;
          gO = s < lo ? lo : s;
        }

        diff = (bC << 2) - (bL + bR + bU + bD);
        if (diff > 0) {
          const s = bC + ((diff * kInt + 512) >> 10);
          let hi = bC > bL ? bC : bL;
          if (bR > hi) hi = bR;
          if (bU > hi) hi = bU;
          if (bD > hi) hi = bD;
          bO = s > hi ? hi : s;
        } else if (diff < 0) {
          const s = bC + ((diff * kInt + 512) >> 10);
          let lo = bC < bL ? bC : bL;
          if (bR < lo) lo = bR;
          if (bU < lo) lo = bU;
          if (bD < lo) lo = bD;
          bO = s < lo ? lo : s;
        }

        words[rowOff + x] = rO | (gO << 8) | (bO << 16) | (pxC & 0xff000000);
        pxC = pxR;
        rL = rC;
        rC = rR;
        gL = gC;
        gC = gR;
        bL = bC;
        bC = bR;
      }
      const tmp = prevW;
      prevW = curW;
      curW = tmp;
    }
    return;
  }

  const rowStride = width * 4;
  if (sharpenRowPrev.length < rowStride) {
    sharpenRowPrev = new Uint8Array(rowStride);
    sharpenRowCur = new Uint8Array(rowStride);
  }
  let prevRow = sharpenRowPrev;
  let curRow = sharpenRowCur;
  // L1-cache-resident 2-row pointer-swapped rolling buffer (1 memcpy/row, ~2 KB footprint).
  prevRow.set(pix.subarray(0, rowStride));
  const endX = (width - 1) * 4;

  for (let y = 1; y < height - 1; y++) {
    const rowOff = y * rowStride;
    const nextOff = rowOff + rowStride;
    curRow.set(pix.subarray(rowOff, nextOff));
    // Carry (L, C, R) in registers across columns to cut horizontal array loads by 3x.
    let rL = curRow[0];
    let gL = curRow[1];
    let bL = curRow[2];
    let rC = curRow[4];
    let gC = curRow[5];
    let bC = curRow[6];
    for (let xOff = 4; xOff < endX; xOff += 4) {
      const dstI = rowOff + xOff;
      const nextI = nextOff + xOff;
      const rOff = xOff + 4;

      const rR = curRow[rOff];
      const rU = prevRow[xOff];
      const rD = pix[nextI];
      let diff = (rC << 2) - (rL + rR + rU + rD);
      if (diff > 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let hi = rC > rL ? rC : rL;
        if (rR > hi) hi = rR;
        if (rU > hi) hi = rU;
        if (rD > hi) hi = rD;
        pix[dstI] = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let lo = rC < rL ? rC : rL;
        if (rR < lo) lo = rR;
        if (rU < lo) lo = rU;
        if (rD < lo) lo = rD;
        pix[dstI] = s < lo ? lo : s;
      }
      rL = rC;
      rC = rR;

      const gR = curRow[rOff + 1];
      const gU = prevRow[xOff + 1];
      const gD = pix[nextI + 1];
      diff = (gC << 2) - (gL + gR + gU + gD);
      if (diff > 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let hi = gC > gL ? gC : gL;
        if (gR > hi) hi = gR;
        if (gU > hi) hi = gU;
        if (gD > hi) hi = gD;
        pix[dstI + 1] = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let lo = gC < gL ? gC : gL;
        if (gR < lo) lo = gR;
        if (gU < lo) lo = gU;
        if (gD < lo) lo = gD;
        pix[dstI + 1] = s < lo ? lo : s;
      }
      gL = gC;
      gC = gR;

      const bR = curRow[rOff + 2];
      const bU = prevRow[xOff + 2];
      const bD = pix[nextI + 2];
      diff = (bC << 2) - (bL + bR + bU + bD);
      if (diff > 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let hi = bC > bL ? bC : bL;
        if (bR > hi) hi = bR;
        if (bU > hi) hi = bU;
        if (bD > hi) hi = bD;
        pix[dstI + 2] = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let lo = bC < bL ? bC : bL;
        if (bR < lo) lo = bR;
        if (bU < lo) lo = bU;
        if (bD < lo) lo = bD;
        pix[dstI + 2] = s < lo ? lo : s;
      }
      bL = bC;
      bC = bR;
    }
    const tmp = prevRow;
    prevRow = curRow;
    curRow = tmp;
  }
}

/**
 * Direct 3-channel RGB counterpart of `preSharpenRgbaInPlace` (zero RGBA expansion needed).
 */
export function preSharpenRgbInPlace(rgb: Uint8Array, width: number, height: number, strength = 0.28): void {
  const count = width * height;
  if (width < 3 || height < 3 || count === 0 || strength <= 0) {
    return;
  }
  const needed = count * 3;
  if (rgb.length < needed) {
    return;
  }
  const rowStride = width * 3;
  if (sharpenRowPrev.length < rowStride) {
    sharpenRowPrev = new Uint8Array(rowStride);
    sharpenRowCur = new Uint8Array(rowStride);
  }
  let prevRow = sharpenRowPrev;
  let curRow = sharpenRowCur;
  prevRow.set(rgb.subarray(0, rowStride));
  const k = Math.min(0.45, strength);
  const kInt = Math.round(k * 256);
  const endX = (width - 1) * 3;

  for (let y = 1; y < height - 1; y++) {
    const rowOff = y * rowStride;
    const nextOff = rowOff + rowStride;
    curRow.set(rgb.subarray(rowOff, nextOff));
    let rL = curRow[0];
    let gL = curRow[1];
    let bL = curRow[2];
    let rC = curRow[3];
    let gC = curRow[4];
    let bC = curRow[5];
    for (let xOff = 3; xOff < endX; xOff += 3) {
      const dstI = rowOff + xOff;
      const nextI = nextOff + xOff;
      const rOff = xOff + 3;

      const rR = curRow[rOff];
      const rU = prevRow[xOff];
      const rD = rgb[nextI];
      let diff = (rC << 2) - (rL + rR + rU + rD);
      if (diff > 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let hi = rC > rL ? rC : rL;
        if (rR > hi) hi = rR;
        if (rU > hi) hi = rU;
        if (rD > hi) hi = rD;
        rgb[dstI] = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let lo = rC < rL ? rC : rL;
        if (rR < lo) lo = rR;
        if (rU < lo) lo = rU;
        if (rD < lo) lo = rD;
        rgb[dstI] = s < lo ? lo : s;
      }
      rL = rC;
      rC = rR;

      const gR = curRow[rOff + 1];
      const gU = prevRow[xOff + 1];
      const gD = rgb[nextI + 1];
      diff = (gC << 2) - (gL + gR + gU + gD);
      if (diff > 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let hi = gC > gL ? gC : gL;
        if (gR > hi) hi = gR;
        if (gU > hi) hi = gU;
        if (gD > hi) hi = gD;
        rgb[dstI + 1] = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let lo = gC < gL ? gC : gL;
        if (gR < lo) lo = gR;
        if (gU < lo) lo = gU;
        if (gD < lo) lo = gD;
        rgb[dstI + 1] = s < lo ? lo : s;
      }
      gL = gC;
      gC = gR;

      const bR = curRow[rOff + 2];
      const bU = prevRow[xOff + 2];
      const bD = rgb[nextI + 2];
      diff = (bC << 2) - (bL + bR + bU + bD);
      if (diff > 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let hi = bC > bL ? bC : bL;
        if (bR > hi) hi = bR;
        if (bU > hi) hi = bU;
        if (bD > hi) hi = bD;
        rgb[dstI + 2] = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let lo = bC < bL ? bC : bL;
        if (bR < lo) lo = bR;
        if (bU < lo) lo = bU;
        if (bD < lo) lo = bD;
        rgb[dstI + 2] = s < lo ? lo : s;
      }
      bL = bC;
      bC = bR;
    }
    const tmp = prevRow;
    prevRow = curRow;
    curRow = tmp;
  }
}

const BASE64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const BASE64_PAIR = new Array<string>(4096);
for (let a = 0; a < 64; a++) {
  for (let b = 0; b < 64; b++) {
    BASE64_PAIR[(a << 6) | b] = BASE64_ALPHABET[a] + BASE64_ALPHABET[b];
  }
}
const BASE64_DEC = new Int16Array(256).fill(-1);
for (let i = 0; i < 64; i++) {
  BASE64_DEC[BASE64_ALPHABET.charCodeAt(i)] = i;
}

export interface TemporalDepthState {
  width: number;
  height: number;
  smoothed: Float32Array;
  lo?: number;
  hi?: number;
  medNorm?: number;
  iqrNorm?: number;
  propExcess?: number;
  propKnee?: number;
  floorZ?: number;
  subtitleDepth?: number;
  luma?: Uint8Array;
  rgb?: Uint8Array;
}

export function computeModelDimensions(
  srcWidth: number,
  srcHeight: number,
  maxDim: number,
): { width: number; height: number } {
  const safeW = Math.max(1, srcWidth);
  const safeH = Math.max(1, srcHeight);
  const clampedMax = Math.max(PATCH_MULTIPLE, maxDim);
  const scale = clampedMax / Math.max(safeW, safeH);
  const roundToPatch = (v: number): number =>
    Math.max(PATCH_MULTIPLE, Math.round(v / PATCH_MULTIPLE) * PATCH_MULTIPLE);

  return {
    width: roundToPatch(safeW * scale),
    height: roundToPatch(safeH * scale),
  };
}

export function rgbaToNchwFloat32(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  if (rgba.length < pixelCount * 4) {
    throw new Error(`Expected at least ${pixelCount * 4} RGBA bytes, got ${rgba.length}`);
  }
  const needed = 3 * pixelCount;
  const out =
    outBuffer && outBuffer.length >= needed
      ? outBuffer.length === needed
        ? outBuffer
        : outBuffer.subarray(0, needed)
      : new Float32Array(needed);

  const src =
    rgba instanceof Uint8ClampedArray ? new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength) : rgba;
  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;
  if (IS_LITTLE_ENDIAN && (src.byteOffset & 3) === 0) {
    const words = new Uint32Array(src.buffer, src.byteOffset, pixelCount);
    for (let i = 0; i < pixelCount; i++) {
      const px = words[i];
      out[i] = LUT_R[px & 0xff];
      out[gOffset + i] = LUT_G[(px >>> 8) & 0xff];
      out[bOffset + i] = LUT_B[(px >>> 16) & 0xff];
    }
    return out;
  }
  for (let i = 0, base = 0; i < pixelCount; i++, base += 4) {
    out[i] = LUT_R[src[base]];
    out[gOffset + i] = LUT_G[src[base + 1]];
    out[bOffset + i] = LUT_B[src[base + 2]];
  }
  return out;
}

/**
 * Direct 3-channel RGB ImageNet-normalized NCHW Float32 conversion (avoids RGBA expansion).
 */
export function rgbToNchwFloat32(
  rgb: Uint8Array,
  width: number,
  height: number,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  if (rgb.length < pixelCount * 3) {
    throw new Error(`Expected at least ${pixelCount * 3} RGB bytes, got ${rgb.length}`);
  }
  const needed = 3 * pixelCount;
  const out =
    outBuffer && outBuffer.length >= needed
      ? outBuffer.length === needed
        ? outBuffer
        : outBuffer.subarray(0, needed)
      : new Float32Array(needed);
  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;
  for (let i = 0, base = 0; i < pixelCount; i++, base += 3) {
    out[i] = LUT_R[rgb[base]];
    out[gOffset + i] = LUT_G[rgb[base + 1]];
    out[bOffset + i] = LUT_B[rgb[base + 2]];
  }
  return out;
}

/**
 * Converts RGBA pixels into `[0, 1]` NCHW float32 tensor (used by MoGe-2 ONNX models).
 */
export function rgbaToNchwUnitFloat32(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  if (rgba.length < pixelCount * 4) {
    throw new Error(`Expected at least ${pixelCount * 4} RGBA bytes, got ${rgba.length}`);
  }
  const needed = 3 * pixelCount;
  const out =
    outBuffer && outBuffer.length >= needed
      ? outBuffer.length === needed
        ? outBuffer
        : outBuffer.subarray(0, needed)
      : new Float32Array(needed);
  const inv255 = 1 / 255;
  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;
  const src =
    rgba instanceof Uint8ClampedArray ? new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength) : rgba;
  if (IS_LITTLE_ENDIAN && (src.byteOffset & 3) === 0) {
    const words = new Uint32Array(src.buffer, src.byteOffset, pixelCount);
    for (let i = 0; i < pixelCount; i++) {
      const px = words[i];
      out[i] = (px & 0xff) * inv255;
      out[gOffset + i] = ((px >>> 8) & 0xff) * inv255;
      out[bOffset + i] = ((px >>> 16) & 0xff) * inv255;
    }
    return out;
  }
  for (let i = 0, base = 0; i < pixelCount; i++, base += 4) {
    out[i] = src[base] * inv255;
    out[gOffset + i] = src[base + 1] * inv255;
    out[bOffset + i] = src[base + 2] * inv255;
  }
  return out;
}

/** Direct 3-channel RGB `[0, 1]` NCHW float32 conversion (used by MoGe-2 ONNX models). */
export function rgbToNchwUnitFloat32(
  rgb: Uint8Array,
  width: number,
  height: number,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  if (rgb.length < pixelCount * 3) {
    throw new Error(`Expected at least ${pixelCount * 3} RGB bytes, got ${rgb.length}`);
  }
  const needed = 3 * pixelCount;
  const out =
    outBuffer && outBuffer.length >= needed
      ? outBuffer.length === needed
        ? outBuffer
        : outBuffer.subarray(0, needed)
      : new Float32Array(needed);
  const inv255 = 1 / 255;
  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;
  for (let i = 0, base = 0; i < pixelCount; i++, base += 3) {
    out[i] = rgb[base] * inv255;
    out[gOffset + i] = rgb[base + 1] * inv255;
    out[bOffset + i] = rgb[base + 2] * inv255;
  }
  return out;
}

/**
 * Fused 5-tap edge-clamped pre-sharpen + ImageNet-normalized NCHW Float32 conversion in a
 * single pass (read-only RGB input, zero intermediate copy or rolling row buffers).
 */
export function preSharpenRgbToNchwFloat32(
  rgb: Uint8Array,
  width: number,
  height: number,
  strength = 0.28,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  if (rgb.length < pixelCount * 3) {
    throw new Error(`Expected at least ${pixelCount * 3} RGB bytes, got ${rgb.length}`);
  }
  if (width < 3 || height < 3 || strength <= 0) {
    return rgbToNchwFloat32(rgb, width, height, outBuffer);
  }
  const needed = 3 * pixelCount;
  const out =
    outBuffer && outBuffer.length >= needed
      ? outBuffer.length === needed
        ? outBuffer
        : outBuffer.subarray(0, needed)
      : new Float32Array(needed);
  const k = Math.min(0.45, strength);
  const kInt = Math.round(k * 256);
  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;
  const rowStride = width * 3;

  // Top and bottom border rows unsharpened
  for (let x = 0, s = 0; x < width; x++, s += 3) {
    out[x] = LUT_R[rgb[s]];
    out[gOffset + x] = LUT_G[rgb[s + 1]];
    out[bOffset + x] = LUT_B[rgb[s + 2]];
  }
  const lastRowPix = (height - 1) * width;
  for (let x = 0, idx = lastRowPix, s = lastRowPix * 3; x < width; x++, idx++, s += 3) {
    out[idx] = LUT_R[rgb[s]];
    out[gOffset + idx] = LUT_G[rgb[s + 1]];
    out[bOffset + idx] = LUT_B[rgb[s + 2]];
  }

  const endX = width - 1;
  for (let y = 1; y < height - 1; y++) {
    const rowPix = y * width;
    const rowOff = y * rowStride;
    const prevOff = rowOff - rowStride;
    const nextOff = rowOff + rowStride;

    out[rowPix] = LUT_R[rgb[rowOff]];
    out[gOffset + rowPix] = LUT_G[rgb[rowOff + 1]];
    out[bOffset + rowPix] = LUT_B[rgb[rowOff + 2]];

    let rL = rgb[rowOff];
    let gL = rgb[rowOff + 1];
    let bL = rgb[rowOff + 2];
    let rC = rgb[rowOff + 3];
    let gC = rgb[rowOff + 4];
    let bC = rgb[rowOff + 5];
    for (let x = 1, idx = rowPix + 1, cOff = 3; x < endX; x++, idx++, cOff += 3) {
      const rOff = rowOff + cOff + 3;
      const uOff = prevOff + cOff;
      const dOff = nextOff + cOff;

      const rR = rgb[rOff];
      const rU = rgb[uOff];
      const rD = rgb[dOff];
      let rOut = rC;
      let diff = (rC << 2) - (rL + rR + rU + rD);
      if (diff > 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let hi = rC > rL ? rC : rL;
        if (rR > hi) hi = rR;
        if (rU > hi) hi = rU;
        if (rD > hi) hi = rD;
        rOut = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let lo = rC < rL ? rC : rL;
        if (rR < lo) lo = rR;
        if (rU < lo) lo = rU;
        if (rD < lo) lo = rD;
        rOut = s < lo ? lo : s;
      }
      out[idx] = LUT_R[rOut];
      rL = rC;
      rC = rR;

      const gR = rgb[rOff + 1];
      const gU = rgb[uOff + 1];
      const gD = rgb[dOff + 1];
      let gOut = gC;
      diff = (gC << 2) - (gL + gR + gU + gD);
      if (diff > 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let hi = gC > gL ? gC : gL;
        if (gR > hi) hi = gR;
        if (gU > hi) hi = gU;
        if (gD > hi) hi = gD;
        gOut = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let lo = gC < gL ? gC : gL;
        if (gR < lo) lo = gR;
        if (gU < lo) lo = gU;
        if (gD < lo) lo = gD;
        gOut = s < lo ? lo : s;
      }
      out[gOffset + idx] = LUT_G[gOut];
      gL = gC;
      gC = gR;

      const bR = rgb[rOff + 2];
      const bU = rgb[uOff + 2];
      const bD = rgb[dOff + 2];
      let bOut = bC;
      diff = (bC << 2) - (bL + bR + bU + bD);
      if (diff > 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let hi = bC > bL ? bC : bL;
        if (bR > hi) hi = bR;
        if (bU > hi) hi = bU;
        if (bD > hi) hi = bD;
        bOut = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let lo = bC < bL ? bC : bL;
        if (bR < lo) lo = bR;
        if (bU < lo) lo = bU;
        if (bD < lo) lo = bD;
        bOut = s < lo ? lo : s;
      }
      out[bOffset + idx] = LUT_B[bOut];
      bL = bC;
      bC = bR;
    }

    const rIdx = rowPix + endX;
    const rByte = rowOff + endX * 3;
    out[rIdx] = LUT_R[rgb[rByte]];
    out[gOffset + rIdx] = LUT_G[rgb[rByte + 1]];
    out[bOffset + rIdx] = LUT_B[rgb[rByte + 2]];
  }
  return out;
}

/** Fused 5-tap edge-clamped pre-sharpen + `[0, 1]` NCHW Float32 conversion (MoGe-2 path). */
export function preSharpenRgbToNchwUnitFloat32(
  rgb: Uint8Array,
  width: number,
  height: number,
  strength = 0.28,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  if (rgb.length < pixelCount * 3) {
    throw new Error(`Expected at least ${pixelCount * 3} RGB bytes, got ${rgb.length}`);
  }
  if (width < 3 || height < 3 || strength <= 0) {
    return rgbToNchwUnitFloat32(rgb, width, height, outBuffer);
  }
  const needed = 3 * pixelCount;
  const out =
    outBuffer && outBuffer.length >= needed
      ? outBuffer.length === needed
        ? outBuffer
        : outBuffer.subarray(0, needed)
      : new Float32Array(needed);
  const k = Math.min(0.45, strength);
  const kInt = Math.round(k * 256);
  const inv255 = 1 / 255;
  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;
  const rowStride = width * 3;

  for (let x = 0, s = 0; x < width; x++, s += 3) {
    out[x] = rgb[s] * inv255;
    out[gOffset + x] = rgb[s + 1] * inv255;
    out[bOffset + x] = rgb[s + 2] * inv255;
  }
  const lastRowPix = (height - 1) * width;
  for (let x = 0, idx = lastRowPix, s = lastRowPix * 3; x < width; x++, idx++, s += 3) {
    out[idx] = rgb[s] * inv255;
    out[gOffset + idx] = rgb[s + 1] * inv255;
    out[bOffset + idx] = rgb[s + 2] * inv255;
  }

  const endX = width - 1;
  for (let y = 1; y < height - 1; y++) {
    const rowPix = y * width;
    const rowOff = y * rowStride;
    const prevOff = rowOff - rowStride;
    const nextOff = rowOff + rowStride;

    out[rowPix] = rgb[rowOff] * inv255;
    out[gOffset + rowPix] = rgb[rowOff + 1] * inv255;
    out[bOffset + rowPix] = rgb[rowOff + 2] * inv255;

    let rL = rgb[rowOff];
    let gL = rgb[rowOff + 1];
    let bL = rgb[rowOff + 2];
    let rC = rgb[rowOff + 3];
    let gC = rgb[rowOff + 4];
    let bC = rgb[rowOff + 5];
    for (let x = 1, idx = rowPix + 1, cOff = 3; x < endX; x++, idx++, cOff += 3) {
      const rOff = rowOff + cOff + 3;
      const uOff = prevOff + cOff;
      const dOff = nextOff + cOff;

      const rR = rgb[rOff];
      const rU = rgb[uOff];
      const rD = rgb[dOff];
      let rOut = rC;
      let diff = (rC << 2) - (rL + rR + rU + rD);
      if (diff > 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let hi = rC > rL ? rC : rL;
        if (rR > hi) hi = rR;
        if (rU > hi) hi = rU;
        if (rD > hi) hi = rD;
        rOut = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = rC + ((diff * kInt + 512) >> 10);
        let lo = rC < rL ? rC : rL;
        if (rR < lo) lo = rR;
        if (rU < lo) lo = rU;
        if (rD < lo) lo = rD;
        rOut = s < lo ? lo : s;
      }
      out[idx] = rOut * inv255;
      rL = rC;
      rC = rR;

      const gR = rgb[rOff + 1];
      const gU = rgb[uOff + 1];
      const gD = rgb[dOff + 1];
      let gOut = gC;
      diff = (gC << 2) - (gL + gR + gU + gD);
      if (diff > 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let hi = gC > gL ? gC : gL;
        if (gR > hi) hi = gR;
        if (gU > hi) hi = gU;
        if (gD > hi) hi = gD;
        gOut = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = gC + ((diff * kInt + 512) >> 10);
        let lo = gC < gL ? gC : gL;
        if (gR < lo) lo = gR;
        if (gU < lo) lo = gU;
        if (gD < lo) lo = gD;
        gOut = s < lo ? lo : s;
      }
      out[gOffset + idx] = gOut * inv255;
      gL = gC;
      gC = gR;

      const bR = rgb[rOff + 2];
      const bU = rgb[uOff + 2];
      const bD = rgb[dOff + 2];
      let bOut = bC;
      diff = (bC << 2) - (bL + bR + bU + bD);
      if (diff > 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let hi = bC > bL ? bC : bL;
        if (bR > hi) hi = bR;
        if (bU > hi) hi = bU;
        if (bD > hi) hi = bD;
        bOut = s > hi ? hi : s;
      } else if (diff < 0) {
        const s = bC + ((diff * kInt + 512) >> 10);
        let lo = bC < bL ? bC : bL;
        if (bR < lo) lo = bR;
        if (bU < lo) lo = bU;
        if (bD < lo) lo = bD;
        bOut = s < lo ? lo : s;
      }
      out[bOffset + idx] = bOut * inv255;
      bL = bC;
      bC = bR;
    }

    const rIdx = rowPix + endX;
    const rByte = rowOff + endX * 3;
    out[rIdx] = rgb[rByte] * inv255;
    out[gOffset + rIdx] = rgb[rByte + 1] * inv255;
    out[bOffset + rIdx] = rgb[rByte + 2] * inv255;
  }
  return out;
}

/**
 * Fast bilinear resampling of a single-channel Float32 depth map (e.g. from a fixed-size
 * 518x518 Distill-Any-Depth output back to the aspect-preserving model resolution).
 */
export function resizeFloat32Bilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  out?: Float32Array,
): Float32Array {
  const needed = dstW * dstH;
  const dst =
    out && out.length >= needed
      ? out.length === needed
        ? out
        : out.subarray(0, needed)
      : new Float32Array(needed);
  if (srcW === dstW && srcH === dstH) {
    dst.set(src.subarray(0, needed));
    return dst;
  }
  const sx = srcW / dstW;
  const sy = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const fy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = fy | 0;
    const y1 = y0 + 1 < srcH ? y0 + 1 : srcH - 1;
    const wy = fy - y0;
    const wy0 = 1 - wy;
    const r0 = y0 * srcW;
    const r1 = y1 * srcW;
    const oRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const fx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = fx | 0;
      const x1 = x0 + 1 < srcW ? x0 + 1 : srcW - 1;
      const wx = fx - x0;
      const top = src[r0 + x0] * (1 - wx) + src[r0 + x1] * wx;
      const bot = src[r1 + x0] * (1 - wx) + src[r1 + x1] * wx;
      dst[oRow + x] = top * wy0 + bot * wy;
    }
  }
  return dst;
}

export interface DepthNormalizeOptions {
  enhanceSubjects?: boolean;
  motionAdaptive?: boolean;
  spatialSmooth?: boolean;
  /** Optional current-frame luma (`0..255`, length = width*height) for legacy luma-guided EMA. */
  luma?: Uint8Array;
  /** Optional current-frame packed RGB (`0..255`, length = 3*width*height) for hue-aware zero-ghost EMA. */
  rgb?: Uint8Array;
  /** Optional active-picture bounds excluding black letterbox/pillarbox framing bars. */
  activeBounds?: ActivePictureBounds;
  /** Optional stabilized V3 linear depth floorZ to persist in nextState. */
  floorZ?: number;
  /** Optional reusable output buffers for zero-allocation steady-state video loops. */
  outDepthU8?: Uint8Array;
  outDepth16?: Uint8Array;
  outSmoothed?: Float32Array;
  outRgb?: Uint8Array;
  outLuma?: Uint8Array;
  /** Skip populating legacy 8-bit `depthU8` when caller only reads 16-bit depth (`depth16`). */
  skipDepthU8?: boolean;
}

function computeRgbStatsInBounds(
  curRgb: Uint8Array,
  prevRgb: Uint8Array,
  width: number,
  height: number,
  bounds?: ActivePictureBounds,
): RgbSceneStats {
  if (!bounds?.hasBars) {
    return computeRgbSceneStats(curRgb, prevRgb);
  }
  const activeW = bounds.right - bounds.left;
  const activeH = bounds.bottom - bounds.top;
  const activePixels = activeW * activeH;
  if (activePixels <= 0 || curRgb.length < width * height * 3 || prevRgb.length < width * height * 3) {
    return computeRgbSceneStats(curRgb, prevRgb);
  }
  const { sampleTarget, changedPixelMaxChThresh } = RGB_SCENE_STATS_CONSTANTS;
  const step = Math.max(1, Math.round(Math.sqrt(activePixels / sampleTarget)));
  let sum = 0;
  let changed = 0;
  let n = 0;
  for (let y = bounds.top; y < bounds.bottom; y += step) {
    const rowBase = y * width;
    for (let x = bounds.left; x < bounds.right; x += step) {
      const o = (rowBase + x) * 3;
      const maxCh = Math.max(
        Math.abs(curRgb[o] - prevRgb[o]),
        Math.abs(curRgb[o + 1] - prevRgb[o + 1]),
        Math.abs(curRgb[o + 2] - prevRgb[o + 2]),
      );
      sum += maxCh;
      if (maxCh > changedPixelMaxChThresh) changed++;
      n++;
    }
  }
  return { meanDiff: n > 0 ? sum / (n * 255) : 0, changedFrac: n > 0 ? changed / n : 0 };
}

function clampActiveBorderInPlace(
  buf: Float32Array,
  width: number,
  height: number,
  bounds: ActivePictureBounds,
): void {
  const { left, top, right, bottom } = bounds;
  if (!bounds.hasBars || right <= left || bottom <= top) return;
  for (let y = top; y < bottom; y++) {
    const row = y * width;
    if (left > 0) buf.fill(buf[row + left], row, row + left);
    if (right < width) buf.fill(buf[row + right - 1], row + right, row + width);
  }
  const topSrc = top * width;
  for (let y = 0; y < top; y++) {
    buf.set(buf.subarray(topSrc, topSrc + width), y * width);
  }
  const botSrc = (bottom - 1) * width;
  for (let y = bottom; y < height; y++) {
    buf.set(buf.subarray(botSrc, botSrc + width), y * width);
  }
}

/**
 * Detects centered high-contrast burnt-in subtitle rows inside the bottom 28% of the active
 * picture and flattens their depth onto a single rigid plane near screen convergence so text
 * stays sharp, avoids inter-word depth cliffs, and never swims across frames.
 */
interface SubtitleBox {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

function stabilizeSubtitleDepthWithBox(
  buf: Float32Array,
  width: number,
  height: number,
  rgb: Uint8Array,
  activeBounds?: ActivePictureBounds,
  prevSubtitleDepth?: number,
): { depth: number | undefined; box?: SubtitleBox } {
  const S = SUBTITLE_STABILIZE_CONSTANTS;
  if (
    width < S.minActiveDim ||
    height < S.minActiveDim ||
    buf.length < width * height ||
    rgb.length < width * height * 3
  ) {
    return { depth: prevSubtitleDepth };
  }
  const left = activeBounds?.hasBars ? activeBounds.left : 0;
  const top = activeBounds?.hasBars ? activeBounds.top : 0;
  const right = activeBounds?.hasBars ? activeBounds.right : width;
  const bottom = activeBounds?.hasBars ? activeBounds.bottom : height;
  const activeW = right - left;
  const activeH = bottom - top;
  if (activeW < S.minActiveDim || activeH < S.minActiveDim) {
    return { depth: prevSubtitleDepth };
  }
  const yStart = Math.floor(top + activeH * S.searchTopFrac);
  const yEnd = bottom - 1;
  const minHits = Math.max(S.minHitsFloor, Math.floor(activeW * S.minHitFrac));
  const xMinBound = Math.max(left + 2, left);
  const xMaxBound = Math.min(right - 3, right - 1);
  const rowRgbStride = width * 3;
  const nyUpOff = -2 * rowRgbStride;
  const nyDownOff = 2 * rowRgbStride;
  const darkLim = S.darkOutlineMaxU8;

  const rowSpan = Math.max(0, yEnd - yStart);
  if (subtitleRowYScratch.length < rowSpan) {
    subtitleRowYScratch = new Int32Array(rowSpan);
    subtitleRowMinXScratch = new Int32Array(rowSpan);
    subtitleRowMaxXScratch = new Int32Array(rowSpan);
  }
  let detectedCount = 0;
  for (let y = yStart; y < yEnd; y++) {
    let hits = 0;
    let transitions = 0;
    let prevBright = false;
    let minX = right;
    let maxX = left - 1;
    const rowBase = y * width;
    const canUp = y - 2 >= top;
    const canDown = y + 2 < bottom;
    for (let x = xMinBound; x <= xMaxBound; x += S.scanStepX) {
      const o = (rowBase + x) * 3;
      const r = rgb[o];
      const g = rgb[o + 1];
      if (r < S.whiteMinCh || g < S.whiteMinCh) {
        if (prevBright) {
          transitions++;
          prevBright = false;
        }
        continue;
      }
      const b = rgb[o + 2];
      const hi = r > g ? (r > b ? r : b) : g > b ? g : b;
      const lo = r < g ? (r < b ? r : b) : g < b ? g : b;
      const isWhite = lo >= S.whiteMinCh && hi - lo <= S.whiteMaxChromaSpan;
      const isYellow = r >= S.yellowMinR && g >= S.yellowMinG && b <= S.yellowMaxB;
      const isBright = isWhite || isYellow;
      if (isBright) {
        const oL1 = o - 3;
        const oR1 = o + 3;
        const oL2 = o - 6;
        const oR2 = o + 6;
        const oU = o + nyUpOff;
        const oD = o + nyDownOff;
        const hasDark =
          (rgb[oL1] <= darkLim && rgb[oL1 + 1] <= darkLim && rgb[oL1 + 2] <= darkLim) ||
          (rgb[oR1] <= darkLim && rgb[oR1 + 1] <= darkLim && rgb[oR1 + 2] <= darkLim) ||
          (rgb[oL2] <= darkLim && rgb[oL2 + 1] <= darkLim && rgb[oL2 + 2] <= darkLim) ||
          (rgb[oR2] <= darkLim && rgb[oR2 + 1] <= darkLim && rgb[oR2 + 2] <= darkLim) ||
          (canUp && rgb[oU] <= darkLim && rgb[oU + 1] <= darkLim && rgb[oU + 2] <= darkLim) ||
          (canDown && rgb[oD] <= darkLim && rgb[oD + 1] <= darkLim && rgb[oD + 2] <= darkLim);
        if (hasDark) {
          hits++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
        }
      }
      if (isBright !== prevBright) {
        transitions++;
        prevBright = isBright;
      }
    }
    const span = maxX >= minX ? (maxX - minX + 1) / activeW : 0;
    const centered =
      minX < left + activeW * S.centerLeftMaxFrac && maxX > left + activeW * S.centerRightMinFrac;
    if (hits >= minHits && span >= S.minSpanFrac && centered && transitions >= S.minTransitions) {
      subtitleRowYScratch[detectedCount] = y;
      subtitleRowMinXScratch[detectedCount] = minX;
      subtitleRowMaxXScratch[detectedCount] = maxX;
      detectedCount++;
    }
  }
  if (detectedCount === 0) {
    return { depth: prevSubtitleDepth };
  }

  let bandTop = subtitleRowYScratch[0];
  let bandBot = subtitleRowYScratch[0];
  let boxMinX = subtitleRowMinXScratch[0];
  let boxMaxX = subtitleRowMaxXScratch[0];
  for (let i = 1; i < detectedCount; i++) {
    const ry = subtitleRowYScratch[i];
    if (ry - bandBot <= S.maxRowGapPx) {
      bandBot = ry;
      if (subtitleRowMinXScratch[i] < boxMinX) boxMinX = subtitleRowMinXScratch[i];
      if (subtitleRowMaxXScratch[i] > boxMaxX) boxMaxX = subtitleRowMaxXScratch[i];
    } else {
      bandTop = ry;
      bandBot = ry;
      boxMinX = subtitleRowMinXScratch[i];
      boxMaxX = subtitleRowMaxXScratch[i];
    }
  }

  const coreTop = Math.max(top, bandTop - S.corePadY);
  const coreBot = Math.min(bottom - 1, bandBot + S.corePadY);
  const featherTop = Math.max(top, coreTop - S.featherPadY);
  const featherBot = Math.min(bottom - 1, coreBot + S.featherPadY);
  const x0 = Math.max(left, boxMinX - S.padX);
  const x1 = Math.min(right - 1, boxMaxX + S.padX);

  const boxSamples = (x1 - x0 + 1) * (coreBot - coreTop + 1);
  if (sampleScratch.length < boxSamples) {
    sampleScratch = new Float32Array(boxSamples);
  }
  let sN = 0;
  for (let y = coreTop; y <= coreBot; y++) {
    const rOff = y * width;
    for (let x = x0; x <= x1; x++) {
      sampleScratch[sN++] = buf[rOff + x];
    }
  }
  const view = sampleScratch.subarray(0, sN);
  const p75Idx = Math.min(sN - 1, Math.floor(sN * S.sampleQuantile));
  const p75 = sN > 0 ? quickselectFloat32(view, 0, sN - 1, p75Idx) : S.targetStdDepth;
  const rawTarget = p75 > S.p75HighThresh ? S.targetHighDepth : S.targetStdDepth;
  const targetDepth =
    prevSubtitleDepth !== undefined
      ? prevSubtitleDepth + (rawTarget - prevSubtitleDepth) * S.temporalAlpha
      : rawTarget;

  for (let y = featherTop; y <= featherBot; y++) {
    const dist = y < coreTop ? coreTop - y : y > coreBot ? y - coreBot : 0;
    const w = dist === 0 ? 1.0 : dist === 1 ? S.featherWeightDist1 : S.featherWeightDist2;
    const oneMinusW = 1 - w;
    const rOff = y * width;
    for (let x = x0; x <= x1; x++) {
      const idx = rOff + x;
      buf[idx] = w === 1.0 ? targetDepth : buf[idx] * oneMinusW + targetDepth * w;
    }
  }
  return { depth: targetDepth, box: { x0, x1, y0: featherTop, y1: featherBot } };
}

/**
 * Detects centered high-contrast burnt-in subtitle rows inside the bottom 28% of the active
 * picture and flattens their depth onto a single rigid plane near screen convergence so text
 * stays sharp, avoids inter-word depth cliffs, and never swims across frames.
 */
export function stabilizeSubtitleDepthInPlace(
  buf: Float32Array,
  width: number,
  height: number,
  rgb: Uint8Array,
  activeBounds?: ActivePictureBounds,
  prevSubtitleDepth?: number,
): number | undefined {
  return stabilizeSubtitleDepthWithBox(buf, width, height, rgb, activeBounds, prevSubtitleDepth).depth;
}

/**
 * Separable 3-tap RGB-guided bilateral filter removes 14x14 ViT patch ripples on smooth
 * walls/skin while locking foreground silhouettes tightly onto RGB edges before EMA.
 * Uses fully inlined monomorphic loops (zero per-pixel closures) for low-end CPU speed.
 */
function smoothNormalizedDepthInPlace(
  buf: Float32Array,
  width: number,
  height: number,
  rgb?: Uint8Array,
): void {
  const count = width * height;
  if (width < 3 || height < 3 || count === 0) {
    return;
  }
  if (smoothScratch.length < count) {
    smoothScratch = new Float32Array(count);
  }
  if (smoothRowWScratch.length < width) {
    smoothRowWScratch = new Float32Array(width);
  }
  const B = BILATERAL_SMOOTH_CONSTANTS;
  const edgeThresh = B.edgeDepthThresh;
  const invDepthVarScale = (1 / (B.depthSigma * B.depthSigma)) * EXP_NEG_LUT_SCALE;
  const invRgbVarScale = (1 / (B.rgbSigmaPerChannel * B.rgbSigmaPerChannel * 3)) * EXP_NEG_LUT_SCALE;
  const maxRgbDistSq = B.maxRgbDistSq;
  const lut = EXP_NEG_LUT;
  const lutSize = EXP_NEG_LUT_SIZE;
  const lutMax = lutSize - 1;
  const dst = smoothScratch;
  const rowW = smoothRowWScratch;

  if (rgb && rgb.length >= count * 3) {
    // Horizontal pass (RGB-guided): exploits exact weight symmetry w(x, x+1) === w(x+1, x),
    // single EXP_NEG_LUT sum lookup, and register-carried (l, c, r) + RGB values.
    const edgeThreshSq = edgeThresh * edgeThresh;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      const endX = width - 1;
      let l = buf[row];
      dst[row] = l;
      let c = buf[row + 1];
      const o0 = row * 3;
      const rL = rgb[o0];
      const gL = rgb[o0 + 1];
      const bL = rgb[o0 + 2];
      let rC = rgb[o0 + 3];
      let gC = rgb[o0 + 4];
      let bC = rgb[o0 + 5];
      let wl = 0;
      let dd = l - c;
      let dd2 = dd * dd;
      if (dd2 < edgeThreshSq) {
        const dr = rL - rC;
        const dg = gL - gC;
        const db = bL - bC;
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < maxRgbDistSq) {
          const e = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
          if (e < lutSize) wl = lut[e];
        }
      }
      for (let x = 1, idx = row + 1, oR = o0 + 6; x < endX; x++, idx++, oR += 3) {
        const r = buf[idx + 1];
        const rR = rgb[oR];
        const gR = rgb[oR + 1];
        const bR = rgb[oR + 2];
        let wr = 0;
        dd = r - c;
        dd2 = dd * dd;
        if (dd2 < edgeThreshSq) {
          const dr = rR - rC;
          const dg = gR - gC;
          const db = bR - bC;
          const d2 = dr * dr + dg * dg + db * db;
          if (d2 < maxRgbDistSq) {
            const e = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
            if (e < lutSize) wr = lut[e];
          }
        }
        const wSum = wl + wr;
        dst[idx] = wSum === 0 ? c : (c * 2 + l * wl + r * wr) / (2 + wSum);
        l = c;
        c = r;
        rC = rR;
        gC = gR;
        bC = bR;
        wl = wr;
      }
      dst[row + endX] = c;
    }

    // Vertical pass (RGB-guided): exploits vertical weight symmetry via L1-cache rowW[] buffer.
    const lastRow = (height - 1) * width;
    const rowRgbStride = width * 3;
    for (let x = 0, o0 = 0, o1 = rowRgbStride; x < width; x++, o0 += 3, o1 += 3) {
      const top = dst[x];
      buf[x] = top;
      buf[lastRow + x] = dst[lastRow + x];
      const below = dst[width + x];
      let w0 = 0;
      const dd = below - top;
      const dd2 = dd * dd;
      if (dd2 < edgeThreshSq) {
        const dr = rgb[o1] - rgb[o0];
        const dg = rgb[o1 + 1] - rgb[o0 + 1];
        const db = rgb[o1 + 2] - rgb[o0 + 2];
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < maxRgbDistSq) {
          const e = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
          if (e < lutSize) w0 = lut[e];
        }
      }
      rowW[x] = w0;
    }
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      let uIdx = row - width;
      let idx = row;
      let dIdx = row + width;
      let oC = row * 3;
      let oD = oC + rowRgbStride;
      for (let x = 0; x < width; x++, uIdx++, idx++, dIdx++, oC += 3, oD += 3) {
        const c = dst[idx];
        const u = dst[uIdx];
        const d = dst[dIdx];
        const wu = rowW[x];
        let wd = 0;
        const dd = d - c;
        const dd2 = dd * dd;
        if (dd2 < edgeThreshSq) {
          const dr = rgb[oD] - rgb[oC];
          const dg = rgb[oD + 1] - rgb[oC + 1];
          const db = rgb[oD + 2] - rgb[oC + 2];
          const d2 = dr * dr + dg * dg + db * db;
          if (d2 < maxRgbDistSq) {
            const e = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
            if (e < lutSize) wd = lut[e];
          }
        }
        const wSum = wu + wd;
        buf[idx] = wSum === 0 ? c : (c * 2 + u * wu + d * wd) / (2 + wSum);
        rowW[x] = wd;
      }
    }
    return;
  }

  // Depth-only fast path (symmetric weight reuse, zero RGB indexing)
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const endX = width - 1;
    let l = buf[row];
    dst[row] = l;
    let c = buf[row + 1];
    const dl = l > c ? l - c : c - l;
    const xl = dl < edgeThresh ? (dl * dl * invDepthVarScale) | 0 : lutMax + 1;
    let wl = xl <= lutMax ? lut[xl] : 0;
    for (let x = 1; x < endX; x++) {
      const r = buf[row + x + 1];
      const dr = r > c ? r - c : c - r;
      const xr = dr < edgeThresh ? (dr * dr * invDepthVarScale) | 0 : lutMax + 1;
      const wr = xr <= lutMax ? lut[xr] : 0;
      const wSum = wl + wr;
      dst[row + x] = wSum === 0 ? c : (c * 2 + l * wl + r * wr) / (2 + wSum);
      l = c;
      c = r;
      wl = wr;
    }
    dst[row + endX] = c;
  }
  const lastRow = (height - 1) * width;
  for (let x = 0; x < width; x++) {
    const top = dst[x];
    buf[x] = top;
    buf[lastRow + x] = dst[lastRow + x];
    const below = dst[width + x];
    const dd = below > top ? below - top : top - below;
    const xd = dd < edgeThresh ? (dd * dd * invDepthVarScale) | 0 : lutMax + 1;
    rowW[x] = xd <= lutMax ? lut[xd] : 0;
  }
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const c = dst[idx];
      const u = dst[idx - width];
      const d = dst[idx + width];
      const wu = rowW[x];
      const dd = d > c ? d - c : c - d;
      const xd = dd < edgeThresh ? (dd * dd * invDepthVarScale) | 0 : lutMax + 1;
      const wd = xd <= lutMax ? lut[xd] : 0;
      const wSum = wu + wd;
      buf[idx] = wSum === 0 ? c : (c * 2 + u * wu + d * wd) / (2 + wSum);
      rowW[x] = wd;
    }
  }
}

/**
 * Estimates integer global camera-pan translation `(dx, dy)` in depth-map pixels via
 * coarse strided RGB SAD (< 0.1ms). Returns `{ dx: 0, dy: 0 }` unless a coherent global
 * shift cuts frame-wide error by >= 30% with low residual, keeping backgrounds rock-solid
 * during smooth camera pans without warping local object motion.
 */
export function estimateGlobalPanShift(
  curRgb: Uint8Array,
  prevRgb: Uint8Array,
  width: number,
  height: number,
): { dx: number; dy: number } {
  const G = GLOBAL_PAN_ESTIMATE_CONSTANTS;
  if (
    width < G.minDim ||
    height < G.minDim ||
    curRgb.length < width * height * 3 ||
    prevRgb.length < width * height * 3
  ) {
    return { dx: 0, dy: 0 };
  }
  const marginX = G.marginX;
  const marginY = G.marginY;
  const stepX = Math.max(4, (width / G.gridCols) | 0);
  const stepY = Math.max(4, (height / G.gridRows) | 0);

  const evalSad = (dx: number, dy: number): number => {
    let sum = 0;
    let n = 0;
    for (let y = marginY; y < height - marginY; y += stepY) {
      const py = y - dy;
      for (let x = marginX; x < width - marginX; x += stepX) {
        const px = x - dx;
        const oC = (y * width + x) * 3;
        const oP = (py * width + px) * 3;
        sum +=
          Math.abs(curRgb[oC] - prevRgb[oP]) +
          Math.abs(curRgb[oC + 1] - prevRgb[oP + 1]) +
          Math.abs(curRgb[oC + 2] - prevRgb[oP + 2]);
        n += 3;
      }
    }
    return n > 0 ? sum / (n * 255) : 1;
  };

  const sad0 = evalSad(0, 0);
  if (sad0 < G.staticSadSkipThresh) {
    return { dx: 0, dy: 0 };
  }
  let bestDx = 0;
  let bestDy = 0;
  let bestSad = sad0;
  for (let dy = -G.maxShiftY; dy <= G.maxShiftY; dy += G.coarseStep) {
    for (let dx = -G.maxShiftX; dx <= G.maxShiftX; dx += G.coarseStep) {
      if (dx === 0 && dy === 0) continue;
      const s = evalSad(dx, dy);
      if (s < bestSad) {
        bestSad = s;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }
  const baseDx = bestDx;
  const baseDy = bestDy;
  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      if (ox === 0 && oy === 0) continue;
      const cx = baseDx + ox;
      const cy = baseDy + oy;
      if (cx < -G.maxShiftX || cx > G.maxShiftX || cy < -G.maxShiftY || cy > G.maxShiftY) continue;
      const s = evalSad(cx, cy);
      if (s < bestSad) {
        bestSad = s;
        bestDx = cx;
        bestDy = cy;
      }
    }
  }
  if (bestSad < sad0 * G.improvementRatioMax && bestSad < G.maxResidualSad) {
    return { dx: bestDx, dy: bestDy };
  }
  return { dx: 0, dy: 0 };
}

function ensureSubjectShapeLut(
  activeMedNorm: number,
  activeIqrNorm: number,
  activePropExcess = 0,
  activePropKnee: number = DEPTH_NORM_QUANTILES.propKneeMax,
): void {
  if (
    shapeLutWarm &&
    Math.abs(activeMedNorm - lastShapeLutMed) < 1e-4 &&
    Math.abs(activeIqrNorm - lastShapeLutIqr) < 1e-4 &&
    Math.abs(activePropExcess - lastShapeLutPropExcess) < 1e-4 &&
    Math.abs(activePropKnee - lastShapeLutPropKnee) < 1e-4
  ) {
    return;
  }
  lastShapeLutMed = activeMedNorm;
  lastShapeLutIqr = activeIqrNorm;
  lastShapeLutPropExcess = activePropExcess;
  lastShapeLutPropKnee = activePropKnee;
  shapeLutWarm = true;
  const Q = DEPTH_NORM_QUANTILES;
  const usePropKnee = activePropExcess > 1e-4 && activePropKnee < Q.propTargetBodyTop - 1e-3;
  const propGain = usePropKnee
    ? (activePropKnee + (Q.propTargetBodyTop - activePropKnee) * activePropExcess) /
      Math.max(Q.propKneeMin, activePropKnee)
    : 1;
  const propEps = Q.propSoftKneeEps;
  const evalRawKnee = (t: number): number => 0.5 * (propGain * t + 1 - Math.hypot(propGain * t - 1, propEps));
  const knee0 = usePropKnee ? evalRawKnee(0) : 0;
  const knee1 = usePropKnee ? evalRawKnee(1) : 1;
  const invKneeSpan = usePropKnee && knee1 > knee0 + 1e-6 ? 1 / (knee1 - knee0) : 1;
  const S = SUBJECT_SHAPE_LUT_CONSTANTS;
  const lutScale = SHAPE_LUT_SIZE - 1;
  const invLutMax = 1 / lutScale;
  const bimodalT = Math.max(
    0,
    Math.min(1, (activeIqrNorm - S.iqrContinuousMax) / (S.iqrBimodalMin - S.iqrContinuousMax)),
  );
  const gamma = S.baseGamma + bimodalT * S.bimodalGammaDelta;
  const slope = S.baseSlope - bimodalT * S.bimodalSlopeDelta;
  const sigmoidMix = S.baseSigmoidMix - bimodalT * S.bimodalSigmoidMixDelta;
  const oneMinusMix = 1 - sigmoidMix;
  const b0 = sigmoidMix / (1 + Math.exp(activeMedNorm * slope));
  const b1 = oneMinusMix + sigmoidMix / (1 + Math.exp(-(1 - activeMedNorm) * slope));
  const invSpan = b1 > b0 + 1e-6 ? 1 / (b1 - b0) : 1;
  shapeLut[0] = 0;
  shapeLut[lutScale] = 1;
  for (let k = 1; k < lutScale; k++) {
    const xRaw = k * invLutMax;
    const x = usePropKnee ? Math.max(0, Math.min(1, (evalRawKnee(xRaw) - knee0) * invKneeSpan)) : xRaw;
    const raw = oneMinusMix * x ** gamma + sigmoidMix / (1 + Math.exp(-(x - activeMedNorm) * slope));
    const v = (raw - b0) * invSpan;
    shapeLut[k] = v <= 0 ? 0 : v >= 1 ? 1 : v;
  }
}

function evalMotionAdaptiveRgbEma(
  shaped: number,
  prevVal: number,
  pdr: number,
  pdg: number,
  pdb: number,
  emaAlpha: number,
  staticAlpha: number,
  oneMinusStatic: number,
  mildAlpha: number,
  visualConfirmsSameShot: boolean,
): number {
  const E = PIXEL_EMA_CONSTANTS;
  const depthDrop = prevVal - shaped;
  const delta = depthDrop >= 0 ? depthDrop : -depthDrop;
  if ((pdr | pdg | pdb) === 0 && delta <= E.deltaStaticMax) {
    return staticAlpha * shaped + oneMinusStatic * prevVal;
  }
  const adr = pdr < 0 ? -pdr : pdr;
  const adg = pdg < 0 ? -pdg : pdg;
  const adb = pdb < 0 ? -pdb : pdb;
  const rgbDelta = adr > adg ? (adr > adb ? adr : adb) : adg > adb ? adg : adb;
  if (
    rgbDelta >= E.rgbSnapDelta ||
    (depthDrop >= E.wakeDropMin && rgbDelta >= E.wakeRgbDeltaMin) ||
    depthDrop >= E.staticWakeDropFullSnapMin ||
    (delta >= E.largeDeltaMin && rgbDelta >= E.largeDeltaRgbMin)
  ) {
    return shaped;
  }
  let alpha: number;
  if (delta <= E.deltaStaticMax) {
    alpha = staticAlpha;
  } else if (delta <= E.deltaMildMax) {
    alpha =
      staticAlpha +
      ((delta - E.deltaStaticMax) / (E.deltaMildMax - E.deltaStaticMax)) * (mildAlpha - staticAlpha);
  } else if (delta >= E.deltaSnapMin) {
    alpha = 1.0;
  } else if (delta >= E.deltaHighStart) {
    const base = Math.min(E.deltaRampCap, emaAlpha + (delta - E.deltaRampStart) * E.deltaRampSlope);
    alpha = base + ((delta - E.deltaHighStart) / (E.deltaSnapMin - E.deltaHighStart)) * (1.0 - base);
  } else {
    alpha = Math.min(E.deltaRampCap, emaAlpha + (delta - E.deltaRampStart) * E.deltaRampSlope);
  }
  if (
    visualConfirmsSameShot &&
    rgbDelta <= E.staticCameraRgbMax &&
    depthDrop < E.staticCameraDropSnapMin &&
    alpha > mildAlpha
  ) {
    alpha = mildAlpha;
  } else if (rgbDelta >= E.rgbMotionRampStart) {
    const motionAlpha =
      E.rgbMotionAlphaBase +
      ((rgbDelta - E.rgbMotionRampStart) / (E.rgbSnapDelta - E.rgbMotionRampStart)) * E.rgbMotionAlphaSpan;
    if (motionAlpha > alpha) alpha = motionAlpha;
  }
  if (depthDrop >= E.staticCameraDropSnapMin) {
    const dropAlpha =
      E.staticWakeDropAlphaBase +
      ((depthDrop - E.staticCameraDropSnapMin) / (E.staticWakeDropFullSnapMin - E.staticCameraDropSnapMin)) *
        E.staticWakeDropAlphaSpan;
    if (dropAlpha > alpha) alpha = dropAlpha;
  }
  return alpha * shaped + (1 - alpha) * prevVal;
}

function shapeHoriRow(
  rawDepth: Float32Array,
  curRgb: Uint8Array,
  ring: Float32Array,
  row: number,
  ringOff: number,
  width: number,
  lo: number,
  invRange: number,
  enhanceSubjects: boolean,
): void {
  const B = BILATERAL_SMOOTH_CONSTANTS;
  const edgeThreshSq = B.edgeDepthThresh * B.edgeDepthThresh;
  const invDepthVarScale = (1 / (B.depthSigma * B.depthSigma)) * EXP_NEG_LUT_SCALE;
  const invRgbVarScale = (1 / (B.rgbSigmaPerChannel * B.rgbSigmaPerChannel * 3)) * EXP_NEG_LUT_SCALE;
  const maxRgbDistSq = B.maxRgbDistSq;
  const lut = EXP_NEG_LUT;
  const lutLen = EXP_NEG_LUT_SIZE;
  const invW = INV_2_PLUS_W_LUT;
  const invWScale = INV_2_PLUS_W_LUT_SCALE;
  const endX = width - 1;
  const o0 = row * 3;
  let l: number;
  let c: number;
  const sLut = shapeLut;
  const lutScale = SHAPE_LUT_SIZE - 1;
  const lut0 = sLut[0];
  const lutEnd = sLut[lutScale];
  const scaleToLut = invRange * lutScale;
  const shapeBias = -lo * scaleToLut + 0.5;
  const linBias = -lo * invRange;

  if (enhanceSubjects) {
    const k0 = (rawDepth[row] * scaleToLut + shapeBias) | 0;
    l = k0 <= 0 ? lut0 : k0 >= lutScale ? lutEnd : sLut[k0];
    const k1 = (rawDepth[row + 1] * scaleToLut + shapeBias) | 0;
    c = k1 <= 0 ? lut0 : k1 >= lutScale ? lutEnd : sLut[k1];
  } else {
    const n0 = rawDepth[row] * invRange + linBias;
    l = n0 <= 0 ? 0 : n0 >= 1 ? 1 : n0;
    const n1 = rawDepth[row + 1] * invRange + linBias;
    c = n1 <= 0 ? 0 : n1 >= 1 ? 1 : n1;
  }
  ring[ringOff] = l;
  let rC = curRgb[o0 + 3];
  let gC = curRgb[o0 + 4];
  let bC = curRgb[o0 + 5];
  let dd = l - c;
  let dd2 = dd * dd;
  let wl = 0;
  if (dd2 < edgeThreshSq) {
    const dr = curRgb[o0] - rC;
    const dg = curRgb[o0 + 1] - gC;
    const db = curRgb[o0 + 2] - bC;
    const d2 = dr * dr + dg * dg + db * db;
    if (d2 < maxRgbDistSq) {
      const k = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
      if (k < lutLen) wl = lut[k];
    }
  }
  if (enhanceSubjects) {
    for (let x = 1, idx = row + 1, oR = o0 + 6; x < endX; x++, idx++, oR += 3) {
      const kr = (rawDepth[idx + 1] * scaleToLut + shapeBias) | 0;
      const r = kr <= 0 ? lut0 : kr >= lutScale ? lutEnd : sLut[kr];
      const rR = curRgb[oR];
      const gR = curRgb[oR + 1];
      const bR = curRgb[oR + 2];
      dd = r - c;
      dd2 = dd * dd;
      let wr = 0;
      if (dd2 < edgeThreshSq) {
        const dr = rR - rC;
        const dg = gR - gC;
        const db = bR - bC;
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < maxRgbDistSq) {
          const k = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
          if (k < lutLen) wr = lut[k];
        }
      }
      ring[ringOff + x] = (c * 2 + l * wl + r * wr) * invW[((wl + wr) * invWScale + 0.5) | 0];
      l = c;
      c = r;
      rC = rR;
      gC = gR;
      bC = bR;
      wl = wr;
    }
  } else {
    for (let x = 1, idx = row + 1, oR = o0 + 6; x < endX; x++, idx++, oR += 3) {
      const nr = rawDepth[idx + 1] * invRange + linBias;
      const r = nr <= 0 ? 0 : nr >= 1 ? 1 : nr;
      const rR = curRgb[oR];
      const gR = curRgb[oR + 1];
      const bR = curRgb[oR + 2];
      dd = r - c;
      dd2 = dd * dd;
      let wr = 0;
      if (dd2 < edgeThreshSq) {
        const dr = rR - rC;
        const dg = gR - gC;
        const db = bR - bC;
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < maxRgbDistSq) {
          const k = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
          if (k < lutLen) wr = lut[k];
        }
      }
      ring[ringOff + x] = (c * 2 + l * wl + r * wr) * invW[((wl + wr) * invWScale + 0.5) | 0];
      l = c;
      c = r;
      rC = rR;
      gC = gR;
      bC = bR;
      wl = wr;
    }
  }
  ring[ringOff + endX] = c;
}

function initRowVertWeights(
  ring: Float32Array,
  curRgb: Uint8Array,
  rowW: Float32Array,
  off0: number,
  off1: number,
  width: number,
): void {
  const B = BILATERAL_SMOOTH_CONSTANTS;
  const edgeThreshSq = B.edgeDepthThresh * B.edgeDepthThresh;
  const invDepthVarScale = (1 / (B.depthSigma * B.depthSigma)) * EXP_NEG_LUT_SCALE;
  const invRgbVarScale = (1 / (B.rgbSigmaPerChannel * B.rgbSigmaPerChannel * 3)) * EXP_NEG_LUT_SCALE;
  const maxRgbDistSq = B.maxRgbDistSq;
  const lut = EXP_NEG_LUT;
  const lutLen = EXP_NEG_LUT_SIZE;
  const rowRgbStride = width * 3;
  for (let x = 0, o0 = 0, o1 = rowRgbStride; x < width; x++, o0 += 3, o1 += 3) {
    const dd = ring[off1 + x] - ring[off0 + x];
    const dd2 = dd * dd;
    let w = 0;
    if (dd2 < edgeThreshSq) {
      const dr = curRgb[o1] - curRgb[o0];
      const dg = curRgb[o1 + 1] - curRgb[o0 + 1];
      const db = curRgb[o1 + 2] - curRgb[o0 + 2];
      const d2 = dr * dr + dg * dg + db * db;
      if (d2 < maxRgbDistSq) {
        const k = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
        if (k < lutLen) w = lut[k];
      }
    }
    rowW[x] = w;
  }
}

function quantizeSmoothedToDepth16Bytes(smoothed: Float32Array, depth16: Uint8Array, count: number): void {
  for (let i = 0, b = 0; i < count; i++, b += 2) {
    const v = smoothed[i];
    const q16 = v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0;
    depth16[b] = q16 >> 8;
    depth16[b + 1] = q16 & 0xff;
  }
}

/** Quantizes one L1-hot row into `depthU8` and/or `depth16` without per-pixel branch checks. */
function quantizeSmoothedRow(
  smoothed: Float32Array,
  depthU8: Uint8Array,
  d16Words: Uint16Array | null,
  rowBase: number,
  width: number,
  skipDepthU8: boolean,
): void {
  const end = rowBase + width;
  if (d16Words) {
    if (skipDepthU8) {
      for (let i = rowBase; i < end; i++) {
        const v = smoothed[i];
        const q16 = v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0;
        d16Words[i] = (q16 >> 8) | ((q16 & 0xff) << 8);
      }
    } else {
      for (let i = rowBase; i < end; i++) {
        const v = smoothed[i];
        const q16 = v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0;
        const hi8 = q16 >> 8;
        depthU8[i] = hi8;
        d16Words[i] = hi8 | ((q16 & 0xff) << 8);
      }
    }
  } else if (!skipDepthU8) {
    for (let i = rowBase; i < end; i++) {
      const v = smoothed[i];
      const q16 = v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0;
      depthU8[i] = q16 >> 8;
    }
  }
}

function fusedStreamBilateralNoEmaQuantize(
  rawDepth: Float32Array,
  curRgb: Uint8Array,
  ring: Float32Array,
  rowW: Float32Array,
  smoothed: Float32Array,
  depthU8: Uint8Array,
  depth16: Uint8Array,
  width: number,
  height: number,
  lo: number,
  invRange: number,
  enhanceSubjects: boolean,
  skipDepthU8: boolean,
): void {
  const B = BILATERAL_SMOOTH_CONSTANTS;
  const edgeThreshSq = B.edgeDepthThresh * B.edgeDepthThresh;
  const invDepthVarScale = (1 / (B.depthSigma * B.depthSigma)) * EXP_NEG_LUT_SCALE;
  const invRgbVarScale = (1 / (B.rgbSigmaPerChannel * B.rgbSigmaPerChannel * 3)) * EXP_NEG_LUT_SCALE;
  const maxRgbDistSq = B.maxRgbDistSq;
  const lut = EXP_NEG_LUT;
  const lutLen = EXP_NEG_LUT_SIZE;
  const invW = INV_2_PLUS_W_LUT;
  const invWScale = INV_2_PLUS_W_LUT_SCALE;
  const rowRgbStride = width * 3;
  const d16Words =
    IS_LITTLE_ENDIAN && (depth16.byteOffset & 1) === 0
      ? new Uint16Array(depth16.buffer, depth16.byteOffset, depth16.byteLength >> 1)
      : null;

  let offU = 0;
  let offC = width;
  let offD = width * 2;
  shapeHoriRow(rawDepth, curRgb, ring, 0, offU, width, lo, invRange, enhanceSubjects);
  shapeHoriRow(rawDepth, curRgb, ring, width, offC, width, lo, invRange, enhanceSubjects);
  initRowVertWeights(ring, curRgb, rowW, offU, offC, width);
  smoothed.set(ring.subarray(offU, offU + width), 0);
  quantizeSmoothedRow(smoothed, depthU8, d16Words, 0, width, skipDepthU8);

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    shapeHoriRow(rawDepth, curRgb, ring, row + width, offD, width, lo, invRange, enhanceSubjects);
    let idx = row;
    let oC = row * 3;
    let oD = oC + rowRgbStride;
    for (let x = 0; x < width; x++, idx++, oC += 3, oD += 3) {
      const c = ring[offC + x];
      const u = ring[offU + x];
      const d = ring[offD + x];
      const wu = rowW[x];
      const dd = d - c;
      const dd2 = dd * dd;
      let wd = 0;
      if (dd2 < edgeThreshSq) {
        const dr = curRgb[oD] - curRgb[oC];
        const dg = curRgb[oD + 1] - curRgb[oC + 1];
        const db = curRgb[oD + 2] - curRgb[oC + 2];
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < maxRgbDistSq) {
          const k = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
          if (k < lutLen) wd = lut[k];
        }
      }
      rowW[x] = wd;
      smoothed[idx] = (c * 2 + u * wu + d * wd) * invW[((wu + wd) * invWScale + 0.5) | 0];
    }
    quantizeSmoothedRow(smoothed, depthU8, d16Words, row, width, skipDepthU8);
    const tmp = offU;
    offU = offC;
    offC = offD;
    offD = tmp;
  }
  const lastRow = (height - 1) * width;
  smoothed.set(ring.subarray(offC, offC + width), lastRow);
  quantizeSmoothedRow(smoothed, depthU8, d16Words, lastRow, width, skipDepthU8);
  if (!d16Words) {
    quantizeSmoothedToDepth16Bytes(smoothed, depth16, width * height);
  }
}

function evalEmaRow(
  ring: Float32Array,
  ringOff: number,
  curRgb: Uint8Array,
  prevSmoothed: Float32Array,
  activePrevRgb: Uint8Array,
  smoothed: Float32Array,
  rowBase: number,
  width: number,
  emaAlpha: number,
  staticAlpha: number,
  oneMinusStatic: number,
  mildAlpha: number,
  visualConfirmsSameShot: boolean,
): void {
  const E = PIXEL_EMA_CONSTANTS;
  for (let x = 0, idx = rowBase, o = rowBase * 3; x < width; x++, idx++, o += 3) {
    const shaped = ring[ringOff + x];
    const prevVal = prevSmoothed[idx];
    const pdr = curRgb[o] - activePrevRgb[o];
    const pdg = curRgb[o + 1] - activePrevRgb[o + 1];
    const pdb = curRgb[o + 2] - activePrevRgb[o + 2];
    smoothed[idx] =
      (pdr | pdg | pdb) === 0 && Math.abs(prevVal - shaped) <= E.deltaStaticMax
        ? staticAlpha * shaped + oneMinusStatic * prevVal
        : evalMotionAdaptiveRgbEma(
            shaped,
            prevVal,
            pdr,
            pdg,
            pdb,
            emaAlpha,
            staticAlpha,
            oneMinusStatic,
            mildAlpha,
            visualConfirmsSameShot,
          );
  }
}

function fusedStreamBilateralRgbEmaQuantize(
  rawDepth: Float32Array,
  curRgb: Uint8Array,
  prevSmoothed: Float32Array,
  activePrevRgb: Uint8Array,
  ring: Float32Array,
  rowW: Float32Array,
  smoothed: Float32Array,
  depthU8: Uint8Array,
  depth16: Uint8Array,
  width: number,
  height: number,
  lo: number,
  invRange: number,
  enhanceSubjects: boolean,
  emaAlpha: number,
  visualConfirmsSameShot: boolean,
  skipDepthU8: boolean,
): void {
  const B = BILATERAL_SMOOTH_CONSTANTS;
  const E = PIXEL_EMA_CONSTANTS;
  const edgeThreshSq = B.edgeDepthThresh * B.edgeDepthThresh;
  const invDepthVarScale = (1 / (B.depthSigma * B.depthSigma)) * EXP_NEG_LUT_SCALE;
  const invRgbVarScale = (1 / (B.rgbSigmaPerChannel * B.rgbSigmaPerChannel * 3)) * EXP_NEG_LUT_SCALE;
  const maxRgbDistSq = B.maxRgbDistSq;
  const lut = EXP_NEG_LUT;
  const lutLen = EXP_NEG_LUT_SIZE;
  const invW = INV_2_PLUS_W_LUT;
  const invWScale = INV_2_PLUS_W_LUT_SCALE;
  const staticAlpha = Math.max(E.staticAlphaMin, emaAlpha * E.staticAlphaScale);
  const oneMinusStatic = 1 - staticAlpha;
  const mildAlpha = Math.max(E.mildAlphaMin, emaAlpha * E.mildAlphaScale);
  const deltaStaticMax = E.deltaStaticMax;
  const lastRow = (height - 1) * width;
  const rowRgbStride = width * 3;
  const d16Words =
    IS_LITTLE_ENDIAN && (depth16.byteOffset & 1) === 0
      ? new Uint16Array(depth16.buffer, depth16.byteOffset, depth16.byteLength >> 1)
      : null;

  let offU = 0;
  let offC = width;
  let offD = width * 2;
  shapeHoriRow(rawDepth, curRgb, ring, 0, offU, width, lo, invRange, enhanceSubjects);
  shapeHoriRow(rawDepth, curRgb, ring, width, offC, width, lo, invRange, enhanceSubjects);
  initRowVertWeights(ring, curRgb, rowW, offU, offC, width);
  evalEmaRow(
    ring,
    offU,
    curRgb,
    prevSmoothed,
    activePrevRgb,
    smoothed,
    0,
    width,
    emaAlpha,
    staticAlpha,
    oneMinusStatic,
    mildAlpha,
    visualConfirmsSameShot,
  );
  quantizeSmoothedRow(smoothed, depthU8, d16Words, 0, width, skipDepthU8);

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    shapeHoriRow(rawDepth, curRgb, ring, row + width, offD, width, lo, invRange, enhanceSubjects);
    let idx = row;
    let oC = row * 3;
    let oD = oC + rowRgbStride;
    for (let x = 0; x < width; x++, idx++, oC += 3, oD += 3) {
      const c = ring[offC + x];
      const u = ring[offU + x];
      const d = ring[offD + x];
      const wu = rowW[x];
      const rC = curRgb[oC];
      const gC = curRgb[oC + 1];
      const bC = curRgb[oC + 2];
      const dd = d - c;
      const dd2 = dd * dd;
      let wd = 0;
      if (dd2 < edgeThreshSq) {
        const dr = curRgb[oD] - rC;
        const dg = curRgb[oD + 1] - gC;
        const db = curRgb[oD + 2] - bC;
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < maxRgbDistSq) {
          const k = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
          if (k < lutLen) wd = lut[k];
        }
      }
      rowW[x] = wd;
      const shaped = (c * 2 + u * wu + d * wd) * invW[((wu + wd) * invWScale + 0.5) | 0];
      const prevVal = prevSmoothed[idx];
      const pdr = rC - activePrevRgb[oC];
      const pdg = gC - activePrevRgb[oC + 1];
      const pdb = bC - activePrevRgb[oC + 2];
      smoothed[idx] =
        (pdr | pdg | pdb) === 0 && Math.abs(prevVal - shaped) <= deltaStaticMax
          ? staticAlpha * shaped + oneMinusStatic * prevVal
          : evalMotionAdaptiveRgbEma(
              shaped,
              prevVal,
              pdr,
              pdg,
              pdb,
              emaAlpha,
              staticAlpha,
              oneMinusStatic,
              mildAlpha,
              visualConfirmsSameShot,
            );
    }
    quantizeSmoothedRow(smoothed, depthU8, d16Words, row, width, skipDepthU8);
    const tmp = offU;
    offU = offC;
    offC = offD;
    offD = tmp;
  }

  evalEmaRow(
    ring,
    offC,
    curRgb,
    prevSmoothed,
    activePrevRgb,
    smoothed,
    lastRow,
    width,
    emaAlpha,
    staticAlpha,
    oneMinusStatic,
    mildAlpha,
    visualConfirmsSameShot,
  );
  quantizeSmoothedRow(smoothed, depthU8, d16Words, lastRow, width, skipDepthU8);
  if (!d16Words) {
    quantizeSmoothedToDepth16Bytes(smoothed, depth16, width * height);
  }
}

function fusedStreamBilateralPlainEmaQuantize(
  rawDepth: Float32Array,
  curRgb: Uint8Array,
  prevSmoothed: Float32Array,
  ring: Float32Array,
  rowW: Float32Array,
  smoothed: Float32Array,
  depthU8: Uint8Array,
  depth16: Uint8Array,
  width: number,
  height: number,
  lo: number,
  invRange: number,
  enhanceSubjects: boolean,
  emaAlpha: number,
  skipDepthU8: boolean,
): void {
  const B = BILATERAL_SMOOTH_CONSTANTS;
  const edgeThreshSq = B.edgeDepthThresh * B.edgeDepthThresh;
  const invDepthVarScale = (1 / (B.depthSigma * B.depthSigma)) * EXP_NEG_LUT_SCALE;
  const invRgbVarScale = (1 / (B.rgbSigmaPerChannel * B.rgbSigmaPerChannel * 3)) * EXP_NEG_LUT_SCALE;
  const maxRgbDistSq = B.maxRgbDistSq;
  const lut = EXP_NEG_LUT;
  const lutLen = EXP_NEG_LUT_SIZE;
  const invW = INV_2_PLUS_W_LUT;
  const invWScale = INV_2_PLUS_W_LUT_SCALE;
  const keep = 1 - emaAlpha;
  const lastRow = (height - 1) * width;
  const rowRgbStride = width * 3;
  const d16Words =
    IS_LITTLE_ENDIAN && (depth16.byteOffset & 1) === 0
      ? new Uint16Array(depth16.buffer, depth16.byteOffset, depth16.byteLength >> 1)
      : null;

  let offU = 0;
  let offC = width;
  let offD = width * 2;
  shapeHoriRow(rawDepth, curRgb, ring, 0, offU, width, lo, invRange, enhanceSubjects);
  shapeHoriRow(rawDepth, curRgb, ring, width, offC, width, lo, invRange, enhanceSubjects);
  initRowVertWeights(ring, curRgb, rowW, offU, offC, width);

  for (let x = 0; x < width; x++) {
    smoothed[x] = emaAlpha * ring[offU + x] + keep * prevSmoothed[x];
  }
  quantizeSmoothedRow(smoothed, depthU8, d16Words, 0, width, skipDepthU8);

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    shapeHoriRow(rawDepth, curRgb, ring, row + width, offD, width, lo, invRange, enhanceSubjects);
    let idx = row;
    let oC = row * 3;
    let oD = oC + rowRgbStride;
    for (let x = 0; x < width; x++, idx++, oC += 3, oD += 3) {
      const c = ring[offC + x];
      const u = ring[offU + x];
      const d = ring[offD + x];
      const wu = rowW[x];
      const dd = d - c;
      const dd2 = dd * dd;
      let wd = 0;
      if (dd2 < edgeThreshSq) {
        const dr = curRgb[oD] - curRgb[oC];
        const dg = curRgb[oD + 1] - curRgb[oC + 1];
        const db = curRgb[oD + 2] - curRgb[oC + 2];
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < maxRgbDistSq) {
          const k = (dd2 * invDepthVarScale + d2 * invRgbVarScale) | 0;
          if (k < lutLen) wd = lut[k];
        }
      }
      rowW[x] = wd;
      const shaped = (c * 2 + u * wu + d * wd) * invW[((wu + wd) * invWScale + 0.5) | 0];
      smoothed[idx] = emaAlpha * shaped + keep * prevSmoothed[idx];
    }
    quantizeSmoothedRow(smoothed, depthU8, d16Words, row, width, skipDepthU8);
    const tmp = offU;
    offU = offC;
    offC = offD;
    offD = tmp;
  }
  for (let x = 0, li = lastRow; x < width; x++, li++) {
    smoothed[li] = emaAlpha * ring[offC + x] + keep * prevSmoothed[li];
  }
  quantizeSmoothedRow(smoothed, depthU8, d16Words, lastRow, width, skipDepthU8);
  if (!d16Words) {
    quantizeSmoothedToDepth16Bytes(smoothed, depth16, width * height);
  }
}

export function normalizeDepthMap(
  rawDepth: Float32Array | number[],
  width: number,
  height: number,
  prevState?: TemporalDepthState | null,
  emaAlpha = 0.35,
  options?: DepthNormalizeOptions,
): {
  depthU8: Uint8Array;
  depth16: Uint8Array;
  sceneCut: boolean;
  nextState: TemporalDepthState;
} {
  const count = width * height;
  if (rawDepth.length < count) {
    throw new Error(`Expected ${count} depth samples, got ${rawDepth.length}`);
  }
  const rawF32 =
    rawDepth instanceof Float32Array
      ? rawDepth
      : (() => {
          if (rawDepthScratch.length < count) {
            rawDepthScratch = new Float32Array(count);
          }
          for (let i = 0; i < count; i++) rawDepthScratch[i] = rawDepth[i];
          return rawDepthScratch;
        })();

  const activeBounds = options?.activeBounds;
  const hasBars = Boolean(activeBounds?.hasBars);
  const actL = hasBars ? activeBounds!.left : 0;
  const actT = hasBars ? activeBounds!.top : 0;
  const actR = hasBars ? activeBounds!.right : width;
  const actB = hasBars ? activeBounds!.bottom : height;
  const actW = actR - actL;
  const actH = actB - actT;

  const Q = DEPTH_NORM_QUANTILES;
  // Sample strided values (inside activeBounds when letterboxed) into a reusable typed scratch buffer.
  let sampleCount = 0;
  if (hasBars && actW > 0 && actH > 0) {
    const activePixels = actW * actH;
    const step = Math.max(1, Math.round(Math.sqrt(activePixels / Q.sampleTarget)));
    const maxNeeded = Math.ceil(actW / step) * Math.ceil(actH / step);
    if (sampleScratch.length < maxNeeded) {
      sampleScratch = new Float32Array(maxNeeded);
    }
    for (let y = actT; y < actB; y += step) {
      const rowBase = y * width;
      for (let x = actL; x < actR; x += step) {
        const val = rawF32[rowBase + x];
        sampleScratch[sampleCount++] = Number.isFinite(val) ? val : 0;
      }
    }
  } else {
    const sampleStride = Math.max(1, (count / Q.sampleTarget) | 0);
    sampleCount = Math.ceil(count / sampleStride);
    if (sampleScratch.length < sampleCount) {
      sampleScratch = new Float32Array(sampleCount);
    }
    for (let i = 0, s = 0; i < count; i += sampleStride, s++) {
      const val = rawF32[i];
      sampleScratch[s] = Number.isFinite(val) ? val : 0;
    }
  }

  const sampleView = sampleScratch.subarray(0, sampleCount);
  const lastIdx = sampleCount - 1;
  const iLo = Math.min(lastIdx, (sampleCount * Q.loQuantile) | 0);
  const iP25 = Math.min(lastIdx, (sampleCount * Q.p25Quantile) | 0);
  const iMed = Math.min(lastIdx, (sampleCount * Q.medQuantile) | 0);
  const iP75 = Math.min(lastIdx, (sampleCount * Q.p75Quantile) | 0);
  const iP98 = Math.min(lastIdx, Math.max(0, Math.ceil(sampleCount * Q.p98Quantile) - 1));
  const iP93 = Math.min(iP98, Math.max(iP75, Math.ceil(sampleCount * Q.p93Quantile) - 1));
  const iP998 = Math.max(iP98, Math.max(0, lastIdx - Math.floor(sampleCount * Q.p998TailFrac)));
  const curLo = sampleCount > 0 ? quickselectFloat32(sampleView, 0, lastIdx, iLo) : 0;
  const curP25 = sampleCount > 0 ? quickselectFloat32(sampleView, iLo, lastIdx, iP25) : curLo;
  const curMed = sampleCount > 0 ? quickselectFloat32(sampleView, iP25, lastIdx, iMed) : curLo;
  const curP75 = sampleCount > 0 ? quickselectFloat32(sampleView, iMed, lastIdx, iP75) : curMed;
  // Tukey-fenced 99.8th percentile upper bound preserves face relief while capping 2%-tail spikes.
  const curP98 = sampleCount > 0 ? quickselectFloat32(sampleView, iP75, lastIdx, iP98) : curLo;
  const curP998 = sampleCount > 0 ? quickselectFloat32(sampleView, iP98, lastIdx, iP998) : curP98;
  const curP93 =
    sampleCount > 0 ? (iP93 >= iP98 ? curP98 : quickselectFloat32(sampleView, iP75, iP98 - 1, iP93)) : curP75;
  const curHi = Math.min(curP998, curP98 + Math.max(0, curP98 - curLo) * Q.tukeyUpperHeadroomFrac);
  const curRange = curHi - curLo;
  const curMedNorm =
    curRange > 1e-6 ? Math.max(Q.medNormMin, Math.min(Q.medNormMax, (curMed - curLo) * (1 / curRange))) : 0.5;
  const curIqrNorm =
    curRange > 1e-6
      ? Math.max(Q.iqrNormMin, Math.min(Q.iqrNormMax, (curP75 - curP25) * (1 / curRange)))
      : 0.5;
  const upperTailRatio = curP93 > curLo + 1e-6 ? (curP98 - curP93) / (curP93 - curLo) : 0;
  const tProp = Math.max(
    0,
    Math.min(1, (upperTailRatio - Q.propTailRatioLo) / (Q.propTailRatioHi - Q.propTailRatioLo)),
  );
  const subPlateau = curRange > 1e-6 ? (curP75 - curMed) / curRange : 0;
  const tSub = Math.max(
    0,
    Math.min(1, (subPlateau - Q.propSubjectPlateauLo) / (Q.propSubjectPlateauHi - Q.propSubjectPlateauLo)),
  );
  const curPropExcess = tProp * tProp * (3 - 2 * tProp) * (tSub * tSub * (3 - 2 * tSub));
  const curPropKnee =
    curRange > 1e-6
      ? Math.max(Q.propKneeMin, Math.min(Q.propKneeMax, (curP93 - curLo) * (1 / curRange)))
      : Q.propKneeMax;

  const smoothed =
    options?.outSmoothed && options.outSmoothed.length === count
      ? options.outSmoothed
      : new Float32Array(count);
  const skipDepthU8 = Boolean(options?.skipDepthU8);
  const depthU8 =
    options?.outDepthU8 && options.outDepthU8.length === count ? options.outDepthU8 : new Uint8Array(count);
  const depth16 =
    options?.outDepth16 && options.outDepth16.length === count * 2
      ? options.outDepth16
      : new Uint8Array(count * 2);
  let useEma = Boolean(
    prevState && prevState.width === width && prevState.height === height && emaAlpha > 0 && emaAlpha < 1,
  );
  let sceneCut = false;
  const enhanceSubjects = Boolean(options?.enhanceSubjects);
  const motionAdaptive = Boolean(options?.motionAdaptive);
  const spatialSmooth = Boolean(options?.spatialSmooth);
  const curRgb = options?.rgb && options.rgb.length === count * 3 ? options.rgb : undefined;
  const prevRgb =
    useEma && curRgb && prevState?.rgb && prevState.rgb.length === count * 3 ? prevState.rgb : undefined;
  const curLuma = options?.luma && options.luma.length === count ? options.luma : undefined;
  const prevLuma =
    useEma && !curRgb && curLuma && prevState?.luma && prevState.luma.length === count
      ? prevState.luma
      : undefined;

  let lo = curLo;
  let hi = curHi;
  let medNorm = curMedNorm;
  let iqrNorm = curIqrNorm;
  let propExcess = curPropExcess;
  let propKnee = curPropKnee;
  let rgbMeanDiff = 0;
  let visualConfirmsSameShot = false;
  let shapeLutReadyForCur = false;
  if (useEma && motionAdaptive && prevState) {
    const T = TEMPORAL_SCENE_CUT_CONSTANTS;
    const prevSmoothedCheck = prevState.smoothed;
    // Build the LUT once for scene-cut checking instead of 1024 Math.pow/Math.exp calls.
    const lutScale = SHAPE_LUT_SIZE - 1;
    if (enhanceSubjects) {
      ensureSubjectShapeLut(curMedNorm, curIqrNorm, curPropExcess, curPropKnee);
      shapeLutReadyForCur = true;
    }
    const diffStride = Math.max(1, (count / T.diffSampleTarget) | 0);
    const invCurRange = curRange > 1e-6 ? 1 / curRange : 0;
    let diffSum = 0;
    let diffN = 0;
    const lut0 = shapeLut[0];
    const lutEnd = shapeLut[lutScale];
    if (hasBars && actW > 0 && actH > 0) {
      const diffStep = Math.max(1, Math.round(Math.sqrt((actW * actH) / T.diffSampleTarget)));
      for (let y = actT; y < actB; y += diffStep) {
        const rowBase = y * width;
        for (let x = actL; x < actR; x += diffStep) {
          const i = rowBase + x;
          let curNorm = invCurRange > 0 ? (rawDepth[i] - curLo) * invCurRange : 0.5;
          if (curNorm < 0) curNorm = 0;
          else if (curNorm > 1) curNorm = 1;
          const curShaped = enhanceSubjects
            ? curNorm <= 0
              ? lut0
              : curNorm >= 1
                ? lutEnd
                : shapeLut[(curNorm * lutScale + 0.5) | 0]
            : curNorm;
          const d = curShaped - prevSmoothedCheck[i];
          diffSum += d < 0 ? -d : d;
          diffN++;
        }
      }
    } else {
      for (let i = 0; i < count; i += diffStride) {
        let curNorm = invCurRange > 0 ? (rawDepth[i] - curLo) * invCurRange : 0.5;
        if (curNorm < 0) curNorm = 0;
        else if (curNorm > 1) curNorm = 1;
        const curShaped = enhanceSubjects
          ? curNorm <= 0
            ? lut0
            : curNorm >= 1
              ? lutEnd
              : shapeLut[(curNorm * lutScale + 0.5) | 0]
          : curNorm;
        const d = curShaped - prevSmoothedCheck[i];
        diffSum += d < 0 ? -d : d;
        diffN++;
      }
    }
    const sceneDiff = diffN > 0 ? diffSum / diffN : 0;
    const rgbStats =
      prevRgb && curRgb ? computeRgbStatsInBounds(curRgb, prevRgb, width, height, activeBounds) : null;
    rgbMeanDiff = rgbStats ? rgbStats.meanDiff : 0;
    const lumaDiff = !rgbStats && prevLuma && curLuma ? computeLumaSceneDiff(curLuma, prevLuma) : 0;
    const visualDiff = rgbStats ? rgbStats.meanDiff : lumaDiff;
    const visualChangedFrac = rgbStats ? rgbStats.changedFrac : 0;
    // When full 3-channel RGB confirms >=75% of the active frame is the same static shot,
    // a fast person/occluder crossing must NOT trigger a violent 1-frame scene-cut slam
    // or disable affine background anchoring.
    visualConfirmsSameShot = Boolean(
      rgbStats &&
        rgbStats.meanDiff < T.sameShotMeanDiffMax &&
        rgbStats.changedFrac < T.sameShotChangedFracMax,
    );
    if (
      (!visualConfirmsSameShot && sceneDiff > T.depthOnlyCutSceneDiffMin) ||
      visualDiff > T.hardCutVisualDiffMin ||
      visualChangedFrac > T.hardCutChangedFracMin ||
      (!visualConfirmsSameShot &&
        visualDiff > T.combinedCutVisualDiffMin &&
        sceneDiff > T.combinedCutSceneDiffMin)
    ) {
      useEma = false;
      sceneCut = true;
    } else if (prevState.lo !== undefined && prevState.hi !== undefined) {
      // Variance-preserving RMA affine scale-shift alignment over unchanged-RGB background pixels:
      // prevents approaching/crossing foreground subjects from pumping stationary backgrounds.
      let rmaAnchored = false;
      const A = RMA_AFFINE_ALIGN_CONSTANTS;
      if (visualConfirmsSameShot && prevRgb && curRgb && curRange > 1e-6) {
        const maxChDiff = A.staticRgbChannelMaxDiff;
        const clipCeil = A.prevDepthClipCeiling;
        let nStatic = 0;
        let sumX = 0;
        let sumY = 0;
        let sumXX = 0;
        let sumYY = 0;
        let sumXY = 0;
        if (hasBars && actW > 0 && actH > 0) {
          const alignStep = Math.max(1, Math.round(Math.sqrt((actW * actH) / A.sampleTarget)));
          for (let y = actT; y < actB; y += alignStep) {
            const rowBase = y * width;
            for (let x = actL; x < actR; x += alignStep) {
              const i = rowBase + x;
              const o = i * 3;
              if (
                Math.abs(curRgb[o] - prevRgb[o]) < maxChDiff &&
                Math.abs(curRgb[o + 1] - prevRgb[o + 1]) < maxChDiff &&
                Math.abs(curRgb[o + 2] - prevRgb[o + 2]) < maxChDiff
              ) {
                const yPrev = prevSmoothedCheck[i];
                if (yPrev < clipCeil) {
                  const xCur = rawDepth[i];
                  sumX += xCur;
                  sumY += yPrev;
                  sumXX += xCur * xCur;
                  sumYY += yPrev * yPrev;
                  sumXY += xCur * yPrev;
                  nStatic++;
                }
              }
            }
          }
        } else {
          const alignStride = Math.max(1, (count / A.sampleTarget) | 0);
          for (let i = 0; i < count; i += alignStride) {
            const o = i * 3;
            const dr = Math.abs(curRgb[o] - prevRgb[o]);
            const dg = Math.abs(curRgb[o + 1] - prevRgb[o + 1]);
            const db = Math.abs(curRgb[o + 2] - prevRgb[o + 2]);
            if (dr < maxChDiff && dg < maxChDiff && db < maxChDiff) {
              const yPrev = prevSmoothedCheck[i];
              if (yPrev < clipCeil) {
                const xCur = rawDepth[i];
                sumX += xCur;
                sumY += yPrev;
                sumXX += xCur * xCur;
                sumYY += yPrev * yPrev;
                sumXY += xCur * yPrev;
                nStatic++;
              }
            }
          }
        }
        if (nStatic >= A.minStaticSamples) {
          const meanX = sumX / nStatic;
          const meanY = sumY / nStatic;
          const varX = sumXX / nStatic - meanX * meanX;
          const varY = sumYY / nStatic - meanY * meanY;
          const covXY = sumXY / nStatic - meanX * meanY;
          const r2 = varX > 1e-9 && varY > 1e-9 ? (covXY * covXY) / (varX * varY) : 0;
          if (
            varX > curRange * curRange * A.minVarXRangeFracSq &&
            varY > A.minVarY &&
            covXY > 0 &&
            r2 > A.minCorrR2
          ) {
            const s = Math.sqrt(varY / varX);
            const b = meanY - s * meanX;
            const alignedLo = -b / s;
            const alignedHi = (1 - b) / s;
            const alignedRange = alignedHi - alignedLo;
            if (
              Number.isFinite(alignedLo) &&
              Number.isFinite(alignedHi) &&
              alignedRange > curRange * A.alignedRangeMinMul &&
              alignedRange < curRange * A.alignedRangeMaxMul
            ) {
              lo = alignedLo * A.loAnchorWeight + curLo * (1 - A.loAnchorWeight);
              const clampedAlignedHi = Math.max(
                curLo + curRange * A.alignedHiMinRangeMul,
                Math.min(alignedHi, curLo + curRange * A.alignedHiMaxRangeMul),
              );
              const hiExpand = curHi > clampedAlignedHi ? A.hiExpandWhenApproaching : A.hiExpandDefault;
              hi = clampedAlignedHi * (1 - hiExpand) + curHi * hiExpand;
              if (hi <= lo + 1e-4) {
                lo = curLo;
                hi = curHi;
              } else {
                rmaAnchored = true;
              }
            }
          }
        }
      }
      if (!rmaAnchored) {
        const isDissolve = visualDiff > T.dissolveVisualDiffMin;
        const loAlpha = isDissolve
          ? T.dissolveBoundsAlpha
          : curLo < prevState.lo
            ? T.nonStaticLoDownAlpha
            : T.nonStaticLoUpAlpha;
        const hiAlpha = isDissolve
          ? T.dissolveBoundsAlpha
          : curHi > prevState.hi
            ? T.nonStaticHiUpAlpha
            : T.nonStaticHiDownAlpha;
        const nextLo = prevState.lo + (curLo - prevState.lo) * loAlpha;
        const nextHi = prevState.hi + (curHi - prevState.hi) * hiAlpha;
        if (nextHi > nextLo + 1e-4) {
          lo = nextLo;
          hi = nextHi;
        }
      }
      const shapeAlpha =
        !visualConfirmsSameShot && visualDiff > T.shapeAlphaDynamicVisualMin
          ? T.shapeAlphaDynamic
          : visualConfirmsSameShot || sceneDiff < T.shapeAlphaCalmSceneMax
            ? T.shapeAlphaCalm
            : T.shapeAlphaModerate;
      medNorm =
        prevState.medNorm !== undefined
          ? prevState.medNorm + (curMedNorm - prevState.medNorm) * shapeAlpha
          : curMedNorm;
      iqrNorm =
        prevState.iqrNorm !== undefined
          ? prevState.iqrNorm + (curIqrNorm - prevState.iqrNorm) * shapeAlpha
          : curIqrNorm;
      propExcess =
        prevState.propExcess !== undefined
          ? prevState.propExcess + (curPropExcess - prevState.propExcess) * shapeAlpha
          : curPropExcess;
      propKnee =
        prevState.propKnee !== undefined
          ? prevState.propKnee + (curPropKnee - prevState.propKnee) * shapeAlpha
          : curPropKnee;
    }
  }

  const range = hi - lo;
  const keep = 1 - emaAlpha;
  const prevSmoothed = useEma ? prevState!.smoothed : null;
  const activePrevRgb = useEma ? prevRgb : undefined;
  const activePrevLuma = useEma ? prevLuma : undefined;
  let alreadyQuantized = false;

  if (range <= 1e-6) {
    if (prevSmoothed) {
      const flatNew = emaAlpha * 0.5;
      for (let i = 0; i < count; i++) {
        smoothed[i] = flatNew + keep * prevSmoothed[i];
      }
    } else {
      smoothed.fill(0.5);
    }
  } else {
    const invRange = 1 / range;
    const lutScale = SHAPE_LUT_SIZE - 1;
    if (enhanceSubjects) {
      if (
        !shapeLutReadyForCur ||
        Math.abs(medNorm - curMedNorm) > 1e-4 ||
        Math.abs(iqrNorm - curIqrNorm) > 1e-4 ||
        Math.abs(propExcess - curPropExcess) > 1e-4 ||
        Math.abs(propKnee - curPropKnee) > 1e-4
      ) {
        ensureSubjectShapeLut(medNorm, iqrNorm, propExcess, propKnee);
      }
    }

    const pan =
      prevSmoothed &&
      motionAdaptive &&
      activePrevRgb &&
      curRgb &&
      rgbMeanDiff >= GLOBAL_PAN_ESTIMATE_CONSTANTS.staticSadSkipThresh
        ? estimateGlobalPanShift(curRgb, activePrevRgb, width, height)
        : { dx: 0, dy: 0 };
    const hasPan = pan.dx !== 0 || pan.dy !== 0;
    const canFuseSteady =
      spatialSmooth &&
      !hasBars &&
      !hasPan &&
      curRgb !== undefined &&
      width >= 3 &&
      height >= 3 &&
      (!prevSmoothed || !motionAdaptive || Boolean(activePrevRgb));

    if (canFuseSteady && curRgb) {
      const ringNeed = width * 3;
      if (smoothScratch.length < ringNeed) {
        smoothScratch = new Float32Array(ringNeed);
      }
      if (smoothRowWScratch.length < width) {
        smoothRowWScratch = new Float32Array(width);
      }
      if (!prevSmoothed) {
        fusedStreamBilateralNoEmaQuantize(
          rawF32,
          curRgb,
          smoothScratch,
          smoothRowWScratch,
          smoothed,
          depthU8,
          depth16,
          width,
          height,
          lo,
          invRange,
          enhanceSubjects,
          skipDepthU8,
        );
      } else if (motionAdaptive && activePrevRgb) {
        fusedStreamBilateralRgbEmaQuantize(
          rawF32,
          curRgb,
          prevSmoothed,
          activePrevRgb,
          smoothScratch,
          smoothRowWScratch,
          smoothed,
          depthU8,
          depth16,
          width,
          height,
          lo,
          invRange,
          enhanceSubjects,
          emaAlpha,
          visualConfirmsSameShot,
          skipDepthU8,
        );
      } else {
        fusedStreamBilateralPlainEmaQuantize(
          rawF32,
          curRgb,
          prevSmoothed,
          smoothScratch,
          smoothRowWScratch,
          smoothed,
          depthU8,
          depth16,
          width,
          height,
          lo,
          invRange,
          enhanceSubjects,
          emaAlpha,
          skipDepthU8,
        );
      }
      alreadyQuantized = true;
    } else {
      if (frameScratch.length < count) {
        frameScratch = new Float32Array(count);
      }
      const frameBuf = frameScratch.subarray(0, count);
      if (enhanceSubjects) {
        const lut0 = shapeLut[0];
        const lutEnd = shapeLut[lutScale];
        const scaleToLut = invRange * lutScale;
        const bias = -lo * scaleToLut + 0.5;
        for (let i = 0; i < count; i++) {
          const k = (rawDepth[i] * scaleToLut + bias) | 0;
          frameBuf[i] = k <= 0 ? lut0 : k >= lutScale ? lutEnd : shapeLut[k];
        }
      } else {
        const bias = -lo * invRange;
        for (let i = 0; i < count; i++) {
          const norm = rawDepth[i] * invRange + bias;
          frameBuf[i] = norm <= 0 ? 0 : norm >= 1 ? 1 : norm;
        }
      }

      if (hasBars && activeBounds) {
        clampActiveBorderInPlace(frameBuf, width, height, activeBounds);
      }

      if (spatialSmooth && width >= 3 && height >= 3) {
        smoothNormalizedDepthInPlace(frameBuf, width, height, curRgb);
      }

      if (prevSmoothed) {
        let prevSrc = prevSmoothed;
        if (hasPan && prevSmoothed === smoothed) {
          if (panPrevScratch.length < count) {
            panPrevScratch = new Float32Array(count);
          }
          panPrevScratch.set(prevSmoothed);
          prevSrc = panPrevScratch;
        }

        const E = PIXEL_EMA_CONSTANTS;
        const staticAlpha = Math.max(E.staticAlphaMin, emaAlpha * E.staticAlphaScale);
        const mildAlpha = Math.max(E.mildAlphaMin, emaAlpha * E.mildAlphaScale);
        const mildDeltaSpan = E.deltaMildMax - E.deltaStaticMax;
        const highDeltaSpan = E.deltaSnapMin - E.deltaHighStart;
        const rgbRampSpan = E.rgbSnapDelta - E.rgbMotionRampStart;
        const rgbSnapDelta = E.rgbSnapDelta;
        const wakeDropMin = E.wakeDropMin;
        const wakeRgbDeltaMin = E.wakeRgbDeltaMin;
        const largeDeltaMin = E.largeDeltaMin;
        const largeDeltaRgbMin = E.largeDeltaRgbMin;
        const deltaStaticMax = E.deltaStaticMax;
        const deltaMildMax = E.deltaMildMax;
        const deltaSnapMin = E.deltaSnapMin;
        const deltaHighStart = E.deltaHighStart;
        const deltaRampStart = E.deltaRampStart;
        const deltaRampSlope = E.deltaRampSlope;
        const deltaRampCap = E.deltaRampCap;
        const staticCameraRgbMax = E.staticCameraRgbMax;
        const staticCameraDropSnapMin = E.staticCameraDropSnapMin;
        const staticWakeDropFullSnapMin = E.staticWakeDropFullSnapMin;
        const staticWakeDropAlphaBase = E.staticWakeDropAlphaBase;
        const staticWakeDropAlphaSpan = E.staticWakeDropAlphaSpan;
        const staticWakeDropSpan = staticWakeDropFullSnapMin - staticCameraDropSnapMin;
        const rgbMotionRampStart = E.rgbMotionRampStart;
        const rgbMotionAlphaBase = E.rgbMotionAlphaBase;
        const rgbMotionAlphaSpan = E.rgbMotionAlphaSpan;
        const panStaticRgbMax = E.panStaticRgbMax;

        if (!hasPan && !motionAdaptive) {
          for (let i = 0; i < count; i++) {
            smoothed[i] = emaAlpha * frameBuf[i] + keep * prevSrc[i];
          }
        } else if (!hasPan && activePrevRgb && curRgb) {
          for (let i = 0, o = 0; i < count; i++, o += 3) {
            const shaped = frameBuf[i];
            const prevVal = prevSrc[i];
            const dr = curRgb[o] - activePrevRgb[o];
            const dg = curRgb[o + 1] - activePrevRgb[o + 1];
            const db = curRgb[o + 2] - activePrevRgb[o + 2];
            const adr = dr < 0 ? -dr : dr;
            const adg = dg < 0 ? -dg : dg;
            const adb = db < 0 ? -db : db;
            const rgbDelta = adr > adg ? (adr > adb ? adr : adb) : adg > adb ? adg : adb;
            const depthDrop = prevVal - shaped;
            const delta = depthDrop >= 0 ? depthDrop : -depthDrop;
            let blended: number;
            if (
              rgbDelta >= rgbSnapDelta ||
              (depthDrop >= wakeDropMin && rgbDelta >= wakeRgbDeltaMin) ||
              depthDrop >= staticWakeDropFullSnapMin ||
              (delta >= largeDeltaMin && rgbDelta >= largeDeltaRgbMin)
            ) {
              blended = shaped;
            } else {
              let alpha: number;
              if (delta <= deltaStaticMax) {
                alpha = staticAlpha;
              } else if (delta <= deltaMildMax) {
                alpha = staticAlpha + ((delta - deltaStaticMax) / mildDeltaSpan) * (mildAlpha - staticAlpha);
              } else if (delta >= deltaSnapMin) {
                alpha = 1.0;
              } else if (delta >= deltaHighStart) {
                const base = Math.min(deltaRampCap, emaAlpha + (delta - deltaRampStart) * deltaRampSlope);
                alpha = base + ((delta - deltaHighStart) / highDeltaSpan) * (1.0 - base);
              } else {
                alpha = Math.min(deltaRampCap, emaAlpha + (delta - deltaRampStart) * deltaRampSlope);
              }
              if (
                visualConfirmsSameShot &&
                rgbDelta <= staticCameraRgbMax &&
                depthDrop < staticCameraDropSnapMin &&
                alpha > mildAlpha
              ) {
                alpha = mildAlpha;
              } else if (rgbDelta >= rgbMotionRampStart) {
                const motionAlpha =
                  rgbMotionAlphaBase + ((rgbDelta - rgbMotionRampStart) / rgbRampSpan) * rgbMotionAlphaSpan;
                if (motionAlpha > alpha) alpha = motionAlpha;
              }
              if (depthDrop >= staticCameraDropSnapMin) {
                const dropAlpha =
                  staticWakeDropAlphaBase +
                  ((depthDrop - staticCameraDropSnapMin) / staticWakeDropSpan) * staticWakeDropAlphaSpan;
                if (dropAlpha > alpha) alpha = dropAlpha;
              }
              blended = alpha * shaped + (1 - alpha) * prevVal;
            }
            smoothed[i] = blended;
          }
        } else {
          for (let i = 0; i < count; i++) {
            const shaped = frameBuf[i];
            let prevIdx = i;
            let outOfPanBounds = false;
            if (hasPan) {
              const x = i % width;
              const y = (i / width) | 0;
              const px = x - pan.dx;
              const py = y - pan.dy;
              if (px < 0 || px >= width || py < 0 || py >= height) {
                outOfPanBounds = true;
              } else {
                prevIdx = py * width + px;
              }
            }
            const prevVal = prevSrc[prevIdx];
            let alpha = outOfPanBounds ? 1.0 : emaAlpha;
            if (motionAdaptive && !outOfPanBounds) {
              const depthDrop = prevVal - shaped;
              const delta = depthDrop >= 0 ? depthDrop : -depthDrop;
              if (delta <= deltaStaticMax) {
                alpha = staticAlpha;
              } else if (delta <= deltaMildMax) {
                alpha = staticAlpha + ((delta - deltaStaticMax) / mildDeltaSpan) * (mildAlpha - staticAlpha);
              } else if (delta >= deltaSnapMin) {
                alpha = 1.0;
              } else if (delta >= deltaHighStart) {
                const base = Math.min(deltaRampCap, emaAlpha + (delta - deltaRampStart) * deltaRampSlope);
                alpha = base + ((delta - deltaHighStart) / highDeltaSpan) * (1.0 - base);
              } else {
                alpha = Math.min(deltaRampCap, emaAlpha + (delta - deltaRampStart) * deltaRampSlope);
              }
              if (activePrevRgb && curRgb) {
                const o = i * 3;
                const op = prevIdx * 3;
                const adr = Math.abs(curRgb[o] - activePrevRgb[op]);
                const adg = Math.abs(curRgb[o + 1] - activePrevRgb[op + 1]);
                const adb = Math.abs(curRgb[o + 2] - activePrevRgb[op + 2]);
                const rgbDelta = adr > adg ? (adr > adb ? adr : adb) : adg > adb ? adg : adb;
                if (
                  rgbDelta >= rgbSnapDelta ||
                  (depthDrop >= wakeDropMin && rgbDelta >= wakeRgbDeltaMin) ||
                  (delta >= largeDeltaMin && rgbDelta >= largeDeltaRgbMin)
                ) {
                  alpha = 1.0;
                } else if (rgbDelta >= rgbMotionRampStart) {
                  const motionAlpha =
                    rgbMotionAlphaBase + ((rgbDelta - rgbMotionRampStart) / rgbRampSpan) * rgbMotionAlphaSpan;
                  if (motionAlpha > alpha) alpha = motionAlpha;
                } else if (rgbDelta <= panStaticRgbMax && delta <= deltaStaticMax) {
                  alpha = staticAlpha;
                }
              } else if (activePrevLuma && curLuma) {
                const lumaDelta = Math.abs(curLuma[i] - activePrevLuma[prevIdx]);
                if (lumaDelta >= rgbSnapDelta) {
                  alpha = 1.0;
                } else if (lumaDelta >= rgbMotionRampStart) {
                  const motionAlpha =
                    rgbMotionAlphaBase +
                    ((lumaDelta - rgbMotionRampStart) / rgbRampSpan) * rgbMotionAlphaSpan;
                  if (motionAlpha > alpha) alpha = motionAlpha;
                } else if (lumaDelta <= panStaticRgbMax && delta <= deltaStaticMax) {
                  alpha = staticAlpha;
                }
              }
            }
            smoothed[i] = alpha * shaped + (1 - alpha) * prevVal;
          }
        }
      } else {
        smoothed.set(frameBuf);
      }
    }
  }

  let subtitleDepth: number | undefined;
  let subtitleBox: SubtitleBox | undefined;
  if (curRgb) {
    const subRes = stabilizeSubtitleDepthWithBox(
      smoothed,
      width,
      height,
      curRgb,
      activeBounds,
      useEma ? prevState?.subtitleDepth : undefined,
    );
    subtitleDepth = subRes.depth;
    subtitleBox = subRes.box;
  }
  if (hasBars && activeBounds) {
    clampActiveBorderInPlace(smoothed, width, height, activeBounds);
  }
  if (!alreadyQuantized) {
    for (let i = 0, b = 0; i < count; i++, b += 2) {
      const v = smoothed[i];
      const q16 = v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0;
      const hi8 = q16 >> 8;
      if (!skipDepthU8) depthU8[i] = hi8;
      depth16[b] = hi8;
      depth16[b + 1] = q16 & 0xff;
    }
  } else if (subtitleBox) {
    for (let y = subtitleBox.y0; y <= subtitleBox.y1; y++) {
      const row = y * width;
      for (let x = subtitleBox.x0; x <= subtitleBox.x1; x++) {
        const i = row + x;
        const v = smoothed[i];
        const q16 = v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0;
        const hi8 = q16 >> 8;
        const b = i << 1;
        if (!skipDepthU8) depthU8[i] = hi8;
        depth16[b] = hi8;
        depth16[b + 1] = q16 & 0xff;
      }
    }
  }

  let nextLuma: Uint8Array | undefined;
  if (curLuma) {
    if (options?.outLuma && options.outLuma.length === curLuma.length) {
      if (options.outLuma !== curLuma) {
        options.outLuma.set(curLuma);
      }
      nextLuma = options.outLuma;
    } else {
      nextLuma = new Uint8Array(curLuma);
    }
  }
  let nextRgb: Uint8Array | undefined;
  if (curRgb) {
    if (options?.outRgb && options.outRgb.length === curRgb.length) {
      if (options.outRgb !== curRgb) {
        options.outRgb.set(curRgb);
      }
      nextRgb = options.outRgb;
    } else {
      nextRgb = new Uint8Array(curRgb);
    }
  }

  return {
    depthU8,
    depth16,
    sceneCut,
    nextState: {
      width,
      height,
      smoothed,
      lo,
      hi,
      medNorm,
      iqrNorm,
      propExcess,
      propKnee,
      floorZ: options?.floorZ ?? prevState?.floorZ,
      subtitleDepth,
      luma: nextLuma,
      rgb: nextRgb,
    },
  };
}

export function uint8ToBase64(bytes: Uint8Array): string {
  const len = bytes.length;
  if (len === 0) {
    return '';
  }
  if (typeof btoa === 'function') {
    const chunkSize = BASE64_CODING_CONSTANTS.btoaChunkBytes;
    if (len <= chunkSize) {
      return btoa(String.fromCharCode.apply(null, bytes as unknown as number[]));
    }
    const parts: string[] = [];
    for (let i = 0; i < len; i += chunkSize) {
      const end = i + chunkSize < len ? i + chunkSize : len;
      parts.push(String.fromCharCode.apply(null, bytes.subarray(i, end) as unknown as number[]));
    }
    return btoa(parts.join(''));
  }
  const chunks: string[] = [];
  const fullEnd = len - (len % 3);
  let acc = '';
  for (let i = 0; i < fullEnd; i += 3) {
    const n = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    acc += BASE64_PAIR[n >>> 12] + BASE64_PAIR[n & 0xfff];
    if (acc.length >= 16384) {
      chunks.push(acc);
      acc = '';
    }
  }
  const rem = len - fullEnd;
  if (rem === 1) {
    const n = bytes[fullEnd];
    acc += `${BASE64_PAIR[n << 4]}==`;
  } else if (rem === 2) {
    const n = (bytes[fullEnd] << 8) | bytes[fullEnd + 1];
    acc += `${BASE64_PAIR[n >>> 6] + BASE64_ALPHABET[(n << 2) & 0x3f]}=`;
  }
  if (chunks.length === 0) {
    return acc;
  }
  if (acc) {
    chunks.push(acc);
  }
  return chunks.join('');
}

export function base64ToUint8(base64: string, scratch?: Uint8Array): Uint8Array {
  const len = base64.length;
  if (len === 0) {
    return new Uint8Array(0);
  }
  if (typeof atob === 'function') {
    const bin = atob(base64);
    const n = bin.length;
    const out =
      scratch && scratch.length >= n
        ? scratch.length === n
          ? scratch
          : scratch.subarray(0, n)
        : new Uint8Array(n);
    const n4 = n & ~3;
    let i = 0;
    for (; i < n4; i += 4) {
      out[i] = bin.charCodeAt(i);
      out[i + 1] = bin.charCodeAt(i + 1);
      out[i + 2] = bin.charCodeAt(i + 2);
      out[i + 3] = bin.charCodeAt(i + 3);
    }
    for (; i < n; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }
  let pad = 0;
  if (base64.charCodeAt(len - 1) === 61) pad++;
  if (len > 1 && base64.charCodeAt(len - 2) === 61) pad++;
  const outLen = ((len * 3) >> 2) - pad;
  const out =
    scratch && scratch.length >= outLen
      ? scratch.length === outLen
        ? scratch
        : scratch.subarray(0, outLen)
      : new Uint8Array(outLen);

  let outIdx = 0;
  const mainEnd = pad > 0 ? len - 4 : len;
  for (let i = 0; i < mainEnd; i += 4) {
    const c0 = BASE64_DEC[base64.charCodeAt(i)];
    const c1 = BASE64_DEC[base64.charCodeAt(i + 1)];
    const c2 = BASE64_DEC[base64.charCodeAt(i + 2)];
    const c3 = BASE64_DEC[base64.charCodeAt(i + 3)];
    const n = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    out[outIdx++] = (n >>> 16) & 0xff;
    out[outIdx++] = (n >>> 8) & 0xff;
    out[outIdx++] = n & 0xff;
  }

  if (pad > 0) {
    const c0 = BASE64_DEC[base64.charCodeAt(mainEnd)];
    const c1 = BASE64_DEC[base64.charCodeAt(mainEnd + 1)];
    const c2 = pad === 1 ? BASE64_DEC[base64.charCodeAt(mainEnd + 2)] : 0;
    const n = (c0 << 18) | (c1 << 12) | (c2 << 6);
    out[outIdx++] = (n >>> 16) & 0xff;
    if (pad === 1) {
      out[outIdx++] = (n >>> 8) & 0xff;
    }
  }
  return out;
}

/**
 * Fast bilinear RGB (`width * height * 3`) resize used by the zero-JPEG live video depth
 * pipeline when Offscreen adaptive resolution differs from the captured raw frame size.
 */
export function resizeRgbU8(
  srcRgb: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  out?: Uint8Array,
): Uint8Array {
  const needed = dstW * dstH * 3;
  const dst = out && out.length === needed ? out : new Uint8Array(needed);
  if (srcW === dstW && srcH === dstH) {
    dst.set(srcRgb.subarray(0, needed));
    return dst;
  }
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  const maxX = srcW - 1;
  const maxY = srcH - 1;
  if (resizeX0Scratch.length < dstW) {
    resizeX0Scratch = new Int32Array(dstW);
    resizeX1Scratch = new Int32Array(dstW);
    resizeWxScratch = new Float32Array(dstW);
  }
  for (let x = 0; x < dstW; x++) {
    const fx = (x + 0.5) * scaleX - 0.5;
    const x0 = fx <= 0 ? 0 : fx >= maxX ? maxX : fx | 0;
    const x1 = x0 < maxX ? x0 + 1 : maxX;
    resizeX0Scratch[x] = x0 * 3;
    resizeX1Scratch[x] = x1 * 3;
    resizeWxScratch[x] = fx <= 0 ? 0 : fx >= maxX ? 0 : fx - x0;
  }
  for (let y = 0; y < dstH; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = fy <= 0 ? 0 : fy >= maxY ? maxY : fy | 0;
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const wy = fy <= 0 ? 0 : fy >= maxY ? 0 : fy - y0;
    const iwy = 1 - wy;
    const row0 = y0 * srcW * 3;
    const row1 = y1 * srcW * 3;
    let d = y * dstW * 3;
    for (let x = 0; x < dstW; x++, d += 3) {
      const x0b = resizeX0Scratch[x];
      const x1b = resizeX1Scratch[x];
      const wx = resizeWxScratch[x];
      const iwx = 1 - wx;
      const o00 = row0 + x0b;
      const o10 = row0 + x1b;
      const o01 = row1 + x0b;
      const o11 = row1 + x1b;
      const t0 = srcRgb[o00] * iwx + srcRgb[o10] * wx;
      const b0 = srcRgb[o01] * iwx + srcRgb[o11] * wx;
      dst[d] = (t0 * iwy + b0 * wy + 0.5) | 0;
      const t1 = srcRgb[o00 + 1] * iwx + srcRgb[o10 + 1] * wx;
      const b1 = srcRgb[o01 + 1] * iwx + srcRgb[o11 + 1] * wx;
      dst[d + 1] = (t1 * iwy + b1 * wy + 0.5) | 0;
      const t2 = srcRgb[o00 + 2] * iwx + srcRgb[o10 + 2] * wx;
      const b2 = srcRgb[o01 + 2] * iwx + srcRgb[o11 + 2] * wx;
      dst[d + 2] = (t2 * iwy + b2 * wy + 0.5) | 0;
    }
  }
  return dst;
}

/** Expands compact 3-channel RGB bytes into an opaque 4-channel `Uint8ClampedArray` RGBA buffer. */
export function rgbU8ToRgbaClamped(
  rgb: Uint8Array,
  width: number,
  height: number,
  out?: Uint8ClampedArray,
): Uint8ClampedArray {
  const count = width * height;
  const dst = out && out.length === count * 4 ? out : new Uint8ClampedArray(count * 4);
  for (let i = 0, s = 0, d = 0; i < count; i++, s += 3, d += 4) {
    dst[d] = rgb[s];
    dst[d + 1] = rgb[s + 1];
    dst[d + 2] = rgb[s + 2];
    dst[d + 3] = 255;
  }
  return dst;
}
