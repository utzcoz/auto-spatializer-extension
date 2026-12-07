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

let sampleScratch = new Float32Array(4096);
let smoothScratch = new Float32Array(0);
let frameScratch = new Float32Array(0);
let sharpenScratch = new Uint8ClampedArray(0);
let disparityScratch = new Float32Array(0);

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
  for (let i = 0, s = 0, d = 0; i < count; i++, s += 4, d += 3) {
    dst[d] = rgba[s];
    dst[d + 1] = rgba[s + 1];
    dst[d + 2] = rgba[s + 2];
  }
  return dst;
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
  const stride = Math.max(1, (pixelCount / 1024) | 0);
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
    if (maxCh > 28) {
      changed++;
    }
    n++;
  }
  return {
    meanDiff: n > 0 ? sum / (n * 255) : 0,
    changedFrac: n > 0 ? changed / n : 0,
  };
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

  // Estimate robust positive 1st-percentile floor so near-zero artifacts never blow up 1/z.
  const stride = Math.max(1, (count / 2048) | 0);
  let posN = 0;
  if (sampleScratch.length < Math.ceil(count / stride)) {
    sampleScratch = new Float32Array(Math.ceil(count / stride));
  }
  for (let i = 0; i < count; i += stride) {
    const v = rawDepth[i];
    if (Number.isFinite(v) && v > 1e-4) {
      sampleScratch[posN++] = v;
    }
  }
  let floorZ = 1e-3;
  if (posN > 0) {
    const view = sampleScratch.subarray(0, posN);
    view.sort();
    const p01 = view[(posN * 0.01) | 0] ?? view[0];
    floorZ = Math.max(1e-3, p01 * 0.25);
  }
  if (
    floorState &&
    !floorState.skipDamping &&
    floorState.prevFloorZ !== undefined &&
    floorState.prevFloorZ > 0
  ) {
    // Asymmetric damping: resist sudden downward spikes (a hand briefly entering a corner)
    // more strongly (0.12) while recovering smoothly back to steady state (0.22).
    const alpha = floorZ < floorState.prevFloorZ ? 0.12 : 0.22;
    floorZ = floorState.prevFloorZ + (floorZ - floorState.prevFloorZ) * alpha;
  }
  if (floorState) {
    floorState.outFloorZ = floorZ;
  }
  const fallbackZ = floorZ * 40;
  for (let i = 0; i < count; i++) {
    const v = rawDepth[i];
    const safeZ = Number.isFinite(v) && v > 0 ? Math.max(floorZ, v) : fallbackZ;
    dst[i] = 1 / safeZ;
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
  if (sharpenScratch.length < needed) {
    sharpenScratch = new Uint8ClampedArray(needed);
  }
  sharpenScratch.set(rgba.subarray(0, needed));
  const rowStride = width * 4;
  const k = Math.min(0.45, strength);

  for (let y = 1; y < height - 1; y++) {
    const row = y * rowStride;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x * 4;
      const iL = i - 4;
      const iR = i + 4;
      const iU = i - rowStride;
      const iD = i + rowStride;
      for (let c = 0; c < 3; c++) {
        const vC = sharpenScratch[i + c];
        const vL = sharpenScratch[iL + c];
        const vR = sharpenScratch[iR + c];
        const vU = sharpenScratch[iU + c];
        const vD = sharpenScratch[iD + c];
        const avg = (vL + vR + vU + vD) * 0.25;
        const sharp = vC + (vC - avg) * k;
        const lo = Math.min(vC, vL, vR, vU, vD);
        const hi = Math.max(vC, vL, vR, vU, vD);
        rgba[i + c] = sharp <= lo ? lo : sharp >= hi ? hi : (sharp + 0.5) | 0;
      }
    }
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
  floorZ?: number;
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

  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;
  for (let i = 0, base = 0; i < pixelCount; i++, base += 4) {
    out[i] = LUT_R[rgba[base]];
    out[gOffset + i] = LUT_G[rgba[base + 1]];
    out[bOffset + i] = LUT_B[rgba[base + 2]];
  }
  return out;
}

export interface DepthNormalizeOptions {
  enhanceSubjects?: boolean;
  motionAdaptive?: boolean;
  spatialSmooth?: boolean;
  /** Optional current-frame luma (`0..255`, length = width*height) for legacy luma-guided EMA. */
  luma?: Uint8Array;
  /** Optional current-frame packed RGB (`0..255`, length = 3*width*height) for hue-aware zero-ghost EMA. */
  rgb?: Uint8Array;
  /** Optional stabilized V3 linear depth floorZ to persist in nextState. */
  floorZ?: number;
}

/**
 * Separable 3-tap edge-preserving spatial smoothing removes 14x14 ViT patch ripples
 * on smooth walls/skin while keeping sharp foreground/person silhouettes intact.
 */
function smoothNormalizedDepthInPlace(buf: Float32Array, width: number, height: number): void {
  const count = width * height;
  if (width < 3 || height < 3 || count === 0) {
    return;
  }
  if (smoothScratch.length < count) {
    smoothScratch = new Float32Array(count);
  }
  const edgeThresh = 0.08;

  // Horizontal pass: buf -> smoothScratch
  for (let y = 0; y < height; y++) {
    const row = y * width;
    smoothScratch[row] = buf[row];
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      const c = buf[idx];
      const l = buf[idx - 1];
      const r = buf[idx + 1];
      const wl = Math.abs(l - c) < edgeThresh ? 1 : 0;
      const wr = Math.abs(r - c) < edgeThresh ? 1 : 0;
      smoothScratch[idx] = (c * 2 + l * wl + r * wr) / (2 + wl + wr);
    }
    smoothScratch[row + width - 1] = buf[row + width - 1];
  }

  // Vertical pass: smoothScratch -> buf
  for (let x = 0; x < width; x++) {
    buf[x] = smoothScratch[x];
    buf[(height - 1) * width + x] = smoothScratch[(height - 1) * width + x];
  }
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const c = smoothScratch[idx];
      const u = smoothScratch[idx - width];
      const d = smoothScratch[idx + width];
      const wu = Math.abs(u - c) < edgeThresh ? 1 : 0;
      const wd = Math.abs(d - c) < edgeThresh ? 1 : 0;
      buf[idx] = (c * 2 + u * wu + d * wd) / (2 + wu + wd);
    }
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

  // Sample strided values into a reusable typed scratch buffer for fast native sort.
  const sampleStride = Math.max(1, (count / 4096) | 0);
  const sampleCount = Math.ceil(count / sampleStride);
  if (sampleScratch.length < sampleCount) {
    sampleScratch = new Float32Array(sampleCount);
  }
  for (let i = 0, s = 0; i < count; i += sampleStride, s++) {
    const val = rawDepth[i];
    sampleScratch[s] = Number.isFinite(val) ? val : 0;
  }

  const sampleView = sampleScratch.subarray(0, sampleCount);
  sampleView.sort();
  const curLo = sampleView[(sampleCount * 0.02) | 0] ?? 0;
  const curP25 = sampleView[(sampleCount * 0.25) | 0] ?? curLo;
  const curMed = sampleView[(sampleCount * 0.5) | 0] ?? curLo;
  const curP75 = sampleView[(sampleCount * 0.75) | 0] ?? curMed;
  const curHi = sampleView[Math.max(0, Math.ceil(sampleCount * 0.98) - 1)] ?? curLo;
  const curRange = curHi - curLo;
  const curMedNorm = curRange > 1e-6 ? Math.max(0.2, Math.min(0.8, (curMed - curLo) * (1 / curRange))) : 0.5;
  const curIqrNorm = curRange > 1e-6 ? Math.max(0.1, Math.min(0.9, (curP75 - curP25) * (1 / curRange))) : 0.5;

  const smoothed = new Float32Array(count);
  const depthU8 = new Uint8Array(count);
  const depth16 = new Uint8Array(count * 2);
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

  // Histogram-adaptive subject shaping:
  // - Wide bimodal IQR (iqrNorm >= 0.60, e.g. close-up portrait vs far wall): soften
  //   sigmoid contrast (0.20 mix, 2.7 slope, 0.90 gamma) to preserve rich round face/nose
  //   curvature and keep disocclusion cliffs narrow and effortless to fuse.
  // - Narrow continuous IQR (iqrNorm <= 0.36, e.g. landscapes/architecture/360° scenes):
  //   boost mid-ground S-curve separation (0.40 mix, 4.0 slope, 0.82 gamma) for deeper
  //   architectural & midground relief without compressing highlights.
  const shapeValue = (norm: number, activeMedNorm: number, activeIqrNorm: number): number => {
    if (!enhanceSubjects) {
      return norm;
    }
    const bimodalT = Math.max(0, Math.min(1, (activeIqrNorm - 0.36) / (0.62 - 0.36)));
    const gamma = 0.82 + bimodalT * 0.08;
    const slope = 4.0 - bimodalT * 1.3;
    const sigmoidMix = 0.4 - bimodalT * 0.2;
    const gammaExpanded = norm ** gamma;
    const t = (norm - activeMedNorm) * slope;
    const sigmoid = 1 / (1 + Math.exp(-t));
    const blended = (1 - sigmoidMix) * gammaExpanded + sigmoidMix * sigmoid;
    return blended < 0 ? 0 : Math.min(blended, 1);
  };

  let lo = curLo;
  let hi = curHi;
  let medNorm = curMedNorm;
  let iqrNorm = curIqrNorm;
  if (useEma && motionAdaptive && prevState) {
    const prevSmoothedCheck = prevState.smoothed;
    const diffStride = Math.max(1, (count / 1024) | 0);
    const invCurRange = curRange > 1e-6 ? 1 / curRange : 0;
    let diffSum = 0;
    let diffN = 0;
    for (let i = 0; i < count; i += diffStride) {
      const raw = rawDepth[i];
      const finite = Number.isFinite(raw) ? raw : 0;
      let curNorm = invCurRange > 0 ? (finite - curLo) * invCurRange : 0.5;
      if (curNorm < 0) curNorm = 0;
      else if (curNorm > 1) curNorm = 1;
      // Compare in the same shaped space as prevState.smoothed so normal subject shaping
      // never adds a false ~0.08–0.11 bias that randomly triggers scene-cut EMA resets.
      const curShaped = shapeValue(curNorm, curMedNorm, curIqrNorm);
      diffSum += Math.abs(curShaped - prevSmoothedCheck[i]);
      diffN++;
    }
    const sceneDiff = diffN > 0 ? diffSum / diffN : 0;
    const rgbStats = prevRgb && curRgb ? computeRgbSceneStats(curRgb, prevRgb) : null;
    const lumaDiff = !rgbStats && prevLuma && curLuma ? computeLumaSceneDiff(curLuma, prevLuma) : 0;
    const visualDiff = rgbStats ? rgbStats.meanDiff : lumaDiff;
    const visualChangedFrac = rgbStats ? rgbStats.changedFrac : 0;
    if (
      sceneDiff > 0.22 ||
      visualDiff > 0.14 ||
      visualChangedFrac > 0.32 ||
      (visualDiff > 0.085 && sceneDiff > 0.11)
    ) {
      useEma = false;
      sceneCut = true;
    } else if (prevState.lo !== undefined && prevState.hi !== undefined) {
      const boundsAlpha = visualDiff > 0.045 ? 0.42 : 0.16;
      const candLo = prevState.lo + (curLo - prevState.lo) * boundsAlpha;
      const candHi = prevState.hi + (curHi - prevState.hi) * boundsAlpha;
      if (candHi - candLo > 1e-6) {
        lo = candLo;
        hi = candHi;
        medNorm =
          prevState.medNorm !== undefined
            ? prevState.medNorm + (curMedNorm - prevState.medNorm) * boundsAlpha
            : curMedNorm;
        iqrNorm =
          prevState.iqrNorm !== undefined
            ? prevState.iqrNorm + (curIqrNorm - prevState.iqrNorm) * boundsAlpha
            : curIqrNorm;
      }
    }
  }

  const range = hi - lo;
  const keep = 1 - emaAlpha;
  const prevSmoothed = useEma ? prevState!.smoothed : null;
  const activePrevRgb = useEma ? prevRgb : undefined;
  const activePrevLuma = useEma ? prevLuma : undefined;

  if (range <= 1e-6) {
    if (prevSmoothed) {
      const flatNew = emaAlpha * 0.5;
      for (let i = 0; i < count; i++) {
        const v = flatNew + keep * prevSmoothed[i];
        smoothed[i] = v;
        const q16 = v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0;
        depthU8[i] = q16 >> 8;
        depth16[i * 2] = q16 >> 8;
        depth16[i * 2 + 1] = q16 & 0xff;
      }
    } else {
      smoothed.fill(0.5);
      depthU8.fill(128);
      for (let i = 0; i < count; i++) {
        depth16[i * 2] = 128;
        depth16[i * 2 + 1] = 0;
      }
    }
  } else {
    const invRange = 1 / range;

    if (frameScratch.length < count) {
      frameScratch = new Float32Array(count);
    }
    const frameBuf = frameScratch.subarray(0, count);
    for (let i = 0; i < count; i++) {
      const raw = rawDepth[i];
      const finite = Number.isFinite(raw) ? raw : 0;
      let norm = (finite - lo) * invRange;
      if (norm < 0) norm = 0;
      else if (norm > 1) norm = 1;
      frameBuf[i] = shapeValue(norm, medNorm, iqrNorm);
    }

    if (spatialSmooth && width >= 3 && height >= 3) {
      smoothNormalizedDepthInPlace(frameBuf, width, height);
    }

    if (prevSmoothed) {
      for (let i = 0; i < count; i++) {
        const shaped = frameBuf[i];
        let alpha = emaAlpha;
        if (motionAdaptive) {
          const delta = Math.abs(shaped - prevSmoothed[i]);
          if (delta <= 0.035) {
            alpha = Math.max(0.1, emaAlpha * 0.45);
          } else if (delta >= 0.22) {
            // Large depth discontinuity = moving foreground silhouette departure/arrival:
            // snap straight to 1.0 so old person outlines never linger even over matching colors.
            alpha = 1.0;
          } else if (delta >= 0.14) {
            const t = (delta - 0.14) / (0.22 - 0.14);
            const base = Math.min(0.62, emaAlpha + (delta - 0.035) * 1.4);
            alpha = base + t * (1.0 - base);
          } else {
            alpha = Math.min(0.62, emaAlpha + (delta - 0.035) * 1.4);
          }
          // Hue-aware RGB motion override: immediately snap moving/changed pixels up to 1.0
          // (zero residual previous-frame depth ghosting) while keeping truly static pixels calm.
          if (activePrevRgb && curRgb) {
            const o = i * 3;
            const dr = Math.abs(curRgb[o] - activePrevRgb[o]);
            const dg = Math.abs(curRgb[o + 1] - activePrevRgb[o + 1]);
            const db = Math.abs(curRgb[o + 2] - activePrevRgb[o + 2]);
            const rgbDelta = Math.max(dr, dg, db);
            if (rgbDelta >= 16) {
              alpha = 1.0;
            } else if (rgbDelta >= 8) {
              const motionT = (rgbDelta - 8) / 8;
              alpha = Math.max(alpha, 0.65 + motionT * 0.35);
            } else if (rgbDelta <= 5 && delta <= 0.03) {
              alpha = Math.max(0.1, emaAlpha * 0.45);
            }
          } else if (activePrevLuma && curLuma) {
            const lumaDelta = Math.abs(curLuma[i] - activePrevLuma[i]);
            if (lumaDelta >= 16) {
              alpha = 1.0;
            } else if (lumaDelta >= 8) {
              const motionT = (lumaDelta - 8) / 8;
              alpha = Math.max(alpha, 0.65 + motionT * 0.35);
            } else if (lumaDelta <= 5 && delta <= 0.03) {
              alpha = Math.max(0.1, emaAlpha * 0.45);
            }
          }
        }
        const blended = alpha * shaped + (1 - alpha) * prevSmoothed[i];
        smoothed[i] = blended;
        const q16 = blended <= 0 ? 0 : blended >= 1 ? 65535 : (blended * 65535 + 0.5) | 0;
        depthU8[i] = q16 >> 8;
        depth16[i * 2] = q16 >> 8;
        depth16[i * 2 + 1] = q16 & 0xff;
      }
    } else {
      for (let i = 0; i < count; i++) {
        const shaped = frameBuf[i];
        smoothed[i] = shaped;
        const q16 = shaped <= 0 ? 0 : shaped >= 1 ? 65535 : (shaped * 65535 + 0.5) | 0;
        depthU8[i] = q16 >> 8;
        depth16[i * 2] = q16 >> 8;
        depth16[i * 2 + 1] = q16 & 0xff;
      }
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
      floorZ: options?.floorZ ?? prevState?.floorZ,
      luma: curLuma ? new Uint8Array(curLuma) : undefined,
      rgb: curRgb ? new Uint8Array(curRgb) : undefined,
    },
  };
}

export function uint8ToBase64(bytes: Uint8Array): string {
  const len = bytes.length;
  if (len === 0) {
    return '';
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

export function base64ToUint8(base64: string): Uint8Array {
  const len = base64.length;
  if (len === 0) {
    return new Uint8Array(0);
  }
  let pad = 0;
  if (base64.charCodeAt(len - 1) === 61) pad++;
  if (len > 1 && base64.charCodeAt(len - 2) === 61) pad++;
  const outLen = ((len * 3) >> 2) - pad;
  const out = new Uint8Array(outLen);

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
  for (let y = 0; y < dstH; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = fy <= 0 ? 0 : fy >= maxY ? maxY : fy | 0;
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const wy = fy <= 0 ? 0 : fy >= maxY ? 0 : fy - y0;
    const iwy = 1 - wy;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const dstRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = fx <= 0 ? 0 : fx >= maxX ? maxX : fx | 0;
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const wx = fx <= 0 ? 0 : fx >= maxX ? 0 : fx - x0;
      const iwx = 1 - wx;
      const o00 = (row0 + x0) * 3;
      const o10 = (row0 + x1) * 3;
      const o01 = (row1 + x0) * 3;
      const o11 = (row1 + x1) * 3;
      const d = (dstRow + x) * 3;
      for (let c = 0; c < 3; c++) {
        const top = srcRgb[o00 + c] * iwx + srcRgb[o10 + c] * wx;
        const bot = srcRgb[o01 + c] * iwx + srcRgb[o11 + c] * wx;
        dst[d + c] = (top * iwy + bot * wy + 0.5) | 0;
      }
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
