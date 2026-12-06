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

/**
 * Converts positive linear ray depth `z` (smaller = closer, larger = farther, as predicted
 * by Depth Anything V3) into physically proportional optical disparity `1 / max(z, floorZ)`
 * (larger = closer, smaller = farther) for stereo projection.
 * Uses a robust 1st-percentile positive depth floor (`0.25 * p01`, min `1e-3`) so rare
 * near-zero outlier pixels cannot explode `1/z` and squash the rest of the scene.
 */
export function convertLinearDepthToDisparity(
  rawDepth: Float32Array | number[],
  count = rawDepth.length,
  out?: Float32Array,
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
  const fallbackZ = floorZ * 40;
  for (let i = 0; i < count; i++) {
    const v = rawDepth[i];
    const safeZ = Number.isFinite(v) && v > 0 ? Math.max(floorZ, v) : fallbackZ;
    dst[i] = 1 / safeZ;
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
): { depthU8: Uint8Array; nextState: TemporalDepthState } {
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
  const curMed = sampleView[(sampleCount * 0.5) | 0] ?? curLo;
  const curHi = sampleView[Math.max(0, Math.ceil(sampleCount * 0.98) - 1)] ?? curLo;
  const curRange = curHi - curLo;
  const curMedNorm =
    curRange > 1e-6 ? Math.max(0.2, Math.min(0.8, (curMed - curLo) * (1 / curRange))) : 0.5;

  const smoothed = new Float32Array(count);
  const depthU8 = new Uint8Array(count);
  let useEma = Boolean(
    prevState &&
      prevState.width === width &&
      prevState.height === height &&
      emaAlpha > 0 &&
      emaAlpha < 1,
  );
  const enhanceSubjects = Boolean(options?.enhanceSubjects);
  const motionAdaptive = Boolean(options?.motionAdaptive);
  const spatialSmooth = Boolean(options?.spatialSmooth);

  const shapeValue = (norm: number, activeMedNorm: number): number => {
    if (!enhanceSubjects) {
      return norm;
    }
    // Expand foreground human/portrait relief smoothly while keeping noise amplified less.
    const gammaExpanded = norm ** 0.86;
    const t = (norm - activeMedNorm) * 3.4;
    const sigmoid = 1 / (1 + Math.exp(-t));
    const blended = 0.68 * gammaExpanded + 0.32 * sigmoid;
    return blended < 0 ? 0 : Math.min(blended, 1);
  };

  let lo = curLo;
  let hi = curHi;
  let medNorm = curMedNorm;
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
      const curShaped = shapeValue(curNorm, curMedNorm);
      diffSum += Math.abs(curShaped - prevSmoothedCheck[i]);
      diffN++;
    }
    const sceneDiff = diffN > 0 ? diffSum / diffN : 0;
    if (sceneDiff > 0.26) {
      useEma = false;
    } else if (prevState.lo !== undefined && prevState.hi !== undefined) {
      const boundsAlpha = 0.14;
      const candLo = prevState.lo + (curLo - prevState.lo) * boundsAlpha;
      const candHi = prevState.hi + (curHi - prevState.hi) * boundsAlpha;
      if (candHi - candLo > 1e-6) {
        lo = candLo;
        hi = candHi;
        medNorm =
          prevState.medNorm !== undefined
            ? prevState.medNorm + (curMedNorm - prevState.medNorm) * boundsAlpha
            : curMedNorm;
      }
    }
  }

  const range = hi - lo;
  const keep = 1 - emaAlpha;
  const prevSmoothed = useEma ? prevState!.smoothed : null;

  if (range <= 1e-6) {
    if (prevSmoothed) {
      const flatNew = emaAlpha * 0.5;
      for (let i = 0; i < count; i++) {
        const v = flatNew + keep * prevSmoothed[i];
        smoothed[i] = v;
        depthU8[i] = (v <= 0 ? 0 : v >= 1 ? 255 : v * 255 + 0.5) | 0;
      }
    } else {
      smoothed.fill(0.5);
      depthU8.fill(128);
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
      frameBuf[i] = shapeValue(norm, medNorm);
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
          } else {
            alpha = Math.min(0.62, emaAlpha + (delta - 0.035) * 1.4);
          }
        }
        const blended = alpha * shaped + (1 - alpha) * prevSmoothed[i];
        smoothed[i] = blended;
        depthU8[i] = (blended <= 0 ? 0 : blended >= 1 ? 255 : blended * 255 + 0.5) | 0;
      }
    } else {
      for (let i = 0; i < count; i++) {
        const shaped = frameBuf[i];
        smoothed[i] = shaped;
        depthU8[i] = (shaped <= 0 ? 0 : shaped >= 1 ? 255 : shaped * 255 + 0.5) | 0;
      }
    }
  }

  return {
    depthU8,
    nextState: { width, height, smoothed, lo, hi, medNorm },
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
