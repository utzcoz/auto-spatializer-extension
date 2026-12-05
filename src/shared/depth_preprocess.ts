const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
const IMAGENET_STD = [0.229, 0.224, 0.225] as const;
const PATCH_MULTIPLE = 14;

export interface TemporalDepthState {
  width: number;
  height: number;
  smoothed: Float32Array;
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
): Float32Array {
  const pixelCount = width * height;
  if (rgba.length < pixelCount * 4) {
    throw new Error(
      `Expected at least ${pixelCount * 4} RGBA bytes, got ${rgba.length}`,
    );
  }
  const out = new Float32Array(3 * pixelCount);
  const inv255 = 1 / 255;

  for (let i = 0; i < pixelCount; i++) {
    const base = i * 4;
    out[i] = (rgba[base] * inv255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    out[pixelCount + i] =
      (rgba[base + 1] * inv255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    out[2 * pixelCount + i] =
      (rgba[base + 2] * inv255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return out;
}

export function normalizeDepthMap(
  rawDepth: Float32Array | number[],
  width: number,
  height: number,
  prevState?: TemporalDepthState | null,
  emaAlpha = 0.35,
): { depthU8: Uint8Array; nextState: TemporalDepthState } {
  const count = width * height;
  if (rawDepth.length < count) {
    throw new Error(`Expected ${count} depth samples, got ${rawDepth.length}`);
  }

  // Copy & sanitize finite values, sample for fast quantile range.
  const work = new Float32Array(count);
  const sampleStride = Math.max(1, Math.floor(count / 4096));
  const samples: number[] = [];

  for (let i = 0; i < count; i++) {
    const val = Number.isFinite(rawDepth[i]) ? rawDepth[i] : 0;
    work[i] = val;
    if (i % sampleStride === 0) {
      samples.push(val);
    }
  }

  samples.sort((a, b) => a - b);
  const lo = samples[Math.floor(samples.length * 0.02)] ?? 0;
  const hi = samples[Math.ceil(samples.length * 0.98) - 1] ?? lo;
  const range = hi - lo;

  const normalized = new Float32Array(count);
  if (range <= 1e-6) {
    normalized.fill(0.5);
  } else {
    const invRange = 1 / range;
    for (let i = 0; i < count; i++) {
      const clamped = Math.min(1, Math.max(0, (work[i] - lo) * invRange));
      normalized[i] = clamped;
    }
  }

  let blended = normalized;
  if (
    prevState &&
    prevState.width === width &&
    prevState.height === height &&
    emaAlpha > 0 &&
    emaAlpha < 1
  ) {
    blended = new Float32Array(count);
    const keep = 1 - emaAlpha;
    for (let i = 0; i < count; i++) {
      blended[i] = emaAlpha * normalized[i] + keep * prevState.smoothed[i];
    }
  }

  const depthU8 = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    depthU8[i] = Math.round(Math.min(1, Math.max(0, blended[i])) * 255);
  }

  return {
    depthU8,
    nextState: { width, height, smoothed: blended },
  };
}

export function uint8ToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function base64ToUint8(base64: string): Uint8Array {
  const binary = atob(base64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}
