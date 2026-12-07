const WINDOW_MULTIPLE = 8;

/**
 * Pads dimensions up to the next multiple of `multiple` (default 8 for Swin2SR attention windows).
 */
export function padDimensionsToMultiple(
  width: number,
  height: number,
  multiple = WINDOW_MULTIPLE,
): { paddedWidth: number; paddedHeight: number } {
  const safeW = Math.max(1, Math.round(width));
  const safeH = Math.max(1, Math.round(height));
  const m = Math.max(1, Math.round(multiple));
  return {
    paddedWidth: Math.ceil(safeW / m) * m,
    paddedHeight: Math.ceil(safeH / m) * m,
  };
}

/**
 * Computes bounded super-resolution input dimensions preserving source aspect ratio.
 */
export function computeSrInputDimensions(
  srcWidth: number,
  srcHeight: number,
  maxDim: number,
): { width: number; height: number } {
  const safeW = Math.max(1, Math.round(srcWidth));
  const safeH = Math.max(1, Math.round(srcHeight));
  const clampedMax = Math.max(8, Math.round(maxDim));
  const longest = Math.max(safeW, safeH);
  if (longest <= clampedMax) {
    return { width: safeW, height: safeH };
  }
  const scale = clampedMax / longest;
  return {
    width: Math.max(8, Math.round(safeW * scale)),
    height: Math.max(8, Math.round(safeH * scale)),
  };
}

/**
 * Converts RGBA pixels (`width x height`) to edge-replicated `[0, 1]` NCHW RGB tensor
 * (`[1, 3, paddedHeight, paddedWidth]`).
 */
export function rgbaToSwin2SrNchw(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  paddedWidth: number,
  paddedHeight: number,
  outBuffer?: Float32Array,
): Float32Array {
  const srcCount = width * height;
  if (rgba.length < srcCount * 4) {
    throw new Error(`Expected ${srcCount * 4} RGBA bytes, got ${rgba.length}`);
  }
  const padPixels = paddedWidth * paddedHeight;
  const needed = 3 * padPixels;
  const out =
    outBuffer && outBuffer.length >= needed
      ? outBuffer.length === needed
        ? outBuffer
        : outBuffer.subarray(0, needed)
      : new Float32Array(needed);

  const gBase = padPixels;
  const bBase = padPixels * 2;
  const inv255 = 1 / 255;

  for (let y = 0; y < paddedHeight; y++) {
    const sy = y < height ? y : height - 1;
    const dstRow = y * paddedWidth;
    const srcRow = sy * width;
    for (let x = 0; x < paddedWidth; x++) {
      const sx = x < width ? x : width - 1;
      const srcIdx = (srcRow + sx) * 4;
      const dstIdx = dstRow + x;
      out[dstIdx] = rgba[srcIdx] * inv255;
      out[gBase + dstIdx] = rgba[srcIdx + 1] * inv255;
      out[bBase + dstIdx] = rgba[srcIdx + 2] * inv255;
    }
  }
  return out;
}

/**
 * Crops `2x` padded Swin2SR `[1, 3, paddedOutH, paddedOutW]` NCHW output back to
 * `targetOutW x targetOutH` RGBA.
 */
export function swin2SrNchwToRgba(
  nchw: Float32Array | number[],
  paddedOutW: number,
  paddedOutH: number,
  targetOutW: number,
  targetOutH: number,
): Uint8ClampedArray {
  const padPixels = paddedOutW * paddedOutH;
  if (nchw.length < padPixels * 3) {
    throw new Error(`Expected ${padPixels * 3} NCHW samples, got ${nchw.length}`);
  }
  const safeOutW = Math.min(targetOutW, paddedOutW);
  const safeOutH = Math.min(targetOutH, paddedOutH);
  const rgba = new Uint8ClampedArray(safeOutW * safeOutH * 4);
  const gBase = padPixels;
  const bBase = padPixels * 2;

  for (let y = 0; y < safeOutH; y++) {
    const srcRow = y * paddedOutW;
    const dstRow = y * safeOutW;
    for (let x = 0; x < safeOutW; x++) {
      const s = srcRow + x;
      const d = (dstRow + x) * 4;
      const r = nchw[s];
      const g = nchw[gBase + s];
      const b = nchw[bBase + s];
      rgba[d] = (r <= 0 ? 0 : r >= 1 ? 255 : r * 255 + 0.5) | 0;
      rgba[d + 1] = (g <= 0 ? 0 : g >= 1 ? 255 : g * 255 + 0.5) | 0;
      rgba[d + 2] = (b <= 0 ? 0 : b >= 1 ? 255 : b * 255 + 0.5) | 0;
      rgba[d + 3] = 255;
    }
  }
  return rgba;
}

export interface SrTileRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Splits a source image into overlapping tiles so neural SR models can upscale
 * high-resolution frames/images without hitting GPU memory caps or visible seams.
 */
export function planSrTiles(width: number, height: number, tileSize = 256, overlap = 16): SrTileRect[] {
  const safeW = Math.max(1, Math.round(width));
  const safeH = Math.max(1, Math.round(height));
  const safeTile = Math.max(32, Math.round(tileSize));
  const safeOverlap = Math.max(0, Math.min(Math.floor(safeTile / 3), Math.round(overlap)));

  if (safeW <= safeTile && safeH <= safeTile) {
    return [{ x: 0, y: 0, width: safeW, height: safeH }];
  }

  const buildStarts = (total: number): number[] => {
    if (total <= safeTile) {
      return [0];
    }
    const step = Math.max(16, safeTile - safeOverlap);
    const starts: number[] = [];
    for (let pos = 0; pos < total; pos += step) {
      const clamped = Math.min(pos, total - safeTile);
      if (starts.length === 0 || starts[starts.length - 1] !== clamped) {
        starts.push(clamped);
      }
      if (clamped + safeTile >= total) {
        break;
      }
    }
    return starts;
  };

  const xs = buildStarts(safeW);
  const ys = buildStarts(safeH);
  const tiles: SrTileRect[] = [];
  for (const y of ys) {
    const h = Math.min(safeTile, safeH - y);
    for (const x of xs) {
      const w = Math.min(safeTile, safeW - x);
      tiles.push({ x, y, width: w, height: h });
    }
  }
  return tiles;
}

/**
 * Extracts a rectangular RGBA sub-tile from a full source RGBA buffer.
 */
export function extractSrTileRgba(
  srcRgba: Uint8ClampedArray | Uint8Array,
  srcW: number,
  srcH: number,
  tile: SrTileRect,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(tile.width * tile.height * 4);
  for (let ty = 0; ty < tile.height; ty++) {
    const sy = Math.min(srcH - 1, tile.y + ty);
    const srcStart = (sy * srcW + tile.x) * 4;
    const dstStart = ty * tile.width * 4;
    out.set(srcRgba.subarray(srcStart, srcStart + tile.width * 4), dstStart);
  }
  return out;
}

/**
 * Blends an upscaled RGBA tile into floating-point RGB + weight accumulators with
 * feathered cosine/linear ramps along interior overlap edges so tile seams vanish.
 */
export function blendSrTileIntoAccumulator(
  accRgb: Float32Array,
  accWeight: Float32Array,
  fullOutW: number,
  fullOutH: number,
  tileOutRgba: Uint8ClampedArray | Uint8Array,
  tileOutW: number,
  tileOutH: number,
  outX: number,
  outY: number,
  outOverlap: number,
): void {
  const feather = Math.max(1, outOverlap);
  const hasLeftEdge = outX > 0;
  const hasRightEdge = outX + tileOutW < fullOutW;
  const hasTopEdge = outY > 0;
  const hasBottomEdge = outY + tileOutH < fullOutH;

  for (let ty = 0; ty < tileOutH; ty++) {
    const dy = outY + ty;
    if (dy < 0 || dy >= fullOutH) continue;
    let wy = 1;
    if (hasTopEdge && ty < feather) {
      wy = Math.min(wy, (ty + 0.5) / feather);
    }
    if (hasBottomEdge && ty >= tileOutH - feather) {
      wy = Math.min(wy, (tileOutH - ty - 0.5) / feather);
    }
    wy = Math.max(0.02, wy);
    const dstRow = dy * fullOutW;
    const srcRow = ty * tileOutW;
    for (let tx = 0; tx < tileOutW; tx++) {
      const dx = outX + tx;
      if (dx < 0 || dx >= fullOutW) continue;
      let wx = 1;
      if (hasLeftEdge && tx < feather) {
        wx = Math.min(wx, (tx + 0.5) / feather);
      }
      if (hasRightEdge && tx >= tileOutW - feather) {
        wx = Math.min(wx, (tileOutW - tx - 0.5) / feather);
      }
      const w = Math.max(0.02, wx) * wy;
      const srcIdx = (srcRow + tx) * 4;
      const pixIdx = dstRow + dx;
      const rgbIdx = pixIdx * 3;
      accRgb[rgbIdx] += tileOutRgba[srcIdx] * w;
      accRgb[rgbIdx + 1] += tileOutRgba[srcIdx + 1] * w;
      accRgb[rgbIdx + 2] += tileOutRgba[srcIdx + 2] * w;
      accWeight[pixIdx] += w;
    }
  }
}

/**
 * Normalizes feathered RGB + weight accumulators into final opaque RGBA output bytes.
 */
export function finalizeSrAccumulatorToRgba(
  accRgb: Float32Array,
  accWeight: Float32Array,
  outW: number,
  outH: number,
): Uint8ClampedArray {
  const count = outW * outH;
  const rgba = new Uint8ClampedArray(count * 4);
  for (let i = 0; i < count; i++) {
    const invW = accWeight[i] > 0 ? 1 / accWeight[i] : 0;
    const rgbIdx = i * 3;
    const dstIdx = i * 4;
    const r = accRgb[rgbIdx] * invW;
    const g = accRgb[rgbIdx + 1] * invW;
    const b = accRgb[rgbIdx + 2] * invW;
    rgba[dstIdx] = (r <= 0 ? 0 : r >= 255 ? 255 : r + 0.5) | 0;
    rgba[dstIdx + 1] = (g <= 0 ? 0 : g >= 255 ? 255 : g + 0.5) | 0;
    rgba[dstIdx + 2] = (b <= 0 ? 0 : b >= 255 ? 255 : b + 0.5) | 0;
    rgba[dstIdx + 3] = 255;
  }
  return rgba;
}

export interface OptimalSrExecutionPlan {
  maxInputDim: number;
  tileSize: number;
  overlap: number;
  maxOutputW: number;
  maxOutputH: number;
}

/**
 * Selects optimal neural SR input resolution, tile size, and output cap for the active
 * execution backend (`webgpu` vs `wasm`):
 * - On WebGPU: preserves native 480p (854x480) on 2x models (`maxInputDim = 960`) and
 *   uses larger `256/384` tiles to cut tile count by ~2.5x vs 192px tiling.
 * - On WASM CPU: caps input dimensions (`256` for 4x, `384` for 2x) with `192/256` tiles
 *   so heavy transformers never freeze the offscreen worker for minutes.
 * - Caps IPC output cleanly at 1080p (`1920x1080`) to cut MV3 transfer bytes by ~44%.
 */
export function computeOptimalSrPlan(
  scale: 2 | 4,
  backend: 'webgpu' | 'wasm',
  requestedMaxDim?: number,
): OptimalSrExecutionPlan {
  const backendMax = backend === 'webgpu' ? (scale === 4 ? 640 : 960) : scale === 4 ? 256 : 384;
  const maxInputDim =
    requestedMaxDim && requestedMaxDim > 0 ? Math.min(backendMax, Math.round(requestedMaxDim)) : backendMax;
  const tileSize = backend === 'webgpu' ? (scale === 4 ? 256 : 384) : scale === 4 ? 192 : 256;
  return {
    maxInputDim,
    tileSize,
    overlap: 16,
    maxOutputW: 1920,
    maxOutputH: 1080,
  };
}

/**
 * Tames extreme GAN overshoot ringing (e.g. Real-ESRGAN halos) by clamping each upscaled
 * pixel softly against the local 3x3 source neighborhood `[min - margin, max + margin]`,
 * preserving crisp recovered edge detail while preventing white/black ringing spikes.
 */
export function applySoftAntiRingingClamp(
  outRgba: Uint8ClampedArray,
  outW: number,
  outH: number,
  srcRgba: Uint8ClampedArray | Uint8Array,
  srcW: number,
  srcH: number,
  marginU8 = 20,
): Uint8ClampedArray {
  if (outW <= 0 || outH <= 0 || srcW <= 0 || srcH <= 0) {
    return outRgba;
  }
  const scaleX = srcW / outW;
  const scaleY = srcH / outH;
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(srcH - 1, Math.max(0, Math.floor((y + 0.5) * scaleY)));
    const y0 = Math.max(0, sy - 1);
    const y1 = Math.min(srcH - 1, sy + 1);
    for (let x = 0; x < outW; x++) {
      const sx = Math.min(srcW - 1, Math.max(0, Math.floor((x + 0.5) * scaleX)));
      const x0 = Math.max(0, sx - 1);
      const x1 = Math.min(srcW - 1, sx + 1);
      let minR = 255;
      let maxR = 0;
      let minG = 255;
      let maxG = 0;
      let minB = 255;
      let maxB = 0;
      for (let ny = y0; ny <= y1; ny++) {
        const row = ny * srcW;
        for (let nx = x0; nx <= x1; nx++) {
          const si = (row + nx) * 4;
          const r = srcRgba[si];
          const g = srcRgba[si + 1];
          const b = srcRgba[si + 2];
          if (r < minR) minR = r;
          if (r > maxR) maxR = r;
          if (g < minG) minG = g;
          if (g > maxG) maxG = g;
          if (b < minB) minB = b;
          if (b > maxB) maxB = b;
        }
      }
      const di = (y * outW + x) * 4;
      const loR = Math.max(0, minR - marginU8);
      const hiR = Math.min(255, maxR + marginU8);
      const loG = Math.max(0, minG - marginU8);
      const hiG = Math.min(255, maxG + marginU8);
      const loB = Math.max(0, minB - marginU8);
      const hiB = Math.min(255, maxB + marginU8);
      const r = outRgba[di];
      const g = outRgba[di + 1];
      const b = outRgba[di + 2];
      outRgba[di] = Math.max(loR, Math.min(hiR, r));
      outRgba[di + 1] = Math.max(loG, Math.min(hiG, g));
      outRgba[di + 2] = Math.max(loB, Math.min(hiB, b));
    }
  }
  return outRgba;
}
