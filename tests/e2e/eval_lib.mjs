/**
 * Shared live-WebGL2 evaluation helpers (PNG codec, rendered screen detection, SBS stereo
 * statistics, 2D stereo correspondence, silhouette aliasing, super-resolution metrics, CDP).
 */
import fs from 'node:fs';
import zlib from 'node:zlib';
export function findChromeBinary() {
  for (const candidate of [
    process.env.CHROME_PATH,
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ]) {
    if (candidate && fs.existsSync(candidate)) return candidate;
  }
  throw new Error('No Chrome/Chromium binary found (set CHROME_PATH)');
}

export function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function mean(arr) {
  if (!arr.length) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

export function percentile(arr, p) {
  if (!arr.length) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * p)));
  return sorted[idx];
}

export function decodePngRgba(pngBuffer) {
  let offset = 8;
  let width = 0;
  let height = 0;
  let colorType = 6;
  const idat = [];
  while (offset < pngBuffer.length) {
    const len = pngBuffer.readUInt32BE(offset);
    const type = pngBuffer.toString('ascii', offset + 4, offset + 8);
    const data = pngBuffer.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      colorType = data[9];
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const bpp = colorType === 6 ? 4 : 3;
  const stride = width * bpp;
  const unpacked = new Uint8Array(width * height * bpp);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const srcRow = y * (stride + 1) + 1;
    const dstRow = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? unpacked[dstRow + x - bpp] : 0;
      const b = y > 0 ? unpacked[dstRow - stride + x] : 0;
      const c = x >= bpp && y > 0 ? unpacked[dstRow - stride + x - bpp] : 0;
      let val = raw[srcRow + x];
      if (filter === 1) val = (val + a) & 0xff;
      else if (filter === 2) val = (val + b) & 0xff;
      else if (filter === 3) val = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        val = (val + pr) & 0xff;
      }
      unpacked[dstRow + x] = val;
    }
  }
  if (bpp === 4) {
    return { width, height, rgba: unpacked };
  }
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0, j = 0; i < unpacked.length; i += 3, j += 4) {
    rgba[j] = unpacked[i];
    rgba[j + 1] = unpacked[i + 1];
    rgba[j + 2] = unpacked[i + 2];
    rgba[j + 3] = 255;
  }
  return { width, height, rgba };
}

export function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function pngChunk(type, data) {
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

export function encodePngRgba(width, height, rgba) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const raw = Buffer.alloc(height * (1 + width * 4));
  for (let y = 0; y < height; y++) {
    const rowStart = y * (1 + width * 4);
    raw[rowStart] = 0;
    const srcStart = y * width * 4;
    raw.set(rgba.subarray(srcStart, srcStart + width * 4), rowStart + 1);
  }
  const idat = zlib.deflateSync(raw, { level: 6 });
  return Buffer.concat([
    sig,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

export function lumaAt(img, x, y) {
  const i = (y * img.width + x) * 4;
  return img.rgba[i] * 0.299 + img.rgba[i + 1] * 0.587 + img.rgba[i + 2] * 0.114;
}

/**
 * Detects the active rendered video screen rectangle inside `[xStart, xEnd)` by scanning
 * rows and columns with non-backdrop luminance (>24/255). Ensures normalized video-UV
 * bounding boxes align 1:1 across mono, orbit, and SBS framing regardless of toolbar height.
 */
export function detectRenderedScreenBox(img, xStart = 0, xEnd = img.width) {
  const spanW = Math.max(1, xEnd - xStart);
  let y0 = img.height;
  let y1 = -1;
  for (let y = 0; y < img.height; y++) {
    let active = 0;
    for (let x = xStart; x < xEnd; x++) {
      const i = (y * img.width + x) * 4;
      if (img.rgba[i] > 24 || img.rgba[i + 1] > 24 || img.rgba[i + 2] > 24) active++;
    }
    if (active > spanW * 0.25) {
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  if (y1 <= y0 + 16) {
    return { x0: xStart, y0: 0, x1: xEnd - 1, y1: img.height - 1, w: spanW, h: img.height };
  }
  const spanH = y1 - y0 + 1;
  let x0 = xEnd;
  let x1 = xStart - 1;
  for (let x = xStart; x < xEnd; x++) {
    let active = 0;
    for (let y = y0; y <= y1; y++) {
      const i = (y * img.width + x) * 4;
      if (img.rgba[i] > 24 || img.rgba[i + 1] > 24 || img.rgba[i + 2] > 24) active++;
    }
    if (active > spanH * 0.25) {
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
    }
  }
  if (x1 <= x0 + 16) {
    return { x0: xStart, y0, x1: xEnd - 1, y1, w: spanW, h: spanH };
  }
  return { x0, y0, x1, y1, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}

export function cropAndResizeRect(img, box, outW, outH) {
  const rgba = new Uint8Array(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const sy = box.y0 + (y + 0.5) * (box.h / outH) - 0.5;
    const iy0 = clamp(Math.floor(sy), box.y0, box.y1);
    const iy1 = clamp(iy0 + 1, box.y0, box.y1);
    const fy = clamp(sy - iy0, 0, 1);
    for (let x = 0; x < outW; x++) {
      const sx = box.x0 + (x + 0.5) * (box.w / outW) - 0.5;
      const ix0 = clamp(Math.floor(sx), box.x0, box.x1);
      const ix1 = clamp(ix0 + 1, box.x0, box.x1);
      const fx = clamp(sx - ix0, 0, 1);
      const i00 = (iy0 * img.width + ix0) * 4;
      const i10 = (iy0 * img.width + ix1) * 4;
      const i01 = (iy1 * img.width + ix0) * 4;
      const i11 = (iy1 * img.width + ix1) * 4;
      const o = (y * outW + x) * 4;
      for (let c = 0; c < 3; c++) {
        const top = img.rgba[i00 + c] * (1 - fx) + img.rgba[i10 + c] * fx;
        const bot = img.rgba[i01 + c] * (1 - fx) + img.rgba[i11 + c] * fx;
        rgba[o + c] = Math.round(top * (1 - fy) + bot * fy);
      }
      rgba[o + 3] = 255;
    }
  }
  return { width: outW, height: outH, rgba };
}

/**
 * Computes per-pixel SBS RGB disparity map `|L - R|` inside the left-eye half
 * and returns region stats (`mean`, `p90`, `max`, `changedFrac`). When `inScreenSpace`
 * is true, `[ex0, ey0, ex1, ey1]` map into the detected rendered video screen rectangle.
 */
export function sbsRegionStats(img, ex0, ey0, ex1, ey1, inScreenSpace = false) {
  const halfW = Math.floor(img.width / 2);
  let x0;
  let x1;
  let y0;
  let y1;
  if (inScreenSpace) {
    const box = detectRenderedScreenBox(img, 0, halfW);
    x0 = clamp(Math.floor(box.x0 + box.w * ex0), box.x0 + 2, box.x1 - 2);
    x1 = clamp(Math.ceil(box.x0 + box.w * ex1), x0 + 1, box.x1 - 1);
    y0 = clamp(Math.floor(box.y0 + box.h * ey0), box.y0 + 2, box.y1 - 2);
    y1 = clamp(Math.ceil(box.y0 + box.h * ey1), y0 + 1, box.y1 - 1);
  } else {
    x0 = clamp(Math.floor(halfW * ex0), 0, halfW - 1);
    x1 = clamp(Math.ceil(halfW * ex1), x0 + 1, halfW);
    y0 = clamp(Math.floor(img.height * ey0), 0, img.height - 1);
    y1 = clamp(Math.ceil(img.height * ey1), y0 + 1, img.height);
  }
  const vals = [];
  let sum = 0;
  let max = 0;
  let changed = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const ia = (y * img.width + x) * 4;
      const ib = (y * img.width + x + halfW) * 4;
      const d =
        (Math.abs(img.rgba[ia] - img.rgba[ib]) +
          Math.abs(img.rgba[ia + 1] - img.rgba[ib + 1]) +
          Math.abs(img.rgba[ia + 2] - img.rgba[ib + 2])) /
        3;
      vals.push(d);
      sum += d;
      if (d > max) max = d;
      if (d > 8) changed++;
    }
  }
  const n = Math.max(1, vals.length);
  return {
    mean: sum / n,
    p90: percentile(vals, 0.9),
    max,
    changedFrac: changed / n,
  };
}

/**
 * Estimates true signed horizontal stereo shift (in pixels, positive = popped closer)
 * via 1D horizontal block matching between Left and Right eyes of an SBS image.
 */
export function estimateHorizontalStereoShiftPx(img, ex0, ey0, ex1, ey1, maxShift = 22) {
  const halfW = Math.floor(img.width / 2);
  const x0 = clamp(Math.floor(halfW * ex0), maxShift + 2, halfW - maxShift - 2);
  const x1 = clamp(Math.ceil(halfW * ex1), x0 + 4, halfW - maxShift - 2);
  const y0 = clamp(Math.floor(img.height * ey0), 2, img.height - 3);
  const y1 = clamp(Math.ceil(img.height * ey1), y0 + 4, img.height - 3);
  let bestShift = 0;
  let bestErr = Number.POSITIVE_INFINITY;
  for (let shift = -maxShift; shift <= maxShift; shift++) {
    let err = 0;
    let cnt = 0;
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        const ia = (y * img.width + x) * 4;
        const rx = x + shift;
        if (rx < 0 || rx >= halfW) continue;
        const ib = (y * img.width + halfW + rx) * 4;
        err +=
          Math.abs(img.rgba[ia] - img.rgba[ib]) +
          Math.abs(img.rgba[ia + 1] - img.rgba[ib + 1]) +
          Math.abs(img.rgba[ia + 2] - img.rgba[ib + 2]);
        cnt++;
      }
    }
    const avg = err / Math.max(1, cnt);
    if (avg < bestErr) {
      bestErr = avg;
      bestShift = shift;
    }
  }
  return { shiftPx: bestShift, matchMae: bestErr / 3 };
}

/**
 * Measures silhouette aliasing / jagged sawtooth energy along a rendered subject outline
 * inside a stereo/parallax-shifted frame (`img` or left eye of SBS if `sbsEye=true`):
 *   1. Locates the crispest foreground-to-background edge x(y) on each scanline along
 *      both left and right sides of the subject bbox.
 *   2. Computes 2nd-derivative contour jitter `|x(y+1) - 2*x(y) + x(y-1)|` (smooth curves
 *      have near-zero 2nd derivative; jagged sawtooth triangle bites & stair-steps spike!).
 *   3. Measures stair-step / diagonal-zipper pixel energy (`aliasExcessRatio`): compares
 *      the ratio of high-frequency checkerboard/sawtooth Laplacian energy right on the
 *      disoccluded outline (`orbitImg`) against the clean center-eye frame (`centerImg`).
 *      If the spatializer adds jagged sawtooth cutouts or double-edge seams when viewed
 *      from a stereo/parallax angle, `aliasExcessRatio` rises immediately!
 */
export function measureSilhouetteAliasing(
  centerImg,
  shiftedImg,
  bboxNorm,
  sbsEye = false,
  refBboxNorm = bboxNorm,
) {
  // Crop both reference (mono) and target (orbit, or SBS left/right eye) to their exact rendered
  // video screen rectangles so normalized video-UV bounding boxes land squarely on the true
  // subject silhouette with zero cinema-backdrop contamination. Keep mono reference at exact
  // 1:1 native pixels for orbit comparisons (avoiding fractional bilinear blur) and downsample
  // cleanly to match the half-width eye dimensions for SBS comparisons.
  const isSbs = Boolean(sbsEye);
  const halfW = Math.floor(shiftedImg.width / 2);
  const tgtStart = sbsEye === 'right' ? halfW : 0;
  const tgtLimit = sbsEye === 'right' ? shiftedImg.width : isSbs ? halfW : shiftedImg.width;
  const refBox = detectRenderedScreenBox(centerImg, 0, centerImg.width);
  const tgtBox = detectRenderedScreenBox(shiftedImg, tgtStart, tgtLimit);
  const tgtImg = cropAndResizeRect(shiftedImg, tgtBox, tgtBox.w, tgtBox.h);
  const refImg = isSbs
    ? cropAndResizeRect(centerImg, refBox, tgtBox.w, tgtBox.h)
    : cropAndResizeRect(centerImg, refBox, refBox.w, refBox.h);
  const w = tgtImg.width;
  const h = tgtImg.height;
  const cw = refImg.width;
  const ch = refImg.height;
  const [bx0, by0, bx1, by1] = bboxNorm;
  const [rx0, ry0, rx1, ry1] = refBboxNorm;

  // 1. Scanline contour 2nd-derivative roughness + rolling-median spike protrusion detector
  //    along left & right silhouette strips (±6.5% tightly tracks true hair/shoulder/sleeve
  //    contours and catches 3..40px periodic mesh-row sawtooth spikes per side).
  const measureSideContour = (im, widthLim, heightLim, xCenterFrac, sideSign, y0Frac, y1Frac) => {
    const ys = clamp(Math.floor(heightLim * (y0Frac + 0.04)), 6, heightLim - 7);
    const ye = clamp(Math.floor(heightLim * Math.min(0.92, y1Frac - 0.02)), ys + 16, heightLim - 6);
    const xMin = clamp(Math.floor(widthLim * (xCenterFrac - 0.065)), 4, widthLim - 5);
    const xMax = clamp(Math.ceil(widthLim * (xCenterFrac + 0.065)), xMin + 8, widthLim - 5);
    const xs = [];
    for (let y = ys; y < ye; y++) {
      let bestX = -1;
      let bestGrad = 0;
      for (let x = xMin; x <= xMax; x++) {
        const g = Math.abs(lumaAt(im, x + 1, y) - lumaAt(im, x - 1, y));
        if (g > bestGrad) {
          bestGrad = g;
          bestX = x;
        }
      }
      if (bestGrad >= 18 && bestX >= 0) {
        const gL = Math.abs(lumaAt(im, bestX, y) - lumaAt(im, bestX - 2, y));
        const gR = Math.abs(lumaAt(im, bestX + 2, y) - lumaAt(im, bestX, y));
        const denom = 2 * (gL - 2 * bestGrad + gR);
        const sub = Math.abs(denom) > 1e-3 ? clamp((gL - gR) / denom, -0.5, 0.5) : 0;
        xs.push({ y, x: bestX + sub });
      }
    }
    const curvs = [];
    let sawSteps = 0;
    let spikeProtrusions = 0;
    let maxSpikePx = 0;
    for (let i = 1; i < xs.length - 1; i++) {
      if (xs[i].y === xs[i - 1].y + 1 && xs[i + 1].y === xs[i].y + 1) {
        const d1 = Math.abs(xs[i].x - xs[i - 1].x);
        const d2 = Math.abs(xs[i + 1].x - xs[i].x);
        if (d1 < 8 && d2 < 8) {
          const curv = Math.abs(xs[i + 1].x - 2 * xs[i].x + xs[i - 1].x);
          curvs.push(curv);
          if (curv > 1.75) sawSteps++;
        }
      }
      // 9-scanline rolling median catches periodic 3..30px triangular mesh sawtooth spikes!
      const win = [];
      for (let k = Math.max(0, i - 4); k <= Math.min(xs.length - 1, i + 4); k++) {
        if (Math.abs(xs[k].y - xs[i].y) <= 5) win.push(xs[k].x);
      }
      if (win.length >= 5) {
        const med = percentile(win, 0.5);
        // Scale threshold proportionally to horizontal width so 640px half-SBS eyes and 1280px
        // mono/orbit views measure the exact same physical spike fraction (0.23%..3.1% width).
        const sx = widthLim / 1280;
        const outward = (xs[i].x - med) * sideSign;
        if (outward > 3.0 * sx && outward < 40.0 * sx) {
          spikeProtrusions++;
          if (outward / sx > maxSpikePx) maxSpikePx = outward / sx;
        }
      }
    }
    return {
      samples: curvs.length,
      meanCurvPx: mean(curvs),
      p90CurvPx: percentile(curvs, 0.9),
      sawtoothFrac: curvs.length > 0 ? sawSteps / curvs.length : 0,
      spikeProtrusionFrac: xs.length > 0 ? spikeProtrusions / xs.length : 0,
      maxSpikePx,
    };
  };

  const centerLeft = measureSideContour(refImg, cw, ch, rx0, -1, ry0, ry1);
  const centerRight = measureSideContour(refImg, cw, ch, rx1, 1, ry0, ry1);
  const leftSide = measureSideContour(tgtImg, w, h, bx0, -1, by0, by1);
  const rightSide = measureSideContour(tgtImg, w, h, bx1, 1, by0, by1);
  const centerMeanCurvPx = (centerLeft.meanCurvPx + centerRight.meanCurvPx) / 2;
  const centerSawtoothFrac = (centerLeft.sawtoothFrac + centerRight.sawtoothFrac) / 2;
  const meanCurvPx = (leftSide.meanCurvPx + rightSide.meanCurvPx) / 2;
  const sawtoothFrac = (leftSide.sawtoothFrac + rightSide.sawtoothFrac) / 2;
  const leftSpikeExcess = (leftSide.spikeProtrusionFrac + 0.015) / (centerLeft.spikeProtrusionFrac + 0.015);
  const rightSpikeExcess =
    (rightSide.spikeProtrusionFrac + 0.015) / (centerRight.spikeProtrusionFrac + 0.015);
  const spikeProtrusionFrac = Math.max(leftSide.spikeProtrusionFrac, rightSide.spikeProtrusionFrac);
  // Worst-side excess prevents a clean occluding edge from masking a spiky disoccluded edge.
  const spikeProtrusionExcess = Math.max(leftSpikeExcess, rightSpikeExcess);
  const maxSpikePx = Math.max(leftSide.maxSpikePx, rightSide.maxSpikePx);

  // 2. Compare high-frequency sawtooth/checkerboard Laplacian energy in the ±6% silhouette
  //    bands of the shifted (stereo/orbit) view vs the clean center-eye frame.
  const bandHighFreqEnergy = (im, widthLim, heightLim, x0F, x1F, y0F, y1F) => {
    let sumHf = 0;
    let cnt = 0;
    const bands = [
      [x0F - 0.055, x0F + 0.055],
      [x1F - 0.055, x1F + 0.055],
    ];
    for (const [f0, f1] of bands) {
      const xa = clamp(Math.floor(widthLim * f0), 2, widthLim - 3);
      const xb = clamp(Math.ceil(widthLim * f1), xa + 2, widthLim - 3);
      const ya = clamp(Math.floor(heightLim * (y0F + 0.05)), 2, heightLim - 3);
      const yb = clamp(Math.floor(heightLim * Math.min(0.94, y1F - 0.04)), ya + 2, heightLim - 3);
      for (let y = ya; y < yb; y++) {
        for (let x = xa; x < xb; x++) {
          // 2x2 diagonal/checkerboard high-pass filter sensitive to jagged staircase pixels
          const c00 = lumaAt(im, x, y);
          const c10 = lumaAt(im, x + 1, y);
          const c01 = lumaAt(im, x, y + 1);
          const c11 = lumaAt(im, x + 1, y + 1);
          const diagAlias = Math.abs(c00 - c10 - c01 + c11);
          sumHf += diagAlias;
          cnt++;
        }
      }
    }
    return sumHf / Math.max(1, cnt);
  };

  const centerHf = bandHighFreqEnergy(refImg, cw, ch, rx0, rx1, ry0, ry1);
  const shiftedHf = bandHighFreqEnergy(tgtImg, w, h, bx0, bx1, by0, by1);
  const aliasExcessRatio = shiftedHf / Math.max(0.5, centerHf);

  // 3. Dedicated Rim Artifact Detectors (Confetti Speckles, Horizontal Comb-Streaks,
  //    and Binary 1px Hard-Step Staircases) evaluated PER SIDE so a clean occluding side
  //    never masks a smeared or torn disoccluded side!
  const measureSideRimArtifacts = (im, widthLim, heightLim, xCenterFrac, y0F, y1F) => {
    let pinholeCount = 0;
    let streakTearCount = 0;
    let hardStepCount = 0;
    let strongEdgeCount = 0;
    let rimPixels = 0;
    // ±8.5% band captures the full hair/shoulder/sleeve silhouette in both center and
    // parallax-shifted orbit views so strong 3D pop never shifts facial features across the edge.
    const xa = clamp(Math.floor(widthLim * (xCenterFrac - 0.085)), 4, widthLim - 5);
    const xb = clamp(Math.ceil(widthLim * (xCenterFrac + 0.085)), xa + 2, widthLim - 5);
    const ya = clamp(Math.floor(heightLim * (y0F + 0.04)), 4, heightLim - 5);
    const yb = clamp(Math.floor(heightLim * Math.min(0.92, y1F - 0.02)), ya + 2, heightLim - 5);
    for (let y = ya; y < yb; y++) {
      for (let x = xa; x < xb; x++) {
        const c = lumaAt(im, x, y);
        const l1 = lumaAt(im, x - 1, y);
        const r1 = lumaAt(im, x + 1, y);
        const u1 = lumaAt(im, x, y - 1);
        const d1 = lumaAt(im, x, y + 1);
        const l2 = lumaAt(im, x - 2, y);
        const r2 = lumaAt(im, x + 2, y);
        const u2 = lumaAt(im, x, y - 2);
        const d2 = lumaAt(im, x, y + 2);
        const nbrMax = Math.max(l2, r2, u2, d2);
        const nbrMin = Math.min(l2, r2, u2, d2);
        // Isolated bright/dark confetti dot strictly outside surrounding 2px neighborhood
        if (c > nbrMax + 24 || c < nbrMin - 24) {
          pinholeCount++;
        }
        // Horizontal comb-streak / rubber smear OR sharp vertical slit tear cut across rim
        const gx = Math.abs(r1 - l1);
        const gy = Math.abs(d1 - u1);
        const vertSlitTear = gx > 26 && gy < 9 && (l1 - c) * (r1 - c) > 225;
        if ((gy > 22 && gx < 10) || vertSlitTear) {
          streakTearCount++;
        }
        // Binary 1px hard-step staircase detector on high-contrast silhouette edges
        const localSpan = Math.max(l2, l1, c, r1, r2) - Math.min(l2, l1, c, r1, r2);
        if (localSpan >= 45) {
          strongEdgeCount++;
          const max1px = Math.max(Math.abs(c - l1), Math.abs(r1 - c));
          if (max1px / localSpan > 0.78) {
            hardStepCount++;
          }
        }
        rimPixels++;
      }
    }
    return {
      confettiFrac: pinholeCount / Math.max(1, rimPixels),
      streakTearFrac: streakTearCount / Math.max(1, rimPixels),
      hardStepFrac: strongEdgeCount > 0 ? hardStepCount / strongEdgeCount : 0,
    };
  };

  const centerRimL = measureSideRimArtifacts(refImg, cw, ch, rx0, ry0, ry1);
  const centerRimR = measureSideRimArtifacts(refImg, cw, ch, rx1, ry0, ry1);
  const shiftedRimL = measureSideRimArtifacts(tgtImg, w, h, bx0, by0, by1);
  const shiftedRimR = measureSideRimArtifacts(tgtImg, w, h, bx1, by0, by1);
  const zipperPinholeFrac = Math.max(shiftedRimL.confettiFrac, shiftedRimR.confettiFrac);
  const centerConfettiMean = 0.5 * (centerRimL.confettiFrac + centerRimR.confettiFrac);
  const confettiSpeckleExcess = Math.max(
    (shiftedRimL.confettiFrac + 0.0008) / (Math.max(centerRimL.confettiFrac, centerConfettiMean) + 0.0008),
    (shiftedRimR.confettiFrac + 0.0008) / (Math.max(centerRimR.confettiFrac, centerConfettiMean) + 0.0008),
  );
  const streakTearExcess = Math.max(
    (shiftedRimL.streakTearFrac + 0.003) / (centerRimL.streakTearFrac + 0.003),
    (shiftedRimR.streakTearFrac + 0.003) / (centerRimR.streakTearFrac + 0.003),
  );
  const hardStepExcess = Math.max(
    (shiftedRimL.hardStepFrac + 0.04) / (centerRimL.hardStepFrac + 0.04),
    (shiftedRimR.hardStepFrac + 0.04) / (centerRimR.hardStepFrac + 0.04),
  );

  // 4. Dedicated Interior Foreground Body/Face Tear Detector:
  //    Catches Layer-1 depthJump holes, rBg3 wide-subject boundary cracks, and background-bleed
  //    slits punched through faces, noses, shoulders, chests, and sleeves.
  const measureInteriorTearFrac = (im, widthLim, heightLim, x0F, y0F, x1F, y1F) => {
    const bw = Math.max(0.06, x1F - x0F);
    const bh = Math.max(0.06, y1F - y0F);
    const xa = clamp(Math.floor(widthLim * (x0F + bw * 0.16)), 4, widthLim - 5);
    const xb = clamp(Math.ceil(widthLim * (x1F - bw * 0.16)), xa + 2, widthLim - 5);
    const ya = clamp(Math.floor(heightLim * (y0F + bh * 0.1)), 4, heightLim - 5);
    const yb = clamp(Math.floor(heightLim * (y1F - bh * 0.1)), ya + 2, heightLim - 5);
    let tears = 0;
    let total = 0;
    for (let y = ya; y < yb; y++) {
      for (let x = xa; x < xb; x++) {
        const c = lumaAt(im, x, y);
        const l1 = lumaAt(im, x - 1, y);
        const r1 = lumaAt(im, x + 1, y);
        const u1 = lumaAt(im, x, y - 1);
        const d1 = lumaAt(im, x, y + 1);
        const gx = Math.abs(r1 - l1);
        const gy = Math.abs(d1 - u1);
        // Isolated 1-2px vertical or horizontal slit/hole cut inside a solid body/face surface
        const vSlit = (l1 - c) * (r1 - c) > 289 && gy < 12;
        const hSlit = (u1 - c) * (d1 - c) > 289 && gx < 12;
        if (vSlit || hSlit) {
          tears++;
        }
        total++;
      }
    }
    return tears / Math.max(1, total);
  };

  // 5. Detached Floating Contour / Bokeh-Arc Tear Detector on Layer-0 Disocclusion Strips:
  //    Catches thin dark hair/coat contour arcs left painted on Layer 0 15-45px outside the
  //    shifted foreground silhouette in stereo and 6DoF orbit views.
  const measureDetachedArcFrac = (im, widthLim, heightLim, x0Frac, x1Frac) => {
    const xa = clamp(Math.floor(widthLim * x0Frac), 4, widthLim - 5);
    const xb = clamp(Math.ceil(widthLim * x1Frac), xa + 2, widthLim - 5);
    const ya = clamp(Math.floor(heightLim * (by0 + 0.04)), 4, heightLim - 5);
    const yb = clamp(Math.floor(heightLim * Math.min(0.92, by1 - 0.04)), ya + 2, heightLim - 5);
    let arcPixels = 0;
    let total = 0;
    for (let y = ya; y < yb; y++) {
      for (let x = xa; x < xb; x++) {
        const c = lumaAt(im, x, y);
        const l1 = lumaAt(im, x - 1, y);
        const r1 = lumaAt(im, x + 1, y);
        const l2 = lumaAt(im, x - 2, y);
        const r2 = lumaAt(im, x + 2, y);
        // Thin 1-3px dark/bright detached ribbon on an otherwise smooth background
        const ridge = (l2 - c) * (r2 - c) > 225 && Math.abs(l2 - r2) < 28;
        const microRidge = (l1 - c) * (r1 - c) > 196 && Math.abs(l1 - r1) < 22;
        if (ridge || microRidge) {
          arcPixels++;
        }
        total++;
      }
    }
    return arcPixels / Math.max(1, total);
  };

  const centerIntTear = measureInteriorTearFrac(refImg, cw, ch, rx0, ry0, rx1, ry1);
  const shiftedIntTear = measureInteriorTearFrac(tgtImg, w, h, bx0, by0, bx1, by1);
  const interiorTearExcess = (shiftedIntTear + 0.0015) / (centerIntTear + 0.0015);

  const centerArcL = measureDetachedArcFrac(refImg, cw, ch, rx0 - 0.125, rx0 - 0.04);
  const centerArcR = measureDetachedArcFrac(refImg, cw, ch, rx1 + 0.04, rx1 + 0.125);
  const shiftedArcL = measureDetachedArcFrac(tgtImg, w, h, bx0 - 0.125, bx0 - 0.04);
  const shiftedArcR = measureDetachedArcFrac(tgtImg, w, h, bx1 + 0.04, bx1 + 0.125);
  const detachedArcExcess = Math.max(
    (shiftedArcL + 0.002) / (centerArcL + 0.002),
    (shiftedArcR + 0.002) / (centerArcR + 0.002),
  );

  // Score 0..100: heavily penalize ALL tear types (rim comb-streaks/slits, interior body holes,
  // detached Layer-0 floating ghost arcs, mesh-triangle spikes), excess contour curvature & steps.
  // Measure curvature/sawtooth relative to the clean mono reference floor (stricter 0.52 / 0.075
  // on clean portraits, while not mis-blaming textured background foliage like olive leaves).
  const curvBaseline = Math.max(0.52, centerMeanCurvPx * 1.12);
  const sawBaseline = Math.max(0.075, centerSawtoothFrac * 1.15);
  const curvPenalty = clamp((meanCurvPx - curvBaseline) * 28, 0, 26);
  const sawPenalty = clamp((sawtoothFrac - sawBaseline) * 130, 0, 22);
  const spikePenalty = clamp((spikeProtrusionExcess - 1.2) * 35, 0, 32);
  const hfPenalty = clamp((aliasExcessRatio - 1.08) * 60, 0, 22);
  const confettiPenalty = clamp((confettiSpeckleExcess - 1.2) * 35, 0, 25);
  const streakPenalty = clamp((streakTearExcess - 1.12) * 55, 0, 35);
  const interiorTearPenalty = clamp((interiorTearExcess - 1.15) * 60, 0, 35);
  const detachedArcPenalty = clamp((detachedArcExcess - 1.18) * 50, 0, 30);
  const hardStepPenalty = clamp((hardStepExcess - 1.12) * 35, 0, 20);
  const score = clamp(
    100 -
      curvPenalty -
      sawPenalty -
      spikePenalty -
      hfPenalty -
      confettiPenalty -
      streakPenalty -
      interiorTearPenalty -
      detachedArcPenalty -
      hardStepPenalty,
    0,
    100,
  );

  return {
    score: Number(score.toFixed(1)),
    meanCurvPx: Number(meanCurvPx.toFixed(3)),
    sawtoothFrac: Number(sawtoothFrac.toFixed(3)),
    spikeProtrusionFrac: Number(spikeProtrusionFrac.toFixed(4)),
    spikeProtrusionExcess: Number(spikeProtrusionExcess.toFixed(3)),
    maxSpikePx: Number(maxSpikePx.toFixed(1)),
    zipperPinholeFrac: Number(zipperPinholeFrac.toFixed(5)),
    confettiSpeckleExcess: Number(confettiSpeckleExcess.toFixed(3)),
    streakTearExcess: Number(streakTearExcess.toFixed(3)),
    interiorTearExcess: Number(interiorTearExcess.toFixed(3)),
    detachedArcExcess: Number(detachedArcExcess.toFixed(3)),
    hardStepExcess: Number(hardStepExcess.toFixed(3)),
    centerHf: Number(centerHf.toFixed(3)),
    shiftedHf: Number(shiftedHf.toFixed(3)),
    aliasExcessRatio: Number(aliasExcessRatio.toFixed(3)),
    contourSamples: leftSide.samples + rightSide.samples,
  };
}

/**
 * Evaluates Super-Resolution (`srOn` vs `srOff`) on a rendered frame:
 *   - Acuity gain: Tenengrad Sobel gradient energy ratio (`srOn / srOff`)
 *   - Anti-ringing safety: fraction of pixels exceeding local 3x3 `srOff` [min, max]
 *     envelope by > 6/255 (strict RCAS clamping must keep this near 0%)
 *   - Color fidelity: mean luminance/RGB bias (`|mean(srOn) - mean(srOff)|`)
 *   - Structural PSNR between `srOn` and `srOff`
 */
export function evaluateSuperResolution(srOffImg, srOnImg, roiNorm = [0.12, 0.12, 0.88, 0.88]) {
  const w = Math.min(srOffImg.width, srOnImg.width);
  const h = Math.min(srOffImg.height, srOnImg.height);
  const x0 = clamp(Math.floor(w * roiNorm[0]), 2, w - 3);
  const x1 = clamp(Math.ceil(w * roiNorm[2]), x0 + 4, w - 3);
  const y0 = clamp(Math.floor(h * roiNorm[1]), 2, h - 3);
  const y1 = clamp(Math.ceil(h * roiNorm[3]), y0 + 4, h - 3);

  let gradOffSum = 0;
  let gradOnSum = 0;
  let overshootCount = 0;
  let mseSum = 0;
  let lumOffSum = 0;
  let lumOnSum = 0;
  let pxCount = 0;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      // Sobel Tenengrad energy
      const gxOff =
        -lumaAt(srOffImg, x - 1, y - 1) +
        lumaAt(srOffImg, x + 1, y - 1) -
        2 * lumaAt(srOffImg, x - 1, y) +
        2 * lumaAt(srOffImg, x + 1, y) -
        lumaAt(srOffImg, x - 1, y + 1) +
        lumaAt(srOffImg, x + 1, y + 1);
      const gyOff =
        -lumaAt(srOffImg, x - 1, y - 1) -
        2 * lumaAt(srOffImg, x, y - 1) -
        lumaAt(srOffImg, x + 1, y - 1) +
        lumaAt(srOffImg, x - 1, y + 1) +
        2 * lumaAt(srOffImg, x, y + 1) +
        lumaAt(srOffImg, x + 1, y + 1);
      const gxOn =
        -lumaAt(srOnImg, x - 1, y - 1) +
        lumaAt(srOnImg, x + 1, y - 1) -
        2 * lumaAt(srOnImg, x - 1, y) +
        2 * lumaAt(srOnImg, x + 1, y) -
        lumaAt(srOnImg, x - 1, y + 1) +
        lumaAt(srOnImg, x + 1, y + 1);
      const gyOn =
        -lumaAt(srOnImg, x - 1, y - 1) -
        2 * lumaAt(srOnImg, x, y - 1) -
        lumaAt(srOnImg, x + 1, y - 1) +
        lumaAt(srOnImg, x - 1, y + 1) +
        2 * lumaAt(srOnImg, x, y + 1) +
        lumaAt(srOnImg, x + 1, y + 1);
      gradOffSum += Math.hypot(gxOff, gyOff);
      gradOnSum += Math.hypot(gxOn, gyOn);

      // Local 3x3 envelope anti-ringing check (luma)
      let minL = 255;
      let maxL = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const l = lumaAt(srOffImg, x + dx, y + dy);
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
        }
      }
      const lOn = lumaAt(srOnImg, x, y);
      const lOff = lumaAt(srOffImg, x, y);
      if (lOn < minL - 6 || lOn > maxL + 6) {
        overshootCount++;
      }
      lumOffSum += lOff;
      lumOnSum += lOn;

      const ia = (y * srOffImg.width + x) * 4;
      const ib = (y * srOnImg.width + x) * 4;
      const dr = srOnImg.rgba[ib] - srOffImg.rgba[ia];
      const dg = srOnImg.rgba[ib + 1] - srOffImg.rgba[ia + 1];
      const db = srOnImg.rgba[ib + 2] - srOffImg.rgba[ia + 2];
      mseSum += (dr * dr + dg * dg + db * db) / 3;
      pxCount++;
    }
  }

  const acuityGain = gradOnSum / Math.max(1e-3, gradOffSum);
  const ringingFrac = overshootCount / Math.max(1, pxCount);
  const colorBias = Math.abs(lumOnSum - lumOffSum) / Math.max(1, pxCount);
  const mse = mseSum / Math.max(1, pxCount);
  const psnrDb = mse <= 1e-6 ? 60 : 10 * Math.log10((255 * 255) / mse);

  // Ideal acuity gain is 1.04..1.40; ringingFrac < 0.005; colorBias < 1.2
  let acuityScore = 100;
  if (acuityGain < 1.02) acuityScore = clamp((acuityGain - 0.95) * 1400, 0, 95);
  else if (acuityGain > 1.55) acuityScore = clamp(100 - (acuityGain - 1.55) * 120, 0, 100);
  const ringPenalty = clamp(ringingFrac * 4000, 0, 50);
  const biasPenalty = clamp(Math.max(0, colorBias - 0.8) * 20, 0, 25);
  const score = clamp(acuityScore - ringPenalty - biasPenalty, 0, 100);

  return {
    score: Number(score.toFixed(1)),
    acuityGain: Number(acuityGain.toFixed(4)),
    ringingFrac: Number(ringingFrac.toFixed(5)),
    colorBias: Number(colorBias.toFixed(3)),
    psnrDb: Number(psnrDb.toFixed(2)),
  };
}

/**
 * Real-photo 2D stereo epipolar alignment (`|dy|`) and binocular photometric rivalry check
 * across Left and Right rendered screen rectangles of an SBS capture, gated by Shi-Tomasi
 * 2D cornerness and Left-Right cycle consistency (rejecting flat patches, 1D edges, and
 * monocular occlusion boundaries).
 */
export function measureRealPhotoStereoAlignment(sbsImg, gridCols = 11, gridRows = 7) {
  const halfW = Math.floor(sbsImg.width / 2);
  const leftBox = detectRenderedScreenBox(sbsImg, 0, halfW);
  const rightBox = detectRenderedScreenBox(sbsImg, halfW, sbsImg.width);
  const w = Math.min(leftBox.w, rightBox.w);
  const h = Math.min(leftBox.h, rightBox.h);
  const leftImg = cropAndResizeRect(sbsImg, leftBox, w, h);
  const rightImg = cropAndResizeRect(sbsImg, rightBox, w, h);

  const lumaL = new Float32Array(w * h);
  for (let i = 0, p = 0; i < lumaL.length; i++, p += 4) {
    lumaL[i] = leftImg.rgba[p] * 0.299 + leftImg.rgba[p + 1] * 0.587 + leftImg.rgba[p + 2] * 0.114;
  }

  const rad = 5;
  const maxDx = 24;
  const maxDy = 4;
  const cnt = (rad * 2 + 1) * (rad * 2 + 1);
  const searchPatch = (srcImg, dstImg, cx, cy) => {
    let bestSad = Number.POSITIVE_INFINITY;
    let bestDx = 0;
    let bestDy = 0;
    for (let dy = -maxDy; dy <= maxDy; dy++) {
      for (let dx = -maxDx; dx <= maxDx; dx++) {
        const tx = cx + dx;
        const ty = cy + dy;
        if (tx - rad < 0 || tx + rad >= w || ty - rad < 0 || ty + rad >= h) continue;
        let sad = 0;
        for (let py = -rad; py <= rad; py++) {
          const rowS = ((cy + py) * w + cx) * 4;
          const rowT = ((ty + py) * w + tx) * 4;
          for (let px = -rad; px <= rad; px++) {
            const o = px * 4;
            sad +=
              (Math.abs(srcImg.rgba[rowS + o] - dstImg.rgba[rowT + o]) +
                Math.abs(srcImg.rgba[rowS + o + 1] - dstImg.rgba[rowT + o + 1]) +
                Math.abs(srcImg.rgba[rowS + o + 2] - dstImg.rgba[rowT + o + 2])) /
              3;
          }
        }
        if (sad < bestSad - 1e-3 || (Math.abs(sad - bestSad) <= 1e-3 && Math.abs(dy) < Math.abs(bestDy))) {
          bestSad = sad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
    return { bestSad, bestDx, bestDy };
  };

  const absDys = [];
  const maes = [];
  const disps = [];
  const ssims = [];
  for (let gy = 0; gy < gridRows; gy++) {
    const cy = Math.round(h * (0.14 + (0.72 * gy) / Math.max(1, gridRows - 1)));
    for (let gx = 0; gx < gridCols; gx++) {
      const cx = Math.round(w * (0.12 + (0.76 * gx) / Math.max(1, gridCols - 1)));
      if (cx - rad - maxDx < 0 || cx + rad + maxDx >= w) continue;
      if (cy - rad - maxDy < 0 || cy + rad + maxDy >= h) continue;
      let ixx = 0;
      let iyy = 0;
      let ixy = 0;
      let gCnt = 0;
      for (let py = -rad + 1; py <= rad - 1; py++) {
        for (let px = -rad + 1; px <= rad - 1; px++) {
          const idx = (cy + py) * w + (cx + px);
          const gxV = 0.5 * (lumaL[idx + 1] - lumaL[idx - 1]);
          const gyV = 0.5 * (lumaL[idx + w] - lumaL[idx - w]);
          ixx += gxV * gxV;
          iyy += gyV * gyV;
          ixy += gxV * gyV;
          gCnt++;
        }
      }
      ixx /= gCnt;
      iyy /= gCnt;
      ixy /= gCnt;
      const disc = Math.sqrt(Math.max(0, (ixx - iyy) * (ixx - iyy) + 4 * ixy * ixy));
      const lambdaMin = 0.5 * (ixx + iyy - disc);
      if (lambdaMin < 20) continue;

      const fwd = searchPatch(leftImg, rightImg, cx, cy);
      const mae = fwd.bestSad / cnt;
      if (mae >= 20) continue;
      const rev = searchPatch(rightImg, leftImg, cx + fwd.bestDx, cy + fwd.bestDy);
      if (Math.abs(fwd.bestDx + rev.bestDx) > 1 || Math.abs(fwd.bestDy + rev.bestDy) > 1) continue;
      absDys.push(Math.abs(fwd.bestDy));
      maes.push(mae);
      disps.push(-fwd.bestDx);
      let sL = 0;
      let sR = 0;
      let sLL = 0;
      let sRR = 0;
      let sLR = 0;
      const tx = cx + fwd.bestDx;
      const ty = cy + fwd.bestDy;
      for (let py = -rad; py <= rad; py++) {
        for (let px = -rad; px <= rad; px++) {
          const vl = lumaAt(leftImg, cx + px, cy + py);
          const vr = lumaAt(rightImg, tx + px, ty + py);
          sL += vl;
          sR += vr;
          sLL += vl * vl;
          sRR += vr * vr;
          sLR += vl * vr;
        }
      }
      const mL = sL / cnt;
      const mR = sR / cnt;
      const vL = Math.max(0, sLL / cnt - mL * mL);
      const vR = Math.max(0, sRR / cnt - mR * mR);
      const cv = sLR / cnt - mL * mR;
      const c1 = 6.5025;
      const c2 = 58.5225;
      ssims.push(((2 * mL * mR + c1) * (2 * cv + c2)) / ((mL * mL + mR * mR + c1) * (vL + vR + c2)));
    }
  }
  return {
    matchedProbes: absDys.length,
    verticalDisparityP95Px: Number(percentile(absDys, 0.95).toFixed(2)),
    binocularRivalryMae: Number(percentile(maes, 0.5).toFixed(2)),
    binocularSsim: ssims.length ? Number(percentile(ssims, 0.5).toFixed(4)) : 1,
    disparityRangePx:
      disps.length > 0 ? Number((percentile(disps, 0.9) - percentile(disps, 0.1)).toFixed(2)) : 0,
  };
}

/**
 * Computes windowed luminance Structural Similarity (SSIM) inside normalized `roiNorm`.
 * Uses standard 8x8 windows with constants C1=(0.01*255)^2 and C2=(0.03*255)^2.
 */
export function computeRegionSsim(imgA, imgB, roiNorm = [0.05, 0.05, 0.95, 0.95], win = 8) {
  const w = Math.min(imgA.width, imgB.width);
  const h = Math.min(imgA.height, imgB.height);
  const x0 = clamp(Math.floor(w * roiNorm[0]), 0, Math.max(0, w - win));
  const x1 = clamp(Math.ceil(w * roiNorm[2]), x0 + win, w);
  const y0 = clamp(Math.floor(h * roiNorm[1]), 0, Math.max(0, h - win));
  const y1 = clamp(Math.ceil(h * roiNorm[3]), y0 + win, h);
  const c1 = 6.5025;
  const c2 = 58.5225;
  const step = Math.max(4, Math.floor(win / 2));
  const winN = win * win;
  let sumSsim = 0;
  let blocks = 0;
  for (let by = y0; by <= y1 - win; by += step) {
    for (let bx = x0; bx <= x1 - win; bx += step) {
      let sA = 0;
      let sB = 0;
      let sAA = 0;
      let sBB = 0;
      let sAB = 0;
      for (let dy = 0; dy < win; dy++) {
        for (let dx = 0; dx < win; dx++) {
          const la = lumaAt(imgA, bx + dx, by + dy);
          const lb = lumaAt(imgB, bx + dx, by + dy);
          sA += la;
          sB += lb;
          sAA += la * la;
          sBB += lb * lb;
          sAB += la * lb;
        }
      }
      const mA = sA / winN;
      const mB = sB / winN;
      const vA = Math.max(0, sAA / winN - mA * mA);
      const vB = Math.max(0, sBB / winN - mB * mB);
      const cv = sAB / winN - mA * mB;
      sumSsim += ((2 * mA * mB + c1) * (2 * cv + c2)) / ((mA * mA + mB * mB + c1) * (vA + vB + c2));
      blocks++;
    }
  }
  return blocks > 0 ? sumSsim / blocks : 1;
}

/**
 * Coarse-to-fine occlusion-masked flow-warped temporal error (Lai et al., ECCV 2018)
 * between consecutive frame luma/RGB planes inside `activeRect` over textured corner patches.
 * When `flowField` (non-occluded correspondences from source S) is provided, evaluates at
 * those exact coordinates with a +/-5px horizontal stereo-parallax refinement around (dx, dy).
 */
export function computeFlowWarpedTemporalError(
  prevPlanes,
  curPlanes,
  activeRect = [0.04, 0.04, 0.96, 0.96],
  maxProbes = 96,
  flowField = null,
) {
  const { w, h } = prevPlanes;
  const rad = 4;
  const maxShiftX = 28;
  const maxShiftY = 8;
  const cnt = (2 * rad + 1) * (2 * rad + 1);
  const patchSad = (cx, cy, dx, dy, limit) => {
    const tx = cx + dx;
    const ty = cy + dy;
    if (tx - rad < 0 || tx + rad >= w || ty - rad < 0 || ty + rad >= h) {
      return Number.POSITIVE_INFINITY;
    }
    let sad = 0;
    for (let py = -rad; py <= rad && sad < limit; py++) {
      const rs = (cy + py) * w + cx;
      const rt = (ty + py) * w + tx;
      for (let px = -rad; px <= rad; px++) {
        const a = rs + px;
        const b = rt + px;
        sad +=
          Math.abs(prevPlanes.r[a] - curPlanes.r[b]) +
          Math.abs(prevPlanes.g[a] - curPlanes.g[b]) +
          Math.abs(prevPlanes.b[a] - curPlanes.b[b]);
      }
    }
    return sad;
  };

  if (Array.isArray(flowField)) {
    const errs = [];
    for (const v of flowField) {
      if (v.x - rad < 0 || v.x + rad >= w || v.y - rad < 0 || v.y + rad >= h) continue;
      let bestSad = Number.POSITIVE_INFINITY;
      for (let oy = -2; oy <= 2; oy++) {
        for (let ox = -5; ox <= 5; ox++) {
          const sad = patchSad(v.x, v.y, v.dx + ox, v.dy + oy, bestSad);
          if (sad < bestSad) bestSad = sad;
        }
      }
      if (Number.isFinite(bestSad)) errs.push(bestSad / (3 * cnt));
    }
    return {
      matched: errs.length,
      medianMae: errs.length ? Number(percentile(errs, 0.5).toFixed(3)) : 0,
      p90Mae: errs.length ? Number(percentile(errs, 0.9).toFixed(3)) : 0,
      vectors: [],
    };
  }

  const x0 = Math.max(rad + maxShiftX + 2, Math.floor(w * activeRect[0]));
  const x1 = Math.min(w - rad - maxShiftX - 3, Math.ceil(w * activeRect[2]));
  const y0 = Math.max(rad + maxShiftY + 2, Math.floor(h * activeRect[1]));
  const y1 = Math.min(h - rad - maxShiftY - 3, Math.ceil(h * activeRect[3]));
  const errs = [];
  const vectors = [];
  if (x1 <= x0 + 4 || y1 <= y0 + 4) {
    return { matched: 0, medianMae: 0, p90Mae: 0, vectors };
  }
  const step = Math.max(6, Math.round(Math.sqrt(((x1 - x0) * (y1 - y0)) / maxProbes)));
  for (let y = y0; y <= y1; y += step) {
    for (let x = x0; x <= x1; x += step) {
      let ixx = 0;
      let iyy = 0;
      let ixy = 0;
      for (let py = -rad + 1; py <= rad - 1; py++) {
        for (let px = -rad + 1; px <= rad - 1; px++) {
          const i = (y + py) * w + x + px;
          const gx = 0.5 * (prevPlanes.l[i + 1] - prevPlanes.l[i - 1]);
          const gy = 0.5 * (prevPlanes.l[i + w] - prevPlanes.l[i - w]);
          ixx += gx * gx;
          iyy += gy * gy;
          ixy += gx * gy;
        }
      }
      const nn = (2 * rad - 1) * (2 * rad - 1);
      ixx /= nn;
      iyy /= nn;
      ixy /= nn;
      const lmin = 0.5 * (ixx + iyy - Math.sqrt(Math.max(0, (ixx - iyy) ** 2 + 4 * ixy * ixy)));
      if (lmin < 12) continue;

      let bestSad = Number.POSITIVE_INFINITY;
      let bestDx = 0;
      let bestDy = 0;
      for (let dy = -maxShiftY; dy <= maxShiftY; dy += 2) {
        for (let dx = -maxShiftX; dx <= maxShiftX; dx += 2) {
          const sad = patchSad(x, y, dx, dy, bestSad);
          if (sad < bestSad) {
            bestSad = sad;
            bestDx = dx;
            bestDy = dy;
          }
        }
      }
      const cDx = bestDx;
      const cDy = bestDy;
      for (let dy = cDy - 1; dy <= cDy + 1; dy++) {
        for (let dx = cDx - 1; dx <= cDx + 1; dx++) {
          const sad = patchSad(x, y, dx, dy, bestSad);
          if (sad < bestSad) {
            bestSad = sad;
            bestDx = dx;
            bestDy = dy;
          }
        }
      }
      const mae = bestSad / (3 * cnt);
      // Lai et al. occlusion mask: exclude occluded/disoccluded outlier patches (mae >= 10)
      if (mae < 10.0) {
        errs.push(mae);
        vectors.push({ x, y, dx: bestDx, dy: bestDy, mae });
      }
    }
  }
  return {
    matched: errs.length,
    medianMae: errs.length ? Number(percentile(errs, 0.5).toFixed(3)) : 0,
    p90Mae: errs.length ? Number(percentile(errs, 0.9).toFixed(3)) : 0,
    vectors,
  };
}

/**
 * Evaluates live-WebGL2 480p -> HD upscaling (`lowGpuImg` vs `lowOffImg`) against the live-WebGL2
 * native-HD ground-truth render (`hdRefImg`) of the exact same scene, aligned by detected screen
 * rectangle. Measures true end-to-end PSNR delta, SSIM delta, and native-HD Sobel edge gain.
 */
export function evaluateUpscaleAgainstGroundTruth(
  hdRefImg,
  lowOffImg,
  lowGpuImg,
  roiNorm = [0.1, 0.12, 0.9, 0.88],
) {
  const hdBox = detectRenderedScreenBox(hdRefImg, 0, hdRefImg.width);
  const offBox = detectRenderedScreenBox(lowOffImg, 0, lowOffImg.width);
  const gpuBox = detectRenderedScreenBox(lowGpuImg, 0, lowGpuImg.width);
  const w = hdBox.w;
  const h = hdBox.h;
  const hd = cropAndResizeRect(hdRefImg, hdBox, w, h);
  const off = cropAndResizeRect(lowOffImg, offBox, w, h);
  const gpu = cropAndResizeRect(lowGpuImg, gpuBox, w, h);

  const x0 = clamp(Math.floor(w * roiNorm[0]), 2, w - 3);
  const x1 = clamp(Math.ceil(w * roiNorm[2]), x0 + 4, w - 3);
  const y0 = clamp(Math.floor(h * roiNorm[1]), 2, h - 3);
  const y1 = clamp(Math.ceil(h * roiNorm[3]), y0 + 4, h - 3);

  let mseOff = 0;
  let mseGpu = 0;
  let sumH = 0;
  let sumO = 0;
  let sumG = 0;
  let sumHH = 0;
  let sumOO = 0;
  let sumGG = 0;
  let sumHO = 0;
  let sumHG = 0;
  let n = 0;
  const sobel = (im, x, y) => {
    const gx =
      -lumaAt(im, x - 1, y - 1) +
      lumaAt(im, x + 1, y - 1) -
      2 * lumaAt(im, x - 1, y) +
      2 * lumaAt(im, x + 1, y) -
      lumaAt(im, x - 1, y + 1) +
      lumaAt(im, x + 1, y + 1);
    const gy =
      -lumaAt(im, x - 1, y - 1) -
      2 * lumaAt(im, x, y - 1) -
      lumaAt(im, x + 1, y - 1) +
      lumaAt(im, x - 1, y + 1) +
      2 * lumaAt(im, x, y + 1) +
      lumaAt(im, x + 1, y + 1);
    return Math.hypot(gx, gy);
  };
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const dO = off.rgba[i + c] - hd.rgba[i + c];
        const dG = gpu.rgba[i + c] - hd.rgba[i + c];
        mseOff += dO * dO;
        mseGpu += dG * dG;
      }
      const eH = sobel(hd, x, y);
      const eO = sobel(off, x, y);
      const eG = sobel(gpu, x, y);
      sumH += eH;
      sumO += eO;
      sumG += eG;
      sumHH += eH * eH;
      sumOO += eO * eO;
      sumGG += eG * eG;
      sumHO += eH * eO;
      sumHG += eH * eG;
      n++;
    }
  }
  const psnr = (mse) => (mse <= 1e-6 ? 60 : 10 * Math.log10((255 * 255) / mse));
  const psnrOffVsHdDb = psnr(mseOff / Math.max(1, n * 3));
  const psnrGpuVsHdDb = psnr(mseGpu / Math.max(1, n * 3));
  const corr = (sXY, sX, sY, sXX, sYY) => {
    const cov = sXY - (sX * sY) / n;
    const vx = Math.max(1e-6, sXX - (sX * sX) / n);
    const vy = Math.max(1e-6, sYY - (sY * sY) / n);
    return cov / Math.sqrt(vx * vy);
  };
  const hdEdgeCorrOff = corr(sumHO, sumH, sumO, sumHH, sumOO);
  const hdEdgeCorrGpu = corr(sumHG, sumH, sumG, sumHH, sumGG);
  const ssimOffVsHd = computeRegionSsim(hd, off, roiNorm);
  const ssimGpuVsHd = computeRegionSsim(hd, gpu, roiNorm);
  return {
    psnrOffVsHdDb: Number(psnrOffVsHdDb.toFixed(2)),
    psnrGpuVsHdDb: Number(psnrGpuVsHdDb.toFixed(2)),
    psnrDeltaVsHdDb: Number((psnrGpuVsHdDb - psnrOffVsHdDb).toFixed(3)),
    ssimOffVsHd: Number(ssimOffVsHd.toFixed(4)),
    ssimGpuVsHd: Number(ssimGpuVsHd.toFixed(4)),
    ssimDeltaVsHd: Number((ssimGpuVsHd - ssimOffVsHd).toFixed(4)),
    hdEdgeCorrOff: Number(hdEdgeCorrOff.toFixed(4)),
    hdEdgeCorrGpu: Number(hdEdgeCorrGpu.toFixed(4)),
    hdEdgeCorrDelta: Number((hdEdgeCorrGpu - hdEdgeCorrOff).toFixed(4)),
  };
}

/**
 * Measures real-photo disocclusion quality behind the portrait woman's dark hair/shoulder
 * during 6DoF orbit: scans inward from clean background to locate the exact outer dark
 * silhouette shift between center and orbit views (`y in [0.24, 0.48]` where the adjacent
 * background is bright warm café wall), then checks for dark foreground bleed AND sharp
 * concentric onion-skin banding steps inside the newly uncovered disocclusion strip.
 */
export function measurePortraitDisocclusionBleed(monoImg, orbitImg, side) {
  const mBox = detectRenderedScreenBox(monoImg, 0, monoImg.width);
  const oBox = detectRenderedScreenBox(orbitImg, 0, orbitImg.width);
  const w = mBox.w;
  const h = mBox.h;
  const mono = cropAndResizeRect(monoImg, mBox, w, h);
  const orb = cropAndResizeRect(orbitImg, oBox, w, h);

  const y0 = Math.floor(h * 0.24);
  const y1 = Math.floor(h * 0.48);
  let darkBleedPx = 0;
  let totalPx = 0;
  let lumaDiffSum = 0;
  let stripRows = 0;
  let stripWidthSum = 0;
  const rowMaxSteps = [];

  const findOuterDarkEdge = (im, y, isRight) => {
    // Scan inward from clean outer café background until hitting dark hair/coat (<88 luma)
    if (isRight) {
      for (let x = Math.floor(w * 0.68); x >= Math.floor(w * 0.42); x--) {
        if (lumaAt(im, x, y) < 88 && lumaAt(im, x - 2, y) < 88) return x;
      }
      return -1;
    }
    for (let x = Math.floor(w * 0.32); x <= Math.floor(w * 0.58); x++) {
      if (lumaAt(im, x, y) < 88 && lumaAt(im, x + 2, y) < 88) return x;
    }
    return -1;
  };

  const isRight = side === 'right';
  for (let y = y0; y < y1; y++) {
    const monoEdge = findOuterDarkEdge(mono, y, isRight);
    const orbEdge = findOuterDarkEdge(orb, y, isRight);
    if (monoEdge < 0 || orbEdge < 0) continue;
    let sx0 = 0;
    let sx1 = -1;
    let refX0 = 0;
    let refX1 = 0;
    if (isRight && monoEdge - orbEdge >= 16) {
      sx0 = orbEdge + 12;
      sx1 = monoEdge - 3;
      refX0 = Math.min(w - 24, monoEdge + 12);
      refX1 = Math.min(w - 6, monoEdge + 32);
    } else if (!isRight && orbEdge - monoEdge >= 16) {
      sx0 = monoEdge + 3;
      sx1 = orbEdge - 12;
      refX0 = Math.max(6, monoEdge - 32);
      refX1 = Math.max(24, monoEdge - 12);
    }
    if (sx1 <= sx0 + 4 || refX1 <= refX0 + 4) continue;
    let refLum = 0;
    let refCnt = 0;
    for (let rx = refX0; rx <= refX1; rx++) {
      refLum += lumaAt(orb, rx, y);
      refCnt++;
    }
    refLum /= Math.max(1, refCnt);
    if (refLum < 120) continue;
    stripRows++;
    stripWidthSum += sx1 - sx0 + 1;
    let rowStep = 0;
    for (let x = sx0; x <= sx1; x++) {
      const lum = lumaAt(orb, x, y);
      if (lum < 85) darkBleedPx++;
      lumaDiffSum += Math.abs(lum - refLum);
      if (x > sx0) {
        rowStep = Math.max(rowStep, Math.abs(lum - lumaAt(orb, x - 1, y)));
      }
      totalPx++;
    }
    rowMaxSteps.push(rowStep);
  }
  return {
    stripWidthPx: Number((stripRows > 0 ? stripWidthSum / stripRows : 0).toFixed(1)),
    darkBleedFrac: Number((darkBleedPx / Math.max(1, totalPx)).toFixed(4)),
    bgLumaMae: Number((lumaDiffSum / Math.max(1, totalPx)).toFixed(2)),
    p90BandStepLuma: Number(percentile(rowMaxSteps, 0.9).toFixed(1)),
  };
}

export class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 1;
    this.pending = new Map();
    this.listeners = [];
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}`));
          else p.resolve(msg.result);
        }
      } else if (msg.method) {
        for (const fn of this.listeners) fn(msg);
      }
    });
  }
  ready() {
    return new Promise((res, rej) => {
      this.ws.addEventListener('open', res, { once: true });
      this.ws.addEventListener('error', rej, { once: true });
    });
  }
  onEvent(fn) {
    this.listeners.push(fn);
  }
  send(method, params = {}, sessionId) {
    const id = this.id++;
    const body = { id, method, params };
    if (sessionId) body.sessionId = sessionId;
    this.ws.send(JSON.stringify(body));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject, method }));
  }
  close() {
    this.ws.close();
  }
}
