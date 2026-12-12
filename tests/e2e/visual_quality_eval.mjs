#!/usr/bin/env node
/**
 * Real Example-Media Per-Frame Spatializer & Super-Resolution E2E Evaluator
 *
 * Launches real Chrome with the built MV3 extension and evaluates realistic
 * example images + a real multi-frame H.264 moving-person video (with hard
 * editorial scene cut) frame-by-frame across BOTH spatialization and
 * super-resolution (`off` vs `gpu`):
 *
 *   1. Portrait Person (`portrait_person.jpg`):
 *      - Stereo SBS pop & foreground-vs-background depth separation
 *      - Horizontal parallax orbit (`left` / `right`) exposing real disocclusions
 *      - Silhouette anti-aliasing / sawtooth roughness & seam smoothness
 *      - Super-Resolution acuity gain, anti-ringing safety, color fidelity & edge safety
 *   2. High-Detail Architecture (`architecture_detail.jpg`):
 *      - 3D depth separation (foreground olive tree / column vs distant archway)
 *      - Super-Resolution fine-texture detail gain & zero overshoot ringing
 *   3. Continuous Moving-Person Video (`moving_person.mp4`, all 12 frames):
 *      - Played continuously (`playbackRate = 0.5`, zero `seeked` resets) so real
 *        temporal EMA + GPU crossfade run live across every frame
 *      - Per-frame foreground 3D stereo pop vs background
 *      - Per-frame residual previous-frame outline / ghost detection in the newly
 *        uncovered wake behind the walking person (frames 1..7)
 *      - Frame-0 post-cut residual check on hard editorial cut (frame 8)
 *      - Per-frame silhouette aliasing & live-video SR verification
 *
 * Set `EVAL_SAVE_DIR=/path/to/dir` (or `--save-dir <dir>`) to export full-res
 * rendered screenshots and 2x zoomed silhouette crops for visual inspection.
 */
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '../..');
const distDir = path.join(rootDir, 'dist');
const fixturesDir = path.join(__dirname, 'fixtures');
const publicAssetsDir = path.join(rootDir, 'public', 'assets');
const modelsDir = path.join(rootDir, 'models');

function parseSaveDir() {
  const idx = process.argv.indexOf('--save-dir');
  if (idx >= 0 && process.argv[idx + 1]) {
    return path.resolve(process.argv[idx + 1]);
  }
  return process.env.EVAL_SAVE_DIR ? path.resolve(process.env.EVAL_SAVE_DIR) : null;
}

const SAVE_DIR = parseSaveDir();
if (SAVE_DIR) {
  fs.mkdirSync(SAVE_DIR, { recursive: true });
}

function findChromeBinary() {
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

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function mean(arr) {
  if (!arr.length) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

function percentile(arr, p) {
  if (!arr.length) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * p)));
  return sorted[idx];
}

function decodePngRgba(pngBuffer) {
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

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function encodePngRgba(width, height, rgba) {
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

function saveCropZoom(img, filename, rx0, ry0, rx1, ry1, scale = 2) {
  if (!SAVE_DIR) return;
  const x0 = clamp(Math.floor(img.width * rx0), 0, img.width - 1);
  const y0 = clamp(Math.floor(img.height * ry0), 0, img.height - 1);
  const x1 = clamp(Math.ceil(img.width * rx1), x0 + 1, img.width);
  const y1 = clamp(Math.ceil(img.height * ry1), y0 + 1, img.height);
  const cw = x1 - x0;
  const ch = y1 - y0;
  const outW = cw * scale;
  const outH = ch * scale;
  const out = new Uint8Array(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const sy = y0 + Math.floor(y / scale);
    for (let x = 0; x < outW; x++) {
      const sx = x0 + Math.floor(x / scale);
      const si = (sy * img.width + sx) * 4;
      const di = (y * outW + x) * 4;
      out[di] = img.rgba[si];
      out[di + 1] = img.rgba[si + 1];
      out[di + 2] = img.rgba[si + 2];
      out[di + 3] = 255;
    }
  }
  fs.writeFileSync(path.join(SAVE_DIR, filename), encodePngRgba(outW, outH, out));
}

function lumaAt(img, x, y) {
  const i = (y * img.width + x) * 4;
  return img.rgba[i] * 0.299 + img.rgba[i + 1] * 0.587 + img.rgba[i + 2] * 0.114;
}

/**
 * Detects the active rendered video screen rectangle inside `[xStart, xEnd)` by scanning
 * rows and columns with non-backdrop luminance (>24/255). Ensures normalized video-UV
 * bounding boxes align 1:1 across mono, orbit, and SBS framing regardless of toolbar height.
 */
function detectRenderedScreenBox(img, xStart = 0, xEnd = img.width) {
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

function cropAndResizeRect(img, box, outW, outH) {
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
function sbsRegionStats(img, ex0, ey0, ex1, ey1, inScreenSpace = false) {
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
function estimateHorizontalStereoShiftPx(img, ex0, ey0, ex1, ey1, maxShift = 22) {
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
function measureSilhouetteAliasing(centerImg, shiftedImg, bboxNorm, sbsEye = false, refBboxNorm = bboxNorm) {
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
function evaluateSuperResolution(srOffImg, srOnImg, roiNorm = [0.12, 0.12, 0.88, 0.88]) {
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
function measureRealPhotoStereoAlignment(sbsImg, gridCols = 11, gridRows = 7) {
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
    }
  }
  return {
    matchedProbes: absDys.length,
    verticalDisparityP95Px: Number(percentile(absDys, 0.95).toFixed(2)),
    binocularRivalryMae: Number(percentile(maes, 0.5).toFixed(2)),
    disparityRangePx:
      disps.length > 0 ? Number((percentile(disps, 0.9) - percentile(disps, 0.1)).toFixed(2)) : 0,
  };
}

/**
 * Evaluates live-WebGL2 480p -> HD upscaling (`lowGpuImg` vs `lowOffImg`) against the live-WebGL2
 * native-HD ground-truth render (`hdRefImg`) of the exact same scene, aligned by detected screen
 * rectangle. Measures true end-to-end PSNR delta and native-HD Sobel edge correlation gain.
 */
function evaluateUpscaleAgainstGroundTruth(hdRefImg, lowOffImg, lowGpuImg, roiNorm = [0.1, 0.12, 0.9, 0.88]) {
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
  return {
    psnrOffVsHdDb: Number(psnrOffVsHdDb.toFixed(2)),
    psnrGpuVsHdDb: Number(psnrGpuVsHdDb.toFixed(2)),
    psnrDeltaVsHdDb: Number((psnrGpuVsHdDb - psnrOffVsHdDb).toFixed(3)),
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
function measurePortraitDisocclusionBleed(monoImg, orbitImg, side) {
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

class CdpClient {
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

function makeFixturePageHtml(kind) {
  const mediaTag =
    kind === 'portrait'
      ? '<img id="eval-target" src="/fixtures/portrait_person.jpg" ' +
        'width="960" height="540" alt="Portrait Person" />'
      : kind === 'architecture'
        ? '<img id="eval-target" src="/fixtures/architecture_detail.jpg" ' +
          'width="960" height="540" alt="Architecture Detail" />'
        : kind === 'panorama360'
          ? '<img id="eval-target" src="/fixtures/panorama_360.jpg" width="960" height="480" ' +
            'style="width:960px;height:480px;" alt="360 Equirectangular Panorama" />'
          : kind === 'upscale480p'
            ? '<img id="eval-target" src="/fixtures/arch_480p_crf26.jpg" ' +
              'width="960" height="540" alt="480p Compressed Video Frame" />'
            : '<video id="eval-target" src="/fixtures/moving_person.mp4" ' +
              'width="960" height="540" muted playsinline preload="auto"></video>';
  return `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Auto-Spatializer Visual Quality & SR Eval (${kind})</title>
  <style>
    html, body {
      margin: 0; padding: 0; overflow: hidden; background: #090d16;
      width: 100%; height: 100%; display: flex; align-items: center; justify-content: center;
    }
    img, video { width: 960px; height: 540px; object-fit: cover; display: block; background: #000; }
  </style>
</head>
<body>${mediaTag}</body>
</html>`;
}

async function run() {
  assert(fs.existsSync(path.join(distDir, 'manifest.json')), 'dist/ missing — run npm run build first');
  for (const fn of [
    'portrait_person.jpg',
    'architecture_detail.jpg',
    'moving_person.mp4',
    'moving_person_meta.json',
  ]) {
    assert(fs.existsSync(path.join(fixturesDir, fn)), `Missing fixture: tests/e2e/fixtures/${fn}`);
  }
  assert(
    fs.existsSync(path.join(publicAssetsDir, 'venice_sunrise_ibl.jpg')),
    'Missing 4K 360° fixture: public/assets/venice_sunrise_ibl.jpg',
  );
  const videoMeta = JSON.parse(fs.readFileSync(path.join(fixturesDir, 'moving_person_meta.json'), 'utf8'));
  const chromeBin = findChromeBinary();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-visual-eval-'));

  // Synthesize a real H.264 CRF-26 854x480 compressed frame from architecture_detail.jpg
  // so Case 5 evaluates live WebGL2 480p -> HD upscaling on realistic streaming artifacts.
  const upscale480pFixture = path.join(userDataDir, 'arch_480p_crf26.jpg');
  const upscale480pMp4 = path.join(userDataDir, 'arch_480p_crf26.mp4');
  try {
    execFileSync(
      'ffmpeg',
      [
        '-y',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        path.join(fixturesDir, 'architecture_detail.jpg'),
        '-vf',
        'scale=854:480:flags=area',
        '-c:v',
        'libx264',
        '-crf',
        '26',
        '-pix_fmt',
        'yuv420p',
        '-frames:v',
        '1',
        upscale480pMp4,
      ],
      { stdio: 'ignore' },
    );
    execFileSync(
      'ffmpeg',
      [
        '-y',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        upscale480pMp4,
        '-frames:v',
        '1',
        '-q:v',
        '2',
        upscale480pFixture,
      ],
      { stdio: 'ignore' },
    );
  } catch {
    fs.copyFileSync(path.join(fixturesDir, 'architecture_detail.jpg'), upscale480pFixture);
  }

  const server = http.createServer((req, res) => {
    const reqUrl = (req.url || '/').split('?')[0];
    if (reqUrl.startsWith('/models/')) {
      const file = path.join(modelsDir, path.basename(reqUrl));
      if (fs.existsSync(file)) {
        res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    if (reqUrl.startsWith('/fixtures/')) {
      const base = path.basename(reqUrl);
      const file =
        base === 'panorama_360.jpg'
          ? path.join(publicAssetsDir, 'venice_sunrise_ibl.jpg')
          : base === 'arch_480p_crf26.jpg'
            ? upscale480pFixture
            : path.join(fixturesDir, base);
      if (fs.existsSync(file)) {
        const ext = path.extname(file).toLowerCase();
        const mime =
          ext === '.jpg'
            ? 'image/jpeg'
            : ext === '.mp4'
              ? 'video/mp4'
              : ext === '.json'
                ? 'application/json'
                : 'application/octet-stream';
        const stat = fs.statSync(file);
        const range = req.headers.range;
        if (range) {
          const m = range.match(/bytes=(\d+)-(\d*)/);
          const start = m ? Number(m[1]) : 0;
          const end = m?.[2] ? Number(m[2]) : stat.size - 1;
          res.writeHead(206, {
            'Content-Type': mime,
            'Content-Range': `bytes ${start}-${end}/${stat.size}`,
            'Accept-Ranges': 'bytes',
            'Content-Length': end - start + 1,
          });
          fs.createReadStream(file, { start, end }).pipe(res);
          return;
        }
        res.writeHead(200, {
          'Content-Type': mime,
          'Accept-Ranges': 'bytes',
          'Content-Length': stat.size,
        });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    const kind =
      reqUrl === '/architecture'
        ? 'architecture'
        : reqUrl === '/panorama360'
          ? 'panorama360'
          : reqUrl === '/upscale480p'
            ? 'upscale480p'
            : reqUrl === '/video'
              ? 'video'
              : 'portrait';
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(makeFixturePageHtml(kind));
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  const chrome = spawn(
    chromeBin,
    [
      `--user-data-dir=${userDataDir}`,
      '--remote-debugging-port=0',
      '--enable-unsafe-extension-debugging',
      '--no-first-run',
      '--no-default-browser-check',
      '--window-size=1280,820',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
      '--ignore-gpu-blocklist',
      '--headless=new',
      'about:blank',
    ],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  );

  let wsUrl = '';
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools')), 15000);
    chrome.stderr.on('data', (chunk) => {
      const m = chunk.toString().match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        wsUrl = m[1];
        clearTimeout(timer);
        resolve();
      }
    });
  });

  const cdp = new CdpClient(wsUrl);
  await cdp.ready();

  try {
    const loaded = await cdp.send('Extensions.loadUnpacked', { path: distDir });
    const extId = loaded.id;

    // Configure local cached Depth Anything V2 Q4 model + default settings
    if (fs.existsSync(path.join(modelsDir, 'model_q4.onnx'))) {
      const popupTarget = await cdp.send('Target.createTarget', {
        url: `chrome-extension://${extId}/popup.html`,
      });
      const { sessionId: popupSession } = await cdp.send('Target.attachToTarget', {
        targetId: popupTarget.targetId,
        flatten: true,
      });
      await sleep(350);
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `chrome.storage.local.set({
            settingsVersion: 10,
            depthModel: 'v2-small-q4',
            modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)},
            superResolution: 'gpu',
            comfortMode: false,
            temporalMultiFrame: false
          })`,
          awaitPromise: true,
        },
        popupSession,
      );
      await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });
    }

    const pageTarget = await cdp.send('Target.createTarget', { url: `${baseUrl}/portrait` });
    const { sessionId } = await cdp.send('Target.attachToTarget', {
      targetId: pageTarget.targetId,
      flatten: true,
    });

    const runtimeErrors = [];
    cdp.onEvent((msg) => {
      if (msg.sessionId === sessionId && msg.method === 'Runtime.exceptionThrown') {
        runtimeErrors.push(msg.params.exceptionDetails?.text || 'exception');
      }
    });

    await cdp.send('Page.enable', {}, sessionId);
    await cdp.send('DOM.enable', {}, sessionId);
    await cdp.send('Runtime.enable', {}, sessionId);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 1280, height: 820, deviceScaleFactor: 1, mobile: false },
      sessionId,
    );

    async function navigateAndWaitMedia(route) {
      await cdp.send('Page.navigate', { url: `${baseUrl}${route}` }, sessionId);
      await sleep(350);
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `new Promise((resolve) => {
            const check = () => {
              const el = document.getElementById('eval-target');
              if (!el) return false;
              if (el.tagName === 'IMG') return el.complete && el.naturalWidth > 0;
              if (el.tagName === 'VIDEO') return el.readyState >= 2 && el.videoWidth > 0;
              return false;
            };
            if (check()) return resolve(true);
            const iv = setInterval(() => { if (check()) { clearInterval(iv); resolve(true); } }, 80);
          })`,
          awaitPromise: true,
        },
        sessionId,
      );
      await sleep(900);
    }

    await navigateAndWaitMedia('/portrait');

    async function inspect() {
      const { root } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true }, sessionId);
      const out = { buttons: [], overlay: null };
      const attrs = (n) => {
        const m = {};
        const a = n.attributes || [];
        for (let i = 0; i < a.length; i += 2) m[a[i]] = a[i + 1];
        return m;
      };
      const textOf = (n) => {
        if (n.nodeType === 3) return n.nodeValue || '';
        return (n.children || []).map(textOf).join('');
      };
      const walkOverlay = (n, info) => {
        const m = attrs(n);
        if (m['data-role'] === 'status') info.status = textOf(n).trim();
        if (m['data-role'] === 'preview-mode') info.previewId = n.nodeId;
        if (m['data-role'] === 'sr-mode') info.srModeId = n.nodeId;
        if (m['data-role'] === 'comfort') info.comfortId = n.nodeId;
        if (m['data-role'] === 'canvas') info.canvasId = n.nodeId;
        if (m['data-role'] === 'exit') info.exitId = n.nodeId;
        for (const c of n.children || []) walkOverlay(c, info);
      };
      const walk = (n) => {
        const m = attrs(n);
        if (m['data-auto-spatializer-host'] && n.shadowRoots?.[0]) {
          const walkHost = (hn) => {
            if (hn.nodeName === 'BUTTON') out.buttons.push(hn.nodeId);
            for (const c of hn.children || []) walkHost(c);
          };
          walkHost(n.shadowRoots[0]);
        }
        if (m['data-auto-spatializer-overlay'] && n.shadowRoots?.[0]) {
          out.overlay = {};
          walkOverlay(n.shadowRoots[0], out.overlay);
        }
        for (const c of n.children || []) walk(c);
        for (const sr of n.shadowRoots || []) walk(sr);
      };
      walk(root);
      return out;
    }

    async function scrollElementIntoView(selector) {
      await cdp.send(
        'Runtime.evaluate',
        {
          expression:
            `document.querySelector(${JSON.stringify(selector)})` +
            `.scrollIntoView({ block: 'center', behavior: 'instant' })`,
        },
        sessionId,
      );
      await sleep(350);
    }

    async function clickButtonForElement(selector) {
      await scrollElementIntoView(selector);
      const rectRes = await cdp.send(
        'Runtime.evaluate',
        {
          expression:
            `(() => { const r = document.querySelector(${JSON.stringify(selector)})` +
            `.getBoundingClientRect(); ` +
            'return { left: r.left, top: r.top, right: r.right, bottom: r.bottom }; })()',
          returnByValue: true,
        },
        sessionId,
      );
      const targetRect = rectRes.result.value;
      const st = await inspect();
      let bestBtn = null;
      let bestDist = Number.POSITIVE_INFINITY;
      for (const btnId of st.buttons) {
        try {
          const box = await cdp.send('DOM.getBoxModel', { nodeId: btnId }, sessionId);
          const q = box.model.content;
          const bx = (q[0] + q[4]) / 2;
          const by = (q[1] + q[5]) / 2;
          const inside =
            bx >= targetRect.left - 20 &&
            bx <= targetRect.right + 20 &&
            by >= targetRect.top - 20 &&
            by <= targetRect.bottom + 20;
          const d = Math.hypot(bx - targetRect.right, by - targetRect.top);
          if (inside && d < bestDist) {
            bestDist = d;
            bestBtn = { bx, by };
          }
        } catch {
          // Ignore detached button
        }
      }
      assert(bestBtn, `No 3D button found for ${selector}`);
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x: bestBtn.bx, y: bestBtn.by, button: 'left', clickCount: 1 },
        sessionId,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x: bestBtn.bx, y: bestBtn.by, button: 'left', clickCount: 1 },
        sessionId,
      );
    }

    async function waitForDepthReady() {
      let lastStatus = '(no overlay)';
      for (let i = 0; i < 160; i++) {
        const st = await inspect();
        if (st.overlay?.status) lastStatus = st.overlay.status;
        if (
          st.overlay?.status &&
          ((st.overlay.status.includes('Depth Anything') && st.overlay.status.includes('ms)')) ||
            ((st.overlay.status.includes('WASM') || st.overlay.status.includes('WebGPU')) &&
              st.overlay.status.includes('ms')))
        ) {
          return st.overlay;
        }
        await sleep(250);
      }
      throw new Error(`Timed out waiting for Depth Anything inference (last status: ${lastStatus})`);
    }

    async function setVal(nodeId, value, evName) {
      const { object } = await cdp.send('DOM.resolveNode', { nodeId }, sessionId);
      await cdp.send(
        'Runtime.callFunctionOn',
        {
          objectId: object.objectId,
          functionDeclaration: `function(v, ev) {
            if (this.type === 'checkbox') this.checked = Boolean(v);
            else this.value = String(v);
            this.dispatchEvent(new Event(ev, { bubbles: true }));
          }`,
          arguments: [{ value }, { value: evName }],
        },
        sessionId,
      );
    }

    async function clickNode(nodeId) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId }, sessionId);
      const q = box.model.content;
      const x = (q[0] + q[4]) / 2;
      const y = (q[1] + q[5]) / 2;
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x, y, button: 'left', clickCount: 1 },
        sessionId,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 },
        sessionId,
      );
    }

    async function orbitCanvas(canvasId, dxPx) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId: canvasId }, sessionId);
      const q = box.model.content;
      const cx = (q[0] + q[4]) / 2;
      const cy = (q[1] + q[5]) / 2;
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 },
        sessionId,
      );
      const steps = 6;
      for (let s = 1; s <= steps; s++) {
        await cdp.send(
          'Input.dispatchMouseEvent',
          {
            type: 'mouseMoved',
            x: cx + (dxPx * s) / steps,
            y: cy,
            button: 'left',
            buttons: 1,
          },
          sessionId,
        );
        await sleep(30);
      }
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x: cx + dxPx, y: cy, button: 'left', clickCount: 1 },
        sessionId,
      );
      await sleep(300);
    }

    async function captureCanvas(canvasId, saveName) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId: canvasId }, sessionId);
      const q = box.model.content;
      const { data } = await cdp.send(
        'Page.captureScreenshot',
        {
          format: 'png',
          clip: {
            x: q[0],
            y: q[1],
            width: Math.max(16, q[4] - q[0]),
            height: Math.max(16, q[5] - q[1]),
            scale: 1,
          },
        },
        sessionId,
      );
      const buf = Buffer.from(data, 'base64');
      if (SAVE_DIR && saveName) {
        fs.writeFileSync(path.join(SAVE_DIR, saveName), buf);
      }
      return decodePngRgba(buf);
    }

    // =========================================================================
    // CASE 1: Photorealistic Portrait Person (`portrait_person.jpg`)
    // =========================================================================
    console.log('\n--- Case 1: Portrait Person (3D Pop, Silhouette Anti-Aliasing & SR) ---');
    await clickButtonForElement('#eval-target');
    const ovPortrait = await waitForDepthReady();
    await setVal(ovPortrait.previewId, 'parallax', 'change');
    await sleep(650);

    // Center-eye SR OFF vs SR GPU
    await setVal(ovPortrait.srModeId, 'off', 'change');
    await sleep(250);
    const portraitMonoOff = await captureCanvas(ovPortrait.canvasId, '01_portrait_mono_sr_off.png');

    await setVal(ovPortrait.srModeId, 'gpu', 'change');
    await sleep(250);
    const portraitMonoGpu = await captureCanvas(ovPortrait.canvasId, '02_portrait_mono_sr_gpu.png');

    // Capture SBS stereo (SR OFF & SR GPU) at exact yaw=0, pitch=0 BEFORE orbiting so
    // residual mouse-drag orbit tilt never biases epipolar alignment or silhouette framing.
    await setVal(ovPortrait.previewId, 'sbs', 'change');
    await setVal(ovPortrait.srModeId, 'off', 'change');
    await sleep(300);
    const portraitSbsOff = await captureCanvas(ovPortrait.canvasId, '05_portrait_sbs_sr_off.png');
    await setVal(ovPortrait.srModeId, 'gpu', 'change');
    await sleep(300);
    const portraitSbsGpu = await captureCanvas(ovPortrait.canvasId, '06_portrait_sbs_sr_gpu.png');

    // Switch back to parallax and orbit left & right (+160px / -160px) to expose real disocclusion
    await setVal(ovPortrait.previewId, 'parallax', 'change');
    await sleep(300);
    await orbitCanvas(ovPortrait.canvasId, 160);
    const portraitOrbitR = await captureCanvas(ovPortrait.canvasId, '03_portrait_orbit_right.png');
    await orbitCanvas(ovPortrait.canvasId, -320);
    const portraitOrbitL = await captureCanvas(ovPortrait.canvasId, '04_portrait_orbit_left.png');

    // Export 2x zoomed crops of right/left orbit sleeves and BOTH Left & Right SBS eyes
    saveCropZoom(portraitOrbitR, 'zoom_portrait_orbitR_shoulder.png', 0.25, 0.14, 0.72, 0.76, 2);
    saveCropZoom(portraitOrbitL, 'zoom_portrait_orbitL_sleeve.png', 0.22, 0.16, 0.7, 0.88, 2);
    saveCropZoom(portraitSbsGpu, 'zoom_portrait_sbsL_shoulder.png', 0.12, 0.14, 0.37, 0.76, 2);
    saveCropZoom(portraitSbsGpu, 'zoom_portrait_sbsR_shoulder.png', 0.62, 0.14, 0.87, 0.76, 2);

    // Video-UV normalized silhouette bounds matching the actual portrait coat & hair inside
    // the cropped rendered screen rect (tracking the +/-3.2% 6DoF horizontal orbit parallax).
    const portraitBbox = [0.37, 0.22, 0.63, 0.96];
    const portraitOrbitRBbox = [0.338, 0.22, 0.598, 0.96];
    const portraitOrbitLBbox = [0.402, 0.22, 0.662, 0.96];
    const portraitFgSbs = sbsRegionStats(portraitSbsGpu, 0.36, 0.2, 0.64, 0.85);
    const portraitBgSbs = sbsRegionStats(portraitSbsGpu, 0.08, 0.14, 0.24, 0.7);
    const portraitShiftFg = estimateHorizontalStereoShiftPx(portraitSbsGpu, 0.4, 0.25, 0.6, 0.72);
    const portraitShiftBg = estimateHorizontalStereoShiftPx(portraitSbsGpu, 0.08, 0.16, 0.25, 0.65);
    const portraitStereoAlign = measureRealPhotoStereoAlignment(portraitSbsGpu);
    const portraitDisoccR = measurePortraitDisocclusionBleed(portraitMonoGpu, portraitOrbitR, 'right');
    const portraitDisoccL = measurePortraitDisocclusionBleed(portraitMonoGpu, portraitOrbitL, 'left');

    const portraitAliasOrbitR = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitOrbitR,
      portraitOrbitRBbox,
      false,
      portraitBbox,
    );
    const portraitAliasOrbitL = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitOrbitL,
      portraitOrbitLBbox,
      false,
      portraitBbox,
    );
    const portraitAliasSbsOffL = measureSilhouetteAliasing(
      portraitMonoOff,
      portraitSbsOff,
      portraitBbox,
      'left',
    );
    const portraitAliasSbsOffR = measureSilhouetteAliasing(
      portraitMonoOff,
      portraitSbsOff,
      portraitBbox,
      'right',
    );
    const portraitAliasSbsOff =
      portraitAliasSbsOffL.score <= portraitAliasSbsOffR.score ? portraitAliasSbsOffL : portraitAliasSbsOffR;
    const portraitAliasSbsGpuL = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitSbsGpu,
      portraitBbox,
      'left',
    );
    const portraitAliasSbsGpuR = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitSbsGpu,
      portraitBbox,
      'right',
    );
    const portraitAliasSbsGpu = {
      score: Math.min(portraitAliasSbsGpuL.score, portraitAliasSbsGpuR.score),
      leftEyeScore: portraitAliasSbsGpuL.score,
      rightEyeScore: portraitAliasSbsGpuR.score,
      meanCurvPx: Math.max(portraitAliasSbsGpuL.meanCurvPx, portraitAliasSbsGpuR.meanCurvPx),
      sawtoothFrac: Math.max(portraitAliasSbsGpuL.sawtoothFrac, portraitAliasSbsGpuR.sawtoothFrac),
      interiorTearExcess: Math.max(
        portraitAliasSbsGpuL.interiorTearExcess,
        portraitAliasSbsGpuR.interiorTearExcess,
      ),
      confettiSpeckleExcess: Math.max(
        portraitAliasSbsGpuL.confettiSpeckleExcess,
        portraitAliasSbsGpuR.confettiSpeckleExcess,
      ),
      hardStepExcess: Math.max(portraitAliasSbsGpuL.hardStepExcess, portraitAliasSbsGpuR.hardStepExcess),
      streakTearExcess: Math.max(
        portraitAliasSbsGpuL.streakTearExcess,
        portraitAliasSbsGpuR.streakTearExcess,
      ),
    };
    const portraitSrEval = evaluateSuperResolution(
      portraitMonoOff,
      portraitMonoGpu,
      [0.28, 0.14, 0.72, 0.88],
    );

    const portraitReport = {
      status: ovPortrait.status,
      stereoFgDispMean: Number(portraitFgSbs.mean.toFixed(2)),
      stereoFgDispP90: Number(portraitFgSbs.p90.toFixed(2)),
      stereoBgDispMean: Number(portraitBgSbs.mean.toFixed(2)),
      stereoShiftFgPx: portraitShiftFg.shiftPx,
      stereoShiftBgPx: portraitShiftBg.shiftPx,
      stereoAlignment2D: portraitStereoAlign,
      disocclusionOrbitR: portraitDisoccR,
      disocclusionOrbitL: portraitDisoccL,
      aliasOrbitR: portraitAliasOrbitR,
      aliasOrbitL: portraitAliasOrbitL,
      aliasSbsOff: portraitAliasSbsOff,
      aliasSbsGpu: portraitAliasSbsGpu,
      superResolution: portraitSrEval,
    };
    console.log(JSON.stringify(portraitReport, null, 2));

    await clickNode(ovPortrait.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 2: High-Detail Architecture (`architecture_detail.jpg`)
    // =========================================================================
    console.log('\n--- Case 2: High-Detail Architecture (3D Depth & Super-Resolution) ---');
    await navigateAndWaitMedia('/architecture');
    await clickButtonForElement('#eval-target');
    const ovArch = await waitForDepthReady();
    await setVal(ovArch.previewId, 'parallax', 'change');
    await sleep(650);

    await setVal(ovArch.srModeId, 'off', 'change');
    await sleep(250);
    const archMonoOff = await captureCanvas(ovArch.canvasId, '07_arch_mono_sr_off.png');

    await setVal(ovArch.srModeId, 'gpu', 'change');
    await sleep(250);
    const archMonoGpu = await captureCanvas(ovArch.canvasId, '08_arch_mono_sr_gpu.png');

    await setVal(ovArch.previewId, 'sbs', 'change');
    await sleep(300);
    const archSbsGpu = await captureCanvas(ovArch.canvasId, '09_arch_sbs_sr_gpu.png');

    const archFgTreeSbs = sbsRegionStats(archSbsGpu, 0.08, 0.25, 0.32, 0.88);
    const archFgColSbs = sbsRegionStats(archSbsGpu, 0.74, 0.14, 0.88, 0.88);
    const archBgArchSbs = sbsRegionStats(archSbsGpu, 0.44, 0.28, 0.6, 0.62);
    const archStereoAlign = measureRealPhotoStereoAlignment(archSbsGpu);
    const archSrEval = evaluateSuperResolution(archMonoOff, archMonoGpu, [0.1, 0.12, 0.9, 0.88]);

    const archReport = {
      status: ovArch.status,
      fgTreeDispMean: Number(archFgTreeSbs.mean.toFixed(2)),
      fgColumnDispMean: Number(archFgColSbs.mean.toFixed(2)),
      bgArchwayDispMean: Number(archBgArchSbs.mean.toFixed(2)),
      stereoAlignment2D: archStereoAlign,
      superResolution: archSrEval,
    };
    console.log(JSON.stringify(archReport, null, 2));

    await clickNode(ovArch.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 3: 4K 360° Equirectangular Image (`venice_sunrise_ibl.jpg`, 4096x2048 2:1)
    // =========================================================================
    console.log('\n--- Case 3: 4K 360° Equirectangular Image (2:1 Framing, 3D Depth, Orbit & SR) ---');
    await navigateAndWaitMedia('/panorama360');
    await clickButtonForElement('#eval-target');
    const ovPano360 = await waitForDepthReady();
    await setVal(ovPano360.previewId, 'parallax', 'change');
    await sleep(650);

    await setVal(ovPano360.srModeId, 'off', 'change');
    await sleep(250);
    const panoMonoOff = await captureCanvas(ovPano360.canvasId, '09a_pano360_mono_sr_off.png');

    await setVal(ovPano360.srModeId, 'gpu', 'change');
    await sleep(250);
    const panoMonoGpu = await captureCanvas(ovPano360.canvasId, '09b_pano360_mono_sr_gpu.png');

    // Orbit right/left across the 2:1 panoramic landmark (Doge's Palace & column vs sunrise sky)
    await orbitCanvas(ovPano360.canvasId, 160);
    const panoOrbitR = await captureCanvas(ovPano360.canvasId, '09c_pano360_orbit_right.png');
    await orbitCanvas(ovPano360.canvasId, -320);
    const panoOrbitL = await captureCanvas(ovPano360.canvasId, '09d_pano360_orbit_left.png');
    await orbitCanvas(ovPano360.canvasId, 160);

    await setVal(ovPano360.previewId, 'sbs', 'change');
    await sleep(300);
    const panoSbsGpu = await captureCanvas(ovPano360.canvasId, '09e_pano360_sbs_sr_gpu.png');
    saveCropZoom(panoOrbitR, 'zoom_pano360_orbitR_palace.png', 0.12, 0.22, 0.56, 0.68, 2);

    // Measure 3D depth separation: foreground cobblestone ground & Doge's Palace vs distant sunrise sky
    const panoGroundSbs = sbsRegionStats(panoSbsGpu, 0.16, 0.58, 0.84, 0.78);
    const panoPalaceSbs = sbsRegionStats(panoSbsGpu, 0.2, 0.32, 0.44, 0.54);
    const panoSkySbs = sbsRegionStats(panoSbsGpu, 0.52, 0.22, 0.78, 0.36);
    const panoShiftGround = estimateHorizontalStereoShiftPx(panoSbsGpu, 0.25, 0.58, 0.75, 0.76);
    const panoShiftPalace = estimateHorizontalStereoShiftPx(panoSbsGpu, 0.22, 0.34, 0.43, 0.52);
    const panoShiftSky = estimateHorizontalStereoShiftPx(panoSbsGpu, 0.52, 0.24, 0.78, 0.38);

    // Measure orbit parallax pixel difference between left & right orbit angles
    let panoOrbitDiffSum = 0;
    let panoOrbitDiffCnt = 0;
    const poX0 = Math.floor(panoOrbitR.width * 0.15);
    const poX1 = Math.ceil(panoOrbitR.width * 0.85);
    const poY0 = Math.floor(panoOrbitR.height * 0.28);
    const poY1 = Math.ceil(panoOrbitR.height * 0.74);
    for (let y = poY0; y < poY1; y += 2) {
      for (let x = poX0; x < poX1; x += 2) {
        const idx = (y * panoOrbitR.width + x) * 4;
        panoOrbitDiffSum +=
          (Math.abs(panoOrbitR.rgba[idx] - panoOrbitL.rgba[idx]) +
            Math.abs(panoOrbitR.rgba[idx + 1] - panoOrbitL.rgba[idx + 1]) +
            Math.abs(panoOrbitR.rgba[idx + 2] - panoOrbitL.rgba[idx + 2])) /
          3;
        panoOrbitDiffCnt++;
      }
    }
    const panoOrbitMae = panoOrbitDiffSum / Math.max(1, panoOrbitDiffCnt);
    const panoSrEval = evaluateSuperResolution(panoMonoOff, panoMonoGpu, [0.14, 0.28, 0.86, 0.76]);

    const pano360Report = {
      status: ovPano360.status,
      groundDispMean: Number(panoGroundSbs.mean.toFixed(2)),
      palaceDispMean: Number(panoPalaceSbs.mean.toFixed(2)),
      skyDispMean: Number(panoSkySbs.mean.toFixed(2)),
      shiftGroundPx: panoShiftGround.shiftPx,
      shiftPalacePx: panoShiftPalace.shiftPx,
      shiftSkyPx: panoShiftSky.shiftPx,
      orbitParallaxMae: Number(panoOrbitMae.toFixed(2)),
      superResolution: panoSrEval,
    };
    console.log(JSON.stringify(pano360Report, null, 2));

    await clickNode(ovPano360.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 4: Real Moving-Person Video (`moving_person.mp4`, ALL 12 frames)
    // =========================================================================
    console.log('\n--- Case 4: Moving-Person Video (Every-Frame Spatial, Ghost & SR Eval) ---');
    await navigateAndWaitMedia('/video');
    // Kick hardware/software decoder so frame 0 is guaranteed painted before entering 3D
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(async () => {
          const v = document.getElementById('eval-target');
          v.loop = false;
          v.muted = true;
          v.playbackRate = 0.25;
          await v.play();
          await new Promise((r) => setTimeout(r, 120));
          v.pause();
          v.currentTime = 0.02;
          await new Promise((r) => setTimeout(r, 120));
        })()`,
        awaitPromise: true,
      },
      sessionId,
    );
    await clickButtonForElement('#eval-target');
    const ovVideo = await waitForDepthReady();
    // Keep paused at frame 0 to measure clean mono SR OFF vs GPU on frame 0
    await cdp.send(
      'Runtime.evaluate',
      {
        expression:
          "(() => { const v = document.getElementById('eval-target'); " +
          'v.pause(); v.currentTime = 0.02; })()',
      },
      sessionId,
    );
    await setVal(ovVideo.previewId, 'parallax', 'change');
    await setVal(ovVideo.srModeId, 'off', 'change');
    await sleep(650);
    const vidF0MonoOff = await captureCanvas(ovVideo.canvasId, '10_video_f0_mono_sr_off.png');
    await setVal(ovVideo.srModeId, 'gpu', 'change');
    await sleep(300);
    const vidF0MonoGpu = await captureCanvas(ovVideo.canvasId, '11_video_f0_mono_sr_gpu.png');
    const videoSrEval = evaluateSuperResolution(vidF0MonoOff, vidF0MonoGpu, [0.14, 0.14, 0.86, 0.86]);

    // Switch to SBS and start continuous playback from t=0 across ALL 12 frames (0..11)
    // with ZERO seeked events so live temporal EMA + GPU crossfade run realistically.
    // Capture raw PNGs live without blocking on CPU analysis, then evaluate every frame!
    await setVal(ovVideo.previewId, 'sbs', 'change');
    await sleep(350);
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(() => {
          const v = document.getElementById('eval-target');
          v.playbackRate = 0.28; // ~1.78s per 0.5s frame -> fresh WASM depth on every single frame!
          return v.play();
        })()`,
        awaitPromise: true,
      },
      sessionId,
    );

    const capturedFrames = [];
    let lastCapturedFrameIdx = -1;
    const totalFrames = videoMeta.frames.length;
    const deadline = Date.now() + 240_000;

    while (capturedFrames.length < totalFrames && Date.now() < deadline) {
      const timeRes = await cdp.send(
        'Runtime.evaluate',
        {
          expression: `(() => {
            const v = document.getElementById('eval-target');
            return { t: v.currentTime, ended: v.ended, paused: v.paused };
          })()`,
          returnByValue: true,
        },
        sessionId,
      );
      const { t, ended } = timeRes.result.value;
      const frameIdx = clamp(Math.floor(t * videoMeta.fps + 0.02), 0, totalFrames - 1);

      if (frameIdx > lastCapturedFrameIdx) {
        // Let live playback run ~250ms into this 1.78s frame window (0.07s video time — never
        // crossing the next 0.5s frame/scene-cut boundary!), pause strictly inside this frame,
        // wait ~450ms for the in-flight WASM depth of THIS exact frame to settle, then snapshot.
        await sleep(250);
        await cdp.send(
          'Runtime.evaluate',
          { expression: `document.getElementById('eval-target').pause()` },
          sessionId,
        );
        await sleep(450);
        const sbsFrame = await captureCanvas(
          ovVideo.canvasId,
          `video_frame_${String(frameIdx).padStart(2, '0')}_sbs.png`,
        );
        capturedFrames.push({ frameIdx, sbsFrame });
        lastCapturedFrameIdx = frameIdx;
        if (frameIdx < totalFrames - 1 && !ended) {
          await cdp.send(
            'Runtime.evaluate',
            { expression: `document.getElementById('eval-target').play()`, awaitPromise: true },
            sessionId,
          );
        }
      }

      if (ended && capturedFrames.length >= totalFrames - 1) {
        break;
      }
      await sleep(50);
    }

    await clickNode(ovVideo.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 5: Compressed 480p -> HD Video Upscaling Fidelity & Anti-Ringing
    // =========================================================================
    console.log('\n--- Case 5: Compressed 480p -> HD Upscaling Quality & Anti-Ringing ---');
    await navigateAndWaitMedia('/upscale480p');
    await clickButtonForElement('#eval-target');
    const ovUp480 = await waitForDepthReady();
    await setVal(ovUp480.previewId, 'parallax', 'change');
    await sleep(450);

    await setVal(ovUp480.srModeId, 'off', 'change');
    await sleep(250);
    const up480MonoOff = await captureCanvas(ovUp480.canvasId, '12_upscale480p_sr_off.png');

    await setVal(ovUp480.srModeId, 'gpu', 'change');
    await sleep(250);
    const up480MonoGpu = await captureCanvas(ovUp480.canvasId, '13_upscale480p_sr_gpu.png');
    const upscale480pSrEval = evaluateSuperResolution(up480MonoOff, up480MonoGpu, [0.1, 0.12, 0.9, 0.88]);
    const upscale480pVsHd = evaluateUpscaleAgainstGroundTruth(
      archMonoOff,
      up480MonoOff,
      up480MonoGpu,
      [0.1, 0.12, 0.9, 0.88],
    );
    console.log(
      JSON.stringify(
        {
          status: ovUp480.status,
          superResolution480p: upscale480pSrEval,
          groundTruthVsNativeHd: upscale480pVsHd,
        },
        null,
        2,
      ),
    );

    await clickNode(ovUp480.exitId);

    // Now evaluate every captured frame cleanly offline (zero playback timing skew)
    const frameByIdx = new Map(capturedFrames.map((f) => [f.frameIdx, f.sbsFrame]));
    const settledPostCutFrame = frameByIdx.get(totalFrames - 1) ?? null;
    const perFrameResults = [];
    for (const { frameIdx, sbsFrame } of capturedFrames) {
      const fMeta = videoMeta.frames[frameIdx];
      const [bx0, by0, bx1, by1] = fMeta.personBboxNorm;
      const fgStats = sbsRegionStats(
        sbsFrame,
        clamp(bx0 + 0.03, 0.05, 0.9),
        clamp(by0 + 0.08, 0.08, 0.85),
        clamp(bx1 - 0.03, 0.1, 0.95),
        clamp(by1 - 0.08, 0.15, 0.94),
        true,
      );
      const bgX0 = bx0 > 0.42 ? 0.08 : 0.78;
      const bgX1 = bx0 > 0.42 ? 0.22 : 0.92;
      const bgStats = sbsRegionStats(sbsFrame, bgX0, 0.16, bgX1, 0.65, true);

      let wakeDispMean = null;
      let wakeGhostRatio = null;
      if (frameIdx >= 1 && frameIdx <= 7) {
        const prevBox = videoMeta.frames[frameIdx - 1].personBboxNorm;
        const wakeX0 = clamp(prevBox[0] + 0.005, 0.04, 0.9);
        const wakeX1 = clamp(bx0 - 0.008, wakeX0 + 0.02, 0.94);
        if (wakeX1 > wakeX0 + 0.015) {
          const wakeStats = sbsRegionStats(sbsFrame, wakeX0, 0.16, wakeX1, 0.82, true);
          // Compare the wake against the EXACT SAME background ROI in a person-free frame
          // (Frame 7 for left-half wakes, Frame 0 for right-half wakes) so genuine static 3D
          // scenery depth (e.g. foreground olive tree) is never miscounted as ghosting.
          const staticBgRef = frameIdx <= 5 ? frameByIdx.get(7) : frameByIdx.get(0);
          const baselineMean = staticBgRef
            ? sbsRegionStats(staticBgRef, wakeX0, 0.16, wakeX1, 0.82, true).mean
            : bgStats.mean;
          wakeDispMean = Number(wakeStats.mean.toFixed(2));
          const excess = Math.max(0, wakeStats.mean - baselineMean);
          wakeGhostRatio = Number((excess / Math.max(1.5, fgStats.mean)).toFixed(3));
        }
        if (frameIdx === 4) {
          saveCropZoom(sbsFrame, 'zoom_video_f04_sbsL_person.png', 0.12, 0.05, 0.44, 0.9, 2);
        }
      }

      let postCutGhostRatio = null;
      if (fMeta.sceneCut) {
        const oldBox = videoMeta.frames[frameIdx - 1].personBboxNorm;
        const cutX0 = clamp(oldBox[0] + 0.02, 0.65, 0.9);
        const cutX1 = clamp(oldBox[2] - 0.02, 0.72, 0.94);
        const oldRightStats = sbsRegionStats(sbsFrame, cutX0, 0.16, cutX1, 0.78, true);
        const settledCutMean = settledPostCutFrame
          ? sbsRegionStats(settledPostCutFrame, cutX0, 0.16, cutX1, 0.78, true).mean
          : bgStats.mean;
        postCutGhostRatio = Number(
          (Math.max(0, oldRightStats.mean - settledCutMean) / Math.max(1.5, fgStats.mean)).toFixed(3),
        );
      }

      const aliasRefImg = fMeta.scene === 'cafe_portrait' ? portraitMonoGpu : vidF0MonoGpu;
      const aliasRefBbox =
        fMeta.scene === 'cafe_portrait' ? fMeta.personBboxNorm : videoMeta.frames[0].personBboxNorm;
      const frameAliasL = measureSilhouetteAliasing(
        aliasRefImg,
        sbsFrame,
        fMeta.personBboxNorm,
        'left',
        aliasRefBbox,
      );
      const frameAliasR = measureSilhouetteAliasing(
        aliasRefImg,
        sbsFrame,
        fMeta.personBboxNorm,
        'right',
        aliasRefBbox,
      );
      const frameAlias = {
        score: Math.min(frameAliasL.score, frameAliasR.score),
        meanCurvPx: Math.max(frameAliasL.meanCurvPx, frameAliasR.meanCurvPx),
        sawtoothFrac: Math.max(frameAliasL.sawtoothFrac, frameAliasR.sawtoothFrac),
        interiorTearExcess: Math.max(frameAliasL.interiorTearExcess, frameAliasR.interiorTearExcess),
      };

      perFrameResults.push({
        frame: frameIdx,
        scene: fMeta.scene,
        sceneCut: fMeta.sceneCut,
        fgDispMean: Number(fgStats.mean.toFixed(2)),
        fgDispP90: Number(fgStats.p90.toFixed(2)),
        bgDispMean: Number(bgStats.mean.toFixed(2)),
        wakeDispMean,
        wakeGhostRatio,
        postCutGhostRatio,
        aliasScore: frameAlias.score,
        meanCurvPx: frameAlias.meanCurvPx,
        sawtoothFrac: frameAlias.sawtoothFrac,
        interiorTearExcess: frameAlias.interiorTearExcess,
      });
    }

    // =========================================================================
    // AGGREGATE REAL SCORES (0..100) & REGRESSION GATES
    // =========================================================================
    const wakeRatios = perFrameResults.map((r) => r.wakeGhostRatio).filter((v) => typeof v === 'number');
    const maxWakeGhostRatio = wakeRatios.length ? Math.max(...wakeRatios) : 0;
    const meanWakeGhostRatio = mean(wakeRatios);
    const cutFrame = perFrameResults.find((r) => r.sceneCut);
    const postCutGhostRatio = cutFrame?.postCutGhostRatio ?? 0;

    // 1. Stereo Pop & 3D Depth Fidelity (20%)
    // Note: in SBS stereo, closer foreground objects shift LEFT in the right eye (x_R < x_L),
    // so positive 3D pop-out corresponds to `stereoShiftFgPx < stereoShiftBgPx`!
    const stereoFgChecks = [
      portraitFgSbs.mean,
      archFgTreeSbs.mean,
      panoPalaceSbs.mean,
      ...perFrameResults.map((r) => r.fgDispMean),
    ];
    const minFgDisp = Math.min(...stereoFgChecks);
    const stereoScore = clamp(
      100 -
        clamp((2.2 - portraitFgSbs.mean) * 20, 0, 35) -
        clamp((1.8 - minFgDisp) * 25, 0, 35) -
        (portraitShiftFg.shiftPx >= portraitShiftBg.shiftPx ? 25 : 0) -
        (panoShiftGround.shiftPx > panoShiftSky.shiftPx ? 15 : 0) -
        (panoOrbitMae < 3.5 ? 15 : 0),
      0,
      100,
    );

    // 2. Silhouette Anti-Aliasing & Seam Smoothness (25%)
    const videoAliasMean = mean(perFrameResults.map((r) => r.aliasScore));
    const silhouetteScore = clamp(
      portraitAliasOrbitR.score * 0.3 +
        portraitAliasOrbitL.score * 0.3 +
        portraitAliasSbsGpu.score * 0.2 +
        videoAliasMean * 0.2,
      0,
      100,
    );

    // 3. Per-Frame Moving-Video Residual Ghost & Scene-Cut Cleanliness (25%)
    const ghostScore = clamp(
      100 -
        clamp((meanWakeGhostRatio - 0.15) * 110, 0, 45) -
        clamp((maxWakeGhostRatio - 0.35) * 80, 0, 30) -
        clamp((postCutGhostRatio - 0.2) * 100, 0, 30),
      0,
      100,
    );

    // 4. Super-Resolution Real Quality Score (20%, including 480p -> HD upscaling gate)
    const srAliasDelta = Math.max(0, portraitAliasSbsOff.score - portraitAliasSbsGpu.score);
    const srScore = clamp(
      portraitSrEval.score * 0.2 +
        archSrEval.score * 0.2 +
        panoSrEval.score * 0.2 +
        videoSrEval.score * 0.15 +
        upscale480pSrEval.score * 0.25 -
        clamp((srAliasDelta - 4) * 3, 0, 20),
      0,
      100,
    );

    // 5. Runtime Stability & Frame Coverage (10%)
    const coverageRatio = perFrameResults.length / totalFrames;
    const stabilityScore = clamp(
      (runtimeErrors.length === 0 ? 100 : 0) - clamp((1 - coverageRatio) * 100, 0, 50),
      0,
      100,
    );

    const overallScore = Number(
      (
        stereoScore * 0.18 +
        silhouetteScore * 0.38 +
        ghostScore * 0.2 +
        srScore * 0.16 +
        stabilityScore * 0.08
      ).toFixed(1),
    );
    const grade =
      overallScore >= 95
        ? 'A+'
        : overallScore >= 90
          ? 'A'
          : overallScore >= 85
            ? 'B+'
            : overallScore >= 80
              ? 'B'
              : overallScore >= 70
                ? 'C'
                : 'F';

    console.log('\n--- Per-Frame Moving-Person Video Breakdown ---');
    console.table(perFrameResults);

    const finalReport = {
      overallScore,
      grade,
      savedDir: SAVE_DIR,
      dimensions: {
        stereoPopFidelity: Number(stereoScore.toFixed(1)),
        silhouetteAntiAliasing: Number(silhouetteScore.toFixed(1)),
        movingGhostAndCutCleanliness: Number(ghostScore.toFixed(1)),
        superResolutionQuality: Number(srScore.toFixed(1)),
        runtimeStability: Number(stabilityScore.toFixed(1)),
      },
      summaryMetrics: {
        framesEvaluated: `${perFrameResults.length}/${totalFrames}`,
        runtimeErrors: runtimeErrors.length,
        portraitSrAcuityGain: portraitSrEval.acuityGain,
        archSrAcuityGain: archSrEval.acuityGain,
        pano360SrAcuityGain: panoSrEval.acuityGain,
        pano360OrbitParallaxMae: Number(panoOrbitMae.toFixed(2)),
        pano360PalaceDispMean: Number(panoPalaceSbs.mean.toFixed(2)),
        videoSrAcuityGain: videoSrEval.acuityGain,
        upscale480pSrAcuityGain: upscale480pSrEval.acuityGain,
        upscale480pSrRingingFrac: upscale480pSrEval.ringingFrac,
        upscale480pPsnrOffVsHdDb: upscale480pVsHd.psnrOffVsHdDb,
        upscale480pPsnrGpuVsHdDb: upscale480pVsHd.psnrGpuVsHdDb,
        upscale480pPsnrDeltaVsHdDb: upscale480pVsHd.psnrDeltaVsHdDb,
        upscale480pHdEdgeCorrDelta: upscale480pVsHd.hdEdgeCorrDelta,
        portraitStereoVerticalP95Px: portraitStereoAlign.verticalDisparityP95Px,
        portraitBinocularRivalryMae: portraitStereoAlign.binocularRivalryMae,
        archStereoVerticalP95Px: archStereoAlign.verticalDisparityP95Px,
        archBinocularRivalryMae: archStereoAlign.binocularRivalryMae,
        portraitDisoccDarkBleedFrac: Math.max(portraitDisoccR.darkBleedFrac, portraitDisoccL.darkBleedFrac),
        portraitDisoccRightBandStepP90: portraitDisoccR.p90BandStepLuma,
        portraitSbsLeftScore: portraitAliasSbsGpu.leftEyeScore,
        portraitSbsRightScore: portraitAliasSbsGpu.rightEyeScore,
        maxSrRingingFrac: Math.max(
          portraitSrEval.ringingFrac,
          archSrEval.ringingFrac,
          panoSrEval.ringingFrac,
          videoSrEval.ringingFrac,
          upscale480pSrEval.ringingFrac,
        ),
        portraitOrbitMeanCurvPx: Number(
          ((portraitAliasOrbitR.meanCurvPx + portraitAliasOrbitL.meanCurvPx) / 2).toFixed(3),
        ),
        portraitOrbitSawtoothFrac: Number(
          ((portraitAliasOrbitR.sawtoothFrac + portraitAliasOrbitL.sawtoothFrac) / 2).toFixed(3),
        ),
        portraitOrbitAliasExcessRatio: Number(
          ((portraitAliasOrbitR.aliasExcessRatio + portraitAliasOrbitL.aliasExcessRatio) / 2).toFixed(3),
        ),
        maxPortraitStreakTearExcess: Number(
          Math.max(portraitAliasOrbitR.streakTearExcess, portraitAliasOrbitL.streakTearExcess).toFixed(3),
        ),
        maxPortraitInteriorTearExcess: Number(
          Math.max(
            portraitAliasOrbitR.interiorTearExcess,
            portraitAliasOrbitL.interiorTearExcess,
            portraitAliasSbsGpu.interiorTearExcess,
          ).toFixed(3),
        ),
        maxPortraitDetachedArcExcess: Number(
          Math.max(portraitAliasOrbitR.detachedArcExcess, portraitAliasOrbitL.detachedArcExcess).toFixed(3),
        ),
        meanVideoInteriorTearExcess: Number(
          mean(perFrameResults.map((r) => r.interiorTearExcess)).toFixed(3),
        ),
        maxPortraitConfettiExcess: Number(
          Math.max(
            portraitAliasOrbitR.confettiSpeckleExcess,
            portraitAliasOrbitL.confettiSpeckleExcess,
            portraitAliasSbsGpu.confettiSpeckleExcess,
          ).toFixed(3),
        ),
        maxPortraitHardStepExcess: Number(
          Math.max(
            portraitAliasOrbitR.hardStepExcess,
            portraitAliasOrbitL.hardStepExcess,
            portraitAliasSbsGpu.hardStepExcess,
          ).toFixed(3),
        ),
        maxPortraitSpikeExcess: Number(
          Math.max(
            portraitAliasOrbitR.spikeProtrusionExcess,
            portraitAliasOrbitL.spikeProtrusionExcess,
          ).toFixed(3),
        ),
        minVideoAliasScore: Number(Math.min(...perFrameResults.map((r) => r.aliasScore)).toFixed(1)),
        meanWakeGhostRatio: Number(meanWakeGhostRatio.toFixed(3)),
        maxWakeGhostRatio: Number(maxWakeGhostRatio.toFixed(3)),
        postCutGhostRatio: Number(postCutGhostRatio.toFixed(3)),
      },
    };

    console.log('\n=== REAL EXAMPLE-MEDIA PER-FRAME VISUAL QUALITY & SR SCORE ===');
    console.log(JSON.stringify(finalReport, null, 2));

    // Hard Regression Gates
    assert.equal(runtimeErrors.length, 0, `Runtime errors: ${runtimeErrors.join('; ')}`);
    assert(
      perFrameResults.length >= Math.floor(totalFrames * 0.85),
      `Too few video frames evaluated: ${perFrameResults.length}/${totalFrames}`,
    );
    assert(
      portraitFgSbs.mean >= 1.5 && archFgTreeSbs.mean >= 1.5 && panoPalaceSbs.mean >= 1.5,
      `Stereo 3D pop too weak (portrait=${portraitFgSbs.mean.toFixed(2)}, ` +
        `arch=${archFgTreeSbs.mean.toFixed(2)}, pano360=${panoPalaceSbs.mean.toFixed(2)})`,
    );
    assert(
      panoOrbitMae >= 3.5,
      `360° panorama orbit parallax too weak (mae=${panoOrbitMae.toFixed(2)} < 3.5)`,
    );
    assert(
      portraitSrEval.acuityGain >= 1.02 &&
        archSrEval.acuityGain >= 1.05 &&
        panoSrEval.acuityGain >= 1.03 &&
        videoSrEval.acuityGain >= 1.04 &&
        upscale480pSrEval.acuityGain >= 1.05,
      `Super-Resolution failed to sharpen details (portrait=${portraitSrEval.acuityGain}, ` +
        `arch=${archSrEval.acuityGain}, pano360=${panoSrEval.acuityGain}, ` +
        `video=${videoSrEval.acuityGain}, upscale480p=${upscale480pSrEval.acuityGain})`,
    );
    assert(
      Math.max(
        portraitSrEval.ringingFrac,
        archSrEval.ringingFrac,
        panoSrEval.ringingFrac,
        videoSrEval.ringingFrac,
        upscale480pSrEval.ringingFrac,
      ) < 0.01,
      'Super-Resolution exceeded 1% anti-ringing overshoot limit',
    );
    assert(
      upscale480pSrEval.colorBias < 1.2,
      `480p -> HD upscaling color bias too high (${upscale480pSrEval.colorBias} >= 1.2)`,
    );
    assert(
      upscale480pVsHd.psnrGpuVsHdDb >= 24.0 &&
        upscale480pVsHd.psnrDeltaVsHdDb >= -0.25 &&
        upscale480pVsHd.hdEdgeCorrDelta >= 0.0,
      `480p -> HD live ground-truth fidelity failed (psnrGpu=${upscale480pVsHd.psnrGpuVsHdDb}dB, ` +
        `delta=${upscale480pVsHd.psnrDeltaVsHdDb}dB, edgeCorrDelta=${upscale480pVsHd.hdEdgeCorrDelta})`,
    );
    assert(
      portraitStereoAlign.matchedProbes >= 6 &&
        portraitStereoAlign.verticalDisparityP95Px <= 1.0 &&
        portraitStereoAlign.binocularRivalryMae < 12.0,
      `Portrait 2D stereo alignment/rivalry failed (matches=${portraitStereoAlign.matchedProbes}, ` +
        `p95|dy|=${portraitStereoAlign.verticalDisparityP95Px}px, ` +
        `rivalryMae=${portraitStereoAlign.binocularRivalryMae})`,
    );
    assert(
      archStereoAlign.matchedProbes >= 8 &&
        archStereoAlign.verticalDisparityP95Px <= 1.0 &&
        archStereoAlign.binocularRivalryMae < 12.0,
      `Architecture 2D stereo alignment/rivalry failed (matches=${archStereoAlign.matchedProbes}, ` +
        `p95|dy|=${archStereoAlign.verticalDisparityP95Px}px, ` +
        `rivalryMae=${archStereoAlign.binocularRivalryMae})`,
    );
    assert(
      portraitDisoccR.stripWidthPx >= 15 &&
        portraitDisoccR.darkBleedFrac < 0.08 &&
        portraitDisoccR.p90BandStepLuma < 28,
      `Portrait right-orbit disocclusion bleed/banding too high ` +
        `(width=${portraitDisoccR.stripWidthPx}px, darkBleed=${portraitDisoccR.darkBleedFrac}, ` +
        `bandStepP90=${portraitDisoccR.p90BandStepLuma})`,
    );
    assert(
      silhouetteScore >= 82,
      `Silhouette anti-aliasing score too low (${silhouetteScore.toFixed(1)} < 82)`,
    );
    assert(
      Math.max(portraitAliasOrbitR.streakTearExcess, portraitAliasOrbitL.streakTearExcess) < 1.28,
      `Rim comb-streak/slit tear exceeded limit (R=${portraitAliasOrbitR.streakTearExcess}, ` +
        `L=${portraitAliasOrbitL.streakTearExcess})`,
    );
    assert(
      Math.max(
        portraitAliasOrbitR.interiorTearExcess,
        portraitAliasOrbitL.interiorTearExcess,
        portraitAliasSbsGpu.interiorTearExcess,
      ) < 1.38,
      `Interior foreground body/face tear exceeded limit (R=${portraitAliasOrbitR.interiorTearExcess}, ` +
        `L=${portraitAliasOrbitL.interiorTearExcess}, SBS=${portraitAliasSbsGpu.interiorTearExcess})`,
    );
    assert(
      Math.max(portraitAliasOrbitR.detachedArcExcess, portraitAliasOrbitL.detachedArcExcess) < 1.45,
      `Detached Layer-0 floating ghost-arc tear exceeded limit ` +
        `(R=${portraitAliasOrbitR.detachedArcExcess}, L=${portraitAliasOrbitL.detachedArcExcess})`,
    );
    assert(
      mean(perFrameResults.map((r) => r.interiorTearExcess)) < 1.45,
      `Moving-video interior body tear exceeded limit ` +
        `(mean=${mean(perFrameResults.map((r) => r.interiorTearExcess)).toFixed(3)})`,
    );
    assert(
      Math.max(
        portraitAliasOrbitR.confettiSpeckleExcess,
        portraitAliasOrbitL.confettiSpeckleExcess,
        portraitAliasSbsGpu.confettiSpeckleExcess,
      ) < 1.4,
      `Outline confetti speckle exceeded limit (R=${portraitAliasOrbitR.confettiSpeckleExcess}, ` +
        `L=${portraitAliasOrbitL.confettiSpeckleExcess}, SBS=${portraitAliasSbsGpu.confettiSpeckleExcess})`,
    );
    assert(
      Math.max(portraitAliasOrbitR.spikeProtrusionExcess, portraitAliasOrbitL.spikeProtrusionExcess) < 1.55,
      `Mesh-triangle sawtooth spike protrusion exceeded limit ` +
        `(R=${portraitAliasOrbitR.spikeProtrusionExcess}, L=${portraitAliasOrbitL.spikeProtrusionExcess})`,
    );
    assert(ghostScore >= 75, `Moving-video residual ghost score too low (${ghostScore.toFixed(1)} < 75)`);
    assert(overallScore >= 82, `Overall visual quality score ${overallScore} < 82`);

    console.log(`[VISUAL QUALITY & SR EVAL PASSED: ${overallScore}/100 (${grade})]`);
  } finally {
    cdp.close();
    chrome.kill('SIGTERM');
    await new Promise((r) => chrome.once('exit', r));
    server.close();
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // Ignore temp cleanup race
    }
  }
}

run().catch((err) => {
  console.error('[VISUAL QUALITY & SR EVAL FAILED]', err);
  process.exit(1);
});
