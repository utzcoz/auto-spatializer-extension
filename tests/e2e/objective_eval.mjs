#!/usr/bin/env node
/**
 * Live Chrome WebGL2/WebXR Objective Spatializer Evaluation Runner
 *
 * Launches real Chrome with the built MV3 extension, spatializes a synthetic
 * foreground-person + straight-grid reference scene, and measures pixel-level
 * objective metrics:
 *   1. Stereo SBS Disparity (overall & foreground-vs-background separation)
 *   2. Center-Eye Straight-Line Non-Waving Linearity (verifies ray-aligned geometry)
 *   3. Stereo Window Edge Feathering Ratio
 *   4. VR Comfort Mode Disparity Reduction Ratio
 *   5. Inference Latency & Zero Runtime/WebGL Errors
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '../..');
const distDir = path.join(rootDir, 'dist');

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

function sbsDisparity(img, ex0, ey0, ex1, ey1) {
  const halfW = Math.floor(img.width / 2);
  const x0 = Math.max(0, Math.floor(halfW * ex0));
  const x1 = Math.min(halfW, Math.ceil(halfW * ex1));
  const y0 = Math.max(0, Math.floor(img.height * ey0));
  const y1 = Math.min(img.height, Math.ceil(img.height * ey1));
  let sum = 0;
  let max = 0;
  let count = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const ia = (y * img.width + x) * 4;
      const ib = (y * img.width + x + halfW) * 4;
      const d =
        (Math.abs(img.rgba[ia] - img.rgba[ib]) +
          Math.abs(img.rgba[ia + 1] - img.rgba[ib + 1]) +
          Math.abs(img.rgba[ia + 2] - img.rgba[ib + 2])) /
        3;
      sum += d;
      if (d > max) max = d;
      count++;
    }
  }
  return { mean: sum / Math.max(1, count), max };
}

/**
 * Measures straightness (horizontal stdDev in px) of bright vertical reference
 * bars rendered on the background grid in center-eye parallax view.
 * Ray-aligned projection keeps straight vertical bars straight (< 1.5px jitter).
 */
function measureVerticalLineLinearity(img, xMinFrac, xMaxFrac, y0Frac, y1Frac) {
  const x0 = Math.floor(img.width * xMinFrac);
  const x1 = Math.ceil(img.width * xMaxFrac);
  const y0 = Math.floor(img.height * y0Frac);
  const y1 = Math.ceil(img.height * y1Frac);
  const peaks = [];
  for (let y = y0; y < y1; y += 2) {
    let bestX = -1;
    let bestLum = -1;
    for (let x = x0; x < x1; x++) {
      const i = (y * img.width + x) * 4;
      const lum = img.rgba[i] * 0.299 + img.rgba[i + 1] * 0.587 + img.rgba[i + 2] * 0.114;
      if (lum > bestLum) {
        bestLum = lum;
        bestX = x;
      }
    }
    if (bestLum > 170) peaks.push(bestX);
  }
  if (peaks.length < 10) return { samples: peaks.length, stdDevPx: 99 };
  const mean = peaks.reduce((a, b) => a + b, 0) / peaks.length;
  const variance = peaks.reduce((s, v) => s + (v - mean) * (v - mean), 0) / peaks.length;
  return { samples: peaks.length, stdDevPx: Math.sqrt(variance) };
}

function measureHorizontalLineLinearity(img, x0Frac, x1Frac, yMinFrac, yMaxFrac) {
  const x0 = Math.floor(img.width * x0Frac);
  const x1 = Math.ceil(img.width * x1Frac);
  const y0 = Math.floor(img.height * yMinFrac);
  const y1 = Math.ceil(img.height * yMaxFrac);
  const peaks = [];
  for (let x = x0; x < x1; x += 2) {
    let bestY = -1;
    let bestLum = -1;
    for (let y = y0; y < y1; y++) {
      const i = (y * img.width + x) * 4;
      const lum = img.rgba[i] * 0.299 + img.rgba[i + 1] * 0.587 + img.rgba[i + 2] * 0.114;
      if (lum > bestLum) {
        bestLum = lum;
        bestY = y;
      }
    }
    if (bestLum > 170) peaks.push(bestY);
  }
  if (peaks.length < 10) return { samples: peaks.length, stdDevPx: 99 };
  const mean = peaks.reduce((a, b) => a + b, 0) / peaks.length;
  const variance = peaks.reduce((s, v) => s + (v - mean) * (v - mean), 0) / peaks.length;
  return { samples: peaks.length, stdDevPx: Math.sqrt(variance) };
}

/**
 * Real 2D stereo patch-matching correspondence (RGB SAD over 11x11 patches) between
 * Left and Right halves of an SBS frame, gated by Shi-Tomasi 2D cornerness (rejecting
 * 1D aperture ambiguity including 45-degree diagonal edges) and Left-Right cycle
 * consistency (rejecting occlusion boundaries). Returns crossed horizontal disparity
 * `xL - xR` (positive = closer than screen plane) and vertical epipolar error `|dy|`.
 */
function measureStereoCorrespondence(img, probes) {
  const halfW = Math.floor(img.width / 2);
  const w = img.width;
  const rgba = img.rgba;
  const luma = new Float32Array(w * img.height);
  for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
    luma[i] = rgba[p] * 0.299 + rgba[p + 1] * 0.587 + rgba[p + 2] * 0.114;
  }
  const rad = 5;
  const maxDx = 24;
  const maxDy = 4;
  const cnt = (rad * 2 + 1) * (rad * 2 + 1);
  const searchPatch = (srcX, srcY, dstOriginX, dstCx, dstCy) => {
    let bestSad = Infinity;
    let bestDx = 0;
    let bestDy = 0;
    for (let dy = -maxDy; dy <= maxDy; dy++) {
      for (let dx = -maxDx; dx <= maxDx; dx++) {
        const tx = dstCx + dx;
        const ty = dstCy + dy;
        if (tx - rad < 0 || tx + rad >= halfW || ty - rad < 0 || ty + rad >= img.height) {
          continue;
        }
        let sad = 0;
        for (let py = -rad; py <= rad; py++) {
          const rowS = ((srcY + py) * w + srcX) * 4;
          const rowT = ((ty + py) * w + dstOriginX + tx) * 4;
          for (let px = -rad; px <= rad; px++) {
            const o = px * 4;
            sad +=
              (Math.abs(rgba[rowS + o] - rgba[rowT + o]) +
                Math.abs(rgba[rowS + o + 1] - rgba[rowT + o + 1]) +
                Math.abs(rgba[rowS + o + 2] - rgba[rowT + o + 2])) /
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

  const matches = [];
  for (const [fx, fy] of probes) {
    const cx = Math.round(halfW * fx);
    const cy = Math.round(img.height * fy);
    if (cx - rad - maxDx < 0 || cx + rad + maxDx >= halfW) continue;
    if (cy - rad - maxDy < 0 || cy + rad + maxDy >= img.height) continue;
    // Shi-Tomasi minimum structure-tensor eigenvalue rejects flat patches AND 1D edges
    // at any angle (including 45-degree curved silhouettes where gx ~ gy).
    let ixx = 0;
    let iyy = 0;
    let ixy = 0;
    let gCnt = 0;
    for (let py = -rad + 1; py <= rad - 1; py++) {
      for (let px = -rad + 1; px <= rad - 1; px++) {
        const idx = (cy + py) * w + (cx + px);
        const gx = 0.5 * (luma[idx + 1] - luma[idx - 1]);
        const gy = 0.5 * (luma[idx + w] - luma[idx - w]);
        ixx += gx * gx;
        iyy += gy * gy;
        ixy += gx * gy;
        gCnt++;
      }
    }
    ixx /= gCnt;
    iyy /= gCnt;
    ixy /= gCnt;
    const disc = Math.sqrt(Math.max(0, (ixx - iyy) * (ixx - iyy) + 4 * ixy * ixy));
    const lambdaMin = 0.5 * (ixx + iyy - disc);
    if (lambdaMin < 24) continue;

    const fwd = searchPatch(cx, cy, halfW, cx, cy);
    if (fwd.bestSad / cnt >= 18) continue;
    // Left-Right consistency check rejects occluded/silhouette-straddling false matches.
    const rx = cx + fwd.bestDx;
    const ry = cy + fwd.bestDy;
    const rev = searchPatch(halfW + rx, ry, 0, rx, ry);
    if (Math.abs(fwd.bestDx + rev.bestDx) > 1 || Math.abs(fwd.bestDy + rev.bestDy) > 1) {
      continue;
    }
    matches.push({
      crossedDispPx: -fwd.bestDx,
      absDyPx: Math.abs(fwd.bestDy),
      matchMae: fwd.bestSad / cnt,
    });
  }
  return matches;
}

function summarizeStereoMatches(fgMatches, bgMatches) {
  const allMatches = [...fgMatches, ...bgMatches];
  const allAbsDy = allMatches.map((m) => m.absDyPx).sort((a, b) => a - b);
  const allMae = allMatches.map((m) => m.matchMae).sort((a, b) => a - b);
  const verticalDisparityP95Px =
    allAbsDy.length > 0 ? allAbsDy[Math.min(allAbsDy.length - 1, Math.floor(allAbsDy.length * 0.95))] : 99;
  const binocularRivalryMae = allMae.length > 0 ? allMae[Math.floor(allMae.length / 2)] : 99;
  const fgCrossedDispMeanPx =
    fgMatches.length > 0 ? fgMatches.reduce((s, m) => s + m.crossedDispPx, 0) / fgMatches.length : -99;
  const bgSorted = bgMatches.map((m) => m.crossedDispPx).sort((a, b) => a - b);
  const bgMedianDispPx = bgSorted.length > 0 ? bgSorted[Math.floor(bgSorted.length / 2)] : 99;
  const stereoOrderingAccuracy =
    fgMatches.length > 0
      ? fgMatches.filter((m) => m.crossedDispPx > bgMedianDispPx).length / fgMatches.length
      : 0;
  return {
    fgMatched: fgMatches.length,
    bgMatched: bgMatches.length,
    fgCrossedDispMeanPx,
    bgMedianDispPx,
    verticalDisparityP95Px,
    binocularRivalryMae,
    stereoOrderingAccuracy,
  };
}

/**
 * Measures real live-WebGL2 Layer-0 disocclusion quality on the synthetic portrait scene:
 * locates the exact foreground jacket horizontal span on each scanline before vs after
 * orbiting, isolates the newly uncovered disocclusion strip (where the jacket moved away
 * from the dark-slate wall), and measures black void holes, leaked foreground cyan/bright
 * bleed pixels, and RGB MAE against the clean adjacent dark-slate wall on the same row.
 */
function measureSyntheticDisocclusionQuality(beforeImg, afterImg) {
  const w = beforeImg.width;
  const h = beforeImg.height;
  const isJacketFg = (img, x, y) => {
    const i = (y * w + x) * 4;
    const r = img.rgba[i];
    const g = img.rgba[i + 1];
    const b = img.rgba[i + 2];
    const lum = r * 0.299 + g * 0.587 + b * 0.114;
    return (b > r + 45 && b > 125) || lum > 135;
  };
  const y0 = Math.floor(h * 0.58);
  const y1 = Math.floor(h * 0.8);
  const xScanMin = Math.floor(w * 0.31);
  const xScanMax = Math.floor(w * 0.69);
  let totalPx = 0;
  let blackVoidPx = 0;
  let fgBleedPx = 0;
  let bgMaeSum = 0;
  let stripRows = 0;
  let stripWidthSum = 0;

  for (let y = y0; y < y1; y++) {
    let bMin = w;
    let bMax = -1;
    let aMin = w;
    let aMax = -1;
    for (let x = xScanMin; x <= xScanMax; x++) {
      if (isJacketFg(beforeImg, x, y)) {
        if (x < bMin) bMin = x;
        if (x > bMax) bMax = x;
      }
      if (isJacketFg(afterImg, x, y)) {
        if (x < aMin) aMin = x;
        if (x > aMax) aMax = x;
      }
    }
    if (bMax <= bMin + 40 || aMax <= aMin + 40) continue;
    // Detect which side was newly uncovered by the foreground moving away.
    const rightUncovered = bMax - aMax;
    const leftUncovered = aMin - bMin;
    let sx0 = 0;
    let sx1 = -1;
    let refX = Math.floor(w * 0.67);
    if (rightUncovered >= leftUncovered && rightUncovered >= 8) {
      sx0 = aMax + 4;
      sx1 = bMax - 2;
      refX = Math.min(w - 8, bMax + 28);
    } else if (leftUncovered >= 8) {
      sx0 = bMin + 2;
      sx1 = aMin - 4;
      refX = Math.max(8, bMin - 28);
    }
    if (sx1 <= sx0 + 2) continue;
    // Reference clean dark-slate wall color at the same scanline (just outside the portrait)
    let refR = 0;
    let refG = 0;
    let refB = 0;
    for (let dx = -2; dx <= 2; dx++) {
      const ri = (y * w + (refX + dx)) * 4;
      refR += afterImg.rgba[ri];
      refG += afterImg.rgba[ri + 1];
      refB += afterImg.rgba[ri + 2];
    }
    refR /= 5;
    refG /= 5;
    refB /= 5;
    stripRows++;
    stripWidthSum += sx1 - sx0 + 1;
    for (let x = sx0; x <= sx1; x++) {
      const i = (y * w + x) * 4;
      const r = afterImg.rgba[i];
      const g = afterImg.rgba[i + 1];
      const b = afterImg.rgba[i + 2];
      const lum = r * 0.299 + g * 0.587 + b * 0.114;
      if (r < 4 && g < 4 && b < 4) blackVoidPx++;
      if ((b > r + 45 && b > 120) || lum > 115) fgBleedPx++;
      bgMaeSum += (Math.abs(r - refR) + Math.abs(g - refG) + Math.abs(b - refB)) / 3;
      totalPx++;
    }
  }
  return {
    stripWidthPx: stripRows > 0 ? stripWidthSum / stripRows : 0,
    blackVoidFrac: blackVoidPx / Math.max(1, totalPx),
    fgBleedFrac: fgBleedPx / Math.max(1, totalPx),
    bgMatchMae: bgMaeSum / Math.max(1, totalPx),
  };
}

function measureRegionDiff(imgA, imgB, x0Frac, y0Frac, x1Frac, y1Frac) {
  const x0 = Math.floor(imgA.width * x0Frac);
  const x1 = Math.ceil(imgA.width * x1Frac);
  const y0 = Math.floor(imgA.height * y0Frac);
  const y1 = Math.ceil(imgA.height * y1Frac);
  let sum = 0;
  let count = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * imgA.width + x) * 4;
      sum +=
        (Math.abs(imgA.rgba[i] - imgB.rgba[i]) +
          Math.abs(imgA.rgba[i + 1] - imgB.rgba[i + 1]) +
          Math.abs(imgA.rgba[i + 2] - imgB.rgba[i + 2])) /
        3;
      count++;
    }
  }
  return sum / Math.max(1, count);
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

const EVAL_HTML = `<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Objective Spatializer Eval Scene</title></head>
<body style="margin:0;background:#0b1120;display:flex;align-items:center;
  justify-content:center;height:100vh;">
  <canvas id="scene" width="960" height="540" style="width:960px;height:540px;"></canvas>
  <script>
    const c = document.getElementById('scene');
    const ctx = c.getContext('2d');
    // Architectural background with crisp vertical reference stripes (left & right walls)
    const bg = ctx.createLinearGradient(0, 0, 0, 540);
    bg.addColorStop(0, '#1e293b');
    bg.addColorStop(1, '#0f172a');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 960, 540);
    // Perspective floor & ceiling lines
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 3;
    for (let i = 0; i <= 10; i++) {
      ctx.beginPath();
      ctx.moveTo(0, 340 + i * 20);
      ctx.lineTo(960, 340 + i * 20);
      ctx.stroke();
    }
    // Crisp bright vertical reference pillars on left (x=180) and right (x=780)
    // plus a top horizontal reference beam (y=66) and 2D wall corner markers for stereo matching.
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(173, 40, 14, 460);
    ctx.fillRect(773, 40, 14, 460);
    ctx.fillRect(210, 62, 540, 10);
    // Non-repeating 2D wall fiducials (distinct color + L-glyph orientation per tile)
    // so stereo patch matching cannot alias onto adjacent identical markers.
    const wallPalette = ['#94a3b8', '#64748b', '#7dd3fc', '#a78bfa', '#6ee7b7', '#cbd5e1'];
    const wallXs = [92, 134, 232, 278, 682, 728, 826, 868];
    const wallYs = [125, 185, 245, 305, 365, 425];
    for (let wi = 0; wi < wallXs.length; wi++) {
      for (let wj = 0; wj < wallYs.length; wj++) {
        const bx = wallXs[wi];
        const by = wallYs[wj];
        const code = wi * 7 + wj * 13;
        ctx.fillStyle = wallPalette[code % wallPalette.length];
        ctx.fillRect(bx - 7, by - 7, 14, 14);
        ctx.fillStyle = '#0f172a';
        const qx = (code & 1) ? -5 : 1;
        const qy = (code & 2) ? -5 : 1;
        ctx.fillRect(bx + qx, by + qy, 5, 5);
        if (code % 3 === 0) {
          ctx.fillStyle = '#e2e8f0';
          ctx.fillRect(bx - qx - 3, by - qy - 3, 4, 4);
        }
      }
    }
    // Foreground portrait silhouette (head + shoulders + high-contrast clothing)
    ctx.fillStyle = '#020617';
    ctx.beginPath();
    ctx.ellipse(480, 480, 175, 190, 0, 0, Math.PI * 2);
    ctx.fill();
    const jacket = ctx.createLinearGradient(340, 300, 620, 540);
    jacket.addColorStop(0, '#38bdf8');
    jacket.addColorStop(1, '#1d4ed8');
    ctx.fillStyle = jacket;
    ctx.beginPath();
    ctx.ellipse(480, 490, 155, 175, 0, 0, Math.PI * 2);
    ctx.fill();
    // Non-repeating 2D jacket weave pattern for unambiguous foreground stereo correspondence
    const fgPalette = ['#f8fafc', '#fde047', '#f9a8d4', '#86efac', '#fed7aa', '#e0f2fe'];
    let fgTileIdx = 0;
    for (let fx = 392; fx <= 568; fx += 34) {
      for (let fy = 356; fy <= 496; fy += 34) {
        const code = fgTileIdx++ * 5 + 3;
        ctx.fillStyle = fgPalette[code % fgPalette.length];
        ctx.fillRect(fx - 7, fy - 7, 14, 14);
        ctx.fillStyle = '#0f172a';
        const qx = (code & 1) ? -5 : 1;
        const qy = (code & 2) ? -5 : 1;
        ctx.fillRect(fx + qx, fy + qy, 5, 5);
      }
    }
    // Face & hair
    ctx.fillStyle = '#fde68a';
    ctx.beginPath();
    ctx.ellipse(480, 215, 72, 92, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#1e1b4b';
    ctx.beginPath();
    ctx.arc(480, 180, 74, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(454, 210, 7, 0, Math.PI * 2);
    ctx.arc(506, 210, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#9a3412';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(480, 240, 24, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();
  </script>
</body>
</html>`;

async function run() {
  assert(
    fs.existsSync(path.join(distDir, 'manifest.json')),
    'dist/ missing — run ./scripts/build-venv.sh first',
  );
  const iblAssetPath = path.join(distDir, 'assets/venice_sunrise_ibl.jpg');
  assert(fs.existsSync(iblAssetPath), 'Packaged IBL asset dist/assets/venice_sunrise_ibl.jpg missing');
  const iblBytes = fs.readFileSync(iblAssetPath);
  assert.equal(iblBytes[0], 0xff, 'Expected valid JPEG SOI byte 0 for packaged IBL');
  assert.equal(iblBytes[1], 0xd8, 'Expected valid JPEG SOI byte 1 for packaged IBL');
  assert(iblBytes.length > 500_000, 'Expected high-resolution 4K packaged IBL (>500 KB)');
  const chromeBin = findChromeBinary();

  const modelsDir = path.join(rootDir, 'models');
  const server = http.createServer((req, res) => {
    const reqUrl = req.url || '/';
    if (reqUrl.startsWith('/models/')) {
      const file = path.join(modelsDir, path.basename(reqUrl));
      if (fs.existsSync(file)) {
        res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(EVAL_HTML);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;
  const url = `${baseUrl}/`;

  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-obj-eval-'));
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
  const stderrLines = [];
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools')), 15000);
    chrome.stderr.on('data', (chunk) => {
      const text = chunk.toString();
      stderrLines.push(text);
      const m = text.match(/DevTools listening on (ws:\/\/[^\s]+)/);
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
    if (fs.existsSync(path.join(modelsDir, 'model_q4.onnx'))) {
      const popupTarget = await cdp.send('Target.createTarget', {
        url: `chrome-extension://${extId}/popup.html`,
      });
      const { sessionId: popupSession } = await cdp.send('Target.attachToTarget', {
        targetId: popupTarget.targetId,
        flatten: true,
      });
      await sleep(400);
      await cdp.send(
        'Runtime.evaluate',
        {
          expression:
            `chrome.storage.local.set({ settingsVersion: 9, depthModel: 'v2-small-q4', ` +
            `modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)} })`,
          awaitPromise: true,
        },
        popupSession,
      );
      await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });
    }

    const pageTarget = await cdp.send('Target.createTarget', { url });
    const { sessionId } = await cdp.send('Target.attachToTarget', {
      targetId: pageTarget.targetId,
      flatten: true,
    });

    const runtimeErrors = [];
    const consoleErrors = [];
    cdp.onEvent((msg) => {
      if (msg.sessionId === sessionId && msg.method === 'Runtime.exceptionThrown') {
        runtimeErrors.push(msg.params.exceptionDetails?.text || 'exception');
      }
      if (
        msg.sessionId === sessionId &&
        msg.method === 'Runtime.consoleAPICalled' &&
        (msg.params.type === 'error' || msg.params.type === 'warning')
      ) {
        consoleErrors.push((msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' '));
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
    await sleep(1600);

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
        if (m['data-role'] === 'depth-preset') info.depthPresetId = n.nodeId;
        if (m['data-role'] === 'comfort') info.comfortId = n.nodeId;
        if (m['data-role'] === 'canvas') info.canvasId = n.nodeId;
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

    async function captureCanvasPng(nodeId) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId }, sessionId);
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
      return decodePngRgba(Buffer.from(data, 'base64'));
    }

    let s0 = await inspect();
    for (let i = 0; i < 20 && s0.buttons.length === 0; i++) {
      await sleep(200);
      s0 = await inspect();
    }
    assert(
      s0.buttons.length >= 1,
      `Expected 3D button on synthetic portrait canvas (runtimeErrors=${JSON.stringify(runtimeErrors)}, ` +
        `consoleErrors=${JSON.stringify(consoleErrors)})`,
    );
    await clickNode(s0.buttons[0]);

    let ov = null;
    let lastStatus = '(no overlay)';
    for (let i = 0; i < 160; i++) {
      const st = await inspect();
      if (st.overlay?.status) lastStatus = st.overlay.status;
      if (st.overlay?.status?.includes('Depth Anything V2 (') && st.overlay.status.includes('ms)')) {
        ov = st.overlay;
        break;
      }
      await sleep(250);
    }
    assert(
      ov,
      `Timed out waiting for Depth Anything V2 inference (lastStatus=${lastStatus}, ` +
        `runtimeErrors=${JSON.stringify(runtimeErrors)}, consoleErrors=${JSON.stringify(consoleErrors)})`,
    );
    await sleep(600); // allow 420ms depth relief fade-in to reach 100%

    // 1. Center-eye straight-line non-waving check (vertical pillars + top horizontal beam)
    const centerImg = await captureCanvasPng(ov.canvasId);
    const leftLine = measureVerticalLineLinearity(centerImg, 0.1, 0.38, 0.25, 0.72);
    const rightLine = measureVerticalLineLinearity(centerImg, 0.62, 0.9, 0.25, 0.72);
    const topLine = measureHorizontalLineLinearity(centerImg, 0.3, 0.7, 0.08, 0.28);

    // 2. SBS stereo separation + real 2D stereo patch-matching correspondence (dx, dy)
    await setVal(ov.previewId, 'sbs', 'change');
    await sleep(350);
    const sbsPop = await captureCanvasPng(ov.canvasId);
    const fgDisp = sbsDisparity(sbsPop, 0.36, 0.24, 0.64, 0.78);
    const overallPop = sbsDisparity(sbsPop, 0.14, 0.18, 0.86, 0.82);

    // Sample cleanly inside the textured foreground jacket interior (avoiding the curved
    // neck-to-shoulder depth-discontinuity occlusion cliff at gy~0.51) and textured background walls.
    const fgProbes = [];
    for (let gx = 0.42; gx <= 0.58; gx += 0.025) {
      for (let gy = 0.57; gy <= 0.72; gy += 0.025) {
        fgProbes.push([gx, gy]);
      }
    }
    const bgProbes = [];
    for (const gx of [0.12, 0.16, 0.25, 0.29, 0.71, 0.75, 0.84, 0.88]) {
      for (let gy = 0.34; gy <= 0.66; gy += 0.04) {
        bgProbes.push([gx, gy]);
      }
    }
    const fgMatches = measureStereoCorrespondence(sbsPop, fgProbes);
    const bgMatches = measureStereoCorrespondence(sbsPop, bgProbes);
    const stereoPop = summarizeStereoMatches(fgMatches, bgMatches);

    // 2b. Extreme 3D preset stress check on live WebGL2: verify stronger pop, zero vertical
    //     keystone misalignment, zero fold-over ordering inversion, and low binocular rivalry.
    await setVal(ov.depthPresetId, 'extreme', 'change');
    await sleep(350);
    const sbsExtreme = await captureCanvasPng(ov.canvasId);
    const fgMatchesExt = measureStereoCorrespondence(sbsExtreme, fgProbes);
    const bgMatchesExt = measureStereoCorrespondence(sbsExtreme, bgProbes);
    const stereoExtreme = summarizeStereoMatches(fgMatchesExt, bgMatchesExt);
    await setVal(ov.depthPresetId, 'portrait', 'change');
    await sleep(300);

    // 3. Comfort mode disparity reduction + stereo-window border feathering
    await setVal(ov.comfortId, true, 'change');
    await sleep(350);
    const sbsComfort = await captureCanvasPng(ov.canvasId);
    const comfortEdgeDisp = sbsDisparity(sbsComfort, 0.01, 0.24, 0.05, 0.78);
    const overallComfort = sbsDisparity(sbsComfort, 0.14, 0.18, 0.86, 0.82);

    // 4. Real WebGL2 disocclusion orbit probe (expose background behind portrait silhouette)
    await setVal(ov.comfortId, false, 'change');
    await setVal(ov.previewId, 'parallax', 'change');
    await sleep(300);
    const beforeOrbit = await captureCanvasPng(ov.canvasId);
    const cBox = await cdp.send('DOM.getBoxModel', { nodeId: ov.canvasId }, sessionId);
    const cq = cBox.model.content;
    const cx = (cq[0] + cq[4]) / 2;
    const cy = (cq[1] + cq[5]) / 2;
    await cdp.send(
      'Input.dispatchMouseEvent',
      { type: 'mousePressed', x: cx - 70, y: cy, button: 'left', clickCount: 1 },
      sessionId,
    );
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: cx + 80, y: cy }, sessionId);
    await cdp.send(
      'Input.dispatchMouseEvent',
      { type: 'mouseReleased', x: cx + 80, y: cy, button: 'left', clickCount: 1 },
      sessionId,
    );
    await sleep(450);
    const afterOrbit = await captureCanvasPng(ov.canvasId);
    const orbitParallaxShift = measureRegionDiff(beforeOrbit, afterOrbit, 0.22, 0.2, 0.78, 0.82);
    const disocc = measureSyntheticDisocclusionQuality(beforeOrbit, afterOrbit);

    const linearityStdPx = Math.max(leftLine.stdDevPx, rightLine.stdDevPx);
    const horizLinearityStdPx = topLine.stdDevPx;
    const edgeFeatherRatio = comfortEdgeDisp.mean / Math.max(0.01, overallPop.mean);
    const comfortRatio = overallComfort.mean / Math.max(0.01, overallPop.mean);
    const ramp = (val, worst, optimal) => {
      if (Math.abs(optimal - worst) < 1e-9) return 100;
      const t = Math.max(0, Math.min(1, (val - worst) / (optimal - worst)));
      return t * 100;
    };
    const classifyGrade = (s) =>
      s >= 95 ? 'S' : s >= 88 ? 'A' : s >= 80 ? 'B+' : s >= 72 ? 'B' : s >= 60 ? 'C' : 'F';
    const linearityScore = Number(
      (0.5 * ramp(linearityStdPx, 2.0, 0.0) + 0.5 * ramp(horizLinearityStdPx, 2.0, 0.0)).toFixed(1),
    );
    const stereoAlignmentScore = Number(
      (
        0.25 * ramp(stereoPop.binocularRivalryMae, 12.0, 0.0) +
        0.25 * ramp(stereoExtreme.binocularRivalryMae, 14.0, 0.0) +
        0.2 *
          ramp(Math.max(stereoPop.verticalDisparityP95Px, stereoExtreme.verticalDisparityP95Px), 1.5, 0.0) +
        0.3 *
          ramp(Math.min(stereoPop.stereoOrderingAccuracy, stereoExtreme.stereoOrderingAccuracy), 0.75, 1.0)
      ).toFixed(1),
    );
    const disocclusionScore = Number(
      (
        0.35 * ramp(disocc.blackVoidFrac, 0.06, 0.0) +
        0.3 * ramp(disocc.fgBleedFrac, 0.08, 0.0) +
        0.35 * ramp(disocc.bgMatchMae, 30.0, 0.0)
      ).toFixed(1),
    );
    const weightedPixelMean = 0.25 * linearityScore + 0.35 * stereoAlignmentScore + 0.4 * disocclusionScore;
    const minPixelSub = Math.min(linearityScore, stereoAlignmentScore, disocclusionScore);
    const strictPixelScore = Number((0.65 * weightedPixelMean + 0.35 * minPixelSub).toFixed(1));
    const strictGrade = classifyGrade(strictPixelScore);
    const bottlenecks = [
      { metric: 'linearityScore', score: linearityScore },
      { metric: 'stereoAlignmentScore', score: stereoAlignmentScore },
      { metric: 'disocclusionScore', score: disocclusionScore },
    ].sort((a, b) => a.score - b.score);

    const summary = {
      status: ov.status,
      runtimeErrors: runtimeErrors.length,
      strictPixelScore,
      strictGrade,
      evalConfidencePct: 52,
      subscores: { linearityScore, stereoAlignmentScore, disocclusionScore },
      bottlenecks,
      centerLineLinearityStdPx: Number(linearityStdPx.toFixed(3)),
      centerHorizLineLinearityStdPx: Number(horizLinearityStdPx.toFixed(3)),
      sbsForegroundDisparityMean: Number(fgDisp.mean.toFixed(2)),
      sbsForegroundDisparityMax: Number(fgDisp.max.toFixed(1)),
      sbsOverallPopMean: Number(overallPop.mean.toFixed(2)),
      sbsComfortMean: Number(overallComfort.mean.toFixed(2)),
      comfortDisparityRatio: Number(comfortRatio.toFixed(3)),
      edgeFeatherRatio: Number(edgeFeatherRatio.toFixed(3)),
      stereoMatchedFgProbes: stereoPop.fgMatched,
      stereoMatchedBgProbes: stereoPop.bgMatched,
      fgCrossedDispMeanPx: Number(stereoPop.fgCrossedDispMeanPx.toFixed(2)),
      bgMedianDispPx: Number(stereoPop.bgMedianDispPx.toFixed(2)),
      verticalDisparityP95Px: Number(stereoPop.verticalDisparityP95Px.toFixed(2)),
      binocularRivalryMae: Number(stereoPop.binocularRivalryMae.toFixed(2)),
      stereoOrderingAccuracy: Number(stereoPop.stereoOrderingAccuracy.toFixed(3)),
      extremeFgCrossedDispMeanPx: Number(stereoExtreme.fgCrossedDispMeanPx.toFixed(2)),
      extremeBgMedianDispPx: Number(stereoExtreme.bgMedianDispPx.toFixed(2)),
      extremeVerticalDisparityP95Px: Number(stereoExtreme.verticalDisparityP95Px.toFixed(2)),
      extremeBinocularRivalryMae: Number(stereoExtreme.binocularRivalryMae.toFixed(2)),
      extremeStereoOrderingAccuracy: Number(stereoExtreme.stereoOrderingAccuracy.toFixed(3)),
      orbitParallaxShift: Number(orbitParallaxShift.toFixed(2)),
      disocclusionStripWidthPx: Number(disocc.stripWidthPx.toFixed(1)),
      disocclusionBlackVoidFrac: Number(disocc.blackVoidFrac.toFixed(4)),
      disocclusionFgBleedFrac: Number(disocc.fgBleedFrac.toFixed(4)),
      disocclusionBgMatchMae: Number(disocc.bgMatchMae.toFixed(2)),
    };

    console.log('\n=== Live WebGL2/ORT Objective Pixel Evaluation ===');
    console.log(JSON.stringify(summary, null, 2));

    assert.equal(runtimeErrors.length, 0, `Runtime errors: ${runtimeErrors.join('; ')}`);
    assert(
      linearityStdPx < 2.0,
      `Center-eye vertical line waving too high: stdDev=${linearityStdPx.toFixed(2)}px`,
    );
    assert(
      horizLinearityStdPx < 2.0,
      `Center-eye horizontal line waving too high: stdDev=${horizLinearityStdPx.toFixed(2)}px`,
    );
    assert(
      fgDisp.mean >= 0.8 && fgDisp.max >= 25,
      `Foreground SBS stereo too weak: mean=${fgDisp.mean.toFixed(2)}, max=${fgDisp.max.toFixed(1)}`,
    );
    assert(
      stereoPop.fgMatched >= 4 && stereoPop.bgMatched >= 4,
      `Too few stereo correspondence matches (fg=${stereoPop.fgMatched}, bg=${stereoPop.bgMatched})`,
    );
    assert(
      stereoPop.verticalDisparityP95Px <= 1.0,
      `Vertical stereo misalignment too high: p95 |dy|=${stereoPop.verticalDisparityP95Px}px > 1.0px`,
    );
    assert(
      stereoPop.binocularRivalryMae < 10.0,
      `Binocular photometric rivalry too high: mae=${stereoPop.binocularRivalryMae.toFixed(2)} >= 10.0`,
    );
    assert(
      stereoPop.fgCrossedDispMeanPx > stereoPop.bgMedianDispPx + 1.0,
      `Stereo depth ordering invalid: fg=${stereoPop.fgCrossedDispMeanPx.toFixed(2)}px <= ` +
        `bg=${stereoPop.bgMedianDispPx.toFixed(2)}px + 1.0px`,
    );
    assert(
      stereoPop.stereoOrderingAccuracy >= 0.8,
      `Stereo foreground/background ordering accuracy too low: ` +
        `${stereoPop.stereoOrderingAccuracy.toFixed(3)} < 0.80`,
    );
    assert(
      stereoExtreme.fgMatched >= 4 && stereoExtreme.bgMatched >= 4,
      `Too few Extreme-3D stereo matches (fg=${stereoExtreme.fgMatched}, bg=${stereoExtreme.bgMatched})`,
    );
    assert(
      stereoExtreme.verticalDisparityP95Px <= 1.0,
      `Extreme-3D vertical misalignment too high: p95 |dy|=${stereoExtreme.verticalDisparityP95Px}px`,
    );
    assert(
      stereoExtreme.stereoOrderingAccuracy >= 0.8 &&
        stereoExtreme.fgCrossedDispMeanPx > stereoPop.fgCrossedDispMeanPx,
      `Extreme-3D pop/ordering failed: extFg=${stereoExtreme.fgCrossedDispMeanPx.toFixed(2)} vs ` +
        `portraitFg=${stereoPop.fgCrossedDispMeanPx.toFixed(2)}, ` +
        `ord=${stereoExtreme.stereoOrderingAccuracy.toFixed(3)}`,
    );
    assert(
      stereoExtreme.binocularRivalryMae < 12.0,
      `Extreme-3D binocular rivalry too high: mae=${stereoExtreme.binocularRivalryMae.toFixed(2)}`,
    );
    assert(
      edgeFeatherRatio < 0.2,
      `Stereo window edge feathering too high: ratio=${edgeFeatherRatio.toFixed(3)}`,
    );
    assert(
      overallComfort.mean < overallPop.mean,
      `Comfort mode (${overallComfort.mean.toFixed(2)}) did not reduce ` +
        `disparity below POP (${overallPop.mean.toFixed(2)})`,
    );
    assert(
      orbitParallaxShift > 2.0,
      `Disocclusion orbit parallax too weak: shift=${orbitParallaxShift.toFixed(2)}`,
    );
    assert(
      disocc.stripWidthPx >= 6.0,
      `Disocclusion orbit strip too narrow to validate inpainting (${disocc.stripWidthPx.toFixed(1)}px)`,
    );
    assert(
      disocc.blackVoidFrac < 0.05,
      `Disocclusion black void hole detected: frac=${disocc.blackVoidFrac.toFixed(4)}`,
    );
    assert(
      disocc.fgBleedFrac < 0.08,
      `Disocclusion foreground color bleed detected: frac=${disocc.fgBleedFrac.toFixed(4)}`,
    );
    assert(
      disocc.bgMatchMae < 24.0,
      `Disocclusion background inpainting accuracy too poor: mae=${disocc.bgMatchMae.toFixed(2)}`,
    );

    if (process.env.EVAL_JSON_OUT) {
      fs.mkdirSync(path.dirname(process.env.EVAL_JSON_OUT), { recursive: true });
      fs.writeFileSync(
        process.env.EVAL_JSON_OUT,
        JSON.stringify({ ...summary, gateCompliancePassed: true }, null, 2),
      );
    }

    console.log(`[OBJECTIVE LIVE PIXEL EVAL PASSED: ${strictPixelScore}/100 (${strictGrade})]`);
  } finally {
    cdp.close();
    chrome.kill('SIGTERM');
    await new Promise((r) => chrome.once('exit', r));
    server.close();
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // Ignore transient temp dir cleanup races.
    }
  }
}

run().catch((err) => {
  console.error('[OBJECTIVE LIVE PIXEL EVAL FAILED]', err);
  process.exit(1);
});
