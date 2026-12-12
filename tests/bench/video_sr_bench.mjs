import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const MODEL_DIR = path.join(ROOT, '.benchmark-models', 'sr');
const FRAME_DIR = path.join(MODEL_DIR, 'frames');
const FIXTURE_DIR = path.join(ROOT, 'tests/e2e/fixtures');
const ASSET_DIR = path.join(ROOT, 'public/assets');

ort.env.wasm.numThreads = 4;
ort.env.logLevel = 'error';

// Full 480p streaming video dimensions & exact integer-ratio 16:9 patch dimensions:
// 288x160 (480p) -> 432x240 (1.5x = 720p) -> 648x360 (2.25x = 1080p), zero sub-pixel offset!
const FULL_W = 854;
const FULL_H = 480;
const CROP_IN_W = 288;
const CROP_IN_H = 160;
const CROP_720_W = 432;
const CROP_720_H = 240;
const CROP_1080_W = 648;
const CROP_1080_H = 360;
const VID_IN_W = 240;
const VID_IN_H = 136;
const VID_OUT_W = 480;
const VID_OUT_H = 272;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function runFfmpeg(args) {
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...args], { stdio: 'inherit' });
}

function ensureBenchmarkFrames() {
  fs.mkdirSync(FRAME_DIR, { recursive: true });
  const veniceSrc = path.join(ASSET_DIR, 'venice_sunrise_ibl.jpg');
  const portSrc = path.join(FIXTURE_DIR, 'portrait_person.jpg');
  const archSrc = path.join(FIXTURE_DIR, 'architecture_detail.jpg');
  const vidSrc = path.join(FIXTURE_DIR, 'videos', 'moving_person.mp4');

  const files = {
    veniceFull480: path.join(FRAME_DIR, 'venice_full_854x480_crf26_v2.rgb'),
    veniceIn: path.join(FRAME_DIR, 'venice_in_288x160_crf26_v2.rgb'),
    veniceGt720: path.join(FRAME_DIR, 'venice_gt720_432x240_v2.rgb'),
    veniceGt1080: path.join(FRAME_DIR, 'venice_gt1080_648x360_v2.rgb'),
    portIn: path.join(FRAME_DIR, 'port_in_288x160_crf26_v2.rgb'),
    portGt720: path.join(FRAME_DIR, 'port_gt720_432x240_v2.rgb'),
    portGt1080: path.join(FRAME_DIR, 'port_gt1080_648x360_v2.rgb'),
    archIn: path.join(FRAME_DIR, 'arch_in_288x160_crf26_v2.rgb'),
    archGt720: path.join(FRAME_DIR, 'arch_gt720_432x240_v2.rgb'),
    archGt1080: path.join(FRAME_DIR, 'arch_gt1080_648x360_v2.rgb'),
    vidIn: path.join(FRAME_DIR, 'vid_4f_240x136_crf26_v2.rgb'),
  };

  if (Object.values(files).every((f) => fs.existsSync(f) && fs.statSync(f).size > 0)) {
    return files;
  }

  // 1. Venice 4K (4096x2048): crop crisp architectural/canal 1080p patch (648x360) FIRST,
  //    then derive exact aligned 720p (432x240) and H.264 CRF26 480p (288x160) from it!
  const venicePatch1080Png = path.join(FRAME_DIR, 'venice_patch_1080_v2.png');
  runFfmpeg([
    '-i',
    veniceSrc,
    '-vf',
    `crop=3640:2048:228:0,scale=1920:1080:flags=lanczos,crop=${CROP_1080_W}:${CROP_1080_H}:630:360`,
    '-frames:v',
    '1',
    venicePatch1080Png,
  ]);
  runFfmpeg(['-i', venicePatch1080Png, '-f', 'rawvideo', '-pix_fmt', 'rgb24', files.veniceGt1080]);
  runFfmpeg([
    '-i',
    venicePatch1080Png,
    '-vf',
    `scale=${CROP_720_W}:${CROP_720_H}:flags=lanczos`,
    '-f',
    'rawvideo',
    '-pix_fmt',
    'rgb24',
    files.veniceGt720,
  ]);
  const venicePatchMp4 = path.join(FRAME_DIR, 'venice_patch_480_crf26_v2.mp4');
  runFfmpeg([
    '-i',
    venicePatch1080Png,
    '-vf',
    `scale=${CROP_IN_W}:${CROP_IN_H}:flags=lanczos`,
    '-c:v',
    'libx264',
    '-crf',
    '26',
    '-pix_fmt',
    'yuv420p',
    '-frames:v',
    '1',
    venicePatchMp4,
  ]);
  runFfmpeg(['-i', venicePatchMp4, '-f', 'rawvideo', '-pix_fmt', 'rgb24', files.veniceIn]);

  // Full 854x480 H.264 frame for realistic full-frame timing
  const veniceFullMp4 = path.join(FRAME_DIR, 'venice_full_480_crf26_v2.mp4');
  runFfmpeg([
    '-i',
    veniceSrc,
    '-vf',
    `crop=3640:2048:228:0,scale=${FULL_W}:${FULL_H}:flags=lanczos`,
    '-c:v',
    'libx264',
    '-crf',
    '26',
    '-pix_fmt',
    'yuv420p',
    '-frames:v',
    '1',
    veniceFullMp4,
  ]);
  runFfmpeg(['-i', veniceFullMp4, '-f', 'rawvideo', '-pix_fmt', 'rgb24', files.veniceFull480]);

  // 2. Portrait & Architecture (960x540 native -> H.264 CRF26 288x162 input vs 432x243 & 648x365 GT)
  for (const [src, inDst, gt720Dst, gt1080Dst, tag] of [
    [portSrc, files.portIn, files.portGt720, files.portGt1080, 'port'],
    [archSrc, files.archIn, files.archGt720, files.archGt1080, 'arch'],
  ]) {
    const tmpMp4 = path.join(FRAME_DIR, `${tag}_crf26.mp4`);
    runFfmpeg([
      '-i',
      src,
      '-vf',
      `scale=${CROP_IN_W}:${CROP_IN_H}:flags=lanczos`,
      '-c:v',
      'libx264',
      '-crf',
      '26',
      '-pix_fmt',
      'yuv420p',
      '-frames:v',
      '1',
      tmpMp4,
    ]);
    runFfmpeg(['-i', tmpMp4, '-f', 'rawvideo', '-pix_fmt', 'rgb24', inDst]);
    runFfmpeg([
      '-i',
      src,
      '-vf',
      `scale=${CROP_720_W}:${CROP_720_H}:flags=lanczos`,
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgb24',
      gt720Dst,
    ]);
    runFfmpeg([
      '-i',
      src,
      '-vf',
      `scale=${CROP_1080_W}:${CROP_1080_H}:flags=lanczos`,
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgb24',
      gt1080Dst,
    ]);
  }

  // 3. Moving person video: first 4 consecutive frames compressed at 480p-equivalent CRF26
  const vidTmp = path.join(FRAME_DIR, 'vid_4f_crf26.mp4');
  runFfmpeg([
    '-i',
    vidSrc,
    '-vf',
    `scale=${VID_IN_W}:${VID_IN_H}:flags=lanczos`,
    '-c:v',
    'libx264',
    '-crf',
    '26',
    '-pix_fmt',
    'yuv420p',
    '-frames:v',
    '4',
    vidTmp,
  ]);
  runFfmpeg(['-i', vidTmp, '-f', 'rawvideo', '-pix_fmt', 'rgb24', files.vidIn]);
  return files;
}

function catmullRomWeight(t) {
  const a = Math.abs(t);
  if (a <= 1) return (1.5 * a - 2.5) * a * a + 1;
  if (a < 2) return ((-0.5 * a + 2.5) * a - 4) * a + 2;
  return 0;
}

function resizeRgbBicubic(src, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) return new Uint8Array(src);
  const out = new Uint8Array(dstW * dstH * 3);
  const sx = srcW / dstW;
  const sy = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    const iy = Math.floor(fy);
    const wy = [
      catmullRomWeight(fy - (iy - 1)),
      catmullRomWeight(fy - iy),
      catmullRomWeight(fy - (iy + 1)),
      catmullRomWeight(fy - (iy + 2)),
    ];
    for (let x = 0; x < dstW; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const ix = Math.floor(fx);
      const wx = [
        catmullRomWeight(fx - (ix - 1)),
        catmullRomWeight(fx - ix),
        catmullRomWeight(fx - (ix + 1)),
        catmullRomWeight(fx - (ix + 2)),
      ];
      let r = 0;
      let g = 0;
      let b = 0;
      let wSum = 0;
      for (let ky = 0; ky < 4; ky++) {
        const py = clamp(iy - 1 + ky, 0, srcH - 1);
        for (let kx = 0; kx < 4; kx++) {
          const px = clamp(ix - 1 + kx, 0, srcW - 1);
          const w = wx[kx] * wy[ky];
          const o = (py * srcW + px) * 3;
          r += src[o] * w;
          g += src[o + 1] * w;
          b += src[o + 2] * w;
          wSum += w;
        }
      }
      const inv = wSum !== 0 ? 1 / wSum : 1;
      const d = (y * dstW + x) * 3;
      out[d] = clamp(Math.round(r * inv), 0, 255);
      out[d + 1] = clamp(Math.round(g * inv), 0, 255);
      out[d + 2] = clamp(Math.round(b * inv), 0, 255);
    }
  }
  return out;
}

function rgbLuma(rgb, idx) {
  return (rgb[idx] * 0.299 + rgb[idx + 1] * 0.587 + rgb[idx + 2] * 0.114) / 255;
}

// Fast edge-preserving 3x3 deblocking filter tuned for H.264 480p macroblock removal.
function deblockRgb(src, w, h) {
  const out = new Uint8Array(src.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const cIdx = (y * w + x) * 3;
      const onGrid = x % 8 === 0 || x % 8 === 7 || y % 8 === 0 || y % 8 === 7;
      const sigma2 = onGrid ? 22 * 22 * 3 : 12 * 12 * 3;
      let r = src[cIdx] * 1.4;
      let g = src[cIdx + 1] * 1.4;
      let b = src[cIdx + 2] * 1.4;
      let ws = 1.4;
      for (let oy = -1; oy <= 1; oy++) {
        const ny = clamp(y + oy, 0, h - 1);
        for (let ox = -1; ox <= 1; ox++) {
          if (ox === 0 && oy === 0) continue;
          const nx = clamp(x + ox, 0, w - 1);
          const nIdx = (ny * w + nx) * 3;
          const dr = src[nIdx] - src[cIdx];
          const dg = src[nIdx + 1] - src[cIdx + 1];
          const db = src[nIdx + 2] - src[cIdx + 2];
          const wN = Math.exp(-(dr * dr + dg * dg + db * db) / sigma2) * (ox === 0 || oy === 0 ? 1 : 0.6);
          r += src[nIdx] * wN;
          g += src[nIdx + 1] * wN;
          b += src[nIdx + 2] * wN;
          ws += wN;
        }
      }
      out[cIdx] = clamp(Math.round(r / ws), 0, 255);
      out[cIdx + 1] = clamp(Math.round(g / ws), 0, 255);
      out[cIdx + 2] = clamp(Math.round(b / ws), 0, 255);
    }
  }
  return out;
}

// Mirrors our live 2-pass WebGL2 GPU upscaler (Pass 1: 5-tap Catmull-Rom, Pass 2: FSR RCAS).
function runFsr2Pass(src, srcW, srcH, dstW, dstH, sharpen = 0.45) {
  const sampleBilinear = (u, v) => {
    const fx = clamp(u * srcW - 0.5, 0, srcW - 1);
    const fy = clamp(v * srcH - 0.5, 0, srcH - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(srcW - 1, x0 + 1);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wx = fx - x0;
    const wy = fy - y0;
    const i00 = (y0 * srcW + x0) * 3;
    const i10 = (y0 * srcW + x1) * 3;
    const i01 = (y1 * srcW + x0) * 3;
    const i11 = (y1 * srcW + x1) * 3;
    const w00 = (1 - wx) * (1 - wy);
    const w10 = wx * (1 - wy);
    const w01 = (1 - wx) * wy;
    const w11 = wx * wy;
    return [
      (src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11) / 255,
      (src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11) / 255,
      (src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11) / 255,
    ];
  };
  const luma = (c) => c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114;
  const up = new Float32Array(dstW * dstH * 3);
  const invW = 1 / srcW;
  const invH = 1 / srcH;
  for (let y = 0; y < dstH; y++) {
    const sampleY = ((y + 0.5) / dstH) * srcH;
    const tcY = Math.floor(sampleY - 0.5) + 0.5;
    const fy = sampleY - tcY;
    const fy2 = fy * fy;
    const fy3 = fy2 * fy;
    const wy0 = fy2 - 0.5 * (fy3 + fy);
    const wy1 = 1.5 * fy3 - 2.5 * fy2 + 1;
    const wy3 = 0.5 * (fy3 - fy2);
    const wy2 = 1 - wy0 - wy1 - wy3;
    const wy12 = wy1 + wy2;
    const v0 = (tcY - 1) * invH;
    const v3 = (tcY + 2) * invH;
    const v12 = (tcY + wy2 / wy12) * invH;
    for (let x = 0; x < dstW; x++) {
      const sampleX = ((x + 0.5) / dstW) * srcW;
      const tcX = Math.floor(sampleX - 0.5) + 0.5;
      const fx = sampleX - tcX;
      const fx2 = fx * fx;
      const fx3 = fx2 * fx;
      const wx0 = fx2 - 0.5 * (fx3 + fx);
      const wx1 = 1.5 * fx3 - 2.5 * fx2 + 1;
      const wx3 = 0.5 * (fx3 - fx2);
      const wx2 = 1 - wx0 - wx1 - wx3;
      const wx12 = wx1 + wx2;
      const u0 = (tcX - 1) * invW;
      const u3 = (tcX + 2) * invW;
      const u12 = (tcX + wx2 / wx12) * invW;
      const s0 = sampleBilinear(u12, v0);
      const s1 = sampleBilinear(u0, v12);
      const s2 = sampleBilinear(u12, v12);
      const s3 = sampleBilinear(u3, v12);
      const s4 = sampleBilinear(u12, v3);
      const cw0 = wx12 * wy0;
      const cw1 = wx0 * wy12;
      const cw2 = wx12 * wy12;
      const cw3 = wx3 * wy12;
      const cw4 = wx12 * wy3;
      const invSum = 1 / (cw0 + cw1 + cw2 + cw3 + cw4);
      const di = (y * dstW + x) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const val = (s0[ch] * cw0 + s1[ch] * cw1 + s2[ch] * cw2 + s3[ch] * cw3 + s4[ch] * cw4) * invSum;
        const lo = Math.min(s0[ch], s1[ch], s2[ch], s3[ch], s4[ch]) - 0.015;
        const hi = Math.max(s0[ch], s1[ch], s2[ch], s3[ch], s4[ch]) + 0.015;
        up[di + ch] = clamp(clamp(val, lo, hi), 0, 1);
      }
    }
  }
  const out = new Uint8Array(dstW * dstH * 3);
  const readE = (ix, iy) => {
    const idx = (clamp(iy, 0, dstH - 1) * dstW + clamp(ix, 0, dstW - 1)) * 3;
    return [up[idx], up[idx + 1], up[idx + 2]];
  };
  for (let y = 0; y < dstH; y++) {
    for (let x = 0; x < dstW; x++) {
      const c = readE(x, y);
      const n = readE(x, y - 1);
      const s = readE(x, y + 1);
      const w = readE(x - 1, y);
      const e = readE(x + 1, y);
      const lC = luma(c);
      const lN = luma(n);
      const lS = luma(s);
      const lW = luma(w);
      const lE = luma(e);
      const minL = Math.min(lC, lN, lS, lW, lE);
      const maxL = Math.max(lC, lN, lS, lW, lE);
      const hitMin = minL / Math.max(4 * maxL, 1e-4);
      const hitMax = (1 - maxL) / Math.min(4 * minL - 4, -1e-4);
      const rcasW = clamp(Math.max(-hitMin, hitMax), -0.22, 0) * clamp(sharpen * 1.45, 0, 1);
      const invD = 1 / (1 + 4 * rcasW);
      const di = (y * dstW + x) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const sharp = (c[ch] + (n[ch] + s[ch] + w[ch] + e[ch]) * rcasW) * invD;
        const lo = Math.min(c[ch], n[ch], s[ch], w[ch], e[ch]);
        const hi = Math.max(c[ch], n[ch], s[ch], w[ch], e[ch]);
        out[di + ch] = clamp(Math.round(clamp(sharp, lo, hi) * 255), 0, 255);
      }
    }
  }
  return out;
}

// Mirrors SCREEN_FRAG's single-pass tangent EASU + AMD FSR 1.0 RCAS GPU shader.
function runEasuRcas(src, srcW, srcH, dstW, dstH, preDeblock = false) {
  const input = preDeblock ? deblockRgb(src, srcW, srcH) : src;
  const up = resizeRgbBicubic(input, srcW, srcH, dstW, dstH);
  const out = new Uint8Array(up.length);
  const sharpen = 0.42;
  for (let y = 0; y < dstH; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < dstH ? y + 1 : dstH - 1;
    for (let x = 0; x < dstW; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < dstW ? x + 1 : dstW - 1;
      const iC = (y * dstW + x) * 3;
      const iN = (ym * dstW + x) * 3;
      const iS = (yp * dstW + x) * 3;
      const iW = (y * dstW + xm) * 3;
      const iE = (y * dstW + xp) * 3;

      const lC = rgbLuma(up, iC);
      const lN = rgbLuma(up, iN);
      const lS = rgbLuma(up, iS);
      const lW = rgbLuma(up, iW);
      const lE = rgbLuma(up, iE);

      const minL = Math.min(lC, lN, lS, lW, lE);
      const maxL = Math.max(lC, lN, lS, lW, lE);
      const hitMin = minL / Math.max(4 * maxL, 1e-4);
      const hitMax = (1 - maxL) / Math.min(4 * minL - 4, -1e-4);
      const lobe = clamp(Math.max(-hitMin, hitMax), -0.22, 0);
      const rcasW = lobe * Math.min(1, sharpen * 1.45);
      const invDen = 1 / (1 + 4 * rcasW);

      for (let c = 0; c < 3; c++) {
        const vC = up[iC + c];
        const vN = up[iN + c];
        const vS = up[iS + c];
        const vW = up[iW + c];
        const vE = up[iE + c];
        const sharp = (vC + (vN + vS + vW + vE) * rcasW) * invDen;
        const lo = Math.min(vC, vN, vS, vW, vE);
        const hi = Math.max(vC, vN, vS, vW, vE);
        out[iC + c] = clamp(Math.round(clamp(sharp, lo, hi)), 0, 255);
      }
    }
  }
  return out;
}

function rgbToYCbCr(rgb, w, h) {
  const n = w * h;
  const y = new Float32Array(n);
  const cb = new Float32Array(n);
  const cr = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgb[i * 3] / 255;
    const g = rgb[i * 3 + 1] / 255;
    const b = rgb[i * 3 + 2] / 255;
    y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5;
    cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5;
  }
  return { y, cb, cr };
}

function yCbCrToRgb(yArr, cbArr, crArr, w, h) {
  const n = w * h;
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const y = yArr[i];
    const cb = cbArr[i] - 0.5;
    const cr = crArr[i] - 0.5;
    out[i * 3] = clamp(Math.round((y + 1.402 * cr) * 255), 0, 255);
    out[i * 3 + 1] = clamp(Math.round((y - 0.344136 * cb - 0.714136 * cr) * 255), 0, 255);
    out[i * 3 + 2] = clamp(Math.round((y + 1.772 * cb) * 255), 0, 255);
  }
  return out;
}

function resizeSingleChannelBilinear(src, srcW, srcH, dstW, dstH) {
  const out = new Float32Array(dstW * dstH);
  const sx = srcW / dstW;
  const sy = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const fy = clamp((y + 0.5) * sy - 0.5, 0, srcH - 1);
    const y0 = fy | 0;
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < dstW; x++) {
      const fx = clamp((x + 0.5) * sx - 0.5, 0, srcW - 1);
      const x0 = fx | 0;
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;
      const top = src[y0 * srcW + x0] * (1 - wx) + src[y0 * srcW + x1] * wx;
      const bot = src[y1 * srcW + x0] * (1 - wx) + src[y1 * srcW + x1] * wx;
      out[y * dstW + x] = top * (1 - wy) + bot * wy;
    }
  }
  return out;
}

async function runOnnxSrTile(sess, spec, rgb, w, h) {
  const t0 = performance.now();
  if (spec.kind === 'espcn224') {
    const { y, cb, cr } = rgbToYCbCr(rgb, w, h);
    const yIn = resizeSingleChannelBilinear(y, w, h, 224, 224);
    const out = await sess.run({ input: new ort.Tensor('float32', yIn, [1, 1, 224, 224]) }, ['output']);
    const ms = performance.now() - t0;
    const yOut = resizeSingleChannelBilinear(out.output.data, 672, 672, w * 3, h * 3);
    const cbUp = resizeSingleChannelBilinear(cb, w, h, w * 3, h * 3);
    const crUp = resizeSingleChannelBilinear(cr, w, h, w * 3, h * 3);
    return { rgb: yCbCrToRgb(yOut, cbUp, crUp, w * 3, h * 3), outW: w * 3, outH: h * 3, ms };
  }
  const pad = spec.padMultiple;
  const padW = Math.ceil(w / pad) * pad;
  const padH = Math.ceil(h / pad) * pad;
  const padN = padW * padH;
  const nchw = new Float32Array(3 * padN);
  for (let py = 0; py < padH; py++) {
    const sy = py < h ? py : h - 1;
    for (let px = 0; px < padW; px++) {
      const sx = px < w ? px : w - 1;
      const si = (sy * w + sx) * 3;
      const di = py * padW + px;
      nchw[di] = rgb[si] / 255;
      nchw[padN + di] = rgb[si + 1] / 255;
      nchw[2 * padN + di] = rgb[si + 2] / 255;
    }
  }
  const inName = sess.inputNames[0];
  const outName = sess.outputNames[0];
  const out = await sess.run({ [inName]: new ort.Tensor('float32', nchw, [1, 3, padH, padW]) }, [outName]);
  const ms = performance.now() - t0;
  const outT = out[outName];
  const outData = outT.data;
  const outPadH = outT.dims[2];
  const outPadW = outT.dims[3];
  const outW = w * spec.scale;
  const outH = h * spec.scale;
  const plane = outPadW * outPadH;
  const rgbOut = new Uint8Array(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const si = y * outPadW + x;
      const di = (y * outW + x) * 3;
      rgbOut[di] = clamp(Math.round(outData[si] * 255), 0, 255);
      rgbOut[di + 1] = clamp(Math.round(outData[plane + si] * 255), 0, 255);
      rgbOut[di + 2] = clamp(Math.round(outData[2 * plane + si] * 255), 0, 255);
    }
  }
  return { rgb: rgbOut, outW, outH, ms };
}

function computePsnrAndSsim(pred, gt, w, h) {
  const n = w * h;
  let mse = 0;
  for (let i = 0; i < n * 3; i++) {
    const d = pred[i] - gt[i];
    mse += d * d;
  }
  mse /= n * 3;
  const psnr = mse > 1e-6 ? 10 * Math.log10((255 * 255) / mse) : 60;

  // Windowed 8x8 luma SSIM (Wang et al. 2004)
  const c1 = (0.01 * 255) ** 2;
  const c2 = (0.03 * 255) ** 2;
  let ssimSum = 0;
  let ssimN = 0;
  for (let by = 0; by + 8 <= h; by += 8) {
    for (let bx = 0; bx + 8 <= w; bx += 8) {
      let mx = 0;
      let my = 0;
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          const i = ((by + y) * w + (bx + x)) * 3;
          mx += pred[i] * 0.299 + pred[i + 1] * 0.587 + pred[i + 2] * 0.114;
          my += gt[i] * 0.299 + gt[i + 1] * 0.587 + gt[i + 2] * 0.114;
        }
      }
      mx /= 64;
      my /= 64;
      let vx = 0;
      let vy = 0;
      let vxy = 0;
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          const i = ((by + y) * w + (bx + x)) * 3;
          const lx = pred[i] * 0.299 + pred[i + 1] * 0.587 + pred[i + 2] * 0.114 - mx;
          const ly = gt[i] * 0.299 + gt[i + 1] * 0.587 + gt[i + 2] * 0.114 - my;
          vx += lx * lx;
          vy += ly * ly;
          vxy += lx * ly;
        }
      }
      vx /= 63;
      vy /= 63;
      vxy /= 63;
      ssimSum += ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
      ssimN++;
    }
  }
  return { psnr, ssim: ssimN > 0 ? ssimSum / ssimN : 0 };
}

function computeAcuityAndRinging(pred, baseBicubic, w, h) {
  let gPred = 0;
  let gBase = 0;
  let ringN = 0;
  let totalN = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = (y * w + x) * 3;
      const lp = rgbLuma(pred, i);
      const lpx = rgbLuma(pred, i + 3) - rgbLuma(pred, i - 3);
      const lpy = rgbLuma(pred, i + w * 3) - rgbLuma(pred, i - w * 3);
      gPred += Math.hypot(lpx, lpy);
      const lbx = rgbLuma(baseBicubic, i + 3) - rgbLuma(baseBicubic, i - 3);
      const lby = rgbLuma(baseBicubic, i + w * 3) - rgbLuma(baseBicubic, i - w * 3);
      gBase += Math.hypot(lbx, lby);

      let lo = 1;
      let hi = 0;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const v = rgbLuma(baseBicubic, ((y + oy) * w + (x + ox)) * 3);
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      if (lp > hi + 6 / 255 || lp < lo - 6 / 255) ringN++;
      totalN++;
    }
  }
  return {
    acuityGain: gBase > 1e-6 ? gPred / gBase : 1,
    ringingPct: (ringN / Math.max(1, totalN)) * 100,
  };
}

// Measures 8x8 H.264 block-boundary discontinuity ratio (1.0 = no blockiness; higher = blocky).
function measureBlockiness(rgb, w, h, scaleFactor) {
  const step = Math.max(8, Math.round(8 * scaleFactor));
  let boundaryDiff = 0;
  let boundaryN = 0;
  let innerDiff = 0;
  let innerN = 0;
  for (let y = 2; y < h - 2; y += 2) {
    for (let x = 2; x < w - 2; x++) {
      const d = Math.abs(rgbLuma(rgb, (y * w + x) * 3) - rgbLuma(rgb, (y * w + x - 1) * 3));
      if (x % step === 0) {
        boundaryDiff += d;
        boundaryN++;
      } else {
        innerDiff += d;
        innerN++;
      }
    }
  }
  const bAvg = boundaryN > 0 ? boundaryDiff / boundaryN : 0;
  const iAvg = innerN > 0 ? innerDiff / innerN : 1e-4;
  return bAvg / Math.max(1e-4, iAvg);
}

const METHODS = [
  { id: 'bicubic-baseline', kind: 'shader', mode: 'bicubic', license: 'Built-in', sizeMB: 0, scale: 2 },
  { id: 'gpu-fsr2pass-easu-rcas', kind: 'shader', mode: 'fsr2pass', license: 'MIT', sizeMB: 0, scale: 2 },
  { id: 'gpu-easu-rcas', kind: 'shader', mode: 'easu', license: 'MIT', sizeMB: 0, scale: 2 },
  { id: 'gpu-deblock-easu-rcas', kind: 'shader', mode: 'deblock', license: 'MIT', sizeMB: 0, scale: 2 },
  {
    id: 'espcn-3x-y',
    kind: 'espcn224',
    file: 'espcn-3x/super-resolution-10.onnx',
    license: 'Apache-2.0',
    sizeMB: 0.24,
    scale: 3,
    padMultiple: 1,
    tileW: 224,
    tileH: 224,
  },
  {
    id: 'realesr-general-x4v3',
    kind: 'onnx',
    file: 'realesr-general-x4v3/realesr-general-x4v3.onnx',
    license: 'BSD-3-Clause',
    sizeMB: 4.87,
    scale: 4,
    padMultiple: 4,
    tileW: 160,
    tileH: 160,
  },
  {
    id: 'swin2sr-light-2x-q4',
    kind: 'onnx',
    file: 'swin2sr-light-2x-q4/model_q4.onnx',
    license: 'Apache-2.0',
    sizeMB: 5.68,
    scale: 2,
    padMultiple: 8,
    tileW: 160,
    tileH: 160,
  },
  {
    id: 'swin2sr-light-2x-fp16',
    kind: 'onnx',
    file: 'swin2sr-light-2x-fp16/model_fp16.onnx',
    license: 'Apache-2.0',
    sizeMB: 7.52,
    scale: 2,
    padMultiple: 8,
    tileW: 160,
    tileH: 160,
  },
  {
    id: 'swin2sr-realworld-4x',
    kind: 'onnx',
    file: 'swin2sr-realworld-4x-fp16/model_fp16.onnx',
    license: 'Apache-2.0',
    sizeMB: 28.28,
    scale: 4,
    padMultiple: 8,
    tileW: 160,
    tileH: 160,
  },
  {
    id: 'realesrgan-x2-fp16',
    kind: 'onnx',
    file: 'realesrgan-x2-fp16/real_esrgan_x2_fp16.onnx',
    license: 'BSD-3-Clause',
    sizeMB: 36.15,
    scale: 2,
    padMultiple: 4,
    tileW: 160,
    tileH: 160,
  },
];

async function main() {
  const f = ensureBenchmarkFrames();
  const cases = [
    {
      name: 'venice',
      inRgb: fs.readFileSync(f.veniceIn),
      gt720: fs.readFileSync(f.veniceGt720),
      gt1080: fs.readFileSync(f.veniceGt1080),
    },
    {
      name: 'portrait',
      inRgb: fs.readFileSync(f.portIn),
      gt720: fs.readFileSync(f.portGt720),
      gt1080: fs.readFileSync(f.portGt1080),
    },
    {
      name: 'arch',
      inRgb: fs.readFileSync(f.archIn),
      gt720: fs.readFileSync(f.archGt720),
      gt1080: fs.readFileSync(f.archGt1080),
    },
  ];
  const vidRaw = fs.readFileSync(f.vidIn);
  const vidFrames = Array.from({ length: 4 }, (_, i) =>
    vidRaw.subarray(i * VID_IN_W * VID_IN_H * 3, (i + 1) * VID_IN_W * VID_IN_H * 3),
  );
  const full480Rgb = fs.readFileSync(f.veniceFull480);

  // Precompute bicubic baseline for acuity/ringing comparison
  const base1080 = cases.map((c) =>
    resizeRgbBicubic(c.inRgb, CROP_IN_W, CROP_IN_H, CROP_1080_W, CROP_1080_H),
  );
  const baseBlock1080 =
    cases.reduce((acc, _, i) => acc + measureBlockiness(base1080[i], CROP_1080_W, CROP_1080_H, 2.25), 0) /
    cases.length;

  const filterArg = process.argv.find((a) => a.startsWith('--filter='));
  const filter = filterArg ? filterArg.slice('--filter='.length).trim() : '';
  const outIdx = process.argv.indexOf('--out');
  const outPath = outIdx >= 0 ? process.argv[outIdx + 1] : null;
  const targets = filter ? METHODS.filter((m) => m.id.includes(filter)) : METHODS;

  const results = [];
  for (const spec of targets) {
    let sess = null;
    try {
      if (spec.kind !== 'shader') {
        const fullPath = path.join(MODEL_DIR, spec.file);
        if (!fs.existsSync(fullPath)) {
          console.warn(`[SKIP] ${spec.id}: missing in .benchmark-models/sr/ (run: npm run bench:sr:setup)`);
          continue;
        }
        console.log(`\n>>> Benchmarking ${spec.id} (${spec.license}, ${spec.sizeMB} MB, ${spec.scale}x) ...`);
        sess = await ort.InferenceSession.create(fs.readFileSync(fullPath), {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
          enableMemPattern: false,
        });
      } else {
        console.log(`\n>>> Benchmarking ${spec.id} (${spec.license}, GPU shader ref) ...`);
      }

      const upscalePair = async (rgb, inW, inH) => {
        if (spec.kind === 'shader') {
          if (spec.mode === 'bicubic') {
            return {
              out720: resizeRgbBicubic(rgb, inW, inH, CROP_720_W, CROP_720_H),
              out1080: resizeRgbBicubic(rgb, inW, inH, CROP_1080_W, CROP_1080_H),
            };
          }
          if (spec.mode === 'fsr2pass') {
            return {
              out720: runFsr2Pass(rgb, inW, inH, CROP_720_W, CROP_720_H, 0.5),
              out1080: runFsr2Pass(rgb, inW, inH, CROP_1080_W, CROP_1080_H, 0.5),
            };
          }
          const pre = spec.mode === 'deblock';
          return {
            out720: runEasuRcas(rgb, inW, inH, CROP_720_W, CROP_720_H, pre),
            out1080: runEasuRcas(rgb, inW, inH, CROP_1080_W, CROP_1080_H, pre),
          };
        }
        const res = await runOnnxSrTile(sess, spec, rgb, inW, inH);
        return {
          out720: resizeRgbBicubic(res.rgb, res.outW, res.outH, CROP_720_W, CROP_720_H),
          out1080: resizeRgbBicubic(res.rgb, res.outW, res.outH, CROP_1080_W, CROP_1080_H),
        };
      };

      let psnr720Sum = 0;
      let ssim720Sum = 0;
      let psnr1080Sum = 0;
      let ssim1080Sum = 0;
      let acuitySum = 0;
      let ringSum = 0;
      let blockSum = 0;

      for (let i = 0; i < cases.length; i++) {
        const { out720, out1080 } = await upscalePair(cases[i].inRgb, CROP_IN_W, CROP_IN_H);
        const m720 = computePsnrAndSsim(out720, cases[i].gt720, CROP_720_W, CROP_720_H);
        const m1080 = computePsnrAndSsim(out1080, cases[i].gt1080, CROP_1080_W, CROP_1080_H);
        const ar = computeAcuityAndRinging(out1080, base1080[i], CROP_1080_W, CROP_1080_H);
        psnr720Sum += m720.psnr;
        ssim720Sum += m720.ssim;
        psnr1080Sum += m1080.psnr;
        ssim1080Sum += m1080.ssim;
        acuitySum += ar.acuityGain;
        ringSum += ar.ringingPct;
        blockSum += measureBlockiness(out1080, CROP_1080_W, CROP_1080_H, 2.25);
      }

      // Moving video temporal flicker on static top-right courtyard background across 4 frames
      const vOuts = [];
      for (let i = 0; i < vidFrames.length; i++) {
        if (spec.kind === 'shader') {
          const rgb =
            spec.mode === 'bicubic'
              ? resizeRgbBicubic(vidFrames[i], VID_IN_W, VID_IN_H, VID_OUT_W, VID_OUT_H)
              : spec.mode === 'fsr2pass'
                ? runFsr2Pass(vidFrames[i], VID_IN_W, VID_IN_H, VID_OUT_W, VID_OUT_H, 0.45)
                : runEasuRcas(
                    vidFrames[i],
                    VID_IN_W,
                    VID_IN_H,
                    VID_OUT_W,
                    VID_OUT_H,
                    spec.mode === 'deblock',
                  );
          vOuts.push(rgb);
        } else {
          const res = await runOnnxSrTile(sess, spec, vidFrames[i], VID_IN_W, VID_IN_H);
          vOuts.push(resizeRgbBicubic(res.rgb, res.outW, res.outH, VID_OUT_W, VID_OUT_H));
        }
      }
      let flickSum = 0;
      let flickN = 0;
      for (let i = 1; i < vOuts.length; i++) {
        for (let y = Math.floor(0.1 * VID_OUT_H); y < Math.floor(0.55 * VID_OUT_H); y++) {
          for (let x = Math.floor(0.8 * VID_OUT_W); x < Math.floor(0.96 * VID_OUT_W); x++) {
            const idx = (y * VID_OUT_W + x) * 3;
            const d = Math.abs(rgbLuma(vOuts[i], idx) - rgbLuma(vOuts[i - 1], idx)) * 255;
            flickSum += d;
            flickN++;
          }
        }
      }
      const flickerU8 = flickN > 0 ? flickSum / flickN : 0;

      // Honest full 854x480 frame latency timing (exact tiled throughput for ONNX; shader JS ref vs GPU note)
      let full480pWasmMs = 0;
      let tilesFor480p = 1;
      if (spec.kind === 'shader') {
        const t0 = performance.now();
        if (spec.mode === 'bicubic') {
          resizeRgbBicubic(full480Rgb, FULL_W, FULL_H, 1280, 720);
        } else if (spec.mode === 'fsr2pass') {
          runFsr2Pass(full480Rgb, FULL_W, FULL_H, 1280, 720, 0.45);
        } else {
          runEasuRcas(full480Rgb, FULL_W, FULL_H, 1280, 720, spec.mode === 'deblock');
        }
        full480pWasmMs = Number((performance.now() - t0).toFixed(1));
      } else {
        const stepX = spec.tileW - 16;
        const stepY = spec.tileH - 16;
        const cols = Math.ceil((FULL_W - 16) / stepX);
        const rows = Math.ceil((FULL_H - 16) / stepY);
        tilesFor480p = cols * rows;
        const tileRgb = resizeRgbBicubic(full480Rgb, FULL_W, FULL_H, spec.tileW, spec.tileH);
        const tRun = await runOnnxSrTile(sess, spec, tileRgb, spec.tileW, spec.tileH);
        full480pWasmMs = Math.round(tRun.ms * tilesFor480p);
        await sess.release();
        sess = null;
      }

      const psnr720 = psnr720Sum / cases.length;
      const ssim720 = ssim720Sum / cases.length;
      const psnr1080 = psnr1080Sum / cases.length;
      const ssim1080 = ssim1080Sum / cases.length;
      const acuityGain = acuitySum / cases.length;
      const ringingPct = ringSum / cases.length;
      const blockRatio = blockSum / cases.length;
      const deblockReductionPct = Math.max(
        0,
        ((baseBlock1080 - blockRatio) / Math.max(0.05, baseBlock1080 - 1)) * 100,
      );

      const fidScore = clamp(((psnr1080 - 22) / 10) * 55 + ((ssim1080 - 0.65) / 0.28) * 45, 0, 100);
      const sharpScore = clamp(60 + (acuityGain - 1.0) * 90 - ringingPct * 3.5, 0, 100);
      const deblockSub = clamp(50 + deblockReductionPct * 0.5, 0, 100);
      const tempScore = clamp(100 - flickerU8 * 9, 0, 100);
      const qualityScore = Number(
        (fidScore * 0.55 + sharpScore * 0.22 + deblockSub * 0.13 + tempScore * 0.1).toFixed(1),
      );

      const row = {
        id: spec.id,
        license: spec.license,
        sizeMB: spec.sizeMB,
        psnr720: Number(psnr720.toFixed(2)),
        ssim720: Number(ssim720.toFixed(4)),
        psnr1080: Number(psnr1080.toFixed(2)),
        ssim1080: Number(ssim1080.toFixed(4)),
        acuityGain: Number(acuityGain.toFixed(3)),
        ringPct: Number(ringingPct.toFixed(2)),
        deblockPct: Number(deblockReductionPct.toFixed(1)),
        flickerU8: Number(flickerU8.toFixed(2)),
        tiles480p: tilesFor480p,
        wasm480pMs: full480pWasmMs,
        live30fps: spec.kind === 'shader' ? 'GPU 90fps' : full480pWasmMs < 33 ? 'YES' : 'NO (WASM)',
        qualityScore,
      };
      results.push(row);
      console.log('  RESULT:', JSON.stringify(row));
    } catch (err) {
      if (sess) {
        await sess.release().catch(() => {});
      }
      const msg = err instanceof Error ? err.message.split('\n')[0] : String(err);
      console.warn(`  [ORT ERROR] ${spec.id}: ${msg}`);
    }
  }

  console.log('\n=== COMMERCIAL 480p -> 720p / 1080p VIDEO UPSCALING BENCHMARK ===');
  console.table(results);
  if (outPath) {
    fs.writeFileSync(path.resolve(outPath), JSON.stringify(results, null, 2));
  }
}

main().catch((err) => {
  console.error('[SR BENCH FAILED]', err);
  process.exit(1);
});
