import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const MODEL_DIR = path.join(ROOT, '.benchmark-models');
const FRAME_DIR = path.join(MODEL_DIR, 'frames');
const FIXTURE_DIR = path.join(ROOT, 'tests/e2e/fixtures');
const ASSET_DIR = path.join(ROOT, 'public/assets');

ort.env.wasm.numThreads = 4;

const W = 336;
const H = 196;
const PANO_H = 168;

// Exact VR stereo projection physics matching SCREEN_VERT (portrait preset, 2.7m screen, 63mm IPD).
const SCREEN_Z = -2.7;
const IPD_M = 0.063;
const DEPTH_SCALE = 0.28;
const CONVERGENCE = 0.54;
const DEPTH_CONTRAST = 1.18;

function ensureFramesExtracted() {
  fs.mkdirSync(FRAME_DIR, { recursive: true });
  const specs = [
    {
      src: path.join(FIXTURE_DIR, 'portrait_person.jpg'),
      dst: path.join(FRAME_DIR, 'portrait_336x196.rgb'),
      w: W,
      h: H,
    },
    {
      src: path.join(FIXTURE_DIR, 'architecture_detail.jpg'),
      dst: path.join(FRAME_DIR, 'arch_336x196.rgb'),
      w: W,
      h: H,
    },
    {
      src: path.join(ASSET_DIR, 'venice_sunrise_ibl.jpg'),
      dst: path.join(FRAME_DIR, 'pano360_336x168.rgb'),
      w: W,
      h: PANO_H,
    },
    {
      src: path.join(FIXTURE_DIR, 'videos', 'moving_person.mp4'),
      dst: path.join(FRAME_DIR, 'video_12f_336x196.rgb'),
      w: W,
      h: H,
    },
  ];
  for (const s of specs) {
    if (fs.existsSync(s.dst) && fs.statSync(s.dst).size >= s.w * s.h * 3) {
      continue;
    }
    execFileSync(
      'ffmpeg',
      [
        '-y',
        '-loglevel',
        'error',
        '-i',
        s.src,
        '-vf',
        `scale=${s.w}:${s.h}:flags=lanczos`,
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        s.dst,
      ],
      { stdio: 'inherit' },
    );
  }
}

function depth01ToVrMeters(rawDepth) {
  const dCent = rawDepth - 0.5;
  const shaped = Math.max(
    0,
    Math.min(1, 0.5 + dCent * (DEPTH_CONTRAST - (DEPTH_CONTRAST - 1) * 4 * dCent * dCent)),
  );
  const absScreenZ = Math.abs(SCREEN_Z);
  const baseInvZ = 1 / absScreenZ;
  const depthRatio = DEPTH_SCALE / absScreenZ;
  const dSigned = shaped - CONVERGENCE;
  let deltaInvZ = 0;
  if (dSigned > 0) {
    const fgNorm = dSigned / Math.max(0.2, 1 - CONVERGENCE);
    const fgLifted = Math.max(0, fgNorm) ** 0.88;
    const maxPopD = 0.36;
    const rawPopD = fgLifted * depthRatio * 0.72;
    deltaInvZ = maxPopD * Math.tanh(rawPopD / maxPopD);
  } else {
    const bgNorm = -dSigned / Math.max(0.2, CONVERGENCE);
    const maxRecessD = Math.min(baseInvZ * 0.34, 0.16);
    const rawRecessD = bgNorm * depthRatio * 0.38;
    deltaInvZ = -maxRecessD * Math.tanh(rawRecessD / maxRecessD);
  }
  const targetInvZ = Math.max(baseInvZ * 0.52, Math.min(1 / 0.9, baseInvZ + deltaInvZ));
  return 1 / targetInvZ;
}

function vergenceDeg(distMeters) {
  return (2 * Math.atan(IPD_M / (2 * Math.max(0.5, distMeters))) * 180) / Math.PI;
}

function resizeRgbBilinear(src, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) return src;
  const out = new Uint8Array(dstW * dstH * 3);
  const sx = srcW / dstW;
  const sy = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const fy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    const wy0 = 1 - wy;
    for (let x = 0; x < dstW; x++) {
      const fx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;
      const wx0 = 1 - wx;
      const i00 = (y0 * srcW + x0) * 3;
      const i10 = (y0 * srcW + x1) * 3;
      const i01 = (y1 * srcW + x0) * 3;
      const i11 = (y1 * srcW + x1) * 3;
      const o = (y * dstW + x) * 3;
      for (let c = 0; c < 3; c++) {
        const top = src[i00 + c] * wx0 + src[i10 + c] * wx;
        const bot = src[i01 + c] * wx0 + src[i11 + c] * wx;
        out[o + c] = Math.round(top * wy0 + bot * wy);
      }
    }
  }
  return out;
}

function resizeF32Bilinear(src, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) return src;
  const out = new Float32Array(dstW * dstH);
  const sx = srcW / dstW;
  const sy = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const fy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < dstW; x++) {
      const fx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;
      const top = src[y0 * srcW + x0] * (1 - wx) + src[y0 * srcW + x1] * wx;
      const bot = src[y1 * srcW + x0] * (1 - wx) + src[y1 * srcW + x1] * wx;
      out[y * dstW + x] = top * (1 - wy) + bot * wy;
    }
  }
  return out;
}

function rgbToNchw(rgb, w, h, mode) {
  const n = w * h;
  const out = new Float32Array(3 * n);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  for (let i = 0; i < n; i++) {
    const r = rgb[i * 3] / 255;
    const g = rgb[i * 3 + 1] / 255;
    const b = rgb[i * 3 + 2] / 255;
    if (mode === '01') {
      out[i] = r;
      out[n + i] = g;
      out[2 * n + i] = b;
    } else {
      out[i] = (r - mean[0]) / std[0];
      out[n + i] = (g - mean[1]) / std[1];
      out[2 * n + i] = (b - mean[2]) / std[2];
    }
  }
  return out;
}

function linearDepthToDisp(zArr, maskArr) {
  const n = zArr.length;
  const pos = [];
  for (let i = 0; i < n; i += 4) {
    const v = zArr[i];
    if (Number.isFinite(v) && v > 1e-4 && (!maskArr || maskArr[i] > 0.3)) pos.push(v);
  }
  pos.sort((a, b) => a - b);
  const p01 = pos[Math.floor(pos.length * 0.01)] ?? 0.1;
  const floorZ = Math.max(1e-3, p01 * 0.25);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = zArr[i];
    if (maskArr && maskArr[i] < 0.25) {
      out[i] = 0;
    } else {
      const safeZ = Number.isFinite(v) && v > 0 ? Math.max(floorZ, v) : floorZ * 40;
      out[i] = 1 / safeZ;
    }
  }
  return out;
}

function normalizeSpatializer01(disp) {
  const n = disp.length;
  const samp = [];
  for (let i = 0; i < n; i += 4) {
    if (Number.isFinite(disp[i])) samp.push(disp[i]);
  }
  samp.sort((a, b) => a - b);
  const lo = samp[Math.floor(samp.length * 0.02)] ?? 0;
  const p25 = samp[Math.floor(samp.length * 0.25)] ?? lo;
  const med = samp[Math.floor(samp.length * 0.5)] ?? lo;
  const p75 = samp[Math.floor(samp.length * 0.75)] ?? med;
  const hi = samp[Math.min(samp.length - 1, Math.floor(samp.length * 0.98))] ?? 1;
  const range = hi - lo;
  const inv = range > 1e-6 ? 1 / range : 0;
  const medNorm = range > 1e-6 ? Math.max(0.2, Math.min(0.8, (med - lo) * inv)) : 0.5;
  const iqrNorm = range > 1e-6 ? Math.max(0.1, Math.min(0.9, (p75 - p25) * inv)) : 0.5;
  const bimodalT = Math.max(0, Math.min(1, (iqrNorm - 0.36) / (0.62 - 0.36)));
  const gamma = 0.82 + bimodalT * 0.08;
  const slope = 4.0 - bimodalT * 1.3;
  const sigmoidMix = 0.4 - bimodalT * 0.2;

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let norm = (disp[i] - lo) * inv;
    if (norm < 0) norm = 0;
    else if (norm > 1) norm = 1;
    const gExp = norm ** gamma;
    const sig = 1 / (1 + Math.exp(-(norm - medNorm) * slope));
    const v = (1 - sigmoidMix) * gExp + sigmoidMix * sig;
    out[i] = Math.max(0, Math.min(1, v));
  }
  return out;
}

function computeEdgeAndHaloMetrics(depth01, rgb, w, h) {
  const rgbGrad = new Float32Array(w * h);
  const depGrad = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      depGrad[i] = Math.hypot(depth01[i + 1] - depth01[i - 1], depth01[i + w] - depth01[i - w]);
      let g2 = 0;
      for (let c = 0; c < 3; c++) {
        const dxC = (rgb[(i + 1) * 3 + c] - rgb[(i - 1) * 3 + c]) / 255;
        const dyC = (rgb[(i + w) * 3 + c] - rgb[(i - w) * 3 + c]) / 255;
        g2 += dxC * dxC + dyC * dyC;
      }
      rgbGrad[i] = Math.sqrt(g2);
    }
  }
  const dSorted = Array.from(depGrad)
    .filter((v) => v > 0)
    .sort((a, b) => a - b);
  const dThresh = Math.max(0.06, dSorted[Math.floor(dSorted.length * 0.92)] ?? 0.1);
  const cSorted = Array.from(rgbGrad)
    .filter((v) => v > 0)
    .sort((a, b) => a - b);
  const cThresh = Math.max(0.12, cSorted[Math.floor(cSorted.length * 0.82)] ?? 0.18);

  let depEdgeN = 0;
  let alignedN = 0;
  let haloSum = 0;
  let haloN = 0;
  for (let y = 4; y < h - 4; y++) {
    for (let x = 4; x < w - 4; x++) {
      const i = y * w + x;
      if (depGrad[i] >= dThresh) {
        depEdgeN++;
        let hit = false;
        for (let oy = -1; oy <= 1 && !hit; oy++) {
          for (let ox = -1; ox <= 1; ox++) {
            if (rgbGrad[(y + oy) * w + (x + ox)] >= cThresh) {
              hit = true;
              break;
            }
          }
        }
        if (hit) alignedN++;
        const dx = Math.abs(depth01[i + 1] - depth01[i - 1]);
        if (
          dx > 0.12 &&
          dx >= Math.abs(depth01[i + 2] - depth01[i]) &&
          dx >= Math.abs(depth01[i] - depth01[i - 2])
        ) {
          const leftSide = depth01[i - 3];
          const rightSide = depth01[i + 3];
          const farBg = Math.min(depth01[i - 6] ?? leftSide, depth01[i + 6] ?? rightSide);
          const nearFg = Math.max(depth01[i - 2], depth01[i + 2]);
          const bgNearEdge = Math.min(leftSide, rightSide);
          const span = Math.max(0.1, nearFg - farBg);
          haloSum += Math.max(0, bgNearEdge - farBg) / span;
          haloN++;
        }
      }
    }
  }
  return {
    precision: depEdgeN > 0 ? alignedN / depEdgeN : 0,
    haloBleed: haloN > 0 ? haloSum / haloN : 0,
  };
}

function rectMean(buf, w, h, x0, y0, x1, y1) {
  const ix0 = Math.max(0, Math.floor(x0 * w));
  const iy0 = Math.max(0, Math.floor(y0 * h));
  const ix1 = Math.min(w, Math.ceil(x1 * w));
  const iy1 = Math.min(h, Math.ceil(y1 * h));
  let s = 0;
  let n = 0;
  for (let y = iy0; y < iy1; y++) {
    for (let x = ix0; x < ix1; x++) {
      s += buf[y * w + x];
      n++;
    }
  }
  return n > 0 ? s / n : 0;
}

function rectPercentile(buf, w, h, x0, y0, x1, y1, p) {
  const ix0 = Math.max(0, Math.floor(x0 * w));
  const iy0 = Math.max(0, Math.floor(y0 * h));
  const ix1 = Math.min(w, Math.ceil(x1 * w));
  const iy1 = Math.min(h, Math.ceil(y1 * h));
  const arr = [];
  for (let y = iy0; y < iy1; y++) {
    for (let x = ix0; x < ix1; x++) arr.push(buf[y * w + x]);
  }
  arr.sort((a, b) => a - b);
  return arr[Math.min(arr.length - 1, Math.floor(arr.length * p))] ?? 0;
}

function depthLayerEntropy(buf) {
  const bins = new Int32Array(16);
  for (let i = 0; i < buf.length; i++) {
    const b = Math.min(15, Math.max(0, Math.floor(buf[i] * 16)));
    bins[b]++;
  }
  let ent = 0;
  for (let b = 0; b < 16; b++) {
    if (bins[b] > 0) {
      const p = bins[b] / buf.length;
      ent -= p * Math.log2(p);
    }
  }
  return ent / 4;
}

function rectHighPassStdU8(buf, w, h, x0, y0, x1, y1) {
  const ix0 = Math.max(1, Math.floor(x0 * w));
  const iy0 = Math.max(1, Math.floor(y0 * h));
  const ix1 = Math.min(w - 1, Math.ceil(x1 * w));
  const iy1 = Math.min(h - 1, Math.ceil(y1 * h));
  let s2 = 0;
  let n = 0;
  for (let y = iy0; y < iy1; y++) {
    for (let x = ix0; x < ix1; x++) {
      const i = y * w + x;
      const avg = 0.25 * (buf[i - 1] + buf[i + 1] + buf[i - w] + buf[i + w]);
      const r = (buf[i] - avg) * 255;
      s2 += r * r;
      n++;
    }
  }
  return n > 0 ? Math.sqrt(s2 / n) : 0;
}

const MODELS = [
  {
    id: 'v2-small-q4',
    license: 'Apache-2.0',
    sizeMB: 27.7,
    graph: 'v2-small-q4/model_q4.onnx',
    data: 'v2-small-q4/model_q4.onnx_data',
    dataName: 'model_q4.onnx_data',
    kind: 'da2',
  },
  {
    id: 'v2-small-fp16',
    license: 'Apache-2.0',
    sizeMB: 50.6,
    graph: 'v2-small-fp16/model_fp16.onnx',
    data: 'v2-small-fp16/model_fp16.onnx_data',
    dataName: 'model_fp16.onnx_data',
    kind: 'da2',
  },
  {
    id: 'v3-small-fp32',
    license: 'Apache-2.0',
    sizeMB: 105.3,
    graph: 'v3-small/model.onnx',
    data: 'v3-small/model.onnx_data',
    dataName: 'model.onnx_data',
    kind: 'da3',
  },
  {
    id: 'v3-small-fp16',
    license: 'Apache-2.0',
    sizeMB: 53.0,
    graph: 'v3-small-fp16/model_fp16.onnx',
    kind: 'da3',
  },
  {
    id: 'v3-small-q8',
    license: 'Apache-2.0',
    sizeMB: 28.9,
    graph: 'v3-small-q8/model_quantized.onnx',
    kind: 'da3',
  },
  {
    id: 'v3-base-fp32',
    license: 'Apache-2.0',
    sizeMB: 412.7,
    graph: 'v3-base/model.onnx',
    data: 'v3-base/model.onnx_data',
    dataName: 'model.onnx_data',
    kind: 'da3',
  },
  {
    id: 'distill-small-fp32',
    license: 'MIT/Apache-2.0',
    sizeMB: 99.0,
    graph: 'distill-small-fp32/model.onnx',
    kind: 'distill518',
  },
  {
    id: 'moge2-vits-t400',
    license: 'MIT',
    sizeMB: 140.9,
    graph: 'moge2-vits/model.onnx',
    kind: 'moge2',
    numTokens: 400n,
  },
  {
    id: 'moge2-vits-t800',
    license: 'MIT',
    sizeMB: 140.9,
    graph: 'moge2-vits/model.onnx',
    kind: 'moge2',
    numTokens: 800n,
  },
];

async function runModel(spec, sess, rgb, w, h) {
  const t0 = performance.now();
  if (spec.kind === 'da3' || spec.kind === 'da2') {
    const nchw = rgbToNchw(rgb, w, h, 'imagenet');
    const dims = spec.kind === 'da3' ? [1, 1, 3, h, w] : [1, 3, h, w];
    const inName = sess.inputNames[0];
    const outName = sess.outputNames.includes('predicted_depth') ? 'predicted_depth' : sess.outputNames[0];
    const out = await sess.run({ [inName]: new ort.Tensor('float32', nchw, dims) }, [outName]);
    const ms = performance.now() - t0;
    const raw = out[outName].data;
    const disp = spec.kind === 'da3' ? linearDepthToDisp(raw) : raw;
    return { depth01: normalizeSpatializer01(disp), ms };
  }
  if (spec.kind === 'distill518') {
    const rgb518 = resizeRgbBilinear(rgb, w, h, 518, 518);
    const nchw = rgbToNchw(rgb518, 518, 518, 'imagenet');
    const out = await sess.run({ input: new ort.Tensor('float32', nchw, [1, 3, 518, 518]) }, ['output']);
    const ms = performance.now() - t0;
    const resampled = resizeF32Bilinear(out.output.data, 518, 518, w, h);
    return { depth01: normalizeSpatializer01(resampled), ms };
  }
  if (spec.kind === 'moge2') {
    const nchw = rgbToNchw(rgb, w, h, '01');
    const out = await sess.run({
      image: new ort.Tensor('float32', nchw, [1, 3, h, w]),
      num_tokens: new ort.Tensor('int64', BigInt64Array.from([spec.numTokens]), []),
    });
    const ms = performance.now() - t0;
    const pts = out.points.data;
    const mask = out.mask.data;
    const n = w * h;
    const zArr = new Float32Array(n);
    for (let i = 0; i < n; i++) zArr[i] = pts[i * 3 + 2];
    const disp = linearDepthToDisp(zArr, mask);
    return { depth01: normalizeSpatializer01(disp), ms };
  }
  throw new Error(`Unknown kind ${spec.kind}`);
}

async function main() {
  ensureFramesExtracted();
  const meta = JSON.parse(
    fs.readFileSync(path.join(FIXTURE_DIR, 'videos', 'moving_person_meta.json'), 'utf8'),
  );
  const portraitRgb = fs.readFileSync(path.join(FRAME_DIR, 'portrait_336x196.rgb'));
  const archRgb = fs.readFileSync(path.join(FRAME_DIR, 'arch_336x196.rgb'));
  const panoRgb = fs.readFileSync(path.join(FRAME_DIR, 'pano360_336x168.rgb'));
  const videoAllRgb = fs.readFileSync(path.join(FRAME_DIR, 'video_12f_336x196.rgb'));
  const videoFrames = Array.from({ length: 12 }, (_, f) =>
    videoAllRgb.subarray(f * W * H * 3, (f + 1) * W * H * 3),
  );

  const filterArg = process.argv.find((a) => a.startsWith('--filter='));
  const filter = filterArg ? filterArg.slice('--filter='.length).trim() : '';
  const outIdx = process.argv.indexOf('--out');
  const outPath = outIdx >= 0 ? process.argv[outIdx + 1] : null;
  const targets = filter ? MODELS.filter((m) => m.id.includes(filter)) : MODELS;

  const results = [];
  for (const spec of targets) {
    const graphPath = path.join(MODEL_DIR, spec.graph);
    const dataPath = spec.data ? path.join(MODEL_DIR, spec.data) : null;
    if (!fs.existsSync(graphPath) || (dataPath && !fs.existsSync(dataPath))) {
      console.warn(`[SKIP] ${spec.id}: missing in .benchmark-models/ (run: npm run bench:models:setup)`);
      continue;
    }
    console.log(`\n>>> Benchmarking ${spec.id} (${spec.license}, ${spec.sizeMB} MB) ...`);
    const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    if (dataPath) {
      opts.externalData = [{ path: spec.dataName, data: fs.readFileSync(dataPath) }];
    }
    const sess = await ort.InferenceSession.create(fs.readFileSync(graphPath), opts);
    const pRes = await runModel(spec, sess, portraitRgb, W, H);
    const aRes = await runModel(spec, sess, archRgb, W, H);
    const panoRes = await runModel(spec, sess, panoRgb, W, PANO_H);

    const vDepths = [];
    const vTimes = [];
    for (let f = 0; f < 12; f++) {
      const r = await runModel(spec, sess, videoFrames[f], W, H);
      vDepths.push(r.depth01);
      vTimes.push(r.ms);
    }
    await sess.release();

    const portFgP90 = rectPercentile(pRes.depth01, W, H, 0.36, 0.2, 0.64, 0.85, 0.9);
    const portFgP20 = rectPercentile(pRes.depth01, W, H, 0.36, 0.2, 0.64, 0.85, 0.2);
    const portBgMed =
      0.5 *
      (rectPercentile(pRes.depth01, W, H, 0.02, 0.05, 0.22, 0.5, 0.5) +
        rectPercentile(pRes.depth01, W, H, 0.78, 0.05, 0.98, 0.5, 0.5));
    const fgNearM = depth01ToVrMeters(portFgP90);
    const fgEdgeM = depth01ToVrMeters(portFgP20);
    const bgWallM = depth01ToVrMeters(portBgMed);
    const vrPopM = Math.abs(SCREEN_Z) - fgNearM;
    const vrFaceRoundCm = Math.max(0, (fgEdgeM - fgNearM) * 100);
    const vrVergenceSpanDeg = vergenceDeg(fgNearM) - vergenceDeg(bgWallM);

    const portEdge = computeEdgeAndHaloMetrics(pRes.depth01, portraitRgb, W, H);
    const archEdge = computeEdgeAndHaloMetrics(aRes.depth01, archRgb, W, H);
    const avgEdgePrec = 0.5 * (portEdge.precision + archEdge.precision);
    const avgHaloBleed = 0.5 * (portEdge.haloBleed + archEdge.haloBleed);

    const layerRichness = 0.5 * (depthLayerEntropy(aRes.depth01) + depthLayerEntropy(panoRes.depth01));
    const panoGround = rectMean(panoRes.depth01, W, PANO_H, 0.1, 0.72, 0.9, 0.95);
    const panoPalace = rectMean(panoRes.depth01, W, PANO_H, 0.25, 0.42, 0.75, 0.65);
    const panoSky = rectMean(panoRes.depth01, W, PANO_H, 0.1, 0.05, 0.9, 0.28);
    const panoOrderOk = panoGround > panoSky + 0.25 && panoPalace > panoSky + 0.1;
    const surfaceNoiseU8 =
      0.5 *
      (rectHighPassStdU8(pRes.depth01, W, H, 0.03, 0.05, 0.22, 0.45) +
        rectHighPassStdU8(panoRes.depth01, W, PANO_H, 0.1, 0.05, 0.9, 0.25));

    let vidFgPopMSum = 0;
    let vidWakeLeakSum = 0;
    let vidWakeN = 0;
    let bgJitterCmSum = 0;
    let bgJitterN = 0;
    const staticWallDepthsM = [];

    for (let f = 0; f < 12; f++) {
      const [bx0, by0, bx1, by1] = meta.frames[f].personBboxNorm;
      const padX = (bx1 - bx0) * 0.2;
      const fg = rectMean(vDepths[f], W, H, bx0 + padX, by0 + 0.12, bx1 - padX, by1 - 0.12);
      const bg =
        bx0 > 0.35
          ? rectMean(vDepths[f], W, H, 0.02, 0.15, 0.18, 0.75)
          : rectMean(vDepths[f], W, H, 0.82, 0.15, 0.98, 0.75);
      vidFgPopMSum += depth01ToVrMeters(bg) - depth01ToVrMeters(fg);

      if (f <= 5) {
        staticWallDepthsM.push(depth01ToVrMeters(rectMean(vDepths[f], W, H, 0.82, 0.1, 0.98, 0.6)));
      }
      if (f >= 1 && f <= 7) {
        const [px0, py0, px1, py1] = meta.frames[f - 1].personBboxNorm;
        if (bx0 > px0 + 0.02) {
          const wake = rectMean(vDepths[f], W, H, px0, py0 + 0.15, Math.min(bx0 - 0.01, px1), py1 - 0.15);
          vidWakeLeakSum += Math.max(0, wake - bg) / Math.max(0.05, fg - bg);
          vidWakeN++;
        }
        if (f <= 5) {
          let cmSum = 0;
          let cnt = 0;
          for (let y = Math.floor(0.1 * H); y < Math.floor(0.6 * H); y++) {
            for (let x = Math.floor(0.82 * W); x < Math.floor(0.98 * W); x++) {
              const z0 = depth01ToVrMeters(vDepths[f - 1][y * W + x]);
              const z1 = depth01ToVrMeters(vDepths[f][y * W + x]);
              cmSum += Math.abs(z1 - z0) * 100;
              cnt++;
            }
          }
          bgJitterCmSum += cmSum / cnt;
          bgJitterN++;
        }
      }
    }

    const vrBreathingCm = (Math.max(...staticWallDepthsM) - Math.min(...staticWallDepthsM)) * 100;
    const vrBgJitterCm = bgJitterN > 0 ? bgJitterCmSum / bgJitterN : 0;
    const avgWakeLeak = vidWakeN > 0 ? vidWakeLeakSum / vidWakeN : 0;
    const avgVidStereoSepM = vidFgPopMSum / 12;

    vTimes.sort((a, b) => a - b);
    const medMs = Math.round(vTimes[Math.floor(vTimes.length / 2)]);

    const popSub = Math.min(1, vrPopM / 0.55) * 0.45 + Math.min(1, avgVidStereoSepM / 0.85) * 0.35;
    const roundSub =
      vrFaceRoundCm < 4
        ? vrFaceRoundCm / 4
        : vrFaceRoundCm <= 26
          ? 1.0
          : Math.max(0.4, 1 - (vrFaceRoundCm - 26) / 30);
    const vrPresenceScore = (popSub + roundSub * 0.2) * 100;
    const silhouetteScore = Math.min(1, avgEdgePrec / 0.88) * 60 + Math.max(0, 1 - avgHaloBleed * 1.8) * 40;
    const richnessScore = Math.min(1, layerRichness / 0.85) * 70 + (panoOrderOk ? 30 : 10);
    const comfortScore =
      Math.max(0, 1 - vrBreathingCm / 25) * 40 +
      Math.max(0, 1 - vrBgJitterCm / 10) * 35 +
      Math.max(0, 1 - avgWakeLeak * 1.4) * 25;
    const smoothScore = Math.max(0, 100 - surfaceNoiseU8 * 18);
    const vrScore = Number(
      (
        vrPresenceScore * 0.25 +
        silhouetteScore * 0.25 +
        richnessScore * 0.2 +
        comfortScore * 0.22 +
        smoothScore * 0.08
      ).toFixed(1),
    );

    const row = {
      id: spec.id,
      license: spec.license,
      sizeMB: spec.sizeMB,
      wasmMs: medMs,
      vrPopM: Number(vrPopM.toFixed(2)),
      faceRoundCm: Number(vrFaceRoundCm.toFixed(1)),
      vergDeg: Number(vrVergenceSpanDeg.toFixed(2)),
      edgePrecPct: Number((avgEdgePrec * 100).toFixed(1)),
      haloBleed: Number(avgHaloBleed.toFixed(3)),
      richness: Number(layerRichness.toFixed(3)),
      breatheCm: Number(vrBreathingCm.toFixed(1)),
      jitterCm: Number(vrBgJitterCm.toFixed(1)),
      wakeLeak: Number(avgWakeLeak.toFixed(3)),
      panoOk: panoOrderOk,
      vrScore,
    };
    results.push(row);
    console.log('  RESULT:', JSON.stringify(row));
  }

  if (results.length === 0) {
    throw new Error('No benchmark models found in .benchmark-models/. Run: npm run bench:models:setup');
  }
  results.sort((a, b) => b.vrScore - a.vrScore);
  console.log('\n=== COMMERCIAL DEPTH MODELS: VR DEPTH EXPERIENCE BENCHMARK ===');
  console.table(results);
  if (outPath) {
    fs.writeFileSync(path.resolve(outPath), JSON.stringify(results, null, 2));
  }
}

main().catch((err) => {
  console.error('[BENCH FAILED]', err);
  process.exit(1);
});
