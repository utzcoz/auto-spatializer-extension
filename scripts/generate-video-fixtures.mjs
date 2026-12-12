#!/usr/bin/env node
/**
 * Reproducible multi-pattern synthetic video fixture generator.
 *
 * Composites chroma-keyed subjects over still backgrounds (tests/e2e/fixtures/sources)
 * into short H.264 test videos that each stress one real-world spatialization pattern
 * (camera pan, dolly-in, crossing subjects at different depths, static talking head,
 * fast motion blur, dissolve/fade transitions, letterboxed cinema with burnt-in
 * subtitles, vertical low-light noisy phone video, flat cartoon animation, and a
 * foreground occluder wipe). Every frame records exact ground truth (subject boxes,
 * depth ranks, static background regions, flat letterbox regions, subtitle boxes,
 * transitions) so tests/e2e/video_patterns_eval.mjs can score the live renderer.
 *
 * Usage: node scripts/generate-video-fixtures.mjs [--only name1,name2]
 */
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const srcDir = path.join(rootDir, 'tests/e2e/fixtures/sources');
const outDir = path.join(rootDir, 'tests/e2e/fixtures/videos');
const FPS = 2;

const FONT_CANDIDATES = [
  '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  '/usr/share/fonts/TTF/DejaVuSans-Bold.ttf',
  '/usr/share/fonts/truetype/lato/Lato-Bold.ttf',
];

// ---------------------------------------------------------------------------
// Image I/O helpers (ffmpeg-backed decode, float RGBA buffers)
// ---------------------------------------------------------------------------

function probeSize(file) {
  const out = execFileSync('ffprobe', [
    '-v',
    'error',
    '-select_streams',
    'v:0',
    '-show_entries',
    'stream=width,height',
    '-of',
    'csv=p=0',
    file,
  ])
    .toString()
    .trim();
  const [w, h] = out.split(',').map(Number);
  return { w, h };
}

/** Decodes an image to a straight-alpha Float32 RGBA buffer, resized to (w, h). */
function loadRgba(file, w, h) {
  const raw = execFileSync(
    'ffmpeg',
    [
      '-v',
      'error',
      '-i',
      file,
      '-vf',
      `scale=${w}:${h}:flags=lanczos`,
      '-frames:v',
      '1',
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgba',
      '-',
    ],
    { maxBuffer: 1 << 28 },
  );
  const px = new Float32Array(w * h * 4);
  for (let i = 0; i < px.length; i++) px[i] = raw[i];
  return { w, h, px };
}

function loadScaledToHeight(file, h) {
  const s = probeSize(file);
  const w = Math.round((s.w * h) / s.h);
  return loadRgba(file, w, h);
}

function smoothstep(e0, e1, x) {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Chroma-distance keying in YCbCr space (key color sampled from the image border)
 * with green despill. Returns a tightly cropped premultiplied RGBA sprite.
 */
function keyGreenSprite(img) {
  const { w, h, px } = img;
  const cb = (r, g, b) => -0.169 * r - 0.331 * g + 0.5 * b;
  const cr = (r, g, b) => 0.5 * r - 0.419 * g - 0.081 * b;
  const border = [];
  for (let x = 0; x < w; x += 4) {
    border.push(x, w * (h - 1) + x);
  }
  for (let y = 0; y < h; y += 4) {
    border.push(y * w, y * w + w - 1);
  }
  const cbs = border.map((i) => cb(px[i * 4], px[i * 4 + 1], px[i * 4 + 2])).sort((a, b) => a - b);
  const crs = border.map((i) => cr(px[i * 4], px[i * 4 + 1], px[i * 4 + 2])).sort((a, b) => a - b);
  const kCb = cbs[cbs.length >> 1];
  const kCr = crs[crs.length >> 1];
  const alpha = new Float32Array(w * h);
  let x0 = w;
  let y0 = h;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const r = px[i * 4];
      const g = px[i * 4 + 1];
      const b = px[i * 4 + 2];
      const d = Math.hypot(cb(r, g, b) - kCb, cr(r, g, b) - kCr);
      const a = smoothstep(26, 58, d);
      alpha[i] = a;
      if (a > 0.02) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  const sw = x1 - x0 + 1;
  const sh = y1 - y0 + 1;
  const out = new Float32Array(sw * sh * 4);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const si = (y + y0) * w + (x + x0);
      const di = (y * sw + x) * 4;
      const a = alpha[si];
      const r = px[si * 4];
      let g = px[si * 4 + 1];
      const b = px[si * 4 + 2];
      // Despill: green may never exceed the stronger of red/blue.
      g = Math.min(g, Math.max(r, b));
      out[di] = r * a;
      out[di + 1] = g * a;
      out[di + 2] = b * a;
      out[di + 3] = a;
    }
  }
  return { w: sw, h: sh, px: out };
}

/** Separable tent-filter resampling (handles both up- and down-scaling cleanly). */
function resample(img, dw, dh) {
  const resample1d = (src, sw, sh, outW, horizontal) => {
    const outLen = horizontal ? outW * sh : sw * outW;
    const dst = new Float32Array(outLen * 4);
    const inLen = horizontal ? sw : sh;
    const scale = inLen / outW;
    const support = Math.max(1, scale);
    const lines = horizontal ? sh : sw;
    for (let line = 0; line < lines; line++) {
      for (let o = 0; o < outW; o++) {
        const center = (o + 0.5) * scale - 0.5;
        const lo = Math.max(0, Math.floor(center - support));
        const hi = Math.min(inLen - 1, Math.ceil(center + support));
        let r = 0;
        let g = 0;
        let b = 0;
        let a = 0;
        let wsum = 0;
        for (let k = lo; k <= hi; k++) {
          const wt = Math.max(0, 1 - Math.abs(k - center) / support);
          if (wt <= 0) continue;
          const si = horizontal ? (line * sw + k) * 4 : (k * sw + line) * 4;
          r += src[si] * wt;
          g += src[si + 1] * wt;
          b += src[si + 2] * wt;
          a += src[si + 3] * wt;
          wsum += wt;
        }
        const di = horizontal ? (line * outW + o) * 4 : (o * sw + line) * 4;
        const inv = wsum > 0 ? 1 / wsum : 0;
        dst[di] = r * inv;
        dst[di + 1] = g * inv;
        dst[di + 2] = b * inv;
        dst[di + 3] = a * inv;
      }
    }
    return dst;
  };
  const tmp = resample1d(img.px, img.w, img.h, dw, true);
  const out = resample1d(tmp, dw, img.h, dh, false);
  return { w: dw, h: dh, px: out };
}

function scaleSpriteToHeight(sprite, h) {
  const th = Math.max(2, Math.round(h));
  const tw = Math.max(2, Math.round((sprite.w * th) / sprite.h));
  return resample(sprite, tw, th);
}

// ---------------------------------------------------------------------------
// Frame composition with exact ground-truth bounding boxes
// ---------------------------------------------------------------------------

function makeFrame(w, h) {
  return { w, h, rgb: new Float32Array(w * h * 3) };
}

/** Copies a (cx, cy, cw, ch) crop of a straight-alpha background into the frame. */
function drawBackground(frame, bg, cx = 0, cy = 0, cw = bg.w, ch = bg.h) {
  let src = bg;
  let ox = cx;
  let oy = cy;
  if (cw !== frame.w || ch !== frame.h) {
    const crop = { w: Math.round(cw), h: Math.round(ch), px: null };
    crop.px = new Float32Array(crop.w * crop.h * 4);
    for (let y = 0; y < crop.h; y++) {
      for (let x = 0; x < crop.w; x++) {
        const sx = Math.min(bg.w - 1, Math.max(0, Math.round(cx) + x));
        const sy = Math.min(bg.h - 1, Math.max(0, Math.round(cy) + y));
        const si = (sy * bg.w + sx) * 4;
        const di = (y * crop.w + x) * 4;
        crop.px[di] = bg.px[si];
        crop.px[di + 1] = bg.px[si + 1];
        crop.px[di + 2] = bg.px[si + 2];
        crop.px[di + 3] = 255;
      }
    }
    src = resample(crop, frame.w, frame.h);
    ox = 0;
    oy = 0;
  }
  for (let y = 0; y < frame.h; y++) {
    for (let x = 0; x < frame.w; x++) {
      const sx = Math.min(src.w - 1, Math.max(0, Math.round(ox) + x));
      const sy = Math.min(src.h - 1, Math.max(0, Math.round(oy) + y));
      const si = (sy * src.w + sx) * 4;
      const di = (y * frame.w + x) * 3;
      frame.rgb[di] = src.px[si];
      frame.rgb[di + 1] = src.px[si + 1];
      frame.rgb[di + 2] = src.px[si + 2];
    }
  }
}

/** Alpha-composites a premultiplied sprite at integer (x, y); returns its exact bbox. */
function drawSprite(frame, sprite, x, y, opacity = 1) {
  const ix = Math.round(x);
  const iy = Math.round(y);
  let bx0 = frame.w;
  let by0 = frame.h;
  let bx1 = -1;
  let by1 = -1;
  for (let sy = 0; sy < sprite.h; sy++) {
    const fy = iy + sy;
    if (fy < 0 || fy >= frame.h) continue;
    for (let sx = 0; sx < sprite.w; sx++) {
      const fx = ix + sx;
      if (fx < 0 || fx >= frame.w) continue;
      const si = (sy * sprite.w + sx) * 4;
      const a = sprite.px[si + 3] * opacity;
      if (a <= 0.001) continue;
      const di = (fy * frame.w + fx) * 3;
      frame.rgb[di] = sprite.px[si] * opacity + frame.rgb[di] * (1 - a);
      frame.rgb[di + 1] = sprite.px[si + 1] * opacity + frame.rgb[di + 1] * (1 - a);
      frame.rgb[di + 2] = sprite.px[si + 2] * opacity + frame.rgb[di + 2] * (1 - a);
      if (a > 0.5) {
        if (fx < bx0) bx0 = fx;
        if (fx > bx1) bx1 = fx;
        if (fy < by0) by0 = fy;
        if (fy > by1) by1 = fy;
      }
    }
  }
  if (bx1 < 0) return null;
  return [bx0 / frame.w, by0 / frame.h, (bx1 + 1) / frame.w, (by1 + 1) / frame.h].map((v) =>
    Number(v.toFixed(4)),
  );
}

function blendFrames(a, b, t) {
  const out = makeFrame(a.w, a.h);
  for (let i = 0; i < out.rgb.length; i++) out.rgb[i] = a.rgb[i] * (1 - t) + b.rgb[i] * t;
  return out;
}

function scaleFrame(f, gain) {
  const out = makeFrame(f.w, f.h);
  for (let i = 0; i < out.rgb.length; i++) out.rgb[i] = f.rgb[i] * gain;
  return out;
}

function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Adds luma-correlated Gaussian sensor noise (sigma in u8 units). */
function addSensorNoise(frame, sigma, seed) {
  const rnd = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(1e-9, rnd());
    const v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  for (let i = 0; i < frame.w * frame.h; i++) {
    const nl = gauss() * sigma;
    for (let c = 0; c < 3; c++) {
      frame.rgb[i * 3 + c] += nl + gauss() * sigma * 0.35;
    }
  }
}

function applyLetterbox(frame, barPx) {
  for (let y = 0; y < frame.h; y++) {
    if (y >= barPx && y < frame.h - barPx) continue;
    frame.rgb.fill(0, y * frame.w * 3, (y + 1) * frame.w * 3);
  }
}

/** Renders subtitle text into a premultiplied sprite using black/white difference matting. */
function renderSubtitleSprite(text, width, fontSize, tmpDir) {
  const font = FONT_CANDIDATES.find((f) => fs.existsSync(f));
  if (!font) throw new Error('No TTF font found for subtitle rendering');
  const textFile = path.join(tmpDir, `sub_${Date.now()}_${Math.random().toString(36).slice(2)}.txt`);
  fs.writeFileSync(textFile, text);
  const h = Math.round(fontSize * 1.9);
  const render = (bgHex) =>
    execFileSync(
      'ffmpeg',
      [
        '-v',
        'error',
        '-f',
        'lavfi',
        '-i',
        `color=c=${bgHex}:s=${width}x${h}`,
        '-vf',
        `drawtext=fontfile=${font}:textfile=${textFile}:fontsize=${fontSize}:fontcolor=white:` +
          'borderw=3:bordercolor=black:x=(w-text_w)/2:y=(h-text_h)/2',
        '-frames:v',
        '1',
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        '-',
      ],
      { maxBuffer: 1 << 26 },
    );
  const onBlack = render('black');
  const onWhite = render('white');
  const px = new Float32Array(width * h * 4);
  for (let i = 0; i < width * h; i++) {
    let aSum = 0;
    for (let c = 0; c < 3; c++) aSum += 1 - (onWhite[i * 3 + c] - onBlack[i * 3 + c]) / 255;
    const a = Math.max(0, Math.min(1, aSum / 3));
    px[i * 4] = onBlack[i * 3];
    px[i * 4 + 1] = onBlack[i * 3 + 1];
    px[i * 4 + 2] = onBlack[i * 3 + 2];
    px[i * 4 + 3] = a;
  }
  fs.rmSync(textFile, { force: true });
  return { w: width, h, px };
}

function encodeMp4(frames, file) {
  const { w, h } = frames[0];
  const buf = Buffer.alloc(w * h * 3 * frames.length);
  let o = 0;
  for (const f of frames) {
    for (let i = 0; i < f.rgb.length; i++) buf[o++] = Math.max(0, Math.min(255, Math.round(f.rgb[i])));
  }
  const res = spawnSync(
    'ffmpeg',
    [
      '-y',
      '-v',
      'error',
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgb24',
      '-s',
      `${w}x${h}`,
      '-r',
      String(FPS),
      '-i',
      '-',
      '-c:v',
      'libx264',
      '-preset',
      'slow',
      '-crf',
      '21',
      '-pix_fmt',
      'yuv420p',
      '-g',
      '4',
      '-movflags',
      '+faststart',
      file,
    ],
    { input: buf, maxBuffer: 1 << 26 },
  );
  if (res.status !== 0) throw new Error(`ffmpeg encode failed: ${res.stderr?.toString()}`);
}

// ---------------------------------------------------------------------------
// Assets
// ---------------------------------------------------------------------------

const spriteCache = new Map();
function subject(name) {
  if (!spriteCache.has(name)) {
    const file = path.join(srcDir, name);
    spriteCache.set(name, keyGreenSprite(loadScaledToHeight(file, 1100)));
  }
  return spriteCache.get(name);
}

const bgCache = new Map();
function background(name, h) {
  const key = `${name}@${h}`;
  if (!bgCache.has(key)) bgCache.set(key, loadScaledToHeight(path.join(srcDir, name), h));
  return bgCache.get(key);
}

// ---------------------------------------------------------------------------
// Pattern definitions
// ---------------------------------------------------------------------------

const W = 960;
const H = 540;

function rect(x0, y0, x1, y1) {
  return [x0, y0, x1, y1].map((v) => Number(v.toFixed(4)));
}

/** Tracking shot: camera pans across the promenade while the subject stays centered. */
function patternPanTracking() {
  const bg = background('bg_seaside_wide.jpg', 700);
  const man = scaleSpriteToHeight(subject('subject_man_greenscreen.jpg'), H * 0.86);
  const n = 10;
  const range = bg.w - (W * 700) / H;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const f = makeFrame(W, H);
    const cx = (range * i) / (n - 1);
    drawBackground(f, bg, cx, 0, (W * 700) / H, 700);
    const box = drawSprite(f, man, W * 0.42 - man.w / 2, H - man.h);
    frames.push(f);
    meta.push({ scene: 'promenade_pan', subjects: [{ id: 'man', bboxNorm: box, depthRank: 0 }] });
  }
  return {
    frames,
    meta,
    patterns: ['camera-pan', 'tracking-subject', 'global-motion'],
    checks: { subjectStability: true },
  };
}

/** Dolly-in: the whole scene (bust + room) scales up around the face. */
function patternDollyIn() {
  const bg = background('bg_living_room.jpg', H);
  const bust = scaleSpriteToHeight(subject('subject_bust_greenscreen.jpg'), H * 0.62);
  const n = 10;
  const frames = [];
  const meta = [];
  const base = makeFrame(W, H);
  drawBackground(base, bg, (bg.w - W) / 2, 0, W, H);
  const baseBox = drawSprite(base, bust, W * 0.5 - bust.w / 2, H - bust.h);
  const baseRgba = { w: W, h: H, px: new Float32Array(W * H * 4) };
  for (let i = 0; i < W * H; i++) {
    baseRgba.px[i * 4] = base.rgb[i * 3];
    baseRgba.px[i * 4 + 1] = base.rgb[i * 3 + 1];
    baseRgba.px[i * 4 + 2] = base.rgb[i * 3 + 2];
    baseRgba.px[i * 4 + 3] = 255;
  }
  const fx = (baseBox[0] + baseBox[2]) / 2;
  const fy = baseBox[1] + (baseBox[3] - baseBox[1]) * 0.3;
  for (let i = 0; i < n; i++) {
    const zoom = 1 + (0.65 * i) / (n - 1);
    const cw = W / zoom;
    const ch = H / zoom;
    const cx = Math.min(W - cw, Math.max(0, fx * W - cw / 2));
    const cy = Math.min(H - ch, Math.max(0, fy * H - ch / 2));
    const f = makeFrame(W, H);
    drawBackground(f, baseRgba, cx, cy, cw, ch);
    const box = rect(
      Math.max(0, (baseBox[0] * W - cx) / cw),
      Math.max(0, (baseBox[1] * H - cy) / ch),
      Math.min(1, (baseBox[2] * W - cx) / cw),
      Math.min(1, (baseBox[3] * H - cy) / ch),
    );
    frames.push(f);
    meta.push({ scene: 'living_room_dolly', subjects: [{ id: 'bust', bboxNorm: box, depthRank: 0 }] });
  }
  return {
    frames,
    meta,
    patterns: ['dolly-zoom', 'approaching-subject'],
    checks: { subjectStability: true },
  };
}

/** Two subjects at different depths cross; the near runner occludes the far child. */
function patternTwoPeopleCrossing() {
  const bg = background('bg_forest_path.jpg', H);
  const near = scaleSpriteToHeight(subject('subject_runner_greenscreen.jpg'), H * 0.96);
  const far = scaleSpriteToHeight(subject('subject_child_greenscreen.jpg'), H * 0.3);
  const n = 10;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const f = makeFrame(W, H);
    drawBackground(f, bg, (bg.w - W) / 2, 0, W, H);
    const farBox = drawSprite(f, far, W * (0.18 + 0.5 * t) - far.w / 2, H * 0.71 - far.h);
    const nearBox = drawSprite(f, near, W * (0.86 - 0.7 * t) - near.w / 2, H * 1.02 - near.h);
    frames.push(f);
    meta.push({
      scene: 'forest_crossing',
      subjects: [
        { id: 'runner_near', bboxNorm: nearBox, depthRank: 0 },
        { id: 'child_far', bboxNorm: farBox, depthRank: 1 },
      ],
    });
  }
  return {
    frames,
    meta,
    patterns: ['multi-subject', 'depth-ordering', 'mutual-occlusion'],
    checks: { depthOrdering: true, wakeGhost: true },
  };
}

/** Static camera talking head: only tiny bob/breathing motion; background must not shimmer. */
function patternTalkingHead() {
  const bg = background('bg_living_room.jpg', H);
  const bust = subject('subject_bust_greenscreen.jpg');
  const n = 10;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const breathe = 1 + 0.012 * Math.sin(i * 1.3);
    const s = scaleSpriteToHeight(bust, H * 0.7 * breathe);
    const f = makeFrame(W, H);
    drawBackground(f, bg, (bg.w - W) / 2, 0, W, H);
    const box = drawSprite(f, s, W * 0.5 - s.w / 2 + 3 * Math.sin(i * 0.9), H - s.h + 2 * Math.cos(i * 1.1));
    frames.push(f);
    meta.push({
      scene: 'talking_head',
      subjects: [{ id: 'bust', bboxNorm: box, depthRank: 0 }],
      staticBgRegions: [rect(0.02, 0.06, 0.16, 0.5), rect(0.84, 0.06, 0.98, 0.5)],
    });
  }
  return {
    frames,
    meta,
    patterns: ['static-camera', 'talking-head', 'fine-hair'],
    checks: { staticFlicker: true, subjectStability: true },
  };
}

function spriteBandBox(sprite, ix, iy, fracY0, fracY1, frameW, frameH) {
  let bx0 = frameW;
  let by0 = frameH;
  let bx1 = -1;
  let by1 = -1;
  const sy0 = Math.max(0, Math.floor(sprite.h * fracY0));
  const sy1 = Math.min(sprite.h, Math.ceil(sprite.h * fracY1));
  for (let sy = sy0; sy < sy1; sy++) {
    const fy = Math.round(iy) + sy;
    if (fy < 0 || fy >= frameH) continue;
    for (let sx = 0; sx < sprite.w; sx++) {
      const fx = Math.round(ix) + sx;
      if (fx < 0 || fx >= frameW) continue;
      if (sprite.px[(sy * sprite.w + sx) * 4 + 3] > 0.8) {
        if (fx < bx0) bx0 = fx;
        if (fx > bx1) bx1 = fx;
        if (fy < by0) by0 = fy;
        if (fy > by1) by1 = fy;
      }
    }
  }
  if (bx1 < 0) return null;
  return rect(bx0 / frameW, by0 / frameH, (bx1 + 1) / frameW, (by1 + 1) / frameH);
}

/** Fast runner with realistic 180-degree shutter motion blur crossing the frame. */
function patternFastRunner() {
  const bg = background('bg_living_room.jpg', H);
  const runner = scaleSpriteToHeight(subject('subject_runner_greenscreen.jpg'), H * 0.92);
  const n = 10;
  const step = 95;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const acc = makeFrame(W, H);
    const K = 5;
    let box = null;
    for (let k = 0; k < K; k++) {
      const f = makeFrame(W, H);
      drawBackground(f, bg, (bg.w - W) / 2, 0, W, H);
      const x = -runner.w * 0.3 + step * i + (k / (K - 1) - 0.5) * 10;
      const b = drawSprite(f, runner, x, H * 1.0 - runner.h);
      if (k === K >> 1) box = b;
      for (let j = 0; j < acc.rgb.length; j++) acc.rgb[j] += f.rgb[j] / K;
    }
    frames.push(acc);
    meta.push({
      scene: 'living_room_runner',
      subjects: box ? [{ id: 'runner', bboxNorm: box, depthRank: 0 }] : [],
      staticBgRegions: [rect(0.02, 0.04, 0.98, 0.16)],
    });
  }
  return {
    frames,
    meta,
    patterns: ['fast-motion', 'motion-blur', 'large-disocclusion'],
    checks: { wakeGhost: true, staticFlicker: true },
  };
}

/** Scene A -> cross-dissolve -> scene B -> fade to black -> fade in scene C. */
function patternDissolveFade() {
  const sceneA = () => {
    const f = makeFrame(W, H);
    drawBackground(f, background('bg_forest_path.jpg', H), (background('bg_forest_path.jpg', H).w - W) / 2);
    const child = scaleSpriteToHeight(subject('subject_child_greenscreen.jpg'), H * 0.75);
    const box = drawSprite(f, child, W * 0.35 - child.w / 2, H * 0.98 - child.h);
    return { f, subjects: [{ id: 'child', bboxNorm: box, depthRank: 0 }], scene: 'forest_child' };
  };
  const sceneB = () => {
    const f = makeFrame(W, H);
    const bg = background('bg_living_room.jpg', H);
    drawBackground(f, bg, (bg.w - W) / 2);
    const bust = scaleSpriteToHeight(subject('subject_bust_greenscreen.jpg'), H * 0.66);
    const box = drawSprite(f, bust, W * 0.66 - bust.w / 2, H - bust.h);
    return { f, subjects: [{ id: 'bust', bboxNorm: box, depthRank: 0 }], scene: 'living_room_bust' };
  };
  const sceneC = () => {
    const f = makeFrame(W, H);
    const bg = background('bg_night_street.jpg', H);
    drawBackground(f, bg, (bg.w - W) / 2);
    const man = scaleSpriteToHeight(subject('subject_man_greenscreen.jpg'), H * 0.85);
    const box = drawSprite(f, man, W * 0.5 - man.w / 2, H - man.h);
    return { f, subjects: [{ id: 'man', bboxNorm: box, depthRank: 0 }], scene: 'night_man' };
  };
  const A = sceneA();
  const B = sceneB();
  const C = sceneC();
  const black = makeFrame(W, H);
  const plan = [
    [A.f, A, null],
    [A.f, A, null],
    [A.f, A, null],
    [blendFrames(A.f, B.f, 0.33), A, 'dissolve'],
    [blendFrames(A.f, B.f, 0.67), B, 'dissolve'],
    [B.f, B, null],
    [B.f, B, null],
    [scaleFrame(B.f, 0.45), B, 'fade-out'],
    [black, null, 'black'],
    [scaleFrame(C.f, 0.5), C, 'fade-in'],
    [C.f, C, null],
    [C.f, C, null],
  ];
  return {
    frames: plan.map((p) => p[0]),
    meta: plan.map(([, s, transition]) => ({
      scene: s ? s.scene : 'black',
      transition,
      subjects: s ? s.subjects : [],
    })),
    patterns: ['cross-dissolve', 'fade-to-black', 'fade-in'],
    checks: { transitions: true },
  };
}

/** 2.39:1 letterboxed cinema with burnt-in subtitles inside the picture area. */
function patternCinemaSubtitles() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'as-subs-'));
  const bar = Math.round((H - W / 2.39) / 2);
  const bg = background('bg_living_room.jpg', H);
  const man = scaleSpriteToHeight(subject('subject_man_greenscreen.jpg'), (H - 2 * bar) * 0.96);
  const subs = [
    renderSubtitleSprite('The trail keeps going past the old bridge.', W, 30, tmp),
    renderSubtitleSprite('We should reach the hills before sunset.', W, 30, tmp),
  ];
  const n = 10;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const f = makeFrame(W, H);
    drawBackground(f, bg, (bg.w - W) / 2);
    const box = drawSprite(f, man, W * (0.28 + 0.03 * i) - man.w / 2, H - bar - man.h * 0.96);
    const sub = subs[i < 5 ? 0 : 1];
    const subY = H - bar - sub.h - 8;
    const textBox = drawSprite(f, sub, 0, subY);
    applyLetterbox(f, bar);
    frames.push(f);
    meta.push({
      scene: 'cinema_forest',
      subjects: [{ id: 'man', bboxNorm: box, depthRank: 0 }],
      flatRegions: [rect(0, 0, 1, (bar - 2) / H), rect(0, (H - bar + 2) / H, 1, 1)],
      textRegions: textBox ? [textBox] : [],
    });
  }
  fs.rmSync(tmp, { recursive: true, force: true });
  return {
    frames,
    meta,
    patterns: ['letterbox-2.39', 'burnt-in-subtitles', 'cinema'],
    checks: { letterbox: true, subtitles: true },
  };
}

/** 9:16 vertical phone video: low-light street with sensor noise, subject walking closer. */
function patternVerticalNight() {
  const VW = 540;
  const VH = 960;
  const bg = background('bg_night_street.jpg', VH);
  const child = subject('subject_child_greenscreen.jpg');
  const n = 10;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const s = scaleSpriteToHeight(child, VH * (0.42 + 0.03 * i));
    const f = makeFrame(VW, VH);
    drawBackground(f, bg, (bg.w - VW) / 2, 0, VW, VH);
    const box = drawSprite(f, s, VW * 0.5 - s.w / 2, VH * (0.9 + 0.01 * i) - s.h);
    addSensorNoise(f, 7, 1000 + i);
    frames.push(f);
    meta.push({
      scene: 'night_vertical',
      subjects: box ? [{ id: 'child', bboxNorm: box, depthRank: 0 }] : [],
      staticBgRegions: [rect(0.04, 0.04, 0.3, 0.3), rect(0.7, 0.04, 0.96, 0.3)],
    });
  }
  return {
    frames,
    meta,
    width: VW,
    height: VH,
    patterns: ['vertical-9x16', 'low-light', 'sensor-noise', 'approaching-subject'],
    checks: { staticFlicker: true, subjectStability: false },
  };
}

/** Flat cel-shaded cartoon: character walking across a flat-color meadow. */
function patternCartoon() {
  const bg = background('bg_cartoon_meadow.jpg', H);
  const fox = scaleSpriteToHeight(subject('subject_fox_cartoon_greenscreen.jpg'), H * 0.6);
  const n = 10;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const f = makeFrame(W, H);
    drawBackground(f, bg, (bg.w - W) / 2);
    const bob = Math.abs(Math.sin(i * 1.6)) * 8;
    const box = drawSprite(f, fox, W * (0.22 + 0.06 * i) - fox.w / 2, H * 0.95 - fox.h - bob);
    frames.push(f);
    meta.push({
      scene: 'cartoon_meadow',
      subjects: [{ id: 'fox', bboxNorm: box, depthRank: 0 }],
      staticBgRegions: [rect(0.02, 0.03, 0.98, 0.22)],
    });
  }
  return {
    frames,
    meta,
    patterns: ['flat-shaded-animation', 'cartoon'],
    checks: { staticFlicker: true, wakeGhost: true },
  };
}

/** Large foreground occluder sweeps across the frame in front of a standing subject. */
function patternOccluderWipe() {
  const bg = background('bg_living_room.jpg', H);
  const occName = fs.existsSync(path.join(srcDir, 'occluder_coatstand_greenscreen.jpg'))
    ? 'occluder_coatstand_greenscreen.jpg'
    : 'occluder_plant_greenscreen.jpg';
  const occ = scaleSpriteToHeight(subject(occName), H * 1.12);
  const man = scaleSpriteToHeight(subject('subject_man_greenscreen.jpg'), H * 0.38);
  const n = 10;
  const frames = [];
  const meta = [];
  for (let i = 0; i < n; i++) {
    const f = makeFrame(W, H);
    drawBackground(f, bg, (bg.w - W) / 2);
    const manBox = drawSprite(f, man, W * 0.5 - man.w / 2, H * 0.71 - man.h);
    const occX = W * 0.04 + (W * 0.92 - occ.w) * (i / (n - 1));
    const occY = H * 1.04 - occ.h;
    const occBox = drawSprite(f, occ, occX, occY);
    const occProbe = occBox ? spriteBandBox(occ, occX, occY, 0.16, 0.62, W, H) : null;
    frames.push(f);
    const subjects = [{ id: 'man', bboxNorm: manBox, depthRank: 1 }];
    if (occBox) {
      subjects.unshift({
        id: 'occluder',
        bboxNorm: occBox,
        ...(occProbe ? { probeBoxNorm: occProbe } : {}),
        depthRank: 0,
      });
    }
    meta.push({ scene: 'occluder_wipe', subjects });
  }
  return {
    frames,
    meta,
    patterns: ['foreground-occluder', 'wipe', 'depth-ordering'],
    checks: { depthOrdering: true, wakeGhost: true },
  };
}

const PATTERNS = {
  pan_tracking_promenade: patternPanTracking,
  dolly_in_bust: patternDollyIn,
  two_people_crossing: patternTwoPeopleCrossing,
  talking_head_static: patternTalkingHead,
  fast_runner_blur: patternFastRunner,
  dissolve_and_fade: patternDissolveFade,
  cinema_letterbox_subtitles: patternCinemaSubtitles,
  vertical_night_noise: patternVerticalNight,
  cartoon_fox: patternCartoon,
  foreground_occluder_wipe: patternOccluderWipe,
};

function main() {
  const onlyIdx = process.argv.indexOf('--only');
  const only = onlyIdx >= 0 ? process.argv[onlyIdx + 1].split(',') : null;
  fs.mkdirSync(outDir, { recursive: true });
  const manifestPath = path.join(outDir, 'manifest.json');
  const manifest = fs.existsSync(manifestPath)
    ? JSON.parse(fs.readFileSync(manifestPath, 'utf8'))
    : { videos: [] };
  for (const [name, build] of Object.entries(PATTERNS)) {
    if (only && !only.includes(name)) continue;
    const t0 = Date.now();
    const res = build();
    const width = res.width ?? W;
    const height = res.height ?? H;
    const file = `${name}.mp4`;
    encodeMp4(res.frames, path.join(outDir, file));
    let prevScene = null;
    const frames = res.meta.map((m, index) => {
      const sceneCut = prevScene !== null && m.scene !== prevScene && !m.transition;
      prevScene = m.scene;
      return { index, timeSec: index / FPS, transition: null, ...m, sceneCut };
    });
    const meta = {
      name,
      file,
      width,
      height,
      fps: FPS,
      durationSec: res.frames.length / FPS,
      patterns: res.patterns,
      checks: res.checks,
      frames,
    };
    fs.writeFileSync(path.join(outDir, `${name}.json`), `${JSON.stringify(meta, null, 2)}\n`);
    const licenseText = [
      `Asset: tests/e2e/fixtures/videos/${file}`,
      'Origin: Synthetically generated E2E multi-pattern test video fixture composited',
      'for Auto Spatializer from synthetic source imagery in tests/e2e/fixtures/sources/.',
      'License: Dual-licensed under GNU AGPL-3.0-or-later OR Commercial',
      '(same as repository root LICENSE and LICENSE-COMMERCIAL.md).',
      'Copyright (c) 2026 Auto Spatializer Contributors',
      '',
    ].join('\n');
    fs.writeFileSync(path.join(outDir, `${file}.license`), licenseText);
    manifest.videos = manifest.videos.filter((v) => v !== name);
    manifest.videos.push(name);
    console.log(
      `[fixtures] ${file} (${width}x${height}, ${res.frames.length} frames) in ${Date.now() - t0}ms`,
    );
  }
  manifest.videos.sort((a, b) => Object.keys(PATTERNS).indexOf(a) - Object.keys(PATTERNS).indexOf(b));
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
}

main();
