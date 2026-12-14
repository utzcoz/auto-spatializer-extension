import { describe, expect, it } from 'vitest';
import {
  areUint8ArraysEqual,
  base64ToUint8,
  computeLumaSceneDiff,
  computeModelDimensions,
  computeRgbSceneStats,
  convertLinearDepthToDisparity,
  cropRgbU8,
  detectLetterboxBounds,
  estimateGlobalPanShift,
  extractLumaU8,
  extractRgbU8,
  type LinearDepthFloorState,
  normalizeDepthMap,
  preSharpenRgbaInPlace,
  preSharpenRgbInPlace,
  preSharpenRgbToNchwFloat32,
  preSharpenRgbToNchwUnitFloat32,
  RMA_AFFINE_ALIGN_CONSTANTS,
  resizeFloat32Bilinear,
  resizeRgbU8,
  rgbaToNchwFloat32,
  rgbaToNchwUnitFloat32,
  rgbToNchwFloat32,
  rgbToNchwUnitFloat32,
  rgbU8ToRgbaClamped,
  scatterActiveFloat32ToFrame,
  stabilizeSubtitleDepthInPlace,
  uint8ToBase64,
  unpackDepth16ToFloat32,
} from '../src/shared/depth_preprocess';

describe('computeModelDimensions', () => {
  it('preserves aspect ratio and rounds to multiples of 14', () => {
    const dims = computeModelDimensions(1920, 1080, 252);
    expect(dims.width).toBe(252);
    expect(dims.height).toBe(140);
    expect(dims.width % 14).toBe(0);
    expect(dims.height % 14).toBe(0);
  });

  it('handles portrait and tiny inputs safely', () => {
    const portrait = computeModelDimensions(720, 1280, 280);
    expect(portrait.height).toBe(280);
    expect(portrait.width % 14).toBe(0);

    const tiny = computeModelDimensions(4, 4, 14);
    expect(tiny).toEqual({ width: 14, height: 14 });
  });
});

describe('rgbaToNchwFloat32', () => {
  it('converts RGBA pixels into ImageNet-normalized NCHW float32 tensor', () => {
    const rgba = new Uint8ClampedArray([
      255,
      0,
      128,
      255, // pixel 0
      0,
      255,
      0,
      255, // pixel 1
    ]);
    const out = rgbaToNchwFloat32(rgba, 2, 1);
    expect(out.length).toBe(6);
    // R channel: (1 - 0.485) / 0.229, (0 - 0.485) / 0.229
    expect(out[0]).toBeCloseTo((1 - 0.485) / 0.229, 4);
    expect(out[1]).toBeCloseTo((0 - 0.485) / 0.229, 4);
    // G channel: (0 - 0.456) / 0.224, (1 - 0.456) / 0.224
    expect(out[2]).toBeCloseTo((0 - 0.456) / 0.224, 4);
    expect(out[3]).toBeCloseTo((1 - 0.456) / 0.224, 4);
  });
});

describe('normalizeDepthMap', () => {
  it('normalizes finite ranges to 0..255 and smooths over time', () => {
    const frame1 = new Float32Array(100);
    for (let i = 0; i < 100; i++) frame1[i] = i;
    const r1 = normalizeDepthMap(frame1, 10, 10, null, 0.35);
    expect(r1.depthU8[0]).toBe(0);
    expect(r1.depthU8[99]).toBe(255);

    const frame2 = new Float32Array(100).fill(50); // constant frame -> 0.5
    const r2 = normalizeDepthMap(frame2, 10, 10, r1.nextState, 0.4);
    // 0.4 * 0.5 + 0.6 * 0 = 0.2 -> 51
    expect(r2.depthU8[0]).toBe(51);
  });

  it('enhances foreground subject relief and adapts EMA on rapid motion', () => {
    const frame = new Float32Array(100);
    for (let i = 0; i < 100; i++) frame[i] = i;
    const plain = normalizeDepthMap(frame, 10, 10, null, 0.35, { enhanceSubjects: false });
    const enhanced = normalizeDepthMap(frame, 10, 10, null, 0.35, { enhanceSubjects: true });
    // Foreground values (around index 70) receive contrast/relief boost while keeping endpoints near bounds
    expect(enhanced.depthU8[0]).toBeLessThan(20);
    expect(enhanced.depthU8[99]).toBeGreaterThan(235);
    expect(enhanced.depthU8[70]).toBeGreaterThan(plain.depthU8[70]);

    // Rapid motion at a pixel should converge faster than static emaAlpha = 0.2
    const step1 = normalizeDepthMap(new Float32Array(100).fill(0), 10, 10, null, 0.2, {
      enhanceSubjects: true,
      motionAdaptive: true,
    });
    const jump = new Float32Array(100).fill(0);
    jump[0] = 100;
    const step2 = normalizeDepthMap(jump, 10, 10, step1.nextState, 0.2, {
      enhanceSubjects: true,
      motionAdaptive: true,
    });
    expect(step2.depthU8[0]).toBeGreaterThan(Math.round(0.2 * 255));
  });

  it('stabilizes temporal bounds across flicker, resets on scene cuts, and smooths patch ripples', () => {
    // 1. Small perturbation in lo/hi should be damped via bounds stabilization
    const shotA = new Float32Array(100);
    for (let i = 0; i < 100; i++) shotA[i] = 10 + i * 0.8;
    const rA1 = normalizeDepthMap(shotA, 10, 10, null, 0.25, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
    });
    const shotA2 = new Float32Array(100);
    for (let i = 0; i < 100; i++) shotA2[i] = shotA[i];
    // Inject a 2%-tail shift that shouldn't pump mid-frame abruptly
    shotA2[98] = 200;
    shotA2[99] = 200;
    const rA2 = normalizeDepthMap(shotA2, 10, 10, rA1.nextState, 0.25, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
    });
    expect(Math.abs(rA2.depthU8[50] - rA1.depthU8[50])).toBeLessThan(8);

    // 2. Large scene cut (mean diff > 0.24) should reset immediately without ghosting previous frame
    const shotCut = new Float32Array(100);
    for (let i = 0; i < 100; i++) shotCut[i] = 100 - i;
    const rCut = normalizeDepthMap(shotCut, 10, 10, rA2.nextState, 0.2, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
    });
    // Pixel 0 flipped from min to max in the new scene -> must jump near foreground immediately
    expect(rCut.depthU8[0]).toBeGreaterThan(200);

    // 3. Spatial smooth damps isolated single-pixel ripple while keeping sharp step silhouette
    const step = new Float32Array(100);
    for (let y = 0; y < 10; y++) {
      for (let x = 0; x < 10; x++) {
        step[y * 10 + x] = x < 5 ? 0 : 100;
      }
    }
    step[2 * 10 + 2] = 6; // minor ViT patch noise (< 0.08 edge threshold)
    const noSmooth = normalizeDepthMap(step, 10, 10, null, 0, {
      enhanceSubjects: false,
      spatialSmooth: false,
    });
    const smoothed = normalizeDepthMap(step, 10, 10, null, 0, {
      enhanceSubjects: false,
      spatialSmooth: true,
    });
    expect(smoothed.depthU8[2 * 10 + 2]).toBeLessThan(noSmooth.depthU8[2 * 10 + 2]);
    // Sharp silhouette edge across x=4 -> x=5 (> 0.08) remains crisp
    expect(smoothed.depthU8[2 * 10 + 5] - smoothed.depthU8[2 * 10 + 4]).toBeGreaterThan(240);
  });
});

describe('preSharpenRgbaInPlace', () => {
  it('enhances soft edge transitions before depth estimation without ringing overshoot', () => {
    // 5x5 ramp transitioning from 40 -> 120 -> 200 horizontally
    const w = 5;
    const h = 5;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const val = x <= 1 ? 40 : x === 2 ? 150 : 200;
        const i = (y * w + x) * 4;
        rgba[i] = val;
        rgba[i + 1] = val;
        rgba[i + 2] = val;
        rgba[i + 3] = 255;
      }
    }
    const before = rgba[(2 * w + 2) * 4];
    preSharpenRgbaInPlace(rgba, w, h, 0.35);
    const after = rgba[(2 * w + 2) * 4];
    // Center pixel at soft bright shoulder sharpens toward bright side, clamped inside [40, 200]
    expect(after).toBeGreaterThan(before);
    expect(after).toBeLessThanOrEqual(200);
    // Flat interior pixel (x=1, y=2) stays >= 40 (zero ringing below min neighbor)
    expect(rgba[(2 * w + 1) * 4]).toBeGreaterThanOrEqual(40);
  });
});

describe('convertLinearDepthToDisparity', () => {
  it('inverts Depth Anything V3 positive ray depth z into optical 1/z disparity safely', () => {
    // Near subject (0.5m) -> high disparity; far background (2.5m) -> low disparity;
    // zero/NaN outlier must be floored cleanly without exploding to Infinity.
    const rayDepth = new Float32Array([0.5, 1.0, 2.5, 0.0, Number.NaN]);
    const disp = convertLinearDepthToDisparity(rayDepth);
    expect(disp[0]).toBeGreaterThan(disp[1]);
    expect(disp[1]).toBeGreaterThan(disp[2]);
    expect(Number.isFinite(disp[3])).toBe(true);
    expect(Number.isFinite(disp[4])).toBe(true);
    // Physically proportional inverse relationship: 1/0.5 = 2.0 vs 1/2.5 = 0.4 (5x ratio)
    expect(disp[0] / disp[2]).toBeCloseTo(5.0, 4);
  });

  it('asynchronously damps V3 floorZ against brief near-corner spikes and snaps on scene cuts', () => {
    const steady = new Float32Array(200).fill(2.0);
    const state1: LinearDepthFloorState = {};
    convertLinearDepthToDisparity(steady, steady.length, undefined, state1);
    expect(state1.outFloorZ).toBeCloseTo(0.5, 4);

    // Sudden near-corner hand intrusion (0.1m) must be damped (not drop instantly to 0.025m)
    const spike = new Float32Array(200).fill(2.0);
    for (let i = 0; i < 6; i++) spike[i] = 0.1;
    const state2: LinearDepthFloorState = { prevFloorZ: state1.outFloorZ };
    convertLinearDepthToDisparity(spike, spike.length, undefined, state2);
    expect(state2.outFloorZ!).toBeGreaterThan(0.4);
    expect(state2.outFloorZ!).toBeLessThan(state1.outFloorZ!);

    // On a hard scene cut (`skipDamping: true`), floorZ snaps immediately to the new shot.
    const stateCut: LinearDepthFloorState = { prevFloorZ: state1.outFloorZ, skipDamping: true };
    convertLinearDepthToDisparity(spike, spike.length, undefined, stateCut);
    expect(stateCut.outFloorZ!).toBeCloseTo(0.025, 4);
  });
});

describe('RGB-guided temporal EMA, scene cuts, and 16-bit depth packing', () => {
  it('locks static RGB pixels tighter while snapping moving RGB pixels rapidly', () => {
    const w = 10;
    const h = 10;
    const n = w * h;
    const depth1 = new Float32Array(n);
    for (let i = 0; i < n; i++) depth1[i] = i < 50 ? 20 : 100;
    const luma1 = new Uint8Array(n).fill(100);
    const r1 = normalizeDepthMap(depth1, w, h, null, 0.2, {
      enhanceSubjects: false,
      motionAdaptive: true,
      luma: luma1,
    });

    // Pixel 0 stays RGB-static with tiny depth noise; pixel 1 has strong RGB + depth motion.
    const depth2 = new Float32Array(depth1);
    depth2[0] = 23; // small ViT noise (delta ~ 0.0375)
    depth2[1] = 100; // moving foreground enters pixel 1
    const luma2 = new Uint8Array(n).fill(100);
    luma2[1] = 210; // strong RGB motion at pixel 1 (|Δluma| = 110)

    const r2 = normalizeDepthMap(depth2, w, h, r1.nextState, 0.2, {
      enhanceSubjects: false,
      motionAdaptive: true,
      luma: luma2,
    });
    expect(r2.sceneCut).toBe(false);
    // Moving RGB pixel snaps immediately to 1.0 (zero residual ghost) while static pixel
    // stays locked (< 0.01 drift).
    expect(r2.nextState.smoothed[1]).toBeCloseTo(1.0, 4);
    expect(Math.abs(r2.nextState.smoothed[0] - r1.nextState.smoothed[0])).toBeLessThan(0.01);
  });

  it('eliminates residual depth on hue-only changes (same luma) via full 3-channel RGB', () => {
    const w = 10;
    const h = 10;
    const n = w * h;
    const depth1 = new Float32Array(n);
    for (let i = 0; i < n; i++) depth1[i] = i < 50 ? 20 : 100;
    // Pixel 1: red (200, 50, 50) -> blue (50, 80, 220) — nearly identical luma (~95) but huge RGB change!
    const rgba1 = new Uint8ClampedArray(n * 4);
    const rgba2 = new Uint8ClampedArray(n * 4);
    for (let i = 0; i < n; i++) {
      rgba1[i * 4] = 100;
      rgba1[i * 4 + 1] = 100;
      rgba1[i * 4 + 2] = 100;
      rgba1[i * 4 + 3] = 255;
      rgba2[i * 4] = 100;
      rgba2[i * 4 + 1] = 100;
      rgba2[i * 4 + 2] = 100;
      rgba2[i * 4 + 3] = 255;
    }
    rgba1[4] = 200;
    rgba1[5] = 50;
    rgba1[6] = 50;
    rgba2[4] = 50;
    rgba2[5] = 80;
    rgba2[6] = 220;

    const rgb1 = extractRgbU8(rgba1, w, h);
    const rgb2 = extractRgbU8(rgba2, w, h);
    const stats = computeRgbSceneStats(rgb2, rgb1);
    expect(stats.changedFrac).toBeLessThan(0.1);

    const r1 = normalizeDepthMap(depth1, w, h, null, 0.2, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb: rgb1,
    });
    const depth2 = new Float32Array(depth1);
    depth2[1] = 100;
    const r2 = normalizeDepthMap(depth2, w, h, r1.nextState, 0.2, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb: rgb2,
    });
    expect(r2.sceneCut).toBe(false);
    // Zero previous-frame residual depth survives at hue-changed pixel 1 (alpha = 1.0).
    expect(r2.nextState.smoothed[1]).toBeCloseTo(1.0, 5);
  });

  it('detects hard editorial RGB scene cuts and outputs exact 16-bit depth round-trip', () => {
    const w = 16;
    const h = 16;
    const n = w * h;
    const rgba1 = new Uint8ClampedArray(n * 4);
    const rgba2 = new Uint8ClampedArray(n * 4);
    for (let i = 0; i < n; i++) {
      rgba1[i * 4] = 30;
      rgba1[i * 4 + 1] = 30;
      rgba1[i * 4 + 2] = 30;
      rgba1[i * 4 + 3] = 255;
      rgba2[i * 4] = 210;
      rgba2[i * 4 + 1] = 200;
      rgba2[i * 4 + 2] = 190;
      rgba2[i * 4 + 3] = 255;
    }
    const luma1 = extractLumaU8(rgba1, w, h);
    const luma2 = extractLumaU8(rgba2, w, h);
    expect(computeLumaSceneDiff(luma2, luma1)).toBeGreaterThan(0.5);

    const d1 = new Float32Array(n);
    const d2 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      d1[i] = i;
      d2[i] = i; // Identical depth geometry, totally different editorial shot RGB!
    }
    const r1 = normalizeDepthMap(d1, w, h, null, 0.2, { motionAdaptive: true, luma: luma1 });
    const r2 = normalizeDepthMap(d2, w, h, r1.nextState, 0.2, {
      motionAdaptive: true,
      luma: luma2,
    });
    expect(r2.sceneCut).toBe(true);

    // 16-bit packing preserves sub-8-bit precision cleanly through unpackDepth16ToFloat32.
    expect(r2.depth16.length).toBe(n * 2);
    const unpacked = unpackDepth16ToFloat32(r2.depth16);
    expect(unpacked.length).toBe(n);
    expect(Math.abs(unpacked[128] - r2.nextState.smoothed[128])).toBeLessThan(1e-4);
  });

  it('snaps departing foreground silhouette in 1 frame even over matching-color background', () => {
    const w = 16;
    const h = 16;
    const n = w * h;
    // Uniform dark RGB across both frames (dark coat moving over dark background -> rgbDelta == 0)
    const rgb = new Uint8Array(n * 3).fill(28);
    const frame1 = new Float32Array(n).fill(15);
    const frame2 = new Float32Array(n).fill(15);
    for (let y = 4; y < 12; y++) {
      for (let x = 4; x < 8; x++) frame1[y * w + x] = 100;
      for (let x = 6; x < 10; x++) frame2[y * w + x] = 100;
    }
    const r1 = normalizeDepthMap(frame1, w, h, null, 0.24, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb,
    });
    const r2 = normalizeDepthMap(frame2, w, h, r1.nextState, 0.24, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb,
    });
    expect(r2.sceneCut).toBe(false);
    // Pixel (4, 8) was foreground (1.0) in frame1 and is now background (0.0) in frame2:
    // must snap straight to 0.0 with zero residual person outline.
    expect(r2.nextState.smoothed[8 * w + 4]).toBeCloseTo(0.0, 5);
  });

  it('anchors static bg and clears wake under crossing subjects (~18% changedFrac)', () => {
    const w = 32;
    const h = 16;
    const n = w * h;
    const rgb1 = new Uint8Array(n * 3);
    const rgb2 = new Uint8Array(n * 3);
    const depth1 = new Float32Array(n);
    const depth2 = new Float32Array(n);

    // Textured static background gradient so affine variance is non-zero.
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const bgVal = 40 + y * 5 + (x % 4) * 3;
        rgb1[i * 3] = bgVal;
        rgb1[i * 3 + 1] = bgVal + 10;
        rgb1[i * 3 + 2] = bgVal + 20;
        rgb2[i * 3] = bgVal;
        rgb2[i * 3 + 1] = bgVal + 10;
        rgb2[i * 3 + 2] = bgVal + 20;
        const bgDepth = 10 + (y / (h - 1)) * 20;
        depth1[i] = bgDepth;
        depth2[i] = bgDepth * 1.4 + 25;
      }
    }

    // ~16% moving foreground blocks (6*7=42 px leaving + 6*7=42 px entering)
    // with ~110px maxCh RGB shift so frame meanDiff ~ 0.07 and changedFrac ~ 0.16.
    for (let y = 4; y < 11; y++) {
      for (let x = 6; x < 12; x++) {
        const i = y * w + x;
        rgb1[i * 3] = 175;
        rgb1[i * 3 + 1] = 45;
        rgb1[i * 3 + 2] = 45;
        depth1[i] = 95;
      }
      for (let x = 13; x < 19; x++) {
        const i = y * w + x;
        rgb2[i * 3] = 45;
        rgb2[i * 3 + 1] = 175;
        rgb2[i * 3 + 2] = 175;
        depth2[i] = 95 * 1.4 + 25;
      }
    }

    const r1 = normalizeDepthMap(depth1, w, h, null, 0.24, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb: rgb1,
    });
    const r2 = normalizeDepthMap(depth2, w, h, r1.nextState, 0.24, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb: rgb2,
    });
    expect(r2.sceneCut).toBe(false);
    // Static background pixels stay tightly anchored despite global raw depth shift.
    const bgIdx = 2 * w + 25;
    expect(Math.abs(r2.nextState.smoothed[bgIdx] - r1.nextState.smoothed[bgIdx])).toBeLessThan(0.06);
    // Freshly vacated wake pixel (8, 7) snaps cleanly near its true background row depth.
    const wakeIdx = 7 * w + 8;
    const sameRowBgIdx = 7 * w + 25;
    expect(Math.abs(r2.nextState.smoothed[wakeIdx] - r2.nextState.smoothed[sameRowBgIdx])).toBeLessThan(0.08);
  });

  it('adapts depth shaping curve between narrow-IQR landscapes and bimodal portraits', () => {
    const w = 16;
    const h = 16;
    const n = w * h;
    // Continuous narrow-IQR landscape: most pixels sit between 0.35..0.65 with small near/far tails
    const landscape = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (i < 8) landscape[i] = 0;
      else if (i >= n - 8) landscape[i] = 100;
      else landscape[i] = 35 + ((i - 8) / (n - 16)) * 30;
    }
    // Bimodal portrait: half pixels near 10, half pixels near 90 (wide IQR)
    const portrait = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      portrait[i] = i < n / 2 ? 10 : 90;
    }
    // Probe two mid-range values at identical normalized positions (0.40 and 0.60)
    landscape[100] = 40;
    landscape[101] = 60;
    portrait[100] = 42;
    portrait[101] = 58;
    const resL = normalizeDepthMap(landscape, w, h, null, 0, { enhanceSubjects: true });
    const resP = normalizeDepthMap(portrait, w, h, null, 0, { enhanceSubjects: true });
    expect(resL.nextState.iqrNorm ?? 1).toBeLessThan(0.35);
    expect(resP.nextState.iqrNorm ?? 0).toBeGreaterThan(0.7);
    // Landscape expands mid-ground contrast stronger per unit norm than bimodal portrait
    const landscapeSlope = (resL.nextState.smoothed[101] - resL.nextState.smoothed[100]) / 0.2;
    const portraitSlope = (resP.nextState.smoothed[101] - resP.nextState.smoothed[100]) / 0.2;
    expect(landscapeSlope).toBeGreaterThan(portraitSlope);
  });
});

describe('base64 and raw RGB transport helpers', () => {
  it('round-trips arbitrary uint8 arrays', () => {
    const data = new Uint8Array([0, 1, 127, 128, 254, 255]);
    const roundTripped = base64ToUint8(uint8ToBase64(data));
    expect(Array.from(roundTripped)).toEqual(Array.from(data));
  });

  it('converts and bilinearly resizes raw RGB uint8 frames accurately', () => {
    // 2x2 RGB block: red, green / blue, white
    const src = new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
    const same = resizeRgbU8(src, 2, 2, 2, 2);
    expect(Array.from(same)).toEqual(Array.from(src));

    const down = resizeRgbU8(src, 2, 2, 1, 1);
    expect(down.length).toBe(3);
    expect(down[0]).toBeGreaterThanOrEqual(126);
    expect(down[0]).toBeLessThanOrEqual(129);
    expect(down[1]).toBeGreaterThanOrEqual(126);
    expect(down[2]).toBeGreaterThanOrEqual(126);

    const rgba = rgbU8ToRgbaClamped(src, 2, 2);
    expect(rgba.length).toBe(16);
    expect(Array.from(rgba.slice(0, 4))).toEqual([255, 0, 0, 255]);
    expect(Array.from(rgba.slice(12, 16))).toEqual([255, 255, 255, 255]);

    const unit = rgbaToNchwUnitFloat32(rgba, 2, 2);
    expect(unit[0]).toBeCloseTo(1, 5);
    expect(unit[4]).toBeCloseTo(0, 5);
    expect(unit[5]).toBeCloseTo(1, 5);

    const f32 = new Float32Array([0, 1, 0, 1]);
    const f32Down = resizeFloat32Bilinear(f32, 2, 2, 1, 1);
    expect(f32Down[0]).toBeCloseTo(0.5, 4);
  });

  it('estimates global camera pan shift and suppresses MoGe-2 sky mask pixels', () => {
    const w = 32;
    const h = 32;
    const prev = new Uint8Array(w * h * 3);
    const cur = new Uint8Array(w * h * 3);
    const pattern = (x: number, y: number): [number, number, number] => [
      Math.round(127 + 90 * Math.sin(x * 0.45) * Math.cos(y * 0.35)),
      Math.round(127 + 80 * Math.cos(x * 0.3 + y * 0.4)),
      Math.round(127 + 70 * Math.sin((x + y) * 0.5)),
    ];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const [r0, g0, b0] = pattern(x, y);
        const [r1, g1, b1] = pattern(x - 3, y + 1);
        const o = (y * w + x) * 3;
        prev[o] = r0;
        prev[o + 1] = g0;
        prev[o + 2] = b0;
        cur[o] = r1;
        cur[o + 1] = g1;
        cur[o + 2] = b1;
      }
    }
    const shift = estimateGlobalPanShift(cur, prev, w, h);
    expect(shift).toEqual({ dx: 3, dy: -1 });

    // MoGe-2 sky mask zeros invalid sky pixels cleanly while preserving valid foreground disparity.
    const z = new Float32Array([1.0, 2.0, 0.5, 5.0]);
    const mask = new Float32Array([0.95, 0.9, 0.05, 0.85]);
    const disp = convertLinearDepthToDisparity(z, 4, undefined, undefined, mask);
    expect(disp[0]).toBeCloseTo(1.0, 4);
    expect(disp[2]).toBe(0);
  });

  it('reuses caller-provided output buffers in normalizeDepthMap for zero-alloc steady state', () => {
    const w = 16;
    const h = 16;
    const count = w * h;
    const raw = new Float32Array(count);
    const rgb = new Uint8Array(count * 3);
    for (let i = 0; i < count; i++) {
      raw[i] = 10 + (i % w) * 4 + Math.sin(i * 0.2);
      rgb[i * 3] = (i * 11) & 0xff;
      rgb[i * 3 + 1] = (i * 29) & 0xff;
      rgb[i * 3 + 2] = (i * 53) & 0xff;
    }
    const outDepthU8 = new Uint8Array(count);
    const outDepth16 = new Uint8Array(count * 2);
    const outSmoothedA = new Float32Array(count);
    const outSmoothedB = new Float32Array(count);
    const outRgbA = new Uint8Array(count * 3);
    const outRgbB = new Uint8Array(count * 3);

    const r1 = normalizeDepthMap(raw, w, h, null, 0.3, {
      rgb,
      spatialSmooth: true,
      outDepthU8,
      outDepth16,
      outSmoothed: outSmoothedA,
      outRgb: outRgbA,
    });
    expect(r1.depthU8).toBe(outDepthU8);
    expect(r1.depth16).toBe(outDepth16);
    expect(r1.nextState.smoothed).toBe(outSmoothedA);
    expect(r1.nextState.rgb).toBe(outRgbA);

    const r2 = normalizeDepthMap(raw, w, h, r1.nextState, 0.3, {
      rgb,
      spatialSmooth: true,
      outDepthU8,
      outDepth16,
      outSmoothed: outSmoothedB,
      outRgb: outRgbB,
    });
    expect(r2.depthU8).toBe(outDepthU8);
    expect(r2.depth16).toBe(outDepth16);
    expect(r2.nextState.smoothed).toBe(outSmoothedB);
    expect(r2.nextState.rgb).toBe(outRgbB);
  });

  it('detects letterbox/pillarbox bars while rejecting full-black fades, and pins bars safely', () => {
    const w = 40;
    const h = 24;
    const lbRgb = new Uint8Array(w * h * 3);
    for (let y = 4; y < 20; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 3;
        lbRgb[o] = 90;
        lbRgb[o + 1] = 130;
        lbRgb[o + 2] = 80;
      }
    }
    const lb = detectLetterboxBounds(lbRgb, w, h);
    expect(lb).toEqual({ left: 0, top: 4, right: 40, bottom: 20, hasBars: true });

    const cropped = cropRgbU8(lbRgb, w, lb.left, lb.top, lb.right - lb.left, lb.bottom - lb.top);
    expect(cropped.length).toBe(40 * 16 * 3);
    expect(cropped[0]).toBe(90);

    const pbRgb = new Uint8Array(w * h * 3);
    for (let y = 0; y < h; y++) {
      for (let x = 6; x < 34; x++) {
        const o = (y * w + x) * 3;
        pbRgb[o] = 110;
        pbRgb[o + 1] = 110;
        pbRgb[o + 2] = 110;
      }
    }
    expect(detectLetterboxBounds(pbRgb, w, h)).toEqual({
      left: 6,
      top: 0,
      right: 34,
      bottom: 24,
      hasBars: true,
    });

    const fullRgb = new Uint8Array(w * h * 3).fill(120);
    expect(detectLetterboxBounds(fullRgb, w, h).hasBars).toBe(false);

    // Pure-black transition frame must NOT be misclassified as letterbox bars.
    const blackRgb = new Uint8Array(w * h * 3);
    expect(detectLetterboxBounds(blackRgb, w, h).hasBars).toBe(false);

    // Active-picture depth scatter + normalizeDepthMap isolates active range and pins bars to 128.
    const activeD = new Float32Array(40 * 16).fill(10);
    for (let y = 2; y < 14; y++) {
      for (let x = 15; x < 25; x++) activeD[y * 40 + x] = 60;
    }
    const scattered = scatterActiveFloat32ToFrame(activeD, 40, 16, lb, w, h);
    // Inject extreme fake near spikes inside top & bottom black bars that would crush active range.
    scattered.fill(500, 0, 4 * w);
    scattered.fill(500, 20 * w, h * w);
    const norm = normalizeDepthMap(scattered, w, h, null, 0, {
      enhanceSubjects: false,
      activeBounds: lb,
    });
    expect(norm.depthU8[1 * w + 20]).toBe(norm.depthU8[4 * w + 20]);
    expect(norm.depthU8[22 * w + 20]).toBe(norm.depthU8[19 * w + 20]);
    expect(norm.depthU8[10 * w + 20]).toBeGreaterThan(240);
    expect(norm.depthU8[10 * w + 2]).toBeLessThan(15);
  });

  it('flattens black-outlined subtitles to one rigid plane while ignoring normal frames', () => {
    const w = 80;
    const h = 40;
    const buf = new Float32Array(w * h);
    const rgb = new Uint8Array(w * h * 3);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        buf[y * w + x] = x < 40 ? 0.15 : 0.85;
        const o = (y * w + x) * 3;
        rgb[o] = 70;
        rgb[o + 1] = 90;
        rgb[o + 2] = 65;
      }
    }
    const normalBefore = new Float32Array(buf);
    const noText = stabilizeSubtitleDepthInPlace(buf, w, h, rgb);
    expect(noText).toBeUndefined();
    expect(buf[34 * w + 20]).toBeCloseTo(normalBefore[34 * w + 20], 5);

    // Paint centered 2px white glyph strokes with 2px black outlines across x in [16..64], y in [32..35].
    for (let y = 32; y <= 35; y++) {
      for (let x = 15; x <= 65; x++) {
        const o = (y * w + x) * 3;
        const isOutline = ((x - 15) & 2) === 0;
        const v = isOutline ? 10 : 240;
        rgb[o] = v;
        rgb[o + 1] = v;
        rgb[o + 2] = v;
      }
    }
    const subDepth = stabilizeSubtitleDepthInPlace(buf, w, h, rgb);
    expect(subDepth).toBeDefined();
    const rowVals = Array.from({ length: 48 }, (_, k) => buf[33 * w + 16 + k]);
    const meanVal = rowVals.reduce((a, b) => a + b, 0) / rowVals.length;
    const variance = rowVals.reduce((a, b) => a + (b - meanVal) ** 2, 0) / rowVals.length;
    expect(Math.sqrt(variance)).toBeLessThan(0.01);
    expect(meanVal).toBeGreaterThanOrEqual(0.55);
    expect(meanVal).toBeLessThanOrEqual(0.66);
  });

  it('snaps disocclusion wakes immediately on moderate RGB motion when depth drops sharply', () => {
    const w = 10;
    const h = 10;
    const n = w * h;
    const d1 = new Float32Array(n).fill(0);
    for (let i = 50; i < n; i++) d1[i] = 100;
    d1[1] = 100; // dark subject initially occludes pixel 1
    const rgb1 = new Uint8Array(n * 3).fill(60);
    rgb1[3] = 52;
    rgb1[4] = 52;
    rgb1[5] = 52;
    const r1 = normalizeDepthMap(d1, w, h, null, 0.25, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb: rgb1,
    });

    // Dark subject vacates pixel 1 over dark-ish background (|ΔRGB| = 8, depth drops from 1.0 -> 0.0).
    const d2 = new Float32Array(n).fill(0);
    for (let i = 50; i < n; i++) d2[i] = 100;
    const rgb2 = new Uint8Array(rgb1);
    rgb2[3] = 60;
    rgb2[4] = 60;
    rgb2[5] = 60;
    const r2 = normalizeDepthMap(d2, w, h, r1.nextState, 0.25, {
      enhanceSubjects: false,
      motionAdaptive: true,
      rgb: rgb2,
    });
    expect(r2.nextState.smoothed[1]).toBe(0);
  });

  it('matches 3-channel RGB sharpen/NCHW, byte equality, and large binary base64 round-trip', () => {
    const w = 16;
    const h = 12;
    const count = w * h;
    const rgba = new Uint8ClampedArray(count * 4);
    for (let i = 0; i < count; i++) {
      rgba[i * 4] = (i * 29 + (i % w > 7 ? 70 : 10)) & 0xff;
      rgba[i * 4 + 1] = (i * 53 + (i % w > 7 ? 40 : 5)) & 0xff;
      rgba[i * 4 + 2] = (i * 97 + (i % w > 7 ? 90 : 15)) & 0xff;
      rgba[i * 4 + 3] = 255;
    }
    const rgbA = extractRgbU8(rgba, w, h);
    const rgbB = new Uint8Array(rgbA);
    expect(areUint8ArraysEqual(rgbA, rgbB)).toBe(true);
    rgbB[0] ^= 1;
    expect(areUint8ArraysEqual(rgbA, rgbB)).toBe(false);
    rgbB[0] = rgbA[0];
    rgbB[rgbB.length - 1] ^= 1;
    expect(areUint8ArraysEqual(rgbA, rgbB)).toBe(false);

    preSharpenRgbaInPlace(rgba, w, h, 0.28);
    preSharpenRgbInPlace(rgbA, w, h, 0.28);
    expect(Array.from(rgbA)).toEqual(Array.from(extractRgbU8(rgba, w, h)));

    const nchwRgba = rgbaToNchwFloat32(rgba, w, h);
    const nchwRgb = rgbToNchwFloat32(rgbA, w, h);
    const unitRgba = rgbaToNchwUnitFloat32(rgba, w, h);
    const unitRgb = rgbToNchwUnitFloat32(rgbA, w, h);
    for (let i = 0; i < nchwRgba.length; i++) {
      expect(nchwRgb[i]).toBe(nchwRgba[i]);
      expect(unitRgb[i]).toBe(unitRgba[i]);
    }

    const largeBytes = new Uint8Array(24581);
    for (let i = 0; i < largeBytes.length; i++) {
      largeBytes[i] = i & 0xff;
    }
    const encoded = uint8ToBase64(largeBytes);
    const decoded = base64ToUint8(encoded);
    expect(areUint8ArraysEqual(largeBytes, decoded)).toBe(true);
  });

  it('keeps fused steady-state normalizeDepthMap NaN-free, zero-alloc, and subtitle-safe', () => {
    const w = 64;
    const h = 48;
    const count = w * h;
    const raw = new Float32Array(count);
    const rgb = new Uint8Array(count * 3).fill(45);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        raw[y * w + x] = 15 + (x >= 20 && x <= 44 && y >= 10 && y <= 34 ? 70 : 0);
      }
    }
    // Draw a crisp white black-outlined subtitle bar in bottom 28%
    for (let y = 37; y <= 39; y++) {
      for (let x = 14; x < 50; x++) {
        const o = (y * w + x) * 3;
        const stroke = x % 3 === 0 ? 12 : 242;
        rgb[o] = stroke;
        rgb[o + 1] = stroke;
        rgb[o + 2] = stroke;
      }
    }
    const u8 = new Uint8Array(count);
    const u16 = new Uint8Array(count * 2);
    const smoothed = new Float32Array(count);
    const rgbState = new Uint8Array(count * 3);
    const r1 = normalizeDepthMap(raw, w, h, null, 0.25, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb,
      outDepthU8: u8,
      outDepth16: u16,
      outSmoothed: smoothed,
      outRgb: rgbState,
    });
    const r2 = normalizeDepthMap(raw, w, h, r1.nextState, 0.25, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb,
      outDepthU8: u8,
      outDepth16: u16,
      outSmoothed: smoothed,
      outRgb: rgbState,
    });
    expect(r2.depthU8).toBe(u8);
    expect(r2.depth16).toBe(u16);
    expect(r2.nextState.smoothed).toBe(smoothed);
    expect(r2.nextState.rgb).toBe(rgbState);
    expect(r2.nextState.subtitleDepth).toBeDefined();
    for (let i = 0; i < count; i++) {
      expect(Number.isFinite(smoothed[i])).toBe(true);
      expect(u8[i]).toBe(u16[i * 2]);
    }
  });

  it('matches fused preSharpenRgbToNchw parity, scratch base64 decode, skipDepthU8, and wake snap', () => {
    const w = 18;
    const h = 14;
    const count = w * h;
    const rgb = new Uint8Array(count * 3);
    for (let i = 0; i < rgb.length; i++) {
      rgb[i] = (i * 41 + (i % 7) * 19) & 0xff;
    }
    const rgbCopy = new Uint8Array(rgb);
    preSharpenRgbInPlace(rgbCopy, w, h, 0.28);
    const refNchw = rgbToNchwFloat32(rgbCopy, w, h);
    const fusedNchw = preSharpenRgbToNchwFloat32(rgb, w, h, 0.28);
    expect(fusedNchw).toEqual(refNchw);

    const refUnit = rgbToNchwUnitFloat32(rgbCopy, w, h);
    const fusedUnit = preSharpenRgbToNchwUnitFloat32(rgb, w, h, 0.28);
    expect(fusedUnit).toEqual(refUnit);

    const scratch = new Uint8Array(32000);
    const largeBytes = new Uint8Array(18013);
    for (let i = 0; i < largeBytes.length; i++) largeBytes[i] = (i * 13) & 0xff;
    const b64 = uint8ToBase64(largeBytes);
    const decView = base64ToUint8(b64, scratch);
    expect(decView.buffer).toBe(scratch.buffer);
    expect(areUint8ArraysEqual(largeBytes, decView)).toBe(true);

    // skipDepthU8 keeps outDepthU8 untouched while writing outDepth16
    const u8Untouched = new Uint8Array(count).fill(77);
    const raw = new Float32Array(count).fill(10);
    for (let y = 3; y < 11; y++) {
      for (let x = 5; x < 13; x++) raw[y * w + x] = 80;
    }
    const skipRes = normalizeDepthMap(raw, w, h, null, 0.25, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb,
      outDepthU8: u8Untouched,
      skipDepthU8: true,
    });
    expect(skipRes.depthU8.every((v) => v === 77)).toBe(true);
    expect(skipRes.depth16.some((v) => v > 100)).toBe(true);

    // Wake release: subtle dark-on-dark wake (rgbDelta=4, depthDrop>=0.08) snaps immediately
    // while static pixels (delta<=0.02, rgbDelta=4) remain locked.
    const w0 = new Float32Array(count).fill(0.2);
    const c0 = new Uint8Array(count * 3).fill(50);
    for (let y = 3; y < 11; y++) {
      for (let x = 4; x < 9; x++) {
        w0[y * w + x] = 0.85;
        const o = (y * w + x) * 3;
        c0[o] = 54;
        c0[o + 1] = 54;
        c0[o + 2] = 54;
      }
    }
    const s0 = normalizeDepthMap(w0, w, h, null, 0.25, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: c0,
    });
    const w1 = new Float32Array(count).fill(0.2);
    const c1 = new Uint8Array(count * 3).fill(50);
    for (let y = 3; y < 11; y++) {
      for (let x = 10; x < 15; x++) {
        w1[y * w + x] = 0.85;
        const o = (y * w + x) * 3;
        c1[o] = 54;
        c1[o + 1] = 54;
        c1[o + 2] = 54;
      }
    }
    const s1 = normalizeDepthMap(w1, w, h, s0.nextState, 0.25, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: c1,
    });
    expect(s1.nextState.smoothed[7 * w + 6]).toBeLessThan(0.15);

    // Zero-RGB-delta ViT halo wake drop (depthDrop=0.08..0.11, rgbDelta=0) releases rapidly
    // while rising bleed (depthDrop=-0.09, rgbDelta=0) stays damped by mildAlpha.
    const staticRgb = new Uint8Array(count * 3).fill(80);
    const halo0 = new Float32Array(count).fill(0.2);
    for (let y = 4; y < 10; y++) {
      for (let x = 5; x < 13; x++) halo0[y * w + x] = 0.285;
    }
    const hs0 = normalizeDepthMap(halo0, w, h, null, 0.25, {
      enhanceSubjects: false,
      motionAdaptive: true,
      spatialSmooth: false,
      rgb: staticRgb,
    });
    const prevDropVal = hs0.nextState.smoothed[7 * w + 7];
    const halo1 = new Float32Array(count).fill(0.2);
    for (let y = 4; y < 10; y++) {
      for (let x = 10; x < 16; x++) halo1[y * w + x] = 0.295;
    }
    const hs1 = normalizeDepthMap(halo1, w, h, hs0.nextState, 0.25, {
      enhanceSubjects: false,
      motionAdaptive: true,
      spatialSmooth: false,
      rgb: staticRgb,
    });
    const dropResidual = hs1.nextState.smoothed[7 * w + 7] - hs1.nextState.smoothed[1 * w + 1];
    const riseDelta = hs1.nextState.smoothed[7 * w + 14] - hs0.nextState.smoothed[7 * w + 14];
    expect(prevDropVal).toBeGreaterThan(0.7);
    expect(dropResidual).toBeLessThan(0.25);
    expect(riseDelta).toBeLessThan(0.15);
  });

  it('prevents RMA alignment from collapsing hi below curLo + alignedHiMinRangeMul * curRange', () => {
    const w = 24;
    const h = 16;
    const count = w * h;
    const rgb = new Uint8Array(count * 3).fill(70);
    // Static background ramp across columns (varX > minVarX, R^2 ~ 1.0) plus a small near patch.
    const f1 = new Float32Array(count);
    const f2 = new Float32Array(count);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const isFg = x >= 20 && x <= 22 && y >= 5 && y <= 10;
        const t = x / (w - 1);
        f1[y * w + x] = isFg ? 1.0 : 0.1 + 0.3 * t;
        // Frame 2 inflates static background gradient toward 0.1..0.55 while fg stays at 1.0,
        // making RMA regression slope s < 1 without enough range unless clamped from below.
        f2[y * w + x] = isFg ? 1.0 : 0.1 + 0.55 * t;
      }
    }
    const r1 = normalizeDepthMap(f1, w, h, null, 0.25, {
      enhanceSubjects: false,
      motionAdaptive: true,
      spatialSmooth: false,
      rgb,
    });
    const r2NoEma = normalizeDepthMap(f2, w, h, null, 0, {
      enhanceSubjects: false,
      motionAdaptive: false,
      spatialSmooth: false,
      rgb,
    });
    const r2 = normalizeDepthMap(f2, w, h, r1.nextState, 0.25, {
      enhanceSubjects: false,
      motionAdaptive: true,
      spatialSmooth: false,
      rgb,
    });
    const curLo = r2NoEma.nextState.lo ?? 0;
    const curHi = r2NoEma.nextState.hi ?? 1;
    const curRange = curHi - curLo;
    const minClampedHi = curLo + curRange * RMA_AFFINE_ALIGN_CONSTANTS.alignedHiMinRangeMul;
    const expectedMinHi =
      minClampedHi * (1 - RMA_AFFINE_ALIGN_CONSTANTS.hiExpandDefault) +
      curHi * RMA_AFFINE_ALIGN_CONSTANTS.hiExpandDefault;
    expect(r2.nextState.hi).toBeGreaterThanOrEqual(expectedMinHi - 1e-4);
  });

  it('expands RMA aligned hi on occluder exit to keep uncovered wakes aligned with static bg', () => {
    const w = 32;
    const h = 16;
    const count = w * h;
    const rgb1 = new Uint8Array(count * 3);
    const rgb2 = new Uint8Array(count * 3);
    const f1 = new Float32Array(count);
    const f2 = new Float32Array(count);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const o = i * 3;
        const bgRaw = 0.05 + 0.45 * (Math.min(x, 25) / 25);
        const occ1 = x >= 26 && x <= 28;
        const occ2 = x >= 29;
        f1[i] = occ1 ? 1.0 : bgRaw;
        f2[i] = occ2 ? 0.75 : bgRaw;
        const v1 = occ1 ? 150 : 70;
        const v2 = occ2 ? 150 : 70;
        rgb1[o] = v1;
        rgb1[o + 1] = v1;
        rgb1[o + 2] = v1;
        rgb2[o] = v2;
        rgb2[o + 1] = v2;
        rgb2[o + 2] = v2;
      }
    }
    const r1 = normalizeDepthMap(f1, w, h, null, 0.32, {
      enhanceSubjects: false,
      motionAdaptive: true,
      spatialSmooth: false,
      rgb: rgb1,
    });
    const r2NoEma = normalizeDepthMap(f2, w, h, null, 1.0, {
      enhanceSubjects: false,
      motionAdaptive: false,
      spatialSmooth: false,
      rgb: rgb2,
    });
    const r2 = normalizeDepthMap(f2, w, h, r1.nextState, 0.32, {
      enhanceSubjects: false,
      motionAdaptive: true,
      spatialSmooth: false,
      rgb: rgb2,
    });
    const curLo = r2NoEma.nextState.lo ?? 0;
    const curHi = r2NoEma.nextState.hi ?? 1;
    const curRange = curHi - curLo;
    expect(r2.nextState.hi).toBeGreaterThan(curLo + 1.08 * curRange);
    const wakeIdx = 8 * w + 27;
    const staticBgIdx = 8 * w + 25;
    const wakeDepth = r2.depthU8[wakeIdx] / 255;
    const staticBgDepth = r2.depthU8[staticBgIdx] / 255;
    expect(Math.abs(wakeDepth - staticBgDepth)).toBeLessThan(0.06);
  });
});
