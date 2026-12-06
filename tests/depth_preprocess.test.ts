import { describe, expect, it } from 'vitest';
import {
  base64ToUint8,
  computeModelDimensions,
  convertLinearDepthToDisparity,
  normalizeDepthMap,
  preSharpenRgbaInPlace,
  rgbaToNchwFloat32,
  uint8ToBase64,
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

  it('stabilizes temporal bounds across small flicker, resets on scene cuts, and smooths patch ripples', () => {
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
});

describe('base64 helpers', () => {
  it('round-trips arbitrary uint8 arrays', () => {
    const data = new Uint8Array([0, 1, 127, 128, 254, 255]);
    const roundTripped = base64ToUint8(uint8ToBase64(data));
    expect(Array.from(roundTripped)).toEqual(Array.from(data));
  });
});
