import { describe, expect, it } from 'vitest';
import {
  base64ToUint8,
  computeModelDimensions,
  normalizeDepthMap,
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
      255, 0, 128, 255, // pixel 0
      0, 255, 0, 255, // pixel 1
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
});

describe('base64 helpers', () => {
  it('round-trips arbitrary uint8 arrays', () => {
    const data = new Uint8Array([0, 1, 127, 128, 254, 255]);
    const roundTripped = base64ToUint8(uint8ToBase64(data));
    expect(Array.from(roundTripped)).toEqual(Array.from(data));
  });
});
