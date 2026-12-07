import { describe, expect, it } from 'vitest';
import {
  applySoftAntiRingingClamp,
  blendSrTileIntoAccumulator,
  computeOptimalSrPlan,
  computeSrInputDimensions,
  extractSrTileRgba,
  finalizeSrAccumulatorToRgba,
  padDimensionsToMultiple,
  planSrTiles,
  rgbaToSwin2SrNchw,
  swin2SrNchwToRgba,
} from '../src/shared/sr_preprocess';

describe('sr_preprocess', () => {
  it('pads dimensions upward to multiples of 8', () => {
    expect(padDimensionsToMultiple(64, 64)).toEqual({ paddedWidth: 64, paddedHeight: 64 });
    expect(padDimensionsToMultiple(65, 63)).toEqual({ paddedWidth: 72, paddedHeight: 64 });
    expect(padDimensionsToMultiple(0, -4)).toEqual({ paddedWidth: 8, paddedHeight: 8 });
  });

  it('scales down large inputs to stay within maxDim while preserving aspect ratio', () => {
    expect(computeSrInputDimensions(320, 180, 512)).toEqual({ width: 320, height: 180 });
    expect(computeSrInputDimensions(1280, 720, 512)).toEqual({ width: 512, height: 288 });
    expect(computeSrInputDimensions(720, 1280, 512)).toEqual({ width: 288, height: 512 });
  });

  it('converts RGBA to NCHW [0,1] with edge-replicated padding and back to cropped RGBA 2x', () => {
    // 3x2 image with distinct colors
    const width = 3;
    const height = 2;
    const rgba = new Uint8ClampedArray([
      255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255,
    ]);
    const { paddedWidth, paddedHeight } = padDimensionsToMultiple(width, height, 8);
    expect(paddedWidth).toBe(8);
    expect(paddedHeight).toBe(8);

    const nchw = rgbaToSwin2SrNchw(rgba, width, height, paddedWidth, paddedHeight);
    expect(nchw.length).toBe(3 * paddedWidth * paddedHeight);

    // Top-left pixel is red (1, 0, 0)
    expect(nchw[0]).toBeCloseTo(1, 4);
    expect(nchw[paddedWidth * paddedHeight]).toBeCloseTo(0, 4);
    expect(nchw[2 * paddedWidth * paddedHeight]).toBeCloseTo(0, 4);

    // Replicated right edge (x = 7, y = 0) matches x = 2, y = 0 (blue)
    expect(nchw[7]).toBeCloseTo(0, 4);
    expect(nchw[2 * paddedWidth * paddedHeight + 7]).toBeCloseTo(1, 4);

    // Simulate 2x Swin2SR output (16x16) and crop back to (6x4)
    const outW = paddedWidth * 2;
    const outH = paddedHeight * 2;
    const outNchw = new Float32Array(3 * outW * outH);
    // Fill output (x=0, y=0) with (0.5, 0.25, 0.75) and (x=5, y=3) with (1.2, -0.1, 0.0) to test clamping
    const plane = outW * outH;
    outNchw[0] = 0.5;
    outNchw[plane] = 0.25;
    outNchw[2 * plane] = 0.75;
    const idx53 = 3 * outW + 5;
    outNchw[idx53] = 1.2;
    outNchw[plane + idx53] = -0.1;
    outNchw[2 * plane + idx53] = 0.0;

    const outRgba = swin2SrNchwToRgba(outNchw, outW, outH, width * 2, height * 2);
    expect(outRgba.length).toBe(width * 2 * (height * 2) * 4);
    expect(outRgba[0]).toBe(128);
    expect(outRgba[1]).toBe(64);
    expect(outRgba[2]).toBe(191);
    expect(outRgba[3]).toBe(255);

    const lastByteIdx = (3 * (width * 2) + 5) * 4;
    expect(outRgba[lastByteIdx]).toBe(255);
    expect(outRgba[lastByteIdx + 1]).toBe(0);
    expect(outRgba[lastByteIdx + 2]).toBe(0);
    expect(outRgba[lastByteIdx + 3]).toBe(255);
  });

  it('tiles large frames with overlap and blends seamlessly with zero boundary seams', () => {
    expect(planSrTiles(128, 96, 256, 16)).toEqual([{ x: 0, y: 0, width: 128, height: 96 }]);

    const srcW = 100;
    const srcH = 80;
    const tiles = planSrTiles(srcW, srcH, 64, 16);
    expect(tiles.length).toBe(4);

    // Smooth gradient source image
    const srcRgba = new Uint8ClampedArray(srcW * srcH * 4);
    for (let y = 0; y < srcH; y++) {
      for (let x = 0; x < srcW; x++) {
        const i = (y * srcW + x) * 4;
        srcRgba[i] = Math.round((x / (srcW - 1)) * 240);
        srcRgba[i + 1] = Math.round((y / (srcH - 1)) * 220);
        srcRgba[i + 2] = 128;
        srcRgba[i + 3] = 255;
      }
    }

    const scale = 2;
    const outW = srcW * scale;
    const outH = srcH * scale;
    const accRgb = new Float32Array(outW * outH * 3);
    const accWeight = new Float32Array(outW * outH);

    for (const tile of tiles) {
      const tileSrc = extractSrTileRgba(srcRgba, srcW, srcH, tile);
      const tOutW = tile.width * scale;
      const tOutH = tile.height * scale;
      const tileOut = new Uint8ClampedArray(tOutW * tOutH * 4);
      // Nearest 2x upscale per tile
      for (let ty = 0; ty < tOutH; ty++) {
        for (let tx = 0; tx < tOutW; tx++) {
          const si = (Math.floor(ty / scale) * tile.width + Math.floor(tx / scale)) * 4;
          const di = (ty * tOutW + tx) * 4;
          tileOut[di] = tileSrc[si];
          tileOut[di + 1] = tileSrc[si + 1];
          tileOut[di + 2] = tileSrc[si + 2];
          tileOut[di + 3] = 255;
        }
      }
      blendSrTileIntoAccumulator(
        accRgb,
        accWeight,
        outW,
        outH,
        tileOut,
        tOutW,
        tOutH,
        tile.x * scale,
        tile.y * scale,
        16 * scale,
      );
    }

    const finalRgba = finalizeSrAccumulatorToRgba(accRgb, accWeight, outW, outH);
    expect(finalRgba.length).toBe(outW * outH * 4);
    // Verify exact match across seam regions and outer borders
    let maxErr = 0;
    for (let y = 0; y < outH; y++) {
      for (let x = 0; x < outW; x++) {
        const si = (Math.floor(y / scale) * srcW + Math.floor(x / scale)) * 4;
        const di = (y * outW + x) * 4;
        maxErr = Math.max(
          maxErr,
          Math.abs(finalRgba[di] - srcRgba[si]),
          Math.abs(finalRgba[di + 1] - srcRgba[si + 1]),
          Math.abs(finalRgba[di + 2] - srcRgba[si + 2]),
        );
        expect(finalRgba[di + 3]).toBe(255);
      }
    }
    expect(maxErr).toBeLessThanOrEqual(1);
  });

  it('plans larger WebGPU tiles preserving native 480p and bounds WASM CPU tiling safely', () => {
    const gpu2x = computeOptimalSrPlan(2, 'webgpu');
    expect(gpu2x.maxInputDim).toBe(960);
    expect(gpu2x.tileSize).toBe(384);
    expect(planSrTiles(854, 480, gpu2x.tileSize, gpu2x.overlap).length).toBeLessThanOrEqual(6);

    const gpu4x = computeOptimalSrPlan(4, 'webgpu');
    expect(gpu4x.maxInputDim).toBe(640);
    expect(gpu4x.tileSize).toBe(256);
    expect(gpu4x.maxOutputW).toBe(1920);
    expect(gpu4x.maxOutputH).toBe(1080);

    const wasm4x = computeOptimalSrPlan(4, 'wasm');
    expect(wasm4x.maxInputDim).toBe(256);
    expect(planSrTiles(256, 144, wasm4x.tileSize, wasm4x.overlap).length).toBeLessThanOrEqual(2);
  });

  it('clamps extreme GAN ringing halos while preserving clean in-envelope contrast', () => {
    const srcW = 4;
    const srcH = 4;
    const srcRgba = new Uint8ClampedArray(srcW * srcH * 4);
    for (let i = 0; i < srcW * srcH; i++) {
      srcRgba[i * 4] = 100;
      srcRgba[i * 4 + 1] = 100;
      srcRgba[i * 4 + 2] = 100;
      srcRgba[i * 4 + 3] = 255;
    }
    const outW = 8;
    const outH = 8;
    const outRgba = new Uint8ClampedArray(outW * outH * 4).fill(100);
    // Inject extreme GAN bright & dark ringing spikes + an in-range detail pixel
    outRgba[0] = 255;
    outRgba[4] = 0;
    outRgba[8] = 112;
    applySoftAntiRingingClamp(outRgba, outW, outH, srcRgba, srcW, srcH, 20);
    expect(outRgba[0]).toBe(120);
    expect(outRgba[4]).toBe(80);
    expect(outRgba[8]).toBe(112);
  });
});
