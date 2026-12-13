import { describe, expect, it } from 'vitest';
import {
  computeAdaptiveRenderTier,
  computeOptimalMeshGrid,
  computeSafeXrScaleFactor,
  detectPlatformKind,
  estimateRenderTierRoofline,
  selectPreferredXrMode,
} from '../src/shared/platform_compat';

describe('detectPlatformKind', () => {
  it('classifies Linux, Windows, Android, and Android Quest User-Agents accurately', () => {
    expect(
      detectPlatformKind('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36'),
    ).toBe('linux');
    expect(
      detectPlatformKind(
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36',
      ),
    ).toBe('windows');
    // Android Chrome UA includes "Linux; Android", so android must win over linux.
    expect(
      detectPlatformKind(
        'Mozilla/5.0 (Linux; Android 14; Pixel 8 Pro) AppleWebKit/537.36 ' +
          'Chrome/131.0.0.0 Mobile Safari/537.36',
      ),
    ).toBe('android');
    expect(
      detectPlatformKind(
        'Mozilla/5.0 (Linux; Android 12; Quest 3) AppleWebKit/537.36 ' +
          'OculusBrowser/34.0 Chrome/128.0.0.0 VR Safari/537.36',
      ),
    ).toBe('android');
  });
});

describe('selectPreferredXrMode', () => {
  it('prefers immersive-vr when available and falls back to immersive-ar on ARCore devices', () => {
    expect(selectPreferredXrMode({ vr: true, ar: true })).toBe('immersive-vr');
    expect(selectPreferredXrMode({ vr: true, ar: false })).toBe('immersive-vr');
    expect(selectPreferredXrMode({ vr: false, ar: true })).toBe('immersive-ar');
    expect(selectPreferredXrMode({ vr: false, ar: false })).toBeNull();
  });
});

describe('computeSafeXrScaleFactor & computeOptimalMeshGrid', () => {
  it('leverages max native WebXR framebuffer scale within GPU limits and adapts mesh density', () => {
    expect(computeSafeXrScaleFactor(2.0, 'android')).toBe(2.0);
    expect(computeSafeXrScaleFactor(3.0, 'android')).toBe(2.0);
    expect(computeSafeXrScaleFactor(0.5, 'android')).toBe(0.75);
    expect(computeSafeXrScaleFactor(1.8, 'linux')).toBe(1.8);
    expect(computeSafeXrScaleFactor(5.0, 'linux')).toBe(4.0);
    expect(computeSafeXrScaleFactor(2.0, 'linux', 2048)).toBe(1.0);
    expect(computeSafeXrScaleFactor(undefined, 'windows')).toBe(1.0);

    expect(computeOptimalMeshGrid('android', 8)).toEqual({ cols: 80, rows: 45 });
    expect(computeOptimalMeshGrid('linux', 4)).toEqual({ cols: 80, rows: 45 });
    expect(computeOptimalMeshGrid('linux', 8, 4096)).toEqual({ cols: 80, rows: 45 });
    expect(computeOptimalMeshGrid('windows', 12, 8192)).toEqual({ cols: 192, rows: 108 });
  });
});

describe('computeAdaptiveRenderTier & estimateRenderTierRoofline', () => {
  it('selects high, balanced, and low tiers cleanly and downgrades under thermal load', () => {
    const high = computeAdaptiveRenderTier({
      platform: 'linux',
      hardwareConcurrency: 12,
      maxTextureSize: 16384,
    });
    expect(high.tier).toBe('high');
    expect(high.srPasses).toBe(2);
    expect(high.layer1Passes).toBe(2);
    expect(high.guidedFboW).toBe(1024);
    expect(high.guidedFormat).toBe('rgba16f');
    expect(high.inpaintPasses).toBe(2);

    const balanced = computeAdaptiveRenderTier({
      platform: 'linux',
      hardwareConcurrency: 6,
      maxTextureSize: 8192,
    });
    expect(balanced.tier).toBe('balanced');
    expect(balanced.meshCols).toBe(128);
    expect(balanced.guidedFboW).toBe(512);
    expect(balanced.guidedFormat).toBe('rgba8');
    expect(balanced.inpaintFboW).toBe(256);
    expect(balanced.inpaintPasses).toBe(1);
    expect(balanced.enableOpticalFlow).toBe(true);
    expect(balanced.srPasses).toBe(1);
    expect(balanced.layer1Passes).toBe(1);
    expect(balanced.layer0FastPath).toBe(true);
    expect(balanced.layer1SrTaps).toBe(3);
    expect(balanced.xrViewportScale).toBe(0.9);

    const mildThermal = computeAdaptiveRenderTier({
      platform: 'linux',
      hardwareConcurrency: 12,
      maxTextureSize: 16384,
      avgFrameMs: 12.5,
      targetFrameMs: 11.1,
    });
    expect(mildThermal.tier).toBe('balanced');

    const low = computeAdaptiveRenderTier({
      platform: 'android',
      hardwareConcurrency: 4,
      maxTextureSize: 4096,
    });
    expect(low.tier).toBe('low');
    expect(low.meshCols).toBe(80);
    expect(low.srPasses).toBe(1);
    expect(low.layer1Passes).toBe(1);
    expect(low.rgssTaps).toBe(4);
    expect(low.guidedFboW).toBe(256);
    expect(low.guidedFormat).toBe('rgba8');
    expect(low.jbuFastMode).toBe(true);
    expect(low.inpaintFboW).toBe(128);
    expect(low.inpaintPasses).toBe(1);
    expect(low.enableOpticalFlow).toBe(false);
    expect(low.layer0FastPath).toBe(true);
    expect(low.layer1FastSr).toBe(true);
    expect(low.layer1SrTaps).toBe(1);
    expect(low.xrViewportScale).toBe(0.75);
    expect(low.preferDepth8).toBe(true);

    const thermal = computeAdaptiveRenderTier({
      platform: 'linux',
      hardwareConcurrency: 12,
      maxTextureSize: 16384,
      avgFrameMs: 22,
      targetFrameMs: 11.1,
    });
    expect(thermal.tier).toBe('low');

    const highRoof = estimateRenderTierRoofline(high);
    const balancedRoof = estimateRenderTierRoofline(balanced);
    const lowRoof = estimateRenderTierRoofline(low);
    expect(lowRoof.offscreenVramMb).toBeLessThan(highRoof.offscreenVramMb / 50);
    expect(balancedRoof.offscreenVramMb).toBeLessThan(highRoof.offscreenVramMb / 12);
    expect(
      highRoof.estimatedTexFetchesPerFrameM / lowRoof.estimatedTexFetchesPerFrameM,
    ).toBeGreaterThanOrEqual(10);
    expect(
      highRoof.estimatedTexFetchesPerFrameM / balancedRoof.estimatedTexFetchesPerFrameM,
    ).toBeGreaterThanOrEqual(4.5);
  });
});
