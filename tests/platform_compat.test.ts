import { describe, expect, it } from 'vitest';
import {
  computeOptimalMeshGrid,
  computeSafeXrScaleFactor,
  detectPlatformKind,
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

    expect(computeOptimalMeshGrid('android', 8)).toEqual({ cols: 128, rows: 72 });
    expect(computeOptimalMeshGrid('linux', 4)).toEqual({ cols: 128, rows: 72 });
    expect(computeOptimalMeshGrid('linux', 8, 4096)).toEqual({ cols: 128, rows: 72 });
    expect(computeOptimalMeshGrid('windows', 12, 8192)).toEqual({ cols: 192, rows: 108 });
  });
});
