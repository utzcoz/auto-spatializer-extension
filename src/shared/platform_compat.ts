export type PlatformKind = 'linux' | 'windows' | 'android' | 'other';
export type XrSessionMode = 'immersive-vr' | 'immersive-ar';

export interface PlatformRuntimeInfo {
  platform: PlatformKind;
  isMobile: boolean;
  hardwareConcurrency: number;
}

/**
 * Classifies host OS from a User-Agent string. Checks Android before Linux
 * because Android Chrome User-Agents include `"Linux; Android"`.
 */
export function detectPlatformKind(userAgent: string): PlatformKind {
  const ua = userAgent || '';
  if (/android/i.test(ua)) {
    return 'android';
  }
  if (/windows/i.test(ua)) {
    return 'windows';
  }
  if (/linux|x11|cros/i.test(ua)) {
    return 'linux';
  }
  return 'other';
}

/**
 * Chooses the best immersive WebXR session mode supported by the runtime:
 * prefers `immersive-vr` (Linux/Windows OpenXR & Quest/Cardboard) and falls
 * back to `immersive-ar` (Android ARCore Chrome).
 */
export function selectPreferredXrMode(supported: {
  vr: boolean;
  ar: boolean;
}): XrSessionMode | null {
  if (supported.vr) {
    return 'immersive-vr';
  }
  if (supported.ar) {
    return 'immersive-ar';
  }
  return null;
}

/**
 * Clamps XRWebGLLayer framebuffer scale factor per platform so Android GPUs
 * avoid OOM/reprojection spikes while desktop Linux/Windows stay sharp.
 */
export function computeSafeXrScaleFactor(
  nativeScale: number | undefined,
  platform: PlatformKind,
): number {
  const raw =
    typeof nativeScale === 'number' && Number.isFinite(nativeScale) && nativeScale > 0
      ? nativeScale
      : 1.0;
  if (platform === 'android') {
    return Math.max(0.75, Math.min(1.15, raw));
  }
  return Math.max(0.8, Math.min(1.4, raw));
}

/**
 * Picks a displacement mesh tessellation balanced for mobile Android vs desktop
 * Linux/Windows WebXR runtimes.
 */
export function computeOptimalMeshGrid(
  platform: PlatformKind,
  hardwareConcurrency?: number,
): { cols: number; rows: number } {
  const cores =
    typeof hardwareConcurrency === 'number' &&
    Number.isFinite(hardwareConcurrency) &&
    hardwareConcurrency > 0
      ? hardwareConcurrency
      : 8;

  if (platform === 'android' || cores <= 4) {
    return { cols: 112, rows: 64 };
  }
  return { cols: 160, rows: 90 };
}

/** Reads platform runtime characteristics safely across DOM, worker, and test envs. */
export function getPlatformRuntimeInfo(): PlatformRuntimeInfo {
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const hc =
    typeof navigator !== 'undefined' &&
    typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 8;
  const platform = detectPlatformKind(ua);
  return {
    platform,
    isMobile: platform === 'android',
    hardwareConcurrency: hc,
  };
}
