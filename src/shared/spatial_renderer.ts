import { computeXrAudioPose, type XrAudioPose } from '../content/spatial_audio';
import { unpackDepth16ToFloat32 } from './depth_preprocess';
import { generateFallbackIblRgba, loadPackagedIblImage, writeSkyRayMatrixInto } from './ibl_env';
import { traceEnd, traceStart } from './perf_trace';
import {
  type AdaptiveRenderTierConfig,
  computeAdaptiveRenderTier,
  computeSafeXrScaleFactor,
  getPlatformRuntimeInfo,
  type PlatformKind,
  RENDER_TIER_PRESETS,
  RENDER_TIER_THRESHOLDS,
  type RenderQualityTier,
  selectPreferredXrMode,
  type XrSessionMode,
} from './platform_compat';
import type {
  DepthPreset,
  NormalizedRect,
  PreviewMode,
  SuperResolutionMode,
  VrEnvironmentMode,
} from './types';
import {
  applyVrComfortBounds,
  buildAnchorModelMatrixInto,
  buildXrControlPanels,
  classifyFocusCategory,
  computeAnchorFromViewerTransform,
  computeComfortableScreenSize,
  computeXrEffectiveDepthScale,
  extractXrBinocularFovTangents,
  type FovTangentBounds,
  findBestXrControlPanelHit,
  forwardDirectionFromQuat,
  getDepthPresetConfig,
  nextDepthPreset,
  nextSuperResolutionMode,
  nextVrEnvironmentMode,
  SPATIAL_PROJECTION_CONSTANTS,
  type VrAnchor,
  type XrControlId,
  type XrControlPanel,
} from './vr_comfort';

export const XR_HUD_AUTO_HIDE_MS = 3000;

export const XR_STICK_SEEK_CONSTANTS = {
  /** Horizontal stick deflection |x| required to engage a rewind/fast-forward seek step. */
  engageThreshold: 0.6,
  /** Hysteresis release cutoff |x| < releaseThreshold to re-arm single-flick seeking cleanly. */
  releaseThreshold: 0.3,
  /** Minimum |x|/|y| ratio so vertical thumbstick deflections never trigger horizontal seeking. */
  horizontalDominanceRatio: 1.4,
  /** Seek jump in seconds per left (-10s) or right (+10s) thumbstick step; matches HUD buttons. */
  stepSeconds: 10,
  /** Hold duration (ms) before a sustained stick deflection begins auto-repeating seek steps. */
  initialRepeatDelayMs: 420,
  /** Repeat cadence (ms) while holding the thumbstick left or right continuously. */
  repeatIntervalMs: 220,
} as const;

/**
 * Extracts horizontal thumbstick direction (`-1` rewind, `+1` fast-forward, `0` neutral)
 * with hysteresis and vertical-axis rejection. Prefers xr-standard primary thumbstick axes
 * `[2, 3]` over touchpad `[0, 1]` when 4 axes are present, falling back to `[0, 1]` on
 * non-xr-standard gamepads when `[2, 3]` are idle.
 */
function readHorizontalStickSeekDir(gp: Gamepad, prevDir: -1 | 0 | 1): -1 | 0 | 1 {
  const S = XR_STICK_SEEK_CONSTANTS;
  const axes = gp.axes ?? [];
  let x = 0;
  let y = 0;
  if (axes.length >= 4) {
    const sx = axes[2] ?? 0;
    const sy = axes[3] ?? 0;
    if (Math.abs(sx) > 1e-3 || Math.abs(sy) > 1e-3 || (gp.mapping as string) === 'xr-standard') {
      x = sx;
      y = sy;
    } else {
      x = axes[0] ?? 0;
      y = axes[1] ?? 0;
    }
  } else if (axes.length >= 2) {
    x = axes[0] ?? 0;
    y = axes[1] ?? 0;
  } else {
    return 0;
  }
  const absX = Math.abs(x);
  const absY = Math.abs(y);
  if (absX < absY * S.horizontalDominanceRatio) {
    return 0;
  }
  const dir: -1 | 0 | 1 = x > 0 ? 1 : x < 0 ? -1 : 0;
  if (dir === 0) {
    return 0;
  }
  const threshold = dir === prevDir ? S.releaseThreshold : S.engageThreshold;
  return absX >= threshold ? dir : 0;
}

export const THERMAL_ADAPTATION_CONFIG = {
  /** Initial XR warmup frames ignored so cold shader/texture uploads never trigger false downgrades. */
  warmupFrames: 5,
  /** Upper frame-delta bound (ms) filtering pause/blur resume gaps out of the rolling EMA. */
  maxValidFrameDeltaMs: 250,
  /** Smoothing factor for rolling XR frame interval EMA. */
  emaAlpha: 0.18,
  /** Consecutive over-budget updates required before stepping down runtime GPU tier. */
  downgradeStreakFrames: 12,
  /** Fraction of targetFrameMs required before stepping quality tier back up. */
  recoveryBudgetRatio: 0.88,
  /** Consecutive under-budget updates required before stepping quality tier back up. */
  recoveryStreakFrames: 45,
  /** Viewport scale factor under mild thermal throttling (cuts fill rate while preserving passes). */
  mildThermalViewportScale: 0.85,
  /** Aggressive viewport scale factor under severe thermal throttling to recover frame time cleanly. */
  severeThermalViewportScale: 0.72,
  /** Canonical single-pass BG_INPAINT grid ceiling so 1-pass march always spans >= 12.4% screen. */
  singlePassInpaintCanonicalW: 192,
  singlePassInpaintCanonicalH: 108,
  /** Minimum depth crossfade delta triggering BG_INPAINT refresh when color/depth didn't change. */
  inpaintCrossfadeStepThresh: 0.14,
  /** Crossfade step threshold on low tier keeping Layer 0 synced closely with moving Layer 1. */
  lowTierInpaintCrossfadeStepThresh: 0.06,
  /** Update stride for 2.2s EMA ambient mood FBO on low tier (30Hz vs 90Hz). */
  lowTierAmbientUpdateStride: 3,
  /** Plausible WebXR XRSession.frameRate bounds (Hz) and 90Hz floor preventing 120/144Hz false throttle. */
  validSessionRateMinHz: 30,
  validSessionRateMaxHz: 240,
  preferredMaxTargetHz: 90,
  /** Known sub-90Hz VSync frame intervals (ms -> 80Hz / 72Hz) locked after cadenceLockFrames. */
  steadyCadenceCandidatesMs: [12.5, 13.89] as const,
  cadenceMatchToleranceMs: 0.45,
  cadenceLockToleranceMs: 0.1,
  cadenceLockFrames: 8,
  /** Frame-delta range outside steadyCadenceCandidatesMs resetting locked VSync cadence tracking. */
  cadenceResetMinMs: 11.6,
  cadenceResetMaxMs: 14.5,
} as const;

export const XR_RECENTER_CONSTANTS = {
  /** Initial XR frames during which an exact (0,0,0) identity pose counts as cold untracked startup. */
  coldStartZeroPoseMaxFrames: 15,
  /** Epsilon around origin/identity quaternion components detecting an untracked zero pose. */
  zeroPoseEps: 1e-4,
  /** Post-blur return grace window (ms and minimum frames) catching runtime local-floor recenters. */
  blurReturnWindowMs: 1500,
  blurReturnMinFrames: 8,
  blurReturnHardTimeoutMs: 4500,
  /** Viewer delta yaw (rad) or translation (m) across system-overlay blur triggering auto-recenter. */
  blurReturnMinDeltaYawRad: 0.08,
  blurReturnMinDistMeters: 0.08,
  /** Anchor divergence thresholds when pose snapped back to origin during a blur. */
  blurReturnAnchorDeltaYawRad: 0.12,
  blurReturnAnchorDistMeters: 0.1,
  /** Max XR frame hold duration (ms) tolerated across a direct System/Menu runtime recenter countdown. */
  originSnapMaxDtMs: 6000,
  /** Radial (m) and yaw (rad) envelope defining local-floor origin after an OpenXR recenter snap. */
  originSnapMaxRadiusMeters: 0.35,
  originSnapMaxAbsYawRad: 0.22,
  /** Minimum delta yaw/position triggering recenter on a slow (>500ms) snap onto local-floor origin. */
  originSnapHoldMinDeltaYawRad: 0.18,
  originSnapHoldMinDistMeters: 0.18,
  /** Fast single-frame runtime recenter teleport window and minimum angular/linear velocity gates. */
  fastTeleportMaxDtMs: 500,
  fastTeleportMinDeltaYawRad: 0.16,
  fastTeleportMinYawSpeedRadPerSec: 4.5,
  fastTeleportMinDistMeters: 0.15,
  fastTeleportMinSpeedMetersPerSec: 3.0,
  /** Seated off-origin single-frame teleport gates catching runtime recenters away from room center. */
  anyOriginTeleportMinDeltaYawRad: 0.22,
  anyOriginTeleportMinYawSpeedRadPerSec: 10.0,
  anyOriginTeleportMinDistMeters: 0.22,
  anyOriginTeleportMinSpeedMetersPerSec: 6.0,
  /** Lower dt clamp (s) preventing velocity blow-up on 120Hz/144Hz frame timestamps. */
  minDtSecClamp: 0.008,
} as const;

export const XR_HUD_INTERACTION_CONSTANTS = {
  /** Wake-up grace windows (ms) preventing wake trigger release from clicking hidden HUD buttons. */
  wakeSuppressMs: 450,
  selectWakeSuppressMs: 300,
  /** Max age (ms) for per-source hover, selectstart recoil preservation, and null-pose click fallback. */
  selectStartHoverFallbackMs: 180,
  selectStartRecoilGraceMs: 750,
  selectNullPoseHoverGraceMs: 250,
  /** Deduplication window (ms) between native XR `select` events and gamepad fallback trigger release. */
  nativeSelectDedupMs: 180,
  hoverExpiryMs: 180,
  /** Force-touch thumbstick/touchpad press threshold preventing light thumb rest from latching clicks. */
  thumbstickPressThreshold: 0.85,
  buttonActiveThreshold: 0.25,
  axisWakeThreshold: 0.45,
  /** Laser pointer minimum/overshoot distances (m) and perspective ribbon half-widths (m). */
  rayMinLengthMeters: 2.6,
  rayScreenOvershootMeters: 0.6,
  rayNearHalfWidthMeters: 0.004,
  rayFarHalfWidthMeters: 0.0065,
  /** Hover reticle billboard square size (m) and forward Z bias (m) ahead of HUD button quads. */
  reticleSizeMeters: 0.032,
  reticleZOffsetMeters: 0.004,
  /** Seek bar active track horizontal UV inset/span matching drawSeekBarOnCanvas layout. */
  seekTrackLeftUv: 0.15,
  seekTrackSpanUv: 0.7,
  seekHoverHighlight: 0.4,
  /** HUD depth stepper increment/bounds and auto-disable comfort threshold matching xr_depth scale. */
  depthStepScale: 0.06,
  depthScaleMin: 0.06,
  depthScaleMax: 0.55,
  comfortAutoDisableScale: 0.32,
  /** Focus toggle cycle boundaries and stepped convergence presets (`pop` -> `mid` -> `deep`). */
  focusCyclePopMax: 0.45,
  focusCycleMidMax: 0.6,
  focusCyclePopConv: 0.4,
  focusCycleMidConv: 0.52,
  focusCycleDeepConv: 0.72,
} as const;

export const DESKTOP_VIEW_CONFIG = {
  /** Virtual screen Z distance (m) for desktop SBS/Anaglyph preview; matches XR cinema comfort distance. */
  screenZ: -2.35,
  /** Half inter-pupillary distance (m -> 62mm IPD) for desktop binocular camera separation. */
  ipdHalfMeters: 0.031,
  /** Default vertical FOV (rad, ~53 deg) on wide viewports before responsive aspect widening. */
  baseFovYRad: Math.PI / 3.4,
  /** Minimum aspect ratio before vertical FOV widens to keep 16:9 screens unclipped horizontally. */
  wideAspectThreshold: 1.18,
  minAspectClamp: 0.32,
  /** Upper vertical FOV ceiling (rad) preventing severe perspective distortion on ultra-tall windows. */
  maxFovYRad: Math.PI * 0.62,
  /** Desktop comfort-mode depth scale multiplier; decouples 2D preview from WebXR boost. */
  comfortDepthMultiplier: 0.65,
  /** Max cubic S-curve contrast in WebXR comfort mode to avoid face/silhouette hardness. */
  xrComfortMaxDepthContrast: 1.1,
  /** Duration (ms) of initial fade-in ramp when the first depth map arrives. */
  firstDepthFadeInMs: 420,
} as const;

const DESKTOP_SCREEN_Z = DESKTOP_VIEW_CONFIG.screenZ;
const DESKTOP_IPD_HALF = DESKTOP_VIEW_CONFIG.ipdHalfMeters;

interface OrbitCameraBasis {
  cx: number;
  cy: number;
  cz: number;
  xx: number;
  xy: number;
  xz: number;
  yx: number;
  yy: number;
  yz: number;
  zx: number;
  zy: number;
  zz: number;
}

/**
 * Keeps horizontal FOV wide enough to frame the full 16:9 spatial screen on
 * narrow desktop SBS viewports and portrait Android screens without clipping.
 */
function responsiveDesktopFovY(aspect: number): number {
  const D = DESKTOP_VIEW_CONFIG;
  if (aspect >= D.wideAspectThreshold) {
    return D.baseFovYRad;
  }
  const halfTan = Math.tan(D.baseFovYRad / 2) * (D.wideAspectThreshold / Math.max(D.minAspectClamp, aspect));
  return Math.min(D.maxFovYRad, 2 * Math.atan(halfTan));
}

function computeOrbitCameraBasisInto(
  out: OrbitCameraBasis,
  eyeX: number,
  eyeY: number,
  yaw: number,
  pitch: number,
): OrbitCameraBasis {
  const tz = DESKTOP_SCREEN_Z;
  const radius = Math.abs(DESKTOP_SCREEN_Z);
  // Compute parallel cyclopean orientation first (zero stereo toe-in keystone vertical disparity),
  // then offset the eye origin purely along the camera's right/up axes.
  const baseCx = radius * Math.sin(yaw);
  const baseCy = radius * Math.sin(pitch);
  const baseCz = tz + radius * Math.cos(yaw) * Math.cos(pitch);

  let zx = baseCx;
  let zy = baseCy;
  let zz = baseCz - tz;
  const zLen = Math.hypot(zx, zy, zz) || 1;
  zx /= zLen;
  zy /= zLen;
  zz /= zLen;

  let xx = zz;
  const xy = 0;
  let xz = -zx;
  const xLen = Math.hypot(xx, xy, xz) || 1;
  xx /= xLen;
  xz /= xLen;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out.cx = baseCx + xx * eyeX + yx * eyeY;
  out.cy = baseCy + xy * eyeX + yy * eyeY;
  out.cz = baseCz + xz * eyeX + yz * eyeY;
  out.xx = xx;
  out.xy = xy;
  out.xz = xz;
  out.yx = yx;
  out.yy = yy;
  out.yz = yz;
  out.zx = zx;
  out.zy = zy;
  out.zz = zz;
  return out;
}

const BACKDROP_RGB = [0.16, 0.15, 0.22] as const;

type ButtonIconKind =
  | 'prev'
  | 'back'
  | 'play'
  | 'pause'
  | 'fwd'
  | 'next'
  | 'sr'
  | 'layers'
  | 'minus'
  | 'plus'
  | 'focus'
  | 'recenter'
  | 'exit';

function formatHudTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return '0:00';
  }
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const sStr = String(s).padStart(2, '0');
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${sStr}` : `${m}:${sStr}`;
}

export interface XrVideoHudState {
  hasVideo: boolean;
  paused: boolean;
  currentTime: number;
  duration: number;
  canSeek: boolean;
}

export type XrVideoAction =
  | { type: 'play-pause' }
  | { type: 'prev' }
  | { type: 'next' }
  | { type: 'seek-delta'; deltaSeconds: number }
  | { type: 'seek-fraction'; fraction: number };

export interface XrDepthChangePatch {
  depthPreset?: DepthPreset;
  depthScale?: number;
  convergence?: number;
  curvature?: number;
  comfortMode?: boolean;
}

export const SR_UPSCALER_CONSTANTS = {
  /** Pass-1 Catmull-Rom Keys bicubic negative lobe alpha (0.50 keeps silhouettes crisp & artifact-free). */
  pass1KeysAlpha: 0.5,
  /** Pass-1 5-tap cross span [lo .. hi] suppressing reconstruction on flat H.264/JPEG noise. */
  pass1NoiseSpanLo: 0.032,
  pass1NoiseSpanHi: 0.072,
  /** Pass-1 bilinear-deviation fraction on flat/noisy cells; 0.00 keeps flat PSNR noise-free. */
  pass1NoiseDevMin: 0.0,
  /** Peak Pass-1 deviation fraction on textured/edge cells (0.16 recovers MTF with 0% halo). */
  pass1MidDevMax: 0.16,
  /** Maximum negative RCAS lobe magnitude; capped to prevent ringing halos and noise bloat. */
  rcasLobeMin: -0.22,
  /** Maps UI/renderer uSrSharpen [0..0.68] into normalized RCAS sharpening strength [0..1]. */
  rcasStrengthGain: 1.45,
  /** Local luma contrast span [lo .. hi] gating RCAS to silence flat H.264/JPEG noise. */
  rcasNoiseSpanLo: 0.012,
  rcasNoiseSpanHi: 0.028,
  /** Depth-cliff gradient [lo .. hi] bypassing RCAS noise gate so edgeAtten governs rims alone. */
  rcasNoiseDepthBypassLo: 0.06,
  rcasNoiseDepthBypassHi: 0.16,
  /** Minimum depth-cliff attenuation weight applied on steep silhouette gradients. */
  rcasEdgeAttenMin: 0.15,
  /** Normalized depth-gradient thresholds where RCAS edge attenuation ramps [hi -> lo]. */
  rcasEdgeGradHi: 0.32,
  rcasEdgeGradLo: 0.08,
  /** Subtle negative texture mip bias when sampling upscaled Pass-1 FBO above threshold. */
  mipBiasUpscaled: -0.4,
  upscaleMipThreshold: 0.45,
  /** Fast 1-tap and 3-tap balanced/low-end SR multipliers matching tile-GPU fetch budgets. */
  lowEndDirectMipBias: -0.35,
  fastSrStepScale: 0.75,
  fastSrLobeScale: 0.34,
  fastSrLobeMax: 0.24,
  fastSrEdgeAttenMin: 0.2,
  /** Tangent-aligned edge reconstruction ramp & blend gain for sub-native screen footprints. */
  tanUpscaleLo: 0.92,
  tanUpscaleHi: 0.5,
  tanEdgeFloor: 0.08,
  tanEdgeCeil: 0.28,
  tanStepScale: 0.65,
  tanDirBlend: 0.14,
} as const;

const SR_GL = SR_UPSCALER_CONSTANTS;

/**
 * Exact TypeScript mirror of `SCREEN_FRAG`'s AMD FSR 1.0 RCAS negative-lobe computation.
 * Uses `min(4*minL - 4, -1e-4)` so bright highlights (`minL == 1.0`) never divide by 0
 * or emit `NaN` sparkles on Vulkan/SPIR-V/ANGLE GPUs.
 */
export function computeRcasLobe(
  lC: number,
  lN: number,
  lS: number,
  lW: number,
  lE: number,
  srSharpen: number,
  depthGrad = 0,
): number {
  const U = SR_UPSCALER_CONSTANTS;
  const minL = Math.min(lC, lN, lS, lW, lE);
  const maxL = Math.max(lC, lN, lS, lW, lE);
  const tNoise = Math.max(
    0,
    Math.min(1, (maxL - minL - U.rcasNoiseSpanLo) / (U.rcasNoiseSpanHi - U.rcasNoiseSpanLo)),
  );
  const noiseGate = tNoise * tNoise * (3 - 2 * tNoise);
  const tDepthBypass = Math.max(
    0,
    Math.min(
      1,
      (depthGrad - U.rcasNoiseDepthBypassLo) / (U.rcasNoiseDepthBypassHi - U.rcasNoiseDepthBypassLo),
    ),
  );
  const depthBypass = tDepthBypass * tDepthBypass * (3 - 2 * tDepthBypass);
  const effNoiseGate = Math.max(noiseGate, depthBypass);
  const hitMin = minL / Math.max(4.0 * maxL, 1e-4);
  const hitMax = (1.0 - maxL) / Math.min(4.0 * minL - 4.0, -1e-4);
  const lobeBase = Math.max(U.rcasLobeMin, Math.min(0.0, Math.max(-hitMin, hitMax)));
  const tEdge = Math.max(
    0,
    Math.min(1, (depthGrad - U.rcasEdgeGradHi) / (U.rcasEdgeGradLo - U.rcasEdgeGradHi)),
  );
  const edgeAtten = U.rcasEdgeAttenMin + (1 - U.rcasEdgeAttenMin) * (tEdge * tEdge * (3 - 2 * tEdge));
  const strength = Math.max(0, Math.min(1, srSharpen * U.rcasStrengthGain));
  return lobeBase * strength * edgeAtten * effNoiseGate;
}

/**
 * Exact TypeScript mirror of `SCREEN_FRAG`'s `sampleSuperResColor()` live-video GPU
 * super-resolution (edge-directed tangent reconstruction + AMD FSR 1.0 RCAS negative-lobe
 * sharpening + strict 5-tap anti-ringing envelope clamp), used by the Objective Spatializer
 * Evaluation framework to verify 480p -> 720p/1080p upscaling acuity, fidelity, and safety.
 */
export function applyGpuEasuRcasFilter(
  srcRgb: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  srSharpen = 0.42,
): Uint8Array {
  const sampleBilinear = (u: number, v: number): [number, number, number] => {
    const fx = Math.max(0, Math.min(srcW - 1, u * srcW - 0.5));
    const fy = Math.max(0, Math.min(srcH - 1, v * srcH - 0.5));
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
      (srcRgb[i00] * w00 + srcRgb[i10] * w10 + srcRgb[i01] * w01 + srcRgb[i11] * w11) / 255,
      (srcRgb[i00 + 1] * w00 + srcRgb[i10 + 1] * w10 + srcRgb[i01 + 1] * w01 + srcRgb[i11 + 1] * w11) / 255,
      (srcRgb[i00 + 2] * w00 + srcRgb[i10 + 2] * w10 + srcRgb[i01 + 2] * w01 + srcRgb[i11 + 2] * w11) / 255,
    ];
  };
  const luma = (c: [number, number, number]) => c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114;
  const smooth = (e0: number, e1: number, x: number) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  const out = new Uint8Array(dstW * dstH * 3);
  const dx = Math.max(1 / srcW, (1 / dstW) * 0.75);
  const dy = Math.max(1 / srcH, (1 / dstH) * 0.75);
  const upscaleFactor = smooth(0.92, 0.5, srcW / Math.max(1, dstW));

  for (let y = 0; y < dstH; y++) {
    const v = (y + 0.5) / dstH;
    for (let x = 0; x < dstW; x++) {
      const u = (x + 0.5) / dstW;
      const c = sampleBilinear(u, v);
      const di = (y * dstW + x) * 3;
      if (srSharpen <= 0.01) {
        out[di] = Math.round(c[0] * 255);
        out[di + 1] = Math.round(c[1] * 255);
        out[di + 2] = Math.round(c[2] * 255);
        continue;
      }
      const n = sampleBilinear(u, v - dy);
      const s = sampleBilinear(u, v + dy);
      const w = sampleBilinear(u - dx, v);
      const e = sampleBilinear(u + dx, v);
      const lN = luma(n);
      const lS = luma(s);
      const lW = luma(w);
      const lE = luma(e);

      let cBase: [number, number, number] = c;
      if (upscaleFactor > 0.05) {
        const gx = lE - lW;
        const gy = lS - lN;
        const edgeMag = Math.hypot(gx, gy);
        if (edgeMag > 0.08) {
          const tx = -gy / edgeMag;
          const ty = gx / edgeMag;
          const tA = sampleBilinear(u + tx * dx * 0.65, v + ty * dy * 0.65);
          const tB = sampleBilinear(u - tx * dx * 0.65, v - ty * dy * 0.65);
          const dirBlend = 0.14 * upscaleFactor * smooth(0.08, 0.28, edgeMag);
          cBase = [
            c[0] * (1 - dirBlend) + 0.5 * (tA[0] + tB[0]) * dirBlend,
            c[1] * (1 - dirBlend) + 0.5 * (tA[1] + tB[1]) * dirBlend,
            c[2] * (1 - dirBlend) + 0.5 * (tA[2] + tB[2]) * dirBlend,
          ];
        }
      }

      const lC = luma(cBase);
      const rcasW = computeRcasLobe(lC, lN, lS, lW, lE, srSharpen, 0);
      const invDenom = 1 / (1 + 4 * rcasW);
      for (let ch = 0; ch < 3; ch++) {
        const sharp = (cBase[ch] + (n[ch] + s[ch] + w[ch] + e[ch]) * rcasW) * invDenom;
        const lo = Math.min(c[ch], n[ch], s[ch], w[ch], e[ch]);
        const hi = Math.max(c[ch], n[ch], s[ch], w[ch], e[ch]);
        out[di + ch] = Math.round(Math.max(0, Math.min(1, Math.max(lo, Math.min(hi, sharp)))) * 255);
      }
    }
  }
  return out;
}

/**
 * Computes the offscreen target dimensions for the live 2-pass WebGL2 Catmull-Rom + RCAS
 * upscaler: any video/image below 1080p (360p/480p/540p/720p/900p, landscape or portrait)
 * is reconstructed cleanly to 1080p, while native >= 1080p / 1440p / 4K media bypasses
 * Pass-1 completely (0ms FBO overhead) to preserve original quality untouched.
 */
export function computeGpuSrTargetDimensions(
  srcW: number,
  srcH: number,
  maxTargetW = 1920,
  maxTargetH = 1080,
): { active: boolean; width: number; height: number } {
  const safeW = Math.max(1, Math.round(srcW));
  const safeH = Math.max(1, Math.round(srcH));
  if (safeW < 160 || safeH < 90) {
    return { active: false, width: safeW, height: safeH };
  }
  const isPortrait = safeH > safeW;
  const boundW = isPortrait ? Math.min(maxTargetW, maxTargetH) : Math.max(maxTargetW, maxTargetH);
  const boundH = isPortrait ? Math.max(maxTargetW, maxTargetH) : Math.min(maxTargetW, maxTargetH);
  // Keep original quality untouched whenever media is already >= 1080p (or >= target bound).
  if (safeW >= boundW || safeH >= boundH) {
    return { active: false, width: safeW, height: safeH };
  }
  const scale = Math.min(3.0, boundW / safeW, boundH / safeH);
  if (scale <= 1.04) {
    return { active: false, width: safeW, height: safeH };
  }
  const width = Math.max(safeW, Math.min(boundW, Math.round((safeW * scale) / 2) * 2));
  const height = Math.max(safeH, Math.min(boundH, Math.round((safeH * scale) / 2) * 2));
  return { active: true, width, height };
}

/**
 * Exact TypeScript mirror of the 2-pass WebGL2 GPU upscaler:
 *   Pass 1: 5-tap hardware-accelerated Catmull-Rom bicubic reconstruction (anti-ringing
 *           clamped to the local 4-tap source envelope).
 *   Pass 2: 5-tap AMD FSR 1.0 RCAS contrast-adaptive sharpening with local envelope clamp.
 */
export function applyGpuFsr2PassFilter(
  srcRgb: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  srSharpen = 0.42,
): Uint8Array {
  const sampleBilinear = (u: number, v: number): [number, number, number] => {
    const fx = Math.max(0, Math.min(srcW - 1, u * srcW - 0.5));
    const fy = Math.max(0, Math.min(srcH - 1, v * srcH - 0.5));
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
      (srcRgb[i00] * w00 + srcRgb[i10] * w10 + srcRgb[i01] * w01 + srcRgb[i11] * w11) / 255,
      (srcRgb[i00 + 1] * w00 + srcRgb[i10 + 1] * w10 + srcRgb[i01 + 1] * w01 + srcRgb[i11 + 1] * w11) / 255,
      (srcRgb[i00 + 2] * w00 + srcRgb[i10 + 2] * w10 + srcRgb[i01 + 2] * w01 + srcRgb[i11 + 2] * w11) / 255,
    ];
  };
  const luma = (c: [number, number, number]) => c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114;

  // Pass 1: 5-tap Keys bicubic reconstruction into intermediate HD float RGB buffer
  const U = SR_UPSCALER_CONSTANTS;
  const ka = U.pass1KeysAlpha;
  const smooth = (e0: number, e1: number, v: number): number => {
    const t = Math.max(0, Math.min(1, (v - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const up = new Float32Array(dstW * dstH * 3);
  const invW = 1 / srcW;
  const invH = 1 / srcH;
  for (let y = 0; y < dstH; y++) {
    const sampleY = ((y + 0.5) / dstH) * srcH;
    const tcY = Math.floor(sampleY - 0.5) + 0.5;
    const fy = sampleY - tcY;
    const fy2 = fy * fy;
    const fy3 = fy2 * fy;
    const wy0 = ka * (2 * fy2 - fy3 - fy);
    const wy1 = (2 - ka) * fy3 - (3 - ka) * fy2 + 1;
    const wy3 = ka * (fy3 - fy2);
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
      const wx0 = ka * (2 * fx2 - fx3 - fx);
      const wx1 = (2 - ka) * fx3 - (3 - ka) * fx2 + 1;
      const wx3 = ka * (fx3 - fx2);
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
      const bFx = Math.max(0, Math.min(srcW - 1, sampleX - 0.5));
      const bFy = Math.max(0, Math.min(srcH - 1, sampleY - 0.5));
      const ix0 = Math.floor(bFx);
      const iy0 = Math.floor(bFy);
      const ix1 = Math.min(srcW - 1, ix0 + 1);
      const iy1 = Math.min(srcH - 1, iy0 + 1);
      const bWx = bFx - ix0;
      const bWy = bFy - iy0;
      const bw00 = (1 - bWx) * (1 - bWy);
      const bw10 = bWx * (1 - bWy);
      const bw01 = (1 - bWx) * bWy;
      const bw11 = bWx * bWy;
      const c00 = (iy0 * srcW + ix0) * 3;
      const c10 = (iy0 * srcW + ix1) * 3;
      const c01 = (iy1 * srcW + ix0) * 3;
      const c11 = (iy1 * srcW + ix1) * 3;
      const inv255 = 1 / 255;
      for (let ch = 0; ch < 3; ch++) {
        const p00 = srcRgb[c00 + ch] * inv255;
        const p10 = srcRgb[c10 + ch] * inv255;
        const p01 = srcRgb[c01 + ch] * inv255;
        const p11 = srcRgb[c11 + ch] * inv255;
        const bilin = p00 * bw00 + p10 * bw10 + p01 * bw01 + p11 * bw11;
        const cat = (s0[ch] * cw0 + s1[ch] * cw1 + s2[ch] * cw2 + s3[ch] * cw3 + s4[ch] * cw4) * invSum;
        const lo4 = Math.min(p00, p10, p01, p11);
        const hi4 = Math.max(p00, p10, p01, p11);
        const clampedCat = Math.max(lo4, Math.min(hi4, cat));
        const spanCross =
          Math.max(s0[ch], s1[ch], s2[ch], s3[ch], s4[ch]) - Math.min(s0[ch], s1[ch], s2[ch], s3[ch], s4[ch]);
        const span4 = hi4 - lo4;
        const gate = smooth(U.pass1NoiseSpanLo, U.pass1NoiseSpanHi, spanCross);
        const devFrac = U.pass1NoiseDevMin * (1 - gate) + U.pass1MidDevMax * gate;
        const maxDev = span4 * devFrac;
        const delta = Math.max(-maxDev, Math.min(maxDev, clampedCat - bilin));
        up[di + ch] = Math.max(0, Math.min(1, bilin + delta));
      }
    }
  }

  // Pass 2: 5-tap AMD FSR 1.0 RCAS with strict local 5-tap anti-ringing clamp
  const out = new Uint8Array(dstW * dstH * 3);
  const readUp = (ix: number, iy: number): [number, number, number] => {
    const cx = Math.max(0, Math.min(dstW - 1, ix));
    const cy = Math.max(0, Math.min(dstH - 1, iy));
    const idx = (cy * dstW + cx) * 3;
    return [up[idx], up[idx + 1], up[idx + 2]];
  };
  for (let y = 0; y < dstH; y++) {
    for (let x = 0; x < dstW; x++) {
      const c = readUp(x, y);
      const di = (y * dstW + x) * 3;
      if (srSharpen <= 0.01) {
        out[di] = Math.round(c[0] * 255);
        out[di + 1] = Math.round(c[1] * 255);
        out[di + 2] = Math.round(c[2] * 255);
        continue;
      }
      const n = readUp(x, y - 1);
      const s = readUp(x, y + 1);
      const w = readUp(x - 1, y);
      const e = readUp(x + 1, y);
      const rcasW = computeRcasLobe(luma(c), luma(n), luma(s), luma(w), luma(e), srSharpen, 0);
      const invDenom = 1 / (1 + 4 * rcasW);
      for (let ch = 0; ch < 3; ch++) {
        const sharp = (c[ch] + (n[ch] + s[ch] + w[ch] + e[ch]) * rcasW) * invDenom;
        const lo = Math.min(c[ch], n[ch], s[ch], w[ch], e[ch]);
        const hi = Math.max(c[ch], n[ch], s[ch], w[ch], e[ch]);
        out[di + ch] = Math.round(Math.max(0, Math.min(1, Math.max(lo, Math.min(hi, sharp)))) * 255);
      }
    }
  }
  return out;
}

/**
 * C1-continuous Hermite smoothstep depth crossfade `[0, 1] -> [0, 1]` shared between GPU
 * buffer updates and continuous overlap handoffs. Zero start/end velocity eliminates the
 * initial single-frame kick of cubic ease-out while keeping transitions strictly monotonic.
 */
export function evaluateDepthTransitionEase(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

/**
 * SGSR v1-inspired low-end single-pass spatial upscaler (zero intermediate FBO write/read):
 * uses green-channel edge-direction gradients to minimize mobile ALU/texture fetches,
 * blends tangent edge reconstruction, and applies strict 5-tap anti-ringing sharpening.
 */
export function applyLowEndSinglePassSgsrFilter(
  srcRgb: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  srSharpen = 0.48,
): Uint8Array {
  const out = new Uint8Array(dstW * dstH * 3);
  const invDstW = 1 / Math.max(1, dstW);
  const invDstH = 1 / Math.max(1, dstH);
  const maxX = srcW - 1;
  const maxY = srcH - 1;
  const sampleBilinear = (u: number, v: number, dst: [number, number, number]): [number, number, number] => {
    const fx = Math.max(0, Math.min(maxX, u * srcW - 0.5));
    const fy = Math.max(0, Math.min(maxY, v * srcH - 0.5));
    const x0 = fx | 0;
    const y0 = fy | 0;
    const x1 = x0 < maxX ? x0 + 1 : maxX;
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const wx = fx - x0;
    const wy = fy - y0;
    const w00 = (1 - wx) * (1 - wy);
    const w10 = wx * (1 - wy);
    const w01 = (1 - wx) * wy;
    const w11 = wx * wy;
    const i00 = (y0 * srcW + x0) * 3;
    const i10 = (y0 * srcW + x1) * 3;
    const i01 = (y1 * srcW + x0) * 3;
    const i11 = (y1 * srcW + x1) * 3;
    const inv255 = 1 / 255;
    dst[0] = (srcRgb[i00] * w00 + srcRgb[i10] * w10 + srcRgb[i01] * w01 + srcRgb[i11] * w11) * inv255;
    dst[1] =
      (srcRgb[i00 + 1] * w00 + srcRgb[i10 + 1] * w10 + srcRgb[i01 + 1] * w01 + srcRgb[i11 + 1] * w11) *
      inv255;
    dst[2] =
      (srcRgb[i00 + 2] * w00 + srcRgb[i10 + 2] * w10 + srcRgb[i01 + 2] * w01 + srcRgb[i11 + 2] * w11) *
      inv255;
    return dst;
  };
  const dx1 = invDstW;
  const dy1 = invDstH;
  const dxS = Math.max(0.75 / srcW, invDstW * 1.5);
  const dyS = Math.max(0.75 / srcH, invDstH * 1.5);
  const c: [number, number, number] = [0, 0, 0];
  const n1: [number, number, number] = [0, 0, 0];
  const s1: [number, number, number] = [0, 0, 0];
  const w1: [number, number, number] = [0, 0, 0];
  const e1: [number, number, number] = [0, 0, 0];
  const nS: [number, number, number] = [0, 0, 0];
  const sS: [number, number, number] = [0, 0, 0];
  const wS: [number, number, number] = [0, 0, 0];
  const eS: [number, number, number] = [0, 0, 0];
  const tA: [number, number, number] = [0, 0, 0];
  const tB: [number, number, number] = [0, 0, 0];
  const strength = Math.max(0, Math.min(1, srSharpen * 1.65));

  for (let y = 0; y < dstH; y++) {
    const v = (y + 0.5) * invDstH;
    for (let x = 0; x < dstW; x++) {
      const u = (x + 0.5) * invDstW;
      sampleBilinear(u, v, c);
      // 1-display-pixel cross for guaranteed 0.000% anti-ringing envelope
      sampleBilinear(u, v - dy1, n1);
      sampleBilinear(u, v + dy1, s1);
      sampleBilinear(u - dx1, v, w1);
      sampleBilinear(u + dx1, v, e1);
      // Source-matched SGSR cross for crisp edge-directed green-luma sharpening
      sampleBilinear(u, v - dyS, nS);
      sampleBilinear(u, v + dyS, sS);
      sampleBilinear(u - dxS, v, wS);
      sampleBilinear(u + dxS, v, eS);
      const gC = c[1];
      const gN = nS[1];
      const gS = sS[1];
      const gW = wS[1];
      const gE = eS[1];
      const gx = gE - gW;
      const gy = gS - gN;
      const edgeMag = Math.hypot(gx, gy);
      let b0 = c[0];
      let b1 = c[1];
      let b2 = c[2];
      if (edgeMag > 0.05) {
        const invMag = 1 / edgeMag;
        const tx = -gy * invMag * dxS * 0.55;
        const ty = gx * invMag * dyS * 0.55;
        sampleBilinear(u + tx, v + ty, tA);
        sampleBilinear(u - tx, v - ty, tB);
        const dirBlend = 0.16 * Math.min(1, (edgeMag - 0.05) * 4.5);
        const keep = 1 - dirBlend;
        b0 = b0 * keep + 0.5 * (tA[0] + tB[0]) * dirBlend;
        b1 = b1 * keep + 0.5 * (tA[1] + tB[1]) * dirBlend;
        b2 = b2 * keep + 0.5 * (tA[2] + tB[2]) * dirBlend;
      }
      const minG = Math.min(b1, gN, gS, gW, gE);
      const maxG = Math.max(b1, gN, gS, gW, gE);
      const tNoise = Math.max(0, Math.min(1, (maxG - minG - 0.024) / (0.072 - 0.024)));
      const noiseGate = tNoise * tNoise * (3 - 2 * tNoise);
      const hitMin = minG / Math.max(4 * maxG, 1e-4);
      const hitMax = (1 - maxG) / Math.min(4 * minG - 4, -1e-4);
      const rcasW = Math.max(-0.24, Math.min(0, Math.max(-hitMin, hitMax))) * strength * noiseGate;
      const invDenom = 1 / (1 + 4 * rcasW);
      const di = (y * dstW + x) * 3;
      const rSharp = (b0 + (nS[0] + sS[0] + wS[0] + eS[0]) * rcasW) * invDenom;
      const gSharp = (b1 + (gN + gS + gW + gE) * rcasW) * invDenom;
      const bSharp = (b2 + (nS[2] + sS[2] + wS[2] + eS[2]) * rcasW) * invDenom;
      // Strict 1-display-pixel 5-tap anti-ringing envelope guarantees 0.000% overshoot.
      const rLo = Math.min(c[0], n1[0], s1[0], w1[0], e1[0]);
      const rHi = Math.max(c[0], n1[0], s1[0], w1[0], e1[0]);
      const gLo = Math.min(gC, n1[1], s1[1], w1[1], e1[1]);
      const gHi = Math.max(gC, n1[1], s1[1], w1[1], e1[1]);
      const bLo = Math.min(c[2], n1[2], s1[2], w1[2], e1[2]);
      const bHi = Math.max(c[2], n1[2], s1[2], w1[2], e1[2]);
      out[di] = Math.round(Math.max(0, Math.min(1, Math.max(rLo, Math.min(rHi, rSharp)))) * 255);
      out[di + 1] = Math.round(Math.max(0, Math.min(1, Math.max(gLo, Math.min(gHi, gSharp)))) * 255);
      out[di + 2] = Math.round(Math.max(0, Math.min(1, Math.max(bLo, Math.min(bHi, bSharp)))) * 255);
    }
  }
  return out;
}

/**
 * Computes the exact C0-continuous starting depth buffer for `prevDepthTex` when a new
 * depth map arrives while a previous GPU cross-fade (`0 < currentLerp < 1`) is still active,
 * preventing discontinuous backward/forward depth snaps between rapid inference updates.
 */
export function computeContinuousTransitionStart(
  prevBytes: Uint8Array | null,
  targetBytes: Uint8Array,
  currentLerp: number,
  out?: Uint8Array,
): Uint8Array {
  const len = targetBytes.length;
  const dst = out && out.length === len ? out : new Uint8Array(len);
  if (!prevBytes || prevBytes.length !== len || currentLerp >= 0.999) {
    dst.set(targetBytes);
    return dst;
  }
  const t = Math.max(0, Math.min(1, currentLerp));
  const inv = 1 - t;
  for (let i = 0; i < len; i++) {
    dst[i] = Math.round(prevBytes[i] * inv + targetBytes[i] * t);
  }
  return dst;
}

/**
 * 16-bit big-endian (`hi, lo` per pixel) counterpart to `computeContinuousTransitionStart`.
 * Interpolates full 16-bit integer depth values so overlapping GPU crossfades remain
 * C0-continuous across byte boundaries without quantization snaps.
 */
export function computeContinuousTransitionStart16(
  prevBytes: Uint8Array | null,
  targetBytes: Uint8Array,
  currentLerp: number,
  out?: Uint8Array,
): Uint8Array {
  const len = targetBytes.length;
  const dst = out && out.length === len ? out : new Uint8Array(len);
  if (!prevBytes || prevBytes.length !== len || currentLerp >= 0.999) {
    dst.set(targetBytes);
    return dst;
  }
  const t = Math.max(0, Math.min(1, currentLerp));
  const inv = 1 - t;
  for (let i = 0; i + 1 < len; i += 2) {
    const p = (prevBytes[i] << 8) | prevBytes[i + 1];
    const q = (targetBytes[i] << 8) | targetBytes[i + 1];
    const v = Math.round(p * inv + q * t);
    dst[i] = (v >> 8) & 0xff;
    dst[i + 1] = v & 0xff;
  }
  return dst;
}

export const VIDEO_TRANSITION_CONFIG = {
  /** Fallback inference latency (ms) when timing telemetry is missing or non-positive. */
  fallbackInferenceMs: 60,
  /** Crossfade clamp floor (ms); keeps fast GPU updates responsive without frame snapping. */
  minMs: 35,
  /** Crossfade clamp ceiling (ms); caps WASM blending so moving subjects never trail ghost wakes. */
  maxMs: 75,
  /** Linear scaling factor and additive margin converting inferenceMs to crossfade duration. */
  inferenceRatio: 0.75,
  baseOffsetMs: 15,
  /** Crossfade snap range on raw depth delta: tight steps prevent multi-frame silhouette shelves. */
  crossfadeJumpSnapLo: 0.03,
  crossfadeJumpSnapHi: 0.09,
  /** Active optical-flow snap range: snaps to current advected depth when motion is non-trivial. */
  crossfadeFlowSnapLo: 0.0015,
  crossfadeFlowSnapHi: 0.005,
} as const;

/**
 * Coarse 128x72 GPU optical-flow and 5-tap JBU consensus constants.
 * Paired across `COARSE_FLOW_FRAG` and `JBU_GUIDED_DEPTH_FRAG` so isolated single-block
 * outliers, chaotic cross-cut matches, and stale references never tear silhouettes.
 */
export const OPTICAL_FLOW_CONSTANTS = {
  /** Max age (ms) from depth ref snapshot before optical flow expires cleanly. */
  maxFlowRefAgeMs: 550,
  /** Conservative advection clamp in flow-FBO texels (`<= 0.55 * maxSearchTexels`). */
  maxFlowTexels: 2.2,
  /** Half-patch radius and coarse/fine search clamp in flow-FBO texels. */
  patchRadiusTexels: 2.0,
  maxSearchTexels: 4.0,
  /** Zero-shift SAD static deadzone & full-confidence lower ramp. */
  sadStaticDeadzone: 0.042,
  sadFullMotion: 0.095,
  /** Upper SAD taper rejecting newly uncovered background & large occlusion jumps. */
  sadOcclusionDropLo: 0.22,
  sadOcclusionDropHi: 0.42,
  /** Local RGB texture variance gate keeping flat shirts/cheeks from chasing silhouettes. */
  texVarMin: 0.08,
  texVarFull: 0.22,
  /** Best-match vs zero-shift SAD improvement gate (`bestSad / sad0`). */
  ratioFull: 0.22,
  ratioMax: 0.48,
  /** Residual block-match SAD ceiling rejecting uncertain warps. */
  bestSadFull: 0.038,
  bestSadMax: 0.085,
  /** 5-tap JBU consensus stride as fraction of `uMaxFlowUv` and center-tap weight. */
  consensusStepScale: 0.65,
  consensusCenterWeight: 2.0,
  /** Total weighted confidence gate (`fC.b * consensusCenterWeight + nbrSum`). */
  consensusTotalWMin: 0.55,
  consensusTotalWMax: 1.85,
  /** Neighbor-only confidence sum (`fL.b + fR.b + fU.b + fD.b`); blocks isolated 1-block outliers. */
  consensusNbrWMin: 0.45,
  consensusNbrWMax: 1.35,
  /** Spatial vector agreement taper (`smoothstep(Hi, Lo, length(fC.rg - avgEnc))`). */
  consensusDisagreeLo: 0.12,
  consensusDisagreeHi: 0.32,
} as const;

function smoothstepScalar(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (Math.abs(span) < 1e-8) {
    return x >= edge1 ? 1 : 0;
  }
  const t = Math.max(0, Math.min(1, (x - edge0) / span));
  return t * t * (3 - 2 * t);
}

/**
 * Exact TypeScript mirror of `JBU_GUIDED_DEPTH_FRAG`'s 5-tap consensus optical-flow filter.
 * Ensures isolated rogue block matches (`nbrSum <= consensusNbrWMin`) and chaotic divergent
 * blocks (`length(center.rg - avgEnc) >= consensusDisagreeHi`) attenuate cleanly toward zero.
 */
export function evalOpticalFlowConsensusTs(
  center: readonly [number, number, number],
  neighbors: readonly (readonly [number, number, number])[],
  maxFlowUv: readonly [number, number],
): [number, number] {
  const F = OPTICAL_FLOW_CONSTANTS;
  let nbrSum = 0;
  let weightedEncX = center[0] * center[2] * F.consensusCenterWeight;
  let weightedEncY = center[1] * center[2] * F.consensusCenterWeight;
  for (let i = 0; i < neighbors.length; i++) {
    const [nx, ny, nc] = neighbors[i];
    nbrSum += nc;
    weightedEncX += nx * nc;
    weightedEncY += ny * nc;
  }
  const wSum = center[2] * F.consensusCenterWeight + nbrSum;
  if (wSum <= F.consensusTotalWMin || nbrSum <= F.consensusNbrWMin) {
    return [0, 0];
  }
  const avgEncX = weightedEncX / wSum;
  const avgEncY = weightedEncY / wSum;
  const totalGate = smoothstepScalar(F.consensusTotalWMin, F.consensusTotalWMax, wSum);
  const nbrGate = smoothstepScalar(F.consensusNbrWMin, F.consensusNbrWMax, nbrSum);
  const disagree = Math.hypot(center[0] - avgEncX, center[1] - avgEncY);
  const agreeGate = smoothstepScalar(F.consensusDisagreeHi, F.consensusDisagreeLo, disagree);
  const consensusGate = totalGate * nbrGate * agreeGate;
  return [
    (avgEncX - 0.5) * 2.0 * maxFlowUv[0] * consensusGate,
    (avgEncY - 0.5) * 2.0 * maxFlowUv[1] * consensusGate,
  ];
}

export const LAYER1_VERTEX_GUARD_CONSTANTS = {
  /** Min nbrDepth - nbrBg delta required before neighbor is treated as overhanging foreground. */
  nbrFgOverhangMin: 0.1,
  /** Max selfDepth - selfBg delta for a vertex to qualify as background-side Ring-1 support. */
  selfBgSideDeltaMax: 0.08,
  /** Lower-two-thirds cliff ratio multiplier guaranteeing Ring-1 lift on mid-depth steps. */
  lowerCliffSpanMul: 2.0,
  /** Smoothstep range for background cliff lifting [liftDropMin .. liftDropMax]. */
  liftDropMin: 0.08,
  liftDropMax: 0.18,
  /** Smoothstep range for foreground rim alignment [rimAlignDropMin .. rimAlignDropMax]. */
  rimAlignDropMin: 0.04,
  rimAlignDropMax: 0.12,
  /** Outer cliff triangle discard guard threshold on vIsRealFg (< eps) and vCliffLift (> eps). */
  outerCliffGuardEps: 0.001,
} as const;

/**
 * Computes adaptive GPU depth crossfade duration for live video updates:
 * snaps instantly (`0ms`) on hard RGB/depth scene cuts, tracks briskly (`35–75ms`)
 * so moving objects never drag visible previous-frame depth residuals.
 */
export function computeAdaptiveVideoTransitionMs(inferenceMs: number, sceneCut?: boolean): number {
  if (sceneCut) {
    return 0;
  }
  const V = VIDEO_TRANSITION_CONFIG;
  const safeMs = Number.isFinite(inferenceMs) && inferenceMs > 0 ? inferenceMs : V.fallbackInferenceMs;
  return Math.round(Math.max(V.minMs, Math.min(V.maxMs, safeMs * V.inferenceRatio + V.baseOffsetMs)));
}

/**
 * Exact TypeScript mirror of `SCREEN_VERT`'s wide-subject-safe cliff-neighbor guard.
 * Eliminates interior body/face tears at the 8.8% `rBg3` envelope boundary while lifting
 * 100% of Ring-1 background and mid-depth vertices.
 */
export function shouldAcceptCliffNeighbor(
  nbrDepth: number,
  nbrBg: number,
  selfDepth: number,
  selfBg: number,
): boolean {
  const L = LAYER1_VERTEX_GUARD_CONSTANTS;
  if (nbrDepth - nbrBg <= L.nbrFgOverhangMin) return false;
  const selfDelta = selfDepth - selfBg;
  if (selfDelta < L.selfBgSideDeltaMax) {
    const drop = nbrDepth - selfDepth;
    return (
      drop >= SILHOUETTE_FRAG_CONSTANTS.vertexBgLiftCliffMin || selfDepth - nbrBg < drop * L.lowerCliffSpanMul
    );
  }
  return true;
}

export const SILHOUETTE_FRAG_CONSTANTS = {
  /** Max drop on a true foreground vertex before it is allowed to treat neighbors as overhang cliffs. */
  vertexCliffMaxRealFg: 0.16,
  /** Min depth drop across a Ring-1 background step to lift vertices onto the silhouette support wall. */
  vertexBgLiftCliffMin: 0.16,
  /** Min local neighbor depth span before smooth foreground rim alignment activates. */
  vertexRimSpanMin: 0.24,
  /** Near-background fade band [nearBgMin .. nearBgMax] around zero foreground elevation. */
  nearBgMin: 0.04,
  nearBgMax: 0.18,
  /** Deep drop band [deepDropMin .. deepDropMax] masking plunging background triangles. */
  deepDropMin: 0.14,
  deepDropMax: 0.28,
  /** Plunge stretch gradient mask [plungeMin .. plungeMax] along oblique cliff faces. */
  plungeMin: 0.14,
  plungeMax: 0.28,
  /** Foreground cliff membership range [cliffFgMin .. cliffFgMax] gating AA rim blending. */
  cliffFgMin: 0.1,
  cliffFgMax: 0.24,
  /** High-support discard ceiling [flatSupportMin .. flatSupportMax] eliminating flat background fill. */
  flatSupportMin: 0.92,
  flatSupportMax: 0.995,
  /** Outer background halo feather band [outerAboveBgMin .. outerAboveBgMax] around Layer 1 mask. */
  outerAboveBgMin: 0.015,
  outerAboveBgMax: 0.095,
  /** Steep-cliff background-plane bokeh guard: vertex elevation above bg [min .. max]. */
  bgHaloVertAboveBgMin: 0.04,
  bgHaloVertAboveBgMax: 0.12,
  /** Steep-cliff background-plane bokeh guard: JBU local depth cliff [min .. max]. */
  bgHaloCliffMin: 0.16,
  bgHaloCliffMax: 0.28,
  /** Steep-cliff background-plane bokeh guard: Layer 0 inpaint mask [min .. max]. */
  bgHaloMaskMin: 0.24,
  bgHaloMaskMax: 0.45,
} as const;

export const BG_INPAINT_CONSTANTS = {
  /** Pass-0 and Pass-1 normalized texel step multipliers; Pass 1 widens slightly to bridge thin edges. */
  pass0StepScale: 0.5,
  pass1StepScale: 0.75,
  /** Exponential softness against depth drops behind foreground so only true background colors fill. */
  softBgDepthFalloff: 2.5,
  /** Depth-behind-foreground smoothstep ramp [behindFgMin .. behindFgMax] identifying occluded pixels. */
  behindFgMin: 0.06,
  behindFgMax: 0.16,
  /** Minimum accumulated ray confidence required for pass-1 color fill and confidence output. */
  fillWeightMax: 0.0002,
  passConfMax: 0.0004,
  /** Minimum Pass-1 residual difference alpha before blending over Pass-0 coarse fill. */
  pass1DiffMinAlpha: 0.85,
  /** Clean interior midground donors (3-plane A>B>C occlusion): low cliff, behind A, near bgDepth. */
  midDonorMaxCliff: 0.1,
  midDonorCleanCliff: 0.03,
  midDonorBehindMin: 0.14,
  midDonorBehindMax: 0.24,
  midDonorBgDiffMax: 0.16,
  midDonorBgDiffMin: 0.06,
  /** Donor self-overhang ramp [min..max] on (gn.r-gn.b) so outerRimHalo bg bokeh is never sampled. */
  midDonorSelfOverhangMin: 0.22,
  midDonorSelfOverhangMax: 0.32,
} as const;

export const JBU_GUIDED_CONSTANTS = {
  /** Cardinal and diagonal JBU sampling radii in guided-depth texels (diamond + ring). */
  r1Mul: 0.9,
  r2Mul: 1.35,
  /** Center weight vs diagonal sample weight controlling smoothness along 45-deg silhouettes. */
  centerW: 1.15,
  diagW: 0.65,
  /** Gaussian RGB color sensitivity (higher = crisper adherence to photographic color edges). */
  colorSigma: 20.0,
  /** Same-color bridge floor bounds preserving continuous faces across subtle ViT depth noise. */
  sameColorFloorLo: 0.06,
  sameColorFloorHi: 0.55,
  sameColorWcLo: 0.7,
  sameColorWcHi: 0.93,
  sameColorDAbsHi: 0.28,
  sameColorDAbsLo: 0.14,
  /** Depth range weight sigma and coherent local neighborhood sigma for Didyk local boost. */
  depthSigma: 14.0,
  cohSigma: 28.0,
  /** Cliff safety gate disabling local boost across sharp silhouettes [cliffSafeHi .. cliffSafeLo]. */
  cliffSafeLo: 0.14,
  cliffSafeHi: 0.04,
  /** Foreground elevation gate enabling local boost only on subjects [fgGateLo .. fgGateHi]. */
  fgGateLo: 0.42,
  fgGateHi: 0.62,
  /** Soft-shrinkage noise floor suppressing ViT micro-ripples without knee-slope flicker. */
  detailNoiseTau: 0.008,
  /** Perceptual local detail gain and symmetric clamp preventing silhouette overshoot or flattening. */
  detailGain: 0.56,
  detailMin: -0.045,
  detailMax: 0.07,
} as const;

/** Exact TypeScript mirror of `JBU_GUIDED_DEPTH_FRAG` using shared GLSL constants. */
export function simulateJbuGuidedDepth(
  rawDepth: Float32Array,
  rgb: Uint8Array,
  width: number,
  height: number,
  depthTexelX = 1 / width,
  depthTexelY = 1 / height,
): Float32Array {
  const C = JBU_GUIDED_CONSTANTS;
  const out = new Float32Array(width * height);
  const ss = (e0: number, e1: number, x: number): number => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
  const sampleD = (u: number, v: number): number => {
    const fx = Math.max(0, Math.min(width - 1, clamp01(u) * width - 0.5));
    const fy = Math.max(0, Math.min(height - 1, clamp01(v) * height - 0.5));
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(width - 1, x0 + 1);
    const y1 = Math.min(height - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const d00 = rawDepth[y0 * width + x0];
    const d10 = rawDepth[y0 * width + x1];
    const d01 = rawDepth[y1 * width + x0];
    const d11 = rawDepth[y1 * width + x1];
    return (d00 * (1 - tx) + d10 * tx) * (1 - ty) + (d01 * (1 - tx) + d11 * tx) * ty;
  };
  const sampleRgb = (u: number, v: number): [number, number, number] => {
    const fx = Math.max(0, Math.min(width - 1, clamp01(u) * width - 0.5));
    const fy = Math.max(0, Math.min(height - 1, clamp01(v) * height - 0.5));
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(width - 1, x0 + 1);
    const y1 = Math.min(height - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const i00 = (y0 * width + x0) * 3;
    const i10 = (y0 * width + x1) * 3;
    const i01 = (y1 * width + x0) * 3;
    const i11 = (y1 * width + x1) * 3;
    const inv = 1 / 255;
    const ch = (k: number): number =>
      ((rgb[i00 + k] * (1 - tx) + rgb[i10 + k] * tx) * (1 - ty) +
        (rgb[i01 + k] * (1 - tx) + rgb[i11 + k] * tx) * ty) *
      inv;
    return [ch(0), ch(1), ch(2)];
  };

  const r1x = depthTexelX * C.r1Mul;
  const r1y = depthTexelY * C.r1Mul;
  const r2x = depthTexelX * C.r2Mul;
  const r2y = depthTexelY * C.r2Mul;
  const offsets: ReadonlyArray<readonly [number, number, number]> = [
    [-r1x, 0, 1.0],
    [r1x, 0, 1.0],
    [0, -r1y, 1.0],
    [0, r1y, 1.0],
    [-r2x, -r2y, C.diagW],
    [r2x, -r2y, C.diagW],
    [-r2x, r2y, C.diagW],
    [r2x, r2y, C.diagW],
  ];

  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width;
      const dC = sampleD(u, v);
      const [cr, cg, cb] = sampleRgb(u, v);
      let sumD = dC * C.centerW;
      let sumW = C.centerW;
      let fgSmoothSum = dC;
      let fgSmoothW = 1.0;
      let maxDiff = 0.0;
      for (const [ox, oy, sw] of offsets) {
        const nu = clamp01(u + ox);
        const nv = clamp01(v + oy);
        const dn = sampleD(nu, nv);
        const [nr, ng, nb] = sampleRgb(nu, nv);
        const dr = nr - cr;
        const dg = ng - cg;
        const db = nb - cb;
        const dAbs = Math.abs(dn - dC);
        const wC = Math.exp(-(dr * dr + dg * dg + db * db) * C.colorSigma);
        const sameColorFloor =
          (C.sameColorFloorLo +
            (C.sameColorFloorHi - C.sameColorFloorLo) * ss(C.sameColorWcLo, C.sameColorWcHi, wC)) *
          ss(C.sameColorDAbsHi, C.sameColorDAbsLo, dAbs);
        const wD = sameColorFloor + (1 - sameColorFloor) * Math.exp(-dAbs * C.depthSigma);
        const w = sw * wC * wD;
        sumD += dn * w;
        sumW += w;
        const wCoh = sw * Math.exp(-dAbs * C.cohSigma);
        fgSmoothSum += dn * wCoh;
        fgSmoothW += wCoh;
        if (dAbs > maxDiff) maxDiff = dAbs;
      }
      let guidedDepth = sumD / Math.max(sumW, 1e-4);
      const localFgMean = fgSmoothSum / Math.max(fgSmoothW, 1e-4);
      const localDetail = guidedDepth - localFgMean;
      const shrunkDetail = Math.sign(localDetail) * Math.max(0, Math.abs(localDetail) - C.detailNoiseTau);
      const cliffSafe = ss(C.cliffSafeLo, C.cliffSafeHi, maxDiff);
      const fgGate = ss(C.fgGateLo, C.fgGateHi, guidedDepth);
      const boost = Math.max(C.detailMin, Math.min(C.detailMax, shrunkDetail * C.detailGain));
      guidedDepth = clamp01(guidedDepth + boost * cliffSafe * fgGate);
      out[y * width + x] = guidedDepth;
    }
  }
  return out;
}

/** Exact TS mirror of `SCREEN_FRAG`'s `evalFgMemberAlpha` using shared GLSL constants. */
export function evalFgMemberAlphaTs(
  pixelDepth: number,
  pixelBgDepth: number,
  vertDepth: number,
  cliff: number,
  halfAa: number,
): number {
  const C = SILHOUETTE_FRAG_CONSTANTS;
  const ss = (e0: number, e1: number, x: number): number => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const dj = Math.max(0, vertDepth - pixelDepth);
  const midThresh = Math.max(0.08, Math.min(0.26, cliff * 0.35));
  const jr = ss(Math.max(0.02, midThresh - halfAa), midThresh + halfAa, dj);
  const aboveBg = Math.max(0, pixelDepth - pixelBgDepth);
  const nearBg = 1 - ss(C.nearBgMin, C.nearBgMax, aboveBg);
  const deepDrop = ss(C.deepDropMin, C.deepDropMax, dj);
  const plunge = Math.max(0, pixelDepth - vertDepth);
  const cliffFg = ss(C.cliffFgMin, C.cliffFgMax, aboveBg);
  const plungeReject = ss(C.plungeMin, C.plungeMax, plunge) * cliffFg;
  return 1 - Math.max(Math.max(jr * nearBg, deepDrop), plungeReject);
}

/** Exact TS mirror of `SCREEN_FRAG`'s outer-cliff & background bokeh rejection using shared constants. */
export function evalOuterCliffAlphaTs(
  isRealFg: number,
  cliffLift: number,
  pixelDepth: number,
  pixelBgDepth: number,
  vertDepth = pixelDepth,
  pixelCliff = 0,
  fgMask = 0,
): number {
  const C = SILHOUETTE_FRAG_CONSTANTS;
  const ss = (e0: number, e1: number, x: number): number => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const bgHaloReject =
    (1 - ss(0, 0.001, isRealFg)) *
    (1 - ss(C.bgHaloVertAboveBgMin, C.bgHaloVertAboveBgMax, Math.max(0, vertDepth - pixelBgDepth))) *
    ss(C.bgHaloCliffMin, C.bgHaloCliffMax, pixelCliff) *
    ss(C.bgHaloMaskMin, C.bgHaloMaskMax, fgMask);
  if (bgHaloReject > 0.98) return 0;
  let alpha = 1 - bgHaloReject;
  if (isRealFg < 0.001 && cliffLift > 0.001) {
    const flatSupport = ss(C.flatSupportMin, C.flatSupportMax, cliffLift);
    const aboveBgOuter = ss(C.outerAboveBgMin, C.outerAboveBgMax, pixelDepth - pixelBgDepth);
    alpha *= aboveBgOuter * flatSupport;
  }
  return alpha < 0.02 ? 0 : alpha;
}

/**
 * Exact 2-pass TypeScript mirror of `BG_INPAINT_FRAG` first-hit boundary-seeking ray-march +
 * Pass-1 smooth diffusion disocclusion inpainting. Used by Gate 7 to verify zero foreground
 * color bleed, zero concentric onion-skin banding, zero boundary seam, and accurate mid-depth
 * background propagation across wide disocclusion strips.
 */
export function simulateBgInpaint2Pass(
  rgb: Float32Array,
  guidedR: Float32Array,
  guidedB: Float32Array,
  guidedA: Float32Array,
  w: number,
  h: number,
  guidedG?: Float32Array,
): Float32Array {
  const C = BG_INPAINT_CONSTANTS;
  const dirs = [
    [-1.0, 0.0],
    [1.0, 0.0],
    [-0.92, -0.38],
    [0.92, -0.38],
    [0.0, -0.85],
  ];
  const p0Steps = [0, 1, 2, 3, 4].map((s) => 2.0 + s * (2.0 + s * C.pass0StepScale));
  const p1Steps = [0, 1, 2, 3, 4].map((s) => 3.0 + s * (3.75 + s * C.pass1StepScale));
  const diffOffsets: [number, number, number][] = [
    [0, 0, 1.0],
    [-2.0, 0, 0.72],
    [2.0, 0, 0.72],
    [0, -2.0, 0.72],
    [0, 2.0, 0.72],
    [-2.0, -2.0, 0.5],
    [2.0, -2.0, 0.5],
    [-2.0, 2.0, 0.5],
    [2.0, 2.0, 0.5],
  ];
  const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));
  const ss = (e0: number, e1: number, x: number): number => {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const sampleGuided = (fx: number, fy: number): [number, number, number, number] => {
    const cx = clamp(fx, 0, w - 1);
    const cy = clamp(fy, 0, h - 1);
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const x1 = Math.min(w - 1, x0 + 1);
    const y1 = Math.min(h - 1, y0 + 1);
    const tx = cx - x0;
    const ty = cy - y0;
    const i00 = y0 * w + x0;
    const i10 = y0 * w + x1;
    const i01 = y1 * w + x0;
    const i11 = y1 * w + x1;
    const r =
      (guidedR[i00] * (1 - tx) + guidedR[i10] * tx) * (1 - ty) +
      (guidedR[i01] * (1 - tx) + guidedR[i11] * tx) * ty;
    const g = guidedG
      ? (guidedG[i00] * (1 - tx) + guidedG[i10] * tx) * (1 - ty) +
        (guidedG[i01] * (1 - tx) + guidedG[i11] * tx) * ty
      : 1.0;
    const b =
      (guidedB[i00] * (1 - tx) + guidedB[i10] * tx) * (1 - ty) +
      (guidedB[i01] * (1 - tx) + guidedB[i11] * tx) * ty;
    const a =
      (guidedA[i00] * (1 - tx) + guidedA[i10] * tx) * (1 - ty) +
      (guidedA[i01] * (1 - tx) + guidedA[i11] * tx) * ty;
    return [r, g, b, a];
  };
  const evalBgValidTs = (
    gnR: number,
    gnG: number,
    gnB: number,
    gnA: number,
    selfD: number,
    bgD: number,
    isOh: boolean,
  ): number => {
    const bgPure = ss(0.08, 0.0, gnA);
    const cleanMid = isOh
      ? ss(C.midDonorMaxCliff, C.midDonorCleanCliff, gnG) *
        ss(C.midDonorBehindMin, C.midDonorBehindMax, selfD - gnR) *
        ss(C.midDonorBgDiffMax, C.midDonorBgDiffMin, gnR - bgD) *
        ss(C.midDonorSelfOverhangMin, C.midDonorSelfOverhangMax, gnR - gnB)
      : 0.0;
    const behindFg = isOh ? ss(C.behindFgMin, C.behindFgMax, selfD - gnR) : ss(0.08, -0.02, gnR - selfD);
    return Math.max(bgPure, cleanMid) * behindFg;
  };
  const sampleRgb = (fx: number, fy: number): [number, number, number] => {
    const cx = clamp(fx, 0, w - 1);
    const cy = clamp(fy, 0, h - 1);
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const x1 = Math.min(w - 1, x0 + 1);
    const y1 = Math.min(h - 1, y0 + 1);
    const tx = cx - x0;
    const ty = cy - y0;
    const i00 = (y0 * w + x0) * 3;
    const i10 = (y0 * w + x1) * 3;
    const i01 = (y1 * w + x0) * 3;
    const i11 = (y1 * w + x1) * 3;
    return [
      (rgb[i00] * (1 - tx) + rgb[i10] * tx) * (1 - ty) + (rgb[i01] * (1 - tx) + rgb[i11] * tx) * ty,
      (rgb[i00 + 1] * (1 - tx) + rgb[i10 + 1] * tx) * (1 - ty) +
        (rgb[i01 + 1] * (1 - tx) + rgb[i11 + 1] * tx) * ty,
      (rgb[i00 + 2] * (1 - tx) + rgb[i10 + 2] * tx) * (1 - ty) +
        (rgb[i01 + 2] * (1 - tx) + rgb[i11 + 2] * tx) * ty,
    ];
  };
  const sampleRgba = (buf: Float32Array, fx: number, fy: number): [number, number, number, number] => {
    const cx = clamp(fx, 0, w - 1);
    const cy = clamp(fy, 0, h - 1);
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const x1 = Math.min(w - 1, x0 + 1);
    const y1 = Math.min(h - 1, y0 + 1);
    const tx = cx - x0;
    const ty = cy - y0;
    const i00 = (y0 * w + x0) * 4;
    const i10 = (y0 * w + x1) * 4;
    const i01 = (y1 * w + x0) * 4;
    const i11 = (y1 * w + x1) * 4;
    return [
      (buf[i00] * (1 - tx) + buf[i10] * tx) * (1 - ty) + (buf[i01] * (1 - tx) + buf[i11] * tx) * ty,
      (buf[i00 + 1] * (1 - tx) + buf[i10 + 1] * tx) * (1 - ty) +
        (buf[i01 + 1] * (1 - tx) + buf[i11 + 1] * tx) * ty,
      (buf[i00 + 2] * (1 - tx) + buf[i10 + 2] * tx) * (1 - ty) +
        (buf[i01 + 2] * (1 - tx) + buf[i11 + 2] * tx) * ty,
      (buf[i00 + 3] * (1 - tx) + buf[i10 + 3] * tx) * (1 - ty) +
        (buf[i01 + 3] * (1 - tx) + buf[i11 + 3] * tx) * ty,
    ];
  };

  // Pass 0: First-hit boundary-seeking ray march
  const pass0 = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (guidedA[i] < 0.01) {
        pass0[i * 4] = rgb[i * 3];
        pass0[i * 4 + 1] = rgb[i * 3 + 1];
        pass0[i * 4 + 2] = rgb[i * 3 + 2];
        pass0[i * 4 + 3] = 1;
        continue;
      }
      const selfDepth = guidedR[i];
      const bgDepth = guidedB[i];
      const isOverhangFg = selfDepth - bgDepth > 0.08;
      let csR = 0;
      let csG = 0;
      let csB = 0;
      let wSum = 0;
      for (let d = 0; d < dirs.length; d++) {
        const [dx, dy] = dirs[d];
        const hb = d < 2 ? 1.5 : d < 4 ? 0.85 : 0.35;
        let prevRad = 0;
        for (let s = 0; s < p0Steps.length; s++) {
          const rad = p0Steps[s];
          const [gnR, gnG, gnB, gnA] = sampleGuided(x + dx * rad, y + dy * rad);
          const valid = evalBgValidTs(gnR, gnG, gnB, gnA, selfDepth, bgDepth, isOverhangFg);
          if (valid > 0.15) {
            let hitRad = rad;
            let hitDepth = gnR;
            if (s > 0) {
              const midRad = 0.5 * (prevRad + rad);
              const [mR, mG, mB, mA] = sampleGuided(x + dx * midRad, y + dy * midRad);
              const vMid = evalBgValidTs(mR, mG, mB, mA, selfDepth, bgDepth, isOverhangFg);
              if (vMid > 0.15) {
                hitRad = midRad;
                hitDepth = mR;
              }
            }
            const clearRad = hitRad + 1.0;
            const [cR, cG, cB, cA] = sampleGuided(x + dx * clearRad, y + dy * clearRad);
            const vClear = evalBgValidTs(cR, cG, cB, cA, selfDepth, bgDepth, isOverhangFg);
            const pickRad = vClear > 0.5 ? clearRad : hitRad;
            const [sR, sG, sB] = sampleRgb(x + dx * pickRad, y + dy * pickRad);
            const softBgPref = Math.exp(-Math.max(0, hitDepth - bgDepth) * C.softBgDepthFalloff);
            const ww = (valid * softBgPref * hb) / (0.6 + hitRad * hitRad * 0.14);
            csR += sR * ww;
            csG += sG * ww;
            csB += sB * ww;
            wSum += ww;
            break;
          }
          prevRad = rad;
        }
      }
      const passConf = ss(0, C.passConfMax, wSum);
      const fR = wSum > 1e-6 ? csR / wSum : 0;
      const fG = wSum > 1e-6 ? csG / wSum : 0;
      const fB = wSum > 1e-6 ? csB / wSum : 0;
      pass0[i * 4] = fR * passConf;
      pass0[i * 4 + 1] = fG * passConf;
      pass0[i * 4 + 2] = fB * passConf;
      pass0[i * 4 + 3] = passConf;
    }
  }

  // Pass 1: Un-premultiplied smooth diffusion on filled overhang pixels + deep propagation
  const pass1 = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const baseA = pass0[i * 4 + 3];
      const baseR = baseA > 1e-4 ? pass0[i * 4] / baseA : rgb[i * 3];
      const baseG = baseA > 1e-4 ? pass0[i * 4 + 1] / baseA : rgb[i * 3 + 1];
      const baseB = baseA > 1e-4 ? pass0[i * 4 + 2] / baseA : rgb[i * 3 + 2];
      if (guidedA[i] < 0.01) {
        pass1[i * 4] = baseR;
        pass1[i * 4 + 1] = baseG;
        pass1[i * 4 + 2] = baseB;
        pass1[i * 4 + 3] = 1;
        continue;
      }
      if (baseA >= C.pass1DiffMinAlpha) {
        let csR = 0;
        let csG = 0;
        let csB = 0;
        let wSum = 0;
        for (const [ox, oy, gw] of diffOffsets) {
          const [sR, sG, sB, sA] = sampleRgba(pass0, x + ox, y + oy);
          if (sA > 0.15) {
            const ww = gw * sA;
            csR += (sR / sA) * ww;
            csG += (sG / sA) * ww;
            csB += (sB / sA) * ww;
            wSum += ww;
          }
        }
        const blend = ss(0.01, 0.18, guidedA[i]);
        const dR = wSum > 1e-6 ? csR / wSum : baseR;
        const dG = wSum > 1e-6 ? csG / wSum : baseG;
        const dB = wSum > 1e-6 ? csB / wSum : baseB;
        pass1[i * 4] = baseR * (1 - blend) + dR * blend;
        pass1[i * 4 + 1] = baseG * (1 - blend) + dG * blend;
        pass1[i * 4 + 2] = baseB * (1 - blend) + dB * blend;
        pass1[i * 4 + 3] = 1;
      } else {
        let csR = 0;
        let csG = 0;
        let csB = 0;
        let wSum = 0;
        for (let d = 0; d < dirs.length; d++) {
          const [dx, dy] = dirs[d];
          const hb = d < 2 ? 1.5 : d < 4 ? 0.85 : 0.35;
          for (let s = 0; s < p1Steps.length; s++) {
            const rad = p1Steps[s];
            const [sR, sG, sB, sA] = sampleRgba(pass0, x + dx * rad, y + dy * rad);
            if (sA > 0.35) {
              const ww = (sA * hb) / (0.6 + rad * rad * 0.05);
              csR += (sR / sA) * ww;
              csG += (sG / sA) * ww;
              csB += (sB / sA) * ww;
              wSum += ww;
              break;
            }
          }
        }
        const fw = ss(0, C.fillWeightMax, wSum);
        const fR = wSum > 1e-6 ? csR / wSum : baseR;
        const fG = wSum > 1e-6 ? csG / wSum : baseG;
        const fB = wSum > 1e-6 ? csB / wSum : baseB;
        pass1[i * 4] = baseR * (1 - fw) + fR * fw;
        pass1[i * 4 + 1] = baseG * (1 - fw) + fG * fw;
        pass1[i * 4 + 2] = baseB * (1 - fw) + fB * fw;
        pass1[i * 4 + 3] = Math.max(baseA, ss(0, C.passConfMax, wSum));
      }
    }
  }
  return pass1;
}

/**
 * Exact TypeScript mirror of `SCREEN_VERT`'s Layer 1 foreground/support vertex depth
 * calculation. Used by Gate 11 (`geometricDistortionFidelity`) to verify that real
 * continuous foreground slopes (`isRealFg`) NEVER suffer false upward cliff-lifting
 * (bloating/terracing) while Ring-1 background support vertices still lift cleanly.
 */
export function computeLayer1VertexDepth(
  selfDepth: number,
  selfBg: number,
  maxAcceptedNbrDepth: number,
  minNbrDepth = selfDepth,
): { rawDepth: number; isRealFg: boolean; cliffLift: number } {
  const L = LAYER1_VERTEX_GUARD_CONSTANTS;
  const smoothstep01 = (e0: number, e1: number, x: number) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const fgDepthDelta = selfDepth - selfBg;
  const isBgSide = fgDepthDelta < L.selfBgSideDeltaMax;
  const cliffDrop = Math.max(0, maxAcceptedNbrDepth - selfDepth);
  const cliffLift = smoothstep01(L.liftDropMin, L.liftDropMax, cliffDrop);
  const isRealFg =
    !isBgSide && fgDepthDelta >= cliffDrop && cliffDrop < SILHOUETTE_FRAG_CONSTANTS.vertexCliffMaxRealFg;
  const localSpan = maxAcceptedNbrDepth - minNbrDepth;
  const rimAlign =
    isRealFg && localSpan > SILHOUETTE_FRAG_CONSTANTS.vertexRimSpanMin
      ? smoothstep01(L.rimAlignDropMin, L.rimAlignDropMax, cliffDrop)
      : 0;
  const effectiveLift = isRealFg ? 0 : cliffLift;
  const rawDepth = selfDepth + (maxAcceptedNbrDepth - selfDepth) * Math.max(effectiveLift, rimAlign);
  return { rawDepth, isRealFg, cliffLift: effectiveLift };
}

/**
 * Exact TypeScript mirror of `JBU_GUIDED_DEPTH_FRAG`'s perceptual local disparity contrast
 * operator (Didyk et al., SIGGRAPH 2011): amplifies subtle curved 3D volume on human faces,
 * noses, cheeks, shoulders, and hands strictly inside cliff-safe foreground regions.
 */
export function computePerceptualLocalDepthBoost(
  centerDepth: number,
  coherentNeighborMean: number,
  maxNbrDiff: number,
): number {
  const J = JBU_GUIDED_CONSTANTS;
  const smoothstep01 = (e0: number, e1: number, x: number) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const cliffSafe = 1 - smoothstep01(J.cliffSafeHi, J.cliffSafeLo, maxNbrDiff);
  const fgGate = smoothstep01(J.fgGateLo, J.fgGateHi, centerDepth);
  const localDetail = centerDepth - coherentNeighborMean;
  const shrunkDetail = Math.sign(localDetail) * Math.max(0, Math.abs(localDetail) - J.detailNoiseTau);
  const clampedBoost = Math.max(J.detailMin, Math.min(J.detailMax, shrunkDetail * J.detailGain));
  return Math.max(0, Math.min(1, centerDepth + clampedBoost * cliffSafe * fgGate));
}

/**
 * Exact zero-derivative TypeScript mirror of `SCREEN_FRAG`'s double-locked stretched
 * outer-cliff triangle detector.
 */
export function isStretchedOuterCliffTriangle(isRealFg: number, cliffLift: number): boolean {
  const eps = LAYER1_VERTEX_GUARD_CONSTANTS.outerCliffGuardEps;
  return isRealFg < eps && cliffLift > eps;
}

/**
 * Exact 2x2 Jacobian inverse (Cramer's rule) recovering the view-invariant UV-space depth
 * gradient `||grad_uv(vVertexDepth)||` from screen-space derivatives (`dFdx`/`dFdy`).
 * Unlike naive `fwidth(d) / fwidth(uv)` — which collapses below threshold on horizontally
 * stretched oblique cliff triangles because un-stretched `dFdy(uv.y)` dominates the
 * denominator — the Jacobian inverse stays mathematically constant regardless of stretch.
 */
export function computeJacobianUvDepthSlope(
  dDx: number,
  dDy: number,
  uvDxX: number,
  uvDxY: number,
  uvDyX: number,
  uvDyY: number,
): number {
  const det = uvDxX * uvDyY - uvDxY * uvDyX;
  const vertFw = Math.abs(dDx) + Math.abs(dDy);
  if (Math.abs(det) > 1e-11) {
    const gu = (dDx * uvDyY - dDy * uvDxY) / det;
    const gv = (-dDx * uvDyX + dDy * uvDxX) / det;
    return Math.hypot(gu, gv);
  }
  return vertFw > 1e-4 ? 999.0 : 0.0;
}

/**
 * Exact TypeScript mirror of `SCREEN_FRAG`'s Layer-1 stretched rubber-wall rejection
 * alpha. Returns `1.0` on smooth faces/surfaces so curved 3D volume stays 100% solid,
 * and drops smoothly to `0.0` on triangles stretching across steep foreground-to-background
 * depth cliffs so Layer 0's seamless inpainted background appears behind floating subjects.
 */
export function computeTwoLayerStretchAlpha(
  vertexDepth: number,
  pixelGuidedDepth: number,
  vertUvSlope: number,
  depthCliff: number,
  guidedFw = 0.04,
): number {
  const ss = (e0: number, e1: number, x: number): number => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const depthJump = Math.abs(vertexDepth - pixelGuidedDepth);
  const midThresh = Math.max(0.08, Math.min(0.26, depthCliff * 0.35));
  const halfAa = Math.max(0.082, Math.min(0.25, guidedFw * 0.92));
  const jumpReject = ss(Math.max(0.02, midThresh - halfAa), midThresh + halfAa, depthJump);
  // Unconditional view- and grid-invariant cliff slope (quadDepthStep * 320) kills stretched
  // cliff triangles across the ENTIRE triangle (including outer tips where depthCliff == 0
  // and vertexDepth approaches bgDepth), while keeping smooth faces and moving-body folds
  // (quadDepthStep <= 0.13 -> normSlope <= 41.6) 100% solid with zero interior pinholes.
  const cliffSlopeReject = ss(42.0, 72.0, vertUvSlope);
  return 1.0 - Math.max(jumpReject, cliffSlopeReject);
}

/**
 * Exact TypeScript mirror of `SCREEN_FRAG`'s 8-tap Double-RGSS sub-pixel silhouette
 * coverage filter (inner 0.48px + outer 1.17px rotated rings) with 1px confetti suppression.
 * Accepts either 4 sub-depths (legacy callers) or 8 sub-depths (full 2-ring RGSS).
 */
export function computeRgssSilhouetteCoverage(
  vertexDepth: number,
  centerDepth: number,
  subDepths:
    | [number, number, number, number]
    | [number, number, number, number, number, number, number, number],
  depthFwidth: number,
  depthCliff: number,
  guidedFw: number,
): number {
  const ss = (e0: number, e1: number, x: number): number => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const aC = computeTwoLayerStretchAlpha(vertexDepth, centerDepth, depthFwidth, depthCliff, guidedFw);
  const a0 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[0], depthFwidth, depthCliff, guidedFw);
  const a1 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[1], depthFwidth, depthCliff, guidedFw);
  const a2 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[2], depthFwidth, depthCliff, guidedFw);
  const a3 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[3], depthFwidth, depthCliff, guidedFw);
  const innerAvg = 0.25 * (a0 + a1 + a2 + a3);
  let cov: number;
  let nbrAvg: number;
  if (subDepths.length === 8) {
    const a4 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[4], depthFwidth, depthCliff, guidedFw);
    const a5 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[5], depthFwidth, depthCliff, guidedFw);
    const a6 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[6], depthFwidth, depthCliff, guidedFw);
    const a7 = computeTwoLayerStretchAlpha(vertexDepth, subDepths[7], depthFwidth, depthCliff, guidedFw);
    const outerAvg = 0.25 * (a4 + a5 + a6 + a7);
    cov = 0.1 * aC + 0.46 * innerAvg + 0.44 * outerAvg;
    nbrAvg = 0.5 * (innerAvg + outerAvg);
  } else {
    cov = 0.2 * aC + 0.8 * innerAvg;
    nbrAvg = innerAvg;
  }
  // Suppress isolated 1px foreground confetti islands surrounded by background sub-samples
  // without clipping the outer RGSS feather along continuous silhouettes.
  return cov * ss(0.08, 0.24, nbrAvg);
}

// Fixed auxiliary offscreen GPU buffer dimensions (guided JBU & inpainting FBO dimensions
// scale adaptively per GPU/thermal tier via computeAdaptiveRenderTier in platform_compat.ts):
const FLOW_FBO_W = 128;
const FLOW_FBO_H = 72;
const ENV_AMB_W = 16;
const ENV_AMB_H = 8;

const FULLSCREEN_UV_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPos;
out vec2 vUv;

void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

// Downsamples live `colorTex` to a canonical 128x72 RGB pyramid level using a 4-tap mip-0
// box prefilter so static frames produce exact bit-for-bit zero motion AND active WebXR
// sessions (which skip colorTex mipmap flushes on <=1080p video) never read stale mip levels
// or suffer single-tap aliasing shimmer.
const FLOW_DOWNSAMPLE_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uColorTex;
uniform vec4 uCropRect;
out vec4 outColor;

void main() {
  vec2 stepUv = uCropRect.zw * vec2(0.25 / 128.0, 0.25 / 72.0);
  vec2 uvMin = uCropRect.xy;
  vec2 uvMax = uCropRect.xy + uCropRect.zw;
  vec2 uv = uvMin + clamp(vUv, 0.0, 1.0) * uCropRect.zw;
  vec3 c0 = textureLod(uColorTex, clamp(uv + vec2(-stepUv.x, -stepUv.y), uvMin, uvMax), 0.0).rgb;
  vec3 c1 = textureLod(uColorTex, clamp(uv + vec2( stepUv.x, -stepUv.y), uvMin, uvMax), 0.0).rgb;
  vec3 c2 = textureLod(uColorTex, clamp(uv + vec2(-stepUv.x,  stepUv.y), uvMin, uvMax), 0.0).rgb;
  vec3 c3 = textureLod(uColorTex, clamp(uv + vec2( stepUv.x,  stepUv.y), uvMin, uvMax), 0.0).rgb;
  outColor = vec4(0.25 * (c0 + c1 + c2 + c3), 1.0);
}
`;

// 90Hz Coarse GPU Optical-Flow Estimator (128x72 = 9,216 texels, < 0.05ms):
// Computes confidence-gated backward motion vectors from live video (`uLiveTex`) to
// the exact video frame that produced `depthTex` (`uRefTex`) so moving subjects' 3D
// silhouettes track smoothly between depth inference updates with zero outline carving.
const COARSE_FLOW_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uLiveTex;
uniform sampler2D uRefTex;
uniform vec2 uFlowTexel;
out vec4 outColor;

float patchSad(vec2 uv, vec2 shift) {
  vec2 rUv = clamp(uv - shift, 0.0, 1.0);
  // Wider +-2 flow-texel diamond (5 taps, 0 extra cost) prevents flat shirts/faces
  // from chasing random similar-brightness background blocks across the silhouette.
  vec2 tx = uFlowTexel * ${OPTICAL_FLOW_CONSTANTS.patchRadiusTexels.toFixed(1)};
  vec3 d0 = abs(texture(uLiveTex, uv).rgb - texture(uRefTex, rUv).rgb);
  vec3 d1 = abs(
    texture(uLiveTex, clamp(uv + vec2(tx.x, 0.0), 0.0, 1.0)).rgb -
    texture(uRefTex, clamp(rUv + vec2(tx.x, 0.0), 0.0, 1.0)).rgb
  );
  vec3 d2 = abs(
    texture(uLiveTex, clamp(uv - vec2(tx.x, 0.0), 0.0, 1.0)).rgb -
    texture(uRefTex, clamp(rUv - vec2(tx.x, 0.0), 0.0, 1.0)).rgb
  );
  vec3 d3 = abs(
    texture(uLiveTex, clamp(uv + vec2(0.0, tx.y), 0.0, 1.0)).rgb -
    texture(uRefTex, clamp(rUv + vec2(0.0, tx.y), 0.0, 1.0)).rgb
  );
  vec3 d4 = abs(
    texture(uLiveTex, clamp(uv - vec2(0.0, tx.y), 0.0, 1.0)).rgb -
    texture(uRefTex, clamp(rUv - vec2(0.0, tx.y), 0.0, 1.0)).rgb
  );
  vec3 s = d0 + d1 + d2 + d3 + d4;
  return (s.r + s.g + s.b) / 15.0;
}

void main() {
  vec2 uv = clamp(vUv, 0.0, 1.0);
  float sad0 = patchSad(uv, vec2(0.0));
  // Strict static deadzone: static pixels emit exact zero motion (0.5, 0.5).
  if (sad0 < ${OPTICAL_FLOW_CONSTANTS.sadStaticDeadzone.toFixed(3)}) {
    outColor = vec4(0.5, 0.5, 0.0, 1.0);
    return;
  }

  // Texture-variance gate: flat untextured regions (white shirts, smooth cheeks) MUST NOT
  // block-match across silhouettes onto similar-luma walls (causes interior body/eye tears!).
  vec2 tx = uFlowTexel * ${OPTICAL_FLOW_CONSTANTS.patchRadiusTexels.toFixed(1)};
  vec3 c0 = texture(uLiveTex, uv).rgb;
  vec3 cL = texture(uLiveTex, clamp(uv - vec2(tx.x, 0.0), 0.0, 1.0)).rgb;
  vec3 cR = texture(uLiveTex, clamp(uv + vec2(tx.x, 0.0), 0.0, 1.0)).rgb;
  vec3 cU = texture(uLiveTex, clamp(uv - vec2(0.0, tx.y), 0.0, 1.0)).rgb;
  vec3 cD = texture(uLiveTex, clamp(uv + vec2(0.0, tx.y), 0.0, 1.0)).rgb;
  float texVar = length(cR - cL) + length(cD - cU) + length(c0 - 0.25 * (cL + cR + cU + cD));
  if (texVar < ${OPTICAL_FLOW_CONSTANTS.texVarMin.toFixed(2)}) {
    outColor = vec4(0.5, 0.5, 0.0, 1.0);
    return;
  }

  vec2 coarseCands[12] = vec2[12](
    vec2(-2.0, 0.0), vec2(2.0, 0.0), vec2(0.0, -2.0), vec2(0.0, 2.0),
    vec2(-4.0, 0.0), vec2(4.0, 0.0), vec2(0.0, -4.0), vec2(0.0, 4.0),
    vec2(-2.0, -2.0), vec2(2.0, -2.0), vec2(-2.0, 2.0), vec2(2.0, 2.0)
  );
  vec2 bestOff = vec2(0.0);
  float bestSad = sad0;
  for (int i = 0; i < 12; i++) {
    float s = patchSad(uv, coarseCands[i] * uFlowTexel);
    if (s < bestSad) {
      bestSad = s;
      bestOff = coarseCands[i];
    }
  }
  vec2 refineBase = bestOff;
  vec2 fineCands[4] = vec2[4](
    vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(0.0, -1.0), vec2(0.0, 1.0)
  );
  float maxSearch = ${OPTICAL_FLOW_CONSTANTS.maxSearchTexels.toFixed(1)};
  for (int i = 0; i < 4; i++) {
    vec2 cand = clamp(refineBase + fineCands[i], vec2(-maxSearch), vec2(maxSearch));
    float s = patchSad(uv, cand * uFlowTexel);
    if (s < bestSad) {
      bestSad = s;
      bestOff = cand;
    }
  }

  // Require clear improvement over zero-shift, real patch texture, low residual error, and
  // moderate occlusion delta so newly uncovered background never drags foreground wake tears.
  float ratio = bestSad / max(sad0, 1e-4);
  float conf =
    smoothstep(${OPTICAL_FLOW_CONSTANTS.sadStaticDeadzone.toFixed(3)},
               ${OPTICAL_FLOW_CONSTANTS.sadFullMotion.toFixed(3)}, sad0) *
    smoothstep(${OPTICAL_FLOW_CONSTANTS.sadOcclusionDropHi.toFixed(2)},
               ${OPTICAL_FLOW_CONSTANTS.sadOcclusionDropLo.toFixed(2)}, sad0) *
    smoothstep(${OPTICAL_FLOW_CONSTANTS.texVarMin.toFixed(2)},
               ${OPTICAL_FLOW_CONSTANTS.texVarFull.toFixed(2)}, texVar) *
    smoothstep(${OPTICAL_FLOW_CONSTANTS.ratioMax.toFixed(2)},
               ${OPTICAL_FLOW_CONSTANTS.ratioFull.toFixed(2)}, ratio) *
    smoothstep(${OPTICAL_FLOW_CONSTANTS.bestSadMax.toFixed(3)},
               ${OPTICAL_FLOW_CONSTANTS.bestSadFull.toFixed(3)}, bestSad);
  vec2 enc = 0.5 + 0.5 * (bestOff / maxSearch) * conf;
  outColor = vec4(clamp(enc, 0.0, 1.0), conf, 1.0);
}
`;
export const SPATIAL_COARSE_FLOW_FRAG_SOURCE = COARSE_FLOW_FRAG;

// Pass 1 (Live 480p -> 720p/1080p GPU Upscaler): 5-tap Hardware-Accelerated Catmull-Rom
// Bicubic reconstruction. Runs ONCE per uploaded sub-HD frame into a shared HD FBO
// (TEXTURE14) in <0.25ms before stereo eye draws, beating 12-tap EASU in both 720p/1080p
// PSNR & SSIM with 2.4x fewer texture fetches, followed by Pass 2 AMD FSR 1.0 RCAS.
const EASU_UPSCALER_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uColorTex;
uniform vec4 uCropRect;
uniform vec2 uSrcSize;
out vec4 outColor;

vec3 fetchCatmull(vec2 normUv) {
  vec2 clamped = clamp(normUv, vec2(0.0), vec2(1.0));
  vec2 uv = uCropRect.xy + clamped * uCropRect.zw;
  return textureLod(uColorTex, uv, 0.0).rgb;
}

void main() {
  vec2 invSrc = 1.0 / max(uSrcSize, vec2(1.0));
  vec2 samplePos = vUv * uSrcSize;
  vec2 tc = floor(samplePos - 0.5) + 0.5;
  vec2 f = samplePos - tc;
  vec2 f2 = f * f;
  vec2 f3 = f2 * f;

  const float ka = ${SR_GL.pass1KeysAlpha.toFixed(2)};
  vec2 w0 = ka * (2.0 * f2 - f3 - f);
  vec2 w1 = (2.0 - ka) * f3 - (3.0 - ka) * f2 + 1.0;
  vec2 w3 = ka * (f3 - f2);
  vec2 w2 = 1.0 - w0 - w1 - w3;

  vec2 w12 = w1 + w2;
  vec2 tc0 = (tc - 1.0) * invSrc;
  vec2 tc3 = (tc + 2.0) * invSrc;
  vec2 tc12 = (tc + w2 / max(w12, vec2(1e-5))) * invSrc;

  vec3 s0 = fetchCatmull(vec2(tc12.x, tc0.y));
  vec3 s1 = fetchCatmull(vec2(tc0.x,  tc12.y));
  vec3 s2 = fetchCatmull(vec2(tc12.x, tc12.y));
  vec3 s3 = fetchCatmull(vec2(tc3.x,  tc12.y));
  vec3 s4 = fetchCatmull(vec2(tc12.x, tc3.y));

  float cw0 = w12.x * w0.y;
  float cw1 = w0.x  * w12.y;
  float cw2 = w12.x * w12.y;
  float cw3 = w3.x  * w12.y;
  float cw4 = w12.x * w3.y;
  vec3 res = (s0 * cw0 + s1 * cw1 + s2 * cw2 + s3 * cw3 + s4 * cw4) / (cw0 + cw1 + cw2 + cw3 + cw4);
  // Inner 2x2 source-texel anti-ringing + 5-tap cross-span noise gate:
  // keeps flat compressed sky/wall noise identical to bilinear while letting Keys bicubic
  // recover full texture detail on mid-contrast edges and tapering cleanly on extreme cliffs.
  vec2 c0Uv = (tc) * invSrc;
  vec2 c1Uv = (tc + vec2(1.0, 0.0)) * invSrc;
  vec2 c2Uv = (tc + vec2(0.0, 1.0)) * invSrc;
  vec2 c3Uv = (tc + vec2(1.0, 1.0)) * invSrc;
  vec3 q0 = fetchCatmull(c0Uv);
  vec3 q1 = fetchCatmull(c1Uv);
  vec3 q2 = fetchCatmull(c2Uv);
  vec3 q3 = fetchCatmull(c3Uv);
  vec3 bilin = mix(mix(q0, q1, f.x), mix(q2, q3, f.x), f.y);
  vec3 min4 = min(min(q0, q1), min(q2, q3));
  vec3 max4 = max(max(q0, q1), max(q2, q3));
  vec3 clampedCat = clamp(res, min4, max4);
  vec3 span4 = max4 - min4;
  vec3 spanCross =
    max(s0, max(max(s1, s2), max(s3, s4))) -
    min(s0, min(min(s1, s2), min(s3, s4)));
  vec3 noiseGate = smoothstep(
    vec3(${SR_GL.pass1NoiseSpanLo.toFixed(3)}),
    vec3(${SR_GL.pass1NoiseSpanHi.toFixed(3)}),
    spanCross
  );
  vec3 devFrac = mix(
    vec3(${SR_GL.pass1NoiseDevMin.toFixed(2)}),
    vec3(${SR_GL.pass1MidDevMax.toFixed(2)}),
    noiseGate
  );
  vec3 maxDev = span4 * devFrac;
  vec3 deringed = bilin + clamp(clampedCat - bilin, -maxDev, maxDev);
  outColor = vec4(clamp(deringed, 0.0, 1.0), 1.0);
}
`;
export const SPATIAL_EASU_FRAG_SOURCE = EASU_UPSCALER_FRAG;

// Pass A: RGB-Guided Joint Bilateral Upsampling (JBU) + Background Envelope Extraction.
// Uses full-resolution video RGB edges (uColorTex) to snap low-resolution ViT depth edges
// onto exact hair, cheek, ear, and shoulder contours, eliminating background halo bleeding:
// - .r = guidedDepth (13-tap spatial + RGB color-edge + depth-range guided depth)
// - .g = depthCliff (local maximum depth discontinuity across silhouette edges)
// - .b = bgDepth (smooth background surface depth behind foreground overhangs)
// - .a = fgMask (smoothstep foreground overhang mask marking disocclusion zones)
const JBU_GUIDED_DEPTH_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform sampler2D uPrevDepthTex;
uniform sampler2D uFlowTex;
uniform float uHasFlow;
uniform vec2 uMaxFlowUv;
uniform float uDepthLerp;
uniform vec2 uDepthTexel;
uniform vec4 uCropRect;
uniform float uColorMipLod;
uniform float uJbuFastMode;
out vec4 outColor;

float sampleRawDepth(vec2 uv, vec2 flow) {
  vec2 advUv = clamp(uv - flow, 0.0, 1.0);
  float cur = texture(uDepthTex, advUv).r;
  if (uDepthLerp >= 0.999) {
    return cur;
  }
  // Sample uPrevDepthTex un-advected: flow maps live RGB -> uDepthTex's reference frame,
  // NOT uPrevDepthTex, and active motion or sharp silhouette steps snap straight to cur.
  float prev = texture(uPrevDepthTex, uv).r;
  float jumpSnap = smoothstep(
    ${VIDEO_TRANSITION_CONFIG.crossfadeJumpSnapLo.toFixed(2)},
    ${VIDEO_TRANSITION_CONFIG.crossfadeJumpSnapHi.toFixed(2)},
    abs(cur - prev)
  );
  float flowSnap = smoothstep(
    ${VIDEO_TRANSITION_CONFIG.crossfadeFlowSnapLo.toFixed(4)},
    ${VIDEO_TRANSITION_CONFIG.crossfadeFlowSnapHi.toFixed(3)},
    length(flow)
  );
  float effLerp = mix(uDepthLerp, 1.0, max(jumpSnap, flowSnap));
  return mix(prev, cur, effLerp);
}

vec2 toColorUv(vec2 uv) {
  return uCropRect.xy + uv * uCropRect.zw;
}

void main() {
  vec2 uv = clamp(vUv, 0.0, 1.0);
  // 5-tap neighbor-supported consensus flow on ALL tiers: requires real neighbor support
  // AND directional agreement so isolated rogue blocks or chaotic cuts never tear depth.
  vec2 flow = vec2(0.0);
  if (uHasFlow > 0.5) {
    vec3 fC = texture(uFlowTex, uv).rgb;
    vec2 fs = uMaxFlowUv * ${OPTICAL_FLOW_CONSTANTS.consensusStepScale.toFixed(2)};
    vec3 fL = texture(uFlowTex, clamp(uv - vec2(fs.x, 0.0), 0.0, 1.0)).rgb;
    vec3 fR = texture(uFlowTex, clamp(uv + vec2(fs.x, 0.0), 0.0, 1.0)).rgb;
    vec3 fU = texture(uFlowTex, clamp(uv - vec2(0.0, fs.y), 0.0, 1.0)).rgb;
    vec3 fD = texture(uFlowTex, clamp(uv + vec2(0.0, fs.y), 0.0, 1.0)).rgb;
    float nbrSum = fL.b + fR.b + fU.b + fD.b;
    float cw = ${OPTICAL_FLOW_CONSTANTS.consensusCenterWeight.toFixed(1)};
    float wSum = fC.b * cw + nbrSum;
    if (wSum > ${OPTICAL_FLOW_CONSTANTS.consensusTotalWMin.toFixed(2)} &&
        nbrSum > ${OPTICAL_FLOW_CONSTANTS.consensusNbrWMin.toFixed(2)}) {
      vec2 avgEnc = (fC.rg * fC.b * cw + fL.rg * fL.b + fR.rg * fR.b + fU.rg * fU.b + fD.rg * fD.b) / wSum;
      float totalGate = smoothstep(
        ${OPTICAL_FLOW_CONSTANTS.consensusTotalWMin.toFixed(2)},
        ${OPTICAL_FLOW_CONSTANTS.consensusTotalWMax.toFixed(2)},
        wSum
      );
      float nbrGate = smoothstep(
        ${OPTICAL_FLOW_CONSTANTS.consensusNbrWMin.toFixed(2)},
        ${OPTICAL_FLOW_CONSTANTS.consensusNbrWMax.toFixed(2)},
        nbrSum
      );
      float agreeGate = smoothstep(
        ${OPTICAL_FLOW_CONSTANTS.consensusDisagreeHi.toFixed(2)},
        ${OPTICAL_FLOW_CONSTANTS.consensusDisagreeLo.toFixed(2)},
        length(fC.rg - avgEnc)
      );
      flow = (avgEnc - 0.5) * 2.0 * uMaxFlowUv * (totalGate * nbrGate * agreeGate);
    }
  }
  float dC = sampleRawDepth(uv, flow);
  // Sample RGB guide at uColorMipLod (1.10 when mipmapped, 0.0 when WebXR skips mips
  // on <=1080p video) so JBU never reads stale mip levels from earlier frames.
  vec3 cC = textureLod(uColorTex, toColorUv(uv), uColorMipLod).rgb;

  // Fast 8-tap RGB-guided joint bilateral filter (4 cardinal r1 + 4 diagonal r2):
  // covers full r1..2.0*r1 reach for maxOuterNbr bokeh masking while cutting 8 fetches/px
  // (~4.7M fetches/frame saved at 1024x576 RGBA16F for rock-solid 90Hz WebXR).
  vec2 r1 = uDepthTexel * 0.90;
  vec2 r2 = uDepthTexel * 1.35;
  vec2 offsets[8] = vec2[8](
    vec2(-r1.x, 0.0), vec2(r1.x, 0.0), vec2(0.0, -r1.y), vec2(0.0, r1.y),
    vec2(-r2.x, -r2.y), vec2(r2.x, -r2.y), vec2(-r2.x, r2.y), vec2(r2.x, r2.y)
  );
  float sWeights[8] = float[8](
    1.0, 1.0, 1.0, 1.0,
    0.65, 0.65, 0.65, 0.65
  );

  float sumD = dC * 1.15;
  float sumW = 1.15;
  float fgSmoothSum = dC;
  float fgSmoothW = 1.0;
  float minNbr = dC;
  float maxOuterNbr = dC;
  float maxDiff = 0.0;

  int jbuTapCount = (uJbuFastMode > 0.5) ? 4 : 8;
  for (int i = 0; i < 8; i++) {
    if (i >= jbuTapCount) {
      break;
    }
    vec2 nuv = clamp(uv + offsets[i], 0.0, 1.0);
    float dn = sampleRawDepth(nuv, flow);
    vec3 cn = textureLod(uColorTex, toColorUv(nuv), uColorMipLod).rgb;
    vec3 dc = cn - cC;
    float dAbs = abs(dn - dC);
    // Balanced color sigma snaps guided depth crisply onto hair/coat/sleeve RGB edges while
    // blocking dark-on-dark / light-on-light depth bleed across steep silhouette cliffs.
    float wC = exp(-dot(dc, dc) * 20.0);
    float sameColorFloor = mix(0.06, 0.55, smoothstep(0.70, 0.93, wC)) *
                           smoothstep(0.28, 0.14, dAbs);
    float wD = mix(sameColorFloor, 1.0, exp(-dAbs * 14.0));
    float w = sWeights[i] * wC * wD;
    sumD += dn * w;
    sumW += w;
    // Depth-coherent local neighborhood mean (zero extra fetches) for Didyk perceptual JND boost.
    float wCoh = sWeights[i] * exp(-dAbs * 28.0);
    fgSmoothSum += dn * wCoh;
    fgSmoothW += wCoh;
    minNbr = min(minNbr, dn);
    maxOuterNbr = max(maxOuterNbr, dn);
    maxDiff = max(maxDiff, dAbs);
  }
  // Always run horizontal outer depth guard taps so fast-mode stereo silhouettes mask dark bokeh fringes.
  vec2 r3 = uDepthTexel * 1.75;
  maxOuterNbr = max(maxOuterNbr, sampleRawDepth(clamp(uv - vec2(r3.x, 0.0), 0.0, 1.0), flow));
  maxOuterNbr = max(maxOuterNbr, sampleRawDepth(clamp(uv + vec2(r3.x, 0.0), 0.0, 1.0), flow));
  if (uJbuFastMode <= 0.5) {
    maxOuterNbr = max(maxOuterNbr, sampleRawDepth(clamp(uv - vec2(0.0, r3.y), 0.0, 1.0), flow));
    maxOuterNbr = max(maxOuterNbr, sampleRawDepth(clamp(uv + vec2(0.0, r3.y), 0.0, 1.0), flow));
  }

  float guidedDepth = sumD / max(sumW, 1e-4);
  // Cliff-safe perceptual local disparity contrast (Didyk SIGGRAPH 2011): enhances local 3D
  // roundness on faces, noses, shoulders & hands with zero planar distortion or silhouette halo.
  float localFgMean = fgSmoothSum / max(fgSmoothW, 1e-4);
  float localDetail = guidedDepth - localFgMean;
  float shrunkDetail = sign(localDetail) * max(
    0.0,
    abs(localDetail) - ${JBU_GUIDED_CONSTANTS.detailNoiseTau.toFixed(3)}
  );
  float cliffSafe = smoothstep(
    ${JBU_GUIDED_CONSTANTS.cliffSafeLo.toFixed(2)},
    ${JBU_GUIDED_CONSTANTS.cliffSafeHi.toFixed(2)},
    maxDiff
  );
  float fgGate = smoothstep(
    ${JBU_GUIDED_CONSTANTS.fgGateLo.toFixed(2)},
    ${JBU_GUIDED_CONSTANTS.fgGateHi.toFixed(2)},
    guidedDepth
  );
  guidedDepth = clamp(
    guidedDepth +
      clamp(
        shrunkDetail * ${JBU_GUIDED_CONSTANTS.detailGain.toFixed(2)},
        ${JBU_GUIDED_CONSTANTS.detailMin.toFixed(3)},
        ${JBU_GUIDED_CONSTANTS.detailMax.toFixed(3)}
      ) *
        cliffSafe *
        fgGate,
    0.0,
    1.0
  );

  // Focused 2-ring horizontal-biased background envelope (12 taps vs 22 = ~6M fewer fetches/frame!):
  // anchors Layer 0 cleanly at true background depth across stereo IPD & +/-0.42m VR head
  // orbit (up to 8.8% horizontal screen width) without wasting taps on vertical directions.
  float minNear = minNbr;
  vec2 rBg1 = vec2(max(uDepthTexel.x * 5.0, 0.024), max(uDepthTexel.y * 3.4, 0.020));
  vec2 rBg2 = vec2(0.088, 0.038);
  vec2 bgDirs[6] = vec2[6](
    vec2(-1.0, 0.0), vec2(1.0, 0.0),
    vec2(-0.75, -0.55), vec2(0.75, -0.55),
    vec2(-0.75, 0.55), vec2(0.75, 0.55)
  );
  float minWide = minNear;
  int bgTapCount = (uJbuFastMode > 0.5) ? 4 : 6;
  for (int i = 0; i < 6; i++) {
    if (i >= bgTapCount) {
      break;
    }
    minNear = min(minNear, sampleRawDepth(clamp(uv + bgDirs[i] * rBg1, 0.0, 1.0), flow));
    minWide = min(minWide, sampleRawDepth(clamp(uv + bgDirs[i] * rBg2, 0.0, 1.0), flow));
  }
  minWide = min(minWide, minNear);

  float nearOverhang = max(0.0, guidedDepth - minNear);
  float wideOverhang = max(0.0, guidedDepth - minWide);
  float bgDepth = mix(guidedDepth, minNear, smoothstep(0.055, 0.14, nearOverhang));
  bgDepth = min(bgDepth, mix(bgDepth, minWide, smoothstep(0.14, 0.24, wideOverhang)));
  float effOverhang = max(0.0, guidedDepth - bgDepth);
  // Tight 1.9-texel bokeh-rim guard (r1 + r2, zero outer r3 over-dilation) erases floating
  // dark hair/coat bokeh arcs on Layer 0 without creating a halo cap around subjects.
  float outerRimHalo = smoothstep(0.10, 0.24, maxOuterNbr - guidedDepth);
  float fgMask = max(
    max(smoothstep(0.020, 0.090, nearOverhang), smoothstep(0.12, 0.24, effOverhang)),
    outerRimHalo * 0.96
  );
  outColor = vec4(guidedDepth, clamp(maxDiff, 0.0, 1.0), bgDepth, fgMask);
}
`;
export const SPATIAL_JBU_GUIDED_FRAG_SOURCE = JBU_GUIDED_DEPTH_FRAG;

// Pass B1 & B2: 2-Step Premultiplied First-Hit Ray-March + 9-Tap Smooth Diffusion.
// Pass 0 marches 5 rays up to 18 texels at 512x288 (early-exiting on first clean background hit
// with explicit textureLod(..., 0.0) for <2ms compile & 3x faster execution) and writes
// premultiplied alpha so GPU bilinear filtering NEVER bleeds unfilled foreground color across the
// Pass-0 frontier. Pass 1 un-premultiplies for silky 9-tap diffusion and extends deep fills to
// 48 texels (~9.4% screen width / ~84px) for seamless 25-degree 6DoF orbit disocclusions.
const BI_GL = BG_INPAINT_CONSTANTS;
const BG_INPAINT_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uSrcTex;
uniform sampler2D uGuidedDepthTex;
uniform vec2 uTexel;
uniform vec4 uCropRect;
uniform float uPassIndex;
out vec4 outColor;

vec4 sampleSrcLod(vec2 uv) {
  if (uPassIndex < 0.5 || uPassIndex > 1.5) {
    vec2 cuv = uCropRect.xy + uv * uCropRect.zw;
    float fgMask = textureLod(uGuidedDepthTex, uv, 0.0).a;
    return vec4(textureLod(uSrcTex, cuv, 0.0).rgb, 1.0 - fgMask);
  }
  return textureLod(uSrcTex, uv, 0.0);
}

float evalBgValid(vec4 gn, float selfDepth, float bgDepth, bool isOverhangFg) {
  float bgPure = smoothstep(0.08, 0.0, gn.a);
  float cleanMid = isOverhangFg
    ? smoothstep(
        ${BI_GL.midDonorMaxCliff.toFixed(2)},
        ${BI_GL.midDonorCleanCliff.toFixed(2)},
        gn.g
      ) *
      smoothstep(
        ${BI_GL.midDonorBehindMin.toFixed(2)},
        ${BI_GL.midDonorBehindMax.toFixed(2)},
        selfDepth - gn.r
      ) *
      smoothstep(
        ${BI_GL.midDonorBgDiffMax.toFixed(2)},
        ${BI_GL.midDonorBgDiffMin.toFixed(2)},
        gn.r - bgDepth
      ) *
      smoothstep(
        ${BI_GL.midDonorSelfOverhangMin.toFixed(2)},
        ${BI_GL.midDonorSelfOverhangMax.toFixed(2)},
        gn.r - gn.b
      )
    : 0.0;
  float behindFg = isOverhangFg
    ? smoothstep(${BI_GL.behindFgMin.toFixed(2)}, ${BI_GL.behindFgMax.toFixed(2)}, selfDepth - gn.r)
    : smoothstep(0.08, -0.02, gn.r - selfDepth);
  return max(bgPure, cleanMid) * behindFg;
}

void main() {
  vec2 uv = clamp(vUv, 0.0, 1.0);
  vec4 g = textureLod(uGuidedDepthTex, uv, 0.0);
  vec4 base = sampleSrcLod(uv);

  // Fast path: non-overhang pixels keep exact native crisp color with confidence = 1.0.
  if (g.a < 0.01) {
    outColor = vec4(base.rgb, 1.0);
    return;
  }

  vec2 dirs[5];
  dirs[0] = vec2(-1.0, 0.0);
  dirs[1] = vec2(1.0, 0.0);
  dirs[2] = vec2(-0.92, -0.38);
  dirs[3] = vec2(0.92, -0.38);
  dirs[4] = vec2(0.0, -0.85);

  // Single-pass combined directional fill (uPassIndex > 1.5) for low-end mobile GPUs.
  if (uPassIndex > 1.5) {
    float selfDepth = g.r;
    float bgDepth = g.b;
    bool isOverhangFg = (selfDepth - bgDepth) > 0.08;
    vec3 colSum = vec3(0.0);
    float wSum = 0.0;
    for (int i = 0; i < 4; i++) {
      vec2 dir = dirs[i];
      float horizBias = (i < 2) ? 1.50 : 0.85;
      float hitRad = -1.0;
      float hitDepth = bgDepth;
      float hitValid = 0.0;
      for (int s = 0; s < 4; s++) {
        float fs = float(s);
        float rad = 2.0 + fs * (3.5 + fs * 1.25);
        vec4 gn = textureLod(uGuidedDepthTex, clamp(uv + dir * rad * uTexel, 0.0, 1.0), 0.0);
        float valid = evalBgValid(gn, selfDepth, bgDepth, isOverhangFg);
        if (valid > 0.15) {
          hitRad = rad;
          hitDepth = gn.r;
          hitValid = valid;
          break;
        }
      }
      if (hitRad > 0.0) {
        float clearRad = hitRad + 1.0;
        vec4 gClr = textureLod(uGuidedDepthTex, clamp(uv + dir * clearRad * uTexel, 0.0, 1.0), 0.0);
        float pickRad = (evalBgValid(gClr, selfDepth, bgDepth, isOverhangFg) > 0.5) ? clearRad : hitRad;
        vec3 hitCol = sampleSrcLod(clamp(uv + dir * pickRad * uTexel, 0.0, 1.0)).rgb;
        float softBgPref = exp(-max(0.0, hitDepth - bgDepth) * ${BI_GL.softBgDepthFalloff.toFixed(1)});
        float w = hitValid * softBgPref * horizBias / (0.6 + hitRad * hitRad * 0.08);
        colSum += hitCol * w;
        wSum += w;
      }
    }
    vec3 filled = (wSum > 1e-6) ? (colSum / wSum) : base.rgb;
    float fillWeight = smoothstep(0.0, ${BI_GL.fillWeightMax.toFixed(4)}, wSum);
    outColor = vec4(mix(base.rgb, filled, fillWeight), 1.0);
    return;
  }

  // Pass 0: First-hit boundary-seeking ray march with premultiplied-alpha output.
  if (uPassIndex < 0.5) {
    float selfDepth = g.r;
    float bgDepth = g.b;
    bool isOverhangFg = (selfDepth - bgDepth) > 0.08;
    vec3 colSum = vec3(0.0);
    float wSum = 0.0;
    for (int i = 0; i < 5; i++) {
      vec2 dir = dirs[i];
      float horizBias = (i < 2) ? 1.50 : ((i < 4) ? 0.85 : 0.35);
      float hitRad = -1.0;
      float prevHitRad = 0.0;
      float hitDepth = bgDepth;
      float hitValid = 0.0;
      float prevRad = 0.0;
      for (int s = 0; s < 5; s++) {
        float fs = float(s);
        float rad = 2.0 + fs * (2.0 + fs * ${BI_GL.pass0StepScale.toFixed(2)});
        vec4 gn = textureLod(uGuidedDepthTex, clamp(uv + dir * rad * uTexel, 0.0, 1.0), 0.0);
        float valid = evalBgValid(gn, selfDepth, bgDepth, isOverhangFg);
        if (valid > 0.15) {
          hitRad = rad;
          prevHitRad = prevRad;
          hitDepth = gn.r;
          hitValid = valid;
          break;
        }
        prevRad = rad;
      }
      if (hitRad > 0.0) {
        if (prevHitRad > 0.0) {
          float midRad = 0.5 * (prevHitRad + hitRad);
          vec4 gMid = textureLod(uGuidedDepthTex, clamp(uv + dir * midRad * uTexel, 0.0, 1.0), 0.0);
          if (evalBgValid(gMid, selfDepth, bgDepth, isOverhangFg) > 0.15) {
            hitRad = midRad;
            hitDepth = gMid.r;
          }
        }
        float clearRad = hitRad + 1.0;
        vec4 gClr = textureLod(uGuidedDepthTex, clamp(uv + dir * clearRad * uTexel, 0.0, 1.0), 0.0);
        float pickRad = (evalBgValid(gClr, selfDepth, bgDepth, isOverhangFg) > 0.5) ? clearRad : hitRad;
        vec3 hitCol = sampleSrcLod(clamp(uv + dir * pickRad * uTexel, 0.0, 1.0)).rgb;
        float softBgPref = exp(-max(0.0, hitDepth - bgDepth) * ${BI_GL.softBgDepthFalloff.toFixed(1)});
        float w = hitValid * softBgPref * horizBias / (0.6 + hitRad * hitRad * 0.14);
        colSum += hitCol * w;
        wSum += w;
      }
    }
    float passConf = smoothstep(0.0, ${BI_GL.passConfMax.toFixed(4)}, wSum);
    vec3 filled = (wSum > 1e-6) ? (colSum / wSum) : vec3(0.0);
    // Premultiplied output ensures linear filtering NEVER bleeds unfilled foreground RGB!
    outColor = vec4(filled * passConf, passConf);
    return;
  }

  vec3 baseRgb = (base.a > 1e-4) ? (base.rgb / base.a) : vec3(0.0);

  // Pass 1a: Already-filled Pass-0 overhang pixels get fast un-premultiplied 9-tap diffusion.
  if (base.a >= ${BI_GL.pass1DiffMinAlpha.toFixed(2)}) {
    vec3 colSum = vec3(0.0);
    float wSum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        vec2 off = vec2(float(dx), float(dy)) * 2.0;
        float gw = (dx == 0 && dy == 0) ? 1.0 : ((dx == 0 || dy == 0) ? 0.72 : 0.50);
        vec4 sn = textureLod(uSrcTex, clamp(uv + off * uTexel, 0.0, 1.0), 0.0);
        if (sn.a > 0.15) {
          float w = gw * sn.a;
          colSum += (sn.rgb / sn.a) * w;
          wSum += w;
        }
      }
    }
    vec3 diffused = (wSum > 1e-6) ? (colSum / wSum) : baseRgb;
    float blend = smoothstep(0.01, 0.18, g.a);
    outColor = vec4(mix(baseRgb, diffused, blend), 1.0);
    return;
  }

  // Pass 1b: Deep interior propagation (up to 48 texels / ~9.4% screen width) using
  // un-premultiplied Pass-0 donors for zero dark-hair bleed across wide 6DoF orbits.
  vec3 colSum = vec3(0.0);
  float wSum = 0.0;
  for (int i = 0; i < 5; i++) {
    vec2 dir = dirs[i];
    float horizBias = (i < 2) ? 1.50 : ((i < 4) ? 0.85 : 0.35);
    for (int s = 0; s < 5; s++) {
      float fs = float(s);
      float rad = 3.0 + fs * (3.75 + fs * ${BI_GL.pass1StepScale.toFixed(2)});
      vec4 sn = textureLod(uSrcTex, clamp(uv + dir * rad * uTexel, 0.0, 1.0), 0.0);
      if (sn.a > 0.35) {
        float w = sn.a * horizBias / (0.6 + rad * rad * 0.05);
        colSum += (sn.rgb / sn.a) * w;
        wSum += w;
        break;
      }
    }
  }
  vec3 filled = (wSum > 1e-6) ? (colSum / wSum) : baseRgb;
  float fillWeight = smoothstep(0.0, ${BI_GL.fillWeightMax.toFixed(4)}, wSum);
  float passConf = smoothstep(0.0, ${BI_GL.passConfMax.toFixed(4)}, wSum);
  outColor = vec4(mix(baseRgb, filled, fillWeight), max(base.a, passConf));
}
`;
export const SPATIAL_BG_INPAINT_FRAG_SOURCE = BG_INPAINT_FRAG;

const P_GL = SPATIAL_PROJECTION_CONSTANTS;
const S_GL = SILHOUETTE_FRAG_CONSTANTS;
const L_GL = LAYER1_VERTEX_GUARD_CONSTANTS;
const SCREEN_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aUv;

uniform sampler2D uGuidedDepthTex;
uniform float uLayerMode;
uniform vec2 uGridStep;
uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
uniform vec2 uScreenSize;
uniform vec4 uCropRect;
uniform float uScreenZ;
uniform float uDepthScale;
uniform float uConvergence;
uniform float uCurvature;
uniform float uPopOutScale;
uniform float uEdgeFeather;
uniform float uDepthBlend;
uniform float uDepthContrast;

out vec2 vTexUv;
out vec2 vClampedUv;
out vec2 vMeshUv;
out float vVertexDepth;
out float vDepthGrad;
out float vIsRealFg;
out float vCliffLift;

void main() {
  vec4 gInfo = texture(uGuidedDepthTex, aUv);
  // Layer 0 (Background): smooth background envelope behind overhangs (gInfo.b).
  // Layer 1 (Foreground): cliff-dilated foreground support plateau!
  // Lifting background & rim vertices within 1 mesh quad of a steep foreground overhang up
  // to the adjacent foreground plateau keeps triangles straddling a person's outline flat at
  // foreground depth. Exact vertex-topology flags (vIsRealFg / vCliffLift) let SCREEN_FRAG
  // discard 100% of stretched outer cliff triangles with ZERO dFdx/dFdy noise or interior tears.
  float rawDepth = gInfo.b;
  float outIsRealFg = 0.0;
  float outCliffLift = 0.0;
  if (uLayerMode > 0.5) {
    rawDepth = gInfo.r;
    // Exact 1-ring topological cliff partition with wide-subject rBg3 boundary protection:
    // - On background/interior vertices (fgDepthDelta < 0.08), a neighbor gN is accepted ONLY
    //   when gInfo sits in the lower half of gN's cliff ((gInfo.r - gN.b) < (gN.r - gInfo.r)),
    //   which mathematically eliminates interior body/face tears at the 8.8% rBg3 envelope edge
    //   inside wide close-up subjects while still lifting 100% of Ring-1 background vertices.
    // - Real foreground plateau vertices (Class P: fgDepthDelta >= 0.08 && fgDepthDelta >= cliffDrop)
    //   are buffered by a lifted Class-S support ring so Ring 1 -> Ring 2 outer cliffs discard 100%.
    float fgDepthDelta = gInfo.r - gInfo.b;
    bool isBgSide = fgDepthDelta < 0.08;
    vec2 gs = uGridStep;
    float maxNbrR = gInfo.r;
    float minNbrR = gInfo.r;
    vec4 nbrs[8] = vec4[8](
      texture(uGuidedDepthTex, clamp(aUv - vec2(gs.x, 0.0), 0.0, 1.0)),
      texture(uGuidedDepthTex, clamp(aUv + vec2(gs.x, 0.0), 0.0, 1.0)),
      texture(uGuidedDepthTex, clamp(aUv - vec2(0.0, gs.y), 0.0, 1.0)),
      texture(uGuidedDepthTex, clamp(aUv + vec2(0.0, gs.y), 0.0, 1.0)),
      texture(uGuidedDepthTex, clamp(aUv + vec2(-gs.x, -gs.y), 0.0, 1.0)),
      texture(uGuidedDepthTex, clamp(aUv + vec2( gs.x, -gs.y), 0.0, 1.0)),
      texture(uGuidedDepthTex, clamp(aUv + vec2(-gs.x,  gs.y), 0.0, 1.0)),
      texture(uGuidedDepthTex, clamp(aUv + vec2( gs.x,  gs.y), 0.0, 1.0))
    );
    for (int i = 0; i < 8; i++) {
      vec4 gN = nbrs[i];
      minNbrR = min(minNbrR, gN.r);
      if (gN.r - gN.b > 0.10) {
        float dropN = gN.r - gInfo.r;
        if (
          !isBgSide ||
          dropN >= ${S_GL.vertexBgLiftCliffMin.toFixed(2)} ||
          (gInfo.r - gN.b) < dropN * 2.0
        ) {
          maxNbrR = max(maxNbrR, gN.r);
        }
      }
    }
    float cliffDrop = max(0.0, maxNbrR - gInfo.r);
    float cliffLift = smoothstep(0.08, 0.18, cliffDrop);
    // Reject mid-depth background vertices right beside a steep foreground cliff
    // so foreground-over-midground silhouettes lift cleanly onto a flat support plateau.
    bool isRealFg =
      (!isBgSide) && (fgDepthDelta >= cliffDrop) && (cliffDrop < ${S_GL.vertexCliffMaxRealFg.toFixed(2)});
    // Smoothly align silhouette-border foreground rim vertices (localSpan > vertexRimSpanMin)
    // onto the coplanar foreground plateau to eliminate mesh-row sawtooth teeth on curved
    // coat/sleeve rims while keeping smooth interior face/shoulder slopes 100% undistorted.
    float rimAlign = (isRealFg && (maxNbrR - minNbrR) > ${S_GL.vertexRimSpanMin.toFixed(2)})
      ? smoothstep(${L_GL.rimAlignDropMin.toFixed(2)}, ${L_GL.rimAlignDropMax.toFixed(2)}, cliffDrop)
      : 0.0;
    float effectiveLift = isRealFg ? 0.0 : cliffLift;
    rawDepth = mix(gInfo.r, maxNbrR, max(effectiveLift, rimAlign));
    outIsRealFg = isRealFg ? 1.0 : 0.0;
    outCliffLift = effectiveLift;
  }

  // 1. Strictly monotonic cubic S-curve contrast around midpoint 0.5:
  //    g(t) = c*t - 4*(c-1)*t^3 maps [0,1]->[0,1] with strictly positive slope
  //    g'(t) >= 3 - 2*c > 0 for c <= 1.40 so foreground faces/noses NEVER clip flat.
  float contrast = clamp(uDepthContrast, 1.0, ${P_GL.maxDepthContrast.toFixed(2)});
  float dCent = rawDepth - 0.5;
  float shapedDepth = clamp(
    0.5 + dCent * (contrast - (contrast - 1.0) * 4.0 * dCent * dCent),
    0.0,
    1.0
  );

  // 2. Reference screen geometry with parabolic horizontal cinema wrap and eye-level drop.
  float centeredX = aUv.x - 0.5;
  float centeredY = 0.5 - aUv.y;
  float curveZ = uCurvature * (centeredX * centeredX) * ${P_GL.curveMaxBendMeters.toFixed(2)};
  float screenX = centeredX * uScreenSize.x;
  float screenY = centeredY * uScreenSize.y - ${P_GL.eyeDropMeters.toFixed(2)};
  float screenZ = uScreenZ + curveZ;

  // 3. Stereo-window perimeter cushion (enabled in VR Comfort mode only):
  //    Guarded on uEdgeFeather > edgeFeatherGuard so GLSL ES 3.00 avoids smoothstep(0,0,x) UB.
  float edgePop = 1.0;
  float edgeBg = 1.0;
  if (uEdgeFeather > ${P_GL.edgeFeatherGuard.toFixed(3)}) {
    float fxPop = smoothstep(0.0, uEdgeFeather, aUv.x) *
                  smoothstep(0.0, uEdgeFeather, 1.0 - aUv.x);
    float fyPop = smoothstep(0.0, uEdgeFeather, aUv.y) *
                  smoothstep(0.0, uEdgeFeather, 1.0 - aUv.y);
    edgePop = fxPop * fyPop;
    float bgFeather = max(${P_GL.bgFeatherMin.toFixed(3)}, uEdgeFeather * ${P_GL.bgFeatherScale.toFixed(2)});
    edgeBg = smoothstep(0.0, bgFeather, aUv.x) *
             smoothstep(0.0, bgFeather, 1.0 - aUv.x) *
             smoothstep(0.0, bgFeather, aUv.y) *
             smoothstep(0.0, bgFeather, 1.0 - aUv.y);
  }

  // 4. Diopter-bounded C1-continuous projective-linear inverse-depth displacement.
  float absScreenZ = max(0.5, -screenZ);
  float baseInvZ = 1.0 / absScreenZ;
  float depthRatio = max(0.0, uDepthScale / absScreenZ);
  float dSigned = shapedDepth - uConvergence;
  float isComfort = 1.0 - step(0.8, uPopOutScale);

  float deltaInvZ = 0.0;
  if (dSigned >= 0.0) {
    float maxPopD = mix(
      ${P_GL.maxPopDiopters.toFixed(2)},
      ${P_GL.comfortMaxPopDiopters.toFixed(2)},
      isComfort
    );
    float rawPopD = dSigned * depthRatio * ${P_GL.linearGain.toFixed(2)} * uPopOutScale;
    deltaInvZ = maxPopD * tanh(rawPopD / maxPopD) * edgePop * uDepthBlend;
  } else {
    float maxRecessD = min(
      baseInvZ * ${P_GL.maxRecessInvZFrac.toFixed(2)},
      mix(${P_GL.maxRecessDiopters.toFixed(3)}, ${P_GL.comfortMaxRecessDiopters.toFixed(3)}, isComfort)
    );
    float bgGain = mix(${P_GL.linearGain.toFixed(2)}, ${P_GL.comfortBgGain.toFixed(2)}, isComfort);
    float rawRecessD = -dSigned * depthRatio * bgGain;
    deltaInvZ = -maxRecessD * tanh(rawRecessD / maxRecessD) * edgeBg * uDepthBlend;
  }

  // 5. Rigid world-anchored pure perspective ray unprojection:
  //    Locks displaced 3D geometry onto anchor-space perspective rays so monocular shapes
  //    have zero shear/radial distortion while preserving genuine 6DoF head parallax.
  float targetInvZ = clamp(
    baseInvZ + deltaInvZ,
    baseInvZ * ${P_GL.minInvZFrac.toFixed(2)},
    1.0 / ${P_GL.minDepthMeters.toFixed(2)}
  );
  float zNew = -1.0 / targetInvZ;
  float rayScale = zNew / screenZ;
  vec3 localPos = vec3(screenX, screenY, screenZ) * rayScale;

  vTexUv = uCropRect.xy + aUv * uCropRect.zw;
  vClampedUv = aUv;
  vMeshUv = aUv;
  vVertexDepth = rawDepth;
  vDepthGrad = gInfo.g;
  vIsRealFg = outIsRealFg;
  vCliffLift = outCliffLift;
  gl_Position = uProj * uView * uModel * vec4(localPos, 1.0);
}
`;
export const SPATIAL_SCREEN_VERT_SOURCE = SCREEN_VERT;

const SCREEN_FRAG = `#version 300 es
precision highp float;

in vec2 vTexUv;
in vec2 vClampedUv;
in vec2 vMeshUv;
in float vVertexDepth;
in float vDepthGrad;
in float vIsRealFg;
in float vCliffLift;
uniform sampler2D uColorTex;
uniform sampler2D uGuidedDepthTex;
uniform sampler2D uBgInpaintTex;
uniform float uLayerMode;
uniform vec2 uColorTexel;
uniform float uSrSharpen;
uniform float uNoMipPrefilter;
uniform vec3 uBackdropColor;
uniform float uPortalFeather;
uniform float uArPassthrough;
uniform float uLayer0Fast;
uniform float uLowEndSr;
out vec4 outColor;

// ITU-R BT.601/709 perceptual luma weights for edge-gradient and RCAS contrast estimation.
float rgbLuma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

// Real-time live-video GPU super-resolution (edge-directed EASU-inspired reconstruction
// + AMD FSR 1.0 RCAS): on sub-native upscaled video, blends a subtle tangent-aligned
// edge reconstruction before applying 5-tap contrast-adaptive negative-lobe sharpening,
// clamped strictly to the local color envelope to guarantee zero white/black ringing.
vec3 sampleSuperResColor(vec2 uv, float sharpenScale, vec2 screenFootprint) {
  // Subtle mip bias on 1080p upscaled FBO (uSrSharpen > threshold) scaled by sharpenScale
  // keeps interior faces/text razor sharp while preventing undersampled 1px confetti on rims.
  float mipBias = (uSrSharpen > ${SR_GL.upscaleMipThreshold.toFixed(2)})
    ? (${SR_GL.mipBiasUpscaled.toFixed(2)} * sharpenScale)
    : 0.0;
  vec3 c = texture(uColorTex, uv, mipBias).rgb;
  float minRatio = max(
    screenFootprint.x / max(uColorTexel.x, 1e-6),
    screenFootprint.y / max(uColorTexel.y, 1e-6)
  );
  if (uNoMipPrefilter > 0.5 && minRatio > 1.12) {
    vec2 rgA = screenFootprint * vec2(0.32, 0.12);
    vec2 rgB = screenFootprint * vec2(-0.12, 0.32);
    vec3 boxAvg = 0.25 * (
      texture(uColorTex, uv + rgA).rgb +
      texture(uColorTex, uv - rgA).rgb +
      texture(uColorTex, uv + rgB).rgb +
      texture(uColorTex, uv - rgB).rgb
    );
    c = mix(c, boxAvg, smoothstep(1.12, 1.45, minRatio));
  }
  // Bypass SR fetch when sharpening is off, minified without mipmaps, or on silhouette rims.
  float mipAtten = (uNoMipPrefilter > 0.5) ? smoothstep(1.55, 1.08, minRatio) : 1.0;
  float effSharpen = uSrSharpen * sharpenScale * mipAtten;
  if (effSharpen <= 0.01) {
    return c;
  }
  // Match tap spacing to the larger of native texel size or active screen-space mip
  // footprint so 4K 360° panoramas & 4K videos receive crisp sharpening without sub-texel no-op.
  vec2 d = max(uColorTexel, screenFootprint);
  if (uLowEndSr > 1.5) {
    return (uNoMipPrefilter > 0.5 && minRatio > 1.12)
      ? c
      : texture(uColorTex, uv, ${SR_GL.lowEndDirectMipBias.toFixed(2)} * sharpenScale).rgb;
  }
  if (uLowEndSr > 0.5) {
    vec3 dA = texture(uColorTex, uv + d * ${SR_GL.fastSrStepScale.toFixed(2)}, mipBias).rgb;
    vec3 dB = texture(uColorTex, uv - d * ${SR_GL.fastSrStepScale.toFixed(2)}, mipBias).rgb;
    float fLC = rgbLuma(c);
    float fLA = rgbLuma(dA);
    float fLB = rgbLuma(dB);
    float fSpan = max(fLC, max(fLA, fLB)) - min(fLC, min(fLA, fLB));
    float fNoise = smoothstep(
      ${SR_GL.rcasNoiseSpanLo.toFixed(3)},
      ${SR_GL.rcasNoiseSpanHi.toFixed(3)},
      fSpan
    );
    float fastDepthBypass = smoothstep(
      ${SR_GL.rcasNoiseDepthBypassLo.toFixed(2)},
      ${SR_GL.rcasNoiseDepthBypassHi.toFixed(2)},
      vDepthGrad
    );
    float fastEdge = mix(
      ${SR_GL.fastSrEdgeAttenMin.toFixed(2)},
      1.0,
      smoothstep(${SR_GL.rcasEdgeGradHi.toFixed(2)}, ${SR_GL.rcasEdgeGradLo.toFixed(2)}, vDepthGrad)
    );
    float lobe = clamp(
      effSharpen * ${SR_GL.fastSrLobeScale.toFixed(2)},
      0.0,
      ${SR_GL.fastSrLobeMax.toFixed(2)}
    ) * fastEdge * max(fNoise, fastDepthBypass);
    vec3 sharp3 = c + (c - 0.5 * (dA + dB)) * lobe;
    return clamp(sharp3, min(c, min(dA, dB)), max(c, max(dA, dB)));
  }
  vec3 n = texture(uColorTex, uv + vec2(0.0, -d.y), mipBias).rgb;
  vec3 s = texture(uColorTex, uv + vec2(0.0,  d.y), mipBias).rgb;
  vec3 w = texture(uColorTex, uv + vec2(-d.x, 0.0), mipBias).rgb;
  vec3 e = texture(uColorTex, uv + vec2( d.x, 0.0), mipBias).rgb;

  float lN = rgbLuma(n);
  float lS = rgbLuma(s);
  float lW = rgbLuma(w);
  float lE = rgbLuma(e);

  vec3 cBase = c;
  // Edge-directed directional upsampling when source resolution is lower than display pixels:
  // reuses the 4-tap cross gradient (zero extra fetches on flat areas) and samples 2 tangent
  // taps only on strong edges to smooth diagonal contours (hair, rooflines, text).
  float upscaleFactor = smoothstep(
    ${SR_GL.tanUpscaleLo.toFixed(2)},
    ${SR_GL.tanUpscaleHi.toFixed(2)},
    screenFootprint.x / max(uColorTexel.x, 1e-6)
  );
  if (upscaleFactor > 0.05) {
    float gx = lE - lW;
    float gy = lS - lN;
    float edgeMag = length(vec2(gx, gy));
    if (edgeMag > ${SR_GL.tanEdgeFloor.toFixed(2)}) {
      vec2 tanDir = vec2(-gy, gx) / edgeMag;
      vec3 tA = texture(uColorTex, uv + tanDir * d * ${SR_GL.tanStepScale.toFixed(2)}).rgb;
      vec3 tB = texture(uColorTex, uv - tanDir * d * ${SR_GL.tanStepScale.toFixed(2)}).rgb;
      float dirBlend = ${SR_GL.tanDirBlend.toFixed(2)} * upscaleFactor
        * smoothstep(${SR_GL.tanEdgeFloor.toFixed(2)}, ${SR_GL.tanEdgeCeil.toFixed(2)}, edgeMag);
      cBase = mix(c, 0.5 * (tA + tB), dirBlend);
    }
  }

  float lC = rgbLuma(cBase);

  // AMD FSR 1.0 RCAS 5-tap cross filter:
  // - hitMin / hitMax compute maximum negative lobe before clipping [0, 1] luma.
  //   IMPORTANT: min(4.0 * minL - 4.0, -1e-4) keeps denominator strictly <= -1e-4 so
  //   bright white pixels (minL == 1.0) never divide 0/0 -> NaN sparkle flicker!
  // - Lobe cap (-0.22) keeps sharpening crisp without amplifying compression noise.
  // - edgeAtten keeps faces sharp while taming sharpening on extreme depth cliffs.
  float minL = min(lC, min(min(lN, lS), min(lW, lE)));
  float maxL = max(lC, max(max(lN, lS), max(lW, lE)));
  float noiseGate = smoothstep(
    ${SR_GL.rcasNoiseSpanLo.toFixed(3)},
    ${SR_GL.rcasNoiseSpanHi.toFixed(3)},
    maxL - minL
  );
  float depthBypass = smoothstep(
    ${SR_GL.rcasNoiseDepthBypassLo.toFixed(2)},
    ${SR_GL.rcasNoiseDepthBypassHi.toFixed(2)},
    vDepthGrad
  );
  float hitMin = minL / max(4.0 * maxL, 1e-4);
  float hitMax = (1.0 - maxL) / min(4.0 * minL - 4.0, -1e-4);
  float lobeBase = clamp(max(-hitMin, hitMax), ${SR_GL.rcasLobeMin.toFixed(2)}, 0.0);
  float edgeAtten = mix(
    ${SR_GL.rcasEdgeAttenMin.toFixed(2)},
    1.0,
    smoothstep(${SR_GL.rcasEdgeGradHi.toFixed(2)}, ${SR_GL.rcasEdgeGradLo.toFixed(2)}, vDepthGrad)
  );
  float rcasW = lobeBase * clamp(effSharpen * ${SR_GL.rcasStrengthGain.toFixed(2)}, 0.0, 1.0)
    * edgeAtten * max(noiseGate, depthBypass);
  vec3 sharpened = (cBase + (n + s + w + e) * rcasW) / (1.0 + 4.0 * rcasW);

  // Strict anti-ringing clamp to local 5-tap color envelope.
  vec3 minNbr = min(c, min(min(n, s), min(w, e)));
  vec3 maxNbr = max(c, max(max(n, s), max(w, e)));
  return clamp(sharpened, minNbr, maxNbr);
}

float evalFgMemberAlpha(vec2 subRB, float vertDepth, float cliff, float halfAa) {
  // Background drop gated by Layer 0's background envelope (subRB.y) rejects pure background
  // pixels behind lifted silhouette quads; deepDrop also cleanly cuts foreground-over-midground
  // cliffs (where subRB.x sits above a deeper far-wall envelope), and plungeReject stops
  // stretched cliff triangles from dragging foreground spikes back toward background.
  float dj = max(0.0, vertDepth - subRB.x);
  float midThresh = clamp(cliff * 0.35, 0.08, 0.26);
  float jr = smoothstep(max(0.02, midThresh - halfAa), midThresh + halfAa, dj);
  float aboveBg = max(0.0, subRB.x - subRB.y);
  float nearBg = 1.0 - smoothstep(${S_GL.nearBgMin.toFixed(2)}, ${S_GL.nearBgMax.toFixed(2)}, aboveBg);
  float deepDrop = smoothstep(${S_GL.deepDropMin.toFixed(2)}, ${S_GL.deepDropMax.toFixed(2)}, dj);
  float plunge = max(0.0, subRB.x - vertDepth);
  float cliffFg = smoothstep(${S_GL.cliffFgMin.toFixed(2)}, ${S_GL.cliffFgMax.toFixed(2)}, aboveBg);
  float plungeReject =
    smoothstep(${S_GL.plungeMin.toFixed(2)}, ${S_GL.plungeMax.toFixed(2)}, plunge) * cliffFg;
  return 1.0 - max(max(jr * nearBg, deepDrop), plungeReject);
}

void main() {
  // Soft Spatial Portal (~6.2% smooth organic feather, 8% in comfort mode):
  // Starting smoothstep at 0.0 dissolves the rectangular video border naturally into the
  // calm 360° ambient mood with zero inner crease line, while keeping ~88% crisp full video.
  vec2 q = abs(vMeshUv - 0.5) - (0.5 - vec2(uPortalFeather));
  float cornerDist = length(max(q, 0.0));
  float mask = 1.0 - smoothstep(0.0, uPortalFeather, cornerDist);
  // Alpha-feather cleanly into the surrounding 360° environment (discard < 1% alpha so empty
  // corners don't write depth) with zero dark TV-bezel panel border.
  if (mask < 0.01) {
    discard;
  }

  // Compute screen-space derivatives BEFORE dynamic branching (required by GLSL ES 3.00).
  vec2 texDx = dFdx(vTexUv);
  vec2 texDy = dFdy(vTexUv);
  vec2 screenFootprint = vec2(length(vec2(texDx.x, texDy.x)), length(vec2(texDx.y, texDy.y)));
  vec4 gPix = texture(uGuidedDepthTex, vClampedUv);

  if (uLayerMode < 0.5) {
    // Layer 0 (Watertight Background Sheet): softly feather inpaintMix (0.06..0.42) so
    // the 2px dark hair bokeh rim is cleanly replaced while transitions stay seamless.
    float inpaintMix = smoothstep(0.06, 0.42, gPix.a);
    vec3 bgRgb;
    if (inpaintMix > 0.99) {
      bgRgb = texture(uBgInpaintTex, vClampedUv).rgb;
    } else if (uLayer0Fast > 0.5) {
      vec3 rawBg = texture(uColorTex, vTexUv).rgb;
      bgRgb = (inpaintMix < 0.01) ? rawBg : mix(rawBg, texture(uBgInpaintTex, vClampedUv).rgb, inpaintMix);
    } else {
      float bgSrAtten = smoothstep(0.22, 0.06, gPix.g);
      if (inpaintMix < 0.01) {
        bgRgb = sampleSuperResColor(vTexUv, bgSrAtten, screenFootprint);
      } else {
        bgRgb = mix(
          sampleSuperResColor(vTexUv, bgSrAtten, screenFootprint),
          texture(uBgInpaintTex, vClampedUv).rgb,
          inpaintMix
        );
      }
    }
    outColor = vec4(bgRgb, mask);
    return;
  }

  // Layer 1 (Two-pass depth-safe Foreground Sheet: 1.0 = opaque core writing depth,
  // 2.0 = depth-read-only anti-aliased silhouette fringe preventing Z-buffer holes/tears):
  float overhangSupport = max(
    smoothstep(0.95, 0.999, mask),
    smoothstep(0.02, 0.22, gPix.a) * smoothstep(0.25, 0.85, mask)
  );
  if (overhangSupport < 0.02) {
    discard;
  }

  float guidedFw = fwidth(gPix.r);
  vec2 uvDx = dFdx(vClampedUv);
  vec2 uvDy = dFdy(vClampedUv);
  // Discard steep-cliff Ring-2 background-plane bokeh fringes already covered by Layer 0's
  // clean inpainting, and double-locked outer-cliff rejection removes Ring-1->Ring-2 stretched
  // triangles while preserving moderate-overhang facades and elevated foreground spires.
  float bgHaloReject =
    (1.0 - smoothstep(0.0, 0.001, vIsRealFg)) *
    (1.0 - smoothstep(
      ${S_GL.bgHaloVertAboveBgMin.toFixed(2)},
      ${S_GL.bgHaloVertAboveBgMax.toFixed(2)},
      max(0.0, vVertexDepth - gPix.b)
    )) *
    smoothstep(${S_GL.bgHaloCliffMin.toFixed(2)}, ${S_GL.bgHaloCliffMax.toFixed(2)}, gPix.g) *
    smoothstep(${S_GL.bgHaloMaskMin.toFixed(2)}, ${S_GL.bgHaloMaskMax.toFixed(2)}, gPix.a);
  if (bgHaloReject > 0.98) {
    discard;
  }
  float outerCliffAlpha = 1.0 - bgHaloReject;
  if (vIsRealFg < 0.001 && vCliffLift > 0.001) {
    float flatSupport = smoothstep(
      ${S_GL.flatSupportMin.toFixed(2)},
      ${S_GL.flatSupportMax.toFixed(3)},
      vCliffLift
    );
    float aboveBgOuter = smoothstep(
      ${S_GL.outerAboveBgMin.toFixed(3)},
      ${S_GL.outerAboveBgMax.toFixed(3)},
      gPix.r - gPix.b
    );
    outerCliffAlpha *= aboveBgOuter * flatSupport;
    if (outerCliffAlpha < 0.02) {
      discard;
    }
  }
  float depthJump = abs(vVertexDepth - gPix.r);
  bool isSinglePassFg = uLayerMode > 2.5;
  bool isRimPass = !isSinglePassFg && uLayerMode > 1.5;
  // Pass 1b (AA fringe) early-discards ~96% of solid interior fragments before RGSS or color taps.
  if (
    isRimPass &&
    gPix.g <= 0.05 &&
    depthJump <= 0.02 &&
    outerCliffAlpha >= 0.99 &&
    overhangSupport >= 0.94
  ) {
    discard;
  }
  float halfAa = clamp(guidedFw * 1.05, 0.096, 0.33);

  float fgCov = outerCliffAlpha;
  vec2 rimInwardGrad = vec2(0.0);
  // Silhouette sub-pixel coverage on the ~4% rim pixels:
  // - High tier (uLayerMode 1/2): 8-tap Double-RGSS for ultra-smooth curved hair/shoulders.
  // - Low-end tier (uLayerMode 3): fast 4-tap Tent-RGSS cutting silhouette fetches by 2x.
  if (gPix.g > 0.05 || depthJump > 0.02 || outerCliffAlpha < 0.99) {
    vec2 maxRgssStep = max(uColorTexel * 2.0, vec2(0.0022, 0.0038));
    vec2 rgssDx = clamp(uvDx, -maxRgssStep, maxRgssStep);
    vec2 rgssDy = clamp(uvDy, -maxRgssStep, maxRgssStep);
    float aC = evalFgMemberAlpha(gPix.rb, vVertexDepth, gPix.g, halfAa);
    vec2 g0 = texture(uGuidedDepthTex, clamp(vClampedUv + rgssDx * 0.24 + rgssDy * 0.62, 0.0, 1.0)).rb;
    vec2 g1 = texture(uGuidedDepthTex, clamp(vClampedUv - rgssDx * 0.24 - rgssDy * 0.62, 0.0, 1.0)).rb;
    vec2 g2 = texture(uGuidedDepthTex, clamp(vClampedUv + rgssDx * 0.62 - rgssDy * 0.24, 0.0, 1.0)).rb;
    vec2 g3 = texture(uGuidedDepthTex, clamp(vClampedUv - rgssDx * 0.62 + rgssDy * 0.24, 0.0, 1.0)).rb;
    float innerAvg = 0.25 * (
      evalFgMemberAlpha(g0, vVertexDepth, gPix.g, halfAa) +
      evalFgMemberAlpha(g1, vVertexDepth, gPix.g, halfAa) +
      evalFgMemberAlpha(g2, vVertexDepth, gPix.g, halfAa) +
      evalFgMemberAlpha(g3, vVertexDepth, gPix.g, halfAa)
    );
    if (isSinglePassFg) {
      fgCov = (0.16 * aC + 0.84 * innerAvg) * smoothstep(0.06, 0.22, innerAvg) * outerCliffAlpha;
    } else {
      vec2 g4 = texture(uGuidedDepthTex, clamp(vClampedUv + rgssDx * 0.68 + rgssDy * 1.32, 0.0, 1.0)).rb;
      vec2 g5 = texture(uGuidedDepthTex, clamp(vClampedUv - rgssDx * 0.68 - rgssDy * 1.32, 0.0, 1.0)).rb;
      vec2 g6 = texture(uGuidedDepthTex, clamp(vClampedUv + rgssDx * 1.32 - rgssDy * 0.68, 0.0, 1.0)).rb;
      vec2 g7 = texture(uGuidedDepthTex, clamp(vClampedUv - rgssDx * 1.32 + rgssDy * 0.68, 0.0, 1.0)).rb;
      float outerAvg = 0.25 * (
        evalFgMemberAlpha(g4, vVertexDepth, gPix.g, halfAa) +
        evalFgMemberAlpha(g5, vVertexDepth, gPix.g, halfAa) +
        evalFgMemberAlpha(g6, vVertexDepth, gPix.g, halfAa) +
        evalFgMemberAlpha(g7, vVertexDepth, gPix.g, halfAa)
      );
      float cov = 0.10 * aC + 0.46 * innerAvg + 0.44 * outerAvg;
      float nbrAvg = 0.5 * (innerAvg + outerAvg);
      fgCov = cov * smoothstep(0.08, 0.24, nbrAvg) * outerCliffAlpha;
    }
    rimInwardGrad = vec2(g2.x - g3.x, g0.x - g1.x);
  }

  float fgAlpha = fgCov * overhangSupport;
  if (isSinglePassFg) {
    if (fgAlpha < 0.14) {
      discard;
    }
    fgAlpha = smoothstep(0.14, 0.92, fgAlpha);
  } else if (isRimPass) {
    if (fgAlpha < 0.02 || fgAlpha >= 0.94) {
      discard;
    }
  } else if (fgAlpha < 0.94) {
    discard;
  }

  // Inward rim color decontamination (up to 0.75px along depth gradient, 0 extra depth taps)
  // pulls clean foreground hair/coat color onto semi-transparent AA edge pixels so bright
  // background bokeh fringes never cling to dark silhouettes.
  vec2 sampleUv = vTexUv;
  float gradLen = length(rimInwardGrad);
  if (fgCov < 0.94 && gradLen > 0.025) {
    vec2 inDir = rimInwardGrad / gradLen;
    float pullPx = (1.0 - fgCov) * 0.75;
    sampleUv = clamp(vTexUv + (texDx * inDir.x + texDy * inDir.y) * pullPx, 0.0, 1.0);
  }

  // Mute RCAS completely on the anti-aliased silhouette rim so sharpening keeps faces/text
  // razor sharp without re-sharpening smooth outline ramps into staircase jaggies.
  float rimSrAtten = mix(0.0, 1.0, smoothstep(0.18, 0.03, max(vDepthGrad, gPix.g))) *
                     smoothstep(0.84, 0.99, fgCov);
  vec3 colorRgb = sampleSuperResColor(sampleUv, rimSrAtten, screenFootprint);
  outColor = vec4(colorRgb, fgAlpha);
}
`;
export const SPATIAL_SCREEN_FRAG_SOURCE = SCREEN_FRAG;

const PANEL_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
uniform vec3 uOffset;
uniform vec2 uPanelSize;
uniform float uHighlight;

out vec2 vUv;

void main() {
  vUv = aUv;
  // Material 3 Expressive spatial hover elevation: hovered buttons lift +10mm forward
  // and expand 4.5% around center (seek bar uses 0.4 glow-only highlight so scrub stays exact).
  float popActive = step(0.5, uHighlight);
  float popScale = 1.0 + popActive * 0.045;
  float popZ = popActive * 0.010;
  vec3 pos = vec3(
    aPos.x * uPanelSize.x * popScale + uOffset.x,
    aPos.y * uPanelSize.y * popScale + uOffset.y,
    uOffset.z + popZ
  );
  gl_Position = uProj * uView * uModel * vec4(pos, 1.0);
}
`;

const PANEL_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uPanelTex;
uniform float uHighlight;
out vec4 outColor;

void main() {
  // Negative -0.55 LOD bias keeps Material 3 Expressive typography and rounded pills
  // razor-sharp on high-PPD VR displays without trilinear mip blur.
  vec4 c = texture(uPanelTex, vUv, -0.55);
  if (c.a < 0.01) {
    discard;
  }
  // Authentic Material 3 Expressive hover state layer: subtle top specular lavender sheen
  // and crisp tonal lift instead of washing out ink contrast into milky white.
  float topSheen = (1.0 - vUv.y) * 0.09;
  vec3 m3StateTint = vec3(0.86, 0.79, 1.0);
  c.rgb = mix(c.rgb, m3StateTint, uHighlight * (0.10 + topSheen));
  outColor = c;
}
`;

const XR_SCREEN_FRAME_CONSTANTS = {
  /** Bezel thickness as fraction of shorter screen dimension, clamped to [min, max] meters. */
  widthFrac: 0.028,
  minWidthMeters: 0.04,
  maxWidthMeters: 0.085,
  /** Inner aperture overscan fraction so recessed bg borders tuck behind bezel with 0 gap tears. */
  innerInsetFrac: 0.018,
  /** Inner metallic anodized rim band (m) and outer rounded corner radius (m). */
  innerRimMeters: 0.008,
  outerRadiusMeters: 0.022,
  /** Matte cinema bezel color, calm inner rim accent color, and opaque frame alpha. */
  bezelRgb: [0.032, 0.038, 0.052] as const,
  rimRgb: [0.22, 0.26, 0.34] as const,
  alpha: 1.0,
} as const;

const BEZEL_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
uniform vec2 uOuterHalf;
uniform float uScreenZ;

out vec2 vLocalPos;

void main() {
  vLocalPos = aPos * (uOuterHalf * 2.0);
  vec3 pos = vec3(vLocalPos.x, vLocalPos.y - ${P_GL.eyeDropMeters.toFixed(2)}, uScreenZ);
  gl_Position = uProj * uView * uModel * vec4(pos, 1.0);
}
`;

const BEZEL_FRAG = `#version 300 es
precision highp float;

in vec2 vLocalPos;
uniform vec2 uInnerHalf;
uniform vec2 uOuterHalf;
out vec4 outColor;

void main() {
  vec2 ap = abs(vLocalPos);
  vec2 dInner = ap - uInnerHalf;
  float innerSigned = max(dInner.x, dInner.y);
  float innerAa = max(fwidth(innerSigned), 0.0012);
  float innerAlpha = smoothstep(-innerAa, innerAa, innerSigned);
  float cornerR = ${XR_SCREEN_FRAME_CONSTANTS.outerRadiusMeters.toFixed(3)};
  vec2 qOuter = ap - (uOuterHalf - vec2(cornerR));
  float outerDist = length(max(qOuter, vec2(0.0))) + min(max(qOuter.x, qOuter.y), 0.0) - cornerR;
  float outerAa = max(fwidth(outerDist), 0.0012);
  float outerAlpha = 1.0 - smoothstep(-outerAa, outerAa, outerDist);
  float bezelAlpha = innerAlpha * outerAlpha * ${XR_SCREEN_FRAME_CONSTANTS.alpha.toFixed(2)};
  if (bezelAlpha < 0.02) {
    discard;
  }
  float innerDist = max(0.0, innerSigned);
  float rimT = 1.0 - smoothstep(0.0, ${XR_SCREEN_FRAME_CONSTANTS.innerRimMeters.toFixed(3)}, innerDist);
  float bevel = 1.0 - clamp(-outerDist / max(0.008, uOuterHalf.x - uInnerHalf.x), 0.0, 1.0);
  vec3 col = mix(
    vec3(${XR_SCREEN_FRAME_CONSTANTS.bezelRgb.map((v) => v.toFixed(3)).join(', ')}),
    vec3(${XR_SCREEN_FRAME_CONSTANTS.rimRgb.map((v) => v.toFixed(3)).join(', ')}),
    rimT * 0.78
  );
  col *= (1.0 - bevel * 0.25);
  outColor = vec4(col, bezelAlpha);
}
`;

const ENV_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aNdcPos;

uniform mat3 uSkyRayMat;
out vec3 vRayDir;

void main() {
  vRayDir = uSkyRayMat * vec3(aNdcPos, 1.0);
  gl_Position = vec4(aNdcPos, 0.9999, 1.0);
}
`;

// Tiny 16x8 GPU exponential-moving-average ambient mood sampler (~0.45s time constant).
// Samples heavily hardware-mipmapped video color (LOD 6.5) and smooths over time so
// Adaptive Ambient Mood breathes serenely with scene lighting with zero flicker or blobs.
const ENV_AMB_EMA_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uPrevAmbTex;
uniform vec4 uCropRect;
uniform float uAmbAlpha;
out vec4 outColor;

void main() {
  vec2 cuv = uCropRect.xy + clamp(vUv, 0.04, 0.96) * uCropRect.zw;
  vec3 target = textureLod(uColorTex, cuv, 6.5).rgb;
  vec3 prev = texture(uPrevAmbTex, vUv).rgb;
  outColor = vec4(mix(prev, target, clamp(uAmbAlpha, 0.0, 1.0)), 1.0);
}
`;

const ENV_FRAG = `#version 300 es
precision highp float;

in vec3 vRayDir;
uniform sampler2D uEnvTex;
uniform sampler2D uAmbTex;
uniform float uEnvMode;
uniform vec3 uScreenForward;
uniform vec3 uEyeRelPos;
out vec4 outColor;

const float INV_TWO_PI = 0.15915494;
const float INV_PI = 0.31830989;

// +0.35 horizontal U rotation aligns world forward (0, 0, -1) with u = 0.60 —
// directly facing the open golden Venetian sunrise lagoon & expansive stone piazza floor.
const float ENV_YAW_OFFSET_U = 0.35;

// World-locked static matte theater floor + subtle horizon rest-frame (anti-aliased via
// fwidth) with TRUE per-eye 6DoF binocular stereo parallax (uEyeRelPos) so the floor
// is bolted solidly in real 3D space (zero infinite-parallax conflict or head-translation
// swimming that triggers visual-vestibular dizziness).
vec3 sampleGroundedTheaterRoom(vec3 d) {
  vec3 zenithCol = vec3(0.015, 0.019, 0.029);
  vec3 horizonCol = vec3(0.030, 0.036, 0.052);
  vec3 floorBase = vec3(0.020, 0.024, 0.034);
  if (d.y >= -0.01) {
    float h = smoothstep(-0.01, 0.65, d.y);
    // Whisper-soft horizon band anchors vestibular orientation cleanly without bright glare.
    float horizonRing = exp(-abs(d.y) * 28.0) * 0.012;
    return mix(horizonCol, zenithCol, h) + vec3(horizonRing * 0.85, horizonRing * 0.92, horizonRing * 1.1);
  }
  // True per-eye ray-plane intersection onto real horizontal floor at y = -1.6m below anchor.
  float eyeAboveFloor = max(0.25, 1.6 + uEyeRelPos.y);
  float tFloor = eyeAboveFloor / max(-d.y, 0.01);
  vec2 fp = uEyeRelPos.xz + d.xz * tFloor;
  float distFade = exp(-length(fp) * 0.11);
  // Subtle 1.0m matte architectural slate tile seams, anti-aliased with fwidth (zero shimmer).
  vec2 grid = abs(fract(fp - 0.5) - 0.5) / max(fwidth(fp), vec2(0.002));
  float line = 1.0 - min(min(grid.x, grid.y), 1.0);
  vec3 floorCol = floorBase + vec3(0.014, 0.018, 0.026) * line * distFade;
  return mix(horizonCol, floorCol, smoothstep(-0.01, -0.09, d.y));
}

void main() {
  vec3 d = normalize(vRayDir);
  vec3 fwd = normalize(vec3(uScreenForward.x, 0.0, uScreenForward.z));
  vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
  float frontDot = dot(d, fwd);
  float sideDot = dot(d, right);

  // Mode 0: Grounded Adaptive Ambient Mood (true 6DoF stereo world-locked matte room +
  // ultra-calm ~2.2s matching halo confined strictly behind the forward video portal).
  if (uEnvMode < 0.5) {
    vec3 room = sampleGroundedTheaterRoom(d);
    float frontHalo = pow(max(0.0, frontDot), 3.5);
    if (frontHalo > 0.005) {
      float azim = atan(sideDot, max(frontDot, 0.01));
      float uAmb = clamp(0.5 + azim * 0.42, 0.10, 0.90);
      float vAmb = clamp(0.5 - d.y * 0.65, 0.10, 0.90);
      vec3 c0 = texture(uAmbTex, vec2(uAmb, vAmb)).rgb;
      vec3 c1 = texture(uAmbTex, clamp(vec2(uAmb - 0.16, vAmb), 0.08, 0.92)).rgb;
      vec3 c2 = texture(uAmbTex, clamp(vec2(uAmb + 0.16, vAmb), 0.08, 0.92)).rgb;
      vec3 amb = c0 * 0.5 + (c1 + c2) * 0.25;
      float luma = dot(amb, vec3(0.299, 0.587, 0.114));
      vec3 calm = mix(vec3(luma), amb, 0.62);
      float targetLuma = 0.038 + 0.052 * (1.0 - exp(-luma * 2.0));
      vec3 glow = (luma > 1e-4) ? calm * (targetLuma / luma) : vec3(0.038, 0.044, 0.058);
      room = mix(room, glow, frontHalo * 0.55);
    }
    outColor = vec4(room, 1.0);
    return;
  }

  // Mode 1: Obsidian Cinema Void (pure dark theater + whisper-soft static matte floor for
  // vestibular grounding and maximum floating-hologram pop-out).
  if (uEnvMode < 1.5) {
    outColor = vec4(sampleGroundedTheaterRoom(d) * 0.72, 1.0);
    return;
  }

  // Mode 2: Crisp Moonlit Venice Twilight (crisp LOD 0.5 avoids blurry accommodation strain
  // while calming daylight into ~18% twilight periphery and ~10% behind the video portal).
  float u = atan(d.z, d.x) * INV_TWO_PI + 0.5 + ENV_YAW_OFFSET_U;
  float v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) * INV_PI;
  vec3 sky = textureLod(uEnvTex, vec2(u, v), 0.5).rgb;
  float frontCone = smoothstep(0.25, 0.92, frontDot);
  float dimGain = mix(0.20, 0.10, frontCone);
  vec3 twilight = sky * vec3(dimGain * 0.94, dimGain * 0.97, dimGain * 1.08);
  outColor = vec4(twilight, 1.0);
}
`;

const RAY_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aBeamUv;

uniform mat4 uProj;
uniform mat4 uView;
out vec2 vBeamUv;

void main() {
  vBeamUv = aBeamUv;
  gl_Position = uProj * uView * vec4(aPos, 1.0);
}
`;

const RAY_FRAG = `#version 300 es
precision highp float;

in vec2 vBeamUv;
out vec4 outColor;

void main() {
  // Radial laser beam profile across quad width vBeamUv.x in [-1, 1]:
  // - Luminous M3 Expressive lavender-white core (0.0..0.40) + soft violet-sky halo (0.15..1.0).
  // - Longitudinal fade: smooth 6% ramp-in from controller origin + 45% soft tip taper
  //   over the final 16% of length (vBeamUv.y in [0.84, 1.0]).
  float radial = abs(vBeamUv.x);
  float core = 1.0 - smoothstep(0.0, 0.40, radial);
  float glow = 1.0 - smoothstep(0.15, 1.0, radial);
  float alongFade = smoothstep(0.0, 0.06, vBeamUv.y) * (1.0 - smoothstep(0.84, 1.0, vBeamUv.y) * 0.45);
  vec3 col = mix(vec3(0.76, 0.66, 1.0), vec3(0.97, 0.95, 1.0), core);
  float alpha = (glow * 0.72 + core * 0.28) * alongFade;
  if (alpha < 0.01) {
    discard;
  }
  outColor = vec4(col, alpha);
}
`;

const IDENTITY_MAT4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

export interface PreRequestedXrSession {
  mode: XrSessionMode;
  promise: Promise<{ session: XRSession | null; error?: unknown }>;
}

export interface SpatialRendererOptions {
  canvas: HTMLCanvasElement;
  previewMode: PreviewMode;
  depthScale: number;
  curvature: number;
  convergence: number;
  comfortMode?: boolean;
  depthPreset?: DepthPreset;
  superResolution?: SuperResolutionMode;
  vrEnvironment?: VrEnvironmentMode;
  screenDistance?: number;
  cropRect?: NormalizedRect | null;
  onBeforeFrame?: () => void;
  onXrStateChange?: (inXr: boolean, message?: string) => void;
  onExitRequested?: () => void;
  onVideoAction?: (action: XrVideoAction) => void;
  onDepthChange?: (patch: XrDepthChangePatch) => void;
  onSrModeChange?: (mode: SuperResolutionMode) => void;
  onVrEnvironmentChange?: (mode: VrEnvironmentMode) => void;
  onXrPoseUpdate?: (pose: XrAudioPose) => void;
  onXrVisibilityChange?: (state: 'visible' | 'visible-blurred' | 'hidden') => void;
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error('Failed to create WebGL shader');
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(info);
  }
  return shader;
}

function linkProgram(gl: WebGL2RenderingContext, vertSource: string, fragSource: string): WebGLProgram {
  const vert = compileShader(gl, gl.VERTEX_SHADER, vertSource);
  const frag = compileShader(gl, gl.FRAGMENT_SHADER, fragSource);
  const prog = gl.createProgram();
  if (!prog) {
    throw new Error('Failed to create WebGL program');
  }
  gl.attachShader(prog, vert);
  gl.attachShader(prog, frag);
  gl.linkProgram(prog);
  gl.deleteShader(vert);
  gl.deleteShader(frag);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'Unknown program link error';
    gl.deleteProgram(prog);
    throw new Error(info);
  }
  return prog;
}

function writePerspectiveMatrix(
  out: Float32Array,
  fovYRad: number,
  aspect: number,
  near: number,
  far: number,
  offAxisEyeX = 0,
  convergenceDist = Math.abs(DESKTOP_SCREEN_Z),
): Float32Array {
  const f = 1 / Math.tan(fovYRad / 2);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / Math.max(0.01, aspect);
  out[5] = f;
  // Asymmetric parallel-axis stereo frustum shift: zero disparity on the screen plane with
  // strictly zero vertical keystone disparity across the entire viewport.
  out[8] = offAxisEyeX !== 0 ? -(out[0] * offAxisEyeX) / Math.max(0.25, convergenceDist) : 0;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

const ORBIT_BASIS_SCRATCH: OrbitCameraBasis = {
  cx: 0,
  cy: 0,
  cz: 0,
  xx: 1,
  xy: 0,
  xz: 0,
  yx: 0,
  yy: 1,
  yz: 0,
  zx: 0,
  zy: 0,
  zz: 1,
};

function writeOrbitViewMatrix(
  out: Float32Array,
  eyeX: number,
  eyeY: number,
  yaw: number,
  pitch: number,
): Float32Array {
  const { cx, cy, cz, xx, xy, xz, yx, yy, yz, zx, zy, zz } = computeOrbitCameraBasisInto(
    ORBIT_BASIS_SCRATCH,
    eyeX,
    eyeY,
    yaw,
    pitch,
  );
  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0;
  out[12] = -(xx * cx + xy * cy + xz * cz);
  out[13] = -(yx * cx + yy * cy + yz * cz);
  out[14] = -(zx * cx + zy * cy + zz * cz);
  out[15] = 1;
  return out;
}

export function computePanelCanvasSize(
  widthMeters: number,
  heightMeters: number,
): {
  w: number;
  h: number;
} {
  const safeW = Math.max(0.1, widthMeters);
  const safeH = Math.max(0.06, heightMeters);
  let scale = 2200;
  if (safeH * scale < 192) scale = 192 / safeH;
  if (safeW * scale > 2560) scale = 2560 / safeW;
  if (safeH * scale > 640) scale = 640 / safeH;
  return {
    w: Math.max(160, Math.round(safeW * scale)),
    h: Math.max(96, Math.round(safeH * scale)),
  };
}

export interface ButtonLayoutFit {
  pad: number;
  fontPx: number;
  iconRadius: number;
  iconCenterX: number;
  textLeftX: number;
  textMaxW: number;
  totalW: number;
  fits: boolean;
}

export function fitButtonLayout(
  pxW: number,
  pxH: number,
  label: string,
  hasIcon: boolean,
  measureTextWidth: (fontPx: number) => number,
): ButtonLayoutFit {
  const pad = Math.max(8, Math.round(Math.min(pxW, pxH) * 0.065));
  const innerPadX = Math.max(18, Math.round(pxW * 0.075));
  const maxContentW = Math.max(24, pxW - (pad + innerPadX) * 2);

  let fontPx = Math.max(18, Math.min(60, Math.round(pxH * 0.31)));
  let iconRadius = hasIcon ? Math.round(fontPx * 0.42) : 0;
  let gap = hasIcon && label ? Math.round(fontPx * 0.36) : 0;
  let textW = label ? measureTextWidth(fontPx) : 0;
  let totalW = (hasIcon ? iconRadius * 2 : 0) + gap + textW;

  while (totalW > maxContentW && fontPx > 14) {
    fontPx -= 2;
    iconRadius = hasIcon ? Math.round(fontPx * 0.42) : 0;
    gap = hasIcon && label ? Math.round(fontPx * 0.36) : 0;
    textW = label ? measureTextWidth(fontPx) : 0;
    totalW = (hasIcon ? iconRadius * 2 : 0) + gap + textW;
  }

  const startX = Math.max(pad + innerPadX, (pxW - totalW) / 2);
  const iconCenterX = hasIcon ? startX + iconRadius : pxW / 2;
  const textLeftX = hasIcon ? startX + iconRadius * 2 + gap : startX;
  const textMaxW = Math.max(8, pxW - pad - innerPadX - textLeftX);

  return {
    pad,
    fontPx,
    iconRadius,
    iconCenterX,
    textLeftX,
    textMaxW,
    totalW,
    fits: totalW <= maxContentW + 1,
  };
}

interface M3ButtonStyle {
  fillTop: string;
  fillBottom: string;
  stroke: string;
  ink: string;
  shape?: 'pill' | 'squircle';
  innerSheen?: string;
}

const M3_FONT_STACK = "'Google Sans', 'Roboto', 'Inter', system-ui, -apple-system, sans-serif";

function drawVectorIcon(
  ctx: CanvasRenderingContext2D,
  icon: ButtonIconKind,
  cx: number,
  cy: number,
  r: number,
  inkColor = '#eae4f2',
): void {
  ctx.save();
  ctx.fillStyle = inkColor;
  ctx.strokeStyle = inkColor;
  ctx.lineWidth = Math.max(3, r * 0.19);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  switch (icon) {
    case 'play': {
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.42, cy - r * 0.66);
      ctx.lineTo(cx + r * 0.72, cy);
      ctx.lineTo(cx - r * 0.42, cy + r * 0.66);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      break;
    }
    case 'pause': {
      const bw = r * 0.36;
      const bh = r * 1.26;
      const br = bw * 0.46;
      ctx.beginPath();
      ctx.roundRect(cx - r * 0.56, cy - bh / 2, bw, bh, br);
      ctx.roundRect(cx + r * 0.2, cy - bh / 2, bw, bh, br);
      ctx.fill();
      break;
    }
    case 'prev': {
      const bw = r * 0.24;
      const bh = r * 1.18;
      ctx.beginPath();
      ctx.roundRect(cx - r * 0.72, cy - bh / 2, bw, bh, bw * 0.45);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(cx + r * 0.68, cy - r * 0.56);
      ctx.lineTo(cx - r * 0.24, cy);
      ctx.lineTo(cx + r * 0.68, cy + r * 0.56);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      break;
    }
    case 'next': {
      const bw = r * 0.24;
      const bh = r * 1.18;
      ctx.beginPath();
      ctx.roundRect(cx + r * 0.48, cy - bh / 2, bw, bh, bw * 0.45);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.68, cy - r * 0.56);
      ctx.lineTo(cx + r * 0.24, cy);
      ctx.lineTo(cx - r * 0.68, cy + r * 0.56);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      break;
    }
    case 'back': {
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.66, 0.24 * Math.PI, 1.72 * Math.PI);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.22, cy - r * 0.72);
      ctx.lineTo(cx - r * 0.74, cy - r * 0.62);
      ctx.lineTo(cx - r * 0.5, cy - r * 0.14);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case 'fwd': {
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.66, -0.72 * Math.PI, 0.76 * Math.PI);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx + r * 0.22, cy - r * 0.72);
      ctx.lineTo(cx + r * 0.74, cy - r * 0.62);
      ctx.lineTo(cx + r * 0.5, cy - r * 0.14);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case 'exit': {
      const k = r * 0.54;
      ctx.beginPath();
      ctx.moveTo(cx - k, cy - k);
      ctx.lineTo(cx + k, cy + k);
      ctx.moveTo(cx + k, cy - k);
      ctx.lineTo(cx - k, cy + k);
      ctx.stroke();
      break;
    }
    case 'recenter': {
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.56, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.86, cy);
      ctx.lineTo(cx - r * 0.56, cy);
      ctx.moveTo(cx + r * 0.56, cy);
      ctx.lineTo(cx + r * 0.86, cy);
      ctx.moveTo(cx, cy - r * 0.86);
      ctx.lineTo(cx, cy - r * 0.56);
      ctx.moveTo(cx, cy + r * 0.56);
      ctx.lineTo(cx, cy + r * 0.86);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.22, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'sr': {
      // Material 3 Expressive dual sparkle glyph
      const ox = cx - r * 0.1;
      const oy = cy + r * 0.06;
      const sr = r * 0.72;
      ctx.beginPath();
      ctx.moveTo(ox, oy - sr);
      ctx.lineTo(ox + sr * 0.26, oy - sr * 0.26);
      ctx.lineTo(ox + sr, oy);
      ctx.lineTo(ox + sr * 0.26, oy + sr * 0.26);
      ctx.lineTo(ox, oy + sr);
      ctx.lineTo(ox - sr * 0.26, oy + sr * 0.26);
      ctx.lineTo(ox - sr, oy);
      ctx.lineTo(ox - sr * 0.26, oy - sr * 0.26);
      ctx.closePath();
      ctx.fill();
      const sx = cx + r * 0.56;
      const sy = cy - r * 0.54;
      const mr = r * 0.3;
      ctx.beginPath();
      ctx.moveTo(sx, sy - mr);
      ctx.lineTo(sx + mr * 0.3, sy - mr * 0.3);
      ctx.lineTo(sx + mr, sy);
      ctx.lineTo(sx + mr * 0.3, sy + mr * 0.3);
      ctx.lineTo(sx, sy + mr);
      ctx.lineTo(sx - mr * 0.3, sy + mr * 0.3);
      ctx.lineTo(sx - mr, sy);
      ctx.lineTo(sx - mr * 0.3, sy - mr * 0.3);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case 'layers': {
      // Material 3 Expressive stacked 3D depth planes
      const w = r * 0.78;
      ctx.beginPath();
      ctx.moveTo(cx, cy - r * 0.72);
      ctx.lineTo(cx + w, cy - r * 0.24);
      ctx.lineTo(cx, cy + r * 0.22);
      ctx.lineTo(cx - w, cy - r * 0.24);
      ctx.closePath();
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(cx - w * 0.92, cy + r * 0.18);
      ctx.lineTo(cx, cy + r * 0.64);
      ctx.lineTo(cx + w * 0.92, cy + r * 0.18);
      ctx.stroke();
      break;
    }
    case 'focus': {
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.58, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.2, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'minus': {
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.55, cy);
      ctx.lineTo(cx + r * 0.55, cy);
      ctx.stroke();
      break;
    }
    case 'plus': {
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.55, cy);
      ctx.lineTo(cx + r * 0.55, cy);
      ctx.moveTo(cx, cy - r * 0.55);
      ctx.lineTo(cx, cy + r * 0.55);
      ctx.stroke();
      break;
    }
  }
  ctx.restore();
}

function drawDockBackdropOnCanvas(canvas: HTMLCanvasElement, pxW: number, pxH: number): void {
  canvas.width = pxW;
  canvas.height = pxH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }
  ctx.clearRect(0, 0, pxW, pxH);
  const pad = Math.max(12, Math.round(Math.min(pxW, pxH) * 0.04));
  const innerW = pxW - pad * 2;
  const innerH = pxH - pad * 2;
  const radius = Math.min(Math.round(innerH * 0.24), 76);

  // Material 3 Expressive translucent spatial glass container (Surface Container Low)
  ctx.save();
  ctx.shadowColor = 'rgba(4, 2, 12, 0.52)';
  ctx.shadowBlur = Math.max(10, Math.round(pad * 1.1));
  ctx.shadowOffsetY = Math.max(3, Math.round(pad * 0.35));
  const baseGrad = ctx.createLinearGradient(0, pad, 0, pxH - pad);
  baseGrad.addColorStop(0, 'rgba(26, 22, 38, 0.92)');
  baseGrad.addColorStop(0.55, 'rgba(20, 17, 30, 0.94)');
  baseGrad.addColorStop(1, 'rgba(14, 12, 23, 0.96)');
  ctx.fillStyle = baseGrad;
  ctx.beginPath();
  ctx.roundRect(pad, pad, innerW, innerH, radius);
  ctx.fill();
  ctx.restore();

  // Expressive tonal ambient light wash (top-center M3 Primary aura + soft bottom-right sky)
  const topAura = ctx.createRadialGradient(pxW * 0.5, pad, 8, pxW * 0.5, pad + innerH * 0.15, pxW * 0.52);
  topAura.addColorStop(0, 'rgba(208, 188, 255, 0.13)');
  topAura.addColorStop(0.55, 'rgba(182, 157, 248, 0.04)');
  topAura.addColorStop(1, 'rgba(208, 188, 255, 0)');
  ctx.fillStyle = topAura;
  ctx.beginPath();
  ctx.roundRect(pad, pad, innerW, innerH, radius);
  ctx.fill();

  const cornerAura = ctx.createRadialGradient(pxW * 0.85, pxH - pad, 6, pxW * 0.85, pxH - pad, pxW * 0.38);
  cornerAura.addColorStop(0, 'rgba(128, 216, 255, 0.08)');
  cornerAura.addColorStop(1, 'rgba(128, 216, 255, 0)');
  ctx.fillStyle = cornerAura;
  ctx.beginPath();
  ctx.roundRect(pad, pad, innerW, innerH, radius);
  ctx.fill();

  // Inner glass top bevel highlight
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.beginPath();
  ctx.roundRect(pad + 3, pad + 3, innerW - 6, innerH - 6, Math.max(8, radius - 3));
  ctx.stroke();

  // Luminous M3 Expressive glass specular outline
  const rimGrad = ctx.createLinearGradient(0, pad, 0, pxH - pad);
  rimGrad.addColorStop(0, 'rgba(234, 221, 255, 0.34)');
  rimGrad.addColorStop(0.45, 'rgba(208, 188, 255, 0.12)');
  rimGrad.addColorStop(1, 'rgba(208, 188, 255, 0.18)');
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = rimGrad;
  ctx.beginPath();
  ctx.roundRect(pad, pad, innerW, innerH, radius);
  ctx.stroke();
}

function drawButtonOnCanvas(
  canvas: HTMLCanvasElement,
  pxW: number,
  pxH: number,
  label: string,
  style: M3ButtonStyle,
  icon?: ButtonIconKind,
): void {
  canvas.width = pxW;
  canvas.height = pxH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }
  ctx.clearRect(0, 0, pxW, pxH);
  const layout = fitButtonLayout(pxW, pxH, label, Boolean(icon), (fontPx) => {
    ctx.font = `600 ${fontPx}px ${M3_FONT_STACK}`;
    if (typeof ctx.measureText === 'function') {
      const w = ctx.measureText(label)?.width;
      if (typeof w === 'number' && Number.isFinite(w) && w > 0) {
        return w;
      }
    }
    return label.length * fontPx * 0.62;
  });

  const pad = layout.pad;
  const innerW = pxW - pad * 2;
  const innerH = pxH - pad * 2;
  // Material 3 Expressive shape hierarchy: full stadium pills for primary/tonal actions,
  // soft squircles for paired numeric steppers (3D - / 3D +).
  const radius = style.shape === 'squircle' ? Math.round(innerH * 0.34) : Math.round(innerH * 0.5);

  ctx.save();
  ctx.shadowColor = 'rgba(6, 4, 16, 0.36)';
  ctx.shadowBlur = Math.max(6, Math.round(pad * 0.85));
  ctx.shadowOffsetY = Math.max(2, Math.round(pad * 0.28));
  const grad = ctx.createLinearGradient(0, pad, 0, pxH - pad);
  grad.addColorStop(0, style.fillTop);
  grad.addColorStop(1, style.fillBottom);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.roundRect(pad, pad, innerW, innerH, radius);
  ctx.fill();
  ctx.restore();

  // Subtle top-inner glass sheen for dimensional depth without harsh glare
  const sheenGrad = ctx.createLinearGradient(0, pad + 2, 0, pad + innerH * 0.55);
  sheenGrad.addColorStop(0, style.innerSheen ?? 'rgba(255, 255, 255, 0.11)');
  sheenGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
  ctx.lineWidth = 2;
  ctx.strokeStyle = sheenGrad;
  ctx.beginPath();
  ctx.roundRect(pad + 2, pad + 2, innerW - 4, innerH - 4, Math.max(6, radius - 2));
  ctx.stroke();

  // Refined hairline tonal rim
  ctx.lineWidth = 2.25;
  ctx.strokeStyle = style.stroke;
  ctx.beginPath();
  ctx.roundRect(pad, pad, innerW, innerH, radius);
  ctx.stroke();

  ctx.fillStyle = style.ink;
  ctx.font = `600 ${layout.fontPx}px ${M3_FONT_STACK}`;
  ctx.textBaseline = 'middle';

  if (icon && label) {
    drawVectorIcon(ctx, icon, layout.iconCenterX, pxH / 2, layout.iconRadius, style.ink);
    ctx.textAlign = 'left';
    ctx.fillText(label, layout.textLeftX, pxH / 2 + 1, layout.textMaxW);
  } else if (icon) {
    drawVectorIcon(ctx, icon, pxW / 2, pxH / 2, Math.round(pxH * 0.22), style.ink);
  } else {
    ctx.textAlign = 'center';
    ctx.fillText(label, pxW / 2, pxH / 2 + 1, layout.textMaxW);
  }
}

function drawReticleOnCanvas(canvas: HTMLCanvasElement): void {
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }
  ctx.clearRect(0, 0, 128, 128);
  const rg = ctx.createRadialGradient(64, 64, 6, 64, 64, 56);
  rg.addColorStop(0, 'rgba(247, 242, 255, 0.96)');
  rg.addColorStop(0.26, 'rgba(208, 188, 255, 0.85)');
  rg.addColorStop(0.55, 'rgba(182, 157, 248, 0.30)');
  rg.addColorStop(1, 'rgba(208, 188, 255, 0)');
  ctx.fillStyle = rg;
  ctx.beginPath();
  ctx.arc(64, 64, 56, 0, Math.PI * 2);
  ctx.fill();

  ctx.lineWidth = 5;
  ctx.strokeStyle = 'rgba(245, 238, 255, 0.95)';
  ctx.beginPath();
  ctx.arc(64, 64, 24, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(64, 64, 8, 0, Math.PI * 2);
  ctx.fill();
}

function drawSeekBarOnCanvas(
  canvas: HTMLCanvasElement,
  pxW: number,
  pxH: number,
  currentTime: number,
  duration: number,
  canSeek: boolean,
  hoverFrac: number | null,
): void {
  canvas.width = pxW;
  canvas.height = pxH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }
  ctx.clearRect(0, 0, pxW, pxH);
  const pad = Math.max(8, Math.round(pxH * 0.075));
  const innerW = pxW - pad * 2;
  const innerH = pxH - pad * 2;
  const pillR = Math.round(innerH * 0.5);

  // Material 3 Expressive translucent slider pill housing (Surface Container High)
  const bgGrad = ctx.createLinearGradient(0, pad, 0, pxH - pad);
  bgGrad.addColorStop(0, 'rgba(42, 37, 57, 0.86)');
  bgGrad.addColorStop(1, 'rgba(30, 26, 43, 0.92)');
  ctx.fillStyle = bgGrad;
  ctx.beginPath();
  ctx.roundRect(pad, pad, innerW, innerH, pillR);
  ctx.fill();
  ctx.lineWidth = 2.25;
  ctx.strokeStyle = hoverFrac !== null ? 'rgba(208, 188, 255, 0.72)' : 'rgba(218, 208, 238, 0.18)';
  ctx.stroke();

  const cy = Math.round(pxH * 0.52);
  const timeFontPx = Math.max(20, Math.round(pxH * 0.25));
  const timeMargin = pad + Math.round(pxH * 0.34);
  ctx.font = `600 ${timeFontPx}px ui-monospace, SFMono-Regular, monospace`;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#eae4f2';
  ctx.textAlign = 'left';
  ctx.fillText(formatHudTime(currentTime), timeMargin, cy);
  ctx.fillStyle = '#bdb4cb';
  ctx.textAlign = 'right';
  ctx.fillText(duration > 0 ? formatHudTime(duration) : '--:--', pxW - timeMargin, cy);

  // Iconic Material 3 Expressive Slider: thick rounded active bar + gap + tall vertical pill
  // handle + soft inactive track with end-stop dot.
  const trackX = Math.round(pxW * 0.14);
  const trackW = Math.round(pxW * 0.72);
  const activeH = Math.max(14, Math.round(pxH * 0.12));
  const inactiveH = Math.max(12, Math.round(pxH * 0.1));
  const handleW = Math.max(10, Math.round(pxH * 0.068));
  const handleH = Math.max(36, Math.round(pxH * (hoverFrac !== null ? 0.39 : 0.34)));
  const handleGap = Math.max(7, Math.round(handleW * 0.75));
  const progress = canSeek && duration > 0 ? Math.max(0, Math.min(1, currentTime / duration)) : 0;
  const knobX = trackX + trackW * progress;

  // Active segment (left of handle gap)
  const activeEnd = knobX - handleW * 0.5 - handleGap;
  if (activeEnd > trackX + 6) {
    const fillGrad = ctx.createLinearGradient(trackX, 0, trackX + trackW, 0);
    fillGrad.addColorStop(0, '#c8b3ff');
    fillGrad.addColorStop(0.65, '#a8c8ff');
    fillGrad.addColorStop(1, '#84d8ff');
    ctx.fillStyle = fillGrad;
    ctx.beginPath();
    ctx.roundRect(trackX, cy - activeH / 2, activeEnd - trackX, activeH, activeH / 2);
    ctx.fill();
  }

  // Inactive segment (right of handle gap) + signature M3 Expressive end-stop dot
  const inactiveStart = knobX + handleW * 0.5 + handleGap;
  const trackRight = trackX + trackW;
  if (trackRight > inactiveStart + 6) {
    ctx.fillStyle = 'rgba(206, 198, 222, 0.24)';
    ctx.beginPath();
    ctx.roundRect(inactiveStart, cy - inactiveH / 2, trackRight - inactiveStart, inactiveH, inactiveH / 2);
    ctx.fill();
    ctx.fillStyle = 'rgba(218, 208, 238, 0.58)';
    ctx.beginPath();
    ctx.arc(trackRight - inactiveH * 0.55, cy, Math.max(3, inactiveH * 0.24), 0, Math.PI * 2);
    ctx.fill();
  }

  // Hover scrub preview line + Material 3 Expressive Primary Pill Tooltip
  if (hoverFrac !== null && canSeek) {
    const clampedHover = Math.max(0, Math.min(1, hoverFrac));
    const hx = trackX + clampedHover * trackW;
    ctx.fillStyle = 'rgba(234, 221, 255, 0.72)';
    ctx.beginPath();
    ctx.roundRect(hx - 2.5, cy - handleH * 0.55, 5, handleH * 1.1, 2.5);
    ctx.fill();
    if (duration > 0) {
      const tip = formatHudTime(clampedHover * duration);
      const pillH = Math.max(30, Math.round(pxH * 0.24));
      const pillW = Math.max(108, Math.round(pillH * 3.6));
      const pillX = Math.max(trackX, Math.min(trackRight - pillW, hx - pillW / 2));
      const pillY = Math.max(pad + 6, cy - handleH * 0.5 - pillH - 8);
      ctx.save();
      ctx.shadowColor = 'rgba(10, 4, 28, 0.45)';
      ctx.shadowBlur = 8;
      ctx.fillStyle = '#eaddff';
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, pillH / 2);
      ctx.fill();
      ctx.restore();
      ctx.fillStyle = '#23005c';
      ctx.font = `700 ${Math.round(pillH * 0.62)}px ui-monospace, SFMono-Regular, monospace`;
      ctx.textAlign = 'center';
      ctx.fillText(tip, pillX + pillW / 2, pillY + pillH / 2 + 1);
    }
  }

  // Tall vertical M3 Expressive pill handle
  ctx.save();
  ctx.shadowColor = 'rgba(8, 4, 24, 0.52)';
  ctx.shadowBlur = 10;
  ctx.fillStyle = '#f5eeff';
  ctx.beginPath();
  ctx.roundRect(knobX - handleW / 2, cy - handleH / 2, handleW, handleH, handleW / 2);
  ctx.fill();
  ctx.restore();
}

function applyAnisotropicFiltering(gl: WebGL2RenderingContext, maxAniso = 8): void {
  const ext = gl.getExtension('EXT_texture_filter_anisotropic') as {
    TEXTURE_MAX_ANISOTROPY_EXT?: number;
    MAX_TEXTURE_MAX_ANISOTROPY_EXT?: number;
  } | null;
  if (ext?.TEXTURE_MAX_ANISOTROPY_EXT) {
    const hwMax = ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT
      ? Number(gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4)
      : 4;
    gl.texParameterf(
      gl.TEXTURE_2D,
      ext.TEXTURE_MAX_ANISOTROPY_EXT,
      Math.max(1, Math.min(maxAniso, hwMax || maxAniso)),
    );
  }
}

function createPanelTexture(gl: WebGL2RenderingContext): WebGLTexture {
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  applyAnisotropicFiltering(gl, 8);
  return tex;
}

function uploadCanvasToPanelTexture(
  gl: WebGL2RenderingContext,
  tex: WebGLTexture,
  canvas: HTMLCanvasElement,
  sizeCache?: Map<WebGLTexture, { w: number; h: number }>,
): void {
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  const prev = sizeCache?.get(tex);
  if (prev && prev.w === canvas.width && prev.h === canvas.height && canvas.width > 0 && canvas.height > 0) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
    sizeCache?.set(tex, { w: canvas.width, h: canvas.height });
  }
  gl.generateMipmap(gl.TEXTURE_2D);
}

export class SpatialRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly screenProgram: WebGLProgram;
  private readonly panelProgram: WebGLProgram;
  private readonly rayProgram: WebGLProgram;
  private readonly envProgram: WebGLProgram;
  private readonly jbuProgram: WebGLProgram;
  private readonly inpaintProgram: WebGLProgram;
  private readonly envAmbProgram: WebGLProgram;
  private readonly flowDownsampleProgram: WebGLProgram;
  private readonly flowProgram: WebGLProgram;
  private readonly easuProgram: WebGLProgram;
  private readonly bezelProgram: WebGLProgram;

  private readonly screenVao: WebGLVertexArrayObject;
  private readonly screenVbo: WebGLBuffer;
  private readonly screenEbo: WebGLBuffer;
  private readonly panelVao: WebGLVertexArrayObject;
  private readonly panelVbo: WebGLBuffer;
  private readonly rayVao: WebGLVertexArrayObject;
  private readonly rayVbo: WebGLBuffer;
  private readonly envVao: WebGLVertexArrayObject;
  private readonly envVbo: WebGLBuffer;

  private readonly screenIndexCount: number;
  private readonly colorTex: WebGLTexture;
  private readonly depthTex: WebGLTexture;
  private readonly prevDepthTex: WebGLTexture;
  private readonly envTex: WebGLTexture;
  private readonly guidedDepthTex: WebGLTexture;
  private readonly guidedDepthFbo: WebGLFramebuffer;
  private readonly bgInpaintTexA: WebGLTexture;
  private readonly bgInpaintFboA: WebGLFramebuffer;
  private readonly bgInpaintTexB: WebGLTexture;
  private readonly bgInpaintFboB: WebGLFramebuffer;
  private readonly envAmbTexA: WebGLTexture;
  private readonly envAmbFboA: WebGLFramebuffer;
  private readonly envAmbTexB: WebGLTexture;
  private readonly envAmbFboB: WebGLFramebuffer;
  private readonly flowRefTexA: WebGLTexture;
  private readonly flowRefFboA: WebGLFramebuffer;
  private readonly flowRefTexB: WebGLTexture;
  private readonly flowRefFboB: WebGLFramebuffer;
  private readonly flowLiveTex: WebGLTexture;
  private readonly flowLiveFbo: WebGLFramebuffer;
  private readonly flowFieldTex: WebGLTexture;
  private readonly flowFieldFbo: WebGLFramebuffer;
  private readonly srUpscaleTex: WebGLTexture;
  private readonly srUpscaleFbo: WebGLFramebuffer;
  private srUpscaleW = 0;
  private srUpscaleH = 0;
  private srUpscaleActive = false;
  private srUpscaleDirty = true;
  private srUpscaleMipmapped = false;
  private lastSrCropKey = '';
  private readonly renderTier: AdaptiveRenderTierConfig;
  private readonly platformKind: PlatformKind;
  private readonly hardwareConcurrency: number;
  private readonly maxTextureSize: number | undefined;
  private activeTier: RenderQualityTier;
  private activeSrPasses: 1 | 2;
  private activeLayer1Passes: 1 | 2;
  private activeJbuFastMode: boolean;
  private activeInpaintPasses: 1 | 2;
  private activeLayer0Fast: boolean;
  private activeLowEndSr: boolean;
  private activeEnableOpticalFlow: boolean;
  private activeLayer1SrTaps: 1 | 3 | 5;
  private activeDesktopMaxDpr: number;
  private activeJbuCrossfadeStepThresh: number;
  private activePreferDepth8: boolean;
  private activeInitialDepthMaxDim: number;
  private activeXrViewportScale = 1.0;
  private thermalEmaMs = RENDER_TIER_THRESHOLDS.defaultTargetFrameMs;
  private thermalDowngradeStreak = 0;
  private thermalRecoveryStreak = 0;
  private xrSteadyCadenceMs = 0;
  private xrSteadyCadenceCount = 0;
  private readonly guidedFboW: number;
  private readonly guidedFboH: number;
  private readonly inpaintFboW: number;
  private readonly inpaintFboH: number;
  private readonly srMaxTargetW: number;
  private readonly srMaxTargetH: number;
  private flowActiveIdx = 0;
  private flowPendingIdx = 1;
  private hasFlowRef = false;
  private hasFlowPending = false;
  private flowColorDirty = true;
  private flowPendingCapturedAtMs = 0;
  private flowRefCapturedAtMs = 0;
  private lastFlowActive = false;
  private envAmbReadIdx = 0;
  private envAmbSeeded = false;
  private envAmbSnapNext = true;
  private envAmbActiveFrames = 0;
  private envAmbLastUpdateMs = 0;
  private guidedBuffersDirty = true;
  private inpaintColorDirty = true;
  private lastGuidedLerp = -1;
  private lastInpaintLerp = -1;
  private lastGuidedCropKey = '';
  private readonly exitPanelTex: WebGLTexture;
  private readonly recenterPanelTex: WebGLTexture;
  private readonly dockBgPanelTex: WebGLTexture;
  private readonly reticleTex: WebGLTexture;
  private readonly prevPanelTex: WebGLTexture;
  private readonly backPanelTex: WebGLTexture;
  private readonly playPausePanelTex: WebGLTexture;
  private readonly fwdPanelTex: WebGLTexture;
  private readonly nextPanelTex: WebGLTexture;
  private readonly seekBarPanelTex: WebGLTexture;
  private readonly srModePanelTex: WebGLTexture;
  private readonly envModePanelTex: WebGLTexture;
  private readonly depthPresetPanelTex: WebGLTexture;
  private readonly depthMinusPanelTex: WebGLTexture;
  private readonly depthPlusPanelTex: WebGLTexture;
  private readonly depthFocusPanelTex: WebGLTexture;
  private readonly panelCanvas: HTMLCanvasElement;
  private readonly seekCanvas: HTMLCanvasElement;
  private readonly panelTexSizes = new Map<WebGLTexture, { w: number; h: number }>();
  private staticPanelsModeKey = '';
  private playPauseDirtyKey = '';
  private seekDirtyKey = '';
  private srModeDirtyKey = '';
  private envModeDirtyKey = '';
  private depthPresetDirtyKey = '';
  private depthFocusDirtyKey = '';
  private colorTexW = 0;
  private colorTexH = 0;
  private colorTexMipmapped = true;
  private depthTexW = 0;
  private depthTexH = 0;
  private depthTexIs16Bit = false;
  private r16fSupported: boolean | null = null;
  private prevDepthTexW = 0;
  private prevDepthTexH = 0;
  private prevDepthTexIs16Bit = false;
  private prevDepthBytes: Uint8Array | null = null;
  private lastDepthBytes: Uint8Array | null = null;
  private depthFloatScratch: Float32Array | null = null;
  private prevDepthFloatScratch: Float32Array | null = null;
  private lastDepthW = 0;
  private lastDepthH = 0;
  private depthTransitionStartMs = 0;
  private depthTransitionDurationMs = 0;
  private lastDesktopFovBounds: FovTangentBounds | null = null;
  private colorTexel = [1 / 1280, 1 / 720];

  private readonly projMat = new Float32Array(16);
  private readonly viewMat = new Float32Array(16);
  private readonly anchorModelMat = new Float32Array(16);
  private readonly skyRayMat = new Float32Array(9);
  private readonly rayScratch = new Float32Array(30);
  private cachedCssWidth = 0;
  private cachedCssHeight = 0;
  private hasObservedResize = false;
  private readonly resizeObserver: ResizeObserver | null = null;

  private readonly uScreenProj: WebGLUniformLocation | null;
  private readonly uScreenView: WebGLUniformLocation | null;
  private readonly uScreenModel: WebGLUniformLocation | null;
  private readonly uScreenSize: WebGLUniformLocation | null;
  private readonly uCropRect: WebGLUniformLocation | null;
  private readonly uScreenZ: WebGLUniformLocation | null;
  private readonly uDepthScale: WebGLUniformLocation | null;
  private readonly uConvergence: WebGLUniformLocation | null;
  private readonly uCurvature: WebGLUniformLocation | null;
  private readonly uPopOutScale: WebGLUniformLocation | null;
  private readonly uEdgeFeather: WebGLUniformLocation | null;
  private readonly uDepthBlend: WebGLUniformLocation | null;
  private readonly uDepthContrast: WebGLUniformLocation | null;
  private readonly uColorTexel: WebGLUniformLocation | null;
  private readonly uSrSharpen: WebGLUniformLocation | null;
  private readonly uNoMipPrefilter: WebGLUniformLocation | null;
  private readonly uPortalFeather: WebGLUniformLocation | null;
  private readonly uScreenBackdrop: WebGLUniformLocation | null;
  private readonly uArPassthrough: WebGLUniformLocation | null;
  private readonly uColorTexLoc: WebGLUniformLocation | null;
  private readonly uGuidedDepthTexLoc: WebGLUniformLocation | null;
  private readonly uBgInpaintTexLoc: WebGLUniformLocation | null;
  private readonly uLayerMode: WebGLUniformLocation | null;
  private readonly uGridStep: WebGLUniformLocation | null;
  private readonly uLayer0Fast: WebGLUniformLocation | null;
  private readonly uLowEndSr: WebGLUniformLocation | null;

  private readonly uJbuColorTexLoc: WebGLUniformLocation | null;
  private readonly uJbuDepthTexLoc: WebGLUniformLocation | null;
  private readonly uJbuPrevDepthTexLoc: WebGLUniformLocation | null;
  private readonly uJbuFlowTexLoc: WebGLUniformLocation | null;
  private readonly uJbuHasFlow: WebGLUniformLocation | null;
  private readonly uJbuMaxFlowUv: WebGLUniformLocation | null;
  private readonly uJbuDepthLerp: WebGLUniformLocation | null;
  private readonly uJbuDepthTexel: WebGLUniformLocation | null;
  private readonly uJbuCropRect: WebGLUniformLocation | null;
  private readonly uJbuColorMipLod: WebGLUniformLocation | null;
  private readonly uJbuFastMode: WebGLUniformLocation | null;

  private readonly uFlowDownColorTexLoc: WebGLUniformLocation | null;
  private readonly uFlowDownCropRect: WebGLUniformLocation | null;
  private readonly uFlowLiveTexLoc: WebGLUniformLocation | null;
  private readonly uFlowRefTexLoc: WebGLUniformLocation | null;
  private readonly uFlowTexel: WebGLUniformLocation | null;
  private readonly uEasuColorTexLoc: WebGLUniformLocation | null;
  private readonly uEasuCropRect: WebGLUniformLocation | null;
  private readonly uEasuSrcSize: WebGLUniformLocation | null;

  private readonly uInpaintSrcTexLoc: WebGLUniformLocation | null;
  private readonly uInpaintGuidedTexLoc: WebGLUniformLocation | null;
  private readonly uInpaintTexel: WebGLUniformLocation | null;
  private readonly uInpaintCropRect: WebGLUniformLocation | null;
  private readonly uInpaintPassIndex: WebGLUniformLocation | null;

  private readonly uPanelProj: WebGLUniformLocation | null;
  private readonly uPanelView: WebGLUniformLocation | null;
  private readonly uPanelModel: WebGLUniformLocation | null;
  private readonly uPanelOffset: WebGLUniformLocation | null;
  private readonly uPanelSize: WebGLUniformLocation | null;
  private readonly uPanelTexLoc: WebGLUniformLocation | null;
  private readonly uPanelHighlight: WebGLUniformLocation | null;

  private readonly uRayProj: WebGLUniformLocation | null;
  private readonly uRayView: WebGLUniformLocation | null;

  private readonly uEnvSkyRayMat: WebGLUniformLocation | null;
  private readonly uEnvTexLoc: WebGLUniformLocation | null;
  private readonly uEnvAmbTexLoc: WebGLUniformLocation | null;
  private readonly uEnvMode: WebGLUniformLocation | null;
  private readonly uEnvScreenForward: WebGLUniformLocation | null;
  private readonly uEnvEyeRelPos: WebGLUniformLocation | null;

  private readonly uAmbColorTexLoc: WebGLUniformLocation | null;
  private readonly uAmbPrevTexLoc: WebGLUniformLocation | null;
  private readonly uAmbCropRect: WebGLUniformLocation | null;
  private readonly uAmbAlpha: WebGLUniformLocation | null;
  private readonly uBezelProj: WebGLUniformLocation | null;
  private readonly uBezelView: WebGLUniformLocation | null;
  private readonly uBezelModel: WebGLUniformLocation | null;
  private readonly uBezelInnerHalf: WebGLUniformLocation | null;
  private readonly uBezelOuterHalf: WebGLUniformLocation | null;
  private readonly uBezelScreenZ: WebGLUniformLocation | null;

  private previewMode: PreviewMode;
  private depthScale: number;
  private curvature: number;
  private convergence: number;
  private comfortMode: boolean;
  private depthPreset: DepthPreset;
  private superResolution: SuperResolutionMode;
  private vrEnvironment: VrEnvironmentMode;
  private screenDistance: number;
  private cropRect: NormalizedRect;

  private mediaAspect = 16 / 9;
  private firstDepthAtMs: number | null = null;
  private depthTexel = [1 / 252, 1 / 140];

  private yaw = 0;
  private pitch = 0;
  private targetYaw = 0;
  private targetPitch = 0;
  private isDragging = false;
  private activePointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;

  private readonly gridCols: number;
  private readonly gridRows: number;
  private rafId: number | null = null;
  private xrSession: XRSession | null = null;
  private xrMode: XrSessionMode | null = null;
  private xrRefSpace: XRReferenceSpace | null = null;
  private xrAnchor: VrAnchor | null = null;
  private xrAnchorWasDefaultZero = false;
  private xrFramesPresented = 0;
  private hoverControlId: XrControlId | null = null;
  private seekHoverFrac: number | null = null;
  private hoverHitLocal: { x: number; y: number; z: number } | null = null;
  private lastHoverControl: {
    panel: XrControlPanel;
    u: number;
    atMs: number;
    source: XRInputSource | null;
  } | null = null;
  private xrWasBlurred = false;
  private xrBlurReturnUntilMs = 0;
  private xrBlurReturnFramesLeft = 0;
  private xrPreBlurPos: { x: number; y: number; z: number } | null = null;
  private xrPreBlurYaw: number | null = null;
  private lastXrViewerPos: { x: number; y: number; z: number } | null = null;
  private lastXrViewerYaw: number | null = null;
  private lastXrFrameTimeMs = -1;
  private hudVisible = true;
  private hudLastInteractionMs = 0;
  private wakeSuppressUntilMs = 0;
  private lastNativeSelectMs = -10000;
  private readonly wakeSuppressedSources = new WeakSet<XRInputSource>();
  private readonly selectStartHitBySource = new WeakMap<
    XRInputSource,
    { panel: XrControlPanel; u: number; atMs: number }
  >();
  private lastHoverBySource = new WeakMap<
    XRInputSource,
    { panel: XrControlPanel; u: number; atMs: number }
  >();
  private readonly prevGamepadButtons = new WeakMap<XRInputSource, boolean[]>();
  private stickSeekState = new WeakMap<XRInputSource, { dir: -1 | 0 | 1; nextRepeatMs: number }>();
  private videoHudState: XrVideoHudState = {
    hasVideo: false,
    paused: true,
    currentTime: 0,
    duration: 0,
    canSeek: false,
  };
  private cachedXrPanels: XrControlPanel[] = [];
  private cachedPanelsDist = -1;
  private cachedPanelsHasVideo = false;
  private controllerRays: Array<[number, number, number, number, number, number]> = [];
  private disposed = false;

  private readonly onBeforeFrame?: () => void;
  private readonly onXrStateChange?: (inXr: boolean, message?: string) => void;
  private readonly onExitRequested?: () => void;
  private readonly onVideoAction?: (action: XrVideoAction) => void;
  private readonly onDepthChange?: (patch: XrDepthChangePatch) => void;
  private readonly onSrModeChange?: (mode: SuperResolutionMode) => void;
  private readonly onVrEnvironmentChange?: (mode: VrEnvironmentMode) => void;
  private readonly onXrPoseUpdate?: (pose: XrAudioPose) => void;
  private readonly onXrVisibilityChange?: (state: 'visible' | 'visible-blurred' | 'hidden') => void;
  private readonly cleanupPointerListeners: () => void;

  constructor(options: SpatialRendererOptions) {
    this.canvas = options.canvas;
    this.previewMode = options.previewMode;
    this.depthScale = options.depthScale;
    this.curvature = options.curvature;
    this.convergence = options.convergence;
    this.comfortMode = options.comfortMode ?? false;
    this.depthPreset = options.depthPreset ?? 'portrait';
    this.superResolution = options.superResolution ?? 'gpu';
    this.vrEnvironment = options.vrEnvironment ?? 'ambient';
    this.screenDistance = options.screenDistance ?? 2.7;
    this.cropRect = options.cropRect ?? { x: 0, y: 0, width: 1, height: 1 };
    this.onBeforeFrame = options.onBeforeFrame;
    this.onXrStateChange = options.onXrStateChange;
    this.onExitRequested = options.onExitRequested;
    this.onVideoAction = options.onVideoAction;
    this.onDepthChange = options.onDepthChange;
    this.onSrModeChange = options.onSrModeChange;
    this.onVrEnvironmentChange = options.onVrEnvironmentChange;
    this.onXrPoseUpdate = options.onXrPoseUpdate;
    this.onXrVisibilityChange = options.onXrVisibilityChange;

    const { platform, hardwareConcurrency } = getPlatformRuntimeInfo();
    const isLowCpuCap =
      platform === 'android' || hardwareConcurrency <= RENDER_TIER_THRESHOLDS.lowCapabilityMaxCores;

    const gl =
      this.canvas.getContext('webgl2', {
        alpha: true,
        antialias: !isLowCpuCap,
        powerPreference: 'high-performance',
        xrCompatible: true,
      }) ??
      this.canvas.getContext('webgl2', {
        alpha: true,
        antialias: !isLowCpuCap,
      });
    if (!gl) {
      throw new Error('WebGL2 context unavailable');
    }
    this.gl = gl;
    const maxTexParam = Number(
      typeof gl.MAX_TEXTURE_SIZE === 'number' ? gl.getParameter(gl.MAX_TEXTURE_SIZE) : NaN,
    );
    this.platformKind = platform;
    this.hardwareConcurrency = hardwareConcurrency;
    this.maxTextureSize = Number.isFinite(maxTexParam) && maxTexParam >= 256 ? maxTexParam : undefined;
    this.renderTier = computeAdaptiveRenderTier({
      platform,
      hardwareConcurrency,
      maxTextureSize: this.maxTextureSize,
    });
    this.activeTier = this.renderTier.tier;
    this.activeSrPasses = this.renderTier.srPasses;
    this.activeLayer1Passes = this.renderTier.layer1Passes;
    this.activeJbuFastMode = this.renderTier.jbuFastMode;
    this.activeInpaintPasses = this.renderTier.inpaintPasses;
    this.activeLayer0Fast = this.renderTier.layer0FastPath;
    this.activeLowEndSr = this.renderTier.layer1FastSr;
    this.activeEnableOpticalFlow = this.renderTier.enableOpticalFlow;
    this.activeLayer1SrTaps = this.renderTier.layer1SrTaps;
    this.activeDesktopMaxDpr = this.renderTier.desktopMaxDpr;
    this.activeJbuCrossfadeStepThresh = this.renderTier.jbuCrossfadeStepThresh;
    this.activePreferDepth8 = this.renderTier.preferDepth8;
    this.activeInitialDepthMaxDim = this.renderTier.initialDepthMaxDim;
    this.activeXrViewportScale = this.renderTier.xrViewportScale;
    this.gridCols = this.renderTier.meshCols;
    this.gridRows = this.renderTier.meshRows;
    this.guidedFboW = this.renderTier.guidedFboW;
    this.guidedFboH = this.renderTier.guidedFboH;
    this.inpaintFboW = this.renderTier.inpaintFboW;
    this.inpaintFboH = this.renderTier.inpaintFboH;
    this.srMaxTargetW = this.renderTier.srMaxTargetW;
    this.srMaxTargetH = this.renderTier.srMaxTargetH;

    this.screenProgram = linkProgram(gl, SCREEN_VERT, SCREEN_FRAG);
    this.panelProgram = linkProgram(gl, PANEL_VERT, PANEL_FRAG);
    this.rayProgram = linkProgram(gl, RAY_VERT, RAY_FRAG);
    this.envProgram = linkProgram(gl, ENV_VERT, ENV_FRAG);
    this.jbuProgram = linkProgram(gl, FULLSCREEN_UV_VERT, JBU_GUIDED_DEPTH_FRAG);
    this.inpaintProgram = linkProgram(gl, FULLSCREEN_UV_VERT, BG_INPAINT_FRAG);
    this.envAmbProgram = linkProgram(gl, FULLSCREEN_UV_VERT, ENV_AMB_EMA_FRAG);
    this.flowDownsampleProgram = linkProgram(gl, FULLSCREEN_UV_VERT, FLOW_DOWNSAMPLE_FRAG);
    this.flowProgram = linkProgram(gl, FULLSCREEN_UV_VERT, COARSE_FLOW_FRAG);
    this.easuProgram = linkProgram(gl, FULLSCREEN_UV_VERT, EASU_UPSCALER_FRAG);
    this.bezelProgram = linkProgram(gl, BEZEL_VERT, BEZEL_FRAG);

    this.uScreenProj = gl.getUniformLocation(this.screenProgram, 'uProj');
    this.uScreenView = gl.getUniformLocation(this.screenProgram, 'uView');
    this.uScreenModel = gl.getUniformLocation(this.screenProgram, 'uModel');
    this.uScreenSize = gl.getUniformLocation(this.screenProgram, 'uScreenSize');
    this.uCropRect = gl.getUniformLocation(this.screenProgram, 'uCropRect');
    this.uScreenZ = gl.getUniformLocation(this.screenProgram, 'uScreenZ');
    this.uDepthScale = gl.getUniformLocation(this.screenProgram, 'uDepthScale');
    this.uConvergence = gl.getUniformLocation(this.screenProgram, 'uConvergence');
    this.uCurvature = gl.getUniformLocation(this.screenProgram, 'uCurvature');
    this.uPopOutScale = gl.getUniformLocation(this.screenProgram, 'uPopOutScale');
    this.uEdgeFeather = gl.getUniformLocation(this.screenProgram, 'uEdgeFeather');
    this.uDepthBlend = gl.getUniformLocation(this.screenProgram, 'uDepthBlend');
    this.uDepthContrast = gl.getUniformLocation(this.screenProgram, 'uDepthContrast');
    this.uColorTexel = gl.getUniformLocation(this.screenProgram, 'uColorTexel');
    this.uSrSharpen = gl.getUniformLocation(this.screenProgram, 'uSrSharpen');
    this.uNoMipPrefilter = gl.getUniformLocation(this.screenProgram, 'uNoMipPrefilter');
    this.uPortalFeather = gl.getUniformLocation(this.screenProgram, 'uPortalFeather');
    this.uScreenBackdrop = gl.getUniformLocation(this.screenProgram, 'uBackdropColor');
    this.uArPassthrough = gl.getUniformLocation(this.screenProgram, 'uArPassthrough');
    this.uColorTexLoc = gl.getUniformLocation(this.screenProgram, 'uColorTex');
    this.uGuidedDepthTexLoc = gl.getUniformLocation(this.screenProgram, 'uGuidedDepthTex');
    this.uBgInpaintTexLoc = gl.getUniformLocation(this.screenProgram, 'uBgInpaintTex');
    this.uLayerMode = gl.getUniformLocation(this.screenProgram, 'uLayerMode');
    this.uGridStep = gl.getUniformLocation(this.screenProgram, 'uGridStep');
    this.uLayer0Fast = gl.getUniformLocation(this.screenProgram, 'uLayer0Fast');
    this.uLowEndSr = gl.getUniformLocation(this.screenProgram, 'uLowEndSr');

    this.uJbuColorTexLoc = gl.getUniformLocation(this.jbuProgram, 'uColorTex');
    this.uJbuDepthTexLoc = gl.getUniformLocation(this.jbuProgram, 'uDepthTex');
    this.uJbuPrevDepthTexLoc = gl.getUniformLocation(this.jbuProgram, 'uPrevDepthTex');
    this.uJbuFlowTexLoc = gl.getUniformLocation(this.jbuProgram, 'uFlowTex');
    this.uJbuHasFlow = gl.getUniformLocation(this.jbuProgram, 'uHasFlow');
    this.uJbuMaxFlowUv = gl.getUniformLocation(this.jbuProgram, 'uMaxFlowUv');
    this.uJbuDepthLerp = gl.getUniformLocation(this.jbuProgram, 'uDepthLerp');
    this.uJbuDepthTexel = gl.getUniformLocation(this.jbuProgram, 'uDepthTexel');
    this.uJbuCropRect = gl.getUniformLocation(this.jbuProgram, 'uCropRect');
    this.uJbuColorMipLod = gl.getUniformLocation(this.jbuProgram, 'uColorMipLod');
    this.uJbuFastMode = gl.getUniformLocation(this.jbuProgram, 'uJbuFastMode');

    this.uFlowDownColorTexLoc = gl.getUniformLocation(this.flowDownsampleProgram, 'uColorTex');
    this.uFlowDownCropRect = gl.getUniformLocation(this.flowDownsampleProgram, 'uCropRect');
    this.uFlowLiveTexLoc = gl.getUniformLocation(this.flowProgram, 'uLiveTex');
    this.uFlowRefTexLoc = gl.getUniformLocation(this.flowProgram, 'uRefTex');
    this.uFlowTexel = gl.getUniformLocation(this.flowProgram, 'uFlowTexel');

    this.uEasuColorTexLoc = gl.getUniformLocation(this.easuProgram, 'uColorTex');
    this.uEasuCropRect = gl.getUniformLocation(this.easuProgram, 'uCropRect');
    this.uEasuSrcSize = gl.getUniformLocation(this.easuProgram, 'uSrcSize');

    this.uInpaintSrcTexLoc = gl.getUniformLocation(this.inpaintProgram, 'uSrcTex');
    this.uInpaintGuidedTexLoc = gl.getUniformLocation(this.inpaintProgram, 'uGuidedDepthTex');
    this.uInpaintTexel = gl.getUniformLocation(this.inpaintProgram, 'uTexel');
    this.uInpaintCropRect = gl.getUniformLocation(this.inpaintProgram, 'uCropRect');
    this.uInpaintPassIndex = gl.getUniformLocation(this.inpaintProgram, 'uPassIndex');

    this.uPanelProj = gl.getUniformLocation(this.panelProgram, 'uProj');
    this.uPanelView = gl.getUniformLocation(this.panelProgram, 'uView');
    this.uPanelModel = gl.getUniformLocation(this.panelProgram, 'uModel');
    this.uPanelOffset = gl.getUniformLocation(this.panelProgram, 'uOffset');
    this.uPanelSize = gl.getUniformLocation(this.panelProgram, 'uPanelSize');
    this.uPanelTexLoc = gl.getUniformLocation(this.panelProgram, 'uPanelTex');
    this.uPanelHighlight = gl.getUniformLocation(this.panelProgram, 'uHighlight');

    this.uRayProj = gl.getUniformLocation(this.rayProgram, 'uProj');
    this.uRayView = gl.getUniformLocation(this.rayProgram, 'uView');

    this.uEnvSkyRayMat = gl.getUniformLocation(this.envProgram, 'uSkyRayMat');
    this.uEnvTexLoc = gl.getUniformLocation(this.envProgram, 'uEnvTex');
    this.uEnvAmbTexLoc = gl.getUniformLocation(this.envProgram, 'uAmbTex');
    this.uEnvMode = gl.getUniformLocation(this.envProgram, 'uEnvMode');
    this.uEnvScreenForward = gl.getUniformLocation(this.envProgram, 'uScreenForward');
    this.uEnvEyeRelPos = gl.getUniformLocation(this.envProgram, 'uEyeRelPos');

    this.uAmbColorTexLoc = gl.getUniformLocation(this.envAmbProgram, 'uColorTex');
    this.uAmbPrevTexLoc = gl.getUniformLocation(this.envAmbProgram, 'uPrevAmbTex');
    this.uAmbCropRect = gl.getUniformLocation(this.envAmbProgram, 'uCropRect');
    this.uAmbAlpha = gl.getUniformLocation(this.envAmbProgram, 'uAmbAlpha');

    this.uBezelProj = gl.getUniformLocation(this.bezelProgram, 'uProj');
    this.uBezelView = gl.getUniformLocation(this.bezelProgram, 'uView');
    this.uBezelModel = gl.getUniformLocation(this.bezelProgram, 'uModel');
    this.uBezelInnerHalf = gl.getUniformLocation(this.bezelProgram, 'uInnerHalf');
    this.uBezelOuterHalf = gl.getUniformLocation(this.bezelProgram, 'uOuterHalf');
    this.uBezelScreenZ = gl.getUniformLocation(this.bezelProgram, 'uScreenZ');

    const { vao, vbo, ebo, indexCount } = this.createScreenMesh(gl);
    this.screenVao = vao;
    this.screenVbo = vbo;
    this.screenEbo = ebo;
    this.screenIndexCount = indexCount;
    const panelMesh = this.createPanelMesh(gl);
    this.panelVao = panelMesh.vao;
    this.panelVbo = panelMesh.vbo;
    const { rayVao, rayVbo } = this.createRayMesh(gl);
    this.rayVao = rayVao;
    this.rayVbo = rayVbo;
    const envMesh = this.createEnvMesh(gl);
    this.envVao = envMesh.vao;
    this.envVbo = envMesh.vbo;

    this.colorTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    // Trilinear mipmapping + 8x anisotropic filtering eliminates sub-pixel aliasing shimmer
    // when high-resolution 1080p/4K video moves smoothly under 6DoF head motion.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    applyAnisotropicFiltering(gl, 8);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      2,
      2,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([15, 23, 42, 255, 15, 23, 42, 255, 15, 23, 42, 255, 15, 23, 42, 255]),
    );
    gl.generateMipmap(gl.TEXTURE_2D);

    this.depthTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.R8,
      2,
      2,
      0,
      gl.RED,
      gl.UNSIGNED_BYTE,
      new Uint8Array([128, 128, 128, 128]),
    );

    this.panelCanvas = document.createElement('canvas');
    this.seekCanvas = document.createElement('canvas');
    this.recenterPanelTex = createPanelTexture(gl);
    this.exitPanelTex = createPanelTexture(gl);
    this.dockBgPanelTex = createPanelTexture(gl);
    this.reticleTex = createPanelTexture(gl);
    drawReticleOnCanvas(this.panelCanvas);
    uploadCanvasToPanelTexture(gl, this.reticleTex, this.panelCanvas);
    this.prevPanelTex = createPanelTexture(gl);
    this.backPanelTex = createPanelTexture(gl);
    this.playPausePanelTex = createPanelTexture(gl);
    this.fwdPanelTex = createPanelTexture(gl);
    this.nextPanelTex = createPanelTexture(gl);
    this.seekBarPanelTex = createPanelTexture(gl);
    this.srModePanelTex = createPanelTexture(gl);
    this.envModePanelTex = createPanelTexture(gl);
    this.depthPresetPanelTex = createPanelTexture(gl);
    this.depthMinusPanelTex = createPanelTexture(gl);
    this.depthPlusPanelTex = createPanelTexture(gl);
    this.depthFocusPanelTex = createPanelTexture(gl);
    this.prevDepthTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0 + 3);
    gl.bindTexture(gl.TEXTURE_2D, this.prevDepthTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.R8,
      2,
      2,
      0,
      gl.RED,
      gl.UNSIGNED_BYTE,
      new Uint8Array([128, 128, 128, 128]),
    );

    // Packaged 4K CC0 Venice Sunrise piazza & lagoon IBL on dedicated TEXTURE4 (instant
    // matching sunrise fallback, upgraded asynchronously to 4096x2048 assets/venice_sunrise_ibl.jpg).
    this.envTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0 + 4);
    gl.bindTexture(gl.TEXTURE_2D, this.envTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      64,
      32,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      generateFallbackIblRgba(64, 32),
    );
    gl.generateMipmap(gl.TEXTURE_2D);
    void loadPackagedIblImage().then((img) => {
      if (!img || this.disposed) {
        return;
      }
      gl.activeTexture(gl.TEXTURE0 + 4);
      gl.bindTexture(gl.TEXTURE_2D, this.envTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.generateMipmap(gl.TEXTURE_2D);
    });

    // Dedicated offscreen FBOs:
    // - Pass A (`guidedDepthTex`, TEXTURE5) renders at 1024x576 in 16-bit RGBA16F when the
    //   GPU supports half-float FBO rendering (preserving full 16-bit R16F depth smoothness
    //   with zero 8-bit quantization banding on curved faces & angled walls), falling back
    //   transparently to RGBA8 otherwise.
    // - Pass B1/B2 (`bgInpaintTexA/B`, TEXTURE6 -> TEXTURE7) render 8-bit RGB disocclusion
    //   fill at 512x288 for fast >5% screen-width propagation.
    const glRendererStr =
      typeof gl.RENDERER === 'number' && typeof gl.getParameter === 'function'
        ? String(gl.getParameter(gl.RENDERER) ?? '')
        : '';
    const isSoftwareRenderer = /swiftshader|llvmpipe|software|basic render/i.test(glRendererStr);
    const canRenderHalfFloat = Boolean(
      !isSoftwareRenderer &&
        typeof gl.RGBA16F === 'number' &&
        typeof gl.HALF_FLOAT === 'number' &&
        typeof gl.getExtension === 'function' &&
        (gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float')),
    );
    const createOffscreenTarget = (
      unit: number,
      fboW: number,
      fboH: number,
      preferHalfFloat = false,
    ): { tex: WebGLTexture; fbo: WebGLFramebuffer; isHalfFloat: boolean } => {
      const tex = gl.createTexture()!;
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      const fbo = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      let isHalfFloat = false;
      if (preferHalfFloat && canRenderHalfFloat) {
        if (typeof gl.getError === 'function') gl.getError();
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, fboW, fboH, 0, gl.RGBA, gl.HALF_FLOAT, null);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        const err = typeof gl.getError === 'function' ? gl.getError() : gl.NO_ERROR;
        const status =
          typeof gl.checkFramebufferStatus === 'function'
            ? gl.checkFramebufferStatus(gl.FRAMEBUFFER)
            : gl.FRAMEBUFFER_COMPLETE;
        if (err === gl.NO_ERROR && status === gl.FRAMEBUFFER_COMPLETE) {
          isHalfFloat = true;
        }
      }
      if (!isHalfFloat) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, fboW, fboH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return { tex, fbo, isHalfFloat };
    };
    const guidedTarget = createOffscreenTarget(
      5,
      this.guidedFboW,
      this.guidedFboH,
      this.renderTier.guidedFormat === 'rgba16f',
    );
    this.guidedDepthTex = guidedTarget.tex;
    this.guidedDepthFbo = guidedTarget.fbo;
    const bgTargetA = createOffscreenTarget(
      6,
      this.renderTier.inpaintPasses === 2 ? this.inpaintFboW : 1,
      this.renderTier.inpaintPasses === 2 ? this.inpaintFboH : 1,
      false,
    );
    this.bgInpaintTexA = bgTargetA.tex;
    this.bgInpaintFboA = bgTargetA.fbo;
    const bgTargetB = createOffscreenTarget(7, this.inpaintFboW, this.inpaintFboH, false);
    this.bgInpaintTexB = bgTargetB.tex;
    this.bgInpaintFboB = bgTargetB.fbo;

    // Tiny 16x8 ping-pong ambient mood buffers (TEXTURE8 <-> TEXTURE9) initialized to calm
    // slate so Adaptive Ambient Mood starts serene immediately before first video upload.
    const initAmbPixels = new Uint8Array(ENV_AMB_W * ENV_AMB_H * 4);
    for (let i = 0; i < initAmbPixels.length; i += 4) {
      initAmbPixels[i] = 28;
      initAmbPixels[i + 1] = 34;
      initAmbPixels[i + 2] = 48;
      initAmbPixels[i + 3] = 255;
    }
    const createAmbTarget = (unit: number): { tex: WebGLTexture; fbo: WebGLFramebuffer } => {
      const tex = gl.createTexture()!;
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        ENV_AMB_W,
        ENV_AMB_H,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        initAmbPixels,
      );
      const fbo = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return { tex, fbo };
    };
    const ambA = createAmbTarget(8);
    this.envAmbTexA = ambA.tex;
    this.envAmbFboA = ambA.fbo;
    const ambB = createAmbTarget(9);
    this.envAmbTexB = ambB.tex;
    this.envAmbFboB = ambB.fbo;

    // 128x72 GPU optical-flow buffers (TEXTURE10..13) for 90Hz moving-subject depth advection
    // (1x1 dummy targets when disabled on low tier).
    const flowW = this.renderTier.enableOpticalFlow ? FLOW_FBO_W : 1;
    const flowH = this.renderTier.enableOpticalFlow ? FLOW_FBO_H : 1;
    const flowRefA = createOffscreenTarget(10, flowW, flowH, false);
    this.flowRefTexA = flowRefA.tex;
    this.flowRefFboA = flowRefA.fbo;
    const flowRefB = createOffscreenTarget(11, flowW, flowH, false);
    this.flowRefTexB = flowRefB.tex;
    this.flowRefFboB = flowRefB.fbo;
    const flowLive = createOffscreenTarget(12, flowW, flowH, false);
    this.flowLiveTex = flowLive.tex;
    this.flowLiveFbo = flowLive.fbo;
    const flowField = createOffscreenTarget(13, flowW, flowH, false);
    this.flowFieldTex = flowField.tex;
    this.flowFieldFbo = flowField.fbo;

    // On-demand HD offscreen FBO (TEXTURE14) for 2-pass WebGL2 5-tap Catmull-Rom upscaling
    // of sub-HD (360p/480p/540p/720p) video/images; uses LINEAR (no mipmap box-blur!) and
    // Pass-1 1080p Catmull-Rom FBO (TEXTURE14): starts with fast zero-flush gl.LINEAR for
    // 90Hz WebXR (2160x2160 eyes never minify 1080p!) and switches to LINEAR_MIPMAP_LINEAR
    // automatically ONLY when a desktop/SBS view minifies below 85% width.
    this.srUpscaleTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0 + 14);
    gl.bindTexture(gl.TEXTURE_2D, this.srUpscaleTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    applyAnisotropicFiltering(gl, 8);
    this.srUpscaleFbo = gl.createFramebuffer()!;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);

    this.cachedCssWidth = this.canvas.clientWidth;
    this.cachedCssHeight = this.canvas.clientHeight;
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const box = entry.contentRect;
          if (box.width > 0 && box.height > 0) {
            this.cachedCssWidth = box.width;
            this.cachedCssHeight = box.height;
            this.hasObservedResize = true;
          }
        }
      });
      this.resizeObserver.observe(this.canvas);
    }

    this.cleanupPointerListeners = this.attachPointerOrbit();
    this.startDesktopLoop();
  }

  private createScreenMesh(gl: WebGL2RenderingContext): {
    vao: WebGLVertexArrayObject;
    vbo: WebGLBuffer;
    ebo: WebGLBuffer;
    indexCount: number;
  } {
    const cols = this.gridCols;
    const rows = this.gridRows;
    const vertCount = (cols + 1) * (rows + 1);
    const uvs = new Float32Array(vertCount * 2);
    let ptr = 0;
    for (let y = 0; y <= rows; y++) {
      const v = y / rows;
      for (let x = 0; x <= cols; x++) {
        uvs[ptr++] = x / cols;
        uvs[ptr++] = v;
      }
    }

    const indices = new Uint16Array(cols * rows * 6);
    let iPtr = 0;
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const i0 = y * (cols + 1) + x;
        const i1 = i0 + 1;
        const i2 = i0 + (cols + 1);
        const i3 = i2 + 1;
        if (((x + y) & 1) === 0) {
          indices[iPtr++] = i0;
          indices[iPtr++] = i2;
          indices[iPtr++] = i1;
          indices[iPtr++] = i1;
          indices[iPtr++] = i2;
          indices[iPtr++] = i3;
        } else {
          indices[iPtr++] = i0;
          indices[iPtr++] = i2;
          indices[iPtr++] = i3;
          indices[iPtr++] = i0;
          indices[iPtr++] = i3;
          indices[iPtr++] = i1;
        }
      }
    }

    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);

    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const ebo = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    gl.bindVertexArray(null);
    return { vao, vbo, ebo, indexCount: indices.length };
  }

  private createPanelMesh(gl: WebGL2RenderingContext): {
    vao: WebGLVertexArrayObject;
    vbo: WebGLBuffer;
  } {
    const verts = new Float32Array([-0.5, -0.5, 0, 1, 0.5, -0.5, 1, 1, -0.5, 0.5, 0, 0, 0.5, 0.5, 1, 0]);
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 8);
    gl.bindVertexArray(null);
    return { vao, vbo };
  }

  private createEnvMesh(gl: WebGL2RenderingContext): {
    vao: WebGLVertexArrayObject;
    vbo: WebGLBuffer;
  } {
    // Fullscreen triangle covering NDC [-1, 1] x [-1, 1] with an explicit VBO
    // so every WebGL2/ANGLE/Vulkan driver renders full 360-degree coverage reliably.
    const verts = new Float32Array([-1, -1, 3, -1, -1, 3]);
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return { vao, vbo };
  }

  private createRayMesh(gl: WebGL2RenderingContext): {
    rayVao: WebGLVertexArrayObject;
    rayVbo: WebGLBuffer;
  } {
    const rayVao = gl.createVertexArray()!;
    gl.bindVertexArray(rayVao);
    const rayVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, rayVbo);
    gl.bufferData(gl.ARRAY_BUFFER, 30 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
    gl.bindVertexArray(null);
    return { rayVao, rayVbo };
  }

  private attachPointerOrbit(): () => void {
    const onDown = (e: PointerEvent) => {
      if (this.activePointerId !== null) {
        return;
      }
      this.activePointerId = e.pointerId;
      this.isDragging = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unsupported in emulated environments.
      }
    };
    const onMove = (e: PointerEvent) => {
      if (this.isDragging) {
        if (this.activePointerId !== null && e.pointerId !== this.activePointerId) {
          return;
        }
        const dx = e.clientX - this.lastPointerX;
        const dy = e.clientY - this.lastPointerY;
        this.lastPointerX = e.clientX;
        this.lastPointerY = e.clientY;
        this.targetYaw = Math.max(-0.28, Math.min(0.28, this.targetYaw + dx * 0.0022));
        this.targetPitch = Math.max(-0.18, Math.min(0.18, this.targetPitch - dy * 0.0022));
      } else if (e.pointerType === 'mouse' || !e.pointerType) {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const nx = (e.clientX - rect.left) / rect.width - 0.5;
          const ny = (e.clientY - rect.top) / rect.height - 0.5;
          this.targetYaw = nx * 0.12;
          this.targetPitch = -ny * 0.08;
        }
      }
    };
    const onUp = (e: PointerEvent) => {
      if (this.activePointerId === null || e.pointerId === this.activePointerId) {
        this.isDragging = false;
        this.activePointerId = null;
        try {
          if (this.canvas.hasPointerCapture(e.pointerId)) {
            this.canvas.releasePointerCapture(e.pointerId);
          }
        } catch {
          // Ignore release failures.
        }
      }
    };
    this.canvas.addEventListener('pointerdown', onDown);
    this.canvas.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
    return () => {
      this.canvas.removeEventListener('pointerdown', onDown);
      this.canvas.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
    };
  }

  public updateColorTexture(source: TexImageSource, width: number, height: number): void {
    if (this.disposed || width <= 0 || height <= 0) {
      return;
    }
    const texSpan = traceStart('AS:gl.updateColorTexture', 'AutoSpatializer: Renderer');
    const croppedW = width * this.cropRect.width;
    const croppedH = height * this.cropRect.height;
    this.mediaAspect = Math.max(0.25, Math.min(4, croppedW / Math.max(1, croppedH)));

    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    const subImage = this.colorTexW === width && this.colorTexH === height;
    if (subImage) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      this.colorTexW = width;
      this.colorTexH = height;
    }
    // Skip expensive mipmap flushes on <= 1080p live WebXR frames (and <= 1080p low-tier frames).
    const wantColorMips =
      this.activeTier === 'low'
        ? width > 1920 || height > 1920
        : !this.xrSession || width > 2048 || height > 2048;
    if (wantColorMips !== this.colorTexMipmapped) {
      gl.texParameteri(
        gl.TEXTURE_2D,
        gl.TEXTURE_MIN_FILTER,
        wantColorMips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR,
      );
      this.colorTexMipmapped = wantColorMips;
    }
    if (wantColorMips) {
      gl.generateMipmap(gl.TEXTURE_2D);
    }
    this.colorTexel = [1 / width, 1 / height];
    this.guidedBuffersDirty = true;
    this.inpaintColorDirty = true;
    this.flowColorDirty = true;
    this.srUpscaleDirty = true;
    if (!this.envAmbSeeded) {
      this.envAmbSeeded = true;
      this.envAmbSnapNext = true;
      this.envAmbActiveFrames = 1;
    } else {
      this.envAmbActiveFrames = 45;
    }
    if (texSpan) {
      traceEnd(texSpan, [
        ['width', width],
        ['height', height],
        ['subImage', subImage],
      ]);
    }
  }

  public updateDepthMap(
    depth: Uint8Array,
    width: number,
    height: number,
    transitionMs = 0,
    options?: { sceneCut?: boolean; commitRefSnapshot?: boolean },
  ): void {
    if (this.disposed || width <= 0 || height <= 0) {
      return;
    }
    const depthSpan = traceStart('AS:gl.updateDepthMap', 'AutoSpatializer: Renderer');
    const gl = this.gl;
    const pixelCount = width * height;
    let is16Bit =
      depth.length === pixelCount * 2 && typeof gl.R16F === 'number' && this.r16fSupported !== false;
    const uploadDepthTex = (
      unit: number,
      tex: WebGLTexture,
      bytes: Uint8Array,
      existingW: number,
      existingH: number,
      existing16Bit: boolean,
      scratch: Float32Array | null,
    ): { subImage: boolean; nextScratch: Float32Array | null } => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      const canSub = existingW === width && existingH === height && existing16Bit === is16Bit;
      if (is16Bit) {
        const f32 =
          scratch && scratch.length >= pixelCount
            ? scratch.subarray(0, pixelCount)
            : new Float32Array(pixelCount);
        unpackDepth16ToFloat32(bytes, f32);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        if (canSub) {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RED, gl.FLOAT, f32);
        } else {
          if (this.r16fSupported === null && typeof gl.getError === 'function') {
            gl.getError();
          }
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, width, height, 0, gl.RED, gl.FLOAT, f32);
          if (this.r16fSupported === null && typeof gl.getError === 'function') {
            const err = gl.getError();
            if (err !== gl.NO_ERROR) {
              this.r16fSupported = false;
              is16Bit = false;
              const fallbackU8 = new Uint8Array(pixelCount);
              for (let i = 0; i < pixelCount; i++) {
                fallbackU8[i] = bytes[i * 2];
              }
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
              gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, width, height, 0, gl.RED, gl.UNSIGNED_BYTE, fallbackU8);
              return { subImage: false, nextScratch: scratch };
            }
            this.r16fSupported = true;
          }
        }
        return {
          subImage: canSub,
          nextScratch: scratch && scratch.length >= pixelCount ? scratch : f32,
        };
      }
      const uploadBytes =
        bytes.length === pixelCount * 2
          ? (() => {
              const u8 = new Uint8Array(pixelCount);
              for (let i = 0; i < pixelCount; i++) u8[i] = bytes[i * 2];
              return u8;
            })()
          : bytes;
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      if (canSub) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RED, gl.UNSIGNED_BYTE, uploadBytes);
      } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, width, height, 0, gl.RED, gl.UNSIGNED_BYTE, uploadBytes);
      }
      return { subImage: canSub, nextScratch: scratch };
    };

    let useTransition = false;
    if (
      !options?.sceneCut &&
      transitionMs > 0 &&
      this.lastDepthBytes &&
      this.lastDepthW === width &&
      this.lastDepthH === height &&
      this.lastDepthBytes.length === depth.length
    ) {
      const byteStep = is16Bit ? 2 : 1;
      const stride = Math.max(1, (pixelCount / 256) | 0) * byteStep;
      let diffSum = 0;
      let diffN = 0;
      for (let i = 0; i < depth.length; i += stride) {
        diffSum += Math.abs(depth[i] - this.lastDepthBytes[i]);
        diffN++;
      }
      const mad = diffN > 0 ? diffSum / diffN : 0;
      useTransition = mad <= 30;
    }

    if (useTransition && this.lastDepthBytes) {
      // Evaluate the exact currently-displayed depth lerp so rapid overlapping depth
      // updates remain C0-continuous with zero backward/forward depth snaps.
      let activeLerp = 1.0;
      if (this.depthTransitionDurationMs > 0) {
        const elapsed = performance.now() - this.depthTransitionStartMs;
        activeLerp = evaluateDepthTransitionEase(elapsed / this.depthTransitionDurationMs);
      }
      this.prevDepthBytes = is16Bit
        ? computeContinuousTransitionStart16(
            this.prevDepthBytes,
            this.lastDepthBytes,
            activeLerp,
            this.prevDepthBytes ?? undefined,
          )
        : computeContinuousTransitionStart(
            this.prevDepthBytes,
            this.lastDepthBytes,
            activeLerp,
            this.prevDepthBytes ?? undefined,
          );
      const prevUp = uploadDepthTex(
        3,
        this.prevDepthTex,
        this.prevDepthBytes,
        this.prevDepthTexW,
        this.prevDepthTexH,
        this.prevDepthTexIs16Bit,
        this.prevDepthFloatScratch,
      );
      this.prevDepthFloatScratch = prevUp.nextScratch;
      this.prevDepthTexW = width;
      this.prevDepthTexH = height;
      this.prevDepthTexIs16Bit = is16Bit;
      this.depthTransitionStartMs = performance.now();
      this.depthTransitionDurationMs = transitionMs;
    } else {
      this.depthTransitionDurationMs = 0;
      this.lastGuidedLerp = -1;
      if (!this.prevDepthBytes || this.prevDepthBytes.length !== depth.length) {
        this.prevDepthBytes = new Uint8Array(depth);
      } else {
        this.prevDepthBytes.set(depth);
      }
    }

    const curUp = uploadDepthTex(
      1,
      this.depthTex,
      depth,
      this.depthTexW,
      this.depthTexH,
      this.depthTexIs16Bit,
      this.depthFloatScratch,
    );
    this.depthFloatScratch = curUp.nextScratch;
    this.depthTexW = width;
    this.depthTexH = height;
    this.depthTexIs16Bit = is16Bit;
    const subImage = curUp.subImage;

    if (!this.lastDepthBytes || this.lastDepthBytes.length !== depth.length) {
      this.lastDepthBytes = new Uint8Array(depth);
    } else {
      this.lastDepthBytes.set(depth);
    }
    this.lastDepthW = width;
    this.lastDepthH = height;
    if (options?.commitRefSnapshot && this.hasFlowPending) {
      this.flowActiveIdx = this.flowPendingIdx;
      this.flowPendingIdx ^= 1;
      this.hasFlowPending = false;
      this.hasFlowRef = !options.sceneCut;
      this.flowRefCapturedAtMs = options.sceneCut ? 0 : this.flowPendingCapturedAtMs || performance.now();
      this.flowPendingCapturedAtMs = 0;
      this.flowColorDirty = true;
    } else if (options?.sceneCut) {
      this.hasFlowRef = false;
      this.flowRefCapturedAtMs = 0;
    }

    this.depthTexel = [1 / width, 1 / height];
    this.guidedBuffersDirty = true;
    this.inpaintColorDirty = true;
    if (this.firstDepthAtMs === null) {
      this.firstDepthAtMs = performance.now();
    }
    if (depthSpan) {
      traceEnd(depthSpan, [
        ['width', width],
        ['height', height],
        ['subImage', subImage],
        ['is16Bit', is16Bit],
      ]);
    }
  }

  /**
   * Immediately clears cached depth textures & crossfade state back to neutral (`0.5`)
   * on video switches or timeline seeks so previous-video/timestamp silhouettes never
   * linger as residual 3D ghosts while the next depth frame computes.
   */
  public resetDepthState(): void {
    if (this.disposed) {
      return;
    }
    const gl = this.gl;
    const neutral = new Uint8Array([128, 128, 128, 128]);
    for (const [unit, tex] of [
      [1, this.depthTex],
      [3, this.prevDepthTex],
    ] as const) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 2, 2, 0, gl.RED, gl.UNSIGNED_BYTE, neutral);
    }
    this.depthTexW = 2;
    this.depthTexH = 2;
    this.depthTexIs16Bit = false;
    this.prevDepthTexW = 2;
    this.prevDepthTexH = 2;
    this.prevDepthTexIs16Bit = false;
    this.prevDepthBytes = null;
    this.lastDepthBytes = null;
    this.lastDepthW = 0;
    this.lastDepthH = 0;
    this.depthTransitionDurationMs = 0;
    this.hasFlowRef = false;
    this.hasFlowPending = false;
    this.flowPendingCapturedAtMs = 0;
    this.flowRefCapturedAtMs = 0;
    this.lastFlowActive = false;
    this.lastGuidedLerp = -1;
    this.lastInpaintLerp = -1;
    this.guidedBuffersDirty = true;
    this.inpaintColorDirty = true;
  }

  /**
   * Invalidates any active or staged optical-flow reference snapshot cleanly without wiping
   * the current depth map (used when a video depth request is dropped, stale, or errors).
   */
  public invalidateFlowRef(): void {
    if (this.disposed) {
      return;
    }
    this.hasFlowRef = false;
    this.hasFlowPending = false;
    this.flowPendingCapturedAtMs = 0;
    this.flowRefCapturedAtMs = 0;
    this.guidedBuffersDirty = true;
    this.inpaintColorDirty = true;
  }

  /**
   * Captures a canonical 128x72 GPU downsample of the current live `colorTex` into a
   * staging slot right when a live video depth request is dispatched. Once the matching
   * depth map returns, `updateDepthMap(..., { commitRefSnapshot: true })` promotes it as
   * the optical-flow reference so 90Hz depth advection tracks moving subjects seamlessly.
   */
  public captureDepthRefSnapshot(): void {
    if (this.disposed || !this.activeEnableOpticalFlow || this.colorTexW <= 0 || this.colorTexH <= 0) {
      return;
    }
    const gl = this.gl;
    const dstFbo = this.flowPendingIdx === 0 ? this.flowRefFboA : this.flowRefFboB;
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.viewport(0, 0, FLOW_FBO_W, FLOW_FBO_H);
    gl.bindVertexArray(this.envVao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dstFbo);
    gl.useProgram(this.flowDownsampleProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.uniform1i(this.uFlowDownColorTexLoc, 0);
    gl.uniform4f(
      this.uFlowDownCropRect,
      this.cropRect.x,
      this.cropRect.y,
      this.cropRect.width,
      this.cropRect.height,
    );
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    this.hasFlowPending = true;
    this.flowPendingCapturedAtMs = performance.now();
  }

  public setParams(params: {
    previewMode?: PreviewMode;
    depthScale?: number;
    curvature?: number;
    convergence?: number;
    comfortMode?: boolean;
    depthPreset?: DepthPreset;
    superResolution?: SuperResolutionMode;
    vrEnvironment?: VrEnvironmentMode;
    screenDistance?: number;
    cropRect?: NormalizedRect;
  }): void {
    if (params.previewMode !== undefined) this.previewMode = params.previewMode;
    if (params.depthScale !== undefined) this.depthScale = params.depthScale;
    if (params.curvature !== undefined) this.curvature = params.curvature;
    if (params.convergence !== undefined) this.convergence = params.convergence;
    if (params.comfortMode !== undefined) this.comfortMode = params.comfortMode;
    if (params.depthPreset !== undefined) this.depthPreset = params.depthPreset;
    if (params.superResolution !== undefined) {
      if (this.superResolution !== params.superResolution) {
        this.srUpscaleDirty = true;
      }
      this.superResolution = params.superResolution;
    }
    if (params.vrEnvironment !== undefined) {
      this.vrEnvironment = params.vrEnvironment;
      if (params.vrEnvironment === 'ambient' && this.envAmbSeeded) {
        this.envAmbActiveFrames = Math.max(this.envAmbActiveFrames, 2);
      }
    }
    if (params.screenDistance !== undefined) this.screenDistance = params.screenDistance;
    if (params.cropRect !== undefined) {
      this.cropRect = params.cropRect;
      this.srUpscaleDirty = true;
    }
  }

  public updateVideoHudState(state: XrVideoHudState): void {
    this.videoHudState = state;
  }

  public recenter(): void {
    this.xrAnchor = null;
    this.xrAnchorWasDefaultZero = false;
    this.hoverControlId = null;
    this.seekHoverFrac = null;
    this.hoverHitLocal = null;
    this.lastHoverControl = null;
    this.lastHoverBySource = new WeakMap();
    this.hudLastInteractionMs = performance.now();
  }

  public get isInXr(): boolean {
    return this.xrSession !== null;
  }

  public get xrFramesRendered(): number {
    return this.xrFramesPresented;
  }

  public get isHudVisible(): boolean {
    return this.hudVisible;
  }

  public getActiveRenderState(): {
    baseTier: RenderQualityTier;
    activeTier: RenderQualityTier;
    activeSrPasses: 1 | 2;
    activeLayer1Passes: 1 | 2;
    activeInpaintPasses: 1 | 2;
    activeJbuFastMode: boolean;
    activeEnableOpticalFlow: boolean;
    activeLayer1SrTaps: 1 | 3 | 5;
    initialDepthMaxDim: number;
    preferDepth8: boolean;
    activeXrViewportScale: number;
  } {
    return {
      baseTier: this.renderTier.tier,
      activeTier: this.activeTier,
      activeSrPasses: this.activeSrPasses,
      activeLayer1Passes: this.activeLayer1Passes,
      activeInpaintPasses: this.activeInpaintPasses,
      activeJbuFastMode: this.activeJbuFastMode,
      activeEnableOpticalFlow: this.activeEnableOpticalFlow,
      activeLayer1SrTaps: this.activeLayer1SrTaps,
      initialDepthMaxDim: this.activeInitialDepthMaxDim,
      preferDepth8: this.activePreferDepth8,
      activeXrViewportScale: this.activeXrViewportScale,
    };
  }

  private applyActiveRenderTier(tier: RenderQualityTier): void {
    const rank = (t: RenderQualityTier): number => (t === 'low' ? 0 : t === 'balanced' ? 1 : 2);
    const cappedTier = rank(tier) > rank(this.renderTier.tier) ? this.renderTier.tier : tier;
    const preset = RENDER_TIER_PRESETS[cappedTier];
    const thermalFromHigherTier = this.renderTier.tier !== 'low' && cappedTier !== this.renderTier.tier;
    const mildHighThermal = this.renderTier.tier === 'high' && cappedTier === 'balanced';
    const nextJbuFast = thermalFromHigherTier ? false : preset.jbuFastMode;
    const nextInpaintPasses: 1 | 2 = thermalFromHigherTier ? 2 : preset.inpaintPasses;
    const nextEnableFlow =
      (mildHighThermal ? true : preset.enableOpticalFlow) && this.renderTier.enableOpticalFlow;
    const passTopologyChanged =
      this.activeJbuFastMode !== nextJbuFast ||
      this.activeInpaintPasses !== nextInpaintPasses ||
      this.activeEnableOpticalFlow !== nextEnableFlow;
    this.activeTier = cappedTier;
    this.activeSrPasses = preset.srPasses;
    this.activeLayer1Passes = thermalFromHigherTier ? 2 : preset.layer1Passes;
    this.activeJbuFastMode = nextJbuFast;
    this.activeInpaintPasses = nextInpaintPasses;
    this.activeLayer0Fast = mildHighThermal ? false : preset.layer0FastPath;
    this.activeLowEndSr = preset.layer1FastSr;
    this.activeEnableOpticalFlow = nextEnableFlow;
    this.activeLayer1SrTaps = preset.layer1SrTaps;
    this.activeDesktopMaxDpr = preset.desktopMaxDpr;
    this.activeJbuCrossfadeStepThresh = preset.jbuCrossfadeStepThresh;
    this.activePreferDepth8 = thermalFromHigherTier ? this.renderTier.preferDepth8 : preset.preferDepth8;
    this.activeInitialDepthMaxDim = preset.initialDepthMaxDim;
    this.activeXrViewportScale = mildHighThermal
      ? THERMAL_ADAPTATION_CONFIG.mildThermalViewportScale
      : cappedTier === 'low' && this.renderTier.tier !== 'low'
        ? Math.min(preset.xrViewportScale, THERMAL_ADAPTATION_CONFIG.severeThermalViewportScale)
        : preset.xrViewportScale;
    if (!nextEnableFlow && (this.hasFlowRef || this.hasFlowPending)) {
      this.invalidateFlowRef();
    } else if (passTopologyChanged) {
      this.guidedBuffersDirty = true;
      this.inpaintColorDirty = true;
    }
  }

  private resetThermalAdaptationState(): void {
    this.thermalEmaMs = RENDER_TIER_THRESHOLDS.defaultTargetFrameMs;
    this.thermalDowngradeStreak = 0;
    this.thermalRecoveryStreak = 0;
    this.xrSteadyCadenceMs = 0;
    this.xrSteadyCadenceCount = 0;
    this.applyActiveRenderTier(this.renderTier.tier);
  }

  private resolveXrTargetFrameMs(frameDeltaMs: number): number {
    const T = THERMAL_ADAPTATION_CONFIG;
    const sessionRate = (this.xrSession as (XRSession & { frameRate?: number }) | null)?.frameRate;
    const hasValidSessionRate =
      typeof sessionRate === 'number' &&
      Number.isFinite(sessionRate) &&
      sessionRate >= T.validSessionRateMinHz &&
      sessionRate <= T.validSessionRateMaxHz;
    // Detect steady 80Hz/72Hz cadence on unknown-rate runtimes AND half-rate VSync (e.g. 144Hz@72Hz)
    // before applying the 90Hz floor so half-rate reprojection never trips false severe downgrades.
    let matched: number | undefined;
    if (!hasValidSessionRate) {
      matched = T.steadyCadenceCandidatesMs.find(
        (c) => Math.abs(frameDeltaMs - c) <= T.cadenceMatchToleranceMs,
      );
    } else if (sessionRate > T.preferredMaxTargetHz) {
      const halfRateMs = 2000 / sessionRate;
      if (
        halfRateMs <= T.cadenceResetMaxMs &&
        Math.abs(frameDeltaMs - halfRateMs) <= T.cadenceMatchToleranceMs
      ) {
        matched = halfRateMs;
      }
    }
    if (matched !== undefined) {
      if (Math.abs(matched - this.xrSteadyCadenceMs) < T.cadenceLockToleranceMs) {
        this.xrSteadyCadenceCount++;
      } else {
        this.xrSteadyCadenceMs = matched;
        this.xrSteadyCadenceCount = 1;
      }
      if (this.xrSteadyCadenceCount >= T.cadenceLockFrames) {
        return this.xrSteadyCadenceMs;
      }
    } else if (frameDeltaMs < T.cadenceResetMinMs || frameDeltaMs > T.cadenceResetMaxMs) {
      this.xrSteadyCadenceMs = 0;
      this.xrSteadyCadenceCount = 0;
    }
    if (hasValidSessionRate) {
      return Math.max(RENDER_TIER_THRESHOLDS.defaultTargetFrameMs, 1000 / sessionRate);
    }
    return RENDER_TIER_THRESHOLDS.defaultTargetFrameMs;
  }

  private updateRuntimeThermalTier(frameDeltaMs: number): void {
    const T = THERMAL_ADAPTATION_CONFIG;
    this.thermalEmaMs += (frameDeltaMs - this.thermalEmaMs) * T.emaAlpha;
    const targetFrameMs = this.resolveXrTargetFrameMs(frameDeltaMs);
    const rank = (t: RenderQualityTier): number => (t === 'low' ? 0 : t === 'balanced' ? 1 : 2);
    const desired = computeAdaptiveRenderTier({
      platform: this.platformKind,
      hardwareConcurrency: this.hardwareConcurrency,
      maxTextureSize: this.maxTextureSize,
      avgFrameMs: this.thermalEmaMs,
      targetFrameMs,
    });
    const baseRank = rank(this.renderTier.tier);
    const desiredRank = Math.min(baseRank, rank(desired.tier));
    const curRank = rank(this.activeTier);
    if (desiredRank < curRank) {
      this.thermalDowngradeStreak++;
      this.thermalRecoveryStreak = 0;
      if (this.thermalDowngradeStreak >= T.downgradeStreakFrames) {
        this.thermalDowngradeStreak = 0;
        const nextTier: RenderQualityTier = desiredRank === 0 ? 'low' : 'balanced';
        this.applyActiveRenderTier(nextTier);
      }
      return;
    }
    this.thermalDowngradeStreak = 0;
    if (
      desiredRank > curRank &&
      curRank < baseRank &&
      this.thermalEmaMs <= targetFrameMs * T.recoveryBudgetRatio
    ) {
      this.thermalRecoveryStreak++;
      if (this.thermalRecoveryStreak >= T.recoveryStreakFrames) {
        this.thermalRecoveryStreak = 0;
        this.applyActiveRenderTier(desired.tier);
      }
      return;
    }
    this.thermalRecoveryStreak = 0;
  }

  /**
   * Probes `immersive-vr` (Linux/Windows OpenXR & Android XR/Quest/Cardboard) and falls
   * back to `immersive-ar` (Android ARCore Chrome) when VR is unavailable.
   */
  public static async detectBestXrMode(): Promise<XrSessionMode | null> {
    if (typeof navigator === 'undefined' || !('xr' in navigator) || !navigator.xr) {
      return null;
    }
    const vr = await navigator.xr.isSessionSupported('immersive-vr').catch(() => false);
    if (vr) {
      return selectPreferredXrMode({ vr: true, ar: false });
    }
    const ar = await navigator.xr.isSessionSupported('immersive-ar').catch(() => false);
    return selectPreferredXrMode({ vr: false, ar });
  }

  /**
   * Synchronously invokes `navigator.xr.requestSession` directly inside a user click
   * gesture before any async IPC, screenshot capture, or WebGL2 shader compilation so
   * Chromium never loses transient user activation on cold first-click WebXR entry.
   */
  public static preRequestXrSession(preferredMode?: XrSessionMode | null): PreRequestedXrSession | null {
    if (typeof navigator === 'undefined' || !('xr' in navigator) || !navigator.xr) {
      return null;
    }
    const mode: XrSessionMode = preferredMode ?? 'immersive-vr';
    let rawPromise: Promise<XRSession>;
    try {
      rawPromise = navigator.xr.requestSession(mode, {
        optionalFeatures: ['local-floor', 'bounded-floor'],
      });
    } catch (error) {
      return { mode, promise: Promise.resolve({ session: null, error }) };
    }
    const promise = rawPromise.then(
      (session) => ({ session }),
      (error) => ({ session: null, error }),
    );
    return { mode, promise };
  }

  public async enterXr(
    preferredMode?: XrSessionMode,
    preRequested?: PreRequestedXrSession | null,
  ): Promise<void> {
    if (this.disposed || this.xrSession) {
      if (preRequested) {
        void preRequested.promise.then((r) => r.session?.end().catch(() => {}));
      }
      return;
    }
    if (!('xr' in navigator) || !navigator.xr) {
      throw new Error('WebXR unavailable in this page context');
    }

    let mode: XrSessionMode | null = preferredMode ?? null;
    let session: XRSession | null = null;
    let preError: unknown = null;

    if (preRequested) {
      const preResult = await preRequested.promise;
      if (preResult.session) {
        if (!mode || mode === preRequested.mode) {
          mode = preRequested.mode;
          session = preResult.session;
        } else {
          await preResult.session.end().catch(() => {});
        }
      } else {
        preError = preResult.error;
      }
    }

    if (this.disposed) {
      await session?.end().catch(() => {});
      return;
    }

    if (!session) {
      // Request WebXR synchronously BEFORE any async `isSessionSupported()` probe so
      // transient user activation is never lost; only probe fallback modes (e.g. Android
      // `immersive-ar`) if the initial synchronous request rejects with NotSupportedError.
      const initialMode: XrSessionMode = mode ?? 'immersive-vr';
      mode = initialMode;
      const preErrName = preError instanceof Error ? preError.name : '';
      if (
        preRequested &&
        preRequested.mode === mode &&
        (preErrName === 'SecurityError' || preErrName === 'NotAllowedError')
      ) {
        throw preError;
      }
      try {
        session = await navigator.xr.requestSession(mode, {
          optionalFeatures: ['local-floor', 'bounded-floor'],
        });
      } catch (firstErr) {
        const firstName = firstErr instanceof Error ? firstErr.name : '';
        if (firstName === 'SecurityError' || firstName === 'NotAllowedError') {
          throw firstErr;
        }
        const detectedMode = await SpatialRenderer.detectBestXrMode();
        if (!detectedMode) {
          throw firstErr;
        }
        mode = detectedMode;
        if (detectedMode !== initialMode) {
          try {
            session = await navigator.xr.requestSession(detectedMode, {
              optionalFeatures: ['local-floor', 'bounded-floor'],
            });
          } catch {
            session = await navigator.xr.requestSession(detectedMode);
          }
        } else {
          session = await navigator.xr.requestSession(detectedMode);
        }
      }
    }

    if (!mode) {
      mode = 'immersive-vr';
    }

    if (this.disposed) {
      await session.end().catch(() => {});
      return;
    }

    let endedDuringSetup = false;
    const onEarlyEnd = () => {
      endedDuringSetup = true;
    };
    session.addEventListener('end', onEarlyEnd);

    if (typeof this.gl.makeXRCompatible === 'function') {
      try {
        await this.gl.makeXRCompatible();
      } catch (err) {
        if (this.gl.isContextLost()) {
          await session.end().catch(() => {});
          throw err;
        }
        console.warn('[AutoSpatializer] makeXRCompatible skipped on single-GPU/polyfill path:', err);
      }
    }

    if (this.disposed || endedDuringSetup) {
      if (!endedDuringSetup) {
        await session.end().catch(() => {});
      }
      if (endedDuringSetup && !this.disposed) {
        throw new DOMException('XRSession ended during startup', 'InvalidStateError');
      }
      return;
    }

    this.xrSession = session;
    this.xrMode = mode;
    this.xrAnchor = null;
    this.xrAnchorWasDefaultZero = false;
    this.xrFramesPresented = 0;
    this.lastHoverControl = null;
    this.lastHoverBySource = new WeakMap();
    this.stickSeekState = new WeakMap();
    this.xrWasBlurred = false;
    this.xrBlurReturnUntilMs = 0;
    this.xrBlurReturnFramesLeft = 0;
    this.xrPreBlurPos = null;
    this.xrPreBlurYaw = null;
    this.lastXrViewerPos = null;
    this.lastXrViewerYaw = null;
    this.lastXrFrameTimeMs = -1;
    this.xrSteadyCadenceMs = 0;
    this.xrSteadyCadenceCount = 0;
    this.hudVisible = true;
    this.hudLastInteractionMs = performance.now();
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    const { platform } = getPlatformRuntimeInfo();
    const nativeScale =
      typeof XRWebGLLayer.getNativeFramebufferScaleFactor === 'function'
        ? XRWebGLLayer.getNativeFramebufferScaleFactor(session)
        : undefined;
    const maxRbSize =
      typeof this.gl.MAX_RENDERBUFFER_SIZE === 'number' && typeof this.gl.getParameter === 'function'
        ? Number(this.gl.getParameter(this.gl.MAX_RENDERBUFFER_SIZE) || 0)
        : undefined;
    const scaleFactor = computeSafeXrScaleFactor(nativeScale, platform, maxRbSize);

    const xrAntialias = this.renderTier.tier !== 'low';
    let layer: XRWebGLLayer;
    try {
      layer = new XRWebGLLayer(session, this.gl, {
        framebufferScaleFactor: scaleFactor,
        alpha: mode === 'immersive-ar',
        antialias: xrAntialias,
        depth: true,
      });
    } catch {
      const fallbackScale = Math.min(1.5, Math.max(1.0, scaleFactor * 0.75));
      try {
        layer = new XRWebGLLayer(session, this.gl, {
          framebufferScaleFactor: fallbackScale,
          alpha: mode === 'immersive-ar',
          antialias: xrAntialias,
          depth: true,
        });
      } catch {
        layer = new XRWebGLLayer(session, this.gl, {
          framebufferScaleFactor: 1.0,
          alpha: mode === 'immersive-ar',
        });
      }
    }
    await session.updateRenderState({ baseLayer: layer });

    // Request highest comfortable refresh rate (up to 90Hz) when supported to reduce VR flicker.
    if (
      session.supportedFrameRates &&
      session.supportedFrameRates.length > 0 &&
      typeof session.updateTargetFrameRate === 'function'
    ) {
      const rates = Array.from(session.supportedFrameRates).filter((r) => Number.isFinite(r) && r > 0);
      if (rates.length > 0) {
        const upTo90 = rates.filter((r) => r <= 90);
        const bestRate = upTo90.length > 0 ? Math.max(...upTo90) : Math.min(...rates);
        void session.updateTargetFrameRate(bestRate).catch(() => {});
      }
    }

    try {
      this.xrRefSpace = await session.requestReferenceSpace('local-floor');
    } catch {
      try {
        this.xrRefSpace = await session.requestReferenceSpace('local');
      } catch {
        this.xrRefSpace = await session.requestReferenceSpace('viewer');
      }
    }
    this.xrRefSpace?.addEventListener?.('reset', () => {
      this.recenter();
    });

    if (this.disposed || endedDuringSetup) {
      this.xrSession = null;
      this.xrMode = null;
      this.xrRefSpace = null;
      if (!endedDuringSetup) {
        await session.end().catch(() => {});
      }
      if (endedDuringSetup && !this.disposed) {
        throw new DOMException('XRSession ended during startup', 'InvalidStateError');
      }
      return;
    }

    session.addEventListener('selectstart', (event) => {
      this.handleXrSelectStart(event);
    });
    session.addEventListener('select', (event) => {
      this.handleXrSelect(event);
    });
    session.addEventListener('selectend', (event) => {
      this.wakeSuppressedSources.delete(event.inputSource);
      this.selectStartHitBySource.delete(event.inputSource);
    });
    session.addEventListener('squeezestart', () => {
      this.handleXrWakeTrigger();
    });
    session.addEventListener('squeeze', () => {
      this.handleXrWakeTrigger();
    });
    session.addEventListener('visibilitychange', () => {
      const vis = session.visibilityState;
      if (vis === 'visible-blurred' || vis === 'hidden') {
        if (!this.xrWasBlurred) {
          this.xrPreBlurPos = this.lastXrViewerPos ? { ...this.lastXrViewerPos } : null;
          this.xrPreBlurYaw = this.lastXrViewerYaw;
        }
        this.xrWasBlurred = true;
        this.onXrVisibilityChange?.(vis);
      } else if (vis === 'visible') {
        const now = performance.now();
        if (this.xrWasBlurred) {
          this.xrWasBlurred = false;
          this.xrBlurReturnUntilMs = now + XR_RECENTER_CONSTANTS.blurReturnWindowMs;
          this.xrBlurReturnFramesLeft = XR_RECENTER_CONSTANTS.blurReturnMinFrames;
        }
        this.hudLastInteractionMs = now;
        this.onXrVisibilityChange?.(vis);
      }
    });
    session.addEventListener('end', () => {
      this.xrSession = null;
      this.xrMode = null;
      this.xrRefSpace = null;
      this.xrAnchor = null;
      this.hoverControlId = null;
      this.seekHoverFrac = null;
      this.hoverHitLocal = null;
      this.lastHoverControl = null;
      this.lastHoverBySource = new WeakMap();
      this.xrWasBlurred = false;
      this.xrBlurReturnUntilMs = 0;
      this.xrBlurReturnFramesLeft = 0;
      this.xrPreBlurPos = null;
      this.xrPreBlurYaw = null;
      this.lastXrViewerPos = null;
      this.lastXrViewerYaw = null;
      this.lastXrFrameTimeMs = -1;
      this.resetThermalAdaptationState();
      this.invalidateFlowRef();
      this.lastFlowActive = false;
      this.controllerRays = [];
      this.wakeSuppressUntilMs = 0;
      this.onXrStateChange?.(false);
      if (!this.disposed) {
        this.startDesktopLoop();
      }
    });

    const modeLabel = mode === 'immersive-ar' ? 'AR' : 'VR';
    const fbLabel =
      layer.framebufferWidth && layer.framebufferHeight
        ? ` (${layer.framebufferWidth}x${layer.framebufferHeight})`
        : '';
    this.onXrStateChange?.(true, `WebXR ${modeLabel} session active${fbLabel}`);
    this.resetThermalAdaptationState();
    session.requestAnimationFrame(this.onXrFrame);
  }

  public async exitXr(): Promise<void> {
    const session = this.xrSession;
    this.resetThermalAdaptationState();
    if (session) {
      this.xrSession = null;
      this.xrMode = null;
      try {
        await session.end();
      } catch {
        // Ignore errors if the XR runtime already terminated the session.
      }
    }
  }

  private getActiveXrPanels(): XrControlPanel[] {
    if (
      this.cachedPanelsDist !== this.screenDistance ||
      this.cachedPanelsHasVideo !== this.videoHudState.hasVideo
    ) {
      this.cachedXrPanels = buildXrControlPanels(this.screenDistance, this.videoHudState.hasVideo);
      this.cachedPanelsDist = this.screenDistance;
      this.cachedPanelsHasVideo = this.videoHudState.hasVideo;
    }
    return this.cachedXrPanels;
  }

  private getFocusModeInfo(): { key: string; label: string } {
    const cat = classifyFocusCategory(this.convergence);
    if (cat === 'pop') {
      return { key: 'pop', label: 'FOCUS: POP' };
    }
    if (cat === 'mid') {
      return { key: 'mid', label: 'FOCUS: MID' };
    }
    return { key: 'deep', label: 'FOCUS: DEEP' };
  }

  private refreshDynamicPanelTextures(): void {
    const gl = this.gl;
    const panels = this.getActiveXrPanels();
    const panelById = (id: XrControlId) => panels.find((p) => p.id === id);
    const modeKey = this.videoHudState.hasVideo ? 'video' : 'img';

    if (this.staticPanelsModeKey !== modeKey) {
      this.staticPanelsModeKey = modeKey;
      const drawStatic = (
        id: XrControlId,
        tex: WebGLTexture,
        label: string,
        style: M3ButtonStyle,
        icon?: ButtonIconKind,
      ) => {
        const p = panelById(id);
        if (!p) return;
        const { w, h } = computePanelCanvasSize(p.width, p.height);
        drawButtonOnCanvas(this.panelCanvas, w, h, label, style, icon);
        uploadCanvasToPanelTexture(gl, tex, this.panelCanvas, this.panelTexSizes);
      };

      const dock = panelById('dock-bg');
      if (dock) {
        const { w, h } = computePanelCanvasSize(dock.width, dock.height);
        drawDockBackdropOnCanvas(this.panelCanvas, w, h);
        uploadCanvasToPanelTexture(gl, this.dockBgPanelTex, this.panelCanvas, this.panelTexSizes);
      }

      // Material 3 Expressive tonal surface styles for dark spatial media controls
      const tonalSurfacePill: M3ButtonStyle = {
        fillTop: '#312c42',
        fillBottom: '#252134',
        stroke: 'rgba(218, 208, 238, 0.22)',
        ink: '#eae4f2',
        shape: 'pill',
      };
      const tonalStepperSquircle: M3ButtonStyle = {
        fillTop: '#352f47',
        fillBottom: '#282338',
        stroke: 'rgba(218, 208, 238, 0.24)',
        ink: '#eae4f2',
        shape: 'squircle',
      };
      const errorContainerPill: M3ButtonStyle = {
        fillTop: '#6b202b',
        fillBottom: '#51141e',
        stroke: 'rgba(255, 180, 171, 0.48)',
        ink: '#ffdad6',
        shape: 'pill',
        innerSheen: 'rgba(255, 218, 214, 0.16)',
      };

      drawStatic(
        'recenter',
        this.recenterPanelTex,
        this.videoHudState.hasVideo ? 'CENTER' : 'RECENTER',
        tonalSurfacePill,
        'recenter',
      );
      drawStatic(
        'exit',
        this.exitPanelTex,
        this.videoHudState.hasVideo ? 'EXIT' : 'EXIT SPATIALIZE',
        errorContainerPill,
        'exit',
      );
      drawStatic('depth-minus', this.depthMinusPanelTex, '3D -', tonalStepperSquircle);
      drawStatic('depth-plus', this.depthPlusPanelTex, '3D +', tonalStepperSquircle);
      drawStatic('video-prev', this.prevPanelTex, 'PREV', tonalSurfacePill, 'prev');
      drawStatic('video-back', this.backPanelTex, '-10s', tonalSurfacePill, 'back');
      drawStatic('video-fwd', this.fwdPanelTex, '+10s', tonalSurfacePill, 'fwd');
      drawStatic('video-next', this.nextPanelTex, 'NEXT', tonalSurfacePill, 'next');
      this.srModeDirtyKey = '';
      this.envModeDirtyKey = '';
      this.depthPresetDirtyKey = '';
      this.depthFocusDirtyKey = '';
      this.playPauseDirtyKey = '';
      this.seekDirtyKey = '';
    }

    const srKey = `${modeKey}:${this.superResolution}`;
    if (this.srModeDirtyKey !== srKey) {
      this.srModeDirtyKey = srKey;
      const srPanel = panelById('sr-mode');
      if (srPanel) {
        const { w, h } = computePanelCanvasSize(srPanel.width, srPanel.height);
        const srLabel =
          this.superResolution === 'ai'
            ? 'SR: AI 2X'
            : this.superResolution === 'gpu'
              ? 'SR: GPU'
              : 'SR: OFF';
        const isOn = this.superResolution !== 'off';
        drawButtonOnCanvas(
          this.panelCanvas,
          w,
          h,
          srLabel,
          isOn
            ? {
                fillTop: '#1c4263',
                fillBottom: '#13304b',
                stroke: 'rgba(128, 216, 255, 0.50)',
                ink: '#c7e7ff',
                shape: 'pill',
                innerSheen: 'rgba(199, 231, 255, 0.16)',
              }
            : {
                fillTop: '#2c273b',
                fillBottom: '#211d2d',
                stroke: 'rgba(202, 196, 208, 0.18)',
                ink: '#bfb8cc',
                shape: 'pill',
              },
          'sr',
        );
        uploadCanvasToPanelTexture(gl, this.srModePanelTex, this.panelCanvas, this.panelTexSizes);
      }
    }

    const envKey = `${modeKey}:${this.vrEnvironment}`;
    if (this.envModeDirtyKey !== envKey) {
      this.envModeDirtyKey = envKey;
      const envPanel = panelById('env-mode');
      if (envPanel) {
        const { w, h } = computePanelCanvasSize(envPanel.width, envPanel.height);
        const envLabel =
          this.vrEnvironment === 'ambient'
            ? 'ENV: AMBIENT'
            : this.vrEnvironment === 'void'
              ? 'ENV: VOID'
              : 'ENV: VENICE';
        const envStyle: M3ButtonStyle =
          this.vrEnvironment === 'ambient'
            ? {
                fillTop: '#41336d',
                fillBottom: '#302454',
                stroke: 'rgba(208, 188, 255, 0.46)',
                ink: '#eaddff',
                shape: 'pill',
                innerSheen: 'rgba(234, 221, 255, 0.16)',
              }
            : this.vrEnvironment === 'void'
              ? {
                  fillTop: '#2d293b',
                  fillBottom: '#211e2d',
                  stroke: 'rgba(202, 196, 208, 0.22)',
                  ink: '#dfd9ea',
                  shape: 'pill',
                }
              : {
                  fillTop: '#593b18',
                  fillBottom: '#41290f',
                  stroke: 'rgba(255, 204, 128, 0.48)',
                  ink: '#ffe0b5',
                  shape: 'pill',
                  innerSheen: 'rgba(255, 224, 181, 0.16)',
                };
        drawButtonOnCanvas(this.panelCanvas, w, h, envLabel, envStyle);
        uploadCanvasToPanelTexture(gl, this.envModePanelTex, this.panelCanvas, this.panelTexSizes);
      }
    }

    const presetCfg = getDepthPresetConfig(this.depthPreset);
    const presetKey = `${modeKey}:${presetCfg.id}`;
    if (this.depthPresetDirtyKey !== presetKey) {
      this.depthPresetDirtyKey = presetKey;
      const presetPanel = panelById('depth-preset');
      if (presetPanel) {
        const { w, h } = computePanelCanvasSize(presetPanel.width, presetPanel.height);
        drawButtonOnCanvas(
          this.panelCanvas,
          w,
          h,
          presetCfg.shortLabel,
          {
            fillTop: '#164540',
            fillBottom: '#0f332f',
            stroke: 'rgba(110, 231, 216, 0.46)',
            ink: '#b7f7ee',
            shape: 'pill',
            innerSheen: 'rgba(183, 247, 238, 0.15)',
          },
          'layers',
        );
        uploadCanvasToPanelTexture(gl, this.depthPresetPanelTex, this.panelCanvas, this.panelTexSizes);
      }
    }

    const focusInfo = this.getFocusModeInfo();
    const focusKey = `${modeKey}:${focusInfo.key}`;
    if (this.depthFocusDirtyKey !== focusKey) {
      this.depthFocusDirtyKey = focusKey;
      const focusPanel = panelById('depth-focus');
      if (focusPanel) {
        const { w, h } = computePanelCanvasSize(focusPanel.width, focusPanel.height);
        drawButtonOnCanvas(
          this.panelCanvas,
          w,
          h,
          focusInfo.label,
          {
            fillTop: '#2c3a73',
            fillBottom: '#1f2a57',
            stroke: 'rgba(168, 194, 255, 0.46)',
            ink: '#dae4ff',
            shape: 'pill',
            innerSheen: 'rgba(218, 228, 255, 0.15)',
          },
          'focus',
        );
        uploadCanvasToPanelTexture(gl, this.depthFocusPanelTex, this.panelCanvas, this.panelTexSizes);
      }
    }

    if (!this.videoHudState.hasVideo) {
      return;
    }

    const playKey = `${modeKey}:${this.videoHudState.paused ? 'play' : 'pause'}`;
    if (this.playPauseDirtyKey !== playKey) {
      this.playPauseDirtyKey = playKey;
      const playPanel = panelById('video-play-pause');
      if (playPanel) {
        const { w, h } = computePanelCanvasSize(playPanel.width, playPanel.height);
        // Material 3 Expressive Hero Primary Action Pill (luminous lavender + deep violet ink)
        drawButtonOnCanvas(
          this.panelCanvas,
          w,
          h,
          this.videoHudState.paused ? 'PLAY' : 'PAUSE',
          {
            fillTop: '#dfd0ff',
            fillBottom: '#bfa5fb',
            stroke: 'rgba(255, 255, 255, 0.55)',
            ink: '#23005c',
            shape: 'pill',
            innerSheen: 'rgba(255, 255, 255, 0.42)',
          },
          this.videoHudState.paused ? 'play' : 'pause',
        );
        uploadCanvasToPanelTexture(gl, this.playPausePanelTex, this.panelCanvas, this.panelTexSizes);
      }
    }

    const hoverBucket =
      this.hoverControlId === 'video-seek' && this.seekHoverFrac !== null
        ? Math.round(this.seekHoverFrac * 100)
        : -1;
    const seekKey = [
      Math.floor(this.videoHudState.currentTime),
      Math.floor(this.videoHudState.duration),
      hoverBucket,
      this.videoHudState.canSeek ? 1 : 0,
    ].join('|');
    if (this.seekDirtyKey !== seekKey) {
      this.seekDirtyKey = seekKey;
      const seekPanel = panelById('video-seek');
      if (seekPanel) {
        const { w, h } = computePanelCanvasSize(seekPanel.width, seekPanel.height);
        drawSeekBarOnCanvas(
          this.seekCanvas,
          w,
          h,
          this.videoHudState.currentTime,
          this.videoHudState.duration,
          this.videoHudState.canSeek,
          hoverBucket >= 0 ? hoverBucket / 100 : null,
        );
        uploadCanvasToPanelTexture(gl, this.seekBarPanelTex, this.seekCanvas, this.panelTexSizes);
      }
    }
  }

  private getTextureForPanelId(id: XrControlId): WebGLTexture {
    switch (id) {
      case 'dock-bg':
        return this.dockBgPanelTex;
      case 'recenter':
        return this.recenterPanelTex;
      case 'exit':
        return this.exitPanelTex;
      case 'video-seek':
        return this.seekBarPanelTex;
      case 'video-prev':
        return this.prevPanelTex;
      case 'video-back':
        return this.backPanelTex;
      case 'video-play-pause':
        return this.playPausePanelTex;
      case 'video-fwd':
        return this.fwdPanelTex;
      case 'video-next':
        return this.nextPanelTex;
      case 'sr-mode':
        return this.srModePanelTex;
      case 'env-mode':
        return this.envModePanelTex;
      case 'depth-preset':
        return this.depthPresetPanelTex;
      case 'depth-minus':
        return this.depthMinusPanelTex;
      case 'depth-plus':
        return this.depthPlusPanelTex;
      case 'depth-focus':
        return this.depthFocusPanelTex;
    }
  }

  private applyDepthChangePatch(patch: XrDepthChangePatch): void {
    if (patch.depthPreset !== undefined) this.depthPreset = patch.depthPreset;
    if (patch.depthScale !== undefined) this.depthScale = patch.depthScale;
    if (patch.convergence !== undefined) this.convergence = patch.convergence;
    if (patch.curvature !== undefined) this.curvature = patch.curvature;
    if (patch.comfortMode !== undefined) this.comfortMode = patch.comfortMode;
    this.onDepthChange?.(patch);
  }

  private getInputRayPose(frame: XRFrame, source: XRInputSource): XRPose | null {
    if (!this.xrRefSpace) {
      return null;
    }
    const rayPose = source.targetRaySpace ? frame.getPose(source.targetRaySpace, this.xrRefSpace) : null;
    if (rayPose) {
      return rayPose;
    }
    return source.gripSpace ? frame.getPose(source.gripSpace, this.xrRefSpace) : null;
  }

  private handleXrWakeTrigger(suppressSelectSource?: XRInputSource): void {
    const H = XR_HUD_INTERACTION_CONSTANTS;
    const now = performance.now();
    if (!this.hudVisible) {
      this.hudVisible = true;
      this.hudLastInteractionMs = now;
      this.wakeSuppressUntilMs = now + H.wakeSuppressMs;
      if (suppressSelectSource) {
        this.wakeSuppressedSources.add(suppressSelectSource);
      }
      return;
    }
    this.hudLastInteractionMs = now;
  }

  private handleXrSelectStart(event: XRInputSourceEvent): void {
    const H = XR_HUD_INTERACTION_CONSTANTS;
    if (!this.hudVisible) {
      this.handleXrWakeTrigger(event.inputSource);
      return;
    }
    const now = performance.now();
    this.hudLastInteractionMs = now;
    if (!this.xrRefSpace || !this.xrAnchor || !event.inputSource) {
      return;
    }
    const pose = this.getInputRayPose(event.frame, event.inputSource);
    let hit: { panel: XrControlPanel; u: number } | null = null;
    if (pose) {
      const best = this.hitTestHudPanel(
        pose.transform.position,
        forwardDirectionFromQuat(pose.transform.orientation),
      );
      if (best) {
        hit = { panel: best.panel, u: best.u };
      }
    }
    if (!hit) {
      const sourceHover = this.lastHoverBySource.get(event.inputSource);
      if (sourceHover && now - sourceHover.atMs <= H.selectStartHoverFallbackMs) {
        hit = { panel: sourceHover.panel, u: sourceHover.u };
      }
    }
    if (
      !hit &&
      this.lastHoverControl &&
      now - this.lastHoverControl.atMs <= H.selectStartHoverFallbackMs &&
      (!this.lastHoverControl.source || this.lastHoverControl.source === event.inputSource)
    ) {
      hit = { panel: this.lastHoverControl.panel, u: this.lastHoverControl.u };
    }
    if (hit) {
      this.selectStartHitBySource.set(event.inputSource, { panel: hit.panel, u: hit.u, atMs: now });
    } else {
      this.selectStartHitBySource.delete(event.inputSource);
    }
  }

  private executePanelAction(bestPanel: XrControlPanel, bestU: number): void {
    const H = XR_HUD_INTERACTION_CONSTANTS;
    switch (bestPanel.id) {
      case 'recenter':
        this.recenter();
        return;
      case 'exit':
        void this.exitXr().finally(() => {
          this.onExitRequested?.();
        });
        return;
      case 'sr-mode': {
        this.superResolution = nextSuperResolutionMode(this.superResolution);
        this.onSrModeChange?.(this.superResolution);
        return;
      }
      case 'env-mode': {
        this.vrEnvironment = nextVrEnvironmentMode(this.vrEnvironment);
        if (this.vrEnvironment === 'ambient' && this.envAmbSeeded) {
          this.envAmbSnapNext = true;
          this.envAmbActiveFrames = 1;
        }
        this.onVrEnvironmentChange?.(this.vrEnvironment);
        return;
      }
      case 'video-seek': {
        const trackFrac = Math.max(0, Math.min(1, (bestU - H.seekTrackLeftUv) / H.seekTrackSpanUv));
        this.onVideoAction?.({ type: 'seek-fraction', fraction: trackFrac });
        return;
      }
      case 'video-prev':
        this.onVideoAction?.({ type: 'prev' });
        return;
      case 'video-back':
        this.onVideoAction?.({ type: 'seek-delta', deltaSeconds: -XR_STICK_SEEK_CONSTANTS.stepSeconds });
        return;
      case 'video-play-pause':
        this.onVideoAction?.({ type: 'play-pause' });
        return;
      case 'video-fwd':
        this.onVideoAction?.({ type: 'seek-delta', deltaSeconds: XR_STICK_SEEK_CONSTANTS.stepSeconds });
        return;
      case 'video-next':
        this.onVideoAction?.({ type: 'next' });
        return;
      case 'depth-preset': {
        const nextId = nextDepthPreset(this.depthPreset);
        const cfg = getDepthPresetConfig(nextId);
        this.applyDepthChangePatch({
          depthPreset: nextId,
          depthScale: cfg.depthScale,
          convergence: cfg.convergence,
          curvature: cfg.curvature,
          comfortMode: cfg.comfortMode,
        });
        return;
      }
      case 'depth-minus': {
        const nextScale = Number(Math.max(H.depthScaleMin, this.depthScale - H.depthStepScale).toFixed(2));
        this.applyDepthChangePatch({ depthScale: nextScale });
        return;
      }
      case 'depth-plus': {
        const nextScale = Number(Math.min(H.depthScaleMax, this.depthScale + H.depthStepScale).toFixed(2));
        const patch: XrDepthChangePatch = { depthScale: nextScale };
        if (nextScale > H.comfortAutoDisableScale && this.comfortMode) {
          patch.comfortMode = false;
        }
        this.applyDepthChangePatch(patch);
        return;
      }
      case 'depth-focus': {
        const nextConv =
          this.convergence <= H.focusCyclePopMax
            ? H.focusCycleMidConv
            : this.convergence <= H.focusCycleMidMax
              ? H.focusCycleDeepConv
              : H.focusCyclePopConv;
        this.applyDepthChangePatch({ convergence: nextConv });
        return;
      }
    }
  }

  private hitTestHudPanel(
    origin: { x: number; y: number; z: number },
    dir: { x: number; y: number; z: number },
  ): { panel: XrControlPanel; t: number; u: number } | null {
    if (!this.xrAnchor || !this.hudVisible) {
      return null;
    }
    const panels = this.getActiveXrPanels();
    const { best } = findBestXrControlPanelHit(origin, dir, this.xrAnchor, panels);
    return best ? { panel: best.panel, t: best.t, u: best.u } : null;
  }

  private handleXrSelect(event: XRInputSourceEvent): void {
    const H = XR_HUD_INTERACTION_CONSTANTS;
    if (!this.xrRefSpace || !this.xrAnchor) {
      return;
    }
    const now = performance.now();
    this.lastNativeSelectMs = now;

    // Clicking empty space (or pulling trigger anywhere) while HUD is dismissed brings panels back
    // without accidentally triggering a hidden button.
    if (!this.hudVisible) {
      this.hudVisible = true;
      this.hudLastInteractionMs = now;
      this.wakeSuppressUntilMs = now + H.selectWakeSuppressMs;
      return;
    }
    // If selectstart of this exact trigger pull just woke the hidden HUD, consume release cleanly.
    if (event.inputSource && this.wakeSuppressedSources.has(event.inputSource)) {
      this.wakeSuppressedSources.delete(event.inputSource);
      this.selectStartHitBySource.delete(event.inputSource);
      this.hudLastInteractionMs = now;
      if (now < this.wakeSuppressUntilMs) {
        return;
      }
    }
    const startHit = event.inputSource ? this.selectStartHitBySource.get(event.inputSource) : undefined;
    if (event.inputSource) {
      this.selectStartHitBySource.delete(event.inputSource);
    }
    const pose = this.getInputRayPose(event.frame, event.inputSource);
    let panelHit: { panel: XrControlPanel; u: number } | null = null;
    if (pose) {
      const origin = pose.transform.position;
      const dir = forwardDirectionFromQuat(pose.transform.orientation);
      const best = this.hitTestHudPanel(origin, dir);
      if (best) {
        panelHit = { panel: best.panel, u: best.u };
      }
    }
    if (startHit && now - startHit.atMs <= H.selectStartRecoilGraceMs) {
      // Preserve `CENTER` / trigger-press targets across trigger-release recoil, preventing
      // slight downward/sideward slip on release from missing or firing adjacent `EXIT`/`FOCUS`.
      if (!panelHit || (startHit.panel.id === 'recenter' && panelHit.panel.id !== 'recenter')) {
        panelHit = { panel: startHit.panel, u: startHit.u };
      }
    }
    if (!panelHit && !pose && event.inputSource) {
      const sourceHover = this.lastHoverBySource.get(event.inputSource);
      if (sourceHover && now - sourceHover.atMs <= H.selectNullPoseHoverGraceMs) {
        panelHit = { panel: sourceHover.panel, u: sourceHover.u };
      }
    }
    if (
      !panelHit &&
      !pose &&
      this.lastHoverControl &&
      now - this.lastHoverControl.atMs <= H.selectNullPoseHoverGraceMs &&
      (!event.inputSource ||
        !this.lastHoverControl.source ||
        this.lastHoverControl.source === event.inputSource)
    ) {
      panelHit = { panel: this.lastHoverControl.panel, u: this.lastHoverControl.u };
    }
    this.hudLastInteractionMs = now;
    if (!panelHit) {
      return;
    }
    this.executePanelAction(panelHit.panel, panelHit.u);
  }

  private updateControllerInteractions(frame: XRFrame, frameTimeMs = performance.now()): void {
    const H = XR_HUD_INTERACTION_CONSTANTS;
    this.hoverControlId = null;
    this.seekHoverFrac = null;
    this.hoverHitLocal = null;
    this.controllerRays = [];

    if (!this.xrSession || !this.xrRefSpace || !this.xrAnchor) {
      return;
    }

    const now = performance.now();
    const sources = this.xrSession.inputSources;
    let anyButtonOrStickActive = false;
    let hoveredDockArea = false;
    let pendingGamepadClick: { panel: XrControlPanel; u: number } | null = null;
    let pendingRecenter = false;
    let pendingStickSeekDir: -1 | 0 | 1 = 0;
    const panels = this.getActiveXrPanels();

    if (sources) {
      for (const source of sources) {
        let sourceButtonActive = false;
        let sourceButtonRisingEdge = false;
        let sourcePrimaryActive = false;
        let sourcePrimaryReleased = false;
        let sourceFaceButtonPressed = false;
        let sourceThumbstickHeld = false;
        let sourceThumbstickPressed = false;
        const gp = source.gamepad;
        if (gp) {
          const prev = this.prevGamepadButtons.get(source) ?? [];
          const next: boolean[] = [];
          const buttons = gp.buttons ?? [];
          for (let i = 0; i < buttons.length; i++) {
            const btn = buttons[i];
            // Require deliberate click for trackpad/thumbstick (i=2/3) so resting a thumb on
            // force-sensitive touchpads never latches `wasActive=true` and blocks real clicks.
            const threshold = i === 2 || i === 3 ? H.thumbstickPressThreshold : H.buttonActiveThreshold;
            const active = Boolean(
              btn && (btn.pressed || (typeof btn.value === 'number' && btn.value >= threshold)),
            );
            next[i] = active;
            const wasActive = Boolean(prev[i]);
            if (active && i !== 1) {
              sourceButtonActive = true;
            }
            if (active && !wasActive) {
              sourceButtonRisingEdge = true;
            }
            if (i === 0) {
              sourcePrimaryActive = active;
              if (wasActive && !active) {
                sourcePrimaryReleased = true;
              }
            }
            if (i === 2 || i === 3) {
              if (active) {
                sourceThumbstickHeld = true;
              }
              if (active && !wasActive) {
                sourceThumbstickPressed = true;
              }
            }
            if ((i === 4 || i === 5) && active && !wasActive) {
              sourceFaceButtonPressed = true;
            }
          }
          this.prevGamepadButtons.set(source, next);
          const axes = gp.axes ?? [];
          for (let i = 0; i < axes.length; i++) {
            if (Math.abs(axes[i] ?? 0) >= H.axisWakeThreshold) {
              sourceButtonActive = true;
              sourceButtonRisingEdge = true;
              break;
            }
          }
          const prevStick = this.stickSeekState.get(source) ?? { dir: 0 as const, nextRepeatMs: 0 };
          const stickDir: -1 | 0 | 1 =
            this.videoHudState.hasVideo && !sourceThumbstickHeld && !sourceThumbstickPressed
              ? readHorizontalStickSeekDir(gp, prevStick.dir)
              : 0;
          if (stickDir === 0) {
            if (prevStick.dir !== 0) {
              this.stickSeekState.set(source, { dir: 0, nextRepeatMs: 0 });
            }
          } else if (stickDir !== prevStick.dir) {
            this.stickSeekState.set(source, {
              dir: stickDir,
              nextRepeatMs: frameTimeMs + XR_STICK_SEEK_CONSTANTS.initialRepeatDelayMs,
            });
            if (pendingStickSeekDir === 0) {
              pendingStickSeekDir = stickDir;
            }
          } else if (frameTimeMs >= prevStick.nextRepeatMs) {
            this.stickSeekState.set(source, {
              dir: stickDir,
              nextRepeatMs: frameTimeMs + XR_STICK_SEEK_CONSTANTS.repeatIntervalMs,
            });
            if (pendingStickSeekDir === 0) {
              pendingStickSeekDir = stickDir;
            }
          }
        }

        const pose = this.getInputRayPose(frame, source);
        const o = pose?.transform.position ?? null;
        const d = pose ? forwardDirectionFromQuat(pose.transform.orientation) : null;

        let bestHitT = Infinity;
        let sourceBestPanel: XrControlPanel | null = null;
        let sourceBestU = 0.5;
        if (pose && o && d && this.hudVisible) {
          const hitResult = findBestXrControlPanelHit(o, d, this.xrAnchor, panels);
          if (hitResult.hoveredDockArea) {
            hoveredDockArea = true;
          }
          if (hitResult.best) {
            const { panel, t, u, v } = hitResult.best;
            bestHitT = t;
            sourceBestPanel = panel;
            sourceBestU = u;
            this.hoverControlId = panel.id;
            this.hoverHitLocal = {
              x: panel.x + (u - 0.5) * panel.width,
              y: panel.y + (0.5 - v) * panel.height,
              z: panel.z,
            };
            this.lastHoverBySource.set(source, { panel, u, atMs: now });
            this.lastHoverControl = { panel, u, atMs: now, source };
            if (panel.id === 'video-seek') {
              this.seekHoverFrac = Math.max(0, Math.min(1, (u - H.seekTrackLeftUv) / H.seekTrackSpanUv));
            }
          }
        }

        if (sourceButtonActive || sourceButtonRisingEdge) {
          anyButtonOrStickActive = true;
          if (!this.hudVisible && sourceButtonRisingEdge) {
            this.hudVisible = true;
            this.hudLastInteractionMs = now;
            this.wakeSuppressUntilMs = now + H.wakeSuppressMs;
            if (sourcePrimaryActive) {
              this.wakeSuppressedSources.add(source);
            }
          } else if (this.hudVisible) {
            this.hudLastInteractionMs = now;
          }
        }

        if (
          (!sourcePrimaryActive && !sourcePrimaryReleased && this.wakeSuppressedSources.has(source)) ||
          (now >= this.wakeSuppressUntilMs && this.wakeSuppressedSources.has(source))
        ) {
          this.wakeSuppressedSources.delete(source);
        }

        // Thumbstick/touchpad click (xr-standard button[3]/button[2]) ALWAYS recenters immediately,
        // even when the controller ray rests over the video HUD dock.
        if (sourceThumbstickPressed) {
          pendingRecenter = true;
          this.hudLastInteractionMs = now;
        }

        // Gamepad fallback click for HUD buttons when analog trigger / face button doesn't emit `select`.
        if (sourcePrimaryReleased && this.wakeSuppressedSources.has(source)) {
          this.wakeSuppressedSources.delete(source);
        } else if (
          this.hudVisible &&
          sourceBestPanel &&
          (sourcePrimaryReleased || (sourceFaceButtonPressed && now >= this.wakeSuppressUntilMs)) &&
          now - this.lastNativeSelectMs > H.nativeSelectDedupMs
        ) {
          if (!pendingGamepadClick) {
            pendingGamepadClick = { panel: sourceBestPanel, u: sourceBestU };
          }
        }

        if (pose && o && d && source.targetRayMode !== 'gaze' && this.hudVisible) {
          const rayLength =
            bestHitT < Infinity
              ? bestHitT
              : Math.max(H.rayMinLengthMeters, this.screenDistance + H.rayScreenOvershootMeters);
          this.controllerRays.push([
            o.x,
            o.y,
            o.z,
            o.x + d.x * rayLength,
            o.y + d.y * rayLength,
            o.z + d.z * rayLength,
          ]);
        }
      }
    }

    if (
      this.hoverControlId === null &&
      this.lastHoverControl &&
      now - this.lastHoverControl.atMs > H.hoverExpiryMs
    ) {
      this.lastHoverControl = null;
    }
    if (pendingRecenter) {
      this.hudLastInteractionMs = now;
      this.recenter();
      return;
    }
    if (pendingGamepadClick) {
      this.hudLastInteractionMs = now;
      this.executePanelAction(pendingGamepadClick.panel, pendingGamepadClick.u);
      return;
    }
    if (pendingStickSeekDir !== 0) {
      this.hudVisible = true;
      this.hudLastInteractionMs = now;
      this.onVideoAction?.({
        type: 'seek-delta',
        deltaSeconds: pendingStickSeekDir * XR_STICK_SEEK_CONSTANTS.stepSeconds,
      });
      return;
    }

    if (!this.hudVisible) {
      return;
    }

    if (this.hoverControlId !== null || hoveredDockArea || anyButtonOrStickActive) {
      this.hudLastInteractionMs = now;
    } else if (now - this.hudLastInteractionMs >= XR_HUD_AUTO_HIDE_MS) {
      this.hudVisible = false;
      this.hoverControlId = null;
      this.seekHoverFrac = null;
      this.hoverHitLocal = null;
      this.controllerRays = [];
    }
  }

  private onXrFrame = (time: number, frame: XRFrame): void => {
    if (this.disposed || !this.xrSession || !this.xrRefSpace) {
      return;
    }
    this.xrSession.requestAnimationFrame(this.onXrFrame);
    this.onBeforeFrame?.();

    const xrSpan = traceStart('AS:gl.onXrFrame', 'AutoSpatializer: Renderer');
    const pose = frame.getViewerPose(this.xrRefSpace);
    const baseLayer = this.xrSession.renderState.baseLayer;
    if (!pose || !baseLayer) {
      traceEnd(xrSpan);
      return;
    }
    this.xrFramesPresented++;

    const R = XR_RECENTER_CONSTANTS;
    const isZeroOriginPose =
      Math.abs(pose.transform.position.x) < R.zeroPoseEps &&
      Math.abs(pose.transform.position.y) < R.zeroPoseEps &&
      Math.abs(pose.transform.position.z) < R.zeroPoseEps &&
      Math.abs(pose.transform.orientation.x) < R.zeroPoseEps &&
      Math.abs(pose.transform.orientation.y) < R.zeroPoseEps &&
      Math.abs(pose.transform.orientation.z) < R.zeroPoseEps;
    // Only treat an exact (0,0,0) identity pose during cold startup (or emulatedPosition) as
    // untracked; a SteamVR local-floor recenter legitimately lands on (0, eyeY, 0) + identity!
    const isZeroIdentityPose =
      Boolean(pose.emulatedPosition) ||
      (this.xrFramesPresented <= R.coldStartZeroPoseMaxFrames && isZeroOriginPose);
    const curPos = pose.transform.position;
    const curAnchor = computeAnchorFromViewerTransform(curPos, pose.transform.orientation);
    const wallNowMs = performance.now();
    const frameTimeMs = Number.isFinite(time) && time > 0 ? time : wallNowMs;
    const dtMs = this.lastXrFrameTimeMs >= 0 ? frameTimeMs - this.lastXrFrameTimeMs : -1;
    this.lastXrFrameTimeMs = frameTimeMs;
    const T_ADAPT = THERMAL_ADAPTATION_CONFIG;
    if (this.xrFramesPresented > T_ADAPT.warmupFrames && dtMs > 0 && dtMs <= T_ADAPT.maxValidFrameDeltaMs) {
      this.updateRuntimeThermalTier(dtMs);
    }

    const yawSnappedToZero = Math.abs(curAnchor.yaw) < R.originSnapMaxAbsYawRad;
    const snappedToOrigin = Math.hypot(curPos.x, curPos.z) < R.originSnapMaxRadiusMeters && yawSnappedToZero;

    if (this.xrBlurReturnUntilMs > 0 || this.xrBlurReturnFramesLeft > 0) {
      if (this.xrBlurReturnFramesLeft > 0) {
        this.xrBlurReturnFramesLeft--;
      }
      const expired =
        wallNowMs > this.xrBlurReturnUntilMs &&
        (this.xrBlurReturnFramesLeft <= 0 ||
          wallNowMs > this.xrBlurReturnUntilMs + R.blurReturnHardTimeoutMs);
      if (expired) {
        this.xrBlurReturnUntilMs = 0;
        this.xrBlurReturnFramesLeft = 0;
        this.xrPreBlurPos = null;
        this.xrPreBlurYaw = null;
      } else if (this.xrAnchor && !isZeroIdentityPose) {
        const refPos = this.xrPreBlurPos ?? this.lastXrViewerPos;
        const refYaw = this.xrPreBlurYaw ?? this.lastXrViewerYaw;
        let shouldBlurRecenter = false;
        if (refPos && refYaw !== null) {
          const rawDiff = curAnchor.yaw - refYaw;
          const deltaYaw = Math.abs(Math.atan2(Math.sin(rawDiff), Math.cos(rawDiff)));
          const distPos = Math.hypot(curPos.x - refPos.x, curPos.y - refPos.y, curPos.z - refPos.z);
          if (deltaYaw >= R.blurReturnMinDeltaYawRad || distPos >= R.blurReturnMinDistMeters) {
            shouldBlurRecenter = true;
          }
        }
        if (!shouldBlurRecenter && snappedToOrigin) {
          const anchorYawDiff = Math.abs(
            Math.atan2(
              Math.sin(curAnchor.yaw - this.xrAnchor.yaw),
              Math.cos(curAnchor.yaw - this.xrAnchor.yaw),
            ),
          );
          const anchorDist = Math.hypot(
            curPos.x - this.xrAnchor.x,
            curPos.y - this.xrAnchor.y,
            curPos.z - this.xrAnchor.z,
          );
          if (anchorYawDiff >= R.blurReturnAnchorDeltaYawRad || anchorDist >= R.blurReturnAnchorDistMeters) {
            shouldBlurRecenter = true;
          }
        }
        if (shouldBlurRecenter) {
          this.xrBlurReturnUntilMs = 0;
          this.xrBlurReturnFramesLeft = 0;
          this.xrPreBlurPos = null;
          this.xrPreBlurYaw = null;
          this.recenter();
        }
      }
    } else if (
      this.xrAnchor &&
      this.lastXrViewerPos &&
      this.lastXrViewerYaw !== null &&
      !isZeroIdentityPose &&
      dtMs > 0 &&
      dtMs <= R.originSnapMaxDtMs
    ) {
      // Catch both local-floor origin snaps (slow or fast) and off-origin seated runtime recenters
      // where the viewer pose teleports instantaneously across a single XR frame.
      const rawDiff = curAnchor.yaw - this.lastXrViewerYaw;
      const deltaYaw = Math.abs(Math.atan2(Math.sin(rawDiff), Math.cos(rawDiff)));
      const distPos = Math.hypot(
        curPos.x - this.lastXrViewerPos.x,
        curPos.y - this.lastXrViewerPos.y,
        curPos.z - this.lastXrViewerPos.z,
      );
      const dtSec = Math.max(R.minDtSecClamp, dtMs / 1000);
      const fastFrame = dtMs <= R.fastTeleportMaxDtMs;
      const originSnapRecenter =
        snappedToOrigin &&
        (deltaYaw >= R.originSnapHoldMinDeltaYawRad ||
          distPos >= R.originSnapHoldMinDistMeters ||
          (fastFrame &&
            ((deltaYaw >= R.fastTeleportMinDeltaYawRad &&
              deltaYaw / dtSec >= R.fastTeleportMinYawSpeedRadPerSec) ||
              (distPos >= R.fastTeleportMinDistMeters &&
                distPos / dtSec >= R.fastTeleportMinSpeedMetersPerSec))));
      const anyOriginTeleport =
        yawSnappedToZero &&
        fastFrame &&
        ((deltaYaw >= R.anyOriginTeleportMinDeltaYawRad &&
          deltaYaw / dtSec >= R.anyOriginTeleportMinYawSpeedRadPerSec) ||
          (distPos >= R.anyOriginTeleportMinDistMeters &&
            distPos / dtSec >= R.anyOriginTeleportMinSpeedMetersPerSec));
      if (originSnapRecenter || anyOriginTeleport) {
        this.recenter();
      }
    }
    if (!isZeroIdentityPose) {
      this.lastXrViewerPos = { x: curPos.x, y: curPos.y, z: curPos.z };
      this.lastXrViewerYaw = curAnchor.yaw;
    }
    if (
      !this.xrAnchor ||
      (this.xrAnchorWasDefaultZero &&
        !isZeroIdentityPose &&
        this.xrFramesPresented <= R.coldStartZeroPoseMaxFrames)
    ) {
      this.xrAnchor = curAnchor;
      this.xrAnchorWasDefaultZero = isZeroIdentityPose;
    }

    this.updateControllerInteractions(frame, frameTimeMs);
    // Re-anchor immediately on the same frame if controller RECENTER / thumbstick click
    // cleared `this.xrAnchor`, preventing a null-anchor crash and keeping the screen centered.
    if (!this.xrAnchor) {
      this.xrAnchor = curAnchor;
      this.xrAnchorWasDefaultZero = isZeroIdentityPose;
    }
    const modelMatrix = buildAnchorModelMatrixInto(this.xrAnchor, this.anchorModelMat);
    if (this.onXrPoseUpdate) {
      this.onXrPoseUpdate(
        computeXrAudioPose(
          pose.transform.position,
          pose.transform.orientation,
          this.xrAnchor,
          this.screenDistance,
        ),
      );
    }

    const isArPassthrough = this.xrMode === 'immersive-ar';
    const gl = this.gl;
    // Update shared 1024x576 RGB-guided JBU depth + 2-step background inpainting offscreen buffers,
    // zero-mipmap-flush 1080p Catmull-Rom upscaler (for <1080p media), and ambient mood ONCE/frame.
    this.updateSrUpscaleBuffer(this.srMaxTargetW, this.srMaxTargetH, false);
    this.updateGuidedDisocclusionBuffers();
    this.updateAmbientEnvironmentBuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, baseLayer.framebuffer);
    gl.disable(gl.SCISSOR_TEST);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    if (isArPassthrough) {
      gl.clearColor(0, 0, 0, 0);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    } else {
      gl.clearColor(BACKDROP_RGB[0], BACKDROP_RGB[1], BACKDROP_RGB[2], 1.0);
      gl.disable(gl.BLEND);
    }
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const xrFovBounds = extractXrBinocularFovTangents(pose.views.map((v) => v.projectionMatrix));
    const xrScreenSize = computeComfortableScreenSize(this.mediaAspect, this.screenDistance, xrFovBounds);
    this.prepareScreenFrame(true, isArPassthrough, xrFovBounds);
    const showHud = this.hudVisible;
    if (showHud) {
      this.refreshDynamicPanelTextures();
    }
    const panels = showHud ? this.getActiveXrPanels() : [];
    for (const view of pose.views) {
      if (typeof view.requestViewportScale === 'function') {
        view.requestViewportScale(this.activeXrViewportScale);
      }
      const vp = baseLayer.getViewport(view);
      if (!vp) {
        continue;
      }
      gl.viewport(vp.x, vp.y, vp.width, vp.height);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(vp.x, vp.y, vp.width, vp.height);
      if (isArPassthrough) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      } else {
        gl.disable(gl.BLEND);
      }
      const proj = view.projectionMatrix;
      const eyeView = view.transform.inverse.matrix;
      const eyePos = view.transform.position ?? pose.transform.position;
      if (!isArPassthrough) {
        this.drawIblEnvironment(proj, eyeView, eyePos);
      }
      this.rebindScreenPass();
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.drawScreenEye(
        proj,
        eyeView,
        modelMatrix,
        isArPassthrough ? undefined : { screenSize: xrScreenSize, distance: this.screenDistance },
      );
      if (showHud || this.hoverHitLocal || this.controllerRays.length > 0) {
        this.drawXrOverlaysForEye(proj, eyeView, modelMatrix, panels, eyePos);
      }
    }
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(null);
    traceEnd(xrSpan);
  };

  private startDesktopLoop(): void {
    const tick = () => {
      if (this.disposed || this.xrSession) {
        return;
      }
      this.rafId = requestAnimationFrame(tick);
      this.onBeforeFrame?.();

      this.yaw += (this.targetYaw - this.yaw) * 0.12;
      this.pitch += (this.targetPitch - this.pitch) * 0.12;
      this.renderDesktopFrame();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private renderDesktopFrame(): void {
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, this.activeDesktopMaxDpr);
    const cssW =
      this.hasObservedResize && this.cachedCssWidth >= 16 ? this.cachedCssWidth : this.canvas.clientWidth;
    const cssH =
      this.hasObservedResize && this.cachedCssHeight >= 16 ? this.cachedCssHeight : this.canvas.clientHeight;
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (w < 16 || h < 16) {
      return;
    }
    const frameSpan = traceStart('AS:gl.renderDesktopFrame', 'AutoSpatializer: Renderer');
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const renderViewW = this.previewMode === 'sbs' ? Math.max(1, Math.floor(w / 2)) : w;
    this.updateSrUpscaleBuffer(this.srMaxTargetW, this.srMaxTargetH, renderViewW < this.srMaxTargetW * 0.85);
    this.updateGuidedDisocclusionBuffers();
    this.updateAmbientEnvironmentBuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.colorMask(true, true, true, true);
    gl.clearColor(BACKDROP_RGB[0], BACKDROP_RGB[1], BACKDROP_RGB[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    this.lastDesktopFovBounds = this.computeDesktopFovBounds(w, h);
    this.prepareScreenFrame(false, false, this.lastDesktopFovBounds);
    if (this.onXrPoseUpdate) {
      const sinYaw = Math.sin(this.yaw);
      const cosYaw = Math.cos(this.yaw);
      const cosPitch = Math.cos(this.pitch);
      this.onXrPoseUpdate({
        listenerPos: { x: 0, y: 0, z: 0 },
        listenerForward: {
          x: -sinYaw * cosPitch,
          y: Math.sin(this.pitch),
          z: -cosYaw * cosPitch,
        },
        listenerUp: { x: 0, y: 1, z: 0 },
        screenWorldPos: { x: 0, y: -0.04, z: DESKTOP_SCREEN_Z },
        screenForward: { x: 0, y: 0, z: 1 },
      });
    }
    const ipdHalf = DESKTOP_IPD_HALF;
    if (this.previewMode === 'sbs') {
      const halfW = Math.floor(w / 2);
      const sbsAspect = halfW / Math.max(1, h);
      const sbsFovY = responsiveDesktopFovY(sbsAspect);
      gl.enable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, halfW, h);
      gl.scissor(0, 0, halfW, h);
      const skyProj = writePerspectiveMatrix(this.projMat, sbsFovY, sbsAspect, 0.05, 50);
      const skyView = writeOrbitViewMatrix(this.viewMat, 0, 0, this.yaw, this.pitch);
      this.drawIblEnvironment(skyProj, skyView);
      const leftProj = writePerspectiveMatrix(this.projMat, sbsFovY, sbsAspect, 0.05, 50, -ipdHalf);
      const leftView = writeOrbitViewMatrix(this.viewMat, -ipdHalf, 0, this.yaw, this.pitch);
      this.rebindScreenPass();
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.drawScreenEye(leftProj, leftView, IDENTITY_MAT4);
      gl.disable(gl.BLEND);
      gl.viewport(halfW, 0, w - halfW, h);
      gl.scissor(halfW, 0, w - halfW, h);
      const skyProjR = writePerspectiveMatrix(this.projMat, sbsFovY, sbsAspect, 0.05, 50);
      const skyViewR = writeOrbitViewMatrix(this.viewMat, 0, 0, this.yaw, this.pitch);
      this.drawIblEnvironment(skyProjR, skyViewR);
      const rightProj = writePerspectiveMatrix(this.projMat, sbsFovY, sbsAspect, 0.05, 50, ipdHalf);
      const rightView = writeOrbitViewMatrix(this.viewMat, ipdHalf, 0, this.yaw, this.pitch);
      this.rebindScreenPass();
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.drawScreenEye(rightProj, rightView, IDENTITY_MAT4);
      gl.disable(gl.BLEND);
      gl.disable(gl.SCISSOR_TEST);
    } else if (this.previewMode === 'anaglyph') {
      const anaAspect = w / Math.max(1, h);
      const anaFovY = responsiveDesktopFovY(anaAspect);
      gl.viewport(0, 0, w, h);
      gl.colorMask(true, false, false, true);
      this.drawScreenEye(
        writePerspectiveMatrix(this.projMat, anaFovY, anaAspect, 0.05, 50, -ipdHalf),
        writeOrbitViewMatrix(this.viewMat, -ipdHalf, 0, this.yaw, this.pitch),
        IDENTITY_MAT4,
      );
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.colorMask(false, true, true, true);
      this.drawScreenEye(
        writePerspectiveMatrix(this.projMat, anaFovY, anaAspect, 0.05, 50, ipdHalf),
        writeOrbitViewMatrix(this.viewMat, ipdHalf, 0, this.yaw, this.pitch),
        IDENTITY_MAT4,
      );
      gl.colorMask(true, true, true, true);
    } else {
      const monoAspect = w / Math.max(1, h);
      const proj = writePerspectiveMatrix(
        this.projMat,
        responsiveDesktopFovY(monoAspect),
        monoAspect,
        0.05,
        50,
      );
      gl.viewport(0, 0, w, h);
      const monoView = writeOrbitViewMatrix(this.viewMat, 0, 0, this.yaw, this.pitch);
      this.drawIblEnvironment(proj, monoView);
      this.rebindScreenPass();
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.drawScreenEye(proj, monoView, IDENTITY_MAT4);
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
    traceEnd(frameSpan);
  }

  private computeDesktopFovBounds(viewportW: number, viewportH: number): FovTangentBounds {
    const viewW = this.previewMode === 'sbs' ? Math.max(1, Math.floor(viewportW / 2)) : viewportW;
    const aspect = viewW / Math.max(1, viewportH);
    const fovY = responsiveDesktopFovY(aspect);
    const tanHalfV = Math.tan(fovY * 0.5);
    // Keep ~8% framing margin inside desktop preview windows so SBS/parallax borders stay
    // unclipped while WebXR headsets receive the full 82°x58° grand theater screen.
    return {
      tanHalfH: tanHalfV * aspect * 0.88,
      tanHalfV: tanHalfV * 0.9,
    };
  }

  /**
   * Computes current C0-continuous depth cross-fade progress `[0, 1]` and refreshes the
   * shared 512x288 offscreen buffers (`guidedDepthTex` via RGB-guided JBU, followed by
   * 2-step ping-pong directional background disocclusion inpainting into `bgInpaintTexB`)
   * ONCE per frame whenever color, depth, crop, or cross-fade progress changed.
   */
  private updateGuidedDisocclusionBuffers(): void {
    let depthLerp = 1.0;
    if (this.depthTransitionDurationMs > 0) {
      const elapsed = performance.now() - this.depthTransitionStartMs;
      const t = Math.max(0, Math.min(1, elapsed / this.depthTransitionDurationMs));
      depthLerp = evaluateDepthTransitionEase(t);
      if (t >= 1) {
        this.depthTransitionDurationMs = 0;
      }
    }
    const cropKey = `${this.cropRect.x}:${this.cropRect.y}:${this.cropRect.width}:${this.cropRect.height}`;
    // Expire aged optical-flow references automatically so stalled depth requests never
    // drive stale block-match warps across subsequent live video frames.
    const flowActive =
      this.activeEnableOpticalFlow &&
      this.hasFlowRef &&
      this.flowRefCapturedAtMs > 0 &&
      performance.now() - this.flowRefCapturedAtMs <= OPTICAL_FLOW_CONSTANTS.maxFlowRefAgeMs;
    const flowStateChanged = flowActive !== this.lastFlowActive;
    // Keep 90Hz depth crossfades smooth without ease-out tail snap flicker.
    const lerpChanged =
      Math.abs(depthLerp - this.lastGuidedLerp) > this.activeJbuCrossfadeStepThresh ||
      (depthLerp >= 0.999 && this.lastGuidedLerp < 0.999);
    const cropChanged = cropKey !== this.lastGuidedCropKey;
    if (!this.guidedBuffersDirty && !lerpChanged && !cropChanged && !flowStateChanged) {
      return;
    }
    if (this.hasFlowRef && !flowActive) {
      this.hasFlowRef = false;
      this.flowRefCapturedAtMs = 0;
      this.inpaintColorDirty = true;
    }
    this.lastFlowActive = flowActive;
    this.guidedBuffersDirty = false;
    this.lastGuidedLerp = depthLerp;
    this.lastGuidedCropKey = cropKey;

    const gl = this.gl;
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.bindVertexArray(this.envVao);

    // Optional Pass 0 (Live video only): 128x72 GPU coarse optical-flow estimation between
    // the exact depth-reference color snapshot and live `colorTex`. Runs ONLY when a fresh
    // video frame or depth reference arrives (skipping ~67% of redundant 90Hz crossfade passes!).
    if (flowActive && (this.flowColorDirty || cropChanged)) {
      this.flowColorDirty = false;
      gl.viewport(0, 0, FLOW_FBO_W, FLOW_FBO_H);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.flowLiveFbo);
      gl.useProgram(this.flowDownsampleProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
      gl.uniform1i(this.uFlowDownColorTexLoc, 0);
      gl.uniform4f(
        this.uFlowDownCropRect,
        this.cropRect.x,
        this.cropRect.y,
        this.cropRect.width,
        this.cropRect.height,
      );
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      const refUnit = this.flowActiveIdx === 0 ? 10 : 11;
      const refTex = this.flowActiveIdx === 0 ? this.flowRefTexA : this.flowRefTexB;
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.flowFieldFbo);
      gl.useProgram(this.flowProgram);
      gl.activeTexture(gl.TEXTURE0 + 12);
      gl.bindTexture(gl.TEXTURE_2D, this.flowLiveTex);
      gl.uniform1i(this.uFlowLiveTexLoc, 12);
      gl.activeTexture(gl.TEXTURE0 + refUnit);
      gl.bindTexture(gl.TEXTURE_2D, refTex);
      gl.uniform1i(this.uFlowRefTexLoc, refUnit);
      gl.uniform2f(this.uFlowTexel, 1 / FLOW_FBO_W, 1 / FLOW_FBO_H);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // Pass A: RGB-Guided Joint Bilateral Upsampling + Background Envelope -> guidedDepthTex (TEXTURE5)
    gl.viewport(0, 0, this.guidedFboW, this.guidedFboH);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.guidedDepthFbo);
    gl.useProgram(this.jbuProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.uniform1i(this.uJbuColorTexLoc, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.uniform1i(this.uJbuDepthTexLoc, 1);
    gl.activeTexture(gl.TEXTURE0 + 3);
    gl.bindTexture(gl.TEXTURE_2D, this.prevDepthTex);
    gl.uniform1i(this.uJbuPrevDepthTexLoc, 3);
    gl.activeTexture(gl.TEXTURE0 + 13);
    gl.bindTexture(gl.TEXTURE_2D, this.flowFieldTex);
    gl.uniform1i(this.uJbuFlowTexLoc, 13);
    gl.uniform1f(this.uJbuHasFlow, flowActive ? 1.0 : 0.0);
    gl.uniform2f(
      this.uJbuMaxFlowUv,
      OPTICAL_FLOW_CONSTANTS.maxFlowTexels / FLOW_FBO_W,
      OPTICAL_FLOW_CONSTANTS.maxFlowTexels / FLOW_FBO_H,
    );
    gl.uniform1f(this.uJbuDepthLerp, depthLerp);
    gl.uniform2f(this.uJbuDepthTexel, this.depthTexel[0], this.depthTexel[1]);
    gl.uniform4f(
      this.uJbuCropRect,
      this.cropRect.x,
      this.cropRect.y,
      this.cropRect.width,
      this.cropRect.height,
    );
    const jbuColorMipLod = this.colorTexMipmapped && this.colorTexW > 1920 ? 0.55 : 0.0;
    gl.uniform1f(this.uJbuColorMipLod, jbuColorMipLod);
    gl.uniform1f(this.uJbuFastMode, this.activeJbuFastMode ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const inpaintStep =
      this.activeTier === 'low'
        ? THERMAL_ADAPTATION_CONFIG.lowTierInpaintCrossfadeStepThresh
        : THERMAL_ADAPTATION_CONFIG.inpaintCrossfadeStepThresh;
    const needInpaint =
      this.activeTier === 'high' ||
      this.activeInpaintPasses === 2 ||
      this.inpaintColorDirty ||
      cropChanged ||
      Math.abs(depthLerp - this.lastInpaintLerp) >= inpaintStep ||
      (depthLerp >= 0.999 && this.lastInpaintLerp < 0.999);
    if (needInpaint) {
      this.inpaintColorDirty = false;
      this.lastInpaintLerp = depthLerp;
      gl.viewport(0, 0, this.inpaintFboW, this.inpaintFboH);
      gl.useProgram(this.inpaintProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
      gl.uniform1i(this.uInpaintSrcTexLoc, 0);
      gl.activeTexture(gl.TEXTURE0 + 5);
      gl.bindTexture(gl.TEXTURE_2D, this.guidedDepthTex);
      gl.uniform1i(this.uInpaintGuidedTexLoc, 5);
      const inpaintTexelW =
        this.activeInpaintPasses === 1
          ? Math.min(this.inpaintFboW, THERMAL_ADAPTATION_CONFIG.singlePassInpaintCanonicalW)
          : this.inpaintFboW;
      const inpaintTexelH =
        this.activeInpaintPasses === 1
          ? Math.min(this.inpaintFboH, THERMAL_ADAPTATION_CONFIG.singlePassInpaintCanonicalH)
          : this.inpaintFboH;
      gl.uniform2f(this.uInpaintTexel, 1 / inpaintTexelW, 1 / inpaintTexelH);
      gl.uniform4f(
        this.uInpaintCropRect,
        this.cropRect.x,
        this.cropRect.y,
        this.cropRect.width,
        this.cropRect.height,
      );
      if (this.activeInpaintPasses === 1) {
        // Single-pass directional background disocclusion fill (low-end / thermal tier)
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bgInpaintFboB);
        gl.uniform1f(this.uInpaintPassIndex, 2.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      } else {
        // Pass B1: Directional background disocclusion fill (colorTex -> bgInpaintTexA)
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bgInpaintFboA);
        gl.uniform1f(this.uInpaintPassIndex, 0.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // Pass B2: Extended background disocclusion propagation (bgInpaintTexA -> bgInpaintTexB)
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bgInpaintFboB);
        gl.activeTexture(gl.TEXTURE0 + 6);
        gl.bindTexture(gl.TEXTURE_2D, this.bgInpaintTexA);
        gl.uniform1i(this.uInpaintSrcTexLoc, 6);
        gl.uniform1f(this.uInpaintPassIndex, 1.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
  }

  /**
   * Refreshes the tiny 16x8 ping-pong GPU ambient mood texture with a calm ~0.45s
   * exponential time constant (instant snap on very first frame) when Adaptive Ambient
   * Mood is active, costing < 0.01ms with zero CPU readback or flickering.
   */
  private updateAmbientEnvironmentBuffer(): void {
    if (this.vrEnvironment !== 'ambient' || this.envAmbActiveFrames <= 0) {
      return;
    }
    if (
      this.activeTier === 'low' &&
      !this.envAmbSnapNext &&
      this.envAmbActiveFrames % THERMAL_ADAPTATION_CONFIG.lowTierAmbientUpdateStride !== 0
    ) {
      this.envAmbActiveFrames--;
      return;
    }
    const now = performance.now();
    const dtSec =
      this.envAmbLastUpdateMs > 0
        ? Math.max(0.008, Math.min(0.1, (now - this.envAmbLastUpdateMs) / 1000))
        : 1 / 60;
    this.envAmbLastUpdateMs = now;
    // Ultra-slow ~2.2s ambient EMA time constant prevents fast video cuts/flashes from
    // pulsing peripheral brightness or triggering visual-vestibular vection.
    const alpha = this.envAmbSnapNext ? 1.0 : 1 - Math.exp(-dtSec / 2.2);
    this.envAmbSnapNext = false;
    this.envAmbActiveFrames--;

    const gl = this.gl;
    const readTex = this.envAmbReadIdx === 0 ? this.envAmbTexA : this.envAmbTexB;
    const readUnit = this.envAmbReadIdx === 0 ? 8 : 9;
    const writeFbo = this.envAmbReadIdx === 0 ? this.envAmbFboB : this.envAmbFboA;

    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.viewport(0, 0, ENV_AMB_W, ENV_AMB_H);
    gl.bindVertexArray(this.envVao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, writeFbo);
    gl.useProgram(this.envAmbProgram);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.uniform1i(this.uAmbColorTexLoc, 0);
    gl.activeTexture(gl.TEXTURE0 + readUnit);
    gl.bindTexture(gl.TEXTURE_2D, readTex);
    gl.uniform1i(this.uAmbPrevTexLoc, readUnit);
    gl.uniform4f(
      this.uAmbCropRect,
      this.cropRect.x,
      this.cropRect.y,
      this.cropRect.width,
      this.cropRect.height,
    );
    gl.uniform1f(this.uAmbAlpha, alpha);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    this.envAmbReadIdx ^= 1;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
  }

  /**
   * Pass 1 of the live 2-pass WebGL2 GPU upscaler: reconstructs sub-HD
   * (360p/480p/540p/720p) media via 5-tap anti-ringing Catmull-Rom into `srUpscaleTex`
   * (TEXTURE14) ONCE per uploaded frame, capped to the active render viewport so Pass 2
   * RCAS sharpens directly at 1:1 display resolution without mipmap downscale blur.
   */
  private updateSrUpscaleBuffer(
    viewportMaxW = this.srMaxTargetW,
    viewportMaxH = this.srMaxTargetH,
    wantMipmaps = false,
  ): void {
    const wantActive =
      this.activeSrPasses === 2 && this.superResolution === 'gpu' && this.colorTexW > 2 && this.colorTexH > 2;
    if (!wantActive) {
      this.srUpscaleActive = false;
      return;
    }
    const cropW = Math.max(1, Math.round(this.colorTexW * this.cropRect.width));
    const cropH = Math.max(1, Math.round(this.colorTexH * this.cropRect.height));
    const effMaxW = Math.min(this.srMaxTargetW, Math.max(640, Math.round(viewportMaxW)));
    const effMaxH = Math.min(this.srMaxTargetH, Math.max(360, Math.round(viewportMaxH)));
    const target = computeGpuSrTargetDimensions(cropW, cropH, effMaxW, effMaxH);
    if (!target.active) {
      this.srUpscaleActive = false;
      return;
    }

    const cropKey =
      `${this.cropRect.x}:${this.cropRect.y}:${this.cropRect.width}:${this.cropRect.height}:` +
      `${this.colorTexW}x${this.colorTexH}`;
    const sizeChanged = this.srUpscaleW !== target.width || this.srUpscaleH !== target.height;
    const mipModeChanged = wantMipmaps !== this.srUpscaleMipmapped;
    if (
      !this.srUpscaleDirty &&
      !sizeChanged &&
      !mipModeChanged &&
      cropKey === this.lastSrCropKey &&
      this.srUpscaleActive
    ) {
      return;
    }

    const gl = this.gl;
    if (sizeChanged || mipModeChanged) {
      gl.activeTexture(gl.TEXTURE0 + 14);
      gl.bindTexture(gl.TEXTURE_2D, this.srUpscaleTex);
      if (mipModeChanged) {
        gl.texParameteri(
          gl.TEXTURE_2D,
          gl.TEXTURE_MIN_FILTER,
          wantMipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR,
        );
        this.srUpscaleMipmapped = wantMipmaps;
      }
      if (sizeChanged) {
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          target.width,
          target.height,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          null,
        );
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.srUpscaleFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.srUpscaleTex, 0);
        this.srUpscaleW = target.width;
        this.srUpscaleH = target.height;
      }
    }

    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.viewport(0, 0, this.srUpscaleW, this.srUpscaleH);
    gl.bindVertexArray(this.envVao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.srUpscaleFbo);
    gl.useProgram(this.easuProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.uniform1i(this.uEasuColorTexLoc, 0);
    gl.uniform4f(
      this.uEasuCropRect,
      this.cropRect.x,
      this.cropRect.y,
      this.cropRect.width,
      this.cropRect.height,
    );
    gl.uniform2f(this.uEasuSrcSize, cropW, cropH);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (wantMipmaps) {
      gl.activeTexture(gl.TEXTURE0 + 14);
      gl.bindTexture(gl.TEXTURE_2D, this.srUpscaleTex);
      gl.generateMipmap(gl.TEXTURE_2D);
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);

    this.srUpscaleActive = true;
    this.srUpscaleDirty = false;
    this.lastSrCropKey = cropKey;
  }

  /**
   * Binds `screenProgram`, textures, and uploads view-independent uniforms once per frame
   * so stereo eyes only issue projection/view/model matrix updates + two-layer draws.
   */
  private prepareScreenFrame(
    isXr: boolean,
    isArPassthrough: boolean,
    fovBounds?: FovTangentBounds | null,
  ): void {
    const gl = this.gl;
    const distance = isXr ? this.screenDistance : Math.abs(DESKTOP_SCREEN_Z);
    const screenSize = computeComfortableScreenSize(this.mediaAspect, distance, fovBounds);

    const bounds = applyVrComfortBounds({
      depthScale: this.depthScale,
      convergence: this.convergence,
      curvature: this.curvature,
      comfortMode: this.comfortMode,
    });
    const presetCfg = getDepthPresetConfig(this.depthPreset);
    const effectiveDepthScale = isXr
      ? computeXrEffectiveDepthScale(bounds.depthScale, distance, this.depthPreset, this.comfortMode)
      : this.comfortMode
        ? bounds.depthScale * DESKTOP_VIEW_CONFIG.comfortDepthMultiplier
        : bounds.depthScale;
    const convergence = bounds.convergence;
    const curvature = bounds.curvature;
    const popOutScale = bounds.popOutScale;
    const depthContrast = isXr
      ? this.comfortMode
        ? Math.min(presetCfg.depthContrast, DESKTOP_VIEW_CONFIG.xrComfortMaxDepthContrast)
        : presetCfg.depthContrast
      : 1.0;

    const depthBlend =
      this.firstDepthAtMs === null
        ? 0
        : Math.min(1, (performance.now() - this.firstDepthAtMs) / DESKTOP_VIEW_CONFIG.firstDepthFadeInMs);

    gl.useProgram(this.screenProgram);
    gl.bindVertexArray(this.screenVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    if (this.srUpscaleActive) {
      gl.activeTexture(gl.TEXTURE0 + 14);
      gl.bindTexture(gl.TEXTURE_2D, this.srUpscaleTex);
      gl.uniform1i(this.uColorTexLoc, 14);
    } else {
      gl.uniform1i(this.uColorTexLoc, 0);
    }

    gl.activeTexture(gl.TEXTURE0 + 5);
    gl.bindTexture(gl.TEXTURE_2D, this.guidedDepthTex);
    gl.uniform1i(this.uGuidedDepthTexLoc, 5);

    gl.activeTexture(gl.TEXTURE0 + 7);
    gl.bindTexture(gl.TEXTURE_2D, this.bgInpaintTexB);
    gl.uniform1i(this.uBgInpaintTexLoc, 7);

    gl.uniform2f(this.uScreenSize, screenSize.width, screenSize.height);
    if (this.srUpscaleActive) {
      gl.uniform4f(this.uCropRect, 0, 0, 1, 1);
    } else {
      gl.uniform4f(
        this.uCropRect,
        this.cropRect.x,
        this.cropRect.y,
        this.cropRect.width,
        this.cropRect.height,
      );
    }
    gl.uniform1f(this.uScreenZ, -distance);
    gl.uniform1f(this.uDepthScale, effectiveDepthScale);
    gl.uniform1f(this.uConvergence, convergence);
    gl.uniform1f(this.uCurvature, curvature);
    gl.uniform1f(this.uPopOutScale, popOutScale);
    gl.uniform1f(this.uEdgeFeather, bounds.edgeFeather);
    gl.uniform1f(this.uDepthBlend, depthBlend);
    gl.uniform1f(this.uDepthContrast, depthContrast);
    if (this.srUpscaleActive) {
      gl.uniform2f(this.uColorTexel, 1 / this.srUpscaleW, 1 / this.srUpscaleH);
    } else {
      gl.uniform2f(this.uColorTexel, this.colorTexel[0], this.colorTexel[1]);
    }
    gl.uniform2f(this.uGridStep, 1 / this.gridCols, 1 / this.gridRows);
    // Keep full Catmull-Rom + RCAS acuity on upscaled <1080p media, while using calm
    // anti-shimmer sharpening (0.22) on already-native >=1080p WebXR streams near display PPD.
    const srSharpen =
      this.superResolution === 'off'
        ? 0
        : this.superResolution === 'gpu'
          ? this.srUpscaleActive
            ? 0.68
            : isXr
              ? 0.22
              : 0.42
          : 0.25;
    gl.uniform1f(this.uSrSharpen, srSharpen);
    const noMipPrefilter = this.srUpscaleActive ? !this.srUpscaleMipmapped : !this.colorTexMipmapped;
    gl.uniform1f(this.uNoMipPrefilter, noMipPrefilter ? 1 : 0);
    // Soft 6.5% portal vignette in VR Comfort; 0.8% in VR (hidden behind bezel), 0.4% on desktop.
    gl.uniform1f(this.uPortalFeather, this.comfortMode ? 0.065 : isXr ? 0.008 : 0.004);
    gl.uniform3f(this.uScreenBackdrop, BACKDROP_RGB[0], BACKDROP_RGB[1], BACKDROP_RGB[2]);
    gl.uniform1f(this.uArPassthrough, isArPassthrough ? 1 : 0);
    gl.uniform1f(this.uLayer0Fast, this.activeLayer0Fast ? 1 : 0);
    gl.uniform1f(this.uLowEndSr, this.activeLayer1SrTaps === 1 ? 2 : this.activeLayer1SrTaps === 3 ? 1 : 0);
  }

  private drawIblEnvironment(
    proj: Float32Array,
    eyeView: Float32Array,
    eyePos?: { x: number; y: number; z: number },
  ): void {
    const gl = this.gl;
    writeSkyRayMatrixInto(proj, eyeView, this.skyRayMat);
    gl.depthMask(false);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.envProgram);
    gl.bindVertexArray(this.envVao);

    gl.activeTexture(gl.TEXTURE0 + 4);
    gl.bindTexture(gl.TEXTURE_2D, this.envTex);
    gl.uniform1i(this.uEnvTexLoc, 4);

    const ambUnit = this.envAmbReadIdx === 0 ? 8 : 9;
    const ambTex = this.envAmbReadIdx === 0 ? this.envAmbTexA : this.envAmbTexB;
    gl.activeTexture(gl.TEXTURE0 + ambUnit);
    gl.bindTexture(gl.TEXTURE_2D, ambTex);
    gl.uniform1i(this.uEnvAmbTexLoc, ambUnit);

    const modeVal = this.vrEnvironment === 'ambient' ? 0 : this.vrEnvironment === 'void' ? 1 : 2;
    gl.uniform1f(this.uEnvMode, modeVal);

    const anchorYaw = this.xrAnchor ? this.xrAnchor.yaw : 0;
    gl.uniform3f(this.uEnvScreenForward, -Math.sin(anchorYaw), 0, -Math.cos(anchorYaw));
    const eyeRelX = eyePos ? (this.xrAnchor ? eyePos.x - this.xrAnchor.x : eyePos.x) : 0;
    const eyeRelY = eyePos ? (this.xrAnchor ? eyePos.y - this.xrAnchor.y : 0) : 0;
    const eyeRelZ = eyePos ? (this.xrAnchor ? eyePos.z - this.xrAnchor.z : eyePos.z) : 0;
    gl.uniform3f(this.uEnvEyeRelPos, eyeRelX, eyeRelY, eyeRelZ);
    gl.uniformMatrix3fv(this.uEnvSkyRayMat, false, this.skyRayMat);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
  }

  private rebindScreenPass(): void {
    const gl = this.gl;
    gl.useProgram(this.screenProgram);
    gl.bindVertexArray(this.screenVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    if (this.srUpscaleActive) {
      gl.activeTexture(gl.TEXTURE0 + 14);
      gl.bindTexture(gl.TEXTURE_2D, this.srUpscaleTex);
      gl.activeTexture(gl.TEXTURE0);
    }
    gl.activeTexture(gl.TEXTURE0 + 5);
    gl.bindTexture(gl.TEXTURE_2D, this.guidedDepthTex);
    gl.activeTexture(gl.TEXTURE0 + 7);
    gl.bindTexture(gl.TEXTURE_2D, this.bgInpaintTexB);
  }

  private drawScreenEye(
    proj: Float32Array,
    view: Float32Array,
    model: Float32Array,
    xrBezel?: { screenSize: { width: number; height: number }; distance: number },
  ): void {
    const gl = this.gl;
    gl.uniformMatrix4fv(this.uScreenProj, false, proj);
    gl.uniformMatrix4fv(this.uScreenView, false, view);
    gl.uniformMatrix4fv(this.uScreenModel, false, model);
    // Two-Layer Disocclusion Rendering (watertight with zero rubber-sheet stretching):
    // 1) Layer 0: Smooth background envelope with directional disocclusion inpainting and
    //    hardware polygonOffset (2.0, 4.0) so Layer 1 always wins cleanly with zero Z-fighting.
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(2.0, 4.0);
    gl.uniform1f(this.uLayerMode, 0.0);
    gl.drawElements(gl.TRIANGLES, this.screenIndexCount, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);

    // Draw the depth-tested 3D cinema bezel between Layer 0 (recessed bg) and Layer 1 (pop-out
    // foreground) so recessed border pixels stay neatly behind the frame while popped-out people
    // physically break ahead of it with zero depth-buffer border seams.
    if (xrBezel) {
      this.drawXrScreenFrame(proj, view, model, xrBezel.screenSize, xrBezel.distance);
      this.rebindScreenPass();
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }

    if (this.activeLayer1Passes === 1) {
      // Low-end / balanced tier: single-pass Layer 1 with 4-tap Tent-RGSS saves 1 full mesh draw/eye.
      gl.uniform1f(this.uLayerMode, 3.0);
      gl.drawElements(gl.TRIANGLES, this.screenIndexCount, gl.UNSIGNED_SHORT, 0);
    } else {
      // High tier: 2a) Opaque Core writing exact depth, 2b) depth-read-only 8-tap RGSS AA fringe.
      gl.uniform1f(this.uLayerMode, 1.0);
      gl.drawElements(gl.TRIANGLES, this.screenIndexCount, gl.UNSIGNED_SHORT, 0);
      gl.depthMask(false);
      gl.uniform1f(this.uLayerMode, 2.0);
      gl.drawElements(gl.TRIANGLES, this.screenIndexCount, gl.UNSIGNED_SHORT, 0);
      gl.depthMask(true);
    }
  }

  private writeRayQuadInto(
    ray: [number, number, number, number, number, number],
    eyePos: { x: number; y: number; z: number },
    out: Float32Array,
  ): void {
    const [ox, oy, oz, ex, ey, ez] = ray;
    const dx = ex - ox;
    const dy = ey - oy;
    const dz = ez - oz;
    const mx = (ox + ex) * 0.5;
    const my = (oy + ey) * 0.5;
    const mz = (oz + ez) * 0.5;
    const vx = eyePos.x - mx;
    const vy = eyePos.y - my;
    const vz = eyePos.z - mz;
    let sx = dy * vz - dz * vy;
    let sy = dz * vx - dx * vz;
    let sz = dx * vy - dy * vx;
    let len = Math.hypot(sx, sy, sz);
    if (len < 1e-5) {
      sx = -dz;
      sy = 0;
      sz = dx;
      len = Math.hypot(sx, sy, sz);
      if (len < 1e-5) {
        sx = 1;
        sy = 0;
        sz = 0;
        len = 1;
      }
    }
    const invLen = 1 / len;
    sx *= invLen;
    sy *= invLen;
    sz *= invLen;

    // Camera-facing laser ribbon half-widths in meters: narrow at origin, slightly wider at tip.
    const H = XR_HUD_INTERACTION_CONSTANTS;
    const hw0 = H.rayNearHalfWidthMeters;
    const hw1 = H.rayFarHalfWidthMeters;
    const x0 = ox - sx * hw0;
    const y0 = oy - sy * hw0;
    const z0 = oz - sz * hw0;
    const x1 = ox + sx * hw0;
    const y1 = oy + sy * hw0;
    const z1 = oz + sz * hw0;
    const x2 = ex - sx * hw1;
    const y2 = ey - sy * hw1;
    const z2 = ez - sz * hw1;
    const x3 = ex + sx * hw1;
    const y3 = ey + sy * hw1;
    const z3 = ez + sz * hw1;

    // Triangle 1: v0, v1, v2
    out[0] = x0;
    out[1] = y0;
    out[2] = z0;
    out[3] = -1;
    out[4] = 0;
    out[5] = x1;
    out[6] = y1;
    out[7] = z1;
    out[8] = 1;
    out[9] = 0;
    out[10] = x2;
    out[11] = y2;
    out[12] = z2;
    out[13] = -1;
    out[14] = 1;
    // Triangle 2: v2, v1, v3
    out[15] = x2;
    out[16] = y2;
    out[17] = z2;
    out[18] = -1;
    out[19] = 1;
    out[20] = x1;
    out[21] = y1;
    out[22] = z1;
    out[23] = 1;
    out[24] = 0;
    out[25] = x3;
    out[26] = y3;
    out[27] = z3;
    out[28] = 1;
    out[29] = 1;
  }

  private drawXrOverlaysForEye(
    proj: Float32Array,
    view: Float32Array,
    model: Float32Array,
    panels: XrControlPanel[],
    eyePos: { x: number; y: number; z: number },
  ): void {
    const gl = this.gl;
    // Render active HUD panels, hover reticle, and 3D laser beams cleanly on top so
    // popped-out 3D foreground video (-1.04m) never occludes the ray-caster or controls.
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.useProgram(this.panelProgram);
    gl.bindVertexArray(this.panelVao);
    gl.uniformMatrix4fv(this.uPanelProj, false, proj);
    gl.uniformMatrix4fv(this.uPanelView, false, view);
    gl.uniformMatrix4fv(this.uPanelModel, false, model);

    const H = XR_HUD_INTERACTION_CONSTANTS;
    gl.activeTexture(gl.TEXTURE2);
    gl.uniform1i(this.uPanelTexLoc, 2);
    for (const panel of panels) {
      gl.bindTexture(gl.TEXTURE_2D, this.getTextureForPanelId(panel.id));
      gl.uniform3f(this.uPanelOffset, panel.x, panel.y, panel.z);
      gl.uniform2f(this.uPanelSize, panel.width, panel.height);
      const isHovered = this.hoverControlId === panel.id;
      const highlight = isHovered ? (panel.id === 'video-seek' ? H.seekHoverHighlight : 1) : 0;
      gl.uniform1f(this.uPanelHighlight, highlight);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    if (this.hoverHitLocal) {
      gl.bindTexture(gl.TEXTURE_2D, this.reticleTex);
      gl.uniform3f(
        this.uPanelOffset,
        this.hoverHitLocal.x,
        this.hoverHitLocal.y,
        this.hoverHitLocal.z + H.reticleZOffsetMeters,
      );
      gl.uniform2f(this.uPanelSize, H.reticleSizeMeters, H.reticleSizeMeters);
      gl.uniform1f(this.uPanelHighlight, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    if (this.controllerRays.length > 0) {
      gl.useProgram(this.rayProgram);
      gl.bindVertexArray(this.rayVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.rayVbo);
      gl.uniformMatrix4fv(this.uRayProj, false, proj);
      gl.uniformMatrix4fv(this.uRayView, false, view);
      for (const ray of this.controllerRays) {
        this.writeRayQuadInto(ray, eyePos, this.rayScratch);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.rayScratch);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
    }
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
  }

  /** Draws a depth-tested 3D cinema bezel at `z = -distance` so pop-out subjects break in front. */
  private drawXrScreenFrame(
    proj: Float32Array,
    view: Float32Array,
    model: Float32Array,
    screenSize: { width: number; height: number },
    distance: number,
  ): void {
    const gl = this.gl;
    const F = XR_SCREEN_FRAME_CONSTANTS;
    const halfW = screenSize.width * 0.5;
    const halfH = screenSize.height * 0.5;
    const bezelW = Math.max(
      F.minWidthMeters,
      Math.min(F.maxWidthMeters, Math.min(screenSize.width, screenSize.height) * F.widthFrac),
    );
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.bezelProgram);
    gl.bindVertexArray(this.panelVao);
    gl.uniformMatrix4fv(this.uBezelProj, false, proj);
    gl.uniformMatrix4fv(this.uBezelView, false, view);
    gl.uniformMatrix4fv(this.uBezelModel, false, model);
    gl.uniform2f(this.uBezelInnerHalf, halfW * (1 - F.innerInsetFrac), halfH * (1 - F.innerInsetFrac));
    gl.uniform2f(this.uBezelOuterHalf, halfW + bezelW, halfH + bezelW);
    gl.uniform1f(this.uBezelScreenZ, -distance);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.resizeObserver?.disconnect();
    this.cleanupPointerListeners();
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.xrSession) {
      void this.xrSession.end().catch(() => {});
      this.xrSession = null;
    }
    this.panelTexSizes.clear();
    const gl = this.gl;
    gl.deleteTexture(this.colorTex);
    gl.deleteTexture(this.depthTex);
    gl.deleteTexture(this.prevDepthTex);
    gl.deleteTexture(this.envTex);
    gl.deleteTexture(this.guidedDepthTex);
    gl.deleteTexture(this.bgInpaintTexA);
    gl.deleteTexture(this.bgInpaintTexB);
    gl.deleteTexture(this.envAmbTexA);
    gl.deleteTexture(this.envAmbTexB);
    gl.deleteTexture(this.flowRefTexA);
    gl.deleteTexture(this.flowRefTexB);
    gl.deleteTexture(this.flowLiveTex);
    gl.deleteTexture(this.flowFieldTex);
    gl.deleteTexture(this.srUpscaleTex);
    gl.deleteFramebuffer(this.guidedDepthFbo);
    gl.deleteFramebuffer(this.bgInpaintFboA);
    gl.deleteFramebuffer(this.bgInpaintFboB);
    gl.deleteFramebuffer(this.envAmbFboA);
    gl.deleteFramebuffer(this.envAmbFboB);
    gl.deleteFramebuffer(this.flowRefFboA);
    gl.deleteFramebuffer(this.flowRefFboB);
    gl.deleteFramebuffer(this.flowLiveFbo);
    gl.deleteFramebuffer(this.flowFieldFbo);
    gl.deleteFramebuffer(this.srUpscaleFbo);
    gl.deleteTexture(this.recenterPanelTex);
    gl.deleteTexture(this.exitPanelTex);
    gl.deleteTexture(this.dockBgPanelTex);
    gl.deleteTexture(this.reticleTex);
    gl.deleteTexture(this.prevPanelTex);
    gl.deleteTexture(this.backPanelTex);
    gl.deleteTexture(this.playPausePanelTex);
    gl.deleteTexture(this.fwdPanelTex);
    gl.deleteTexture(this.nextPanelTex);
    gl.deleteTexture(this.seekBarPanelTex);
    gl.deleteTexture(this.srModePanelTex);
    gl.deleteTexture(this.envModePanelTex);
    gl.deleteTexture(this.depthPresetPanelTex);
    gl.deleteTexture(this.depthMinusPanelTex);
    gl.deleteTexture(this.depthPlusPanelTex);
    gl.deleteTexture(this.depthFocusPanelTex);
    gl.deleteVertexArray(this.screenVao);
    gl.deleteBuffer(this.screenVbo);
    gl.deleteBuffer(this.screenEbo);
    gl.deleteVertexArray(this.panelVao);
    gl.deleteBuffer(this.panelVbo);
    gl.deleteVertexArray(this.rayVao);
    gl.deleteBuffer(this.rayVbo);
    gl.deleteVertexArray(this.envVao);
    gl.deleteBuffer(this.envVbo);
    gl.deleteProgram(this.screenProgram);
    gl.deleteProgram(this.panelProgram);
    gl.deleteProgram(this.rayProgram);
    gl.deleteProgram(this.envProgram);
    gl.deleteProgram(this.jbuProgram);
    gl.deleteProgram(this.inpaintProgram);
    gl.deleteProgram(this.envAmbProgram);
    gl.deleteProgram(this.flowDownsampleProgram);
    gl.deleteProgram(this.flowProgram);
    gl.deleteProgram(this.easuProgram);
    gl.deleteProgram(this.bezelProgram);
  }
}
