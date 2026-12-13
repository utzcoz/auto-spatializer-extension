import type { DepthPreset, SuperResolutionMode, VrEnvironmentMode } from './types';

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface QuatLike {
  x: number;
  y: number;
  z: number;
  w: number;
}

export interface VrAnchor {
  x: number;
  y: number;
  z: number;
  yaw: number;
}

export interface LocalPanelBounds {
  x: number;
  y: number;
  z: number;
  width: number;
  height: number;
}

export interface ComfortBoundsOutput {
  depthScale: number;
  convergence: number;
  curvature: number;
  popOutScale: number;
  edgeFeather: number;
}

export interface DepthPresetConfig {
  id: DepthPreset;
  label: string;
  shortLabel: string;
  depthScale: number;
  convergence: number;
  curvature: number;
  comfortMode: boolean;
  xrDepthBoost: number;
  depthContrast: number;
}

export const SPATIAL_PROJECTION_CONSTANTS = {
  /** Max screen-edge parabolic bend in meters at curvature=1; higher wraps corners deeper toward viewer. */
  curveMaxBendMeters: 0.95,
  /** Downward vertical screen offset in meters; aligns seated horizon slightly below optical center. */
  eyeDropMeters: 0.04,
  /** Minimum edgeFeather activating border vignette; matches GLSL smoothstep guard. */
  edgeFeatherGuard: 0.001,
  /** Background recession feather width as fraction of edgeFeather; narrower than foreground pop feather. */
  bgFeatherScale: 0.25,
  /** Minimum background border feather UV fraction when edgeFeather > edgeFeatherGuard. */
  bgFeatherMin: 0.005,
  /** Linear diopter slope multiplier; scales relief together with DEPTH_PRESETS.xrDepthBoost before tanh. */
  linearGain: 1.44,
  /** Attenuated linear slope behind convergence plane in comfort mode; limits deep-room recess pull. */
  comfortBgGain: 0.65,
  /** Soft-knee tanh foreground pop ceiling (diopters) in standard XR modes; paired with linearGain. */
  maxPopDiopters: 0.95,
  /** Soft-knee tanh foreground pop ceiling (diopters) when comfortMode is enabled. */
  comfortMaxPopDiopters: 0.08,
  /** Soft-knee tanh background recess ceiling (diopters) in standard XR modes. */
  maxRecessDiopters: 0.15,
  /** Soft-knee tanh background recess ceiling (diopters) in comfort mode. */
  comfortMaxRecessDiopters: 0.075,
  /** Fraction of baseInvZ bounding background recess delta; paired with minInvZFrac. */
  maxRecessInvZFrac: 0.46,
  /** Minimum fraction of baseInvZ after recess clamping; paired with maxRecessInvZFrac. */
  minInvZFrac: 0.46,
  /** Hard minimum foreground Z distance (meters) from eye; prevents near-clipping / extreme vergence. */
  minDepthMeters: 0.9,
  /** Upper clamp on monotonic cubic S-curve contrast; must stay <= 1.45 so slope 3 - 2*c stays positive. */
  maxDepthContrast: 1.4,
} as const;

export const FOCUS_CATEGORY_THRESHOLDS = {
  /** Max convergence classified as 'pop' (plane behind midground subjects for foreground stand-out). */
  popMaxConvergence: 0.45,
  /** Max convergence classified as 'mid'; higher values fall into 'deep' diorama framing. */
  midMaxConvergence: 0.6,
} as const;

export const XR_DEPTH_SCALE_BOUNDS = {
  /** Minimum clamped screen viewing distance (m) for XR depth scaling; paired with maxDistanceMeters. */
  minDistanceMeters: 1.1,
  /** Maximum clamped screen viewing distance (m) for XR depth scaling. */
  maxDistanceMeters: 6.0,
  /** Reference focal distance (m) where distanceFactor equals 1.0 to keep diopter depth invariant. */
  focalRefDistanceMeters: 2.0,
  /** Floor on distanceFactor so close virtual screens keep noticeable volume. */
  minDistanceFactor: 0.7,
  /** Ceiling on distanceFactor so distant screens do not exceed binocular disparity comfort. */
  maxDistanceFactor: 2.5,
  /** Ceiling on preset xrDepthBoost when comfortMode is true; throttles aggressive pop presets. */
  comfortMaxXrBoost: 1.15,
  /** Max effectiveDepthScale relative to viewing distance; keeps nearest pop safely ahead of eye. */
  maxDepthToDistanceRatio: 0.85,
} as const;

export const SCREEN_FOV_MARGINS = {
  /** Minimum plausible eye half-FOV tangent when parsing WebXR projection matrices. */
  minValidEyeTan: 0.25,
  /** Lower/upper clamps on extracted symmetric binocular horizontal/vertical half-FOV tangents. */
  minTanClampH: 0.45,
  minTanClampV: 0.4,
  maxTanClamp: 2.0,
  /** Horizontal overlap safety fill (leaves 6% margin vs headset binocular overlap edge). */
  horizontalOverlapFill: 0.94,
  /** Vertical overlap safety fill (reserves 16% height below screen so XR_HUD_LAYOUT dock never overlaps). */
  verticalOverlapFill: 0.84,
  /** Aspect ratio safety bounds for computeComfortableScreenSize. */
  minAspect: 0.25,
  maxAspect: 4.0,
} as const;

export const VR_COMFORT_CLAMPS = {
  /** Comfort-mode clamps: narrower depthScale, deeper convergence, softer popOut and border feather. */
  comfort: {
    minDepthScale: 0.06,
    maxDepthScale: 0.3,
    minConvergence: 0.6,
    maxConvergence: 0.85,
    minCurvature: 0.0,
    maxCurvature: 0.3,
    popOutScale: 0.55,
    edgeFeather: 0.14,
  },
  /** Standard-mode clamps: pop-out convergence down to 0.22 with crisp unfeathered edges. */
  standard: {
    minDepthScale: 0.05,
    maxDepthScale: 0.55,
    minConvergence: 0.22,
    maxConvergence: 0.85,
    minCurvature: 0.0,
    maxCurvature: 0.45,
    popOutScale: 1.0,
    edgeFeather: 0.0,
  },
  /** Threshold on popOutScale distinguishing comfort mode (< 0.8) from standard mode in projection math. */
  comfortPopOutThreshold: 0.8,
  /** Minimum absScreenZ (m) preventing divide-by-zero in baseInvZ / depthRatio. */
  minAbsScreenZ: 0.5,
} as const;

export const XR_RAYCAST_CONSTANTS = {
  /** Minimum |localDz| before ray is treated as parallel to panel plane. */
  parallelEps: 1e-4,
  /** Maximum valid raycast hit distance (m). */
  maxRayDistanceMeters: 12,
  /** Strict normalized half-extent inside panel bounds; hits inside beat neighboring margin hits. */
  strictHalfExtent: 0.5,
  /** Relaxed X/Y half-extents for easier VR controller/hand aiming around button edges. */
  relaxedHalfExtentX: 0.53,
  relaxedHalfExtentY: 0.56,
  /** Hit-distance delta (m) within which two HUD panels count as coplanar for center-distance tiebreak. */
  coplanarToleranceMeters: 0.002,
} as const;

export const XR_HUD_LAYOUT = {
  /** HUD Z distance as fraction of screen distance; pulls controls slightly closer for comfortable aiming. */
  distanceFraction: 0.84,
  minDistanceMeters: 1.15,
  maxDistanceMeters: 2.2,
  /** Reference HUD distance (m) at which normalized layout dimensions equal 1:1 meters. */
  refDistanceMeters: 1.68,
  /** Vertical downward tangent for dock top edge; clears 54-deg cinema screen under verticalOverlapFill. */
  dockTopTan: 0.46,
  /** Backdrop plane Z offset behind buttons (m) to prevent depth-buffer z-fighting. */
  dockBgZOffsetMeters: 0.014,
  image: {
    dockHeight: 0.36,
    dockWidth: 1.7,
    row1Offset: 0.105,
    row2Offset: 0.258,
    row1Height: 0.128,
    row2Height: 0.106,
  },
  video: {
    dockHeight: 0.455,
    dockWidth: 2.2,
    seekOffset: 0.088,
    transportOffset: 0.222,
    toolsOffset: 0.362,
    seekWidth: 2.0,
    seekHeight: 0.098,
    transportHeight: 0.114,
    playPauseHeight: 0.122,
    toolsHeight: 0.106,
  },
} as const;

export const DEPTH_PRESET_ORDER: readonly DepthPreset[] = [
  'subtle',
  'cinema',
  'portrait',
  'popout',
  'extreme',
];

export const DEPTH_PRESETS: Record<DepthPreset, DepthPresetConfig> = {
  subtle: {
    id: 'subtle',
    label: 'Subtle',
    shortLabel: 'SUBTLE',
    depthScale: 0.14,
    convergence: 0.7,
    curvature: 0.08,
    comfortMode: true,
    xrDepthBoost: 1.0,
    depthContrast: 1.04,
  },
  cinema: {
    id: 'cinema',
    label: 'Cinema 3D',
    shortLabel: 'CINEMA',
    depthScale: 0.28,
    convergence: 0.55,
    curvature: 0.04,
    comfortMode: false,
    xrDepthBoost: 1.68,
    depthContrast: 1.08,
  },
  portrait: {
    id: 'portrait',
    label: 'People / Portrait',
    shortLabel: 'PEOPLE',
    depthScale: 0.36,
    convergence: 0.445,
    curvature: 0.0,
    comfortMode: false,
    xrDepthBoost: 1.85,
    depthContrast: 1.0,
  },
  popout: {
    id: 'popout',
    label: 'Pop-Out',
    shortLabel: 'POP-OUT',
    depthScale: 0.39,
    convergence: 0.43,
    curvature: 0.0,
    comfortMode: false,
    xrDepthBoost: 1.92,
    depthContrast: 1.04,
  },
  extreme: {
    id: 'extreme',
    label: 'Extreme 3D',
    shortLabel: 'EXTREME',
    depthScale: 0.41,
    convergence: 0.41,
    curvature: 0.0,
    comfortMode: false,
    xrDepthBoost: 1.98,
    depthContrast: 1.06,
  },
};

export function nextSuperResolutionMode(current: SuperResolutionMode): SuperResolutionMode {
  if (current === 'off') return 'gpu';
  if (current === 'gpu') return 'ai';
  return 'off';
}

export function nextVrEnvironmentMode(current: VrEnvironmentMode): VrEnvironmentMode {
  if (current === 'ambient') return 'void';
  if (current === 'void') return 'venice';
  return 'ambient';
}

export type FocusCategory = 'pop' | 'mid' | 'deep';

/**
 * Classifies stereo convergence into the user-facing Focus category:
 * - `'pop'` (`<= 0.45`): places the zero-parallax plane behind midground people so their
 *   entire body, shoulders, and face stand vividly forward in 3D space (best for people).
 * - `'mid'` (`<= 0.60`): balanced screen-plane convergence.
 * - `'deep'` (`> 0.60`): window-framed diorama pushing most of the scene behind the screen.
 */
export function classifyFocusCategory(convergence: number): FocusCategory {
  if (convergence <= FOCUS_CATEGORY_THRESHOLDS.popMaxConvergence) {
    return 'pop';
  }
  if (convergence <= FOCUS_CATEGORY_THRESHOLDS.midMaxConvergence) {
    return 'mid';
  }
  return 'deep';
}

export function getDepthPresetConfig(preset?: DepthPreset): DepthPresetConfig {
  if (preset && preset in DEPTH_PRESETS) {
    return DEPTH_PRESETS[preset];
  }
  return DEPTH_PRESETS.portrait;
}

export function nextDepthPreset(current: DepthPreset): DepthPreset {
  const idx = DEPTH_PRESET_ORDER.indexOf(current);
  return DEPTH_PRESET_ORDER[(idx + 1) % DEPTH_PRESET_ORDER.length];
}

export function computeXrEffectiveDepthScale(
  baseDepthScale: number,
  distanceMeters: number,
  preset: DepthPreset,
  comfortMode: boolean,
): number {
  const B = XR_DEPTH_SCALE_BOUNDS;
  const cfg = getDepthPresetConfig(preset);
  const safeDist = clamp(distanceMeters, B.minDistanceMeters, B.maxDistanceMeters);
  // Scale linearly with viewing distance around the 2.0m optical focal plane so the
  // dimensionless depthRatio (effectiveDepth / distance) stays diopter-invariant.
  const distanceFactor = clamp(safeDist / B.focalRefDistanceMeters, B.minDistanceFactor, B.maxDistanceFactor);
  const boost = comfortMode ? Math.min(cfg.xrDepthBoost, B.comfortMaxXrBoost) : cfg.xrDepthBoost;
  const effective = baseDepthScale * distanceFactor * boost;
  return Number(Math.min(safeDist * B.maxDepthToDistanceRatio, effective).toFixed(4));
}

export type XrControlId =
  | 'dock-bg'
  | 'recenter'
  | 'exit'
  | 'video-seek'
  | 'video-prev'
  | 'video-back'
  | 'video-play-pause'
  | 'video-fwd'
  | 'video-next'
  | 'sr-mode'
  | 'env-mode'
  | 'depth-preset'
  | 'depth-minus'
  | 'depth-plus'
  | 'depth-focus';

export interface XrControlPanel extends LocalPanelBounds {
  id: XrControlId;
}

export function buildXrControlPanels(distanceMeters: number, hasVideo: boolean): XrControlPanel[] {
  const L = XR_HUD_LAYOUT;
  // Position HUD dock at 84% of screen distance and below -dockTopTan * absZ so controls
  // cleanly clear the 78x54 deg cinema screen while remaining inside the lower lens sweet spot.
  const absZ = clamp(distanceMeters * L.distanceFraction, L.minDistanceMeters, L.maxDistanceMeters);
  const z = -Number(absZ.toFixed(4));
  const scale = absZ / L.refDistanceMeters;
  const r = (v: number) => Number(v.toFixed(4));
  const dockTopY = -absZ * L.dockTopTan;

  if (!hasVideo) {
    const img = L.image;
    const dockH = img.dockHeight * scale;
    const row1Y = dockTopY - img.row1Offset * scale;
    const row2Y = dockTopY - img.row2Offset * scale;
    return [
      {
        id: 'dock-bg',
        x: 0,
        y: r(dockTopY - dockH * 0.5),
        z: r(z - L.dockBgZOffsetMeters),
        width: r(img.dockWidth * scale),
        height: r(dockH),
      },
      {
        id: 'recenter',
        x: r(-0.53 * scale),
        y: r(row1Y),
        z,
        width: r(0.44 * scale),
        height: r(img.row1Height * scale),
      },
      {
        id: 'env-mode',
        x: 0,
        y: r(row1Y),
        z,
        width: r(0.5 * scale),
        height: r(img.row1Height * scale),
      },
      {
        id: 'exit',
        x: r(0.53 * scale),
        y: r(row1Y),
        z,
        width: r(0.44 * scale),
        height: r(img.row1Height * scale),
      },
      {
        id: 'sr-mode',
        x: r(-0.53 * scale),
        y: r(row2Y),
        z,
        width: r(0.28 * scale),
        height: r(img.row2Height * scale),
      },
      {
        id: 'depth-preset',
        x: r(-0.18 * scale),
        y: r(row2Y),
        z,
        width: r(0.34 * scale),
        height: r(img.row2Height * scale),
      },
      {
        id: 'depth-minus',
        x: r(0.095 * scale),
        y: r(row2Y),
        z,
        width: r(0.16 * scale),
        height: r(img.row2Height * scale),
      },
      {
        id: 'depth-plus',
        x: r(0.275 * scale),
        y: r(row2Y),
        z,
        width: r(0.16 * scale),
        height: r(img.row2Height * scale),
      },
      {
        id: 'depth-focus',
        x: r(0.53 * scale),
        y: r(row2Y),
        z,
        width: r(0.28 * scale),
        height: r(img.row2Height * scale),
      },
    ];
  }

  const vid = L.video;
  const dockH = vid.dockHeight * scale;
  const seekY = dockTopY - vid.seekOffset * scale;
  const transportY = dockTopY - vid.transportOffset * scale;
  const toolsY = dockTopY - vid.toolsOffset * scale;
  return [
    {
      id: 'dock-bg',
      x: 0,
      y: r(dockTopY - dockH * 0.5),
      z: r(z - L.dockBgZOffsetMeters),
      width: r(vid.dockWidth * scale),
      height: r(dockH),
    },
    {
      id: 'video-seek',
      x: 0,
      y: r(seekY),
      z,
      width: r(vid.seekWidth * scale),
      height: r(vid.seekHeight * scale),
    },
    {
      id: 'video-prev',
      x: r(-0.63 * scale),
      y: r(transportY),
      z,
      width: r(0.24 * scale),
      height: r(vid.transportHeight * scale),
    },
    {
      id: 'video-back',
      x: r(-0.35 * scale),
      y: r(transportY),
      z,
      width: r(0.22 * scale),
      height: r(vid.transportHeight * scale),
    },
    {
      id: 'video-play-pause',
      x: 0,
      y: r(transportY),
      z,
      width: r(0.38 * scale),
      height: r(vid.playPauseHeight * scale),
    },
    {
      id: 'video-fwd',
      x: r(0.35 * scale),
      y: r(transportY),
      z,
      width: r(0.22 * scale),
      height: r(vid.transportHeight * scale),
    },
    {
      id: 'video-next',
      x: r(0.63 * scale),
      y: r(transportY),
      z,
      width: r(0.24 * scale),
      height: r(vid.transportHeight * scale),
    },
    {
      id: 'sr-mode',
      x: r(-0.91 * scale),
      y: r(toolsY),
      z,
      width: r(0.24 * scale),
      height: r(vid.toolsHeight * scale),
    },
    {
      id: 'env-mode',
      x: r(-0.605 * scale),
      y: r(toolsY),
      z,
      width: r(0.3 * scale),
      height: r(vid.toolsHeight * scale),
    },
    {
      id: 'depth-preset',
      x: r(-0.275 * scale),
      y: r(toolsY),
      z,
      width: r(0.3 * scale),
      height: r(vid.toolsHeight * scale),
    },
    {
      id: 'depth-minus',
      x: r(-0.02 * scale),
      y: r(toolsY),
      z,
      width: r(0.145 * scale),
      height: r(vid.toolsHeight * scale),
    },
    {
      id: 'depth-plus',
      x: r(0.15 * scale),
      y: r(toolsY),
      z,
      width: r(0.145 * scale),
      height: r(vid.toolsHeight * scale),
    },
    {
      id: 'depth-focus',
      x: r(0.39 * scale),
      y: r(toolsY),
      z,
      width: r(0.28 * scale),
      height: r(vid.toolsHeight * scale),
    },
    {
      id: 'recenter',
      x: r(0.67 * scale),
      y: r(toolsY),
      z,
      width: r(0.22 * scale),
      height: r(vid.toolsHeight * scale),
    },
    {
      id: 'exit',
      x: r(0.91 * scale),
      y: r(toolsY),
      z,
      width: r(0.2 * scale),
      height: r(vid.toolsHeight * scale),
    },
  ];
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

export function forwardDirectionFromQuat(q: QuatLike): Vec3Like {
  // Local -Z rotated by quaternion (x, y, z, w).
  const dirX = -2 * (q.x * q.z + q.w * q.y);
  const dirY = -2 * (q.y * q.z - q.w * q.x);
  const dirZ = -(1 - 2 * (q.x * q.x + q.y * q.y));
  return { x: dirX, y: dirY, z: dirZ };
}

export function upDirectionFromQuat(q: QuatLike): Vec3Like {
  // Local +Y rotated by quaternion (x, y, z, w).
  return {
    x: 2 * (q.x * q.y - q.w * q.z),
    y: 1 - 2 * (q.x * q.x + q.z * q.z),
    z: 2 * (q.y * q.z + q.w * q.x),
  };
}

export function computeAnchorFromViewerTransform(position: Vec3Like, orientation: QuatLike): VrAnchor {
  const fwd = forwardDirectionFromQuat(orientation);
  const xzLen = Math.hypot(fwd.x, fwd.z);
  // Strip pitch and roll so the virtual screen stays upright with gravity.
  const yaw = xzLen > 1e-4 ? Math.atan2(-fwd.x, -fwd.z) : 0;
  return {
    x: position.x,
    y: position.y,
    z: position.z,
    yaw,
  };
}

export function buildAnchorModelMatrixInto(anchor: VrAnchor, out: Float32Array): Float32Array {
  const c = Math.cos(anchor.yaw);
  const s = Math.sin(anchor.yaw);
  // Column-major T(anchor) * Ry(anchor.yaw)
  out[0] = c;
  out[1] = 0;
  out[2] = -s;
  out[3] = 0;
  out[4] = 0;
  out[5] = 1;
  out[6] = 0;
  out[7] = 0;
  out[8] = s;
  out[9] = 0;
  out[10] = c;
  out[11] = 0;
  out[12] = anchor.x;
  out[13] = anchor.y;
  out[14] = anchor.z;
  out[15] = 1;
  return out;
}

export function buildAnchorModelMatrix(anchor: VrAnchor): Float32Array {
  return buildAnchorModelMatrixInto(anchor, new Float32Array(16));
}

export interface FovTangentBounds {
  /** Symmetric horizontal binocular half-FOV tangent (`tan(fovH / 2)`). */
  tanHalfH: number;
  /** Symmetric vertical half-FOV tangent (`tan(fovV / 2)`). */
  tanHalfV: number;
}

// VR cinema angular envelope constants (calibrated IMAX-style immersion at 2.7m):
// - 78° horizontal FOV (tan(39°) = 0.80978): commanding ~4.37m x 2.46m 16:9 canvas at 2.7m
//   while remaining inside the binocular overlap envelope under SCREEN_FOV_MARGINS.
// - 54° vertical FOV (tan(27°) = 0.50953): keeps 4:3, 1:1, and portrait videos tall while
//   leaving clearance above XR_HUD_LAYOUT.dockTopTan (-0.46).
export const DEFAULT_CINEMA_FOV_H_DEG = 78;
export const DEFAULT_CINEMA_FOV_V_DEG = 54;
const DEFAULT_MAX_TAN_HALF_H = Math.tan(((DEFAULT_CINEMA_FOV_H_DEG / 2) * Math.PI) / 180);
const DEFAULT_MAX_TAN_HALF_V = Math.tan(((DEFAULT_CINEMA_FOV_V_DEG / 2) * Math.PI) / 180);

/**
 * Extracts the usable symmetric binocular overlap half-FOV tangents directly from
 * live WebXR asymmetric eye projection matrices (`P[0], P[5], P[8], P[9]`).
 * Keeping the virtual screen inside the binocular overlap prevents monocular edge rivalry.
 */
export function extractXrBinocularFovTangents(
  projectionMatrices: readonly Float32Array[],
): FovTangentBounds | null {
  if (projectionMatrices.length === 0) {
    return null;
  }
  let tanHalfH = Infinity;
  let tanHalfV = Infinity;
  for (let i = 0; i < projectionMatrices.length; i++) {
    const p = projectionMatrices[i];
    if (!p || p.length < 16 || p[0] <= 1e-4 || p[5] <= 1e-4) {
      continue;
    }
    const tanR = (1 + p[8]) / p[0];
    const tanL = (1 - p[8]) / p[0];
    const tanU = (1 + p[9]) / p[5];
    const tanD = (1 - p[9]) / p[5];
    // For stereo pair [left, right], nasal half-FOV (tanR for left, tanL for right) defines
    // the shared binocular overlap; otherwise use conservative min(tanL, tanR).
    const eyeBinocH =
      projectionMatrices.length >= 2
        ? i === 0
          ? tanR
          : i === 1
            ? tanL
            : Math.min(tanL, tanR)
        : Math.min(tanL, tanR);
    const M = SCREEN_FOV_MARGINS;
    if (Number.isFinite(eyeBinocH) && eyeBinocH > M.minValidEyeTan) {
      tanHalfH = Math.min(tanHalfH, eyeBinocH);
    }
    const eyeV = Math.min(tanU, tanD);
    if (Number.isFinite(eyeV) && eyeV > M.minValidEyeTan) {
      tanHalfV = Math.min(tanHalfV, eyeV);
    }
  }
  if (!Number.isFinite(tanHalfH) || !Number.isFinite(tanHalfV)) {
    return null;
  }
  const M = SCREEN_FOV_MARGINS;
  return {
    tanHalfH: clamp(tanHalfH, M.minTanClampH, M.maxTanClamp),
    tanHalfV: clamp(tanHalfV, M.minTanClampV, M.maxTanClamp),
  };
}

export function computeComfortableScreenSize(
  aspect: number,
  distanceMeters: number,
  fovBounds?: FovTangentBounds | null,
): { width: number; height: number } {
  const D = XR_DEPTH_SCALE_BOUNDS;
  const M = SCREEN_FOV_MARGINS;
  const safeDist = clamp(distanceMeters, D.minDistanceMeters, D.maxDistanceMeters);
  const safeAspect = clamp(aspect, M.minAspect, M.maxAspect);
  // Reserve 6% horizontal binocular margin and 16% vertical margin for XR_HUD_LAYOUT dock clearance.
  const maxTanH = fovBounds
    ? Math.min(DEFAULT_MAX_TAN_HALF_H, fovBounds.tanHalfH * M.horizontalOverlapFill)
    : DEFAULT_MAX_TAN_HALF_H;
  const maxTanV = fovBounds
    ? Math.min(DEFAULT_MAX_TAN_HALF_V, fovBounds.tanHalfV * M.verticalOverlapFill)
    : DEFAULT_MAX_TAN_HALF_V;
  const maxWidth = 2 * safeDist * maxTanH;
  const maxHeight = 2 * safeDist * maxTanV;

  let width = maxWidth;
  let height = width / safeAspect;
  if (height > maxHeight) {
    height = maxHeight;
    width = height * safeAspect;
  }
  return {
    width: Number(width.toFixed(4)),
    height: Number(height.toFixed(4)),
  };
}

export function applyVrComfortBounds(params: {
  depthScale: number;
  convergence: number;
  curvature: number;
  comfortMode: boolean;
}): ComfortBoundsOutput {
  const C = params.comfortMode ? VR_COMFORT_CLAMPS.comfort : VR_COMFORT_CLAMPS.standard;
  return {
    depthScale: Number(clamp(params.depthScale, C.minDepthScale, C.maxDepthScale).toFixed(3)),
    convergence: Number(clamp(params.convergence, C.minConvergence, C.maxConvergence).toFixed(3)),
    curvature: Number(clamp(params.curvature, C.minCurvature, C.maxCurvature).toFixed(3)),
    popOutScale: C.popOutScale,
    edgeFeather: C.edgeFeather,
  };
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export interface SpatialVertexProjection {
  x: number;
  y: number;
  z: number;
  screenZ: number;
  rayScale: number;
}

/**
 * Exact TypeScript mirror of `SCREEN_VERT` diopter-bounded soft-knee ray-aligned
 * inverse-depth projection, used by the Objective Spatializer Evaluation system to
 * verify VAC comfort, non-clipped sculptural foreground stand-out, stereo window
 * safety, and zero monocular waving.
 */
export function projectSpatialVertex(params: {
  u: number;
  v: number;
  rawDepth: number;
  screenWidth: number;
  screenHeight: number;
  screenDistance: number;
  depthScale: number;
  convergence: number;
  curvature: number;
  popOutScale: number;
  edgeFeather: number;
  depthContrast: number;
  depthBlend?: number;
  headLocalPos?: Vec3Like;
}): SpatialVertexProjection {
  const P = SPATIAL_PROJECTION_CONSTANTS;
  // 1. Strictly monotonic cubic S-curve contrast around midpoint 0.5:
  //    g(t) = c*t - 4*(c-1)*t^3 preserves exact endpoints (0->0, 1->1) and strictly positive
  //    slope g'(t) >= 3 - 2*c > 0 for c <= 1.45 so faces/noses NEVER hard-clip flat.
  const contrast = clamp(params.depthContrast, 1.0, P.maxDepthContrast);
  const dCent = params.rawDepth - 0.5;
  const shapedDepth = clamp(0.5 + dCent * (contrast - (contrast - 1.0) * 4.0 * dCent * dCent), 0, 1);

  // 2. Reference screen geometry with parabolic horizontal cinema wrap and eye-level drop.
  const centeredX = params.u - 0.5;
  const centeredY = 0.5 - params.v;
  const curveZ = params.curvature * (centeredX * centeredX) * P.curveMaxBendMeters;
  const screenX = centeredX * params.screenWidth;
  const screenY = centeredY * params.screenHeight - P.eyeDropMeters;
  const screenZ = -params.screenDistance + curveZ;

  // 3. Stereo-window perimeter cushion (enabled in VR Comfort mode only):
  //    Guarded on edgeFeather > edgeFeatherGuard to match GLSL ES 3.00 smoothstep safety.
  let edgePop = 1;
  let edgeBg = 1;
  if (params.edgeFeather > P.edgeFeatherGuard) {
    const fxPop =
      smoothstep(0, params.edgeFeather, params.u) * smoothstep(0, params.edgeFeather, 1 - params.u);
    const fyPop =
      smoothstep(0, params.edgeFeather, params.v) * smoothstep(0, params.edgeFeather, 1 - params.v);
    edgePop = fxPop * fyPop;
    const bgFeather = Math.max(P.bgFeatherMin, params.edgeFeather * P.bgFeatherScale);
    edgeBg =
      smoothstep(0, bgFeather, params.u) *
      smoothstep(0, bgFeather, 1 - params.u) *
      smoothstep(0, bgFeather, params.v) *
      smoothstep(0, bgFeather, 1 - params.v);
  }

  // 4. Diopter-bounded C1-continuous projective-linear inverse-depth displacement.
  const absScreenZ = Math.max(VR_COMFORT_CLAMPS.minAbsScreenZ, -screenZ);
  const baseInvZ = 1.0 / absScreenZ;
  const depthRatio = Math.max(0, params.depthScale / absScreenZ);
  const isComfort = params.popOutScale < VR_COMFORT_CLAMPS.comfortPopOutThreshold;
  const dSigned = shapedDepth - params.convergence;
  const depthBlend = params.depthBlend ?? 1.0;

  let deltaInvZ = 0;
  if (dSigned >= 0) {
    const maxPopD = isComfort ? P.comfortMaxPopDiopters : P.maxPopDiopters;
    const rawPopD = dSigned * depthRatio * P.linearGain * params.popOutScale;
    deltaInvZ = maxPopD * Math.tanh(rawPopD / maxPopD) * edgePop * depthBlend;
  } else {
    const maxRecessD = Math.min(
      baseInvZ * P.maxRecessInvZFrac,
      isComfort ? P.comfortMaxRecessDiopters : P.maxRecessDiopters,
    );
    const rawRecessD = -dSigned * depthRatio * (isComfort ? P.comfortBgGain : P.linearGain);
    deltaInvZ = -maxRecessD * Math.tanh(rawRecessD / maxRecessD) * edgeBg * depthBlend;
  }

  // 5. Rigid world-anchored pure perspective ray unprojection:
  //    Locks displaced 3D geometry strictly onto anchor-space perspective rays so monocular
  //    shapes have zero surface shear/anisotropy distortion while keeping full 6DoF parallax.
  const targetInvZ = clamp(baseInvZ + deltaInvZ, baseInvZ * P.minInvZFrac, 1.0 / P.minDepthMeters);
  const zNew = -1.0 / targetInvZ;
  const rayScale = zNew / screenZ;
  return {
    x: screenX * rayScale,
    y: screenY * rayScale,
    z: zNew,
    screenZ,
    rayScale,
  };
}

export function worldToAnchorLocal(worldPos: Vec3Like, anchor: VrAnchor): Vec3Like {
  const dx = worldPos.x - anchor.x;
  const dy = worldPos.y - anchor.y;
  const dz = worldPos.z - anchor.z;
  const c = Math.cos(-anchor.yaw);
  const s = Math.sin(-anchor.yaw);
  return {
    x: dx * c + dz * s,
    y: dy,
    z: -dx * s + dz * c,
  };
}

export function intersectRayWithAnchoredPanel(
  rayOrigin: Vec3Like,
  rayDir: Vec3Like,
  anchor: VrAnchor,
  panelLocal: LocalPanelBounds,
  strictBounds = false,
): { hit: boolean; t: number; u: number; v: number; rawU: number; rawV: number } {
  const localO = worldToAnchorLocal(rayOrigin, anchor);
  const c = Math.cos(-anchor.yaw);
  const s = Math.sin(-anchor.yaw);

  const localOx = localO.x;
  const localOy = localO.y;
  const localOz = localO.z;

  const localDx = rayDir.x * c + rayDir.z * s;
  const localDy = rayDir.y;
  const localDz = -rayDir.x * s + rayDir.z * c;

  const R = XR_RAYCAST_CONSTANTS;
  if (Math.abs(localDz) < R.parallelEps) {
    return { hit: false, t: Infinity, u: 0.5, v: 0.5, rawU: 0.5, rawV: 0.5 };
  }
  const t = (panelLocal.z - localOz) / localDz;
  if (t <= 0 || t > R.maxRayDistanceMeters) {
    return { hit: false, t: Infinity, u: 0.5, v: 0.5, rawU: 0.5, rawV: 0.5 };
  }
  const hitX = localOx + t * localDx;
  const hitY = localOy + t * localDy;
  const halfX = strictBounds ? R.strictHalfExtent : R.relaxedHalfExtentX;
  const halfY = strictBounds ? R.strictHalfExtent : R.relaxedHalfExtentY;
  const hit =
    Math.abs(hitX - panelLocal.x) <= panelLocal.width * halfX &&
    Math.abs(hitY - panelLocal.y) <= panelLocal.height * halfY;
  const rawU = (hitX - panelLocal.x) / Math.max(R.parallelEps, panelLocal.width) + 0.5;
  const rawV = 0.5 - (hitY - panelLocal.y) / Math.max(R.parallelEps, panelLocal.height);
  const u = clamp(rawU, 0, 1);
  const v = clamp(rawV, 0, 1);
  return { hit, t, u, v, rawU, rawV };
}

export interface XrPanelHitResult {
  panel: XrControlPanel;
  t: number;
  u: number;
  v: number;
  strictInside: boolean;
  centerDist: number;
}

/**
 * Raycasts against coplanar XR HUD panels using strict-bounds priority and physical
 * distance-to-center tie-breaking so earlier panels in the array (e.g. `video-next`
 * or `depth-focus`) never steal hits from neighbors like `recenter` (`CENTER`).
 */
export function findBestXrControlPanelHit(
  rayOrigin: Vec3Like,
  rayDir: Vec3Like,
  anchor: VrAnchor,
  panels: readonly XrControlPanel[],
): { best: XrPanelHitResult | null; hoveredDockArea: boolean } {
  let best: XrPanelHitResult | null = null;
  let hoveredDockArea = false;

  for (const panel of panels) {
    const hit = intersectRayWithAnchoredPanel(rayOrigin, rayDir, anchor, panel);
    if (!hit.hit) {
      continue;
    }
    if (panel.id === 'dock-bg') {
      hoveredDockArea = true;
      continue;
    }
    const strictInside = Math.abs(hit.rawU - 0.5) <= 0.5 && Math.abs(hit.rawV - 0.5) <= 0.5;
    const centerDist = Math.hypot((hit.rawU - 0.5) * panel.width, (hit.rawV - 0.5) * panel.height);
    if (!best) {
      best = { panel, t: hit.t, u: hit.u, v: hit.v, strictInside, centerDist };
      continue;
    }
    const coplanar = Math.abs(hit.t - best.t) <= XR_RAYCAST_CONSTANTS.coplanarToleranceMeters;
    const isBetter = coplanar
      ? (strictInside && !best.strictInside) ||
        (strictInside === best.strictInside && centerDist < best.centerDist)
      : hit.t < best.t;
    if (isBetter) {
      best = { panel, t: hit.t, u: hit.u, v: hit.v, strictInside, centerDist };
    }
  }

  return { best, hoveredDockArea };
}
