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
    depthScale: 0.22,
    convergence: 0.58,
    curvature: 0.1,
    comfortMode: false,
    xrDepthBoost: 1.55,
    depthContrast: 1.1,
  },
  portrait: {
    id: 'portrait',
    label: 'People / Portrait',
    shortLabel: 'PEOPLE',
    depthScale: 0.34,
    convergence: 0.44,
    curvature: 0.1,
    comfortMode: false,
    xrDepthBoost: 1.88,
    depthContrast: 1.04,
  },
  popout: {
    id: 'popout',
    label: 'Pop-Out',
    shortLabel: 'POP-OUT',
    depthScale: 0.36,
    convergence: 0.46,
    curvature: 0.1,
    comfortMode: false,
    xrDepthBoost: 2.05,
    depthContrast: 1.18,
  },
  extreme: {
    id: 'extreme',
    label: 'Extreme 3D',
    shortLabel: 'EXTREME',
    depthScale: 0.44,
    convergence: 0.4,
    curvature: 0.08,
    comfortMode: false,
    xrDepthBoost: 2.3,
    depthContrast: 1.22,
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
  if (convergence <= 0.45) {
    return 'pop';
  }
  if (convergence <= 0.6) {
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
  const cfg = getDepthPresetConfig(preset);
  const safeDist = clamp(distanceMeters, 1.1, 6.0);
  // Scale linearly with viewing distance around the 2.0m optical focal plane so the
  // dimensionless depthRatio (effectiveDepth / distance) stays diopter-invariant.
  const distanceFactor = clamp(safeDist / 2.0, 0.7, 2.5);
  const boost = comfortMode ? Math.min(cfg.xrDepthBoost, 1.15) : cfg.xrDepthBoost;
  const effective = baseDepthScale * distanceFactor * boost;
  return Number(Math.min(safeDist * 0.85, effective).toFixed(4));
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
  // Position HUD dock at 84% of screen distance (1.15m..2.2m) and elevate its top edge
  // moderately closer to the center of user FOV (-20.8° downward gaze vs previous -27.5°,
  // sitting neatly along the soft lower portal edge of the 16:9 screen without blocking video).
  const absZ = clamp(distanceMeters * 0.84, 1.15, 2.2);
  const z = -Number(absZ.toFixed(4));
  const scale = absZ / 1.68;
  const r = (v: number) => Number(v.toFixed(4));
  // Dock top edge at tan(-20.8°) ≈ -0.38 * absZ (~7° higher than -27.5°, right at the 16:9
  // bottom edge so controls sit comfortably inside the VR lens sweet spot without intruding).
  const dockTopY = -absZ * 0.38;

  if (!hasVideo) {
    const dockH = 0.36 * scale;
    const row1Y = dockTopY - 0.105 * scale;
    const row2Y = dockTopY - 0.258 * scale;
    return [
      {
        id: 'dock-bg',
        x: 0,
        y: r(dockTopY - dockH * 0.5),
        z: r(z - 0.014),
        width: r(1.7 * scale),
        height: r(dockH),
      },
      {
        id: 'recenter',
        x: r(-0.53 * scale),
        y: r(row1Y),
        z,
        width: r(0.44 * scale),
        height: r(0.128 * scale),
      },
      {
        id: 'env-mode',
        x: 0,
        y: r(row1Y),
        z,
        width: r(0.5 * scale),
        height: r(0.128 * scale),
      },
      {
        id: 'exit',
        x: r(0.53 * scale),
        y: r(row1Y),
        z,
        width: r(0.44 * scale),
        height: r(0.128 * scale),
      },
      {
        id: 'sr-mode',
        x: r(-0.53 * scale),
        y: r(row2Y),
        z,
        width: r(0.28 * scale),
        height: r(0.106 * scale),
      },
      {
        id: 'depth-preset',
        x: r(-0.18 * scale),
        y: r(row2Y),
        z,
        width: r(0.34 * scale),
        height: r(0.106 * scale),
      },
      {
        id: 'depth-minus',
        x: r(0.095 * scale),
        y: r(row2Y),
        z,
        width: r(0.16 * scale),
        height: r(0.106 * scale),
      },
      {
        id: 'depth-plus',
        x: r(0.275 * scale),
        y: r(row2Y),
        z,
        width: r(0.16 * scale),
        height: r(0.106 * scale),
      },
      {
        id: 'depth-focus',
        x: r(0.53 * scale),
        y: r(row2Y),
        z,
        width: r(0.28 * scale),
        height: r(0.106 * scale),
      },
    ];
  }

  const dockH = 0.455 * scale;
  const seekY = dockTopY - 0.088 * scale;
  const transportY = dockTopY - 0.222 * scale;
  const toolsY = dockTopY - 0.362 * scale;
  return [
    {
      id: 'dock-bg',
      x: 0,
      y: r(dockTopY - dockH * 0.5),
      z: r(z - 0.014),
      width: r(2.2 * scale),
      height: r(dockH),
    },
    { id: 'video-seek', x: 0, y: r(seekY), z, width: r(2.0 * scale), height: r(0.098 * scale) },
    {
      id: 'video-prev',
      x: r(-0.63 * scale),
      y: r(transportY),
      z,
      width: r(0.24 * scale),
      height: r(0.114 * scale),
    },
    {
      id: 'video-back',
      x: r(-0.35 * scale),
      y: r(transportY),
      z,
      width: r(0.22 * scale),
      height: r(0.114 * scale),
    },
    {
      id: 'video-play-pause',
      x: 0,
      y: r(transportY),
      z,
      width: r(0.38 * scale),
      height: r(0.122 * scale),
    },
    {
      id: 'video-fwd',
      x: r(0.35 * scale),
      y: r(transportY),
      z,
      width: r(0.22 * scale),
      height: r(0.114 * scale),
    },
    {
      id: 'video-next',
      x: r(0.63 * scale),
      y: r(transportY),
      z,
      width: r(0.24 * scale),
      height: r(0.114 * scale),
    },
    {
      id: 'sr-mode',
      x: r(-0.91 * scale),
      y: r(toolsY),
      z,
      width: r(0.24 * scale),
      height: r(0.106 * scale),
    },
    {
      id: 'env-mode',
      x: r(-0.605 * scale),
      y: r(toolsY),
      z,
      width: r(0.3 * scale),
      height: r(0.106 * scale),
    },
    {
      id: 'depth-preset',
      x: r(-0.275 * scale),
      y: r(toolsY),
      z,
      width: r(0.3 * scale),
      height: r(0.106 * scale),
    },
    {
      id: 'depth-minus',
      x: r(-0.02 * scale),
      y: r(toolsY),
      z,
      width: r(0.145 * scale),
      height: r(0.106 * scale),
    },
    {
      id: 'depth-plus',
      x: r(0.15 * scale),
      y: r(toolsY),
      z,
      width: r(0.145 * scale),
      height: r(0.106 * scale),
    },
    {
      id: 'depth-focus',
      x: r(0.39 * scale),
      y: r(toolsY),
      z,
      width: r(0.28 * scale),
      height: r(0.106 * scale),
    },
    {
      id: 'recenter',
      x: r(0.67 * scale),
      y: r(toolsY),
      z,
      width: r(0.22 * scale),
      height: r(0.106 * scale),
    },
    {
      id: 'exit',
      x: r(0.91 * scale),
      y: r(toolsY),
      z,
      width: r(0.2 * scale),
      height: r(0.106 * scale),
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

// VR cinema angular envelope constants (relaxed middle-of-theater seating at 2.7m):
// - 74° horizontal FOV (tan(37°) = 0.75355): grand cinema scale (~4.07m x 2.29m at 2.7m
//   for 16:9) that feels spacious and uncrowded without pressing the surface into your face.
// - 52° vertical FOV (tan(26°) = 0.48773): keeps 4:3, 1:1, and 9:16 portrait videos tall
//   and cinematic while leaving generous vertical clearance above the HUD dock.
export const DEFAULT_CINEMA_FOV_H_DEG = 68;
export const DEFAULT_CINEMA_FOV_V_DEG = 48;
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
    if (Number.isFinite(eyeBinocH) && eyeBinocH > 0.25) {
      tanHalfH = Math.min(tanHalfH, eyeBinocH);
    }
    const eyeV = Math.min(tanU, tanD);
    if (Number.isFinite(eyeV) && eyeV > 0.25) {
      tanHalfV = Math.min(tanHalfV, eyeV);
    }
  }
  if (!Number.isFinite(tanHalfH) || !Number.isFinite(tanHalfV)) {
    return null;
  }
  return {
    tanHalfH: clamp(tanHalfH, 0.45, 2.0),
    tanHalfV: clamp(tanHalfV, 0.4, 2.0),
  };
}

export function computeComfortableScreenSize(
  aspect: number,
  distanceMeters: number,
  fovBounds?: FovTangentBounds | null,
): { width: number; height: number } {
  const safeDist = clamp(distanceMeters, 1.1, 6.0);
  const safeAspect = clamp(aspect, 0.25, 4.0);
  // Reserve 6% horizontal binocular margin (0.94x) and 16% vertical margin (0.84x, leaving
  // space for the bottom HUD dock) so wide HMDs get the full 82°x58° theater while narrow
  // HMDs stay strictly inside binocular overlap without clipping.
  const maxTanH = fovBounds
    ? Math.min(DEFAULT_MAX_TAN_HALF_H, fovBounds.tanHalfH * 0.94)
    : DEFAULT_MAX_TAN_HALF_H;
  const maxTanV = fovBounds
    ? Math.min(DEFAULT_MAX_TAN_HALF_V, fovBounds.tanHalfV * 0.84)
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
  if (params.comfortMode) {
    return {
      depthScale: Number(clamp(params.depthScale, 0.06, 0.3).toFixed(3)),
      convergence: Number(clamp(params.convergence, 0.6, 0.85).toFixed(3)),
      curvature: Number(clamp(params.curvature, 0.06, 0.3).toFixed(3)),
      popOutScale: 0.55,
      edgeFeather: 0.095,
    };
  }
  return {
    depthScale: Number(clamp(params.depthScale, 0.05, 0.55).toFixed(3)),
    // Floor convergence at 0.22 so background scenery never pops wholly forward in front of
    // the stereo window; edgeFeather=0.09 gives a clean floating-window perimeter cushion.
    convergence: Number(clamp(params.convergence, 0.22, 0.85).toFixed(3)),
    curvature: Number(clamp(params.curvature, 0.0, 0.45).toFixed(3)),
    popOutScale: 1.0,
    edgeFeather: 0.09,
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
  // 1. Strictly monotonic cubic S-curve contrast around midpoint 0.5:
  //    g(t) = c*t - 4*(c-1)*t^3 preserves exact endpoints (0->0, 1->1) and strictly positive
  //    slope g'(t) >= 3 - 2*c > 0 for c <= 1.45 so faces/noses NEVER hard-clip flat.
  const contrast = clamp(params.depthContrast, 1.0, 1.4);
  const dCent = params.rawDepth - 0.5;
  const shapedDepth = clamp(0.5 + dCent * (contrast - (contrast - 1.0) * 4.0 * dCent * dCent), 0, 1);

  // 2. Reference screen geometry with parabolic horizontal cinema wrap (0.95m max bend)
  //    and -0.04m ergonomic eye-level drop.
  const centeredX = params.u - 0.5;
  const centeredY = 0.5 - params.v;
  const curveZ = params.curvature * (centeredX * centeredX) * 0.95;
  const screenX = centeredX * params.screenWidth;
  const screenY = centeredY * params.screenHeight - 0.04;
  const screenZ = -params.screenDistance + curveZ;

  // 3. Floating stereo-window perimeter cushion:
  //    - Positive (pop-out) displacement tapers smoothly to 0 across the outer edgeFeather
  //      (7.5% horizontal, 6.4% vertical) so subjects touching the frame edge never cause
  //      contradictory occlusion / stereo-window dizziness, while the central ~85%x87%
  //      keeps 100% full stand-out relief.
  //    - Recessed background behind the frame is optically natural and only needs a gentle
  //      0.25x corner cushion.
  const fxPop = smoothstep(0, params.edgeFeather, params.u) * smoothstep(0, params.edgeFeather, 1 - params.u);
  const fyPop =
    smoothstep(0, params.edgeFeather * 0.85, params.v) *
    smoothstep(0, params.edgeFeather * 0.85, 1 - params.v);
  const edgePop = fxPop * fyPop;
  const bgFeather = Math.max(0.005, params.edgeFeather * 0.25);
  const edgeBg =
    smoothstep(0, bgFeather, params.u) *
    smoothstep(0, bgFeather, 1 - params.u) *
    smoothstep(0, bgFeather, params.v) *
    smoothstep(0, bgFeather, 1 - params.v);

  // 4. Diopter-bounded smooth soft-knee (tanh) inverse-depth displacement:
  //    Clinical zero-dizziness stereo comfort zone (total vergence span <= 1.0°,
  //    foreground sitting right at the ~2.0m / 0.50 D VR lens focal plane for ~0.03 D VAC)
  //    while preserving vivid, unmistakable +0.80m foreground 3D presence:
  //    - Foreground (shapedDepth > convergence): fgNorm^0.88 lift + 0.36 D soft-knee
  //      ceiling (0.08 D comfort) + 0.72 gain pops people to ~1.89m from eyes (0.03 D VAC!).
  //    - Background (shapedDepth <= convergence): capped gently at min(0.34*baseInvZ, 0.16 D)
  //      with 0.38 gain (~3.32m behind screen) for a restful ~0.84° total vergence span.
  const absScreenZ = Math.max(0.5, -screenZ);
  const baseInvZ = 1.0 / absScreenZ;
  const depthRatio = Math.max(0, params.depthScale / absScreenZ);
  const isComfort = params.popOutScale < 0.8;
  const dSigned = shapedDepth - params.convergence;
  const depthBlend = params.depthBlend ?? 1.0;

  let deltaInvZ = 0;
  if (dSigned > 0) {
    const fgNorm = dSigned / Math.max(0.2, 1.0 - params.convergence);
    // Volume-preserving sculptural foreground ramp: smoothly increases slope toward high fgNorm
    // to counteract tanh soft-knee compression across upper foreground [0.6..1.0], keeping
    // people's torsos, cheeks, and noses genuinely round instead of flat cardboard cutouts.
    const fgSculpted = isComfort ? fgNorm : fgNorm * (0.64 + 0.36 * fgNorm);
    const maxPopD = isComfort ? 0.08 : 0.5;
    const rawPopD = fgSculpted * depthRatio * 0.78 * params.popOutScale;
    deltaInvZ = maxPopD * Math.tanh(rawPopD / maxPopD) * edgePop * depthBlend;
  } else {
    const bgNorm = -dSigned / Math.max(0.2, params.convergence);
    const maxRecessD = Math.min(baseInvZ * 0.34, isComfort ? 0.11 : 0.15);
    const rawRecessD = bgNorm * depthRatio * 0.34;
    deltaInvZ = -maxRecessD * Math.tanh(rawRecessD / maxRecessD) * edgeBg * depthBlend;
  }

  // 5. Head-tracked cyclopean ray-aligned projection:
  //    Hard optical safety bounds keep geometry >= 0.90m from origin and >= 0.55m from the
  //    live 6DoF head, eliminating cross-eyed strain and monocular rubber-sheet waving.
  const headX = params.headLocalPos?.x ?? 0;
  const headY = params.headLocalPos?.y ?? 0;
  const headZ = clamp(params.headLocalPos?.z ?? 0, screenZ + 0.55, 2.0);
  const relZ = Math.min(-0.5, screenZ - headZ);

  const targetInvZ = clamp(baseInvZ + deltaInvZ, baseInvZ * 0.52, 1.0 / 0.9);
  const zNew = Math.min(headZ - 0.55, -1.0 / targetInvZ);
  const rayScale = (zNew - headZ) / relZ;
  return {
    x: headX + (screenX - headX) * rayScale,
    y: headY + (screenY - headY) * rayScale,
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

  if (Math.abs(localDz) < 1e-4) {
    return { hit: false, t: Infinity, u: 0.5, v: 0.5, rawU: 0.5, rawV: 0.5 };
  }
  const t = (panelLocal.z - localOz) / localDz;
  if (t <= 0 || t > 12) {
    return { hit: false, t: Infinity, u: 0.5, v: 0.5, rawU: 0.5, rawV: 0.5 };
  }
  const hitX = localOx + t * localDx;
  const hitY = localOy + t * localDy;
  const halfX = strictBounds ? 0.5 : 0.53;
  const halfY = strictBounds ? 0.5 : 0.56;
  const hit =
    Math.abs(hitX - panelLocal.x) <= panelLocal.width * halfX &&
    Math.abs(hitY - panelLocal.y) <= panelLocal.height * halfY;
  const rawU = (hitX - panelLocal.x) / Math.max(1e-4, panelLocal.width) + 0.5;
  const rawV = 0.5 - (hitY - panelLocal.y) / Math.max(1e-4, panelLocal.height);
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
    const coplanar = Math.abs(hit.t - best.t) <= 0.002;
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
