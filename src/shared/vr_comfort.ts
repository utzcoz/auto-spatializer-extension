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

export function computeAnchorFromViewerTransform(
  position: Vec3Like,
  orientation: QuatLike,
): VrAnchor {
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

export function buildAnchorModelMatrix(anchor: VrAnchor): Float32Array {
  const c = Math.cos(anchor.yaw);
  const s = Math.sin(anchor.yaw);
  // Column-major T(anchor) * Ry(anchor.yaw)
  return new Float32Array([
    c,
    0,
    -s,
    0,
    0,
    1,
    0,
    0,
    s,
    0,
    c,
    0,
    anchor.x,
    anchor.y,
    anchor.z,
    1,
  ]);
}

export function computeComfortableScreenSize(
  aspect: number,
  distanceMeters: number,
): { width: number; height: number } {
  const safeDist = clamp(distanceMeters, 1.5, 6.0);
  const safeAspect = clamp(aspect, 0.25, 4.0);
  // ~48 deg horizontal / ~30 deg vertical max cinema angular envelope.
  const maxWidth = safeDist * 0.9;
  const maxHeight = safeDist * 0.56;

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
      depthScale: Number(clamp(params.depthScale, 0.06, 0.32).toFixed(3)),
      convergence: Number(clamp(params.convergence, 0.6, 0.85).toFixed(3)),
      curvature: Number(clamp(params.curvature, 0.06, 0.3).toFixed(3)),
      popOutScale: 0.55,
      edgeFeather: 0.07,
    };
  }
  return {
    depthScale: Number(clamp(params.depthScale, 0.05, 0.55).toFixed(3)),
    convergence: Number(clamp(params.convergence, 0.2, 0.85).toFixed(3)),
    curvature: Number(clamp(params.curvature, 0.0, 0.45).toFixed(3)),
    popOutScale: 1.0,
    edgeFeather: 0.03,
  };
}

export function intersectRayWithAnchoredPanel(
  rayOrigin: Vec3Like,
  rayDir: Vec3Like,
  anchor: VrAnchor,
  panelLocal: LocalPanelBounds,
): { hit: boolean; t: number } {
  // Transform ray into anchor local space via Ry(-anchor.yaw) * (p - anchor.pos).
  const dx = rayOrigin.x - anchor.x;
  const dy = rayOrigin.y - anchor.y;
  const dz = rayOrigin.z - anchor.z;

  const c = Math.cos(-anchor.yaw);
  const s = Math.sin(-anchor.yaw);

  const localOx = dx * c + dz * s;
  const localOy = dy;
  const localOz = -dx * s + dz * c;

  const localDx = rayDir.x * c + rayDir.z * s;
  const localDy = rayDir.y;
  const localDz = -rayDir.x * s + rayDir.z * c;

  if (Math.abs(localDz) < 1e-4) {
    return { hit: false, t: Infinity };
  }
  const t = (panelLocal.z - localOz) / localDz;
  if (t <= 0 || t > 12) {
    return { hit: false, t: Infinity };
  }
  const hitX = localOx + t * localDx;
  const hitY = localOy + t * localDy;
  const hit =
    Math.abs(hitX - panelLocal.x) <= panelLocal.width * 0.55 &&
    Math.abs(hitY - panelLocal.y) <= panelLocal.height * 0.65;
  return { hit, t };
}
