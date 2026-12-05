import { describe, expect, it } from 'vitest';
import {
  applyVrComfortBounds,
  computeAnchorFromViewerTransform,
  computeComfortableScreenSize,
  forwardDirectionFromQuat,
  intersectRayWithAnchoredPanel,
} from '../src/shared/vr_comfort';

describe('computeAnchorFromViewerTransform', () => {
  it('preserves eye height and horizontal yaw while stripping pitch and roll', () => {
    // 90 deg left yaw (+Y rotation): forward becomes (-1, 0, 0)
    const halfPi4 = Math.sin(Math.PI / 4);
    const anchor = computeAnchorFromViewerTransform(
      { x: 1.2, y: 1.65, z: -0.4 },
      { x: 0.1, y: halfPi4, z: 0.05, w: halfPi4 },
    );
    expect(anchor.x).toBe(1.2);
    expect(anchor.y).toBe(1.65);
    expect(anchor.z).toBe(-0.4);
    expect(anchor.yaw).toBeGreaterThan(1.3);
    expect(anchor.yaw).toBeLessThan(1.8);
  });
});

describe('computeComfortableScreenSize', () => {
  it('keeps standard, ultra-wide, and portrait screens within comfortable angular FOV bounds', () => {
    const dist = 3.0;
    const wide = computeComfortableScreenSize(21 / 9, dist);
    expect(wide.width).toBeLessThanOrEqual(dist * 0.9 + 1e-4);
    expect(wide.height).toBeLessThanOrEqual(dist * 0.56 + 1e-4);
    expect(wide.width / wide.height).toBeCloseTo(21 / 9, 2);

    const portrait = computeComfortableScreenSize(9 / 16, dist);
    expect(portrait.height).toBeCloseTo(dist * 0.56, 3);
    expect(portrait.width / portrait.height).toBeCloseTo(9 / 16, 2);
  });
});

describe('applyVrComfortBounds', () => {
  it('clamps depth relief and sets safe behind-window convergence in comfort mode', () => {
    const safe = applyVrComfortBounds({
      depthScale: 0.55,
      convergence: 0.25,
      curvature: 0.45,
      comfortMode: true,
    });
    expect(safe.depthScale).toBe(0.32);
    expect(safe.convergence).toBe(0.6);
    expect(safe.curvature).toBe(0.3);
    expect(safe.popOutScale).toBeLessThan(1);

    const full = applyVrComfortBounds({
      depthScale: 0.5,
      convergence: 0.35,
      curvature: 0.4,
      comfortMode: false,
    });
    expect(full.depthScale).toBe(0.5);
    expect(full.convergence).toBe(0.35);
    expect(full.popOutScale).toBe(1);
  });
});

describe('intersectRayWithAnchoredPanel', () => {
  it('hits anchored buttons cleanly even after turning head yaw', () => {
    // Viewer rotated 90 deg right (-pi/2 around Y): forward = (+1, 0, 0)
    const s = Math.sin(-Math.PI / 4);
    const c = Math.cos(-Math.PI / 4);
    const q = { x: 0, y: s, z: 0, w: c };
    const anchor = computeAnchorFromViewerTransform({ x: 0, y: 1.6, z: 0 }, q);
    const fwd = forwardDirectionFromQuat(q);

    const centerPanel = { x: 0, y: 0, z: -2.0, width: 0.56, height: 0.14 };
    const hit = intersectRayWithAnchoredPanel(
      { x: 0, y: 1.6, z: 0 },
      fwd,
      anchor,
      centerPanel,
    );
    expect(hit.hit).toBe(true);
    expect(hit.t).toBeCloseTo(2.0, 2);

    const miss = intersectRayWithAnchoredPanel(
      { x: 0, y: 1.6, z: 0 },
      { x: -fwd.x, y: 0, z: -fwd.z },
      anchor,
      centerPanel,
    );
    expect(miss.hit).toBe(false);
  });
});
