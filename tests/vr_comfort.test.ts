import { describe, expect, it } from 'vitest';
import {
  applyVrComfortBounds,
  buildXrControlPanels,
  computeAnchorFromViewerTransform,
  computeComfortableScreenSize,
  computeXrEffectiveDepthScale,
  DEPTH_PRESETS,
  extractXrBinocularFovTangents,
  findBestXrControlPanelHit,
  forwardDirectionFromQuat,
  intersectRayWithAnchoredPanel,
  nextDepthPreset,
  nextSuperResolutionMode,
  projectSpatialVertex,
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
  it('computes calm 68°x48° VR cinema screens across aspect ratios and clamps to narrow HMD FOV', () => {
    const dist = 2.7;
    const widescreen = computeComfortableScreenSize(16 / 9, dist);
    const fovH16 = (2 * Math.atan(widescreen.width / (2 * dist)) * 180) / Math.PI;
    const fovV16 = (2 * Math.atan(widescreen.height / (2 * dist)) * 180) / Math.PI;
    expect(fovH16).toBeCloseTo(68, 0);
    expect(fovV16).toBeCloseTo(41.6, 0);
    expect(widescreen.width / widescreen.height).toBeCloseTo(16 / 9, 2);

    const wide = computeComfortableScreenSize(21 / 9, dist);
    expect((2 * Math.atan(wide.width / (2 * dist)) * 180) / Math.PI).toBeCloseTo(68, 0);
    expect(wide.width / wide.height).toBeCloseTo(21 / 9, 2);

    const portrait = computeComfortableScreenSize(9 / 16, dist);
    expect((2 * Math.atan(portrait.height / (2 * dist)) * 180) / Math.PI).toBeCloseTo(48, 0);
    expect(portrait.width / portrait.height).toBeCloseTo(9 / 16, 2);

    // Narrow 68° binocular-overlap HMD projection matrix clamps width cleanly inside FOV
    const narrowP = new Float32Array(16);
    narrowP[0] = 1 / Math.tan((34 * Math.PI) / 180);
    narrowP[5] = 1 / Math.tan((36 * Math.PI) / 180);
    const bounds = extractXrBinocularFovTangents([narrowP, narrowP]);
    expect(bounds).not.toBeNull();
    const clamped = computeComfortableScreenSize(16 / 9, dist, bounds);
    expect(clamped.width).toBeLessThan(widescreen.width);
    expect((2 * Math.atan(clamped.width / (2 * dist)) * 180) / Math.PI).toBeLessThan(68);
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
    expect(safe.depthScale).toBe(0.3);
    expect(safe.convergence).toBe(0.6);
    expect(safe.curvature).toBe(0.3);
    expect(safe.popOutScale).toBeLessThan(1);
    expect(safe.edgeFeather).toBe(0.14);

    const full = applyVrComfortBounds({
      depthScale: 0.5,
      convergence: 0.35,
      curvature: 0.4,
      comfortMode: false,
    });
    expect(full.depthScale).toBe(0.5);
    expect(full.convergence).toBe(0.35);
    expect(full.popOutScale).toBe(1);
    expect(full.edgeFeather).toBe(0);
  });

  it('maintains zero monocular radial shift, rigid 6DoF parallax, and stereo border overhang', () => {
    const fgBorder = projectSpatialVertex({
      u: 0.99,
      v: 0.5,
      rawDepth: 0.95,
      screenWidth: 3.64,
      screenHeight: 2.05,
      screenDistance: 2.7,
      depthScale: 0.66,
      convergence: 0.445,
      curvature: 0.0,
      popOutScale: 1.0,
      edgeFeather: 0.0,
      depthContrast: 1.0,
      headLocalPos: { x: 0, y: 0, z: 0 },
    });
    const fgMovedHead = projectSpatialVertex({
      u: 0.99,
      v: 0.5,
      rawDepth: 0.95,
      screenWidth: 3.64,
      screenHeight: 2.05,
      screenDistance: 2.7,
      depthScale: 0.66,
      convergence: 0.445,
      curvature: 0.0,
      popOutScale: 1.0,
      edgeFeather: 0.0,
      depthContrast: 1.0,
      headLocalPos: { x: 0.25, y: 0.1, z: -0.15 },
    });
    const bgBorder = projectSpatialVertex({
      u: 0.99,
      v: 0.5,
      rawDepth: 0.05,
      screenWidth: 3.64,
      screenHeight: 2.05,
      screenDistance: 2.7,
      depthScale: 0.66,
      convergence: 0.445,
      curvature: 0.0,
      popOutScale: 1.0,
      edgeFeather: 0.0,
      depthContrast: 1.0,
    });
    const offAxisBg = projectSpatialVertex({
      u: 0.2,
      v: 0.5,
      rawDepth: 0.05,
      screenWidth: 3.64,
      screenHeight: 2.05,
      screenDistance: 2.7,
      depthScale: 0.66,
      convergence: 0.445,
      curvature: 0.0,
      popOutScale: 1.0,
      edgeFeather: 0.0,
      depthContrast: 1.0,
    });
    const offAxisFg = projectSpatialVertex({
      u: 0.2,
      v: 0.5,
      rawDepth: 0.95,
      screenWidth: 3.64,
      screenHeight: 2.05,
      screenDistance: 2.7,
      depthScale: 0.66,
      convergence: 0.445,
      curvature: 0.0,
      popOutScale: 1.0,
      edgeFeather: 0.0,
      depthContrast: 1.0,
    });
    const monoShiftDeg =
      (Math.abs(Math.atan2(offAxisFg.x, -offAxisFg.z) - Math.atan2(offAxisBg.x, -offAxisBg.z)) * 180) /
      Math.PI;
    const stereoOverhangDeg =
      ((Math.abs(Math.atan2(fgBorder.x + 0.032, -fgBorder.z) - Math.atan2(bgBorder.x + 0.032, -bgBorder.z)) +
        Math.abs(Math.atan2(fgBorder.x - 0.032, -fgBorder.z) - Math.atan2(bgBorder.x - 0.032, -bgBorder.z))) *
        180) /
      Math.PI;
    expect(monoShiftDeg).toBeLessThan(0.001);
    expect(stereoOverhangDeg).toBeGreaterThanOrEqual(0.5);
    expect(fgMovedHead).toEqual(fgBorder);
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
    const hit = intersectRayWithAnchoredPanel({ x: 0, y: 1.6, z: 0 }, fwd, anchor, centerPanel);
    expect(hit.hit).toBe(true);
    expect(hit.t).toBeCloseTo(2.0, 2);

    const miss = intersectRayWithAnchoredPanel(
      { x: 0, y: 1.6, z: 0 },
      { x: -fwd.x, y: 0, z: -fwd.z },
      anchor,
      centerPanel,
    );
    expect(miss.hit).toBe(false);
    expect(hit.u).toBeCloseTo(0.5, 2);
    expect(hit.v).toBeCloseTo(0.5, 2);
  });
});

describe('depth presets and XR effective depth scaling', () => {
  it('boosts XR depth across viewing distances and orders presets strongest-last', () => {
    expect(nextDepthPreset('subtle')).toBe('cinema');
    expect(nextDepthPreset('cinema')).toBe('portrait');
    expect(nextDepthPreset('portrait')).toBe('popout');
    expect(nextDepthPreset('extreme')).toBe('subtle');
    expect(nextSuperResolutionMode('off')).toBe('gpu');
    expect(nextSuperResolutionMode('gpu')).toBe('ai');
    expect(nextSuperResolutionMode('ai')).toBe('off');

    const subtle = computeXrEffectiveDepthScale(DEPTH_PRESETS.subtle.depthScale, 2.8, 'subtle', true);
    const cinema = computeXrEffectiveDepthScale(DEPTH_PRESETS.cinema.depthScale, 2.8, 'cinema', false);
    const portrait = computeXrEffectiveDepthScale(DEPTH_PRESETS.portrait.depthScale, 2.8, 'portrait', false);
    const extreme = computeXrEffectiveDepthScale(DEPTH_PRESETS.extreme.depthScale, 2.8, 'extreme', false);
    expect(cinema).toBeGreaterThan(subtle * 2);
    expect(portrait).toBeGreaterThan(cinema);
    expect(extreme).toBeGreaterThan(portrait);
    expect(extreme).toBeLessThanOrEqual(2.8 * 0.85 + 1e-4);
  });

  it('builds non-overlapping XR control panels for image and video modes', () => {
    const imgPanels = buildXrControlPanels(2.8, false);
    expect(imgPanels.map((p) => p.id)).toEqual([
      'dock-bg',
      'recenter',
      'env-mode',
      'exit',
      'sr-mode',
      'depth-preset',
      'depth-minus',
      'depth-plus',
      'depth-focus',
    ]);
    const exitPanel = imgPanels.find((p) => p.id === 'exit')!;
    expect(exitPanel.x).toBeGreaterThan(0.3);
    expect(exitPanel.y).toBeLessThan(-0.9);
    // Verify video HUD dock sits moderately elevated along the 16:9 screen bottom edge
    // (closer to center FOV without intruding into video or dropping into peripheral blur).
    const screen16 = computeComfortableScreenSize(16 / 9, 2.0);
    const vidDock2m = buildXrControlPanels(2.0, true).find((p) => p.id === 'dock-bg')!;
    const screenBottomTan = (screen16.height * 0.5 + 0.04) / 2.0;
    const dockTopTan = -(vidDock2m.y + vidDock2m.height * 0.5) / Math.abs(vidDock2m.z);
    expect(dockTopTan).toBeGreaterThanOrEqual(screenBottomTan - 0.035);
    expect(dockTopTan).toBeLessThanOrEqual(0.44);

    const videoPanels = buildXrControlPanels(2.8, true);
    expect(videoPanels).toHaveLength(15);
    expect(videoPanels.some((p) => p.id === 'video-seek')).toBe(true);
    expect(videoPanels.some((p) => p.id === 'video-play-pause')).toBe(true);
    expect(videoPanels.some((p) => p.id === 'sr-mode')).toBe(true);
    expect(videoPanels.some((p) => p.id === 'env-mode')).toBe(true);
    const interactiveVideoPanels = videoPanels.filter((p) => p.id !== 'dock-bg');
    for (let i = 0; i < interactiveVideoPanels.length; i++) {
      for (let j = i + 1; j < interactiveVideoPanels.length; j++) {
        const a = interactiveVideoPanels[i];
        const b = interactiveVideoPanels[j];
        const overlapX = Math.abs(a.x - b.x) < (a.width + b.width) / 2 - 0.005;
        const overlapY = Math.abs(a.y - b.y) < (a.height + b.height) / 2 - 0.005;
        expect(overlapX && overlapY).toBe(false);
      }
    }
  });

  it('hits video-mode CENTER (recenter) reliably without neighbor button theft', () => {
    const anchor = { x: 0, y: 1.6, z: 0, yaw: 0 };
    const panels = buildXrControlPanels(2.8, true);
    const recenter = panels.find((p) => p.id === 'recenter')!;
    expect(recenter).toBeDefined();

    const aimAt = (localX: number, localY: number) => {
      const origin = { x: 0, y: 1.6, z: 0 };
      const dx = localX;
      const dy = localY;
      const dz = recenter.z;
      const len = Math.hypot(dx, dy, dz);
      return findBestXrControlPanelHit(origin, { x: dx / len, y: dy / len, z: dz / len }, anchor, panels);
    };

    // Center, top-edge (closest to video-next), and left-edge (closest to depth-focus) must all hit recenter.
    expect(aimAt(recenter.x, recenter.y).best?.panel.id).toBe('recenter');
    expect(aimAt(recenter.x, recenter.y + recenter.height * 0.48).best?.panel.id).toBe('recenter');
    expect(aimAt(recenter.x - recenter.width * 0.48, recenter.y).best?.panel.id).toBe('recenter');
    expect(aimAt(recenter.x, recenter.y + recenter.height * 0.54).best?.panel.id).toBe('recenter');

    // Every interactive video button center must resolve to itself (zero coplanar array-order theft).
    for (const p of panels) {
      if (p.id === 'dock-bg') continue;
      expect(aimAt(p.x, p.y).best?.panel.id).toBe(p.id);
    }
  });
});
