import { describe, expect, it } from 'vitest';
import {
  generateFallbackIblRgba,
  PACKAGED_IBL_ASSET_PATH,
  writeSkyRayMatrixInto,
} from '../src/shared/ibl_env';

describe('packaged Venice Sunrise natural IBL environment', () => {
  it('points to the packaged 4K CC0 venice_sunrise_ibl.jpg asset path', () => {
    expect(PACKAGED_IBL_ASSET_PATH).toBe('assets/venice_sunrise_ibl.jpg');
  });

  it('generates a lighter, seamless natural dawn fallback equirectangular IBL buffer', () => {
    const w = 64;
    const h = 32;
    const rgba = generateFallbackIblRgba(w, h);
    expect(rgba.length).toBe(w * h * 4);
    // Top-row zenith pixels are lighter pastel dawn sky (70..220 lum) with full alpha
    expect(rgba[0]).toBeGreaterThan(70);
    expect(rgba[2]).toBeGreaterThan(120);
    expect(rgba[0]).toBeLessThan(220);
    expect(rgba[3]).toBe(255);
    // Left and right edges wrap seamlessly (within 2 LSB)
    const midRow = 14 * w * 4;
    expect(Math.abs(rgba[midRow] - rgba[midRow + (w - 1) * 4])).toBeLessThanOrEqual(2);
    expect(Math.abs(rgba[midRow + 2] - rgba[midRow + (w - 1) * 4 + 2])).toBeLessThanOrEqual(2);
  });

  it('maps NDC center to world forward ray across symmetric and rotated WebXR views', () => {
    // Symmetric 90 deg FOV projection (proj[0]=1, proj[5]=1)
    const proj = new Float32Array(16);
    proj[0] = 1;
    proj[5] = 1;
    // Identity view -> NDC (0, 0) maps to (0, 0, -1)
    const idView = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const mat = writeSkyRayMatrixInto(proj, idView, new Float32Array(9));
    // mat * (0, 0, 1) = col 2 = (mat[6], mat[7], mat[8])
    expect(mat[6]).toBeCloseTo(0, 5);
    expect(mat[7]).toBeCloseTo(0, 5);
    expect(mat[8]).toBeCloseTo(-1, 5);

    // Off-axis WebXR frustum shift (proj[8] = 0.1) shifts center ray slightly in +X
    proj[8] = 0.1;
    const matOff = writeSkyRayMatrixInto(proj, idView, new Float32Array(9));
    expect(matOff[6]).toBeCloseTo(0.1, 5);
    expect(matOff[8]).toBeCloseTo(-1, 5);

    // +90 deg left yaw camera (looking along -X_world):
    // M_cam_to_world columns: col0=(0,0,-1), col1=(0,1,0), col2=(1,0,0)
    // eyeView = M_cam_to_world^-1 (column-major):
    // col0=(0,0,1), col1=(0,1,0), col2=(-1,0,0)
    proj[8] = 0;
    const leftYawView = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1]);
    const matYaw = writeSkyRayMatrixInto(proj, leftYawView, new Float32Array(9));
    // Center ray NDC (0, 0) must point straight along -X_world = (-1, 0, 0) so sky stays world-locked!
    expect(matYaw[6]).toBeCloseTo(-1, 5);
    expect(matYaw[7]).toBeCloseTo(0, 5);
    expect(matYaw[8]).toBeCloseTo(0, 5);
    // Right edge NDC (+1, 0) = col0 + col2 must have Z = -1 (forward -Z is to the right of looking left)
    expect(matYaw[2]).toBeCloseTo(-1, 5);

    // +30 deg pitch up (looking up & forward):
    // M_cam_to_world rotates around +X by +30 deg:
    // col1 = (0, cos30, sin30), col2 = (0, -sin30, cos30)
    // eyeView = inverse (transpose) -> col1=(0, cos30, -sin30), col2=(0, sin30, cos30)
    const c30 = Math.cos(Math.PI / 6);
    const s30 = Math.sin(Math.PI / 6);
    const pitchUpView = new Float32Array([1, 0, 0, 0, 0, c30, -s30, 0, 0, s30, c30, 0, 0, 0, 0, 1]);
    const matPitch = writeSkyRayMatrixInto(proj, pitchUpView, new Float32Array(9));
    // Center ray must look UP (+Y = +0.5) and FORWARD (-Z = -0.866)
    expect(matPitch[6]).toBeCloseTo(0, 5);
    expect(matPitch[7]).toBeCloseTo(0.5, 4);
    expect(matPitch[8]).toBeCloseTo(-c30, 4);
  });
});
