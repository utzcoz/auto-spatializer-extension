export const PACKAGED_IBL_ASSET_PATH = 'assets/venice_sunrise_ibl.jpg';

/**
 * Generates a fast synchronous fallback equirectangular Venice Sunrise IBL RGBA buffer
 * so frame 0 always has matching golden sunrise sky & warm limestone piazza floor
 * before the packaged 4K (`4096x2048`, CC0 Poly Haven) `venice_sunrise_ibl.jpg` decodes.
 */
export function generateFallbackIblRgba(width = 64, height = 32): Uint8Array {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    const elev = (0.5 - v) * Math.PI;
    const sinEl = Math.sin(elev);
    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width;
      const az = (u - 0.5) * Math.PI * 2;
      let r: number;
      let g: number;
      let b: number;
      if (sinEl >= 0) {
        const horizon = (1 - sinEl) ** 2.8;
        const mid = (1 - sinEl) ** 1.35;
        const sunGlow = Math.max(0, Math.cos(az)) ** 2.2 * horizon;
        // Clear morning blue zenith blending into warm golden Venetian sunrise horizon
        r = 0.36 + 0.34 * mid + 0.26 * horizon + sunGlow * 0.14;
        g = 0.48 + 0.24 * mid + 0.2 * horizon + sunGlow * 0.1;
        b = 0.72 + 0.14 * mid + 0.04 * horizon;
      } else {
        // Level warm Venetian limestone flagstone piazza floor
        const ground = (1 + sinEl) ** 1.6;
        r = 0.36 + 0.14 * ground;
        g = 0.34 + 0.12 * ground;
        b = 0.31 + 0.1 * ground;
      }
      const idx = (y * width + x) * 4;
      rgba[idx] = Math.min(255, Math.max(0, Math.round(r * 255)));
      rgba[idx + 1] = Math.min(255, Math.max(0, Math.round(g * 255)));
      rgba[idx + 2] = Math.min(255, Math.max(0, Math.round(b * 255)));
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

/**
 * Resolves the packaged `assets/venice_sunrise_ibl.jpg` URL inside MV3 extension
 * contexts (content scripts, viewer tab, popup) and loads it as an Image.
 */
export function loadPackagedIblImage(): Promise<HTMLImageElement | null> {
  if (
    typeof Image === 'undefined' ||
    typeof chrome === 'undefined' ||
    !chrome.runtime ||
    typeof chrome.runtime.getURL !== 'function'
  ) {
    return Promise.resolve(null);
  }
  let url: string;
  try {
    url = chrome.runtime.getURL(PACKAGED_IBL_ASSET_PATH);
  } catch {
    return Promise.resolve(null);
  }
  if (!url) {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        resolve(img);
      } else {
        resolve(null);
      }
    };
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

/**
 * Computes the 3x3 world-ray matrix (`R_view^T * P_clip_to_view`) mapping NDC
 * `(ndcX, ndcY, 1)` directly into an unnormalized world-space view ray for
 * 360-degree head-tracked stereo IBL sky dome rendering with zero allocations.
 */
export function writeSkyRayMatrixInto(
  proj: Float32Array,
  view: Float32Array,
  outMat3: Float32Array,
): Float32Array {
  // Handle symmetric AND asymmetric WebXR off-axis eye frustums:
  // x_view = (ndcX + proj[8]) / proj[0], y_view = (ndcY + proj[9]) / proj[5], z_view = -1
  const p0 = Math.abs(proj[0]) > 1e-4 ? 1 / proj[0] : 1;
  const p5 = Math.abs(proj[5]) > 1e-4 ? 1 / proj[5] : 1;
  const p8 = proj[8] || 0;
  const p9 = proj[9] || 0;

  // Camera-to-world rotation R^T is the transpose of the upper-left 3x3 of
  // the column-major world-to-view matrix `view`.
  // Row 0 of R^T = Col 0 of view = (view[0], view[1], view[2])
  // Row 1 of R^T = Col 1 of view = (view[4], view[5], view[6])
  // Row 2 of R^T = Col 2 of view = (view[8], view[9], view[10])
  const r00 = view[0],
    r01 = view[1],
    r02 = view[2];
  const r10 = view[4],
    r11 = view[5],
    r12 = view[6];
  const r20 = view[8],
    r21 = view[9],
    r22 = view[10];

  // Multiply R^T * [[p0, 0, p8*p0], [0, p5, p9*p5], [0, 0, -1]] (column-major mat3)
  outMat3[0] = r00 * p0;
  outMat3[1] = r10 * p0;
  outMat3[2] = r20 * p0;

  outMat3[3] = r01 * p5;
  outMat3[4] = r11 * p5;
  outMat3[5] = r21 * p5;

  outMat3[6] = r00 * p8 * p0 + r01 * p9 * p5 - r02;
  outMat3[7] = r10 * p8 * p0 + r11 * p9 * p5 - r12;
  outMat3[8] = r20 * p8 * p0 + r21 * p9 * p5 - r22;
  return outMat3;
}
