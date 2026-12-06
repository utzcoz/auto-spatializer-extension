export type MediaKind = 'video' | 'img' | 'canvas' | 'svg-image' | 'css-bg';

export interface RectLike {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface OverlapCandidate<T> {
  id: T;
  kind: MediaKind;
  rect: RectLike;
}

export interface ImageUrlAttributes {
  currentSrc?: string;
  src?: string;
  srcset?: string;
  dataSrc?: string;
  dataOriginal?: string;
  dataLazySrc?: string;
  dataHiResSrc?: string;
  dataSrcset?: string;
  dataUrl?: string;
  baseUrl?: string;
}

const KIND_PRIORITY: Record<MediaKind, number> = {
  video: 5,
  canvas: 4,
  img: 3,
  'svg-image': 2,
  'css-bg': 1,
};

const GRADIENT_PREFIXES = [
  'linear-gradient(',
  'radial-gradient(',
  'conic-gradient(',
  'repeating-linear-gradient(',
  'repeating-radial-gradient(',
  'repeating-conic-gradient(',
];

/** Returns true if a URL is empty, non-image script/blank, or a tiny tracking/lazy spacer. */
export function isPlaceholderImageUrl(url: string): boolean {
  const trimmed = url.trim();
  if (!trimmed) {
    return true;
  }
  const lower = trimmed.toLowerCase();
  if (lower === 'about:blank' || lower.startsWith('javascript:')) {
    return true;
  }
  if (lower.startsWith('data:image/gif') && trimmed.length < 160) {
    return true;
  }
  if (lower.startsWith('data:image/svg+xml')) {
    let decoded = lower;
    try {
      decoded = decodeURIComponent(lower);
    } catch {
      // Keep raw lower string if URI decoding fails.
    }
    if (
      /width\s*=\s*['"]?1(?:px)?['"]?/.test(decoded) &&
      /height\s*=\s*['"]?1(?:px)?['"]?/.test(decoded)
    ) {
      return true;
    }
    const hasDrawableShape = /<(path|polygon|circle|rect|ellipse|image|polyline)\b/.test(decoded);
    if (trimmed.length < 220 && !hasDrawableShape) {
      return true;
    }
  }
  return false;
}

function stripOuterQuotes(value: string): string {
  const trimmed = value.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'"))
  ) {
    return trimmed.slice(1, -1).trim();
  }
  return trimmed;
}

/** Splits a CSS list on top-level commas outside parentheses and quotes. */
function splitTopLevelCss(input: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let quote: '"' | "'" | null = null;
  let start = 0;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (quote) {
      if (ch === '\\') {
        i++;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === '(') {
      depth++;
    } else if (ch === ')') {
      depth = Math.max(0, depth - 1);
    } else if (ch === ',' && depth === 0) {
      parts.push(input.slice(start, i).trim());
      start = i + 1;
    }
  }
  const tail = input.slice(start).trim();
  if (tail) {
    parts.push(tail);
  }
  return parts;
}

function extractUrlFnValue(expr: string): string | null {
  const match = expr.match(/^url\(\s*([\s\S]*?)\s*\)$/i);
  if (!match) {
    return null;
  }
  const url = stripOuterQuotes(match[1]);
  return isPlaceholderImageUrl(url) ? null : url;
}

function extractBestImageSetUrl(expr: string): string | null {
  const match = expr.match(/^(?:-webkit-)?image-set\(\s*([\s\S]*)\s*\)$/i);
  if (!match) {
    return null;
  }
  let bestUrl: string | null = null;
  let bestWeight = -1;

  for (const candidate of splitTopLevelCss(match[1])) {
    const urlToken = candidate.match(/url\(\s*([\s\S]*?)\s*\)/i);
    let url: string | null = urlToken ? stripOuterQuotes(urlToken[1]) : null;
    let rest = urlToken ? candidate.slice((urlToken.index ?? 0) + urlToken[0].length) : candidate;
    if (!url) {
      const strMatch = candidate.match(/^(['"][^'"]+['"])(.*)$/);
      if (strMatch) {
        url = stripOuterQuotes(strMatch[1]);
        rest = strMatch[2];
      }
    }
    if (!url || isPlaceholderImageUrl(url)) {
      continue;
    }
    const weightMatch = rest.match(/([\d.]+)\s*(dppx|x|dpi)\b/i);
    let weight = 1;
    if (weightMatch) {
      const val = Number(weightMatch[1]);
      weight = weightMatch[2].toLowerCase() === 'dpi' ? val / 96 : val;
    }
    if (weight > bestWeight) {
      bestWeight = weight;
      bestUrl = url;
    }
  }
  return bestUrl;
}

/**
 * Extracts the primary real image URL from a CSS `background-image` property value,
 * handling `url(...)`, `image-set(...)` / `-webkit-image-set(...)`, and multi-layer stacks.
 */
export function extractCssBackgroundImageUrl(bgImageValue: string): string | null {
  const trimmed = bgImageValue.trim();
  if (!trimmed || trimmed.toLowerCase() === 'none') {
    return null;
  }

  for (const layer of splitTopLevelCss(trimmed)) {
    const lower = layer.toLowerCase();
    if (lower === 'none' || GRADIENT_PREFIXES.some((prefix) => lower.startsWith(prefix))) {
      continue;
    }
    if (lower.startsWith('url(')) {
      const url = extractUrlFnValue(layer);
      if (url) {
        return url;
      }
    }
    if (lower.startsWith('image-set(') || lower.startsWith('-webkit-image-set(')) {
      const url = extractBestImageSetUrl(layer);
      if (url) {
        return url;
      }
    }
  }
  return null;
}

/**
 * Parses an HTML `srcset` attribute and returns the highest-resolution candidate URL.
 * Tolerates commas inside CDN transformation paths (e.g. `w_800,f_auto`).
 */
export function parseSrcsetHighestUrl(srcset: string): string | null {
  const trimmed = srcset.trim();
  if (!trimmed) {
    return null;
  }
  if (trimmed.toLowerCase().startsWith('data:')) {
    const firstSpace = trimmed.search(/\s/);
    const url = firstSpace === -1 ? trimmed : trimmed.slice(0, firstSpace);
    return isPlaceholderImageUrl(url) ? null : url;
  }

  // Match `url` (may contain internal commas before non-whitespace) + optional descriptor + `,` or end.
  const regex = /(?:^|,)\s*([^\s,](?:[^\s]|,(?!\s))*)\s*(?:(\d+)w|([\d.]+)x)?(?=\s*(?:,|$))/gi;
  let bestUrl: string | null = null;
  let bestScore = -1;

  for (const match of trimmed.matchAll(regex)) {
    const url = match[1]?.trim();
    if (!url || isPlaceholderImageUrl(url)) {
      continue;
    }
    const widthDesc = match[2] ? Number(match[2]) : 0;
    const densityDesc = match[3] ? Number(match[3]) * 1000 : 0;
    const score = Math.max(widthDesc, densityDesc, 1);
    if (score > bestScore) {
      bestScore = score;
      bestUrl = url;
    }
  }

  return bestUrl;
}

function maybeResolveUrl(rawUrl: string | null | undefined, baseUrl?: string): string | null {
  if (!rawUrl || isPlaceholderImageUrl(rawUrl)) {
    return null;
  }
  const trimmed = rawUrl.trim();
  if (!baseUrl) {
    return trimmed;
  }
  try {
    return new URL(trimmed, baseUrl).href;
  } catch {
    return trimmed;
  }
}

/**
 * Resolves the highest-quality real image URL from standard and lazy-loaded attributes.
 */
export function resolveBestImageUrl(attrs: ImageUrlAttributes): string | null {
  const lazyHiRes = maybeResolveUrl(attrs.dataHiResSrc, attrs.baseUrl);
  if (lazyHiRes) {
    return lazyHiRes;
  }

  const dataSrcsetBest = attrs.dataSrcset
    ? maybeResolveUrl(parseSrcsetHighestUrl(attrs.dataSrcset), attrs.baseUrl)
    : null;
  if (dataSrcsetBest) {
    return dataSrcsetBest;
  }

  const currentValid = maybeResolveUrl(attrs.currentSrc, attrs.baseUrl);
  const srcValid = maybeResolveUrl(attrs.src, attrs.baseUrl);
  const srcsetValid = attrs.srcset
    ? maybeResolveUrl(parseSrcsetHighestUrl(attrs.srcset), attrs.baseUrl)
    : null;

  const lazyFallback =
    maybeResolveUrl(attrs.dataSrc, attrs.baseUrl) ||
    maybeResolveUrl(attrs.dataOriginal, attrs.baseUrl) ||
    maybeResolveUrl(attrs.dataLazySrc, attrs.baseUrl) ||
    maybeResolveUrl(attrs.dataUrl, attrs.baseUrl);

  // If currentSrc/src is empty or a placeholder spacer, prefer lazy-load attributes first.
  if (!currentValid && !srcValid && lazyFallback) {
    return lazyFallback;
  }
  if (!currentValid && srcsetValid) {
    return srcsetValid;
  }
  return lazyFallback && !currentValid
    ? lazyFallback
    : currentValid || srcsetValid || srcValid || lazyFallback;
}

function rectArea(r: RectLike): number {
  return Math.max(0, r.width) * Math.max(0, r.height);
}

/** Returns the intersection of two rectangles, or null when they do not overlap. */
export function intersectRects(a: RectLike, b: RectLike): RectLike | null {
  const left = Math.max(a.left, b.left);
  const top = Math.max(a.top, b.top);
  const right = Math.min(a.left + a.width, b.left + b.width);
  const bottom = Math.min(a.top + a.height, b.top + b.height);
  const width = right - left;
  const height = bottom - top;
  if (width <= 0 || height <= 0) {
    return null;
  }
  return { left, top, width, height };
}

/**
 * Returns true for full-width thin decorative header/footer strips (such as
 * site masthead banners behind navbars) so standalone buttons do not obscure chrome.
 */
export function isDecorativeStripBanner(rect: RectLike, viewportWidth: number): boolean {
  if (rect.width <= 0 || rect.height <= 0 || viewportWidth <= 0) {
    return false;
  }
  return (
    rect.width >= viewportWidth * 0.72 && rect.height <= 220 && rect.width / rect.height >= 4.5
  );
}

function rectsOverlapSubstantially(a: RectLike, b: RectLike): boolean {
  const inter = intersectRects(a, b);
  if (!inter) {
    return false;
  }

  const interArea = rectArea(inter);
  const areaA = rectArea(a);
  const areaB = rectArea(b);
  if (areaA <= 0 || areaB <= 0) {
    return false;
  }

  const unionArea = areaA + areaB - interArea;
  if (unionArea > 0 && interArea / unionArea >= 0.65) {
    return true;
  }

  const minArea = Math.min(areaA, areaB);
  const containment = interArea / minArea;
  if (containment < 0.85) {
    return false;
  }

  const cxA = a.left + a.width * 0.5;
  const cyA = a.top + a.height * 0.5;
  const cxB = b.left + b.width * 0.5;
  const cyB = b.top + b.height * 0.5;
  const centerDist = Math.hypot(cxA - cxB, cyA - cyB);
  const maxDist = Math.max(32, 0.25 * Math.min(a.width, a.height, b.width, b.height));
  return centerDist <= maxDist;
}

/**
 * Removes duplicate stacked media elements (e.g. a poster `<img>` or CSS background
 * positioned directly behind/over a `<video>`), keeping the highest-priority target.
 */
export function deduplicateOverlappingTargets<T>(
  candidates: Array<OverlapCandidate<T>>,
): Array<OverlapCandidate<T>> {
  const sorted = [...candidates].sort((a, b) => {
    const prioDiff = KIND_PRIORITY[b.kind] - KIND_PRIORITY[a.kind];
    if (prioDiff !== 0) {
      return prioDiff;
    }
    return rectArea(b.rect) - rectArea(a.rect);
  });

  const kept: Array<OverlapCandidate<T>> = [];
  for (const cand of sorted) {
    if (kept.some((existing) => rectsOverlapSubstantially(existing.rect, cand.rect))) {
      continue;
    }
    kept.push(cand);
  }
  return kept;
}

/**
 * Returns true if >= 99.5% of sampled RGBA pixels are transparent or near-black,
 * indicating a DRM-protected video or unpreserved WebGL drawing buffer.
 */
export function isFrameVisuallyBlank(rgba: Uint8ClampedArray): boolean {
  const totalPixels = Math.floor(rgba.length / 4);
  if (totalPixels === 0) {
    return true;
  }
  const stride = Math.max(1, Math.min(4, Math.floor(totalPixels / 16)));
  let sampled = 0;
  let blank = 0;

  for (let p = 0; p < totalPixels; p += stride) {
    const i = p * 4;
    const r = rgba[i];
    const g = rgba[i + 1];
    const b = rgba[i + 2];
    const a = rgba[i + 3];
    sampled++;
    if (a <= 4 || (r <= 3 && g <= 3 && b <= 3)) {
      blank++;
    }
  }
  return sampled === 0 || blank / sampled >= 0.995;
}

/**
 * Computes a fast quantized perceptual checksum across 64 evenly-spaced RGBA samples
 * to skip redundant depth inference on static `<canvas>` elements.
 */
export function computeQuickFrameSignature(rgba: Uint8ClampedArray): number {
  const totalPixels = Math.floor(rgba.length / 4);
  if (totalPixels === 0) {
    return 0;
  }
  const samples = Math.min(64, totalPixels);
  let hash = 2166136261;
  for (let s = 0; s < samples; s++) {
    const p = Math.floor((s * totalPixels) / samples);
    const i = p * 4;
    const rq = rgba[i] >> 3;
    const gq = rgba[i + 1] >> 3;
    const bq = rgba[i + 2] >> 3;
    const aq = rgba[i + 3] >> 4;
    const packed = (rq << 14) | (gq << 9) | (bq << 4) | aq;
    hash ^= packed;
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}
