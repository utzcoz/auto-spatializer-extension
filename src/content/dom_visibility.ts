import { intersectRects, type RectLike } from '../shared/media_patterns';

const CLIPPING_OVERFLOW = new Set(['hidden', 'clip', 'scroll', 'auto']);
const INTERACTIVE_TAGS = new Set(['BUTTON', 'INPUT', 'SELECT', 'TEXTAREA', 'A']);

export function isOwnExtensionElement(el: Element): boolean {
  return (
    el.hasAttribute('data-auto-spatializer-host') ||
    el.hasAttribute('data-auto-spatializer-overlay')
  );
}

function getParentCrossingShadow(el: Element): Element | null {
  if (el.parentElement) {
    return el.parentElement;
  }
  const root = el.getRootNode();
  if (root instanceof ShadowRoot && root.host) {
    return root.host;
  }
  return null;
}

function parseCssColorAlpha(colorStr: string): number {
  if (!colorStr || colorStr === 'transparent') {
    return 0;
  }
  const rgbaMatch = colorStr.match(/rgba?\(\s*[\d.\s,/%]+\)/i);
  if (!rgbaMatch) {
    return 0;
  }
  const inner = rgbaMatch[0];
  const slashIdx = inner.indexOf('/');
  if (slashIdx !== -1) {
    const aStr = inner.slice(slashIdx + 1, -1).trim();
    if (aStr.endsWith('%')) {
      return Math.max(0, Math.min(1, Number.parseFloat(aStr) / 100));
    }
    const a = Number.parseFloat(aStr);
    return Number.isFinite(a) ? Math.max(0, Math.min(1, a)) : 1;
  }
  const parts = inner.slice(inner.indexOf('(') + 1, -1).split(',');
  if (parts.length >= 4) {
    const a = Number.parseFloat(parts[3]);
    return Number.isFinite(a) ? Math.max(0, Math.min(1, a)) : 1;
  }
  return 1;
}

function getAncestorClipRect(
  cur: Element | null,
  vw: number,
  vh: number,
  cache: WeakMap<Element, RectLike | null>,
): RectLike | null {
  if (!cur || cur === document.documentElement) {
    return { left: 0, top: 0, width: vw, height: vh };
  }
  if (cache.has(cur)) {
    return cache.get(cur) ?? null;
  }

  const parentClip = getAncestorClipRect(getParentCrossingShadow(cur), vw, vh, cache);
  if (!parentClip) {
    cache.set(cur, null);
    return null;
  }

  const style = getComputedStyle(cur);
  const clipX = CLIPPING_OVERFLOW.has(style.overflowX);
  const clipY = CLIPPING_OVERFLOW.has(style.overflowY);
  let res: RectLike | null = parentClip;
  if (clipX || clipY) {
    const cr = cur.getBoundingClientRect();
    const left = clipX ? cr.left : parentClip.left;
    const right = clipX ? cr.right : parentClip.left + parentClip.width;
    const top = clipY ? cr.top : parentClip.top;
    const bottom = clipY ? cr.bottom : parentClip.top + parentClip.height;
    res = intersectRects(parentClip, {
      left,
      top,
      width: right - left,
      height: bottom - top,
    });
  }
  cache.set(cur, res);
  return res;
}

function computeClippedRectFromRaw(
  el: Element,
  raw: DOMRect,
  vw: number,
  vh: number,
  ancestorCache?: WeakMap<Element, RectLike | null>,
): RectLike | null {
  if (
    raw.width < 1 ||
    raw.height < 1 ||
    raw.right <= 0 ||
    raw.bottom <= 0 ||
    raw.left >= vw ||
    raw.top >= vh
  ) {
    return null;
  }

  const rawBox: RectLike = { left: raw.left, top: raw.top, width: raw.width, height: raw.height };
  if (ancestorCache) {
    const ancestorClip = getAncestorClipRect(getParentCrossingShadow(el), vw, vh, ancestorCache);
    if (!ancestorClip) {
      return null;
    }
    const clipped = intersectRects(rawBox, ancestorClip);
    return clipped && clipped.width >= 1 && clipped.height >= 1 ? clipped : null;
  }

  let current: RectLike | null = intersectRects(rawBox, { left: 0, top: 0, width: vw, height: vh });
  if (!current) {
    return null;
  }

  let cur = getParentCrossingShadow(el);
  while (cur && cur !== document.documentElement && current) {
    const style = getComputedStyle(cur);
    const clipX = CLIPPING_OVERFLOW.has(style.overflowX);
    const clipY = CLIPPING_OVERFLOW.has(style.overflowY);
    if (clipX || clipY) {
      const cr = cur.getBoundingClientRect();
      const left = clipX ? cr.left : current.left;
      const right = clipX ? cr.right : current.left + current.width;
      const top = clipY ? cr.top : current.top;
      const bottom = clipY ? cr.bottom : current.top + current.height;
      current = intersectRects(current, {
        left,
        top,
        width: right - left,
        height: bottom - top,
      });
    }
    cur = getParentCrossingShadow(cur);
  }

  return current && current.width >= 1 && current.height >= 1 ? current : null;
}

/**
 * Returns the viewport- and ancestor-overflow-clipped bounding rectangle of an element,
 * or null if clipped out of view (width < 1 or height < 1).
 */
export function getVisibleClippedRect(
  el: Element,
  ancestorCache?: WeakMap<Element, RectLike | null>,
): RectLike | null {
  const vw = Math.max(1, window.innerWidth);
  const vh = Math.max(1, window.innerHeight);
  return computeClippedRectFromRaw(el, el.getBoundingClientRect(), vw, vh, ancestorCache);
}

/**
 * Checks whether point `(x, y)` on `el` is occluded by an unrelated layer such as
 * a floating popover, modal dialog, or fixed navbar (without false-positives on
 * intra-card badges or video player click-shields).
 */
export function isPointOccludedByUnrelatedLayer(
  el: Element,
  x: number,
  y: number,
  treatInteractiveAsBlocking = false,
): boolean {
  const vw = Math.max(1, window.innerWidth);
  const vh = Math.max(1, window.innerHeight);
  if (x < 0 || x >= vw || y < 0 || y >= vh) {
    return true;
  }
  const cx = Math.min(vw - 1, Math.max(0, Math.round(x)));
  const cy = Math.min(vh - 1, Math.max(0, Math.round(y)));
  const hit = document.elementFromPoint(cx, cy);
  if (!hit || hit === el || el.contains(hit) || hit.contains(el)) {
    return false;
  }
  if (isOwnExtensionElement(hit)) {
    return false;
  }

  const isVideoTarget = el instanceof HTMLVideoElement;
  const elAncestors = new Set<Element>();
  let curEl: Element | null = el;
  for (
    let i = 0;
    i < 32 && curEl && curEl !== document.body && curEl !== document.documentElement;
    i++
  ) {
    elAncestors.add(curEl);
    curEl = getParentCrossingShadow(curEl);
  }

  let commonDepthFromEl = 999;
  let hasModalOverlay = false;
  let hasOpaqueOrFloatingOverlay = false;
  let hasInteractiveOverlay = false;

  let cur: Element | null = hit;
  while (cur && cur !== document.body && cur !== document.documentElement) {
    if (elAncestors.has(cur)) {
      let depth = 0;
      let walk: Element | null = el;
      while (walk && walk !== cur) {
        depth++;
        walk = getParentCrossingShadow(walk);
      }
      commonDepthFromEl = depth;
      break;
    }

    const style = getComputedStyle(cur);
    const role = cur.getAttribute('role') || '';
    const bgAlpha = parseCssColorAlpha(style.backgroundColor);
    const isModalLike =
      cur.tagName === 'DIALOG' ||
      role === 'dialog' ||
      role === 'menu' ||
      cur.getAttribute('aria-modal') === 'true' ||
      (style.position === 'fixed' &&
        bgAlpha >= 0.5 &&
        cur.querySelector('[role="dialog"], [aria-modal="true"], dialog[open]') !== null);

    if (isModalLike) {
      hasModalOverlay = true;
    }
    if (
      isModalLike ||
      style.position === 'fixed' ||
      style.position === 'sticky' ||
      bgAlpha >= 0.8
    ) {
      hasOpaqueOrFloatingOverlay = true;
    }

    if (
      treatInteractiveAsBlocking &&
      style.pointerEvents !== 'none' &&
      (INTERACTIVE_TAGS.has(cur.tagName) || role === 'button' || role === 'tab')
    ) {
      hasInteractiveOverlay = true;
    }

    cur = getParentCrossingShadow(cur);
  }

  if (hasModalOverlay) {
    return true;
  }
  // Modern video players (YouTube, Bilibili, Shorts/Reels, Twitch, Reddit) wrap <video>
  // with sibling click-shields, danmaku/caption layers, pause posters, and sticky/fixed
  // player HUD containers sharing a common player ancestor (depth <= 6). Only treat an
  // opaque/fixed element as occluding a <video> if it comes from an UNRELATED page layer.
  if (hasOpaqueOrFloatingOverlay) {
    if (isVideoTarget && commonDepthFromEl <= 6) {
      return false;
    }
    return true;
  }
  if (treatInteractiveAsBlocking && hasInteractiveOverlay && commonDepthFromEl > 3) {
    return true;
  }
  return false;
}
