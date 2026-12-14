import {
  deduplicateOverlappingTargets,
  extractCssBackgroundImageUrl,
  isDecorativeStripBanner,
  type MediaKind,
  type OverlapCandidate,
  type RectLike,
  resolveBestImageUrl,
} from '../shared/media_patterns';
import { traceEnd, traceStart } from '../shared/perf_trace';
import { getVisibleClippedRect, isPointOccludedByUnrelatedLayer } from './dom_visibility';

export interface DetectedMedia {
  kind: MediaKind;
  element: Element;
  sourceUrl?: string;
}

export type MediaTarget = DetectedMedia;

const MIN_MEDIA_WIDTH = 160;
const MIN_MEDIA_HEIGHT = 120;
const MAX_CSS_BG_STYLE_CHECKS = 450;
const SCAN_DEBOUNCE_MS = 180;

const IGNORED_BG_TAGS = new Set([
  'SCRIPT',
  'STYLE',
  'LINK',
  'META',
  'NOSCRIPT',
  'HEAD',
  'HTML',
  'BODY',
  'BR',
  'HR',
  'TEMPLATE',
  'SVG',
  'PATH',
  'G',
  'DEFS',
  'CLIPPATH',
  'LINEARGRADIENT',
  'STOP',
  'VIDEO',
  'IMG',
  'CANVAS',
  'IFRAME',
  'OPTION',
]);

const WATCHED_ATTRS = [
  'src',
  'srcset',
  'poster',
  'style',
  'class',
  'href',
  'xlink:href',
  'data-src',
  'data-original',
  'data-lazy-src',
  'data-srcset',
  'data-hi-res-src',
  'open',
  'hidden',
  'aria-hidden',
];

function resolveAbsoluteUrl(raw: string | null | undefined): string | undefined {
  if (!raw) {
    return undefined;
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    return undefined;
  }
  try {
    return new URL(trimmed, document.baseURI).href;
  } catch {
    return trimmed;
  }
}

function readImgSourceUrl(img: HTMLImageElement): string | undefined {
  return (
    resolveBestImageUrl({
      currentSrc: img.currentSrc,
      src: img.getAttribute('src') ?? img.src,
      srcset: img.getAttribute('srcset') ?? undefined,
      dataSrc: img.getAttribute('data-src') ?? undefined,
      dataOriginal: img.getAttribute('data-original') ?? undefined,
      dataLazySrc: img.getAttribute('data-lazy-src') ?? undefined,
      dataHiResSrc: img.getAttribute('data-hi-res-src') ?? undefined,
      dataSrcset: img.getAttribute('data-srcset') ?? undefined,
      dataUrl: img.getAttribute('data-url') ?? undefined,
      baseUrl: document.baseURI,
    }) ?? undefined
  );
}

function readSvgImageUrl(el: SVGImageElement): string | undefined {
  const raw =
    el.href?.baseVal ||
    el.getAttribute('href') ||
    el.getAttribute('xlink:href') ||
    el.getAttributeNS('http://www.w3.org/1999/xlink', 'href');
  return resolveAbsoluteUrl(raw);
}

interface DetectorEntry {
  media: DetectedMedia;
  btn: HTMLButtonElement;
  lastDisplay: string;
  lastTop: number;
  lastLeft: number;
  cachedWidth: number;
}

/**
 * Detects spatializable videos, images, `<canvas>` players, `<svg><image>` graphics,
 * CSS `background-image` media, and elements nested inside open Shadow DOMs.
 */
export class MediaDetector {
  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly layer: HTMLDivElement;
  private readonly entries = new Map<Element, DetectorEntry>();
  private readonly visibleSet = new Set<Element>();
  private readonly observedRoots = new WeakSet<Node>();

  private readonly intersectionObserver: IntersectionObserver;
  private readonly resizeObserver: ResizeObserver;
  private readonly mutationObserver: MutationObserver;

  private enabled = true;
  private suppressed = false;
  private layoutScheduled = false;
  private scanTimer: number | null = null;
  private videoSweepTimer: number | null = null;
  private readonly onSelect: (media: DetectedMedia) => void;

  constructor(onSelect: (media: DetectedMedia) => void) {
    this.onSelect = onSelect;

    this.host = document.createElement('div');
    this.host.setAttribute('data-auto-spatializer-host', '1');
    Object.assign(this.host.style, {
      position: 'fixed',
      inset: '0',
      width: '100vw',
      height: '100vh',
      pointerEvents: 'none',
      zIndex: '2147483640',
    });

    this.shadow = this.host.attachShadow({ mode: 'closed' });
    const style = document.createElement('style');
    style.textContent = `
      .as-layer {
        position: fixed;
        inset: 0;
        pointer-events: none;
      }
      .as-btn {
        position: fixed;
        pointer-events: auto;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 13px;
        border-radius: 999px;
        border: 1px solid rgba(218, 208, 238, 0.34);
        background: linear-gradient(180deg, rgba(35, 30, 52, 0.90), rgba(22, 18, 35, 0.94));
        backdrop-filter: blur(14px);
        color: #eae4f2;
        font: 600 12px/1 'Google Sans', 'Roboto', 'Inter', system-ui, -apple-system, sans-serif;
        letter-spacing: 0.01em;
        cursor: pointer;
        box-shadow: 0 6px 18px rgba(6, 3, 20, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.14);
        transition: transform 150ms cubic-bezier(0.34, 1.56, 0.64, 1), background 140ms ease,
          border-color 140ms ease, color 140ms ease;
      }
      .as-btn:hover {
        transform: translateY(-1px) scale(1.06);
        background: linear-gradient(180deg, #dfd0ff, #bfa5fb);
        border-color: rgba(255, 255, 255, 0.6);
        color: #23005c;
      }
      .as-btn:active {
        transform: scale(0.98);
      }
      .as-icon {
        width: 16px;
        height: 16px;
        flex-shrink: 0;
        display: block;
        color: #d0bcff;
        filter: drop-shadow(0 0 6px rgba(208, 188, 255, 0.55));
        transition: color 140ms ease, filter 140ms ease;
      }
      .as-btn:hover .as-icon {
        color: #23005c;
        filter: none;
      }
      @media (pointer: coarse) {
        .as-btn {
          min-height: 34px;
          padding: 7px 12px;
        }
      }
    `;
    this.layer = document.createElement('div');
    this.layer.className = 'as-layer';
    this.shadow.append(style, this.layer);

    this.intersectionObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            this.visibleSet.add(entry.target);
          } else {
            this.visibleSet.delete(entry.target);
          }
        }
        this.scheduleLayout();
      },
      { threshold: 0 },
    );

    this.resizeObserver = new ResizeObserver(() => {
      this.scheduleLayout();
    });

    this.mutationObserver = new MutationObserver(() => {
      this.scheduleScan();
    });
  }

  public start(): void {
    const mount = () => {
      if (!this.host.isConnected && document.documentElement) {
        document.documentElement.appendChild(this.host);
      }
      const root = document.documentElement || document;
      this.observeRoot(root);
      this.scanDocument();
    };

    if (document.documentElement) {
      mount();
    } else {
      window.addEventListener('DOMContentLoaded', mount, { once: true });
    }

    document.addEventListener('load', this.onMediaLifecycleEvent, { capture: true });
    document.addEventListener('loadeddata', this.onMediaLifecycleEvent, { capture: true });
    document.addEventListener('loadedmetadata', this.onMediaLifecycleEvent, { capture: true });
    document.addEventListener('canplay', this.onMediaLifecycleEvent, { capture: true });
    document.addEventListener('play', this.onMediaLifecycleEvent, { capture: true });
    document.addEventListener('playing', this.onMediaLifecycleEvent, { capture: true });
    document.addEventListener('durationchange', this.onMediaLifecycleEvent, { capture: true });
    window.addEventListener('scroll', this.onViewportChange, {
      passive: true,
      capture: true,
    });
    window.addEventListener('resize', this.onViewportChange, { passive: true });
    // Lightweight periodic sweep for dynamically mounted MSE/Shadow-DOM <video> players
    // whose srcObject/readyState changes without mutating HTML attributes.
    this.videoSweepTimer = window.setInterval(() => {
      if (!this.shouldShowButtons()) {
        return;
      }
      let needsLayout = false;
      for (const v of document.querySelectorAll('video')) {
        if (this.isOwnExtensionNode(v)) {
          continue;
        }
        if (!this.entries.has(v)) {
          this.registerMedia({
            kind: 'video',
            element: v,
            sourceUrl: resolveAbsoluteUrl(v.poster),
          });
          needsLayout = true;
        } else if (v.readyState >= 1 || v.videoWidth > 0) {
          const entry = this.entries.get(v);
          if (entry && entry.lastDisplay !== 'inline-flex') {
            needsLayout = true;
          }
        }
      }
      if (needsLayout) {
        this.scheduleLayout();
      }
    }, 1500);
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.layer.style.display = this.shouldShowButtons() ? 'block' : 'none';
    if (this.shouldShowButtons()) {
      this.scanDocument();
      this.scheduleLayout();
    }
  }

  public setSuppressed(suppressed: boolean): void {
    this.suppressed = suppressed;
    this.layer.style.display = this.shouldShowButtons() ? 'block' : 'none';
    if (this.shouldShowButtons()) {
      this.scheduleLayout();
    }
  }

  public dispose(): void {
    if (this.scanTimer !== null) {
      clearTimeout(this.scanTimer);
      this.scanTimer = null;
    }
    if (this.videoSweepTimer !== null) {
      clearInterval(this.videoSweepTimer);
      this.videoSweepTimer = null;
    }
    this.mutationObserver.disconnect();
    this.intersectionObserver.disconnect();
    this.resizeObserver.disconnect();
    document.removeEventListener('load', this.onMediaLifecycleEvent, true);
    document.removeEventListener('loadeddata', this.onMediaLifecycleEvent, true);
    document.removeEventListener('loadedmetadata', this.onMediaLifecycleEvent, true);
    document.removeEventListener('canplay', this.onMediaLifecycleEvent, true);
    document.removeEventListener('play', this.onMediaLifecycleEvent, true);
    document.removeEventListener('playing', this.onMediaLifecycleEvent, true);
    document.removeEventListener('durationchange', this.onMediaLifecycleEvent, true);
    window.removeEventListener('scroll', this.onViewportChange, true);
    window.removeEventListener('resize', this.onViewportChange);
    this.host.remove();
    this.entries.clear();
    this.visibleSet.clear();
  }

  private shouldShowButtons(): boolean {
    return this.enabled && !this.suppressed;
  }

  private onViewportChange = (): void => {
    this.scheduleLayout();
  };

  private onMediaLifecycleEvent = (e: Event): void => {
    const target = e.target;
    if (target instanceof HTMLVideoElement) {
      if (!this.isOwnExtensionNode(target) && !this.entries.has(target)) {
        this.registerMedia({
          kind: 'video',
          element: target,
          sourceUrl: resolveAbsoluteUrl(target.poster),
        });
      }
      this.scheduleLayout();
      return;
    }
    if (target instanceof HTMLImageElement || target instanceof SVGImageElement) {
      this.scheduleScan();
    }
  };

  private observeRoot(root: Node): void {
    if (this.observedRoots.has(root)) {
      return;
    }
    this.observedRoots.add(root);
    this.mutationObserver.observe(root, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: WATCHED_ATTRS,
    });
  }

  private scheduleScan(): void {
    if (!this.enabled || this.scanTimer !== null) {
      return;
    }
    this.scanTimer = window.setTimeout(() => {
      this.scanTimer = null;
      this.scanDocument();
    }, SCAN_DEBOUNCE_MS);
  }

  private scheduleLayout(): void {
    if (this.layoutScheduled || !this.shouldShowButtons()) {
      return;
    }
    this.layoutScheduled = true;
    requestAnimationFrame(() => {
      this.layoutScheduled = false;
      this.updatePositions();
    });
  }

  private isOwnExtensionNode(el: Element): boolean {
    return (
      el === this.host ||
      this.host.contains(el) ||
      el.hasAttribute('data-auto-spatializer-host') ||
      el.hasAttribute('data-auto-spatializer-overlay') ||
      el.hasAttribute('data-auto-spatializer-toggle')
    );
  }

  private scanDocument(): void {
    if (!document.documentElement) {
      return;
    }
    const scanSpan = traceStart('AS:dom.mediaDetectorScan', 'AutoSpatializer: DOM');
    const found = new Map<Element, DetectedMedia>();
    const cssBgBudget = { remaining: MAX_CSS_BG_STYLE_CHECKS };
    this.collectFromRoot(document, found, cssBgBudget);

    for (const [el, media] of found) {
      const existing = this.entries.get(el);
      if (existing) {
        existing.media = media;
        existing.btn.title = `Spatialize ${media.kind} to 3D with WebXR`;
      } else {
        this.registerMedia(media);
      }
      if (!this.visibleSet.has(el) && isElementInViewport(el)) {
        this.visibleSet.add(el);
      }
    }

    for (const [el, entry] of this.entries) {
      if (!found.has(el)) {
        this.intersectionObserver.unobserve(el);
        this.resizeObserver.unobserve(el);
        this.visibleSet.delete(el);
        entry.btn.remove();
        this.entries.delete(el);
      }
    }
    this.scheduleLayout();
    traceEnd(scanSpan, scanSpan ? [['found', found.size]] : undefined);
  }

  private collectFromRoot(
    root: Document | ShadowRoot,
    found: Map<Element, DetectedMedia>,
    cssBgBudget: { remaining: number },
  ): void {
    for (const el of root.querySelectorAll('video, img, canvas, svg image')) {
      if (this.isOwnExtensionNode(el)) {
        continue;
      }
      if (el instanceof HTMLVideoElement) {
        found.set(el, {
          kind: 'video',
          element: el,
          sourceUrl: resolveAbsoluteUrl(el.poster),
        });
      } else if (el instanceof HTMLImageElement) {
        found.set(el, {
          kind: 'img',
          element: el,
          sourceUrl: readImgSourceUrl(el),
        });
      } else if (el instanceof HTMLCanvasElement) {
        found.set(el, { kind: 'canvas', element: el });
      } else if (typeof SVGImageElement !== 'undefined' && el instanceof SVGImageElement) {
        found.set(el, {
          kind: 'svg-image',
          element: el,
          sourceUrl: readSvgImageUrl(el),
        });
      }
    }

    for (const el of root.querySelectorAll('*')) {
      if (this.isOwnExtensionNode(el)) {
        continue;
      }
      if (el.shadowRoot) {
        this.observeRoot(el.shadowRoot);
        this.collectFromRoot(el.shadowRoot, found, cssBgBudget);
      }
      if (
        cssBgBudget.remaining <= 0 ||
        found.has(el) ||
        IGNORED_BG_TAGS.has(el.tagName) ||
        !(el instanceof HTMLElement)
      ) {
        continue;
      }
      if (el.offsetWidth < MIN_MEDIA_WIDTH || el.offsetHeight < MIN_MEDIA_HEIGHT) {
        continue;
      }
      cssBgBudget.remaining--;
      const bgUrl = extractCssBackgroundImageUrl(getComputedStyle(el).backgroundImage);
      const resolvedBgUrl = resolveAbsoluteUrl(bgUrl);
      if (resolvedBgUrl) {
        found.set(el, {
          kind: 'css-bg',
          element: el,
          sourceUrl: resolvedBgUrl,
        });
      }
    }
  }

  private registerMedia(media: DetectedMedia): void {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'as-btn';
    btn.title = `Spatialize ${media.kind} to 3D with WebXR`;
    const icon = createVrHeadsetIcon();
    const label = document.createElement('span');
    label.textContent = 'Spatialize';
    btn.append(icon, label);

    const swallowPointer = (e: Event) => {
      e.stopPropagation();
    };
    btn.addEventListener('pointerdown', swallowPointer);
    btn.addEventListener('mousedown', swallowPointer);
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const latest = this.entries.get(media.element)?.media ?? media;
      this.onSelect(latest);
    });

    this.entries.set(media.element, {
      media,
      btn,
      lastDisplay: '',
      lastTop: -1,
      lastLeft: -1,
      cachedWidth: 0,
    });
    this.layer.appendChild(btn);
    this.intersectionObserver.observe(media.element);
    this.resizeObserver.observe(media.element);
  }

  private isMediaEligible(media: DetectedMedia, rect: DOMRect, style: CSSStyleDeclaration): boolean {
    if (
      style.display === 'none' ||
      style.visibility === 'hidden' ||
      style.visibility === 'collapse' ||
      Number.parseFloat(style.opacity || '1') < 0.05
    ) {
      return false;
    }

    if (
      rect.width < MIN_MEDIA_WIDTH ||
      rect.height < MIN_MEDIA_HEIGHT ||
      rect.bottom <= 0 ||
      rect.right <= 0 ||
      rect.top >= window.innerHeight ||
      rect.left >= window.innerWidth
    ) {
      return false;
    }

    const el = media.element;
    switch (media.kind) {
      case 'video': {
        const video = el as HTMLVideoElement;
        return (
          video.readyState >= 1 ||
          video.videoWidth > 0 ||
          Boolean(video.poster) ||
          Boolean(video.currentSrc || video.src || video.srcObject || video.querySelector('source'))
        );
      }
      case 'img': {
        if (isDecorativeStripBanner(rect, window.innerWidth)) {
          return false;
        }
        const img = el as HTMLImageElement;
        return (img.complete && img.naturalWidth > 0) || Boolean(media.sourceUrl);
      }
      case 'canvas': {
        const canvas = el as HTMLCanvasElement;
        if (canvas.width < 64 || canvas.height < 64) {
          return false;
        }
        const coversViewport =
          rect.width >= window.innerWidth * 0.92 && rect.height >= window.innerHeight * 0.92;
        return !(style.pointerEvents === 'none' && coversViewport);
      }
      case 'svg-image':
        return Boolean(media.sourceUrl);
      case 'css-bg': {
        if (!media.sourceUrl || isDecorativeStripBanner(rect, window.innerWidth)) {
          return false;
        }
        const coversViewport =
          rect.width >= window.innerWidth * 0.92 && rect.height >= window.innerHeight * 0.92;
        return !(coversViewport && el.childElementCount > 4);
      }
    }
  }

  private updatePositions(): void {
    if (!this.shouldShowButtons()) {
      return;
    }
    const layoutSpan = traceStart('AS:dom.mediaDetectorUpdatePositions', 'AutoSpatializer: DOM');

    // Strict READ phase: collect all geometry, styles, and occlusion checks using a single
    // per-pass ancestor clip cache before mutating any button styles (avoids layout thrashing).
    const ancestorCache = new WeakMap<Element, RectLike | null>();
    const candidates: Array<OverlapCandidate<{ entry: DetectorEntry; rect: RectLike }>> = [];
    const hiddenEntries: DetectorEntry[] = [];

    for (const [el, entry] of this.entries) {
      // Never drop <video> on stale IntersectionObserver state (e.g. players that start
      // 0x0 or live inside Shadow DOM / fixed layers); check clipped viewport rect directly.
      const isVideo = entry.media.kind === 'video';
      if (!el.isConnected || (!isVideo && !this.visibleSet.has(el))) {
        hiddenEntries.push(entry);
        continue;
      }
      const clipped = getVisibleClippedRect(el, ancestorCache);
      if (!clipped) {
        hiddenEntries.push(entry);
        continue;
      }
      const rectLike = {
        left: clipped.left,
        top: clipped.top,
        width: clipped.width,
        height: clipped.height,
        right: clipped.left + clipped.width,
        bottom: clipped.top + clipped.height,
      } as DOMRect;
      const style = getComputedStyle(el);
      if (!this.isMediaEligible(entry.media, rectLike, style)) {
        hiddenEntries.push(entry);
        continue;
      }
      if (
        isPointOccludedByUnrelatedLayer(
          el,
          clipped.left + clipped.width * 0.5,
          clipped.top + clipped.height * 0.5,
        )
      ) {
        hiddenEntries.push(entry);
        continue;
      }
      if (!entry.cachedWidth) {
        entry.cachedWidth = entry.btn.offsetWidth || 104;
      }
      candidates.push({
        id: { entry, rect: clipped },
        kind: entry.media.kind,
        rect: clipped,
      });
    }

    const kept = deduplicateOverlappingTargets(candidates);
    const placements: Array<{ entry: DetectorEntry; top: number; left: number }> = [];
    const keptEntries = new Set<DetectorEntry>();

    for (const cand of kept) {
      const { entry, rect } = cand.id;
      const pos = pickUnoccludedButtonPosition(entry.media.element, rect, entry.cachedWidth || 104);
      if (!pos) {
        hiddenEntries.push(entry);
        continue;
      }
      keptEntries.add(entry);
      placements.push({
        entry,
        top: Math.round(pos.top),
        left: Math.round(pos.left),
      });
    }

    // Strict WRITE phase: apply only changed style properties.
    for (const entry of hiddenEntries) {
      if (entry.lastDisplay !== 'none') {
        entry.btn.style.display = 'none';
        entry.lastDisplay = 'none';
      }
    }
    for (const entry of this.entries.values()) {
      if (!keptEntries.has(entry) && entry.lastDisplay !== 'none') {
        entry.btn.style.display = 'none';
        entry.lastDisplay = 'none';
      }
    }
    for (const item of placements) {
      const { entry, top, left } = item;
      if (entry.lastDisplay !== 'inline-flex') {
        entry.btn.style.display = 'inline-flex';
        entry.lastDisplay = 'inline-flex';
      }
      if (entry.lastTop !== top) {
        entry.btn.style.top = `${top}px`;
        entry.lastTop = top;
      }
      if (entry.lastLeft !== left) {
        entry.btn.style.left = `${left}px`;
        entry.lastLeft = left;
      }
    }
    traceEnd(
      layoutSpan,
      layoutSpan
        ? [
            ['entries', this.entries.size],
            ['kept', placements.length],
          ]
        : undefined,
    );
  }
}

function isElementInViewport(el: Element): boolean {
  if (el.closest('details:not([open])') && !el.closest('summary')) {
    return false;
  }
  const checkVis = (
    el as Element & {
      checkVisibility?: (opts?: { contentVisibilityAuto?: boolean; visibilityProperty?: boolean }) => boolean;
    }
  ).checkVisibility;
  if (
    typeof checkVis === 'function' &&
    !checkVis.call(el, { contentVisibilityAuto: true, visibilityProperty: true })
  ) {
    return false;
  }
  const r = el.getBoundingClientRect();
  return (
    r.width >= MIN_MEDIA_WIDTH &&
    r.height >= MIN_MEDIA_HEIGHT &&
    r.bottom > 0 &&
    r.right > 0 &&
    r.top < window.innerHeight &&
    r.left < window.innerWidth
  );
}

function createVrHeadsetIcon(): SVGSVGElement {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('class', 'as-icon');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('fill', 'currentColor');
  path.setAttribute('fill-rule', 'evenodd');
  path.setAttribute(
    'd',
    'M4.5 6h15A2.5 2.5 0 0 1 22 8.5v7a2.5 2.5 0 0 1-2.5 2.5h-3.8' +
      'a1.8 1.8 0 0 1-1.6-.98l-.84-1.68a1.4 1.4 0 0 0-2.52 0l-.84 1.68' +
      'a1.8 1.8 0 0 1-1.6.98H4.5A2.5 2.5 0 0 1 2 15.5v-7A2.5 2.5 0 0 1 4.5 6z' +
      'm3 8.2a2.2 2.2 0 1 0 0-4.4 2.2 2.2 0 0 0 0 4.4z' +
      'm9 0a2.2 2.2 0 1 0 0-4.4 2.2 2.2 0 0 0 0 4.4z',
  );
  svg.appendChild(path);
  return svg;
}

function pickUnoccludedButtonPosition(
  el: Element,
  rect: RectLike,
  btnWidth: number,
): { top: number; left: number } | null {
  const visTop = Math.max(0, rect.top);
  const visBottom = Math.min(window.innerHeight, rect.top + rect.height);
  const visLeft = Math.max(0, rect.left);
  const visRight = Math.min(window.innerWidth, rect.left + rect.width);

  const clampTop = (raw: number) =>
    Math.max(8, Math.min(window.innerHeight - 34, Math.min(Math.max(8, visBottom - 36), raw)));
  const clampLeft = (raw: number) =>
    Math.max(8, Math.max(visLeft + 8, Math.min(window.innerWidth - btnWidth - 8, raw)));

  const corners = [
    { top: clampTop(visTop + 10), left: clampLeft(visRight - btnWidth - 10) },
    { top: clampTop(visTop + 10), left: clampLeft(visLeft + 10) },
    { top: clampTop(visTop + 10), left: clampLeft((visLeft + visRight - btnWidth) * 0.5) },
    { top: clampTop(visBottom - 36), left: clampLeft(visRight - btnWidth - 10) },
    { top: clampTop(visBottom - 36), left: clampLeft(visLeft + 10) },
  ];

  for (const pos of corners) {
    if (!isPointOccludedByUnrelatedLayer(el, pos.left + btnWidth * 0.5, pos.top + 14, true)) {
      return pos;
    }
  }
  // Video players (YouTube, Bilibili, Shorts, Twitch) place interactive control bars on
  // multiple corners; still place the 3D WebXR button cleanly at top-right if only
  // interactive player controls (not an unrelated modal/opaque overlay) sit there.
  if (el instanceof HTMLVideoElement) {
    for (const pos of corners) {
      if (!isPointOccludedByUnrelatedLayer(el, pos.left + btnWidth * 0.5, pos.top + 14, false)) {
        return pos;
      }
    }
  }
  return null;
}
