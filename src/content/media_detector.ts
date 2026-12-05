import {
  deduplicateOverlappingTargets,
  extractCssBackgroundImageUrl,
  resolveBestImageUrl,
  type MediaKind,
  type OverlapCandidate,
} from '../shared/media_patterns';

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

/**
 * Detects spatializable videos, images, `<canvas>` players, `<svg><image>` graphics,
 * CSS `background-image` media, and elements nested inside open Shadow DOMs.
 */
export class MediaDetector {
  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly layer: HTMLDivElement;
  private readonly entries = new Map<
    Element,
    { media: DetectedMedia; btn: HTMLButtonElement }
  >();
  private readonly visibleSet = new Set<Element>();
  private readonly observedRoots = new WeakSet<Node>();

  private readonly intersectionObserver: IntersectionObserver;
  private readonly resizeObserver: ResizeObserver;
  private readonly mutationObserver: MutationObserver;

  private enabled = true;
  private suppressed = false;
  private layoutScheduled = false;
  private scanTimer: number | null = null;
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
        gap: 5px;
        padding: 5px 10px;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.28);
        background: rgba(15, 23, 42, 0.84);
        backdrop-filter: blur(8px);
        color: #f8fafc;
        font: 600 12px/1 system-ui, -apple-system, sans-serif;
        letter-spacing: 0.02em;
        cursor: pointer;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
        transition: transform 120ms ease, background 120ms ease, border-color 120ms ease;
      }
      .as-btn:hover {
        transform: scale(1.06);
        background: rgba(37, 99, 235, 0.92);
        border-color: rgba(191, 219, 254, 0.8);
      }
      .as-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: linear-gradient(135deg, #22d3ee, #f472b6);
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
      { threshold: 0.05 },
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
    window.addEventListener('scroll', this.onViewportChange, {
      passive: true,
      capture: true,
    });
    window.addEventListener('resize', this.onViewportChange, { passive: true });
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
    this.mutationObserver.disconnect();
    this.intersectionObserver.disconnect();
    this.resizeObserver.disconnect();
    document.removeEventListener('load', this.onMediaLifecycleEvent, true);
    document.removeEventListener('loadeddata', this.onMediaLifecycleEvent, true);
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
    if (
      target instanceof HTMLImageElement ||
      target instanceof HTMLVideoElement ||
      target instanceof SVGImageElement
    ) {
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
    const dot = document.createElement('span');
    dot.className = 'as-dot';
    const label = document.createElement('span');
    label.textContent = '3D WebXR';
    btn.append(dot, label);

    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const latest = this.entries.get(media.element)?.media ?? media;
      this.onSelect(latest);
    });

    this.entries.set(media.element, { media, btn });
    this.layer.appendChild(btn);
    this.intersectionObserver.observe(media.element);
    this.resizeObserver.observe(media.element);
  }

  private isMediaEligible(
    media: DetectedMedia,
    rect: DOMRect,
    style: CSSStyleDeclaration,
  ): boolean {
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
        const img = el as HTMLImageElement;
        return (img.complete && img.naturalWidth > 0) || Boolean(media.sourceUrl);
      }
      case 'canvas': {
        const canvas = el as HTMLCanvasElement;
        if (canvas.width < 64 || canvas.height < 64) {
          return false;
        }
        const coversViewport =
          rect.width >= window.innerWidth * 0.92 &&
          rect.height >= window.innerHeight * 0.92;
        return !(style.pointerEvents === 'none' && coversViewport);
      }
      case 'svg-image':
        return Boolean(media.sourceUrl);
      case 'css-bg': {
        if (!media.sourceUrl) {
          return false;
        }
        const coversViewport =
          rect.width >= window.innerWidth * 0.92 &&
          rect.height >= window.innerHeight * 0.92;
        return !(coversViewport && el.childElementCount > 4);
      }
    }
  }

  private updatePositions(): void {
    if (!this.shouldShowButtons()) {
      return;
    }

    const candidates: Array<OverlapCandidate<{ media: DetectedMedia; btn: HTMLButtonElement; rect: DOMRect }>> = [];

    for (const [el, entry] of this.entries) {
      if (!el.isConnected || !this.visibleSet.has(el)) {
        entry.btn.style.display = 'none';
        continue;
      }
      const rect = el.getBoundingClientRect();
      const style = getComputedStyle(el);
      if (!this.isMediaEligible(entry.media, rect, style)) {
        entry.btn.style.display = 'none';
        continue;
      }
      candidates.push({
        id: { media: entry.media, btn: entry.btn, rect },
        kind: entry.media.kind,
        rect: {
          left: rect.left,
          top: rect.top,
          width: rect.width,
          height: rect.height,
        },
      });
    }

    const kept = deduplicateOverlappingTargets(candidates);
    const keptBtns = new Set<HTMLButtonElement>();

    for (const cand of kept) {
      const { btn, rect } = cand.id;
      keptBtns.add(btn);
      btn.style.display = 'inline-flex';
      const btnWidth = btn.offsetWidth || 86;
      const visTop = Math.max(0, rect.top);
      const visBottom = Math.min(window.innerHeight, rect.bottom);
      const visLeft = Math.max(0, rect.left);
      const visRight = Math.min(window.innerWidth, rect.right);

      const top = Math.max(
        8,
        Math.min(Math.max(8, visBottom - 36), visTop + 10),
      );
      const left = Math.max(
        8,
        Math.max(visLeft + 8, Math.min(window.innerWidth - btnWidth - 8, visRight - btnWidth - 10)),
      );
      btn.style.top = `${Math.round(top)}px`;
      btn.style.left = `${Math.round(left)}px`;
    }

    for (const entry of this.entries.values()) {
      if (!keptBtns.has(entry.btn)) {
        entry.btn.style.display = 'none';
      }
    }
  }
}
