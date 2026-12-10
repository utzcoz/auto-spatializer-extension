import { isOwnExtensionElement } from './dom_visibility';

export interface VideoPlaybackState {
  hasVideo: boolean;
  paused: boolean;
  currentTime: number;
  duration: number;
  canSeek: boolean;
  hasPrevButton: boolean;
  hasNextButton: boolean;
}

export type VideoNavResolution =
  | { kind: 'click-element'; element: HTMLElement; mayNavigatePage: boolean }
  | { kind: 'navigate-url'; url: string }
  | { kind: 'switch-video'; video: HTMLVideoElement }
  | { kind: 'history-back' }
  | { kind: 'fallback-seek' };

export interface VideoControllerHooks {
  onSwitchVideo?: (video: HTMLVideoElement) => void;
  onBeforePageNavigation?: () => Promise<void> | void;
  onAfterNavTrigger?: (direction: 'prev' | 'next') => void;
}

const KNOWN_PREV_SELECTORS = [
  '.ytp-prev-button',
  '.bpx-player-ctrl-prev',
  '.vjs-previous-button',
  '#navigation-button-up button',
  '[data-e2e="arrow-left"]',
  '[data-uia="control-prev"]',
  '.art-control-prev',
];

const KNOWN_NEXT_SELECTORS = [
  '.ytp-next-button',
  '.bpx-player-ctrl-next',
  '.vjs-next-button',
  '#navigation-button-down button',
  '[data-e2e="arrow-right"]',
  '[data-uia="control-next"]',
  '[data-uia="next-episode-seamless-button"]',
  '.art-control-next',
];

const PLAYLIST_CONTAINER_SELECTORS = [
  'ytd-playlist-panel-renderer',
  '.video-pod',
  '.multi-page',
  '.list-box',
  '[class*="playlist" i]',
  '[class*="episode" i]',
  '[class*="chapter" i]',
  '[class*="video-list" i]',
  '[role="listbox"]',
];

const ACTIVE_ITEM_SELECTOR =
  '.active, .on, .cur, .selected, [selected], ' +
  '[aria-current="true"], [aria-current="page"], [aria-selected="true"]';

const WATCH_NEXT_REC_SELECTORS = [
  '#related a#thumbnail[href*="/watch?v="]',
  'ytd-watch-next-secondary-results-renderer a[href*="/watch?v="]',
  '.rec-list a[href*="/video/"]',
];

const PREV_KEYWORDS = /\b(prev|previous|back|rewind)\b|上一[集首节段页P个]/i;
const NEXT_KEYWORDS = /\b(next|forward|skip)\b|下一[集首节段页P个]/i;
const EXPLICIT_PAGE_PREV_KEYWORDS =
  /^(prev|previous)(\s+(video|episode|part|chapter|page))?$|上一[集节段页P个]/i;
const EXPLICIT_PAGE_NEXT_KEYWORDS = /^next(\s+(video|episode|part|chapter|page))?$|下一[集节段页P个]/i;
const SKIP_SECONDS_LABEL = /[-+]\s*\d+\s*s\b|\b\d+\s*seconds?\b/i;

const TRACK_EVENTS: ReadonlyArray<keyof HTMLMediaElementEventMap> = [
  'play',
  'pause',
  'timeupdate',
  'seeking',
  'seeked',
  'durationchange',
  'loadedmetadata',
  'ended',
];

export function formatMediaTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return '0:00';
  }
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const sStr = String(s).padStart(2, '0');
  if (h > 0) {
    return `${h}:${String(m).padStart(2, '0')}:${sStr}`;
  }
  return `${m}:${sStr}`;
}

function isInsideOwnExtension(el: Element): boolean {
  if (typeof el.hasAttribute === 'function' && isOwnExtensionElement(el)) {
    return true;
  }
  if (typeof el.closest === 'function') {
    return Boolean(
      el.closest(
        '[data-auto-spatializer-host], [data-auto-spatializer-overlay], [data-auto-spatializer-toggle]',
      ),
    );
  }
  return false;
}

function resolveSafeHttpUrl(rawHref: string | null | undefined): string | null {
  if (!rawHref) {
    return null;
  }
  const trimmed = rawHref.trim();
  if (!trimmed || trimmed.startsWith('#')) {
    return null;
  }
  try {
    const base =
      typeof document !== 'undefined' && document.baseURI
        ? document.baseURI
        : typeof window !== 'undefined'
          ? window.location.href
          : 'http://localhost/';
    const resolved = new URL(trimmed, base);
    if (resolved.protocol !== 'http:' && resolved.protocol !== 'https:') {
      return null;
    }
    return resolved.href;
  } catch {
    return null;
  }
}

function isUsableNavButton(el: Element | null): el is HTMLElement {
  if (!el || !(el instanceof HTMLElement)) {
    return false;
  }
  if (isInsideOwnExtension(el)) {
    return false;
  }
  if ((el as HTMLButtonElement).disabled) {
    return false;
  }
  if (typeof el.getAttribute === 'function' && el.getAttribute('aria-disabled') === 'true') {
    return false;
  }
  if (el.hidden) {
    return false;
  }
  if (el.tagName === 'A' && typeof el.getAttribute === 'function') {
    const rawHref = el.getAttribute('href');
    if (rawHref !== null && !rawHref.trim().startsWith('#') && !resolveSafeHttpUrl(rawHref)) {
      return false;
    }
  }
  if (typeof getComputedStyle === 'function' && el instanceof Element) {
    try {
      const style = getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden') {
        return false;
      }
    } catch {
      // Ignore getComputedStyle failures in test mocks.
    }
  }
  return true;
}

function describeNavElement(el: Element): string {
  const text = (el.textContent ?? '').trim();
  const compactText = text.length <= 40 ? text : '';
  return [
    typeof el.getAttribute === 'function' ? (el.getAttribute('aria-label') ?? '') : '',
    typeof el.getAttribute === 'function' ? (el.getAttribute('title') ?? '') : '',
    typeof el.getAttribute === 'function' ? (el.getAttribute('data-testid') ?? '') : '',
    typeof el.className === 'string' ? el.className : '',
    compactText,
  ]
    .join(' ')
    .trim();
}

function safeQuerySelector(root: ParentNode | null | undefined, selector: string): Element | null {
  if (!root || typeof (root as Element).querySelector !== 'function') {
    return null;
  }
  try {
    return (root as Element).querySelector(selector);
  } catch {
    return null;
  }
}

function safeQuerySelectorAll(root: ParentNode | null | undefined, selector: string): Element[] {
  if (!root || typeof (root as Element).querySelectorAll !== 'function') {
    return [];
  }
  try {
    return Array.from((root as Element).querySelectorAll(selector));
  } catch {
    return [];
  }
}

/**
 * Returns connected, eligible `<video>` elements on the page, excluding extension nodes.
 */
export function isVideoActivelyPlaying(video: HTMLVideoElement): boolean {
  return !video.paused && !video.ended && video.readyState >= 2 && video.videoWidth > 0;
}

export function selectBestResumableVideo(root?: ParentNode): {
  video: HTMLVideoElement | null;
  activelyPlaying: boolean;
} {
  const candidates = findEligiblePageVideos(root);
  if (candidates.length === 0) {
    return { video: null, activelyPlaying: false };
  }
  const playing = candidates.find((v) => isVideoActivelyPlaying(v));
  if (playing) {
    return { video: playing, activelyPlaying: true };
  }
  // Prefer a video with loaded metadata or larger rendered area over hidden/preload stubs.
  const ranked = [...candidates].sort((a, b) => {
    const areaA = a.videoWidth * a.videoHeight || a.clientWidth * a.clientHeight;
    const areaB = b.videoWidth * b.videoHeight || b.clientWidth * b.clientHeight;
    return areaB - areaA;
  });
  return { video: ranked[0] ?? null, activelyPlaying: false };
}

export function findEligiblePageVideos(root?: ParentNode): HTMLVideoElement[] {
  const searchRoot = root ?? (typeof document !== 'undefined' ? document : null);
  if (!searchRoot) {
    return [];
  }
  const videos = safeQuerySelectorAll(searchRoot, 'video') as HTMLVideoElement[];
  return videos.filter((v) => {
    if (v.isConnected === false || isInsideOwnExtension(v)) {
      return false;
    }
    const hasSource =
      Boolean(v.currentSrc || v.src || v.srcObject) ||
      v.readyState >= 1 ||
      v.videoWidth > 0 ||
      safeQuerySelector(v, 'source') !== null;
    return hasSource;
  });
}

function findKnownNavButton(video: HTMLVideoElement, direction: 'prev' | 'next'): HTMLElement | null {
  const knownSelectors = direction === 'prev' ? KNOWN_PREV_SELECTORS : KNOWN_NEXT_SELECTORS;
  let ancestor: Element | null = video.parentElement;
  const docBody = typeof document !== 'undefined' ? document.body : null;
  const docEl = typeof document !== 'undefined' ? document.documentElement : null;

  for (let depth = 0; depth < 8 && ancestor && ancestor !== docBody && ancestor !== docEl; depth++) {
    for (const sel of knownSelectors) {
      const candidate = safeQuerySelector(ancestor, sel);
      if (isUsableNavButton(candidate)) {
        return candidate;
      }
    }
    ancestor = ancestor.parentElement;
  }

  if (typeof document !== 'undefined') {
    for (const sel of knownSelectors) {
      const candidate = safeQuerySelector(document, sel);
      if (isUsableNavButton(candidate)) {
        return candidate;
      }
    }
  }
  return null;
}

function findScopedPlayerNavButton(video: HTMLVideoElement, direction: 'prev' | 'next'): HTMLElement | null {
  const keywordRegex = direction === 'prev' ? PREV_KEYWORDS : NEXT_KEYWORDS;
  let ancestor: Element | null = video.parentElement;
  const docBody = typeof document !== 'undefined' ? document.body : null;
  const docEl = typeof document !== 'undefined' ? document.documentElement : null;

  for (let depth = 0; depth < 6 && ancestor && ancestor !== docBody && ancestor !== docEl; depth++) {
    const buttons = safeQuerySelectorAll(ancestor, 'button, a, [role="button"]');
    for (const candidate of buttons) {
      if (typeof candidate.contains === 'function' && candidate.contains(video)) {
        continue;
      }
      if (!isUsableNavButton(candidate)) {
        continue;
      }
      const desc = describeNavElement(candidate);
      if (!desc || SKIP_SECONDS_LABEL.test(desc)) {
        continue;
      }
      if (keywordRegex.test(desc)) {
        return candidate;
      }
    }
    ancestor = ancestor.parentElement;
  }
  return null;
}

/**
 * Searches the player's ancestors (plus global known player selectors) for a built-in
 * previous/next episode/track button.
 */
export function findPlayerNavButton(video: HTMLVideoElement, direction: 'prev' | 'next'): HTMLElement | null {
  return findKnownNavButton(video, direction) ?? findScopedPlayerNavButton(video, direction);
}

function extractClickableFromItem(item: Element): HTMLElement | null {
  if (
    (item.tagName === 'A' ||
      item.tagName === 'BUTTON' ||
      item.getAttribute?.('role') === 'button' ||
      typeof (item as HTMLElement).onclick === 'function') &&
    isUsableNavButton(item)
  ) {
    return item;
  }
  const inner = safeQuerySelector(item, 'a, button, [role="button"]');
  if (isUsableNavButton(inner)) {
    return inner;
  }
  if (isUsableNavButton(item)) {
    return item;
  }
  return null;
}

function findPlaylistSiblingControl(direction: 'prev' | 'next'): HTMLElement | null {
  if (typeof document === 'undefined') {
    return null;
  }
  const currentHref = typeof window !== 'undefined' ? window.location.href : '';

  for (const containerSel of PLAYLIST_CONTAINER_SELECTORS) {
    const containers = safeQuerySelectorAll(document, containerSel);
    for (const container of containers) {
      if (isInsideOwnExtension(container)) {
        continue;
      }
      let activeItem = safeQuerySelector(container, ACTIVE_ITEM_SELECTOR);
      if (!activeItem && currentHref) {
        const links = safeQuerySelectorAll(container, 'a[href]');
        activeItem = links.find((a) => resolveSafeHttpUrl(a.getAttribute?.('href')) === currentHref) ?? null;
      }
      if (!activeItem) {
        continue;
      }

      // Climb to the direct row/item inside a list container if needed so sibling traversal works
      // whether the active class sits on an <li> or on an inner <a>.
      let row: Element | null = activeItem;
      while (
        row.parentElement &&
        row.parentElement !== container &&
        row.parentElement.children.length === 1
      ) {
        row = row.parentElement;
      }

      const sibling = direction === 'next' ? row.nextElementSibling : row.previousElementSibling;
      if (sibling) {
        const target = extractClickableFromItem(sibling);
        if (target) {
          return target;
        }
      }
    }
  }
  return null;
}

function findPageLevelNavTarget(
  direction: 'prev' | 'next',
): { kind: 'click-element'; element: HTMLElement } | { kind: 'navigate-url'; url: string } | null {
  if (typeof document === 'undefined') {
    return null;
  }
  const relValue = direction === 'prev' ? 'prev' : 'next';

  for (const a of safeQuerySelectorAll(document, `a[rel~="${relValue}" i]`)) {
    if (isUsableNavButton(a) && resolveSafeHttpUrl(a.getAttribute?.('href'))) {
      return { kind: 'click-element', element: a };
    }
  }

  for (const link of safeQuerySelectorAll(document, `link[rel~="${relValue}" i]`)) {
    const url = resolveSafeHttpUrl(link.getAttribute?.('href'));
    if (url) {
      return { kind: 'navigate-url', url };
    }
  }

  const explicitRegex = direction === 'prev' ? EXPLICIT_PAGE_PREV_KEYWORDS : EXPLICIT_PAGE_NEXT_KEYWORDS;
  for (const candidate of safeQuerySelectorAll(document, 'a, button, [role="button"]')) {
    if (!isUsableNavButton(candidate)) {
      continue;
    }
    const label = [
      candidate.getAttribute?.('aria-label') ?? '',
      candidate.getAttribute?.('title') ?? '',
      (candidate.textContent ?? '').trim(),
    ].find((s) => s.length > 0 && explicitRegex.test(s));
    if (label) {
      return { kind: 'click-element', element: candidate };
    }
  }

  if (direction === 'next') {
    const currentHref = typeof window !== 'undefined' ? window.location.href : '';
    for (const sel of WATCH_NEXT_REC_SELECTORS) {
      for (const a of safeQuerySelectorAll(document, sel)) {
        const href = resolveSafeHttpUrl(a.getAttribute?.('href'));
        if (href && href !== currentHref && isUsableNavButton(a)) {
          return { kind: 'click-element', element: a };
        }
      }
    }
  }

  return null;
}

function canUseSameOriginHistoryBack(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return false;
  }
  if (!window.history || window.history.length <= 1) {
    return false;
  }
  const referrer = document.referrer;
  if (!referrer || referrer === window.location.href) {
    return false;
  }
  try {
    return new URL(referrer).origin === window.location.origin;
  } catch {
    return false;
  }
}

/**
 * Resolves the best cross-page, playlist, multi-video, or fallback action for Prev/Next.
 */
export function resolveVideoNavigation(
  video: HTMLVideoElement,
  direction: 'prev' | 'next',
): VideoNavResolution {
  const playerBtn = findPlayerNavButton(video, direction);
  if (playerBtn) {
    return { kind: 'click-element', element: playerBtn, mayNavigatePage: true };
  }

  const playlistSibling = findPlaylistSiblingControl(direction);
  if (playlistSibling) {
    return { kind: 'click-element', element: playlistSibling, mayNavigatePage: true };
  }

  const pageVideos = findEligiblePageVideos();
  if (pageVideos.length >= 2) {
    const idx = pageVideos.indexOf(video);
    const targetIdx = idx >= 0 ? idx + (direction === 'next' ? 1 : -1) : -1;
    if (targetIdx >= 0 && targetIdx < pageVideos.length) {
      return { kind: 'switch-video', video: pageVideos[targetIdx] };
    }
  }

  const pageTarget = findPageLevelNavTarget(direction);
  if (pageTarget) {
    if (pageTarget.kind === 'navigate-url') {
      return pageTarget;
    }
    return { kind: 'click-element', element: pageTarget.element, mayNavigatePage: true };
  }

  if (direction === 'prev' && canUseSameOriginHistoryBack()) {
    return { kind: 'history-back' };
  }

  return { kind: 'fallback-seek' };
}

/**
 * Built-in playback transport controller shared by the 2D Spatializer bar and the
 * in-VR 3D control dock.
 */
export class VideoPlaybackController {
  private video: HTMLVideoElement | null = null;
  private hooks: VideoControllerHooks;
  private listeners: Set<(state: VideoPlaybackState) => void> = new Set();
  private disposed = false;

  private readonly onMediaEvent = (): void => {
    this.notify();
  };

  constructor(video: HTMLVideoElement | null = null, hooks: VideoControllerHooks = {}) {
    this.hooks = hooks;
    this.setVideo(video);
  }

  public get hasVideo(): boolean {
    return this.video !== null;
  }

  public getVideo(): HTMLVideoElement | null {
    return this.video;
  }

  public setVideo(video: HTMLVideoElement | null): void {
    if (this.video === video) {
      return;
    }
    this.detachListeners();
    this.video = video;
    if (video && !this.disposed) {
      for (const ev of TRACK_EVENTS) {
        video.addEventListener(ev, this.onMediaEvent);
      }
    }
    this.notify();
  }

  public getState(): VideoPlaybackState {
    const v = this.video;
    if (!v) {
      return {
        hasVideo: false,
        paused: true,
        currentTime: 0,
        duration: 0,
        canSeek: false,
        hasPrevButton: false,
        hasNextButton: false,
      };
    }
    const rawDuration = v.duration;
    const finiteDuration = Number.isFinite(rawDuration) && rawDuration > 0 ? rawDuration : 0;
    const rawCurrent = v.currentTime;
    const currentTime = Number.isFinite(rawCurrent) && rawCurrent > 0 ? rawCurrent : 0;
    const canSeek =
      finiteDuration > 0 ||
      (v.seekable && v.seekable.length > 0 && Number.isFinite(v.seekable.end(v.seekable.length - 1)));
    return {
      hasVideo: true,
      paused: v.paused || v.ended,
      currentTime: finiteDuration > 0 ? Math.min(finiteDuration, currentTime) : currentTime,
      duration: finiteDuration,
      canSeek,
      hasPrevButton: resolveVideoNavigation(v, 'prev').kind !== 'fallback-seek',
      hasNextButton: resolveVideoNavigation(v, 'next').kind !== 'fallback-seek',
    };
  }

  public togglePlayPause(): void {
    const v = this.video;
    if (!v) {
      return;
    }
    if (v.paused || v.ended) {
      if (v.ended) {
        v.currentTime = 0;
      }
      void v.play()?.catch?.(() => {});
    } else {
      v.pause();
    }
    this.notify();
  }

  public seekToFraction(fraction: number): void {
    const v = this.video;
    if (!v) {
      return;
    }
    const clamped = Math.max(0, Math.min(1, fraction));
    const duration = v.duration;
    if (Number.isFinite(duration) && duration > 0) {
      v.currentTime = clamped * duration;
      this.notify();
      return;
    }
    if (v.seekable && v.seekable.length > 0) {
      const start = v.seekable.start(0);
      const end = v.seekable.end(v.seekable.length - 1);
      if (Number.isFinite(start) && Number.isFinite(end) && end > start) {
        v.currentTime = start + clamped * (end - start);
        this.notify();
      }
    }
  }

  public seekBySeconds(deltaSeconds: number): void {
    const v = this.video;
    if (!v) {
      return;
    }
    const current = Number.isFinite(v.currentTime) ? v.currentTime : 0;
    const duration = v.duration;
    let next = Math.max(0, current + deltaSeconds);
    if (Number.isFinite(duration) && duration > 0) {
      next = Math.min(duration, next);
    }
    v.currentTime = next;
    this.notify();
  }

  private runWithPreNavHook(action: () => void): void {
    const maybePromise = this.hooks.onBeforePageNavigation?.();
    if (maybePromise && typeof (maybePromise as Promise<unknown>).then === 'function') {
      let timerId: ReturnType<typeof setTimeout> | null = null;
      const timeout = new Promise<void>((resolve) => {
        timerId = setTimeout(resolve, 60);
      });
      void Promise.race([
        (maybePromise as Promise<unknown>).then(
          () => undefined,
          () => undefined,
        ),
        timeout,
      ]).then(() => {
        if (timerId !== null) {
          clearTimeout(timerId);
        }
        if (!this.disposed) {
          action();
        }
      });
      return;
    }
    action();
  }

  private navigate(direction: 'prev' | 'next'): void {
    const v = this.video;
    if (!v) {
      return;
    }
    const res = resolveVideoNavigation(v, direction);
    switch (res.kind) {
      case 'switch-video':
        if (this.hooks.onSwitchVideo) {
          this.hooks.onSwitchVideo(res.video);
        } else {
          this.setVideo(res.video);
        }
        return;
      case 'click-element':
        if (res.mayNavigatePage) {
          this.runWithPreNavHook(() => {
            res.element.click();
            this.hooks.onAfterNavTrigger?.(direction);
          });
        } else {
          res.element.click();
          this.hooks.onAfterNavTrigger?.(direction);
        }
        return;
      case 'navigate-url':
        this.runWithPreNavHook(() => {
          window.location.assign(res.url);
        });
        return;
      case 'history-back':
        this.runWithPreNavHook(() => {
          window.history.back();
        });
        return;
      case 'fallback-seek':
        if (direction === 'prev') {
          if (v.currentTime > 3) {
            v.currentTime = 0;
            this.notify();
          } else {
            this.seekBySeconds(-15);
          }
        } else {
          this.seekBySeconds(15);
        }
        return;
    }
  }

  public previousTrack(): void {
    this.navigate('prev');
  }

  public nextTrack(): void {
    this.navigate('next');
  }

  public subscribe(callback: (state: VideoPlaybackState) => void): () => void {
    this.listeners.add(callback);
    callback(this.getState());
    return () => {
      this.listeners.delete(callback);
    };
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.detachListeners();
    this.listeners.clear();
    this.video = null;
  }

  private detachListeners(): void {
    if (!this.video) {
      return;
    }
    for (const ev of TRACK_EVENTS) {
      this.video.removeEventListener(ev, this.onMediaEvent);
    }
  }

  private notify(): void {
    if (this.disposed || this.listeners.size === 0) {
      return;
    }
    const state = this.getState();
    for (const cb of this.listeners) {
      cb(state);
    }
  }
}

export interface ResumableVideoMatch {
  video: HTMLVideoElement;
  pausedByPolicy: boolean;
}

/**
 * Waits up to `timeoutMs` for a playable `<video>` on a newly navigated page.
 * - Retries `video.play()` when media readiness (`loadedmetadata`/`loadeddata`/`canplay`)
 *   or `src` updates instead of giving up after a single early `AbortError`.
 * - If Chromium's autoplay policy or the site's player keeps a mounted playable video
 *   paused past `pausedFallbackDelayMs` (default 1.6s), still resolves with
 *   `pausedByPolicy: true` so the spatial overlay can open, focus the browser, and unlock
 *   playback + WebXR in a single click instead of timing out on an empty void.
 */
export function waitForResumableVideoElement(
  timeoutMs: number,
  options?: {
    pausedFallbackDelayMs?: number;
    pollIntervalMs?: number;
    selectVideo?: () => { video: HTMLVideoElement | null; activelyPlaying: boolean };
  },
): Promise<ResumableVideoMatch | null> {
  const pausedFallbackDelayMs = options?.pausedFallbackDelayMs ?? 1600;
  const pollIntervalMs = options?.pollIntervalMs ?? 250;
  const pickVideo = options?.selectVideo ?? selectBestResumableVideo;

  return new Promise((resolve) => {
    let settled = false;
    let observer: MutationObserver | null = null;
    let pollTimer: ReturnType<typeof setInterval> | null = null;
    let timeoutTimer: ReturnType<typeof setTimeout> | null = null;
    const playState = new WeakMap<
      HTMLVideoElement,
      {
        attempts: number;
        lastAttemptMs: number;
        lastSrc: string;
        firstPlayableMs: number;
        blockedByPolicy: boolean;
      }
    >();
    const listenedVideos = new Set<HTMLVideoElement>();

    const cleanupVideoListeners = () => {
      for (const v of listenedVideos) {
        v.removeEventListener('playing', check);
        v.removeEventListener('loadedmetadata', check);
        v.removeEventListener('loadeddata', check);
        v.removeEventListener('canplay', check);
      }
      listenedVideos.clear();
    };

    const finish = (match: ResumableVideoMatch | null) => {
      if (settled) {
        return;
      }
      settled = true;
      cleanupVideoListeners();
      observer?.disconnect();
      if (pollTimer !== null) clearInterval(pollTimer);
      if (timeoutTimer !== null) clearTimeout(timeoutTimer);
      resolve(match);
    };

    const check = () => {
      if (settled) {
        return;
      }
      const { video, activelyPlaying } = pickVideo();
      if (!video) {
        return;
      }
      if (activelyPlaying) {
        finish({ video, pausedByPolicy: false });
        return;
      }
      if (video.ended) {
        return;
      }
      const curSrc = video.currentSrc || video.src || '';
      const hasPlayableMedia = video.readyState >= 1 || Boolean(curSrc);
      if (!hasPlayableMedia) {
        return;
      }

      if (!listenedVideos.has(video)) {
        listenedVideos.add(video);
        video.addEventListener('playing', check);
        video.addEventListener('loadedmetadata', check);
        video.addEventListener('loadeddata', check);
        video.addEventListener('canplay', check);
      }

      const now = performance.now();
      let st = playState.get(video);
      if (!st) {
        st = {
          attempts: 0,
          lastAttemptMs: 0,
          lastSrc: curSrc,
          firstPlayableMs: now,
          blockedByPolicy: false,
        };
        playState.set(video, st);
      }
      if (curSrc && curSrc !== st.lastSrc) {
        st.lastSrc = curSrc;
        st.attempts = 0;
        st.blockedByPolicy = false;
      }

      const canRetryPlay =
        !st.blockedByPolicy && st.attempts < 4 && (st.attempts === 0 || now - st.lastAttemptMs >= 350);
      if (canRetryPlay) {
        st.attempts++;
        st.lastAttemptMs = now;
        try {
          const maybePromise = video.play?.();
          if (maybePromise && typeof maybePromise.then === 'function') {
            void maybePromise
              .then(() => {
                if (!settled && video.isConnected && !video.paused && !video.ended) {
                  finish({ video, pausedByPolicy: false });
                }
              })
              .catch((err: unknown) => {
                const name = err instanceof Error ? err.name : '';
                if (name === 'NotAllowedError') {
                  st.blockedByPolicy = true;
                }
              });
          } else if (!video.paused && !video.ended) {
            finish({ video, pausedByPolicy: false });
            return;
          }
        } catch (err: unknown) {
          const name = err instanceof Error ? err.name : '';
          if (name === 'NotAllowedError') {
            st.blockedByPolicy = true;
          }
        }
      }

      if (isVideoActivelyPlaying(video)) {
        finish({ video, pausedByPolicy: false });
        return;
      }
      // If autoplay policy rejected play() or the page keeps a mounted video paused past the
      // grace window, still resolve so the overlay opens, focuses the tab, and resumes on 1 click.
      if (
        (st.blockedByPolicy && now - st.firstPlayableMs >= Math.min(450, pausedFallbackDelayMs)) ||
        now - st.firstPlayableMs >= pausedFallbackDelayMs
      ) {
        finish({ video, pausedByPolicy: true });
      }
    };

    check();
    if (settled) {
      return;
    }

    if (
      typeof MutationObserver !== 'undefined' &&
      typeof document !== 'undefined' &&
      document.documentElement
    ) {
      observer = new MutationObserver(check);
      observer.observe(document.documentElement, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['src'],
      });
    }
    pollTimer = setInterval(check, pollIntervalMs);
    timeoutTimer = setTimeout(() => finish(null), timeoutMs);
  });
}
