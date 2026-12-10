import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  findEligiblePageVideos,
  findPlayerNavButton,
  formatMediaTime,
  isVideoActivelyPlaying,
  resolveVideoNavigation,
  selectBestResumableVideo,
  VideoPlaybackController,
  waitForResumableVideoElement,
} from '../src/content/video_controller';

describe('formatMediaTime', () => {
  it('formats invalid, seconds, minutes, and hours cleanly', () => {
    expect(formatMediaTime(-5)).toBe('0:00');
    expect(formatMediaTime(Number.NaN)).toBe('0:00');
    expect(formatMediaTime(9)).toBe('0:09');
    expect(formatMediaTime(125)).toBe('2:05');
    expect(formatMediaTime(3661)).toBe('1:01:01');
  });
});

describe('VideoPlaybackController and cross-page navigation resolution', () => {
  const originalDocument = globalThis.document;
  const originalWindow = globalThis.window;
  const originalHTMLElement = globalThis.HTMLElement;

  afterEach(() => {
    Object.defineProperty(globalThis, 'document', {
      configurable: true,
      writable: true,
      value: originalDocument,
    });
    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      writable: true,
      value: originalWindow,
    });
    Object.defineProperty(globalThis, 'HTMLElement', {
      configurable: true,
      writable: true,
      value: originalHTMLElement,
    });
  });

  function createFakeVideo(
    initial: {
      paused?: boolean;
      currentTime?: number;
      duration?: number;
      src?: string;
      isConnected?: boolean;
    } = {},
  ) {
    const listeners = new Map<string, Set<() => void>>();
    const video = {
      tagName: 'VIDEO',
      isConnected: initial.isConnected ?? true,
      paused: initial.paused ?? true,
      ended: false,
      currentTime: initial.currentTime ?? 0,
      duration: initial.duration ?? 120,
      readyState: 4,
      videoWidth: 640,
      src: initial.src ?? 'https://example.com/v.mp4',
      currentSrc: initial.src ?? 'https://example.com/v.mp4',
      srcObject: null,
      seekable: { length: 1, start: () => 0, end: () => initial.duration ?? 120 },
      parentElement: null as Element | null,
      play: vi.fn(async () => {
        video.paused = false;
        listeners.get('play')?.forEach((fn) => {
          fn();
        });
      }),
      pause: vi.fn(() => {
        video.paused = true;
        listeners.get('pause')?.forEach((fn) => {
          fn();
        });
      }),
      addEventListener: vi.fn((ev: string, fn: () => void) => {
        if (!listeners.has(ev)) listeners.set(ev, new Set());
        listeners.get(ev)!.add(fn);
      }),
      removeEventListener: vi.fn((ev: string, fn: () => void) => {
        listeners.get(ev)?.delete(fn);
      }),
      querySelector: () => null,
      hasAttribute: () => false,
      closest: () => null,
    };
    return video as unknown as HTMLVideoElement & typeof video;
  }

  class FakeDomNode {
    public tagName = 'DIV';
    public disabled = false;
    public hidden = false;
    public className = '';
    public textContent = '';
    public children: FakeDomNode[] = [];
    public parentElement: FakeDomNode | null = null;
    public nextElementSibling: FakeDomNode | null = null;
    public previousElementSibling: FakeDomNode | null = null;
    private attrs = new Map<string, string>();
    private selectorMap = new Map<string, FakeDomNode[]>();
    public click = vi.fn();

    constructor(tagName = 'DIV') {
      this.tagName = tagName;
    }
    hasAttribute(k: string): boolean {
      return this.attrs.has(k);
    }
    getAttribute(k: string): string | null {
      return this.attrs.get(k) ?? null;
    }
    setAttribute(k: string, v: string): void {
      this.attrs.set(k, v);
    }
    closest(): FakeDomNode | null {
      return null;
    }
    contains(): boolean {
      return false;
    }
    setMatches(selector: string, nodes: FakeDomNode[]): void {
      this.selectorMap.set(selector, nodes);
    }
    querySelector(selector: string): FakeDomNode | null {
      return this.selectorMap.get(selector)?.[0] ?? null;
    }
    querySelectorAll(selector: string): FakeDomNode[] {
      return this.selectorMap.get(selector) ?? [];
    }
  }

  function installFakeDom(options: { url?: string; referrer?: string; historyLength?: number } = {}) {
    Object.defineProperty(globalThis, 'HTMLElement', {
      configurable: true,
      writable: true,
      value: FakeDomNode,
    });
    const fakeBody = new FakeDomNode('BODY');
    const doc = new FakeDomNode('DOCUMENT') as FakeDomNode & {
      body: FakeDomNode;
      documentElement: FakeDomNode;
      baseURI: string;
      referrer: string;
    };
    doc.body = fakeBody;
    doc.documentElement = fakeBody;
    doc.baseURI = options.url ?? 'https://example.com/watch?v=1';
    doc.referrer = options.referrer ?? '';

    const assign = vi.fn();
    const back = vi.fn();
    Object.defineProperty(globalThis, 'document', {
      configurable: true,
      writable: true,
      value: doc,
    });
    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      writable: true,
      value: {
        location: { href: doc.baseURI, origin: 'https://example.com', assign },
        history: { length: options.historyLength ?? 1, back },
      },
    });
    return { fakeBody, doc, assign, back };
  }

  it('toggles play/pause, seeks by fraction/delta, and falls back to seek without page navigation', () => {
    installFakeDom();
    const video = createFakeVideo({ paused: true, currentTime: 30, duration: 120 });
    const controller = new VideoPlaybackController(video);
    const states: boolean[] = [];
    const unsub = controller.subscribe((st) => states.push(st.paused));

    expect(controller.hasVideo).toBe(true);
    expect(controller.getState().currentTime).toBe(30);
    expect(controller.getState().canSeek).toBe(true);

    controller.togglePlayPause();
    expect(video.play).toHaveBeenCalledTimes(1);
    expect(controller.getState().paused).toBe(false);

    controller.togglePlayPause();
    expect(video.pause).toHaveBeenCalledTimes(1);
    expect(controller.getState().paused).toBe(true);

    controller.seekToFraction(0.5);
    expect(video.currentTime).toBe(60);

    controller.seekBySeconds(10);
    expect(video.currentTime).toBe(70);
    controller.seekBySeconds(999);
    expect(video.currentTime).toBe(120);

    video.currentTime = 45;
    controller.previousTrack();
    expect(video.currentTime).toBe(0);

    video.currentTime = 2;
    controller.nextTrack();
    expect(video.currentTime).toBe(17);

    expect(states.length).toBeGreaterThan(2);
    unsub();
    controller.dispose();
  });

  it('finds and clicks global/player selectors (YouTube, Shorts, Bilibili) with pre-nav hooks', () => {
    const { doc, fakeBody } = installFakeDom();
    const nextBtn = new FakeDomNode('BUTTON');
    nextBtn.className = 'ytp-next-button';
    const prevBtn = new FakeDomNode('BUTTON');
    prevBtn.setAttribute('aria-label', 'Previous Episode');

    const playerRoot = new FakeDomNode('DIV');
    playerRoot.parentElement = fakeBody;
    playerRoot.setMatches('.ytp-next-button', [nextBtn]);
    playerRoot.setMatches('button, a, [role="button"]', [prevBtn]);

    // Global YouTube Shorts down-arrow button fallback
    const shortsNext = new FakeDomNode('BUTTON');
    doc.setMatches('#navigation-button-down button', [shortsNext]);

    const video = createFakeVideo({ currentTime: 50, duration: 200 });
    (video as unknown as { parentElement: FakeDomNode }).parentElement = playerRoot;

    expect(findPlayerNavButton(video, 'next')).toBe(nextBtn);
    expect(findPlayerNavButton(video, 'prev')).toBe(prevBtn);

    const beforeNav = vi.fn();
    const afterNav = vi.fn();
    const controller = new VideoPlaybackController(video, {
      onBeforePageNavigation: beforeNav,
      onAfterNavTrigger: afterNav,
    });
    controller.nextTrack();
    controller.previousTrack();
    expect(beforeNav).toHaveBeenCalledTimes(2);
    expect(afterNav).toHaveBeenNthCalledWith(1, 'next');
    expect(afterNav).toHaveBeenNthCalledWith(2, 'prev');
    expect(nextBtn.click).toHaveBeenCalledTimes(1);
    expect(prevBtn.click).toHaveBeenCalledTimes(1);

    // Without ancestor player buttons, global Shorts selector resolves cleanly
    (video as unknown as { parentElement: FakeDomNode }).parentElement = fakeBody;
    expect(resolveVideoNavigation(video, 'next')).toEqual({
      kind: 'click-element',
      element: shortsNext,
      mayNavigatePage: true,
    });
    controller.dispose();
  });

  it('resolves active playlist/episode siblings across list containers', () => {
    const { doc, fakeBody } = installFakeDom();
    const prevLink = new FakeDomNode('A');
    prevLink.setAttribute('href', '/watch?v=1');
    const prevItem = new FakeDomNode('LI');
    prevItem.setMatches('a, button, [role="button"]', [prevLink]);

    const curItem = new FakeDomNode('LI');
    curItem.className = 'active';

    const nextLink = new FakeDomNode('A');
    nextLink.setAttribute('href', '/watch?v=3');
    const nextItem = new FakeDomNode('LI');
    nextItem.setMatches('a, button, [role="button"]', [nextLink]);

    prevItem.nextElementSibling = curItem;
    curItem.previousElementSibling = prevItem;
    curItem.nextElementSibling = nextItem;
    nextItem.previousElementSibling = curItem;

    const playlist = new FakeDomNode('DIV');
    playlist.className = 'playlist-panel';
    playlist.setMatches(
      '.active, .on, .cur, .selected, [selected], ' +
        '[aria-current="true"], [aria-current="page"], [aria-selected="true"]',
      [curItem],
    );
    doc.setMatches('[class*="playlist" i]', [playlist]);

    const video = createFakeVideo();
    (video as unknown as { parentElement: FakeDomNode }).parentElement = fakeBody;

    expect(resolveVideoNavigation(video, 'next')).toEqual({
      kind: 'click-element',
      element: nextLink,
      mayNavigatePage: true,
    });
    expect(resolveVideoNavigation(video, 'prev')).toEqual({
      kind: 'click-element',
      element: prevLink,
      mayNavigatePage: true,
    });
  });

  it('switches cleanly between multiple eligible videos on the same page', () => {
    const { doc, fakeBody } = installFakeDom();
    const v1 = createFakeVideo({ src: 'https://example.com/1.mp4' });
    const v2 = createFakeVideo({ src: 'https://example.com/2.mp4' });
    (v1 as unknown as { parentElement: FakeDomNode }).parentElement = fakeBody;
    (v2 as unknown as { parentElement: FakeDomNode }).parentElement = fakeBody;
    doc.setMatches('video', [v1 as unknown as FakeDomNode, v2 as unknown as FakeDomNode]);

    expect(findEligiblePageVideos()).toHaveLength(2);
    expect(resolveVideoNavigation(v1, 'next')).toEqual({ kind: 'switch-video', video: v2 });
    expect(resolveVideoNavigation(v2, 'prev')).toEqual({ kind: 'switch-video', video: v1 });

    const onSwitchVideo = vi.fn();
    const controller = new VideoPlaybackController(v1, { onSwitchVideo });
    controller.nextTrack();
    expect(onSwitchVideo).toHaveBeenCalledWith(v2);
    controller.dispose();
  });

  it('resolves cross-page rel links, rejects unsafe schemes, and falls back to same-origin history', () => {
    const { doc, fakeBody, assign, back } = installFakeDom({
      url: 'https://example.com/video-2',
      referrer: 'https://example.com/video-1',
      historyLength: 2,
    });

    const relNextA = new FakeDomNode('A');
    relNextA.setAttribute('href', 'https://example.com/video-3');
    doc.setMatches('a[rel~="next" i]', [relNextA]);

    const unsafeLink = new FakeDomNode('LINK');
    unsafeLink.setAttribute('href', 'javascript:alert(1)');
    doc.setMatches('link[rel~="prev" i]', [unsafeLink]);

    const video = createFakeVideo();
    (video as unknown as { parentElement: FakeDomNode }).parentElement = fakeBody;

    expect(resolveVideoNavigation(video, 'next')).toEqual({
      kind: 'click-element',
      element: relNextA,
      mayNavigatePage: true,
    });
    // Unsafe javascript: <link rel="prev"> is skipped -> falls back to same-origin history.back()
    expect(resolveVideoNavigation(video, 'prev')).toEqual({ kind: 'history-back' });

    const safePrevLink = new FakeDomNode('LINK');
    safePrevLink.setAttribute('href', 'https://example.com/video-1');
    doc.setMatches('link[rel~="prev" i]', [safePrevLink]);
    expect(resolveVideoNavigation(video, 'prev')).toEqual({
      kind: 'navigate-url',
      url: 'https://example.com/video-1',
    });

    const controller = new VideoPlaybackController(video);
    controller.previousTrack();
    expect(assign).toHaveBeenCalledWith('https://example.com/video-1');

    // Verify history.back invocation when only history-back applies
    doc.setMatches('link[rel~="prev" i]', []);
    controller.previousTrack();
    expect(back).toHaveBeenCalledTimes(1);
    controller.dispose();
  });

  it('selects actively playing videos over paused stubs when resuming across page navigations', () => {
    const pausedStub = createFakeVideo({ paused: true, src: 'https://example.com/preview.mp4' });
    (pausedStub as unknown as { videoHeight: number }).videoHeight = 180;
    const playingEpisode = createFakeVideo({ paused: false, src: 'https://example.com/season2-ep1.mp4' });
    (playingEpisode as unknown as { videoHeight: number }).videoHeight = 360;

    expect(isVideoActivelyPlaying(pausedStub)).toBe(false);
    expect(isVideoActivelyPlaying(playingEpisode)).toBe(true);

    const root = {
      querySelectorAll: (sel: string) => (sel === 'video' ? [pausedStub, playingEpisode] : []),
    } as unknown as ParentNode;
    const picked = selectBestResumableVideo(root);
    expect(picked.activelyPlaying).toBe(true);
    expect(picked.video).toBe(playingEpisode);

    // When all videos are paused, returns the largest playable candidate with activelyPlaying=false
    playingEpisode.paused = true;
    const pausedPick = selectBestResumableVideo(root);
    expect(pausedPick.activelyPlaying).toBe(false);
    expect(pausedPick.video).toBe(playingEpisode);

    // Empty page returns null
    const emptyRoot = { querySelectorAll: () => [] } as unknown as ParentNode;
    expect(selectBestResumableVideo(emptyRoot)).toEqual({ video: null, activelyPlaying: false });
  });

  it('retries autoplay on AbortError and resolves paused-by-policy videos cleanly', async () => {
    // 1. Autoplay blocked by Chromium policy (NotAllowedError) -> resolves quickly with pausedByPolicy=true
    const blockedVid = createFakeVideo({ paused: true, src: 'https://example.com/season2-ep1.mp4' });
    blockedVid.play = vi.fn(() => {
      const err = new Error('play() failed because user did not interact');
      err.name = 'NotAllowedError';
      return Promise.reject(err);
    });
    const blockedMatch = await waitForResumableVideoElement(2000, {
      pausedFallbackDelayMs: 60,
      pollIntervalMs: 15,
      selectVideo: () => ({ video: blockedVid, activelyPlaying: !blockedVid.paused }),
    });
    expect(blockedMatch).toEqual({ video: blockedVid, pausedByPolicy: true });

    // 2. First play() fails with transient AbortError while MSE attaches -> retries & resolves playing
    let calls = 0;
    const retryVid = createFakeVideo({ paused: true, src: 'https://example.com/season2-ep2.mp4' });
    retryVid.play = vi.fn(() => {
      calls++;
      if (calls === 1) {
        const err = new Error('The play() request was interrupted');
        err.name = 'AbortError';
        return Promise.reject(err);
      }
      retryVid.paused = false;
      return Promise.resolve();
    });
    const retryMatch = await waitForResumableVideoElement(2000, {
      pausedFallbackDelayMs: 900,
      pollIntervalMs: 25,
      selectVideo: () => ({ video: retryVid, activelyPlaying: !retryVid.paused }),
    });
    expect(retryMatch).toEqual({ video: retryVid, pausedByPolicy: false });
    expect(calls).toBeGreaterThanOrEqual(2);

    // 3. Static page without any video returns null cleanly on timeout
    const none = await waitForResumableVideoElement(50, {
      pausedFallbackDelayMs: 30,
      pollIntervalMs: 15,
      selectVideo: () => ({ video: null, activelyPlaying: false }),
    });
    expect(none).toBeNull();
  });
});
