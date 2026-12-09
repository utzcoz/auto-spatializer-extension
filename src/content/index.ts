import { initPerfTracingFromStorage, setPerfTracingEnabled } from '../shared/perf_trace';
import type { XrSessionMode } from '../shared/platform_compat';
import { type PreRequestedXrSession, SpatialRenderer } from '../shared/spatial_renderer';
import { getSettings, onSettingsChanged } from '../shared/storage';
import type { ExtensionSettings } from '../shared/types';
import { AudioFocusManager } from './audio_focus';
import { MediaDetector, type MediaTarget } from './media_detector';
import { computeTopViewportNormalizedRect, SpatialOverlay } from './spatial_overlay';
import { isVideoActivelyPlaying, selectBestResumableVideo } from './video_controller';

let currentSettings: ExtensionSettings;
let activeOverlay: SpatialOverlay | null = null;
let detector: MediaDetector | null = null;
let cachedXrMode: XrSessionMode | null = null;
let pendingGrantedXrSession: PreRequestedXrSession | null = null;
const remoteAudioFocus = new AudioFocusManager();

function closeActiveOverlay(): void {
  if (activeOverlay) {
    activeOverlay.dispose();
    activeOverlay = null;
  }
  detector?.setSuppressed(false);
}

function openMediaSpatializer(
  media: MediaTarget,
  fromUserGesture = true,
  initialHint?: string,
  extra?: {
    autoEnterXr?: boolean;
    resumeFromNavigation?: boolean;
    preRequestedXrSession?: PreRequestedXrSession | null;
  },
): void {
  if (!currentSettings.enabled) {
    return;
  }
  closeActiveOverlay();
  detector?.setSuppressed(true);
  // Mount canvas and create the xrCompatible WebGL2 context synchronously first, then call
  // navigator.xr.requestSession synchronously inside the exact same click event stack.
  activeOverlay = new SpatialOverlay(
    media,
    currentSettings,
    {
      onClose: () => {
        activeOverlay = null;
        detector?.setSuppressed(false);
      },
    },
    {
      autoEnterXr: extra?.autoEnterXr ?? fromUserGesture,
      resumeFromNavigation: extra?.resumeFromNavigation ?? false,
      preferredXrMode: cachedXrMode,
      preRequestedXrSession: extra?.preRequestedXrSession ?? null,
      initialHint,
    },
  );
}

/**
 * Waits up to `timeoutMs` for a video on the newly navigated page that is actively playing
 * (or has a playable media source that begins playing when resumed). Avoids opening an empty
 * spatial overlay on static non-playing pages (e.g. season overview/index pages).
 */
function waitForResumableVideo(timeoutMs: number): Promise<HTMLVideoElement | null> {
  return new Promise((resolve) => {
    let settled = false;
    let observer: MutationObserver | null = null;
    let pollTimer: number | null = null;
    let timeoutTimer: number | null = null;
    const playAttempted = new WeakSet<HTMLVideoElement>();
    const playFailed = new WeakSet<HTMLVideoElement>();

    const finish = (video: HTMLVideoElement | null) => {
      if (settled) {
        return;
      }
      settled = true;
      observer?.disconnect();
      if (pollTimer !== null) clearInterval(pollTimer);
      if (timeoutTimer !== null) clearTimeout(timeoutTimer);
      resolve(video);
    };

    const check = () => {
      if (settled) {
        return;
      }
      const { video, activelyPlaying } = selectBestResumableVideo();
      if (!video) {
        return;
      }
      if (activelyPlaying) {
        finish(video);
        return;
      }
      if (video.ended) {
        return;
      }
      if (!playAttempted.has(video) && (video.readyState >= 1 || Boolean(video.currentSrc || video.src))) {
        playAttempted.add(video);
        const onPlaying = () => {
          video.removeEventListener('playing', onPlaying);
          if (!settled && video.isConnected && !video.paused && !video.ended) {
            finish(video);
          }
        };
        video.addEventListener('playing', onPlaying, { once: true });
        try {
          const maybePromise = video.play?.();
          if (maybePromise && typeof maybePromise.then === 'function') {
            void maybePromise
              .then(() => {
                if (!settled && video.isConnected && !video.paused && !video.ended) {
                  finish(video);
                }
              })
              .catch(() => {
                playFailed.add(video);
              });
          } else if (!video.paused && !video.ended) {
            finish(video);
          }
        } catch {
          playFailed.add(video);
        }
      } else if (playFailed.has(video) && isVideoActivelyPlaying(video)) {
        finish(video);
      }
    };

    check();
    if (settled) {
      return;
    }

    if (typeof MutationObserver !== 'undefined' && document.documentElement) {
      observer = new MutationObserver(check);
      observer.observe(document.documentElement, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['src'],
      });
    }
    pollTimer = window.setInterval(check, 250);
    timeoutTimer = window.setTimeout(() => finish(null), timeoutMs);
  });
}

async function syncCapturedTabMedia(): Promise<void> {
  const video = await waitForResumableVideo(15_000);
  if (!video) {
    return;
  }
  const cropRect = computeTopViewportNormalizedRect(video);
  await chrome.runtime
    .sendMessage({
      type: 'UPDATE_CAPTURE_MEDIA',
      cropRect,
      title: document.title || undefined,
    })
    .catch(() => {});
}

async function init(): Promise<void> {
  initPerfTracingFromStorage();
  currentSettings = await getSettings();
  setPerfTracingEnabled(currentSettings.perfettoTracing);

  detector = new MediaDetector((media) => openMediaSpatializer(media, true));
  detector.setEnabled(currentSettings.enabled);
  detector.start();

  const probeXr = () => {
    void SpatialRenderer.detectBestXrMode()
      .then((mode) => {
        if (mode) {
          cachedXrMode = mode;
        }
      })
      .catch(() => {});
  };
  probeXr();
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && !cachedXrMode) {
      probeXr();
    }
  });

  // W3C WebXR Navigation (`sessiongranted`): if the browser grants a seamless cross-page XR
  // session on navigation, synchronously request it inside the event and hand it to the overlay.
  const xrNav = (navigator as Navigator & { xr?: EventTarget }).xr;
  xrNav?.addEventListener?.('sessiongranted', () => {
    if (!currentSettings.enabled) {
      return;
    }
    const mode = cachedXrMode ?? 'immersive-vr';
    const preReq = SpatialRenderer.preRequestXrSession(mode);
    if (!preReq) {
      return;
    }
    if (activeOverlay) {
      activeOverlay.acceptGrantedXrSession(preReq);
      return;
    }
    const { video } = selectBestResumableVideo();
    if (video) {
      openMediaSpatializer({ kind: 'video', element: video }, false, undefined, {
        autoEnterXr: true,
        resumeFromNavigation: true,
        preRequestedXrSession: preReq,
      });
    } else {
      pendingGrantedXrSession = preReq;
    }
  });

  if (currentSettings.enabled) {
    void (async () => {
      try {
        // Non-destructive peek first so both top-frame and iframe video players can race safely;
        // only the frame that actually finds a playing/resumable video consumes the token.
        const peekRes = (await chrome.runtime.sendMessage({
          type: 'PEEK_PENDING_VIDEO_RESUME',
        })) as { resume?: boolean; wasInXr?: boolean } | undefined;
        if (!peekRes?.resume || !currentSettings.enabled || activeOverlay) {
          return;
        }
        const video = await waitForResumableVideo(20_000);
        if (!video || !currentSettings.enabled || activeOverlay) {
          return;
        }
        const resumeRes = (await chrome.runtime.sendMessage({
          type: 'CONSUME_PENDING_VIDEO_RESUME',
        })) as { resume?: boolean; wasInXr?: boolean } | undefined;
        if (!resumeRes?.resume || !currentSettings.enabled || activeOverlay) {
          return;
        }
        const granted = pendingGrantedXrSession;
        pendingGrantedXrSession = null;
        void video.play()?.catch?.(() => {});
        openMediaSpatializer(
          { kind: 'video', element: video },
          false,
          resumeRes.wasInXr
            ? 'Next page playing — resuming VR (or click anywhere to continue VR)'
            : undefined,
          {
            autoEnterXr: Boolean(resumeRes.wasInXr),
            resumeFromNavigation: true,
            preRequestedXrSession: granted,
          },
        );
      } catch {
        // Ignore resume errors during extension reload/navigation races.
      }
    })();
  }

  chrome.runtime.onMessage.addListener((message) => {
    if (!message || typeof message !== 'object') {
      return;
    }
    const msg = message as {
      type?: string;
      activeSessionId?: string;
      active?: boolean;
    };
    if (msg.type === 'CLOSE_SPATIAL_OVERLAY') {
      closeActiveOverlay();
      return;
    }
    if (msg.type === 'SYNC_CAPTURED_TAB_MEDIA') {
      void syncCapturedTabMedia();
      return;
    }
    if (msg.type === 'SYNC_FRAME_AUDIO_FOCUS') {
      if (msg.active) {
        if (activeOverlay?.id === msg.activeSessionId) {
          return;
        }
        closeActiveOverlay();
        remoteAudioFocus.acquire(null);
      } else if (!activeOverlay) {
        remoteAudioFocus.release();
      }
    }
  });

  onSettingsChanged((next) => {
    currentSettings = next;
    setPerfTracingEnabled(next.perfettoTracing);
    detector?.setEnabled(next.enabled);

    if (!next.enabled) {
      closeActiveOverlay();
    }
  });
}

void init();
