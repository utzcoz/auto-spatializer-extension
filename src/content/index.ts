import { initPerfTracingFromStorage, setPerfTracingEnabled } from '../shared/perf_trace';
import type { XrSessionMode } from '../shared/platform_compat';
import { SpatialRenderer } from '../shared/spatial_renderer';
import { getSettings, onSettingsChanged } from '../shared/storage';
import type { ExtensionSettings } from '../shared/types';
import { AudioFocusManager } from './audio_focus';
import { MediaDetector, type MediaTarget } from './media_detector';
import { SpatialOverlay } from './spatial_overlay';
import { findEligiblePageVideos } from './video_controller';

const isTopFrame = window === window.top;

let currentSettings: ExtensionSettings;
let activeOverlay: SpatialOverlay | null = null;
let detector: MediaDetector | null = null;
let cachedXrMode: XrSessionMode | null = null;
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
      autoEnterXr: fromUserGesture,
      preferredXrMode: cachedXrMode,
      initialHint,
    },
  );
}

function waitForPrimaryVideo(timeoutMs: number): Promise<HTMLVideoElement | null> {
  const existing = findEligiblePageVideos()[0] ?? null;
  if (existing) {
    return Promise.resolve(existing);
  }
  return new Promise((resolve) => {
    let settled = false;
    let observer: MutationObserver | null = null;
    let pollTimer: number | null = null;
    let timeoutTimer: number | null = null;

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
      const candidate = findEligiblePageVideos()[0] ?? null;
      if (candidate) {
        finish(candidate);
      }
    };

    if (typeof MutationObserver !== 'undefined' && document.documentElement) {
      observer = new MutationObserver(check);
      observer.observe(document.documentElement, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['src'],
      });
    }
    pollTimer = window.setInterval(check, 200);
    timeoutTimer = window.setTimeout(() => finish(null), timeoutMs);
  });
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

  if (isTopFrame && currentSettings.enabled) {
    void (async () => {
      try {
        const resumeRes = (await chrome.runtime.sendMessage({
          type: 'CONSUME_PENDING_VIDEO_RESUME',
        })) as { resume?: boolean; wasInXr?: boolean } | undefined;
        if (!resumeRes?.resume || !currentSettings.enabled || activeOverlay) {
          return;
        }
        const video = await waitForPrimaryVideo(6000);
        if (!video || !currentSettings.enabled || activeOverlay) {
          return;
        }
        void video.play()?.catch?.(() => {});
        openMediaSpatializer(
          { kind: 'video', element: video },
          false,
          resumeRes.wasInXr
            ? 'Auto-resumed next video — click Enter WebXR to continue VR'
            : undefined,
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
