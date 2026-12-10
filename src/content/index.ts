import { initPerfTracingFromStorage, setPerfTracingEnabled } from '../shared/perf_trace';
import type { XrSessionMode } from '../shared/platform_compat';
import { SpatialRenderer } from '../shared/spatial_renderer';
import { getSettings, onSettingsChanged } from '../shared/storage';
import type { ExtensionSettings } from '../shared/types';
import { AudioFocusManager } from './audio_focus';
import { MediaDetector, type MediaTarget } from './media_detector';
import { computeTopViewportNormalizedRect, SpatialOverlay } from './spatial_overlay';
import {
  selectBestResumableVideo,
  VideoPlaybackController,
  waitForResumableVideoElement,
} from './video_controller';

let currentSettings: ExtensionSettings;
let activeOverlay: SpatialOverlay | null = null;
let detector: MediaDetector | null = null;
let cachedXrMode: XrSessionMode | null = null;
let capturedMediaSyncTimer: number | null = null;
let capturedVideoController: VideoPlaybackController | null = null;
const remoteAudioFocus = new AudioFocusManager();

function closeActiveOverlay(): void {
  if (activeOverlay) {
    activeOverlay.dispose();
    activeOverlay = null;
  }
  detector?.setSuppressed(false);
}

function openMediaSpatializer(media: MediaTarget, fromUserGesture = true, initialHint?: string): void {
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

function stopCapturedMediaSync(): void {
  if (capturedMediaSyncTimer !== null) {
    clearInterval(capturedMediaSyncTimer);
    capturedMediaSyncTimer = null;
  }
  capturedVideoController?.dispose();
  capturedVideoController = null;
}

async function syncCapturedTabMedia(): Promise<void> {
  const match = await waitForResumableVideoElement(15_000);
  if (!match) {
    return;
  }
  const vid = match.video;
  if (vid.paused && !vid.ended) {
    void vid.play()?.catch?.(() => {});
  }
  stopCapturedMediaSync();
  capturedVideoController = new VideoPlaybackController(vid, {
    onSwitchVideo: (nextVid) => {
      capturedVideoController?.setVideo(nextVid);
      void nextVid.play()?.catch?.(() => {});
    },
  });
  let lastCropKey = '';
  const sendCropUpdate = (targetVid: HTMLVideoElement, force = false) => {
    const cropRect = computeTopViewportNormalizedRect(targetVid);
    const key = cropRect
      ? [cropRect.x, cropRect.y, cropRect.width, cropRect.height].map((n) => n.toFixed(2)).join(':')
      : 'null';
    if (!force && key === lastCropKey) {
      return;
    }
    lastCropKey = key;
    void chrome.runtime
      .sendMessage({
        type: 'UPDATE_CAPTURE_MEDIA',
        cropRect,
        title: document.title || undefined,
      })
      .catch(() => {});
  };
  const pushState = () => {
    let activeVid = capturedVideoController?.getVideo() ?? vid;
    if (!activeVid.isConnected || activeVid.ended) {
      const replacement = selectBestResumableVideo().video;
      if (replacement && replacement !== activeVid) {
        activeVid = replacement;
        capturedVideoController?.setVideo(replacement);
        void replacement.play()?.catch?.(() => {});
        sendCropUpdate(replacement, true);
      }
    }
    sendCropUpdate(activeVid, false);
    const st = capturedVideoController?.getState();
    if (!st) return;
    void chrome.runtime
      .sendMessage({
        type: 'CAPTURE_VIDEO_STATE',
        state: {
          hasVideo: st.hasVideo,
          paused: st.paused,
          currentTime: st.currentTime,
          duration: st.duration,
          canSeek: st.canSeek,
        },
      })
      .catch(() => {});
  };
  sendCropUpdate(vid, true);
  pushState();
  capturedMediaSyncTimer = window.setInterval(pushState, 500);
}

function handleCapturedVideoAction(action: { type: string; deltaSeconds?: number; fraction?: number }): void {
  if (!capturedVideoController) {
    const { video } = selectBestResumableVideo();
    if (video) {
      capturedVideoController = new VideoPlaybackController(video);
    }
  }
  if (!capturedVideoController) {
    return;
  }
  switch (action.type) {
    case 'play-pause':
      capturedVideoController.togglePlayPause();
      break;
    case 'prev':
      capturedVideoController.previousTrack();
      break;
    case 'next':
      capturedVideoController.nextTrack();
      break;
    case 'seek-delta':
      capturedVideoController.seekBySeconds(action.deltaSeconds ?? 0);
      break;
    case 'seek-fraction':
      capturedVideoController.seekToFraction(action.fraction ?? 0);
      break;
  }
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

  if (currentSettings.enabled) {
    void (async () => {
      try {
        const capRes = (await chrome.runtime.sendMessage({
          type: 'CHECK_CAPTURED_TAB_MEDIA',
        })) as { captured?: boolean } | undefined;
        if (capRes?.captured) {
          void syncCapturedTabMedia();
          return;
        }
        // When a previous page automatically exited WebXR on page navigation, restore Chromium
        // window focus cleanly on the new page without auto-opening a broken spatial overlay.
        if (window === window.top) {
          const resumeRes = (await chrome.runtime.sendMessage({
            type: 'CONSUME_PENDING_VIDEO_RESUME',
          })) as { resume?: boolean; wasInXr?: boolean } | undefined;
          if (resumeRes?.resume && resumeRes.wasInXr) {
            void chrome.runtime.sendMessage({ type: 'FOCUS_TAB_FOR_XR_RESUME' }).catch(() => {});
            window.setTimeout(() => {
              if (!document.hasFocus()) {
                void chrome.runtime.sendMessage({ type: 'FOCUS_TAB_FOR_XR_RESUME' }).catch(() => {});
              }
            }, 250);
          }
        }
      } catch {
        // Ignore messaging errors during extension reload/navigation races.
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
      action?: { type: string; deltaSeconds?: number; fraction?: number };
    };
    if (msg.type === 'CLOSE_SPATIAL_OVERLAY') {
      closeActiveOverlay();
      return;
    }
    if (msg.type === 'SYNC_CAPTURED_TAB_MEDIA') {
      void syncCapturedTabMedia();
      return;
    }
    if (msg.type === 'CAPTURE_VIDEO_ACTION' && msg.action) {
      handleCapturedVideoAction(msg.action);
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
