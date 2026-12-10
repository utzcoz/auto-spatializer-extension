import { initPerfTracingFromStorage, setPerfTracingEnabled } from '../shared/perf_trace';
import type { XrSessionMode } from '../shared/platform_compat';
import { type PreRequestedXrSession, SpatialRenderer } from '../shared/spatial_renderer';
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
let pendingGrantedXrSession: PreRequestedXrSession | null = null;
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
  const pushState = () => {
    const activeVid = capturedVideoController?.getVideo() ?? vid;
    if (!activeVid.isConnected) {
      const replacement = selectBestResumableVideo().video;
      if (replacement) {
        capturedVideoController?.setVideo(replacement);
        void replacement.play()?.catch?.(() => {});
      }
    }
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
  const cropRect = computeTopViewportNormalizedRect(vid);
  await chrome.runtime
    .sendMessage({
      type: 'UPDATE_CAPTURE_MEDIA',
      cropRect,
      title: document.title || undefined,
    })
    .catch(() => {});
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
        // If Chromium was left unfocused/hidden behind the XR runtime after previous page unload,
        // bring the tab forward first so sites that auto-pause background tabs begin playing!
        if (peekRes.wasInXr && (document.visibilityState !== 'visible' || !document.hasFocus())) {
          void chrome.runtime.sendMessage({ type: 'FOCUS_TAB_FOR_XR_RESUME' }).catch(() => {});
        }
        const match = await waitForResumableVideoElement(20_000);
        if (!match || !currentSettings.enabled || activeOverlay) {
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
        void match.video.play()?.catch?.(() => {});
        const hint = resumeRes.wasInXr
          ? match.pausedByPolicy
            ? 'New page paused — click anywhere to play & resume VR'
            : 'Next page playing — resuming VR (or click anywhere to continue VR)'
          : match.pausedByPolicy
            ? 'New page paused — click Play to continue'
            : undefined;
        openMediaSpatializer({ kind: 'video', element: match.video }, false, hint, {
          autoEnterXr: Boolean(resumeRes.wasInXr),
          resumeFromNavigation: true,
          preRequestedXrSession: granted,
        });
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
