import { getSettings, onSettingsChanged } from '../shared/storage';
import type { ExtensionSettings, PageSpatializeStatus } from '../shared/types';
import { MediaDetector, type MediaTarget } from './media_detector';
import { PageToggleButton } from './page_toggle';
import { SpatialOverlay } from './spatial_overlay';

const isTopFrame = window === window.top;

let currentSettings: ExtensionSettings;
let activeOverlay: SpatialOverlay | null = null;
let detector: MediaDetector | null = null;
let pageToggle: PageToggleButton | null = null;
let pageCapturePending = false;
let autoTriggered = false;

function closeActiveOverlay(): void {
  pageCapturePending = false;
  if (activeOverlay) {
    activeOverlay.dispose();
    activeOverlay = null;
  }
  detector?.setSuppressed(false);
  pageToggle?.setStatus('off');
}

function openMediaSpatializer(media: MediaTarget): void {
  if (!currentSettings.enabled) {
    return;
  }
  closeActiveOverlay();
  detector?.setSuppressed(true);
  pageToggle?.setStatus('loading');
  activeOverlay = new SpatialOverlay(media, currentSettings, {
    onStatusChange: (status: PageSpatializeStatus, detail?: string) => {
      pageToggle?.setStatus(status, detail);
    },
    onCaptureHide: (hidden: boolean) => {
      pageToggle?.setTemporaryHidden(hidden);
    },
    onClose: () => {
      activeOverlay = null;
      detector?.setSuppressed(false);
      pageToggle?.setStatus('off');
    },
  });
}

function waitTwoFrames(): Promise<void> {
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
  });
}

async function openPageSpatializer(): Promise<void> {
  if (!currentSettings.enabled || pageCapturePending || activeOverlay) {
    return;
  }
  pageCapturePending = true;
  pageToggle?.setStatus('loading');
  detector?.setSuppressed(true);
  pageToggle?.setTemporaryHidden(true);

  try {
    await waitTwoFrames();
    const res = (await chrome.runtime.sendMessage({
      type: 'CAPTURE_VISIBLE_TAB',
    })) as { dataUrl?: string; error?: string };

    if (!pageCapturePending || !currentSettings.enabled || !res?.dataUrl) {
      pageToggle?.setTemporaryHidden(false);
      pageToggle?.setStatus('off');
      detector?.setSuppressed(false);
      return;
    }

    pageToggle?.setTemporaryHidden(false);
    activeOverlay = new SpatialOverlay(
      { kind: 'page', initialSnapshotDataUrl: res.dataUrl },
      currentSettings,
      {
        onStatusChange: (status: PageSpatializeStatus, detail?: string) => {
          pageToggle?.setStatus(status, detail);
        },
        onCaptureHide: (hidden: boolean) => {
          pageToggle?.setTemporaryHidden(hidden);
        },
        onClose: () => {
          activeOverlay = null;
          detector?.setSuppressed(false);
          pageToggle?.setStatus('off');
        },
      },
    );
  } catch {
    pageToggle?.setTemporaryHidden(false);
    pageToggle?.setStatus('off');
    detector?.setSuppressed(false);
  } finally {
    pageCapturePending = false;
  }
}

function scheduleAutoSpatializePage(): void {
  if (autoTriggered || !currentSettings.enabled || !currentSettings.autoSpatializePage) {
    return;
  }
  const trigger = () => {
    if (
      autoTriggered ||
      !currentSettings.enabled ||
      !currentSettings.autoSpatializePage ||
      activeOverlay ||
      pageCapturePending
    ) {
      return;
    }
    autoTriggered = true;
    window.setTimeout(() => {
      void openPageSpatializer();
    }, 350);
  };

  if (document.visibilityState === 'visible') {
    if (document.readyState === 'complete') {
      trigger();
    } else {
      window.addEventListener('load', trigger, { once: true });
    }
  } else {
    const onVis = () => {
      if (document.visibilityState === 'visible') {
        document.removeEventListener('visibilitychange', onVis);
        trigger();
      }
    };
    document.addEventListener('visibilitychange', onVis);
  }
}

async function init(): Promise<void> {
  currentSettings = await getSettings();

  detector = new MediaDetector((media) => openMediaSpatializer(media));
  detector.setEnabled(currentSettings.enabled);
  detector.start();

  if (isTopFrame) {
    pageToggle = new PageToggleButton(() => {
      if (activeOverlay || pageCapturePending) {
        closeActiveOverlay();
      } else {
        void openPageSpatializer();
      }
    });
    pageToggle.setEnabled(currentSettings.enabled);
    pageToggle.setStatus('off');
    pageToggle.mount();

    if (currentSettings.enabled && currentSettings.autoSpatializePage) {
      scheduleAutoSpatializePage();
    }
  }

  onSettingsChanged((next) => {
    const prevAuto = currentSettings.autoSpatializePage;
    currentSettings = next;
    detector?.setEnabled(next.enabled);
    pageToggle?.setEnabled(next.enabled);

    if (!next.enabled) {
      closeActiveOverlay();
      return;
    }

    if (
      isTopFrame &&
      next.autoSpatializePage &&
      !prevAuto &&
      !activeOverlay &&
      !pageCapturePending &&
      document.visibilityState === 'visible'
    ) {
      void openPageSpatializer();
    }
  });
}

void init();
