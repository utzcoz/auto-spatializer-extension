import { base64ToUint8, computeModelDimensions } from '../shared/depth_preprocess';
import { formatModelStatusLabel } from '../shared/model_cache';
import { SpatialRenderer } from '../shared/spatial_renderer';
import { getSettings, saveSettings } from '../shared/storage';
import {
  VIDEO_RESOLUTION_MAX_DIM,
  type CaptureSessionInfo,
  type DepthEstimateResult,
  type ExtensionSettings,
  type ModelStatus,
  type NormalizedRect,
  type PreviewMode,
  type SceneTuning,
} from '../shared/types';

const FULL_RECT: NormalizedRect = { x: 0, y: 0, width: 1, height: 1 };

const statusEl = document.getElementById('status') as HTMLSpanElement;
const toggleCropBtn = document.getElementById('toggle-crop') as HTMLButtonElement;
const enterXrBtn = document.getElementById('enter-xr') as HTMLButtonElement;
const exitBtn = document.getElementById('exit') as HTMLButtonElement;
const canvas = document.getElementById('canvas') as HTMLCanvasElement;
const video = document.getElementById('capture-video') as HTMLVideoElement;

const previewSelect = document.getElementById('preview-mode') as HTMLSelectElement;
const depthInput = document.getElementById('depth') as HTMLInputElement;
const curveInput = document.getElementById('curve') as HTMLInputElement;
const convInput = document.getElementById('conv') as HTMLInputElement;
const distanceInput = document.getElementById('distance') as HTMLInputElement;
const comfortInput = document.getElementById('comfort') as HTMLInputElement;

const captureCanvas = document.createElement('canvas');
const captureCtx = captureCanvas.getContext('2d')!;

let stream: MediaStream | null = null;
let renderer: SpatialRenderer | null = null;
let settings: ExtensionSettings;
let sessionInfo: CaptureSessionInfo | null = null;
let useMediaCrop = true;
let inFlight = false;
let hasDepthResult = false;
let hasTuned = false;
let disposed = false;
let statusPollTimer: number | null = null;
const inferenceSessionId = crypto.randomUUID();

function activeCropRect(): NormalizedRect {
  if (useMediaCrop && sessionInfo?.cropRect) {
    return sessionInfo.cropRect;
  }
  return FULL_RECT;
}

function syncInputs(): void {
  previewSelect.value = settings.previewMode;
  depthInput.value = String(settings.depthScale);
  curveInput.value = String(settings.curvature);
  convInput.value = String(settings.convergence);
  distanceInput.value = String(settings.screenDistance);
  comfortInput.checked = settings.comfortMode;
}

async function exitViewer(): Promise<void> {
  if (disposed) {
    return;
  }
  disposed = true;
  if (statusPollTimer !== null) {
    clearInterval(statusPollTimer);
    statusPollTimer = null;
  }
  if (stream) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
    stream = null;
  }
  renderer?.dispose();
  await chrome.runtime
    .sendMessage({ type: 'RELEASE_SESSION', sessionId: inferenceSessionId })
    .catch(() => {});
  await chrome.runtime
    .sendMessage({
      type: 'CLOSE_VIEWER_AND_RETURN',
      sourceTabId: sessionInfo?.sourceTabId,
    })
    .catch(() => window.close());
}

async function init(): Promise<void> {
  settings = await getSettings();
  syncInputs();

  const params = new URLSearchParams(window.location.search);
  const sessionId = params.get('session');
  if (!sessionId) {
    statusEl.textContent = 'Missing capture session ID';
    return;
  }

  sessionInfo = (await chrome.runtime.sendMessage({
    type: 'GET_CAPTURE_SESSION',
    sessionId,
  })) as CaptureSessionInfo | null;

  if (!sessionInfo) {
    statusEl.textContent = 'Capture session expired; reopen from page button';
    return;
  }

  document.title = `${sessionInfo.title} — Auto Spatializer XR`;
  if (!sessionInfo.cropRect) {
    useMediaCrop = false;
    toggleCropBtn.style.display = 'none';
  }

  try {
    const constraints: MediaStreamConstraints = {
      audio: false,
      video: {
        mandatory: {
          chromeMediaSource: 'tab',
          chromeMediaSourceId: sessionInfo.streamId,
        },
      } as unknown as MediaTrackConstraints,
    };
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    statusEl.textContent = `Tab capture failed: ${err instanceof Error ? err.message : String(err)}`;
    return;
  }

  renderer = new SpatialRenderer({
    canvas,
    previewMode: settings.previewMode,
    depthScale: settings.depthScale,
    curvature: settings.curvature,
    convergence: settings.convergence,
    comfortMode: settings.comfortMode,
    screenDistance: settings.screenDistance,
    cropRect: activeCropRect(),
    onBeforeFrame: () => {
      if (video.readyState >= 2 && video.videoWidth > 0) {
        renderer?.updateColorTexture(video, video.videoWidth, video.videoHeight);
      }
    },
    onXrStateChange: (inXr, msg) => {
      if (inXr) {
        enterXrBtn.textContent = 'Exit WebXR';
      } else {
        void SpatialRenderer.detectBestXrMode().then((mode) => {
          enterXrBtn.textContent = mode === 'immersive-ar' ? 'Enter WebXR (AR)' : 'Enter WebXR';
        });
      }
      if (msg) statusEl.textContent = msg;
    },
    onExitRequested: () => void exitViewer(),
  });

  void SpatialRenderer.detectBestXrMode().then((mode) => {
    if (mode === 'immersive-ar') {
      enterXrBtn.textContent = 'Enter WebXR (AR)';
    }
  });

  exitBtn.addEventListener('click', () => void exitViewer());
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      void exitViewer();
    }
  });
  toggleCropBtn.addEventListener('click', () => {
    useMediaCrop = !useMediaCrop;
    toggleCropBtn.textContent = useMediaCrop ? 'Crop: Media' : 'Crop: Full Tab';
    renderer?.setParams({ cropRect: activeCropRect() });
  });
  enterXrBtn.addEventListener('click', async () => {
    if (!renderer) return;
    if (renderer.isInXr) {
      await renderer.exitXr();
    } else {
      try {
        await renderer.enterXr();
      } catch (err) {
        statusEl.textContent = `WebXR error: ${err instanceof Error ? err.message : String(err)}`;
      }
    }
  });

  const onControlChange = () => {
    const previewMode = previewSelect.value as PreviewMode;
    const depthScale = Number(depthInput.value);
    const curvature = Number(curveInput.value);
    const convergence = Number(convInput.value);
    const screenDistance = Number(distanceInput.value);
    const comfortMode = comfortInput.checked;
    settings = {
      ...settings,
      previewMode,
      depthScale,
      curvature,
      convergence,
      screenDistance,
      comfortMode,
    };
    renderer?.setParams({
      previewMode,
      depthScale,
      curvature,
      convergence,
      screenDistance,
      comfortMode,
    });
    void saveSettings({
      previewMode,
      depthScale,
      curvature,
      convergence,
      screenDistance,
      comfortMode,
    });
  };
  previewSelect.addEventListener('change', onControlChange);
  depthInput.addEventListener('input', onControlChange);
  curveInput.addEventListener('input', onControlChange);
  convInput.addEventListener('input', onControlChange);
  distanceInput.addEventListener('input', onControlChange);
  comfortInput.addEventListener('change', onControlChange);

  const pumpDepth = async () => {
    if (disposed) return;
    if (!inFlight && video.readyState >= 2 && video.videoWidth > 0) {
      inFlight = true;
      try {
        const crop = activeCropRect();
        const sx = Math.round(crop.x * video.videoWidth);
        const sy = Math.round(crop.y * video.videoHeight);
        const sw = Math.max(16, Math.round(crop.width * video.videoWidth));
        const sh = Math.max(16, Math.round(crop.height * video.videoHeight));
        const maxDim = VIDEO_RESOLUTION_MAX_DIM[settings.videoResolution];
        const dims = computeModelDimensions(sw, sh, maxDim);
        captureCanvas.width = dims.width;
        captureCanvas.height = dims.height;
        captureCtx.drawImage(video, sx, sy, sw, sh, 0, 0, dims.width, dims.height);
        const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.85);

        const result = (await chrome.runtime.sendMessage({
          type: 'ESTIMATE_DEPTH',
          payload: {
            requestId: crypto.randomUUID(),
            sessionId: inferenceSessionId,
            imageDataUrl: dataUrl,
            maxDim,
            isVideo: true,
            comfortMode: settings.comfortMode,
          },
        })) as DepthEstimateResult;

        if (result && !result.dropped && !result.error && !disposed) {
          hasDepthResult = true;
          if (statusPollTimer !== null) {
            clearInterval(statusPollTimer);
            statusPollTimer = null;
          }
          renderer?.updateDepthMap(
            base64ToUint8(result.depthBase64),
            result.width,
            result.height,
          );
          const backend = result.backend === 'webgpu' ? 'WebGPU' : 'WASM';
          statusEl.textContent = `Depth Anything V2 (${backend} · ${result.inferenceMs}ms)`;

          if (!hasTuned && settings.gemmaAutoTune) {
            hasTuned = true;
            const tuning = (await chrome.runtime.sendMessage({
              type: 'TUNE_SCENE',
              payload: {
                imageDataUrl: dataUrl,
                depthBase64: result.depthBase64,
                width: result.width,
                height: result.height,
                title: sessionInfo?.title ?? '',
                settings,
              },
            })) as SceneTuning | null;
            if (tuning && !disposed) {
              settings = {
                ...settings,
                depthScale: tuning.depthScale,
                curvature: tuning.curvature,
                convergence: tuning.convergence,
              };
              syncInputs();
              renderer?.setParams({
                depthScale: tuning.depthScale,
                curvature: tuning.curvature,
                convergence: tuning.convergence,
              });
            }
          }
        }
      } finally {
        inFlight = false;
      }
    }
    setTimeout(() => void pumpDepth(), 80);
  };
  statusPollTimer = window.setInterval(async () => {
    if (disposed || hasDepthResult) {
      if (statusPollTimer !== null) {
        clearInterval(statusPollTimer);
        statusPollTimer = null;
      }
      return;
    }
    try {
      const status = (await chrome.runtime.sendMessage({
        type: 'GET_MODEL_STATUS',
      })) as ModelStatus;
      if (!disposed && !hasDepthResult && status) {
        statusEl.textContent = formatModelStatusLabel(status);
      }
    } catch {
      // Ignore transient status poll errors.
    }
  }, 450);

  void pumpDepth();
}

void init();
