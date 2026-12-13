import {
  base64ToUint8,
  computeModelDimensions,
  extractRgbU8,
  uint8ToBase64,
} from '../shared/depth_preprocess';
import { formatModelStatusLabel, getDepthModelSpec } from '../shared/model_cache';
import { initPerfTracingFromStorage, setPerfTracingEnabled } from '../shared/perf_trace';
import type { XrSessionMode } from '../shared/platform_compat';
import { computeAdaptiveVideoTransitionMs, SpatialRenderer } from '../shared/spatial_renderer';
import { getSettings, saveSettings } from '../shared/storage';
import {
  type CaptureSessionInfo,
  type DepthEstimateResult,
  type DepthPreset,
  type ExtensionSettings,
  type ModelStatus,
  type NormalizedRect,
  type PreviewMode,
  type SceneTuning,
  type SuperResolutionMode,
  VIDEO_RESOLUTION_MAX_DIM,
} from '../shared/types';
import { getDepthPresetConfig } from '../shared/vr_comfort';

const FULL_RECT: NormalizedRect = { x: 0, y: 0, width: 1, height: 1 };

const statusEl = document.getElementById('status') as HTMLSpanElement;
const toggleCropBtn = document.getElementById('toggle-crop') as HTMLButtonElement;
const enterXrBtn = document.getElementById('enter-xr') as HTMLButtonElement;
const xrPromptBtn = document.getElementById('xr-prompt') as HTMLButtonElement | null;
const exitBtn = document.getElementById('exit') as HTMLButtonElement;
const canvas = document.getElementById('canvas') as HTMLCanvasElement;
const video = document.getElementById('capture-video') as HTMLVideoElement;

const previewSelect = document.getElementById('preview-mode') as HTMLSelectElement;
const depthPresetSelect = document.getElementById('depth-preset') as HTMLSelectElement | null;
const srModeSelect = document.getElementById('sr-mode') as HTMLSelectElement | null;
const depthInput = document.getElementById('depth') as HTMLInputElement;
const curveInput = document.getElementById('curve') as HTMLInputElement;
const convInput = document.getElementById('conv') as HTMLInputElement;
const distanceInput = document.getElementById('distance') as HTMLInputElement;
const comfortInput = document.getElementById('comfort') as HTMLInputElement;

const captureCanvas = document.createElement('canvas');
const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: true })!;

let stream: MediaStream | null = null;
let renderer: SpatialRenderer | null = null;
let settings: ExtensionSettings;
let sessionInfo: CaptureSessionInfo | null = null;
let useMediaCrop = true;
let inFlight = false;
let hasDepthResult = false;
let hasTuned = false;
let disposed = false;
let enteringXr = false;
let xrColdRetried = false;
let xrErrorLocked = false;
let depthLoopStarted = false;
let deferredDepthTimer: number | null = null;
let detectedXrMode: XrSessionMode | null = null;
let statusPollTimer: number | null = null;
let lastVideoFrameSeq = -1;
let lastDecodedFrames = -1;
let presentedVideoFrameSeq = 0;
let lastUploadedAtMs = 0;
let lastInferMs = 60;
let rawRgbScratch: Uint8Array | null = null;
const inferenceSessionId = crypto.randomUUID();

function activeCropRect(): NormalizedRect {
  if (useMediaCrop && sessionInfo?.cropRect) {
    return sessionInfo.cropRect;
  }
  return FULL_RECT;
}

function syncInputs(): void {
  previewSelect.value = settings.previewMode;
  if (depthPresetSelect) {
    depthPresetSelect.value = settings.depthPreset;
  }
  if (srModeSelect) {
    srModeSelect.value = settings.superResolution;
  }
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
  if (deferredDepthTimer !== null) {
    clearTimeout(deferredDepthTimer);
    deferredDepthTimer = null;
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
  initPerfTracingFromStorage();
  settings = await getSettings();
  setPerfTracingEnabled(settings.perfettoTracing);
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
          maxWidth: 1920,
          maxHeight: 1080,
        },
      } as unknown as MediaTrackConstraints,
    };
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    for (const audioTrack of stream.getAudioTracks()) {
      audioTrack.stop();
      stream.removeTrack(audioTrack);
    }
    video.muted = true;
    video.volume = 0;
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    statusEl.textContent = `Tab capture failed: ${err instanceof Error ? err.message : String(err)}`;
    return;
  }

  // Track newly decoded tabCapture frames via requestVideoFrameCallback so we never
  // upload duplicate video textures at 90Hz.
  const vidWithCb = video as HTMLVideoElement & {
    requestVideoFrameCallback?: (cb: () => void) => number;
  };
  const trackVideoFrames = () => {
    if (disposed) return;
    presentedVideoFrameSeq++;
    vidWithCb.requestVideoFrameCallback?.(trackVideoFrames);
  };
  vidWithCb.requestVideoFrameCallback?.(trackVideoFrames);

  renderer = new SpatialRenderer({
    canvas,
    previewMode: settings.previewMode,
    depthScale: settings.depthScale,
    curvature: settings.curvature,
    convergence: settings.convergence,
    comfortMode: settings.comfortMode,
    depthPreset: settings.depthPreset,
    superResolution: settings.superResolution,
    vrEnvironment: settings.vrEnvironment,
    screenDistance: settings.screenDistance,
    cropRect: activeCropRect(),
    onBeforeFrame: () => {
      if (video.readyState >= 2 && video.videoWidth > 0) {
        const now = performance.now();
        const decodedFrames =
          typeof video.getVideoPlaybackQuality === 'function'
            ? video.getVideoPlaybackQuality().totalVideoFrames
            : -1;
        const hasNewFrame =
          !vidWithCb.requestVideoFrameCallback ||
          presentedVideoFrameSeq !== lastVideoFrameSeq ||
          (decodedFrames > 0 && decodedFrames !== lastDecodedFrames) ||
          now - lastUploadedAtMs > 24;
        if (hasNewFrame) {
          renderer?.updateColorTexture(video, video.videoWidth, video.videoHeight);
          lastVideoFrameSeq = presentedVideoFrameSeq;
          lastDecodedFrames = decodedFrames;
          lastUploadedAtMs = now;
        }
      }
    },
    onDepthChange: (patch) => {
      settings = { ...settings, ...patch };
      syncInputs();
      void saveSettings(patch);
    },
    onSrModeChange: (mode) => {
      settings = { ...settings, superResolution: mode };
      syncInputs();
      void saveSettings({ superResolution: mode });
    },
    onVrEnvironmentChange: (mode) => {
      settings = { ...settings, vrEnvironment: mode };
      void saveSettings({ vrEnvironment: mode });
    },
    onVideoAction: (action) => {
      void chrome.runtime
        .sendMessage({
          type: 'CAPTURE_VIDEO_ACTION',
          sourceTabId: sessionInfo?.sourceTabId,
          action,
        })
        .catch(() => {});
    },
    onXrStateChange: (inXr, msg) => {
      if (inXr) {
        enteringXr = false;
        xrErrorLocked = false;
        enterXrBtn.textContent = 'Exit WebXR';
        if (xrPromptBtn) xrPromptBtn.hidden = true;
        // Start heavy WebGPU neural depth only AFTER OpenXR Vulkan swapchain setup succeeds
        // so cold first-click Adreno/Turnip init never contends with 100MB ONNX shaders.
        scheduleDepthStart(320);
      } else {
        enteringXr = false;
        if (renderer && renderer.xrFramesRendered === 0 && !xrColdRetried && !disposed) {
          xrColdRetried = true;
          window.setTimeout(() => {
            if (!disposed && renderer && !renderer.isInXr && !enteringXr) {
              void enterNonstopXr();
            }
          }, 150);
          return;
        }
        void SpatialRenderer.detectBestXrMode().then((mode) => {
          detectedXrMode = mode;
          enterXrBtn.textContent = mode === 'immersive-ar' ? 'Enter WebXR (AR)' : 'Enter WebXR';
          if (xrPromptBtn && mode) {
            xrPromptBtn.textContent = 'Click anywhere to enter Nonstop WebXR';
            xrPromptBtn.hidden = false;
          }
        });
      }
      if (msg && !xrErrorLocked) statusEl.textContent = msg;
    },
    onExitRequested: () => void exitViewer(),
  });

  const scheduleDepthStart = (delayMs: number) => {
    if (disposed || depthLoopStarted) return;
    if (deferredDepthTimer !== null) {
      clearTimeout(deferredDepthTimer);
      deferredDepthTimer = null;
    }
    if (delayMs <= 0) {
      depthLoopStarted = true;
      void pumpDepth();
      return;
    }
    deferredDepthTimer = window.setTimeout(() => {
      deferredDepthTimer = null;
      if (!disposed && !depthLoopStarted) {
        depthLoopStarted = true;
        void pumpDepth();
      }
    }, delayMs);
  };

  const enterNonstopXr = async () => {
    if (!renderer || renderer.isInXr || enteringXr) return;
    enteringXr = true;
    xrErrorLocked = false;
    const mode = detectedXrMode ?? 'immersive-vr';
    // Synchronously request WebXR inside the click gesture before any async microtask!
    const preReq = SpatialRenderer.preRequestXrSession(mode);
    if (xrPromptBtn) {
      xrPromptBtn.textContent = 'Entering WebXR...';
    }
    statusEl.textContent = `Requesting WebXR (${mode})...`;
    try {
      await renderer.enterXr(mode, preReq);
    } catch (err) {
      enteringXr = false;
      xrErrorLocked = true;
      const errName = err instanceof Error ? err.name : '';
      const errMsg = err instanceof Error ? err.message : String(err);
      const label = `WebXR error (${errName || 'Error'}): ${errMsg}`;
      console.error('[AutoSpatializer XR Tab] enterXr failed:', err);
      statusEl.textContent = label;
      if (xrPromptBtn) {
        xrPromptBtn.textContent = `${label} — Click to retry`;
        xrPromptBtn.hidden = false;
      }
      scheduleDepthStart(0);
    }
  };

  void SpatialRenderer.detectBestXrMode().then((mode) => {
    detectedXrMode = mode;
    if (mode === 'immersive-ar') {
      enterXrBtn.textContent = 'Enter WebXR (AR)';
    }
    if (mode) {
      statusEl.textContent = 'Nonstop VR ready — click anywhere to enter WebXR';
      if (xrPromptBtn && !renderer?.isInXr) {
        xrPromptBtn.hidden = false;
      }
    } else {
      // Non-XR desktop preview: start depth immediately.
      scheduleDepthStart(0);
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
  xrPromptBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    void enterNonstopXr();
  });
  let canvasDownX = 0;
  let canvasDownY = 0;
  canvas.addEventListener('pointerdown', (e) => {
    canvasDownX = e.clientX;
    canvasDownY = e.clientY;
  });
  canvas.addEventListener('click', (e) => {
    if (!xrPromptBtn || xrPromptBtn.hidden || renderer?.isInXr || enteringXr) return;
    if (Math.hypot(e.clientX - canvasDownX, e.clientY - canvasDownY) <= 8) {
      void enterNonstopXr();
    }
  });
  enterXrBtn.addEventListener('click', async () => {
    if (!renderer) return;
    if (renderer.isInXr) {
      await renderer.exitXr();
    } else {
      await enterNonstopXr();
    }
  });

  depthPresetSelect?.addEventListener('change', () => {
    const preset = depthPresetSelect.value as DepthPreset;
    const cfg = getDepthPresetConfig(preset);
    settings = {
      ...settings,
      depthPreset: cfg.id,
      depthScale: cfg.depthScale,
      curvature: cfg.curvature,
      convergence: cfg.convergence,
      comfortMode: cfg.comfortMode,
    };
    syncInputs();
    renderer?.setParams({
      depthPreset: cfg.id,
      depthScale: cfg.depthScale,
      curvature: cfg.curvature,
      convergence: cfg.convergence,
      comfortMode: cfg.comfortMode,
    });
    void saveSettings({
      depthPreset: cfg.id,
      depthScale: cfg.depthScale,
      curvature: cfg.curvature,
      convergence: cfg.convergence,
      comfortMode: cfg.comfortMode,
    });
  });

  const onControlChange = () => {
    const previewMode = previewSelect.value as PreviewMode;
    const depthPreset = (depthPresetSelect?.value ?? settings.depthPreset) as DepthPreset;
    const superResolution = (srModeSelect?.value ?? settings.superResolution) as SuperResolutionMode;
    const depthScale = Number(depthInput.value);
    const curvature = Number(curveInput.value);
    const convergence = Number(convInput.value);
    const screenDistance = Number(distanceInput.value);
    const comfortMode = comfortInput.checked;
    settings = {
      ...settings,
      previewMode,
      depthPreset,
      superResolution,
      depthScale,
      curvature,
      convergence,
      screenDistance,
      comfortMode,
    };
    renderer?.setParams({
      previewMode,
      depthPreset,
      superResolution,
      depthScale,
      curvature,
      convergence,
      screenDistance,
      comfortMode,
    });
    void saveSettings({
      previewMode,
      depthPreset,
      superResolution,
      depthScale,
      curvature,
      convergence,
      screenDistance,
      comfortMode,
    });
  };
  srModeSelect?.addEventListener('change', onControlChange);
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
        renderer?.captureDepthRefSnapshot();

        const pixelCount = dims.width * dims.height;
        const needDataUrl = !hasTuned && settings.gemmaAutoTune;
        let dataUrl = '';
        let rawRgbBase64: string | undefined;
        if (pixelCount <= 336 * 224) {
          const rgba = captureCtx.getImageData(0, 0, dims.width, dims.height).data;
          if (!rawRgbScratch || rawRgbScratch.length !== pixelCount * 3) {
            rawRgbScratch = new Uint8Array(pixelCount * 3);
          }
          rawRgbBase64 = uint8ToBase64(extractRgbU8(rgba, dims.width, dims.height, rawRgbScratch));
          if (needDataUrl) {
            dataUrl = captureCanvas.toDataURL('image/jpeg', 0.82);
          }
        } else {
          dataUrl = captureCanvas.toDataURL('image/jpeg', 0.82);
        }

        const result = (await chrome.runtime.sendMessage({
          type: 'ESTIMATE_DEPTH',
          payload: {
            requestId: crypto.randomUUID(),
            sessionId: inferenceSessionId,
            imageDataUrl: dataUrl,
            rawRgbBase64,
            rawWidth: rawRgbBase64 ? dims.width : undefined,
            rawHeight: rawRgbBase64 ? dims.height : undefined,
            maxDim,
            isVideo: true,
            comfortMode: settings.comfortMode,
            temporalMultiFrame: settings.temporalMultiFrame,
          },
        })) as DepthEstimateResult;

        if (result && !result.dropped && !result.error && !disposed) {
          hasDepthResult = true;
          lastInferMs = result.inferenceMs;
          if (statusPollTimer !== null) {
            clearInterval(statusPollTimer);
            statusPollTimer = null;
          }
          if (!result.unchanged) {
            renderer?.updateDepthMap(
              base64ToUint8(result.depth16Base64 ?? result.depthBase64),
              result.width,
              result.height,
              computeAdaptiveVideoTransitionMs(result.inferenceMs, result.sceneCut),
              { sceneCut: result.sceneCut, commitRefSnapshot: true },
            );
          }
          const backend = result.backend === 'webgpu' ? 'WebGPU' : 'WASM';
          const mfTag = result.multiFrame ? ' · 2F' : '';
          const modelFamily = getDepthModelSpec(settings.depthModel).familyLabel;
          if (!xrErrorLocked) {
            statusEl.textContent = `${modelFamily} (${backend}${mfTag} · ${result.inferenceMs}ms)`;
          }

          if (!hasTuned && settings.gemmaAutoTune && dataUrl) {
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
              let nextDepthScale = tuning.depthScale;
              let nextCurvature = tuning.curvature;
              let nextConvergence = tuning.convergence;
              if (!settings.comfortMode) {
                const presetCfg = getDepthPresetConfig(settings.depthPreset);
                nextDepthScale = Number(
                  Math.max(
                    Math.max(0.26, presetCfg.depthScale * 0.88),
                    Math.min(
                      presetCfg.depthScale * 1.1,
                      settings.depthScale * 0.75 + tuning.depthScale * 0.25,
                    ),
                  ).toFixed(3),
                );
                nextConvergence =
                  settings.convergence <= 0.45
                    ? Number(
                        Math.max(
                          0.38,
                          Math.min(0.45, settings.convergence * 0.75 + tuning.convergence * 0.25),
                        ).toFixed(3),
                      )
                    : Number(
                        Math.max(
                          0.4,
                          Math.min(
                            Math.max(0.54, presetCfg.convergence + 0.04),
                            settings.convergence * 0.75 + tuning.convergence * 0.25,
                          ),
                        ).toFixed(3),
                      );
                nextCurvature = Number((settings.curvature * 0.75 + tuning.curvature * 0.25).toFixed(3));
              }
              settings = {
                ...settings,
                depthScale: nextDepthScale,
                curvature: nextCurvature,
                convergence: nextConvergence,
              };
              syncInputs();
              renderer?.setParams({
                depthScale: nextDepthScale,
                curvature: nextCurvature,
                convergence: nextConvergence,
              });
            }
          }
        }
      } finally {
        inFlight = false;
      }
    }
    const breatherMs = Math.max(14, Math.min(40, Math.round(lastInferMs * 0.22)));
    setTimeout(() => void pumpDepth(), breatherMs);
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
      if (!disposed && !hasDepthResult && status && !xrErrorLocked && depthLoopStarted) {
        statusEl.textContent = formatModelStatusLabel(status);
      }
    } catch {
      // Ignore transient status poll errors.
    }
  }, 450);

  // Live cross-page crop sync: when the captured source tab navigates to a new season/episode
  // page, keep the WebXR session uninterrupted and re-crop cleanly onto the new video player.
  chrome.runtime.onMessage.addListener((message) => {
    if (disposed || !message || typeof message !== 'object') {
      return;
    }
    const msg = message as {
      type?: string;
      cropRect?: NormalizedRect | null;
      title?: string;
      state?: {
        hasVideo: boolean;
        paused: boolean;
        currentTime: number;
        duration: number;
        canSeek: boolean;
      };
    };
    if (msg.type === 'CAPTURE_VIDEO_STATE' && msg.state) {
      renderer?.updateVideoHudState(msg.state);
      return;
    }
    if (msg.type !== 'UPDATE_CAPTURE_MEDIA' || !sessionInfo) {
      return;
    }
    if (msg.cropRect !== undefined) {
      sessionInfo.cropRect = msg.cropRect;
      useMediaCrop = Boolean(msg.cropRect);
      toggleCropBtn.style.display = msg.cropRect ? 'inline-flex' : 'none';
      toggleCropBtn.textContent = useMediaCrop ? 'Crop: Media' : 'Crop: Full Tab';
      renderer?.setParams({ cropRect: activeCropRect() });
    }
    if (msg.title) {
      sessionInfo.title = msg.title;
      document.title = `${msg.title} — Auto Spatializer XR`;
    }
    renderer?.resetDepthState();
    hasTuned = false;
    void chrome.runtime
      .sendMessage({ type: 'RELEASE_SESSION', sessionId: inferenceSessionId })
      .catch(() => {});
  });

  // Notify service worker AFTER tabCapture getUserMedia & message listener are active so the
  // source tab syncs its live cropRect + video HUD state and unpauses if backgrounded.
  void chrome.runtime
    .sendMessage({ type: 'VIEWER_READY', sourceTabId: sessionInfo.sourceTabId })
    .catch(() => {});
}

void init();
