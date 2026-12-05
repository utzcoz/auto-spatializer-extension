import * as ort from 'onnxruntime-web';
import {
  base64ToUint8,
  computeModelDimensions,
  normalizeDepthMap,
  rgbaToNchwFloat32,
  uint8ToBase64,
  type TemporalDepthState,
} from '../shared/depth_preprocess';
import {
  clearModelCache,
  DEFAULT_MODEL_BASE_URL,
  isModelCached,
  loadDepthModelFiles,
} from '../shared/model_cache';
import { tuneWithGemmaOrFallback } from '../shared/scene_tuner';
import type {
  DepthEstimatePayload,
  DepthEstimateResult,
  ModelStatus,
  TuneScenePayload,
} from '../shared/types';

ort.env.wasm.wasmPaths = chrome.runtime.getURL('ort/');
ort.env.wasm.numThreads = 1;

let loadedBaseUrl: string | null = null;
let sessionPromise: Promise<{
  session: ort.InferenceSession;
  backend: 'webgpu' | 'wasm';
}> | null = null;
let webgpuDisabled = false;
let modelStatus: ModelStatus = { state: 'idle' };

const temporalStates = new Map<string, TemporalDepthState>();
const inFlightSessions = new Set<string>();
let inferQueue: Promise<void> = Promise.resolve();

async function getSession(requestedBaseUrl?: string): Promise<{
  session: ort.InferenceSession;
  backend: 'webgpu' | 'wasm';
}> {
  const baseUrl = requestedBaseUrl?.trim() || DEFAULT_MODEL_BASE_URL;

  if (sessionPromise && loadedBaseUrl === baseUrl) {
    return sessionPromise;
  }

  loadedBaseUrl = baseUrl;
  modelStatus = {
    state: 'downloading',
    downloadPercent: 0,
    downloadedMB: 0,
    totalMB: 26.3,
  };

  sessionPromise = (async () => {
    const { modelBytes, externalDataBytes } = await loadDepthModelFiles(
      baseUrl,
      (progress) => {
        modelStatus = {
          state: 'downloading',
          cached: false,
          downloadPercent: progress.percent,
          downloadedMB: Number(
            (progress.downloadedBytes / (1024 * 1024)).toFixed(1),
          ),
          totalMB: Number((progress.totalBytes / (1024 * 1024)).toFixed(1)),
        };
      },
    );

    modelStatus = { state: 'loading', cached: true };

    const baseOptions: ort.InferenceSession.SessionOptions = {
      externalData: [{ path: 'model_q4.onnx_data', data: externalDataBytes }],
      graphOptimizationLevel: 'all',
    };

    if (!webgpuDisabled && 'gpu' in navigator) {
      try {
        const adapter = await (
          navigator as unknown as {
            gpu?: {
              requestAdapter: (opts?: {
                powerPreference?: 'high-performance' | 'low-power';
              }) => Promise<unknown | null>;
            };
          }
        ).gpu?.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          const session = await ort.InferenceSession.create(modelBytes, {
            ...baseOptions,
            executionProviders: ['webgpu'],
          });
          modelStatus = { state: 'ready', cached: true, backend: 'webgpu' };
          return { session, backend: 'webgpu' as const };
        }
      } catch (err) {
        webgpuDisabled = true;
        console.warn(
          '[AutoSpatializer] WebGPU ORT init failed, falling back to WASM:',
          err,
        );
      }
    }

    const session = await ort.InferenceSession.create(modelBytes, {
      ...baseOptions,
      executionProviders: ['wasm'],
    });
    modelStatus = { state: 'ready', cached: true, backend: 'wasm' };
    return { session, backend: 'wasm' as const };
  })().catch((err) => {
    const message = err instanceof Error ? err.message : String(err);
    modelStatus = { state: 'error', error: message };
    sessionPromise = null;
    loadedBaseUrl = null;
    throw err;
  });

  return sessionPromise;
}

async function decodeImageDataUrl(
  imageDataUrl: string,
  maxDim: number,
): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
  const response = await fetch(imageDataUrl);
  const blob = await response.blob();
  const bitmap = await createImageBitmap(blob);
  try {
    const dims = computeModelDimensions(bitmap.width, bitmap.height, maxDim);
    const canvas = new OffscreenCanvas(dims.width, dims.height);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Failed to obtain OffscreenCanvas 2D context');
    }
    ctx.drawImage(bitmap, 0, 0, dims.width, dims.height);
    const imageData = ctx.getImageData(0, 0, dims.width, dims.height);
    return {
      rgba: imageData.data,
      width: dims.width,
      height: dims.height,
    };
  } finally {
    bitmap.close();
  }
}

async function runDepthInference(
  payload: DepthEstimatePayload,
  modelBaseUrl?: string,
): Promise<DepthEstimateResult> {
  const { requestId, sessionId, imageDataUrl, maxDim, isVideo } = payload;

  // Drop overlapping video frames so live playback never builds up latency.
  if (isVideo && inFlightSessions.has(sessionId)) {
    return {
      requestId,
      sessionId,
      width: 0,
      height: 0,
      depthBase64: '',
      inferenceMs: 0,
      backend: modelStatus.backend ?? 'wasm',
      dropped: true,
    };
  }

  inFlightSessions.add(sessionId);
  const executeInfer = async (): Promise<DepthEstimateResult> => {
    const t0 = performance.now();
    const { session, backend } = await getSession(modelBaseUrl);
    const { rgba, width, height } = await decodeImageDataUrl(
      imageDataUrl,
      maxDim,
    );
    const inputData = rgbaToNchwFloat32(rgba, width, height);
    const inputTensor = new ort.Tensor('float32', inputData, [
      1,
      3,
      height,
      width,
    ]);
    const inputName = session.inputNames[0] ?? 'pixel_values';
    const outputName = session.outputNames[0] ?? 'predicted_depth';

    let outputs: Record<string, ort.Tensor>;
    let activeBackend = backend;
    try {
      outputs = await session.run({ [inputName]: inputTensor });
    } catch (err) {
      if (backend === 'webgpu' && !webgpuDisabled) {
        console.warn(
          '[AutoSpatializer] WebGPU inference failed; retrying permanently on WASM:',
          err,
        );
        webgpuDisabled = true;
        sessionPromise = null;
        loadedBaseUrl = null;
        const fallback = await getSession(modelBaseUrl);
        activeBackend = fallback.backend;
        const fbIn = fallback.session.inputNames[0] ?? inputName;
        outputs = await fallback.session.run({ [fbIn]: inputTensor });
      } else {
        throw err;
      }
    }

    const outName = activeBackend === backend ? outputName : (await getSession(modelBaseUrl)).session.outputNames[0] ?? outputName;
    const outTensor = outputs[outName] ?? outputs[outputName];
    if (!outTensor) {
      throw new Error(`Missing output tensor "${outName}"`);
    }

    const rawDepth = outTensor.data as Float32Array;
    const prevState = isVideo ? temporalStates.get(sessionId) : null;
    const emaAlpha = isVideo ? (payload.comfortMode === false ? 0.35 : 0.22) : 0;
    const { depthU8, nextState } = normalizeDepthMap(
      rawDepth,
      width,
      height,
      prevState,
      emaAlpha,
    );
    if (isVideo) {
      temporalStates.set(sessionId, nextState);
    }

    const inferenceMs = Math.round(performance.now() - t0);
    modelStatus = {
      state: 'ready',
      cached: true,
      backend: activeBackend,
      lastInferenceMs: inferenceMs,
    };

    return {
      requestId,
      sessionId,
      width,
      height,
      depthBase64: uint8ToBase64(depthU8),
      inferenceMs,
      backend: activeBackend,
    };
  };

  try {
    // Serialize ORT runs so WebGPU/WASM buffers never contend across tabs.
    const runPromise = inferQueue.then(executeInfer, executeInfer);
    inferQueue = runPromise.then(
      () => undefined,
      () => undefined,
    );
    return await runPromise;
  } catch (err) {
    return {
      requestId,
      sessionId,
      width: 0,
      height: 0,
      depthBase64: '',
      inferenceMs: 0,
      backend: modelStatus.backend ?? 'wasm',
      error: err instanceof Error ? err.message : String(err),
    };
  } finally {
    inFlightSessions.delete(sessionId);
  }
}

async function runSceneTuning(payload: TuneScenePayload) {
  const depthU8 = base64ToUint8(payload.depthBase64);
  return tuneWithGemmaOrFallback({
    imageDataUrl: payload.imageDataUrl,
    depthU8,
    width: payload.width,
    height: payload.height,
    title: payload.title,
    settings: payload.settings,
  });
}

async function handleGetModelStatus(modelBaseUrl?: string): Promise<ModelStatus> {
  if (modelStatus.state === 'idle' || modelStatus.state === 'error') {
    const cached = await isModelCached(modelBaseUrl);
    return { ...modelStatus, cached };
  }
  return modelStatus;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || message.target !== 'offscreen') {
    return false;
  }

  const modelBaseUrl =
    typeof message.modelBaseUrl === 'string' ? message.modelBaseUrl : undefined;

  if (message.type === 'ESTIMATE_DEPTH') {
    void runDepthInference(
      message.payload as DepthEstimatePayload,
      modelBaseUrl,
    ).then(sendResponse);
    return true;
  }

  if (message.type === 'TUNE_SCENE') {
    void runSceneTuning(message.payload as TuneScenePayload).then(sendResponse);
    return true;
  }

  if (message.type === 'PRELOAD_MODEL') {
    void getSession(modelBaseUrl)
      .then(() => handleGetModelStatus(modelBaseUrl))
      .then(sendResponse)
      .catch(() => handleGetModelStatus(modelBaseUrl).then(sendResponse));
    return true;
  }

  if (message.type === 'CLEAR_MODEL_CACHE') {
    sessionPromise = null;
    loadedBaseUrl = null;
    temporalStates.clear();
    void clearModelCache().then(() => {
      modelStatus = { state: 'idle', cached: false };
      sendResponse(modelStatus);
    });
    return true;
  }

  if (message.type === 'RELEASE_SESSION') {
    temporalStates.delete(String(message.sessionId ?? ''));
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === 'GET_MODEL_STATUS') {
    void handleGetModelStatus(modelBaseUrl).then(sendResponse);
    return true;
  }

  return false;
});
