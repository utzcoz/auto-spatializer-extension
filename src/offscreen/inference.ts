import * as ort from 'onnxruntime-web';
import {
  base64ToUint8,
  computeModelDimensions,
  computeRgbSceneStats,
  convertLinearDepthToDisparity,
  cropRgbU8,
  detectLetterboxBounds,
  extractRgbU8,
  type LinearDepthFloorState,
  normalizeDepthMap,
  preSharpenRgbaInPlace,
  preSharpenRgbInPlace,
  preSharpenRgbToNchwFloat32,
  preSharpenRgbToNchwUnitFloat32,
  resizeFloat32Bilinear,
  resizeRgbU8,
  rgbaToNchwFloat32,
  rgbaToNchwUnitFloat32,
  rgbToNchwFloat32,
  rgbToNchwUnitFloat32,
  scatterActiveFloat32ToFrame,
  type TemporalDepthState,
  uint8ToBase64,
} from '../shared/depth_preprocess';
import {
  clearModelCache,
  DEFAULT_DEPTH_MODEL_ID,
  DEFAULT_MODEL_BASE_URL,
  DEFAULT_SR_MODEL_BASE_URL,
  DEFAULT_SR_MODEL_ID,
  getDepthModelSpec,
  getSrModelSpec,
  isModelCached,
  isSrModelCached,
  loadDepthModelFiles,
  loadSrModelFile,
  resolveOptimalDepthModelId,
  type SrModelSpec,
} from '../shared/model_cache';
import {
  initPerfTracingFromStorage,
  setPerfTracingEnabled,
  traceEnd,
  traceStart,
} from '../shared/perf_trace';
import { tuneWithGemmaOrFallback } from '../shared/scene_tuner';
import {
  applySoftAntiRingingClamp,
  blendSrTileIntoAccumulator,
  computeOptimalSrPlan,
  computeSrInputDimensions,
  extractSrTileRgba,
  finalizeSrAccumulatorToRgba,
  padDimensionsToMultiple,
  planSrTiles,
  rgbaToSwin2SrNchw,
  swin2SrNchwToRgba,
} from '../shared/sr_preprocess';
import type {
  DepthEstimatePayload,
  DepthEstimateResult,
  DepthModelId,
  ModelStatus,
  SrModelId,
  SuperResolvePayload,
  SuperResolveResult,
  TuneScenePayload,
} from '../shared/types';

const INFERENCE_RESOLUTION_CONFIG = {
  /** ViT patch size multiple (Depth Anything V2/V3 use 14x14 tokens); dimensions round to 14x. */
  patchMultiple: 14,
  /** WebGPU video long-edge start/bounds: 252px initial (3.1x fewer tokens than 336px), scales 140..336. */
  webgpuVideoInitialMaxDim: 252,
  webgpuVideoMinMaxDim: 140,
  webgpuVideoMaxMaxDim: 336,
  /** Step size when WebGPU video adaptive latency upgrades or downgrades resolution. */
  webgpuVideoStepPx: 28,
  /** WASM video long-edge start/bounds: 196px initial, scales 126..224 across CPU budget headroom. */
  wasmVideoInitialMaxDim: 196,
  wasmVideoMinMaxDim: 126,
  wasmVideoMaxMaxDim: 224,
  /** Step size when WASM CPU adaptive latency adjusts resolution. */
  wasmVideoStepPx: 14,
  /** Maximum long-edge dimension for static single images running on WASM CPU fallback. */
  wasmImageMaxDim: 266,
  /** Maximum cached cross-origin ORT WASM worker threads (when crossOriginIsolated). */
  wasmMaxThreads: 4,
  wasmFallbackThreads: 1,
} as const;

const ADAPTIVE_LATENCY_CONFIG = {
  /** WebGPU sliding window size, cooldown (ms), and latency thresholds (<28ms up, >60ms down). */
  webgpuWindowSize: 3,
  webgpuCooldownMs: 2_000,
  webgpuDowngradeAvgMs: 60,
  webgpuUpgradeAvgMs: 28,
  /** WASM sliding window size, 10s cooldown, and thresholds (<90ms up, >450ms down; guards cold start). */
  wasmWindowSize: 4,
  wasmCooldownMs: 10_000,
  wasmDowngradeAvgMs: 450,
  wasmUpgradeAvgMs: 90,
} as const;

const DEPTH_INFERENCE_PIPELINE_CONFIG = {
  /** Edge-clamped pre-sharpen strength applied to video/image frames before ViT tokenization. */
  preSharpenStrength: 0.28,
  /** Base temporal EMA blend factors (higher = crisper motion, lower = calmer walls). */
  videoEmaAlphaStandard: 0.32,
  videoEmaAlphaComfort: 0.24,
  /** Default image depth max dimension when not specified. */
  mogeVideoTokens: 400n,
  mogeImageTokens: 800n,
  /** Hard RGB cut thresholds matching TEMPORAL_SCENE_CUT_CONSTANTS to bypass floorZ damping and S=2. */
  hardCutMeanDiffMin: 0.14,
  hardCutChangedFracMin: 0.52,
  /** Strict motion & latency gates for experimental S=2 cross-frame attention on WebGPU. */
  multiFrameMaxMeanDiff: 0.045,
  multiFrameMaxChangedFrac: 0.08,
  multiFrameWindowSize: 4,
  multiFrameDisableAvgMs: 78,
  multiFrameEnableSingleMaxMs: 42,
  multiFrameEnableStreakReq: 4,
  /** Near-static frame-skip thresholds: skip redundant ViT pass when settled RGB barely changed. */
  staticSkipMaxMeanDiff: 0.003,
  staticSkipPrevSettledMaxMeanDiff: 0.03,
  maxConsecutiveStaticSkips: 8,
} as const;

ort.env.wasm.wasmPaths = chrome.runtime.getURL('ort/');
ort.env.wasm.simd = true;
ort.env.wasm.numThreads =
  typeof self !== 'undefined' && 'crossOriginIsolated' in self && self.crossOriginIsolated
    ? Math.min(INFERENCE_RESOLUTION_CONFIG.wasmMaxThreads, navigator.hardwareConcurrency || 2)
    : INFERENCE_RESOLUTION_CONFIG.wasmFallbackThreads;

initPerfTracingFromStorage();

let decodeCanvas: OffscreenCanvas | null = null;
let decodeCtx: OffscreenCanvasRenderingContext2D | null = null;
let srOutCanvas: OffscreenCanvas | null = null;
let srOutCtx: OffscreenCanvasRenderingContext2D | null = null;
let reusableInputBuf: Float32Array | null = null;
let reusableMultiFrameBuf: Float32Array | null = null;
let reusableRgbBuf: Uint8Array | null = null;
let reusableRawRgbDecodeBuf: Uint8Array | null = null;
let reusableSharpRgbBuf: Uint8Array | null = null;
let reusableSrInputBuf: Float32Array | null = null;

let loadedDepthKey: string | null = null;
let sessionPromise: Promise<{
  session: ort.InferenceSession;
  backend: 'webgpu' | 'wasm';
  effectiveModelId: DepthModelId;
}> | null = null;
const webgpuFailedModels = new Set<string>();
const multiFrameUnsupportedModels = new Set<string>();
let modelStatus: ModelStatus = { state: 'idle' };

let loadedSrKey: string | null = null;
let srSessionPromise: Promise<{
  session: ort.InferenceSession;
  backend: 'webgpu' | 'wasm';
  spec: SrModelSpec;
}> | null = null;
let srModelStatus: ModelStatus = { state: 'idle' };

interface MultiFrameVideoState {
  width: number;
  height: number;
  nchw: Float32Array;
  fastSingleCount: number;
  multiFrameMsWindow: number[];
  disabledForSession: boolean;
}

const temporalStates = new Map<string, TemporalDepthState>();
const multiFrameStates = new Map<string, MultiFrameVideoState>();
const sessionDepthScratch = new Map<
  string,
  { pixelCount: number; u8: Uint8Array; u16: Uint8Array; smoothed: Float32Array; rgb: Uint8Array }
>();
const lastVideoFrameMeta = new Map<
  string,
  {
    width: number;
    height: number;
    backend: 'webgpu' | 'wasm';
    settled: boolean;
    consecutiveSkips: number;
  }
>();
const inFlightSessions = new Set<string>();
const MAX_STATIC_DEPTH_CACHE_ENTRIES = 32;
const staticDepthCache = new Map<
  string,
  { width: number; height: number; depthBase64: string; depth16Base64: string }
>();
const MAX_STATIC_SR_CACHE_ENTRIES = 8;
const staticSrCache = new Map<string, { width: number; height: number; dataUrl: string }>();
let inferQueue: Promise<void> = Promise.resolve();
let adaptiveWasmVideoMaxDim: number = INFERENCE_RESOLUTION_CONFIG.wasmVideoInitialMaxDim;
let adaptiveWebgpuVideoMaxDim: number = INFERENCE_RESOLUTION_CONFIG.webgpuVideoInitialMaxDim;
const wasmVideoMsWindow: number[] = [];
const webgpuVideoMsWindow: number[] = [];
let lastAdaptiveResizeAt = 0;

function resolveEffectiveMaxDim(
  requestedMaxDim: number,
  backend: 'webgpu' | 'wasm',
  isVideo: boolean,
): number {
  const R = INFERENCE_RESOLUTION_CONFIG;
  if (backend === 'webgpu') {
    if (isVideo) {
      const capped = Math.min(requestedMaxDim, adaptiveWebgpuVideoMaxDim);
      const rounded = Math.round(capped / R.patchMultiple) * R.patchMultiple;
      return Math.max(R.webgpuVideoMinMaxDim, Math.min(R.webgpuVideoMaxMaxDim, rounded));
    }
    return requestedMaxDim;
  }
  if (isVideo) {
    const capped = Math.min(requestedMaxDim, adaptiveWasmVideoMaxDim);
    const rounded = Math.round(capped / R.patchMultiple) * R.patchMultiple;
    return Math.max(R.wasmVideoMinMaxDim, Math.min(R.wasmVideoMaxMaxDim, rounded));
  }
  return Math.min(requestedMaxDim, R.wasmImageMaxDim);
}

function hashDataUrl(s: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(36)}-${h2.toString(36)}`;
}

let cachedWebGpuF16Support: boolean | null = null;

async function detectWebGpuF16Support(): Promise<boolean> {
  if (cachedWebGpuF16Support !== null) {
    return cachedWebGpuF16Support;
  }
  if (!('gpu' in navigator)) {
    cachedWebGpuF16Support = false;
    return false;
  }
  try {
    const adapter = await (
      navigator as unknown as {
        gpu?: {
          requestAdapter: (opts?: {
            powerPreference?: 'high-performance' | 'low-power';
          }) => Promise<{ features?: { has?: (feat: string) => boolean } } | null>;
        };
      }
    ).gpu?.requestAdapter({ powerPreference: 'high-performance' });
    cachedWebGpuF16Support = Boolean(adapter?.features?.has?.('shader-f16'));
  } catch {
    cachedWebGpuF16Support = false;
  }
  return cachedWebGpuF16Support;
}

async function getSession(
  requestedBaseUrl?: string,
  requestedDepthModel?: DepthModelId,
): Promise<{
  session: ort.InferenceSession;
  backend: 'webgpu' | 'wasm';
  effectiveModelId: DepthModelId;
}> {
  const supportsWebGpuF16 = await detectWebGpuF16Support();
  const depthModel = resolveOptimalDepthModelId(requestedDepthModel, {
    requestedBaseUrl,
    supportsWebGpuF16,
    failedModels: webgpuFailedModels,
  });
  const spec = getDepthModelSpec(depthModel);
  const baseUrl = requestedBaseUrl?.trim() || DEFAULT_MODEL_BASE_URL;
  const sessionKey = `${spec.id}|${baseUrl}`;

  if (sessionPromise && loadedDepthKey === sessionKey) {
    return sessionPromise;
  }

  loadedDepthKey = sessionKey;
  staticDepthCache.clear();
  temporalStates.clear();
  sessionDepthScratch.clear();
  multiFrameStates.clear();
  modelStatus = {
    state: 'downloading',
    downloadPercent: 0,
    downloadedMB: 0,
    totalMB: spec.approxMB,
  };

  sessionPromise = (async () => {
    const sessSpan = traceStart('AS:ort.getSession', 'AutoSpatializer: Inference');
    let activeSpec = spec;
    let loadRes: {
      modelBytes: Uint8Array;
      externalDataBytes: Uint8Array;
      externalDataName: string;
    };
    const loadSpan = traceStart('AS:ort.loadModelFiles', 'AutoSpatializer: Inference');
    try {
      loadRes = await loadDepthModelFiles(
        baseUrl,
        (progress) => {
          modelStatus = {
            state: 'downloading',
            cached: false,
            downloadPercent: progress.percent,
            downloadedMB: Number((progress.downloadedBytes / (1024 * 1024)).toFixed(1)),
            totalMB: Number((progress.totalBytes / (1024 * 1024)).toFixed(1)),
          };
        },
        activeSpec.id,
      );
    } catch (fp16Err) {
      if (
        (activeSpec.id === 'v3-small-fp16' &&
          (requestedDepthModel ?? DEFAULT_DEPTH_MODEL_ID) === 'v3-small') ||
        activeSpec.id === 'v2-small-fp16'
      ) {
        const fallbackId = activeSpec.id === 'v2-small-fp16' ? 'v2-small-q4' : 'v3-small';
        console.warn(
          `[AutoSpatializer] ${activeSpec.id} fetch failed; falling back to ${fallbackId}:`,
          fp16Err,
        );
        webgpuFailedModels.add(activeSpec.id);
        activeSpec = getDepthModelSpec(fallbackId);
        loadRes = await loadDepthModelFiles(
          baseUrl,
          (progress) => {
            modelStatus = {
              state: 'downloading',
              cached: false,
              downloadPercent: progress.percent,
              downloadedMB: Number((progress.downloadedBytes / (1024 * 1024)).toFixed(1)),
              totalMB: Number((progress.totalBytes / (1024 * 1024)).toFixed(1)),
            };
          },
          activeSpec.id,
        );
      } else {
        throw fp16Err;
      }
    }
    const { modelBytes, externalDataBytes, externalDataName } = loadRes;
    traceEnd(loadSpan);

    modelStatus = { state: 'loading', cached: true };

    const baseOptions: ort.InferenceSession.SessionOptions = {
      ...(externalDataName && externalDataBytes.byteLength > 0
        ? { externalData: [{ path: externalDataName, data: externalDataBytes }] }
        : {}),
      graphOptimizationLevel: 'all',
    };

    try {
      if (!webgpuFailedModels.has(activeSpec.id) && 'gpu' in navigator) {
        try {
          const adapter = await (
            navigator as unknown as {
              gpu?: {
                requestAdapter: (opts?: {
                  powerPreference?: 'high-performance' | 'low-power';
                }) => Promise<{ features?: { has?: (feat: string) => boolean } } | null>;
              };
            }
          ).gpu?.requestAdapter({ powerPreference: 'high-performance' });
          const supportsF16 = Boolean(adapter?.features?.has?.('shader-f16'));
          if (adapter && (!activeSpec.requiresWebGpuF16 || supportsF16)) {
            const session = await ort.InferenceSession.create(modelBytes, {
              ...baseOptions,
              executionProviders: ['webgpu'],
            });
            modelStatus = { state: 'ready', cached: true, backend: 'webgpu' };
            return { session, backend: 'webgpu' as const, effectiveModelId: activeSpec.id };
          }
        } catch (err) {
          webgpuFailedModels.add(activeSpec.id);
          console.warn(
            `[AutoSpatializer] WebGPU ORT init failed for ${activeSpec.id}, falling back to WASM:`,
            err,
          );
        }
      }

      const session = await ort.InferenceSession.create(modelBytes, {
        ...baseOptions,
        executionProviders: ['wasm'],
      });
      modelStatus = { state: 'ready', cached: true, backend: 'wasm' };
      return { session, backend: 'wasm' as const, effectiveModelId: activeSpec.id };
    } finally {
      traceEnd(sessSpan);
    }
  })().catch((err) => {
    const message = err instanceof Error ? err.message : String(err);
    modelStatus = { state: 'error', error: message };
    sessionPromise = null;
    loadedDepthKey = null;
    throw err;
  });

  return sessionPromise;
}

async function dataUrlToBlob(imageDataUrl: string): Promise<Blob> {
  if (imageDataUrl.startsWith('data:')) {
    const marker = ';base64,';
    const idx = imageDataUrl.indexOf(marker);
    if (idx > 5) {
      const mime = imageDataUrl.slice(5, idx) || 'image/jpeg';
      const bytes = base64ToUint8(imageDataUrl.slice(idx + marker.length));
      return new Blob([bytes as BlobPart], { type: mime });
    }
  }
  const response = await fetch(imageDataUrl);
  return response.blob();
}

async function decodeImageDataUrl(
  imageDataUrl: string,
  maxDim: number,
): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
  const blob = await dataUrlToBlob(imageDataUrl);
  const bitmap = await createImageBitmap(blob);
  try {
    const dims = computeModelDimensions(bitmap.width, bitmap.height, maxDim);
    if (!decodeCanvas || !decodeCtx) {
      decodeCanvas = new OffscreenCanvas(dims.width, dims.height);
      decodeCtx = decodeCanvas.getContext('2d', { willReadFrequently: true });
    } else {
      if (decodeCanvas.width !== dims.width) decodeCanvas.width = dims.width;
      if (decodeCanvas.height !== dims.height) decodeCanvas.height = dims.height;
    }
    if (!decodeCtx) {
      throw new Error('Failed to obtain OffscreenCanvas 2D context');
    }
    decodeCtx.drawImage(bitmap, 0, 0, dims.width, dims.height);
    const imageData = decodeCtx.getImageData(0, 0, dims.width, dims.height);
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
  depthModel?: DepthModelId,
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
    const inferSpan = traceStart('AS:ort.estimateDepth', 'AutoSpatializer: Inference');
    let cacheHit = false;
    let activeBackend: 'webgpu' | 'wasm' = 'wasm';
    let effectiveMaxDim = maxDim;
    const modelId = depthModel ?? DEFAULT_DEPTH_MODEL_ID;
    try {
      const { session, backend, effectiveModelId } = await getSession(modelBaseUrl, modelId);
      activeBackend = backend;
      const existingTemporal = isVideo ? temporalStates.get(sessionId) : null;
      effectiveMaxDim = resolveEffectiveMaxDim(maxDim, backend, isVideo);
      const cacheKey = isVideo
        ? null
        : [effectiveModelId, backend, effectiveMaxDim, imageDataUrl.length, hashDataUrl(imageDataUrl)].join(
            ':',
          );
      if (cacheKey) {
        const hit = staticDepthCache.get(cacheKey);
        if (hit) {
          cacheHit = true;
          staticDepthCache.delete(cacheKey);
          staticDepthCache.set(cacheKey, hit);
          modelStatus = {
            state: 'ready',
            cached: true,
            backend,
            lastInferenceMs: 0,
          };
          return {
            requestId,
            sessionId,
            width: hit.width,
            height: hit.height,
            depthBase64: hit.depthBase64,
            depth16Base64: hit.depth16Base64,
            inferenceMs: 0,
            backend,
          };
        }
      }

      const decodeSpan = traceStart('AS:ort.decodeImage', 'AutoSpatializer: Inference');
      let rgba: Uint8ClampedArray | null = null;
      let width: number;
      let height: number;
      let curRgb: Uint8Array;
      const hasRawRgb = Boolean(payload.rawRgbBase64 && payload.rawWidth && payload.rawHeight);
      if (hasRawRgb && payload.rawRgbBase64 && payload.rawWidth && payload.rawHeight) {
        const rawBytes = base64ToUint8(payload.rawRgbBase64, reusableRawRgbDecodeBuf ?? undefined);
        if (!reusableRawRgbDecodeBuf || rawBytes.buffer !== reusableRawRgbDecodeBuf.buffer) {
          reusableRawRgbDecodeBuf = rawBytes;
        }
        const target = computeModelDimensions(payload.rawWidth, payload.rawHeight, effectiveMaxDim);
        width = target.width;
        height = target.height;
        const rgbLen = width * height * 3;
        if (payload.rawWidth === width && payload.rawHeight === height && rawBytes.length >= rgbLen) {
          curRgb = rawBytes.length === rgbLen ? rawBytes : rawBytes.subarray(0, rgbLen);
        } else {
          if (!reusableRgbBuf || reusableRgbBuf.length !== rgbLen) {
            reusableRgbBuf = new Uint8Array(rgbLen);
          }
          curRgb = resizeRgbU8(rawBytes, payload.rawWidth, payload.rawHeight, width, height, reusableRgbBuf);
        }
      } else {
        const decoded = await decodeImageDataUrl(imageDataUrl, effectiveMaxDim);
        rgba = decoded.rgba;
        width = decoded.width;
        height = decoded.height;
        const rgbLen = width * height * 3;
        if (!reusableRgbBuf || reusableRgbBuf.length !== rgbLen) {
          reusableRgbBuf = new Uint8Array(rgbLen);
        }
        curRgb = extractRgbU8(rgba, width, height, reusableRgbBuf);
      }
      const pixelCount = width * height;
      let prevState: TemporalDepthState | null = isVideo ? (existingTemporal ?? null) : null;
      if (prevState && (prevState.width !== width || prevState.height !== height)) {
        prevState = {
          width,
          height,
          smoothed: resizeFloat32Bilinear(
            prevState.smoothed,
            prevState.width,
            prevState.height,
            width,
            height,
          ),
          lo: prevState.lo,
          hi: prevState.hi,
          medNorm: prevState.medNorm,
          iqrNorm: prevState.iqrNorm,
          floorZ: prevState.floorZ,
          subtitleDepth: prevState.subtitleDepth,
          rgb:
            prevState.rgb && prevState.rgb.length === prevState.width * prevState.height * 3
              ? resizeRgbU8(prevState.rgb, prevState.width, prevState.height, width, height)
              : undefined,
        };
      }
      const rgbStats =
        isVideo && prevState?.rgb && prevState.rgb.length === pixelCount * 3
          ? computeRgbSceneStats(curRgb, prevState.rgb)
          : { meanDiff: 0, changedFrac: 0 };
      const P = DEPTH_INFERENCE_PIPELINE_CONFIG;
      const prevMeta = isVideo ? lastVideoFrameMeta.get(sessionId) : undefined;
      if (
        isVideo &&
        prevState &&
        prevMeta &&
        prevMeta.settled &&
        prevMeta.width === width &&
        prevMeta.height === height &&
        prevMeta.consecutiveSkips < P.maxConsecutiveStaticSkips &&
        rgbStats.meanDiff <= P.staticSkipMaxMeanDiff &&
        rgbStats.changedFrac === 0
      ) {
        prevMeta.consecutiveSkips++;
        traceEnd(decodeSpan);
        return {
          requestId,
          sessionId,
          width,
          height,
          depthBase64: '',
          inferenceMs: 0,
          backend: prevMeta.backend,
          unchanged: true,
        };
      }
      const activeBounds = detectLetterboxBounds(curRgb, width, height);
      const spec = getDepthModelSpec(effectiveModelId);
      const activeW = activeBounds.right - activeBounds.left;
      const activeH = activeBounds.bottom - activeBounds.top;
      const activeDims = activeBounds.hasBars
        ? computeModelDimensions(activeW, activeH, effectiveMaxDim)
        : { width, height };
      const inferW = spec.fixedInputSize ?? activeDims.width;
      const inferH = spec.fixedInputSize ?? activeDims.height;
      let inferRgb: Uint8Array | null = null;
      let inferRgba: Uint8ClampedArray | null = null;
      let fusedRawRgbSharpen = false;
      if (hasRawRgb) {
        if (activeBounds.hasBars) {
          const activeRgb = cropRgbU8(curRgb, width, activeBounds.left, activeBounds.top, activeW, activeH);
          inferRgb = resizeRgbU8(activeRgb, activeW, activeH, inferW, inferH);
          preSharpenRgbInPlace(inferRgb, inferW, inferH, P.preSharpenStrength);
        } else if (inferW === width && inferH === height) {
          fusedRawRgbSharpen = true;
        } else {
          const sharpLen = width * height * 3;
          if (!reusableSharpRgbBuf || reusableSharpRgbBuf.length !== sharpLen) {
            reusableSharpRgbBuf = new Uint8Array(sharpLen);
          }
          reusableSharpRgbBuf.set(curRgb);
          preSharpenRgbInPlace(reusableSharpRgbBuf, width, height, P.preSharpenStrength);
          inferRgb = resizeRgbU8(reusableSharpRgbBuf, width, height, inferW, inferH);
        }
      } else if (rgba) {
        inferRgba = rgba;
        if (activeBounds.hasBars) {
          const activeRgb = cropRgbU8(curRgb, width, activeBounds.left, activeBounds.top, activeW, activeH);
          inferRgb = resizeRgbU8(activeRgb, activeW, activeH, inferW, inferH);
          preSharpenRgbInPlace(inferRgb, inferW, inferH, P.preSharpenStrength);
          inferRgba = null;
        } else {
          preSharpenRgbaInPlace(rgba, width, height, P.preSharpenStrength);
          if (inferW !== width || inferH !== height) {
            const scaledRgb = resizeRgbU8(extractRgbU8(rgba, width, height), width, height, inferW, inferH);
            inferRgb = scaledRgb;
            inferRgba = null;
          }
        }
      }
      traceEnd(decodeSpan);

      const inferPixels = inferW * inferH;
      const needed = 3 * inferPixels;
      if (!reusableInputBuf || reusableInputBuf.length < needed) {
        reusableInputBuf = new Float32Array(needed);
      }
      const nchwSpan = traceStart('AS:ort.rgbaToNchw', 'AutoSpatializer: Inference');
      const inputData = fusedRawRgbSharpen
        ? spec.inputNorm === 'zero-one'
          ? preSharpenRgbToNchwUnitFloat32(curRgb, inferW, inferH, P.preSharpenStrength, reusableInputBuf)
          : preSharpenRgbToNchwFloat32(curRgb, inferW, inferH, P.preSharpenStrength, reusableInputBuf)
        : inferRgb
          ? spec.inputNorm === 'zero-one'
            ? rgbToNchwUnitFloat32(inferRgb, inferW, inferH, reusableInputBuf)
            : rgbToNchwFloat32(inferRgb, inferW, inferH, reusableInputBuf)
          : spec.inputNorm === 'zero-one'
            ? rgbaToNchwUnitFloat32(inferRgba!, inferW, inferH, reusableInputBuf)
            : rgbaToNchwFloat32(inferRgba!, inferW, inferH, reusableInputBuf);
      traceEnd(nchwSpan);

      const hardRgbCut =
        rgbStats.meanDiff > P.hardCutMeanDiffMin || rgbStats.changedFrac > P.hardCutChangedFracMin;

      // Optional experimental Depth Anything V3 S=2 cross-frame attention ([1, 2, 3, H, W]):
      // strictly opt-in (`temporalMultiFrame === true`) and restricted to low-motion shots
      // so DA3 cross-view attention never projects residual silhouettes onto moving subjects.
      const prevMf = isVideo ? multiFrameStates.get(sessionId) : undefined;
      const canTryMultiFrame = Boolean(
        isVideo &&
          activeBackend === 'webgpu' &&
          spec.inputRank === 5 &&
          !spec.fixedInputSize &&
          !activeBounds.hasBars &&
          payload.temporalMultiFrame === true &&
          !multiFrameUnsupportedModels.has(spec.id) &&
          !hardRgbCut &&
          rgbStats.meanDiff < P.multiFrameMaxMeanDiff &&
          rgbStats.changedFrac < P.multiFrameMaxChangedFrac &&
          prevMf &&
          !prevMf.disabledForSession &&
          prevMf.fastSingleCount >= 1 &&
          prevMf.width === width &&
          prevMf.height === height &&
          prevMf.nchw.length === needed,
      );

      let usedMultiFrame = false;
      let inputTensor: ort.Tensor;
      let numTokensTensor: ort.Tensor | undefined;
      if (canTryMultiFrame && prevMf) {
        const mfNeeded = needed * 2;
        if (!reusableMultiFrameBuf || reusableMultiFrameBuf.length < mfNeeded) {
          reusableMultiFrameBuf = new Float32Array(mfNeeded);
        }
        const mfView = reusableMultiFrameBuf.subarray(0, mfNeeded);
        mfView.set(prevMf.nchw, 0);
        mfView.set(inputData, needed);
        inputTensor = new ort.Tensor('float32', mfView, [1, 2, 3, inferH, inferW]);
        usedMultiFrame = true;
      } else {
        const inputDims = spec.inputRank === 5 ? [1, 1, 3, inferH, inferW] : [1, 3, inferH, inferW];
        inputTensor = new ort.Tensor('float32', inputData, inputDims);
      }
      const isMoge2 = spec.modelKind === 'moge2';
      if (isMoge2) {
        const tokens = isVideo ? P.mogeVideoTokens : P.mogeImageTokens;
        numTokensTensor = new ort.Tensor('int64', BigInt64Array.from([tokens]), []);
      }
      const inputName = session.inputNames[0] ?? 'pixel_values';
      const outputName = isMoge2
        ? 'points'
        : session.outputNames.includes('predicted_depth')
          ? 'predicted_depth'
          : (session.outputNames[0] ?? 'predicted_depth');
      const requestedOutputs = isMoge2 ? ['points', 'mask'] : [outputName];
      const buildFeeds = (inKey: string): Record<string, ort.Tensor> =>
        isMoge2 && numTokensTensor
          ? { [inKey]: inputTensor, num_tokens: numTokensTensor }
          : { [inKey]: inputTensor };

      let outputs: Record<string, ort.Tensor>;
      let outTensor: ort.Tensor | undefined;
      let maskTensor: ort.Tensor | undefined;
      let depthU8: Uint8Array;
      let depth16: Uint8Array;
      let sceneCut = false;
      let runElapsedMs = 0;
      try {
        const runSpan = traceStart('AS:ort.sessionRun', 'AutoSpatializer: Inference');
        const runT0 = performance.now();
        try {
          try {
            outputs = await session.run(buildFeeds(inputName), requestedOutputs);
          } catch (err) {
            if (usedMultiFrame) {
              // Some community V3 exports fix num_images=1; fall back transparently to S=1.
              multiFrameUnsupportedModels.add(spec.id);
              usedMultiFrame = false;
              (inputTensor as { dispose?: () => void }).dispose?.();
              inputTensor = new ort.Tensor('float32', inputData, [1, 1, 3, inferH, inferW]);
              outputs = await session.run({ [inputName]: inputTensor }, [outputName]);
            } else if (backend === 'webgpu' && !webgpuFailedModels.has(spec.id)) {
              console.warn(
                `[AutoSpatializer] WebGPU inference failed for ${spec.id}; retrying on WASM:`,
                err,
              );
              webgpuFailedModels.add(spec.id);
              sessionPromise = null;
              loadedDepthKey = null;
              const fallback = await getSession(modelBaseUrl, modelId);
              activeBackend = fallback.backend;
              const fbIn = fallback.session.inputNames[0] ?? inputName;
              const fbOuts = isMoge2
                ? ['points', 'mask']
                : [
                    fallback.session.outputNames.includes('predicted_depth')
                      ? 'predicted_depth'
                      : (fallback.session.outputNames[0] ?? outputName),
                  ];
              outputs = await fallback.session.run(buildFeeds(fbIn), fbOuts);
            } else {
              throw err;
            }
          }
        } finally {
          runElapsedMs = performance.now() - runT0;
          if (runSpan) {
            traceEnd(runSpan, [
              ['backend', activeBackend],
              ['width', width],
              ['height', height],
              ['multiFrame', usedMultiFrame],
            ]);
          }
        }

        const outName = isMoge2
          ? 'points'
          : activeBackend === backend
            ? outputName
            : (await getSession(modelBaseUrl, modelId)).session.outputNames.includes('predicted_depth')
              ? 'predicted_depth'
              : ((await getSession(modelBaseUrl, modelId)).session.outputNames[0] ?? outputName);
        outTensor = outputs[outName] ?? outputs[outputName];
        maskTensor = isMoge2 ? outputs.mask : undefined;
        if (!outTensor) {
          throw new Error(`Missing output tensor "${outName}"`);
        }

        const fullOutput = outTensor.data as Float32Array;
        let rawModelOutput: Float32Array;
        let validMask: Float32Array | undefined;
        if (isMoge2) {
          const zArr = new Float32Array(inferPixels);
          for (let i = 0; i < inferPixels; i++) {
            zArr[i] = fullOutput[i * 3 + 2];
          }
          const rawMask = maskTensor ? (maskTensor.data as Float32Array) : undefined;
          if (activeBounds.hasBars) {
            const activeZ = resizeFloat32Bilinear(zArr, inferW, inferH, activeW, activeH);
            rawModelOutput = scatterActiveFloat32ToFrame(
              activeZ,
              activeW,
              activeH,
              activeBounds,
              width,
              height,
            );
            if (rawMask) {
              const activeMask = resizeFloat32Bilinear(rawMask, inferW, inferH, activeW, activeH);
              validMask = scatterActiveFloat32ToFrame(
                activeMask,
                activeW,
                activeH,
                activeBounds,
                width,
                height,
              );
            }
          } else {
            rawModelOutput = zArr;
            validMask = rawMask;
          }
        } else {
          const curOut =
            usedMultiFrame && fullOutput.length >= inferPixels * 2
              ? fullOutput.subarray(inferPixels, inferPixels * 2)
              : fullOutput;
          if (activeBounds.hasBars) {
            const activeOut = resizeFloat32Bilinear(curOut, inferW, inferH, activeW, activeH);
            rawModelOutput = scatterActiveFloat32ToFrame(
              activeOut,
              activeW,
              activeH,
              activeBounds,
              width,
              height,
            );
          } else if (inferW !== width || inferH !== height) {
            rawModelOutput = resizeFloat32Bilinear(curOut, inferW, inferH, width, height);
          } else {
            rawModelOutput = curOut;
          }
        }
        // Depth Anything V3 & MoGe-2 predict positive ray depth z (smaller = closer); convert
        // to physically proportional optical disparity (1/z) with asymmetric floorZ damping.
        const floorState: LinearDepthFloorState = {
          prevFloorZ: isVideo ? prevState?.floorZ : undefined,
          skipDamping: !isVideo || hardRgbCut,
        };
        const rawDisparity =
          spec.outputKind === 'depth'
            ? convertLinearDepthToDisparity(rawModelOutput, pixelCount, undefined, floorState, validMask)
            : rawModelOutput;
        const emaAlpha = isVideo
          ? payload.comfortMode === false
            ? P.videoEmaAlphaStandard
            : P.videoEmaAlphaComfort
          : 0;
        let outReuse = sessionDepthScratch.get(sessionId);
        if (isVideo && (!outReuse || outReuse.pixelCount !== pixelCount)) {
          outReuse = {
            pixelCount,
            u8: new Uint8Array(pixelCount),
            u16: new Uint8Array(pixelCount * 2),
            smoothed: new Float32Array(pixelCount),
            rgb: new Uint8Array(pixelCount * 3),
          };
          sessionDepthScratch.set(sessionId, outReuse);
        }
        const preferDepth8 = Boolean(payload.preferDepth8 && isVideo);
        const needLegacyDepth8 = preferDepth8 || !isVideo || !existingTemporal || Boolean(imageDataUrl);
        const normSpan = traceStart('AS:ort.normalizeDepth', 'AutoSpatializer: Inference');
        const norm = normalizeDepthMap(rawDisparity, width, height, prevState, emaAlpha, {
          enhanceSubjects: true,
          motionAdaptive: isVideo,
          spatialSmooth: isVideo,
          rgb: curRgb,
          activeBounds: activeBounds.hasBars ? activeBounds : undefined,
          floorZ: floorState.outFloorZ,
          outDepthU8: isVideo ? outReuse?.u8 : undefined,
          outDepth16: isVideo ? outReuse?.u16 : undefined,
          outSmoothed: isVideo ? outReuse?.smoothed : undefined,
          outRgb: isVideo ? outReuse?.rgb : undefined,
          skipDepthU8: !needLegacyDepth8,
        });
        traceEnd(normSpan);
        depthU8 = norm.depthU8;
        depth16 = norm.depth16;
        sceneCut = norm.sceneCut;
        if (isVideo) {
          temporalStates.set(sessionId, norm.nextState);
          lastVideoFrameMeta.set(sessionId, {
            width,
            height,
            backend: activeBackend,
            settled: !sceneCut && rgbStats.meanDiff <= P.staticSkipPrevSettledMaxMeanDiff,
            consecutiveSkips: 0,
          });
          if (spec.inputRank === 5 && activeBackend === 'webgpu') {
            let mf = multiFrameStates.get(sessionId);
            if (!mf || mf.width !== width || mf.height !== height || mf.nchw.length !== needed) {
              mf = {
                width,
                height,
                nchw: new Float32Array(needed),
                fastSingleCount: 0,
                multiFrameMsWindow: [],
                disabledForSession: false,
              };
              multiFrameStates.set(sessionId, mf);
            }
            mf.nchw.set(inputData);
            if (usedMultiFrame) {
              mf.multiFrameMsWindow.push(runElapsedMs);
              if (mf.multiFrameMsWindow.length > P.multiFrameWindowSize) {
                mf.multiFrameMsWindow.shift();
              }
              if (mf.multiFrameMsWindow.length >= P.multiFrameWindowSize) {
                const avgMfMs =
                  mf.multiFrameMsWindow.reduce((sum, v) => sum + v, 0) / mf.multiFrameMsWindow.length;
                if (avgMfMs > P.multiFrameDisableAvgMs) {
                  mf.disabledForSession = true;
                }
              }
            } else if (runElapsedMs < P.multiFrameEnableSingleMaxMs) {
              mf.fastSingleCount = Math.min(P.multiFrameEnableStreakReq, mf.fastSingleCount + 1);
            } else {
              mf.fastSingleCount = 0;
            }
          }
        }
      } finally {
        (inputTensor as { dispose?: () => void }).dispose?.();
        (numTokensTensor as { dispose?: () => void } | undefined)?.dispose?.();
        (outTensor as { dispose?: () => void } | undefined)?.dispose?.();
        (maskTensor as { dispose?: () => void } | undefined)?.dispose?.();
      }

      const encSpan = traceStart('AS:ort.encodeDepthBase64', 'AutoSpatializer: Inference');
      const preferDepth8Out = Boolean(payload.preferDepth8 && isVideo);
      const needLegacyDepth8Out = preferDepth8Out || !isVideo || !existingTemporal || Boolean(imageDataUrl);
      const depthBase64 = needLegacyDepth8Out ? uint8ToBase64(depthU8) : '';
      const depth16Base64 = preferDepth8Out ? undefined : uint8ToBase64(depth16);
      traceEnd(encSpan);

      if (!isVideo && depth16Base64 !== undefined) {
        const activeKey = [
          effectiveModelId,
          activeBackend,
          effectiveMaxDim,
          imageDataUrl.length,
          hashDataUrl(imageDataUrl),
        ].join(':');
        staticDepthCache.delete(activeKey);
        staticDepthCache.set(activeKey, { width, height, depthBase64, depth16Base64 });
        if (staticDepthCache.size > MAX_STATIC_DEPTH_CACHE_ENTRIES) {
          const oldestKey = staticDepthCache.keys().next().value;
          if (oldestKey !== undefined) {
            staticDepthCache.delete(oldestKey);
          }
        }
      }

      const inferenceMs = Math.round(performance.now() - t0);
      const R = INFERENCE_RESOLUTION_CONFIG;
      const L = ADAPTIVE_LATENCY_CONFIG;
      if (isVideo && existingTemporal && activeBackend === 'webgpu') {
        // Keep WebGPU depth inference within WebXR headroom so compute dispatches
        // never starve the 90Hz WebXR render pass or trigger reprojection flicker.
        webgpuVideoMsWindow.push(inferenceMs);
        if (webgpuVideoMsWindow.length > L.webgpuWindowSize) {
          webgpuVideoMsWindow.shift();
        }
        const nowMs = performance.now();
        if (
          webgpuVideoMsWindow.length >= L.webgpuWindowSize &&
          nowMs - lastAdaptiveResizeAt >= L.webgpuCooldownMs
        ) {
          const avgMs = webgpuVideoMsWindow.reduce((sum, v) => sum + v, 0) / webgpuVideoMsWindow.length;
          if (avgMs > L.webgpuDowngradeAvgMs && adaptiveWebgpuVideoMaxDim > R.webgpuVideoMinMaxDim) {
            adaptiveWebgpuVideoMaxDim = Math.max(
              R.webgpuVideoMinMaxDim,
              adaptiveWebgpuVideoMaxDim - R.webgpuVideoStepPx,
            );
            webgpuVideoMsWindow.length = 0;
            lastAdaptiveResizeAt = nowMs;
          } else if (avgMs < L.webgpuUpgradeAvgMs && adaptiveWebgpuVideoMaxDim < R.webgpuVideoMaxMaxDim) {
            adaptiveWebgpuVideoMaxDim = Math.min(
              R.webgpuVideoMaxMaxDim,
              adaptiveWebgpuVideoMaxDim + R.webgpuVideoStepPx,
            );
            webgpuVideoMsWindow.length = 0;
            lastAdaptiveResizeAt = nowMs;
          }
        }
      } else if (isVideo && existingTemporal && activeBackend === 'wasm') {
        wasmVideoMsWindow.push(inferenceMs);
        if (wasmVideoMsWindow.length > L.wasmWindowSize) {
          wasmVideoMsWindow.shift();
        }
        const nowMs = performance.now();
        if (
          wasmVideoMsWindow.length >= L.wasmWindowSize &&
          nowMs - lastAdaptiveResizeAt >= L.wasmCooldownMs
        ) {
          const avgMs = wasmVideoMsWindow.reduce((sum, v) => sum + v, 0) / wasmVideoMsWindow.length;
          if (avgMs > L.wasmDowngradeAvgMs && adaptiveWasmVideoMaxDim > R.wasmVideoMinMaxDim) {
            adaptiveWasmVideoMaxDim = Math.max(
              R.wasmVideoMinMaxDim,
              adaptiveWasmVideoMaxDim - R.wasmVideoStepPx,
            );
            wasmVideoMsWindow.length = 0;
            lastAdaptiveResizeAt = nowMs;
          } else if (avgMs < L.wasmUpgradeAvgMs && adaptiveWasmVideoMaxDim < R.wasmVideoMaxMaxDim) {
            adaptiveWasmVideoMaxDim = Math.min(
              R.wasmVideoMaxMaxDim,
              adaptiveWasmVideoMaxDim + R.wasmVideoStepPx,
            );
            wasmVideoMsWindow.length = 0;
            lastAdaptiveResizeAt = nowMs;
          }
        }
      }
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
        depthBase64,
        depth16Base64,
        sceneCut,
        multiFrame: usedMultiFrame,
        inferenceMs,
        backend: activeBackend,
      };
    } finally {
      if (inferSpan) {
        traceEnd(inferSpan, [
          ['isVideo', isVideo],
          ['backend', activeBackend],
          ['cacheHit', cacheHit],
          ['effectiveMaxDim', effectiveMaxDim],
        ]);
      }
    }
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
  const tuneSpan = traceStart('AS:ort.tuneScene', 'AutoSpatializer: Inference');
  try {
    const depthU8 = base64ToUint8(payload.depthBase64);
    return await tuneWithGemmaOrFallback({
      imageDataUrl: payload.imageDataUrl,
      depthU8,
      width: payload.width,
      height: payload.height,
      title: payload.title,
      settings: payload.settings,
    });
  } finally {
    traceEnd(tuneSpan);
  }
}

async function getSrSession(
  requestedBaseUrl?: string,
  requestedSrModel?: SrModelId,
): Promise<{
  session: ort.InferenceSession;
  backend: 'webgpu' | 'wasm';
  spec: SrModelSpec;
}> {
  const srModel = requestedSrModel ?? DEFAULT_SR_MODEL_ID;
  const spec = getSrModelSpec(srModel);
  const baseUrl = requestedBaseUrl?.trim() || DEFAULT_SR_MODEL_BASE_URL;
  const srKey = `${spec.id}|${baseUrl}`;
  if (srSessionPromise && loadedSrKey === srKey) {
    return srSessionPromise;
  }

  loadedSrKey = srKey;
  staticSrCache.clear();
  srModelStatus = {
    state: 'downloading',
    downloadPercent: 0,
    downloadedMB: 0,
    totalMB: spec.approxMB,
  };

  srSessionPromise = (async () => {
    const sessSpan = traceStart('AS:ort.getSrSession', 'AutoSpatializer: Inference');
    const { modelBytes } = await loadSrModelFile(
      baseUrl,
      (progress) => {
        srModelStatus = {
          state: 'downloading',
          cached: false,
          downloadPercent: progress.percent,
          downloadedMB: Number((progress.downloadedBytes / (1024 * 1024)).toFixed(1)),
          totalMB: Number((progress.totalBytes / (1024 * 1024)).toFixed(1)),
        };
      },
      spec.id,
    );
    srModelStatus = { state: 'loading', cached: true };
    const srWebgpuKey = `sr:${spec.id}`;
    try {
      if (!webgpuFailedModels.has(srWebgpuKey) && 'gpu' in navigator) {
        try {
          const adapter = await (
            navigator as unknown as {
              gpu?: {
                requestAdapter: (opts?: {
                  powerPreference?: 'high-performance' | 'low-power';
                }) => Promise<{ features?: { has?: (feat: string) => boolean } } | null>;
              };
            }
          ).gpu?.requestAdapter({ powerPreference: 'high-performance' });
          const supportsF16 = Boolean(adapter?.features?.has?.('shader-f16'));
          if (adapter && supportsF16) {
            const session = await ort.InferenceSession.create(modelBytes, {
              graphOptimizationLevel: 'all',
              executionProviders: ['webgpu'],
            });
            srModelStatus = { state: 'ready', cached: true, backend: 'webgpu' };
            return { session, backend: 'webgpu' as const, spec };
          }
        } catch (err) {
          webgpuFailedModels.add(srWebgpuKey);
          console.warn(`[AutoSpatializer] WebGPU ${spec.shortLabel} init failed, falling back to WASM:`, err);
        }
      }

      const session = await ort.InferenceSession.create(modelBytes, {
        graphOptimizationLevel: 'all',
        executionProviders: ['wasm'],
      });
      srModelStatus = { state: 'ready', cached: true, backend: 'wasm' };
      return { session, backend: 'wasm' as const, spec };
    } finally {
      traceEnd(sessSpan);
    }
  })().catch((err) => {
    const message = err instanceof Error ? err.message : String(err);
    srModelStatus = { state: 'error', error: message };
    srSessionPromise = null;
    loadedSrKey = null;
    throw err;
  });

  return srSessionPromise;
}

async function rgbaToEncodedDataUrl(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  maxOutW = 1920,
  maxOutH = 1080,
): Promise<{ dataUrl: string; width: number; height: number }> {
  if (!srOutCanvas || !srOutCtx) {
    srOutCanvas = new OffscreenCanvas(width, height);
    srOutCtx = srOutCanvas.getContext('2d');
  } else {
    if (srOutCanvas.width !== width) srOutCanvas.width = width;
    if (srOutCanvas.height !== height) srOutCanvas.height = height;
  }
  if (!srOutCtx) {
    throw new Error('Failed to create OffscreenCanvas 2D context for SR output');
  }
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  srOutCtx.putImageData(imgData, 0, 0);

  // Downscale oversized 4x SR output cleanly to 1080p cap (cuts MV3 IPC bytes by ~44%)
  // and encode via WebP q=0.92 (fallback JPEG q=0.92) for ~35% smaller transfers.
  let encCanvas = srOutCanvas;
  let finalW = width;
  let finalH = height;
  if (width > maxOutW || height > maxOutH) {
    const scale = Math.min(maxOutW / width, maxOutH / height);
    finalW = Math.max(2, Math.round((width * scale) / 2) * 2);
    finalH = Math.max(2, Math.round((height * scale) / 2) * 2);
    const scaled = new OffscreenCanvas(finalW, finalH);
    const sctx = scaled.getContext('2d');
    if (sctx) {
      sctx.imageSmoothingEnabled = true;
      sctx.imageSmoothingQuality = 'high';
      sctx.drawImage(srOutCanvas, 0, 0, finalW, finalH);
      encCanvas = scaled;
    } else {
      finalW = width;
      finalH = height;
    }
  }
  let blob: Blob;
  try {
    blob = await encCanvas.convertToBlob({ type: 'image/webp', quality: 0.92 });
  } catch {
    blob = await encCanvas.convertToBlob({ type: 'image/jpeg', quality: 0.92 });
  }
  const mime = blob.type || 'image/webp';
  const bytes = new Uint8Array(await blob.arrayBuffer());
  return {
    dataUrl: `data:${mime};base64,${uint8ToBase64(bytes)}`,
    width: finalW,
    height: finalH,
  };
}

async function runSuperResolution(
  payload: SuperResolvePayload,
  srModelBaseUrl?: string,
  srModel?: SrModelId,
): Promise<SuperResolveResult> {
  const { requestId, imageDataUrl } = payload;
  const srModelId = srModel ?? DEFAULT_SR_MODEL_ID;
  const executeSr = async (): Promise<SuperResolveResult> => {
    const t0 = performance.now();
    const srSpan = traceStart('AS:ort.superResolve', 'AutoSpatializer: Inference');
    let activeBackend: 'webgpu' | 'wasm' = 'wasm';
    try {
      let { session, backend, spec } = await getSrSession(srModelBaseUrl, srModelId);
      activeBackend = backend;
      const plan = computeOptimalSrPlan(spec.scale, backend, payload.maxDim);
      const maxDim = plan.maxInputDim;
      const cacheKey = `${spec.id}:${backend}:${maxDim}:${imageDataUrl.length}:${hashDataUrl(imageDataUrl)}`;
      const cached = staticSrCache.get(cacheKey);
      if (cached) {
        staticSrCache.delete(cacheKey);
        staticSrCache.set(cacheKey, cached);
        return {
          requestId,
          dataUrl: cached.dataUrl,
          width: cached.width,
          height: cached.height,
          scale: spec.scale,
          modelLabel: spec.shortLabel,
          inferenceMs: 0,
          backend,
        };
      }

      const blob = await dataUrlToBlob(imageDataUrl);
      const bitmap = await createImageBitmap(blob);
      let srcW: number;
      let srcH: number;
      let rgba: Uint8ClampedArray;
      try {
        const dims = computeSrInputDimensions(bitmap.width, bitmap.height, maxDim);
        srcW = dims.width;
        srcH = dims.height;
        if (!decodeCanvas || !decodeCtx) {
          decodeCanvas = new OffscreenCanvas(srcW, srcH);
          decodeCtx = decodeCanvas.getContext('2d', { willReadFrequently: true });
        } else {
          if (decodeCanvas.width !== srcW) decodeCanvas.width = srcW;
          if (decodeCanvas.height !== srcH) decodeCanvas.height = srcH;
        }
        if (!decodeCtx) {
          throw new Error('Failed to create decode context for SR');
        }
        decodeCtx.drawImage(bitmap, 0, 0, srcW, srcH);
        rgba = decodeCtx.getImageData(0, 0, srcW, srcH).data;
      } finally {
        bitmap.close();
      }

      const tileSize = plan.tileSize;
      const overlap = plan.overlap;
      const tiles = planSrTiles(srcW, srcH, tileSize, overlap);

      let detectedScale: number = spec.scale;
      let accRgb: Float32Array | null = null;
      let accWeight: Float32Array | null = null;
      let singleOutRgba: Uint8ClampedArray | null = null;

      for (let ti = 0; ti < tiles.length; ti++) {
        const tile = tiles[ti];
        const tileRgba = tiles.length === 1 ? rgba : extractSrTileRgba(rgba, srcW, srcH, tile);
        const { paddedWidth, paddedHeight } = padDimensionsToMultiple(
          tile.width,
          tile.height,
          spec.padMultiple,
        );
        const needed = 3 * paddedWidth * paddedHeight;
        if (!reusableSrInputBuf || reusableSrInputBuf.length < needed) {
          reusableSrInputBuf = new Float32Array(needed);
        }
        const inputData = rgbaToSwin2SrNchw(
          tileRgba,
          tile.width,
          tile.height,
          paddedWidth,
          paddedHeight,
          reusableSrInputBuf,
        );
        const inputTensor = new ort.Tensor('float32', inputData, [1, 3, paddedHeight, paddedWidth]);
        const inputName = session.inputNames[0] ?? 'pixel_values';
        const outputName = session.outputNames[0] ?? 'reconstruction';

        let outputs: Record<string, ort.Tensor>;
        let outTensor: ort.Tensor | undefined;
        try {
          try {
            outputs = await session.run({ [inputName]: inputTensor });
          } catch (err) {
            if (activeBackend === 'webgpu') {
              srSessionPromise = null;
              loadedSrKey = null;
              webgpuFailedModels.add(`sr:${spec.id}`);
              const fb = await getSrSession(srModelBaseUrl, srModelId);
              session = fb.session;
              activeBackend = fb.backend;
              spec = fb.spec;
              outputs = await session.run({
                [session.inputNames[0] ?? inputName]: inputTensor,
              });
            } else {
              // Evict poisoned WASM session (e.g. upstream symbolic-dim shape mismatch).
              srSessionPromise = null;
              loadedSrKey = null;
              throw err;
            }
          }
          outTensor = outputs[outputName] ?? outputs[Object.keys(outputs)[0]];
          if (!outTensor) {
            throw new Error(`Missing output tensor from ${spec.shortLabel}`);
          }
          const outDims = outTensor.dims;
          const outPadH =
            outDims && outDims.length >= 4 && Number(outDims[2]) > 0
              ? Number(outDims[2])
              : paddedHeight * spec.scale;
          const outPadW =
            outDims && outDims.length >= 4 && Number(outDims[3]) > 0
              ? Number(outDims[3])
              : paddedWidth * spec.scale;
          detectedScale = Math.max(1, Math.round(outPadW / Math.max(1, paddedWidth)));
          const tileOutW = tile.width * detectedScale;
          const tileOutH = tile.height * detectedScale;
          const tileOutRgba = swin2SrNchwToRgba(
            outTensor.data as Float32Array,
            outPadW,
            outPadH,
            tileOutW,
            tileOutH,
          );
          if (tiles.length === 1) {
            singleOutRgba = tileOutRgba;
          } else {
            const fullOutW = srcW * detectedScale;
            const fullOutH = srcH * detectedScale;
            if (!accRgb || !accWeight) {
              accRgb = new Float32Array(fullOutW * fullOutH * 3);
              accWeight = new Float32Array(fullOutW * fullOutH);
            }
            blendSrTileIntoAccumulator(
              accRgb,
              accWeight,
              fullOutW,
              fullOutH,
              tileOutRgba,
              tileOutW,
              tileOutH,
              tile.x * detectedScale,
              tile.y * detectedScale,
              overlap * detectedScale,
            );
          }
        } finally {
          (inputTensor as { dispose?: () => void }).dispose?.();
          (outTensor as { dispose?: () => void } | undefined)?.dispose?.();
        }
      }

      const outW = srcW * detectedScale;
      const outH = srcH * detectedScale;
      const outRgba = singleOutRgba ?? finalizeSrAccumulatorToRgba(accRgb!, accWeight!, outW, outH);
      // Tame GAN overshoot ringing on Real-ESRGAN while preserving crisp recovered edges.
      if (spec.id === 'realesr-general-x4v3') {
        applySoftAntiRingingClamp(outRgba, outW, outH, rgba, srcW, srcH, 20);
      }
      const encoded = await rgbaToEncodedDataUrl(outRgba, outW, outH, plan.maxOutputW, plan.maxOutputH);
      staticSrCache.delete(cacheKey);
      staticSrCache.set(cacheKey, {
        width: encoded.width,
        height: encoded.height,
        dataUrl: encoded.dataUrl,
      });
      if (staticSrCache.size > MAX_STATIC_SR_CACHE_ENTRIES) {
        const oldest = staticSrCache.keys().next().value;
        if (oldest !== undefined) staticSrCache.delete(oldest);
      }
      const inferenceMs = Math.round(performance.now() - t0);
      srModelStatus = {
        state: 'ready',
        cached: true,
        backend: activeBackend,
        lastInferenceMs: inferenceMs,
      };
      return {
        requestId,
        dataUrl: encoded.dataUrl,
        width: encoded.width,
        height: encoded.height,
        scale: detectedScale,
        modelLabel: spec.shortLabel,
        inferenceMs,
        backend: activeBackend,
      };
    } finally {
      traceEnd(srSpan, srSpan ? [['backend', activeBackend]] : undefined);
    }
  };

  try {
    const runPromise = inferQueue.then(executeSr, executeSr);
    inferQueue = runPromise.then(
      () => undefined,
      () => undefined,
    );
    return await runPromise;
  } catch (err) {
    return {
      requestId,
      dataUrl: '',
      width: 0,
      height: 0,
      inferenceMs: 0,
      backend: srModelStatus.backend ?? 'wasm',
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

async function handleGetSrModelStatus(srModelBaseUrl?: string, srModel?: SrModelId): Promise<ModelStatus> {
  const spec = getSrModelSpec(srModel);
  const key = `${spec.id}|${srModelBaseUrl?.trim() || DEFAULT_SR_MODEL_BASE_URL}`;
  if (loadedSrKey !== key || srModelStatus.state === 'idle' || srModelStatus.state === 'error') {
    const cached = await isSrModelCached(srModelBaseUrl, spec.id);
    if (loadedSrKey !== key && srModelStatus.state === 'ready') {
      return { state: 'idle', cached };
    }
    return { ...srModelStatus, cached };
  }
  return srModelStatus;
}

async function handleGetModelStatus(modelBaseUrl?: string, depthModel?: DepthModelId): Promise<ModelStatus> {
  const spec = getDepthModelSpec(depthModel);
  const key = `${spec.id}|${modelBaseUrl?.trim() || DEFAULT_MODEL_BASE_URL}`;
  if (loadedDepthKey !== key || modelStatus.state === 'idle' || modelStatus.state === 'error') {
    const cached = await isModelCached(modelBaseUrl, spec.id);
    if (loadedDepthKey !== key && modelStatus.state === 'ready') {
      return { state: 'idle', cached };
    }
    return { ...modelStatus, cached };
  }
  return modelStatus;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.target !== 'offscreen') {
    return false;
  }

  if (typeof message.perfettoTracing === 'boolean') {
    setPerfTracingEnabled(message.perfettoTracing);
  }

  const modelBaseUrl = typeof message.modelBaseUrl === 'string' ? message.modelBaseUrl : undefined;
  const srModelBaseUrl = typeof message.srModelBaseUrl === 'string' ? message.srModelBaseUrl : undefined;
  const depthModel =
    typeof message.depthModel === 'string' ? (message.depthModel as DepthModelId) : undefined;
  const srModel = typeof message.srModel === 'string' ? (message.srModel as SrModelId) : undefined;

  if (message.type === 'ESTIMATE_DEPTH') {
    void runDepthInference(message.payload as DepthEstimatePayload, modelBaseUrl, depthModel).then(
      sendResponse,
    );
    return true;
  }

  if (message.type === 'TUNE_SCENE') {
    void runSceneTuning(message.payload as TuneScenePayload).then(sendResponse);
    return true;
  }

  if (message.type === 'SUPER_RESOLVE_FRAME') {
    void runSuperResolution(message.payload as SuperResolvePayload, srModelBaseUrl, srModel).then(
      sendResponse,
    );
    return true;
  }

  if (message.type === 'PRELOAD_SR_MODEL') {
    void getSrSession(srModelBaseUrl, srModel)
      .then(() => handleGetSrModelStatus(srModelBaseUrl, srModel))
      .then(sendResponse)
      .catch(() => handleGetSrModelStatus(srModelBaseUrl, srModel).then(sendResponse));
    return true;
  }

  if (message.type === 'GET_SR_MODEL_STATUS') {
    void handleGetSrModelStatus(srModelBaseUrl, srModel).then(sendResponse);
    return true;
  }

  if (message.type === 'PRELOAD_MODEL') {
    void getSession(modelBaseUrl, depthModel)
      .then(() => handleGetModelStatus(modelBaseUrl, depthModel))
      .then(sendResponse)
      .catch(() => handleGetModelStatus(modelBaseUrl, depthModel).then(sendResponse));
    return true;
  }

  if (message.type === 'CLEAR_MODEL_CACHE') {
    sessionPromise = null;
    loadedDepthKey = null;
    srSessionPromise = null;
    loadedSrKey = null;
    temporalStates.clear();
    sessionDepthScratch.clear();
    lastVideoFrameMeta.clear();
    multiFrameStates.clear();
    staticDepthCache.clear();
    staticSrCache.clear();
    void clearModelCache().then(() => {
      modelStatus = { state: 'idle', cached: false };
      srModelStatus = { state: 'idle', cached: false };
      sendResponse(modelStatus);
    });
    return true;
  }

  if (message.type === 'RELEASE_SESSION') {
    const sid = String(message.sessionId ?? '');
    temporalStates.delete(sid);
    sessionDepthScratch.delete(sid);
    lastVideoFrameMeta.delete(sid);
    multiFrameStates.delete(sid);
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === 'GET_MODEL_STATUS') {
    void handleGetModelStatus(modelBaseUrl, depthModel).then(sendResponse);
    return true;
  }

  return false;
});
