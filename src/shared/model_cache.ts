import { isSafeEndpointUrl } from './security';
import type { DepthModelId, ModelStatus, SrModelId } from './types';

export interface DepthModelSpec {
  id: DepthModelId;
  label: string;
  shortLabel: string;
  familyLabel: string;
  baseUrl: string;
  graphFile: string;
  dataFile: string;
  approxMB: number;
  /** Tensor rank expected by the ONNX model: 4 = [1,3,H,W] (V2), 5 = [1,1,3,H,W] (V3). */
  inputRank: 4 | 5;
  /**
   * Output polarity: 'disparity' = larger is closer (V2);
   * 'depth' = positive ray depth z where smaller is closer (V3 -> 1/z).
   */
  outputKind: 'disparity' | 'depth';
  /** Whether the ONNX graph contains FP16 WebGPU ops requiring adapter `shader-f16`. */
  requiresWebGpuF16?: boolean;
}

export interface SrModelSpec {
  id: SrModelId;
  label: string;
  shortLabel: string;
  baseUrl: string;
  file: string;
  scale: 2 | 4;
  padMultiple: number;
  approxMB: number;
}

export const DEFAULT_DEPTH_MODEL_ID: DepthModelId = 'v3-small';
export const DEFAULT_SR_MODEL_ID: SrModelId = 'swin2sr-realworld-4x';

export const DEPTH_MODEL_CATALOG: Record<DepthModelId, DepthModelSpec> = {
  'v3-small': {
    id: 'v3-small',
    label: 'Depth Anything V3 Small (FP32 · Best Live VR · ~101 MB)',
    shortLabel: 'V3-Small',
    familyLabel: 'Depth Anything V3',
    baseUrl: 'https://huggingface.co/onnx-community/depth-anything-v3-small/resolve/main/onnx',
    graphFile: 'model.onnx',
    dataFile: 'model.onnx_data',
    approxMB: 100.5,
    inputRank: 5,
    outputKind: 'depth',
  },
  'v3-small-fp16': {
    id: 'v3-small-fp16',
    label: 'Depth Anything V3 Small (FP16 · Fast WebGPU · ~51 MB)',
    shortLabel: 'V3-Small FP16',
    familyLabel: 'Depth Anything V3',
    baseUrl: 'https://huggingface.co/en970/depth-anything-v3-small-onnx/resolve/main/onnx',
    graphFile: 'model_fp16.onnx',
    dataFile: '',
    approxMB: 50.5,
    inputRank: 5,
    outputKind: 'depth',
    requiresWebGpuF16: true,
  },
  'v3-small-q8': {
    id: 'v3-small-q8',
    label: 'Depth Anything V3 Small (INT8 · Fast CPU/WASM · ~28 MB)',
    shortLabel: 'V3-Small Q8',
    familyLabel: 'Depth Anything V3',
    baseUrl: 'https://huggingface.co/en970/depth-anything-v3-small-onnx/resolve/main/onnx',
    graphFile: 'model_quantized.onnx',
    dataFile: '',
    approxMB: 27.6,
    inputRank: 5,
    outputKind: 'depth',
  },
  'v3-base': {
    id: 'v3-base',
    label: 'Depth Anything V3 Base (FP32 · Ultra 3D · ~394 MB)',
    shortLabel: 'V3-Base',
    familyLabel: 'Depth Anything V3',
    baseUrl: 'https://huggingface.co/onnx-community/depth-anything-v3-base/resolve/main/onnx',
    graphFile: 'model.onnx',
    dataFile: 'model.onnx_data',
    approxMB: 393.6,
    inputRank: 5,
    outputKind: 'depth',
  },
  'v2-small-q4': {
    id: 'v2-small-q4',
    label: 'Depth Anything V2 Small (Q4 · Fast · ~26 MB)',
    shortLabel: 'V2-Small Q4',
    familyLabel: 'Depth Anything V2',
    baseUrl: 'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/onnx',
    graphFile: 'model_q4.onnx',
    dataFile: 'model_q4.onnx_data',
    approxMB: 26.3,
    inputRank: 4,
    outputKind: 'disparity',
  },
  'v2-small-fp16': {
    id: 'v2-small-fp16',
    label: 'Depth Anything V2 Small (FP16 · Crisp · ~48 MB)',
    shortLabel: 'V2-Small FP16',
    familyLabel: 'Depth Anything V2',
    baseUrl: 'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/onnx',
    graphFile: 'model_fp16.onnx',
    dataFile: 'model_fp16.onnx_data',
    approxMB: 48.2,
    inputRank: 4,
    outputKind: 'disparity',
    requiresWebGpuF16: true,
  },
  'v2-base-q4f16': {
    id: 'v2-base-q4f16',
    label: 'Depth Anything V2 Base (Q4F16 · High · ~72 MB)',
    shortLabel: 'V2-Base Q4F16',
    familyLabel: 'Depth Anything V2',
    baseUrl: 'https://huggingface.co/onnx-community/depth-anything-v2-base-ONNX/resolve/main/onnx',
    graphFile: 'model_q4f16.onnx',
    dataFile: 'model_q4f16.onnx_data',
    approxMB: 72.3,
    inputRank: 4,
    outputKind: 'disparity',
    requiresWebGpuF16: true,
  },
  'v2-base-fp16': {
    id: 'v2-base-fp16',
    label: 'Depth Anything V2 Base (FP16 · High VR · ~187 MB)',
    shortLabel: 'V2-Base FP16',
    familyLabel: 'Depth Anything V2',
    baseUrl: 'https://huggingface.co/onnx-community/depth-anything-v2-base-ONNX/resolve/main/onnx',
    graphFile: 'model_fp16.onnx',
    dataFile: 'model_fp16.onnx_data',
    approxMB: 187.4,
    inputRank: 4,
    outputKind: 'disparity',
    requiresWebGpuF16: true,
  },
  'v2-large-q4f16': {
    id: 'v2-large-q4f16',
    label: 'Depth Anything V2 Large (Q4F16 · Max 335M · ~231 MB)',
    shortLabel: 'V2-Large Q4F16',
    familyLabel: 'Depth Anything V2',
    baseUrl: 'https://huggingface.co/onnx-community/depth-anything-v2-large-ONNX/resolve/main/onnx',
    graphFile: 'model_q4f16.onnx',
    dataFile: 'model_q4f16.onnx_data',
    approxMB: 230.6,
    inputRank: 4,
    outputKind: 'disparity',
    requiresWebGpuF16: true,
  },
};

export const SR_MODEL_CATALOG: Record<SrModelId, SrModelSpec> = {
  'realesr-general-x4v3': {
    id: 'realesr-general-x4v3',
    label: 'Real-ESRGAN General 4x (Fast · ~4.9 MB)',
    shortLabel: 'Real-ESRGAN 4x',
    baseUrl: 'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main',
    file: 'realesr-general-x4v3.onnx',
    scale: 4,
    padMultiple: 4,
    approxMB: 4.9,
  },
  'apisr-2x': {
    id: 'apisr-2x',
    label: 'APISR RRDB-GAN 2x (FP16 · Real Video · ~8.6 MB)',
    shortLabel: 'APISR 2x',
    baseUrl: 'https://huggingface.co/Xenova/2x_APISR_RRDB_GAN_generator-onnx/resolve/main/onnx',
    file: 'model_fp16.onnx',
    scale: 2,
    padMultiple: 4,
    approxMB: 8.6,
  },
  'swin2sr-realworld-4x': {
    id: 'swin2sr-realworld-4x',
    label: 'Swin2SR RealWorld 4x BSRGAN (FP16 · ~27 MB)',
    shortLabel: 'Swin2SR 4x',
    baseUrl:
      'https://huggingface.co/onnx-community/swin2SR-realworld-sr-x4-64-bsrgan-psnr-ONNX/resolve/main/onnx',
    file: 'model_fp16.onnx',
    scale: 4,
    padMultiple: 8,
    approxMB: 27.0,
  },
  'swin2sr-classical-2x': {
    id: 'swin2sr-classical-2x',
    label: 'Swin2SR Classical 2x (FP16 · High Detail · ~31 MB)',
    shortLabel: 'Swin2SR 2x',
    baseUrl: 'https://huggingface.co/Xenova/swin2SR-classical-sr-x2-64/resolve/main/onnx',
    file: 'model_fp16.onnx',
    scale: 2,
    padMultiple: 8,
    approxMB: 30.9,
  },
  'swin2sr-light-2x': {
    id: 'swin2sr-light-2x',
    label: 'Swin2SR Lightweight 2x (FP16 · Fast · ~7.2 MB)',
    shortLabel: 'Swin2SR Lite',
    baseUrl: 'https://huggingface.co/Xenova/swin2SR-lightweight-x2-64/resolve/main/onnx',
    file: 'model_fp16.onnx',
    scale: 2,
    padMultiple: 8,
    approxMB: 7.2,
  },
};

export const DEFAULT_MODEL_BASE_URL = DEPTH_MODEL_CATALOG[DEFAULT_DEPTH_MODEL_ID].baseUrl;
export const DEFAULT_SR_MODEL_BASE_URL = SR_MODEL_CATALOG[DEFAULT_SR_MODEL_ID].baseUrl;

export const MODEL_FILES = {
  graph: 'model_q4.onnx',
  data: 'model_q4.onnx_data',
} as const;

export const SR_MODEL_FILE = 'model_fp16.onnx';

export const MODEL_CACHE_NAME = 'auto-spatializer-models-v1';
const MAX_MODEL_FILE_BYTES = 450 * 1024 * 1024;
const memoryModelCache = new Map<string, Uint8Array>();

export interface ModelDownloadProgress {
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
}

export function getDepthModelSpec(modelId?: DepthModelId | string): DepthModelSpec {
  if (modelId && modelId in DEPTH_MODEL_CATALOG) {
    return DEPTH_MODEL_CATALOG[modelId as DepthModelId];
  }
  return DEPTH_MODEL_CATALOG[DEFAULT_DEPTH_MODEL_ID];
}

/**
 * Selects the optimal depth model ID for the active GPU capabilities.
 * When using the default `v3-small` (FP32 ~101 MB) without a custom mirror on a WebGPU
 * GPU with `shader-f16` support (e.g. Steam Frame / modern desktop GPUs), transparently
 * promotes to `v3-small-fp16` (~51 MB, 2x lower VRAM bandwidth & ~1.5x faster live video
 * depth inference) unless `v3-small-fp16` previously failed on WebGPU.
 */
export function resolveOptimalDepthModelId(
  requestedId: DepthModelId | undefined,
  options: {
    requestedBaseUrl?: string;
    supportsWebGpuF16: boolean;
    failedModels?: ReadonlySet<string>;
  },
): DepthModelId {
  const baseId = getDepthModelSpec(requestedId).id;
  if (baseId !== 'v3-small' || !options.supportsWebGpuF16) {
    return baseId;
  }
  if (options.failedModels?.has('v3-small-fp16')) {
    return baseId;
  }
  const trimmedUrl = options.requestedBaseUrl?.trim().replace(/\/+$/, '');
  if (trimmedUrl && !BUILTIN_DEPTH_BASE_URLS.has(trimmedUrl)) {
    return baseId;
  }
  return 'v3-small-fp16';
}

export function getSrModelSpec(modelId?: SrModelId | string): SrModelSpec {
  if (modelId && modelId in SR_MODEL_CATALOG) {
    return SR_MODEL_CATALOG[modelId as SrModelId];
  }
  return SR_MODEL_CATALOG[DEFAULT_SR_MODEL_ID];
}

const BUILTIN_DEPTH_BASE_URLS = new Set(Object.values(DEPTH_MODEL_CATALOG).map((m) => m.baseUrl));
const BUILTIN_SR_BASE_URLS = new Set(Object.values(SR_MODEL_CATALOG).map((m) => m.baseUrl));

function resolveDepthRootUrl(
  baseUrl: string | undefined,
  spec: DepthModelSpec,
): {
  root: string;
  isCustomMirror: boolean;
} {
  const clean = (baseUrl || '').trim().replace(/\/+$/, '');
  if (!clean || BUILTIN_DEPTH_BASE_URLS.has(clean)) {
    return { root: spec.baseUrl, isCustomMirror: false };
  }
  if (isSafeEndpointUrl(clean)) {
    return { root: clean, isCustomMirror: true };
  }
  return { root: spec.baseUrl, isCustomMirror: false };
}

function resolveSrRootUrl(
  baseUrl: string | undefined,
  spec: SrModelSpec,
): {
  root: string;
  isCustomMirror: boolean;
} {
  const clean = (baseUrl || '').trim().replace(/\/+$/, '');
  if (!clean || BUILTIN_SR_BASE_URLS.has(clean)) {
    return { root: spec.baseUrl, isCustomMirror: false };
  }
  if (isSafeEndpointUrl(clean)) {
    return { root: clean, isCustomMirror: true };
  }
  return { root: spec.baseUrl, isCustomMirror: false };
}

export function getModelUrls(
  baseUrl?: string,
  modelId?: DepthModelId,
): {
  graphUrl: string;
  dataUrl: string;
  graphFile: string;
  dataFile: string;
  isCustomMirror: boolean;
} {
  // Preserve legacy 1-arg call behavior (model_q4.onnx) when caller passes an explicit
  // custom mirror URL without specifying a DepthModelId.
  const effectiveId =
    modelId ??
    (baseUrl && !BUILTIN_DEPTH_BASE_URLS.has(baseUrl.trim().replace(/\/+$/, ''))
      ? 'v2-small-q4'
      : DEFAULT_DEPTH_MODEL_ID);
  const spec = getDepthModelSpec(effectiveId);
  const { root, isCustomMirror } = resolveDepthRootUrl(baseUrl, spec);
  return {
    graphUrl: `${root}/${spec.graphFile}`,
    dataUrl: spec.dataFile ? `${root}/${spec.dataFile}` : '',
    graphFile: spec.graphFile,
    dataFile: spec.dataFile,
    isCustomMirror,
  };
}

export function getSrModelUrl(baseUrl?: string, modelId?: SrModelId): string {
  const spec = getSrModelSpec(modelId);
  const { root } = resolveSrRootUrl(baseUrl, spec);
  return `${root}/${spec.file}`;
}

export async function isSrModelCached(baseUrl?: string, modelId?: SrModelId): Promise<boolean> {
  const srUrl = getSrModelUrl(baseUrl, modelId);
  if (memoryModelCache.has(srUrl)) {
    return true;
  }
  const cache = await tryOpenCache();
  if (!cache) {
    return false;
  }
  try {
    return Boolean(await cache.match(srUrl));
  } catch {
    return false;
  }
}

export async function loadSrModelFile(
  baseUrl?: string,
  onProgress?: (progress: ModelDownloadProgress) => void,
  modelId?: SrModelId,
): Promise<{ modelBytes: Uint8Array; fromCache: boolean; spec: SrModelSpec }> {
  const spec = getSrModelSpec(modelId);
  const srUrl = getSrModelUrl(baseUrl, spec.id);
  const fromCache = await isSrModelCached(baseUrl, spec.id);
  const estBytes = Math.round(spec.approxMB * 1024 * 1024);
  const modelBytes = await fetchWithCache(srUrl, (loaded, total) => {
    const safeTotal = Math.max(1, total, loaded, estBytes);
    onProgress?.({
      downloadedBytes: loaded,
      totalBytes: safeTotal,
      percent: Math.min(100, Math.round((loaded / safeTotal) * 100)),
    });
  });
  return { modelBytes, fromCache, spec };
}

async function tryOpenCache(): Promise<Cache | null> {
  if (typeof caches === 'undefined') {
    return null;
  }
  try {
    return await caches.open(MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

export async function isModelCached(baseUrl?: string, modelId?: DepthModelId): Promise<boolean> {
  const { graphUrl, dataUrl } = getModelUrls(baseUrl, modelId);
  if (memoryModelCache.has(graphUrl) && (!dataUrl || memoryModelCache.has(dataUrl))) {
    return true;
  }
  const cache = await tryOpenCache();
  if (!cache) {
    return false;
  }
  try {
    if (!dataUrl) {
      return Boolean(await cache.match(graphUrl));
    }
    const [graphMatch, dataMatch] = await Promise.all([cache.match(graphUrl), cache.match(dataUrl)]);
    return Boolean(graphMatch && dataMatch);
  } catch {
    return false;
  }
}

export async function clearModelCache(): Promise<void> {
  memoryModelCache.clear();
  if (typeof caches === 'undefined') {
    return;
  }
  try {
    await caches.delete(MODEL_CACHE_NAME);
  } catch {
    // Ignore restricted/ephemeral CacheStorage errors (e.g. Incognito contexts).
  }
}

function concatChunks(chunks: Uint8Array[], totalLength: number): Uint8Array {
  const merged = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

export async function fetchWithCache(
  url: string,
  onProgress?: (loadedBytes: number, totalBytes: number) => void,
): Promise<Uint8Array> {
  const memHit = memoryModelCache.get(url);
  if (memHit) {
    onProgress?.(memHit.byteLength, memHit.byteLength);
    return new Uint8Array(memHit);
  }

  const cache = await tryOpenCache();

  if (cache) {
    try {
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        const bytes = new Uint8Array(buf);
        memoryModelCache.set(url, bytes);
        onProgress?.(bytes.byteLength, bytes.byteLength);
        return bytes;
      }
    } catch {
      // Ignore CacheStorage read errors and fetch fresh bytes.
    }
  }

  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} downloading ${url}`);
  }

  const headerTotal = Number(res.headers.get('content-length') ?? 0);
  let bytes: Uint8Array;

  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        loaded += value.byteLength;
        if (loaded > MAX_MODEL_FILE_BYTES) {
          await reader.cancel().catch(() => {});
          throw new Error('Model file exceeds maximum allowed size');
        }
        chunks.push(value);
        onProgress?.(loaded, Math.max(headerTotal, loaded));
      }
    }
    bytes = concatChunks(chunks, loaded);
  } else {
    bytes = new Uint8Array(await res.arrayBuffer());
    if (bytes.byteLength > MAX_MODEL_FILE_BYTES) {
      throw new Error('Model file exceeds maximum allowed size');
    }
    onProgress?.(bytes.byteLength, Math.max(headerTotal, bytes.byteLength));
  }

  if (bytes.byteLength === 0) {
    throw new Error(`Empty response body for ${url}`);
  }

  memoryModelCache.set(url, bytes);

  if (cache) {
    try {
      const cacheCopy = new Uint8Array(bytes);
      await cache.put(
        url,
        new Response(cacheCopy.buffer, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(bytes.byteLength),
          },
        }),
      );
    } catch {
      // Best-effort persistent cache: keep working via memoryModelCache in Incognito.
    }
  }

  return bytes;
}

async function fetchDepthPair(
  graphUrl: string,
  dataUrl: string,
  estDataBytes: number,
  onProgress?: (progress: ModelDownloadProgress) => void,
): Promise<{ modelBytes: Uint8Array; externalDataBytes: Uint8Array }> {
  if (!dataUrl) {
    const modelBytes = await fetchWithCache(graphUrl, (loaded, total) => {
      if (!onProgress) {
        return;
      }
      const safeTotal = Math.max(1, total, loaded, estDataBytes);
      onProgress({
        downloadedBytes: loaded,
        totalBytes: safeTotal,
        percent: Math.min(100, Math.round((loaded / safeTotal) * 100)),
      });
    });
    return { modelBytes, externalDataBytes: new Uint8Array(0) };
  }

  let graphLoaded = 0;
  let graphTotal = 160 * 1024;
  let dataLoaded = 0;
  let dataTotal = estDataBytes;

  const emitProgress = () => {
    if (!onProgress) {
      return;
    }
    const downloadedBytes = graphLoaded + dataLoaded;
    const totalBytes = Math.max(1, graphTotal + dataTotal, downloadedBytes);
    onProgress({
      downloadedBytes,
      totalBytes,
      percent: Math.min(100, Math.round((downloadedBytes / totalBytes) * 100)),
    });
  };

  const [modelBytes, externalDataBytes] = await Promise.all([
    fetchWithCache(graphUrl, (loaded, total) => {
      graphLoaded = loaded;
      graphTotal = Math.max(total, loaded);
      emitProgress();
    }),
    fetchWithCache(dataUrl, (loaded, total) => {
      dataLoaded = loaded;
      dataTotal = Math.max(total, loaded);
      emitProgress();
    }),
  ]);
  return { modelBytes, externalDataBytes };
}

export async function loadDepthModelFiles(
  baseUrl?: string,
  onProgress?: (progress: ModelDownloadProgress) => void,
  modelId?: DepthModelId,
): Promise<{
  modelBytes: Uint8Array;
  externalDataBytes: Uint8Array;
  externalDataName: string;
  fromCache: boolean;
}> {
  const resolved = getModelUrls(baseUrl, modelId);
  const spec = getDepthModelSpec(modelId);
  const fromCache = await isModelCached(baseUrl, modelId);
  const estDataBytes = Math.round(spec.approxMB * 1024 * 1024);

  try {
    const { modelBytes, externalDataBytes } = await fetchDepthPair(
      resolved.graphUrl,
      resolved.dataUrl,
      estDataBytes,
      onProgress,
    );
    return {
      modelBytes,
      externalDataBytes,
      externalDataName: resolved.dataFile,
      fromCache,
    };
  } catch (err) {
    // Custom local mirrors (such as offline E2E servers) may only host `model_q4.onnx`.
    // Gracefully fall back to `model_q4` on HTTP 404 for custom mirrors.
    const msg = err instanceof Error ? err.message : String(err);
    if (resolved.isCustomMirror && resolved.graphFile !== MODEL_FILES.graph && msg.includes('HTTP 404')) {
      const q4Resolved = getModelUrls(baseUrl, 'v2-small-q4');
      const q4Cached = await isModelCached(baseUrl, 'v2-small-q4');
      const { modelBytes, externalDataBytes } = await fetchDepthPair(
        q4Resolved.graphUrl,
        q4Resolved.dataUrl,
        26 * 1024 * 1024,
        onProgress,
      );
      return {
        modelBytes,
        externalDataBytes,
        externalDataName: q4Resolved.dataFile,
        fromCache: q4Cached,
      };
    }
    throw err;
  }
}

export function formatModelStatusLabel(
  status: ModelStatus | null | undefined,
  approxMB = DEPTH_MODEL_CATALOG[DEFAULT_DEPTH_MODEL_ID].approxMB,
): string {
  const sizeText = `~${approxMB >= 20 ? Math.round(approxMB) : approxMB.toFixed(1)} MB`;
  if (!status) {
    return `Not Downloaded (${sizeText})`;
  }
  switch (status.state) {
    case 'downloading': {
      const pct = status.downloadPercent ?? 0;
      if (status.downloadedMB !== undefined && status.totalMB !== undefined) {
        return `Downloading model... ${pct}% (${status.downloadedMB}/${status.totalMB} MB)`;
      }
      return `Downloading model... ${pct}%`;
    }
    case 'loading':
      return 'Initializing Depth Anything...';
    case 'ready': {
      const backend = status.backend === 'webgpu' ? 'WebGPU' : 'WASM';
      return status.lastInferenceMs !== undefined
        ? `${backend} · ${status.lastInferenceMs}ms`
        : `${backend} Ready`;
    }
    case 'error':
      return `Model Error: ${status.error ?? 'unknown'}`;
    default:
      return status.cached ? `Cached Locally (${sizeText})` : `Not Downloaded (${sizeText})`;
  }
}
