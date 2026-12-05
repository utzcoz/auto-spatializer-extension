import type { ModelStatus } from './types';

export const DEFAULT_MODEL_BASE_URL =
  'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/onnx';

export const MODEL_FILES = {
  graph: 'model_q4.onnx',
  data: 'model_q4.onnx_data',
} as const;

export const MODEL_CACHE_NAME = 'auto-spatializer-models-v1';

export interface ModelDownloadProgress {
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
}

function normalizeBaseUrl(baseUrl?: string): string {
  const clean = (baseUrl || '').trim().replace(/\/+$/, '');
  return clean || DEFAULT_MODEL_BASE_URL;
}

export function getModelUrls(baseUrl?: string): {
  graphUrl: string;
  dataUrl: string;
} {
  const root = normalizeBaseUrl(baseUrl);
  return {
    graphUrl: `${root}/${MODEL_FILES.graph}`,
    dataUrl: `${root}/${MODEL_FILES.data}`,
  };
}

export async function isModelCached(baseUrl?: string): Promise<boolean> {
  if (typeof caches === 'undefined') {
    return false;
  }
  const { graphUrl, dataUrl } = getModelUrls(baseUrl);
  const cache = await caches.open(MODEL_CACHE_NAME);
  const [graphMatch, dataMatch] = await Promise.all([
    cache.match(graphUrl),
    cache.match(dataUrl),
  ]);
  return Boolean(graphMatch && dataMatch);
}

export async function clearModelCache(): Promise<void> {
  if (typeof caches === 'undefined') {
    return;
  }
  await caches.delete(MODEL_CACHE_NAME);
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
  const hasCache = typeof caches !== 'undefined';
  const cache = hasCache ? await caches.open(MODEL_CACHE_NAME) : null;

  if (cache) {
    const cached = await cache.match(url);
    if (cached) {
      const buf = await cached.arrayBuffer();
      const bytes = new Uint8Array(buf);
      onProgress?.(bytes.byteLength, bytes.byteLength);
      return bytes;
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
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.(loaded, headerTotal > loaded ? headerTotal : loaded);
      }
    }
    bytes = concatChunks(chunks, loaded);
  } else {
    bytes = new Uint8Array(await res.arrayBuffer());
    onProgress?.(
      bytes.byteLength,
      headerTotal > bytes.byteLength ? headerTotal : bytes.byteLength,
    );
  }

  if (bytes.byteLength === 0) {
    throw new Error(`Empty response body for ${url}`);
  }

  if (cache) {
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
  }

  return bytes;
}

export async function loadDepthModelFiles(
  baseUrl?: string,
  onProgress?: (progress: ModelDownloadProgress) => void,
): Promise<{
  modelBytes: Uint8Array;
  externalDataBytes: Uint8Array;
  fromCache: boolean;
}> {
  const { graphUrl, dataUrl } = getModelUrls(baseUrl);
  const fromCache = await isModelCached(baseUrl);

  let graphSize = 0;
  let graphTotal = 160 * 1024;
  const modelBytes = await fetchWithCache(graphUrl, (loaded, total) => {
    graphSize = loaded;
    graphTotal = Math.max(total, loaded);
    const estTotal = graphTotal + 27 * 1024 * 1024;
    onProgress?.({
      downloadedBytes: loaded,
      totalBytes: estTotal,
      percent: Math.min(99, Math.round((loaded / estTotal) * 100)),
    });
  });
  graphSize = modelBytes.byteLength;

  const externalDataBytes = await fetchWithCache(dataUrl, (loaded, total) => {
    const downloadedBytes = graphSize + loaded;
    const totalBytes = graphSize + Math.max(total, loaded, 1);
    onProgress?.({
      downloadedBytes,
      totalBytes,
      percent: Math.min(100, Math.round((downloadedBytes / totalBytes) * 100)),
    });
  });

  return { modelBytes, externalDataBytes, fromCache };
}

export function formatModelStatusLabel(status: ModelStatus | null | undefined): string {
  if (!status) {
    return 'Not Downloaded (~26 MB)';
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
      return 'Initializing Depth Anything V2...';
    case 'ready': {
      const backend = status.backend === 'webgpu' ? 'WebGPU' : 'WASM';
      return status.lastInferenceMs !== undefined
        ? `${backend} · ${status.lastInferenceMs}ms`
        : `${backend} Ready`;
    }
    case 'error':
      return `Model Error: ${status.error ?? 'unknown'}`;
    case 'idle':
    default:
      return status.cached ? 'Cached Locally (~26 MB)' : 'Not Downloaded (~26 MB)';
  }
}
