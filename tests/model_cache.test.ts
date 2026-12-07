import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  clearModelCache,
  DEFAULT_DEPTH_MODEL_ID,
  DEFAULT_SR_MODEL_ID,
  DEPTH_MODEL_CATALOG,
  fetchWithCache,
  getModelUrls,
  getSrModelUrl,
  isModelCached,
  loadDepthModelFiles,
  MODEL_CACHE_NAME,
  resolveOptimalDepthModelId,
  SR_MODEL_CATALOG,
} from '../src/shared/model_cache';

function installMockCaches() {
  const store = new Map<string, Uint8Array>();
  const mockCache = {
    match: async (url: string) => {
      const data = store.get(url);
      return data ? new Response(new Uint8Array(data).buffer) : undefined;
    },
    put: async (url: string, response: Response) => {
      store.set(url, new Uint8Array(await response.arrayBuffer()));
    },
  };
  const mockCaches = {
    open: async (name: string) => {
      expect(name).toBe(MODEL_CACHE_NAME);
      return mockCache;
    },
    delete: async (name: string) => {
      expect(name).toBe(MODEL_CACHE_NAME);
      store.clear();
      return true;
    },
  };
  vi.stubGlobal('caches', mockCaches);
  return store;
}

describe('model_cache', () => {
  afterEach(async () => {
    await clearModelCache();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('downloads once, caches in Cache Storage, and reuses cached bytes without network', async () => {
    installMockCaches();
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith('model_q4.onnx')) {
        return new Response(new Uint8Array([1, 2, 3, 4]), {
          headers: { 'Content-Length': '4' },
        });
      }
      return new Response(new Uint8Array([5, 6, 7, 8, 9]), {
        headers: { 'Content-Length': '5' },
      });
    });
    vi.stubGlobal('fetch', fetchMock);

    const baseUrl = 'https://example.test/models';
    expect(await isModelCached(baseUrl)).toBe(false);

    const first = await loadDepthModelFiles(baseUrl);
    expect(first.fromCache).toBe(false);
    expect(Array.from(first.modelBytes)).toEqual([1, 2, 3, 4]);
    expect(Array.from(first.externalDataBytes)).toEqual([5, 6, 7, 8, 9]);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(await isModelCached(baseUrl)).toBe(true);

    const second = await loadDepthModelFiles(baseUrl);
    expect(second.fromCache).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await clearModelCache();
    expect(await isModelCached(baseUrl)).toBe(false);
  });

  it('throws on HTTP failure during first download', async () => {
    installMockCaches();
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(null, { status: 503 })),
    );
    await expect(fetchWithCache('https://example.test/fail.onnx')).rejects.toThrow('HTTP 503');
  });

  it('falls back to in-memory cache when CacheStorage throws SecurityError in Incognito', async () => {
    vi.stubGlobal('caches', {
      open: async () => {
        throw new DOMException('CacheStorage unavailable', 'SecurityError');
      },
      delete: async () => {
        throw new DOMException('CacheStorage unavailable', 'SecurityError');
      },
    });
    const fetchMock = vi.fn(async () => new Response(new Uint8Array([10, 20, 30])));
    vi.stubGlobal('fetch', fetchMock);

    const baseUrl = 'https://incognito.test/models';
    expect(await isModelCached(baseUrl)).toBe(false);

    const first = await loadDepthModelFiles(baseUrl);
    expect(first.fromCache).toBe(false);
    expect(Array.from(first.modelBytes)).toEqual([10, 20, 30]);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(await isModelCached(baseUrl)).toBe(true);

    const second = await loadDepthModelFiles(baseUrl);
    expect(second.fromCache).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await clearModelCache();
    expect(await isModelCached(baseUrl)).toBe(false);
  });

  it('resolves V3/V2 and Swin2SR/APISR profiles with V3-Small default and 404 fallback', async () => {
    installMockCaches();
    expect(DEFAULT_DEPTH_MODEL_ID).toBe('v3-small');
    expect(DEFAULT_SR_MODEL_ID).toBe('swin2sr-realworld-4x');
    expect(DEPTH_MODEL_CATALOG['v3-small'].inputRank).toBe(5);
    expect(DEPTH_MODEL_CATALOG['v3-small'].outputKind).toBe('depth');
    expect(DEPTH_MODEL_CATALOG['v3-small'].approxMB).toBeCloseTo(100.5, 1);
    expect(getModelUrls(undefined, 'v3-small').graphUrl).toContain('depth-anything-v3-small');
    expect(getModelUrls(undefined, 'v3-base').graphUrl).toContain('depth-anything-v3-base');
    expect(DEPTH_MODEL_CATALOG['v3-base'].approxMB).toBeGreaterThan(390);
    expect(getModelUrls(undefined, 'v2-small-fp16').graphFile).toBe('model_fp16.onnx');
    expect(getModelUrls(undefined, 'v2-base-q4f16').dataFile).toBe('model_q4f16.onnx_data');
    expect(getModelUrls(undefined, 'v2-base-fp16').graphUrl).toContain('depth-anything-v2-base-ONNX');
    expect(getModelUrls(undefined, 'v2-large-q4f16').graphUrl).toContain('depth-anything-v2-large-ONNX');
    expect(DEPTH_MODEL_CATALOG['v2-base-fp16'].approxMB).toBeGreaterThan(180);
    expect(DEPTH_MODEL_CATALOG['v2-large-q4f16'].approxMB).toBeGreaterThan(225);

    expect(getSrModelUrl(undefined, 'realesr-general-x4v3')).toContain(
      'CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx',
    );
    expect(SR_MODEL_CATALOG['realesr-general-x4v3'].scale).toBe(4);
    expect(SR_MODEL_CATALOG['realesr-general-x4v3'].approxMB).toBeCloseTo(4.9, 1);
    expect(getSrModelUrl(undefined, 'apisr-2x')).toContain(
      '2x_APISR_RRDB_GAN_generator-onnx/resolve/main/onnx/model_fp16.onnx',
    );
    expect(getSrModelUrl(undefined, 'swin2sr-realworld-4x')).toContain(
      'swin2SR-realworld-sr-x4-64-bsrgan-psnr-ONNX/resolve/main/onnx/model_fp16.onnx',
    );
    expect(SR_MODEL_CATALOG['swin2sr-realworld-4x'].scale).toBe(4);

    // Custom mirror that only hosts model_q4 should automatically fall back on HTTP 404.
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith('model_fp16.onnx') || url.endsWith('model_fp16.onnx_data')) {
        return new Response(null, { status: 404 });
      }
      if (url.endsWith('model_q4.onnx')) {
        return new Response(new Uint8Array([9, 8, 7]), { headers: { 'Content-Length': '3' } });
      }
      return new Response(new Uint8Array([6, 5, 4, 3]), { headers: { 'Content-Length': '4' } });
    });
    vi.stubGlobal('fetch', fetchMock);

    const res = await loadDepthModelFiles('https://mirror.test/models', undefined, 'v2-small-fp16');
    expect(res.externalDataName).toBe('model_q4.onnx_data');
    expect(Array.from(res.modelBytes)).toEqual([9, 8, 7]);
    expect(Array.from(res.externalDataBytes)).toEqual([6, 5, 4, 3]);
  });

  it('supports single-file Depth Anything V3 FP16 and INT8 models with one network fetch', async () => {
    installMockCaches();
    expect(DEPTH_MODEL_CATALOG['v3-small-fp16'].inputRank).toBe(5);
    expect(DEPTH_MODEL_CATALOG['v3-small-fp16'].outputKind).toBe('depth');
    expect(DEPTH_MODEL_CATALOG['v3-small-fp16'].requiresWebGpuF16).toBe(true);
    expect(getModelUrls(undefined, 'v3-small-fp16').dataUrl).toBe('');
    expect(getModelUrls(undefined, 'v3-small-q8').dataUrl).toBe('');

    const fetchMock = vi.fn(
      async () => new Response(new Uint8Array([11, 22, 33, 44]), { headers: { 'Content-Length': '4' } }),
    );
    vi.stubGlobal('fetch', fetchMock);

    expect(await isModelCached(undefined, 'v3-small-fp16')).toBe(false);
    const loaded = await loadDepthModelFiles(undefined, undefined, 'v3-small-fp16');
    expect(loaded.fromCache).toBe(false);
    expect(loaded.externalDataName).toBe('');
    expect(loaded.externalDataBytes.byteLength).toBe(0);
    expect(Array.from(loaded.modelBytes)).toEqual([11, 22, 33, 44]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(await isModelCached(undefined, 'v3-small-fp16')).toBe(true);

    const cached = await loadDepthModelFiles(undefined, undefined, 'v3-small-fp16');
    expect(cached.fromCache).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('auto-promotes v3-small to v3-small-fp16 on shader-f16 WebGPU with mirror/fallback safety', () => {
    expect(resolveOptimalDepthModelId('v3-small', { supportsWebGpuF16: true })).toBe('v3-small-fp16');
    expect(resolveOptimalDepthModelId(undefined, { supportsWebGpuF16: true })).toBe('v3-small-fp16');
    expect(resolveOptimalDepthModelId('v3-small', { supportsWebGpuF16: false })).toBe('v3-small');
    expect(
      resolveOptimalDepthModelId('v3-small', {
        supportsWebGpuF16: true,
        failedModels: new Set(['v3-small-fp16']),
      }),
    ).toBe('v3-small');
    expect(
      resolveOptimalDepthModelId('v3-small', {
        supportsWebGpuF16: true,
        requestedBaseUrl: 'https://custom-mirror.internal/models',
      }),
    ).toBe('v3-small');
    expect(resolveOptimalDepthModelId('v2-small-q4', { supportsWebGpuF16: true })).toBe('v2-small-q4');
  });
});
