import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  clearModelCache,
  fetchWithCache,
  isModelCached,
  loadDepthModelFiles,
  MODEL_CACHE_NAME,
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
  afterEach(() => {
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
    await expect(fetchWithCache('https://example.test/fail.onnx')).rejects.toThrow(
      'HTTP 503',
    );
  });
});
