import { DEFAULT_MODEL_BASE_URL } from './model_cache';
import type { ExtensionSettings } from './types';

export const DEFAULT_SETTINGS: ExtensionSettings = {
  enabled: true,
  autoSpatializePage: false,
  comfortMode: true,
  screenDistance: 2.8,
  depthScale: 0.2,
  curvature: 0.18,
  convergence: 0.72,
  videoResolution: 'balanced',
  previewMode: 'parallax',
  gemmaAutoTune: true,
  ollamaEndpoint: '',
  ollamaModel: 'gemma3:4b',
  modelBaseUrl: DEFAULT_MODEL_BASE_URL,
};

export async function getSettings(): Promise<ExtensionSettings> {
  const stored = await chrome.storage.local.get(DEFAULT_SETTINGS);
  return {
    ...DEFAULT_SETTINGS,
    ...stored,
  };
}

export async function saveSettings(
  patch: Partial<ExtensionSettings>,
): Promise<ExtensionSettings> {
  const next: ExtensionSettings = {
    ...(await getSettings()),
    ...patch,
  };
  await chrome.storage.local.set(next);
  return next;
}

export function onSettingsChanged(
  callback: (settings: ExtensionSettings) => void,
): () => void {
  const listener = (
    changes: Record<string, chrome.storage.StorageChange>,
    areaName: string,
  ) => {
    if (areaName !== 'local') {
      return;
    }
    const hasRelevant = Object.keys(changes).some((k) => k in DEFAULT_SETTINGS);
    if (!hasRelevant) {
      return;
    }
    void getSettings().then(callback);
  };
  chrome.storage.onChanged.addListener(listener);
  return () => chrome.storage.onChanged.removeListener(listener);
}
