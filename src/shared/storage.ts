import {
  DEFAULT_DEPTH_MODEL_ID,
  DEFAULT_MODEL_BASE_URL,
  DEFAULT_SR_MODEL_BASE_URL,
  DEFAULT_SR_MODEL_ID,
} from './model_cache';
import type { ExtensionSettings } from './types';

export const CURRENT_SETTINGS_VERSION = 10;

export const DEFAULT_SETTINGS: ExtensionSettings = {
  settingsVersion: CURRENT_SETTINGS_VERSION,
  enabled: true,
  comfortMode: false,
  depthPreset: 'portrait',
  depthModel: DEFAULT_DEPTH_MODEL_ID,
  srModel: DEFAULT_SR_MODEL_ID,
  superResolution: 'gpu',
  vrEnvironment: 'ambient',
  screenDistance: 2.7,
  depthScale: 0.28,
  curvature: 0.1,
  convergence: 0.54,
  videoResolution: 'quality',
  previewMode: 'parallax',
  temporalMultiFrame: false,
  gemmaAutoTune: true,
  ollamaEndpoint: '',
  ollamaModel: 'gemma3:4b',
  modelBaseUrl: DEFAULT_MODEL_BASE_URL,
  srModelBaseUrl: DEFAULT_SR_MODEL_BASE_URL,
  perfettoTracing: false,
};

export async function getSettings(): Promise<ExtensionSettings> {
  const raw = (await chrome.storage.local.get(null)) as Partial<ExtensionSettings>;
  const merged: ExtensionSettings = {
    ...DEFAULT_SETTINGS,
    ...raw,
  };
  const savedVer = raw.settingsVersion ?? 0;
  // Automatically migrate pre-v9 persisted settings to the clinical zero-dizziness tune
  // (2.7m / 68°x48° FOV, ~0.84° total vergence span, ~0.03 D foreground VAC, true stereo floor).
  if (savedVer < 9) {
    const migrated: ExtensionSettings = {
      ...merged,
      settingsVersion: CURRENT_SETTINGS_VERSION,
      screenDistance: DEFAULT_SETTINGS.screenDistance,
      depthPreset: DEFAULT_SETTINGS.depthPreset,
      depthScale: DEFAULT_SETTINGS.depthScale,
      curvature: DEFAULT_SETTINGS.curvature,
      convergence: DEFAULT_SETTINGS.convergence,
      depthModel: DEFAULT_SETTINGS.depthModel,
      srModel: DEFAULT_SETTINGS.srModel,
      vrEnvironment: DEFAULT_SETTINGS.vrEnvironment,
      videoResolution: DEFAULT_SETTINGS.videoResolution,
      temporalMultiFrame: false,
    };
    void chrome.storage.local.set(migrated).catch(() => {});
    return migrated;
  }
  // v9 -> v10: turn off experimental S=2 multi-frame by default (prevents DA3 cross-view
  // residual ghosts on dynamic video) while preserving user model & comfort settings.
  if (savedVer < CURRENT_SETTINGS_VERSION) {
    const migrated: ExtensionSettings = {
      ...merged,
      settingsVersion: CURRENT_SETTINGS_VERSION,
      temporalMultiFrame: false,
    };
    void chrome.storage.local.set(migrated).catch(() => {});
    return migrated;
  }
  return merged;
}

export async function saveSettings(patch: Partial<ExtensionSettings>): Promise<ExtensionSettings> {
  const next: ExtensionSettings = {
    ...(await getSettings()),
    ...patch,
  };
  await chrome.storage.local.set(next);
  return next;
}

export function onSettingsChanged(callback: (settings: ExtensionSettings) => void): () => void {
  const listener = (changes: Record<string, chrome.storage.StorageChange>, areaName: string) => {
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
