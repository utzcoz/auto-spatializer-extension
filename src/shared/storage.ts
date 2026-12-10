import {
  DEFAULT_DEPTH_MODEL_ID,
  DEFAULT_MODEL_BASE_URL,
  DEFAULT_SR_MODEL_BASE_URL,
  DEFAULT_SR_MODEL_ID,
  DEPTH_MODEL_CATALOG,
  SR_MODEL_CATALOG,
} from './model_cache';
import type { DepthModelId, ExtensionSettings, SrModelId } from './types';

export const CURRENT_SETTINGS_VERSION = 15;

export const DEFAULT_SETTINGS: ExtensionSettings = {
  settingsVersion: CURRENT_SETTINGS_VERSION,
  enabled: true,
  nonstopCrossPageVr: false,
  comfortMode: false,
  depthPreset: 'portrait',
  depthModel: DEFAULT_DEPTH_MODEL_ID,
  srModel: DEFAULT_SR_MODEL_ID,
  superResolution: 'gpu',
  vrEnvironment: 'ambient',
  screenDistance: 2.7,
  depthScale: 0.28,
  curvature: 0.04,
  convergence: 0.445,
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
  const safeDepthModel: DepthModelId =
    merged.depthModel in DEPTH_MODEL_CATALOG ? merged.depthModel : DEFAULT_DEPTH_MODEL_ID;
  const safeSrModel: SrModelId =
    merged.srModel in SR_MODEL_CATALOG
      ? merged.srModel
      : (merged.srModel as string) === 'apisr-2x'
        ? 'realesr-general-x4v3'
        : DEFAULT_SR_MODEL_ID;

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
  // v9..v14 -> v15: calibrate portrait default to distortion-free projective-linear FOCUS: POP
  // (convergence 0.44, depthScale 0.27, curvature 0.04) with zero ballooning or border crease.
  if (
    savedVer < CURRENT_SETTINGS_VERSION ||
    safeDepthModel !== merged.depthModel ||
    safeSrModel !== merged.srModel
  ) {
    const upgradePortraitDepth = savedVer < 15 && merged.depthPreset === 'portrait' && !merged.comfortMode;
    const migrated: ExtensionSettings = {
      ...merged,
      settingsVersion: CURRENT_SETTINGS_VERSION,
      temporalMultiFrame: false,
      depthModel: savedVer < 11 && safeDepthModel === 'v3-small' ? DEFAULT_DEPTH_MODEL_ID : safeDepthModel,
      srModel: safeSrModel,
      depthScale: upgradePortraitDepth ? DEFAULT_SETTINGS.depthScale : merged.depthScale,
      curvature: upgradePortraitDepth ? DEFAULT_SETTINGS.curvature : merged.curvature,
      convergence: upgradePortraitDepth ? DEFAULT_SETTINGS.convergence : merged.convergence,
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
