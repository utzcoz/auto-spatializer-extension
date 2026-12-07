import {
  DEFAULT_DEPTH_MODEL_ID,
  DEFAULT_MODEL_BASE_URL,
  DEFAULT_SR_MODEL_ID,
  formatModelStatusLabel,
  getDepthModelSpec,
  getSrModelSpec,
} from '../shared/model_cache';
import { getSettings, saveSettings } from '../shared/storage';
import type {
  DepthModelId,
  DepthPreset,
  ModelStatus,
  PreviewMode,
  SrModelId,
  SuperResolutionMode,
  VideoResolutionPreset,
  VrEnvironmentMode,
} from '../shared/types';
import { getDepthPresetConfig } from '../shared/vr_comfort';

const enabledEl = document.getElementById('enabled') as HTMLInputElement;
const previewEl = document.getElementById('preview-mode') as HTMLSelectElement;
const videoResEl = document.getElementById('video-res') as HTMLSelectElement;
const depthPresetEl = document.getElementById('depth-preset') as HTMLSelectElement | null;
const depthModelEl = document.getElementById('depth-model') as HTMLSelectElement | null;
const depthModelHeadingEl = document.getElementById('depth-model-heading') as HTMLElement | null;
const srModeEl = document.getElementById('sr-mode') as HTMLSelectElement | null;
const vrEnvEl = document.getElementById('vr-env') as HTMLSelectElement | null;
const srModelEl = document.getElementById('sr-model') as HTMLSelectElement | null;
const srModelHeadingEl = document.getElementById('sr-model-heading') as HTMLElement | null;
const srStatusEl = document.getElementById('sr-model-status') as HTMLDivElement | null;
const preloadSrBtn = document.getElementById('preload-sr-model') as HTMLButtonElement | null;
const depthEl = document.getElementById('depth') as HTMLInputElement;
const curveEl = document.getElementById('curve') as HTMLInputElement;
const convEl = document.getElementById('conv') as HTMLInputElement;
const distanceEl = document.getElementById('distance') as HTMLInputElement;
const comfortEl = document.getElementById('comfort') as HTMLInputElement;
const temporalMultiFrameEl = document.getElementById('temporal-multi-frame') as HTMLInputElement | null;
const gemmaEl = document.getElementById('gemma-tune') as HTMLInputElement;
const ollamaUrlEl = document.getElementById('ollama-endpoint') as HTMLInputElement;
const ollamaModelEl = document.getElementById('ollama-model') as HTMLInputElement;
const modelBaseUrlEl = document.getElementById('model-base-url') as HTMLInputElement;
const perfettoEl = document.getElementById('perfetto-tracing') as HTMLInputElement | null;
const modelBadgeEl = document.getElementById('model-badge') as HTMLSpanElement;
const preloadBtn = document.getElementById('preload-model') as HTMLButtonElement;
const clearBtn = document.getElementById('clear-cache') as HTMLButtonElement;
const incognitoStatusEl = document.getElementById('incognito-status') as HTMLDivElement | null;

function updateModelHeadings(): void {
  const depthSpec = getDepthModelSpec((depthModelEl?.value ?? DEFAULT_DEPTH_MODEL_ID) as DepthModelId);
  const srSpec = getSrModelSpec((srModelEl?.value ?? DEFAULT_SR_MODEL_ID) as SrModelId);
  if (depthModelHeadingEl) {
    depthModelHeadingEl.textContent = `Depth Model Cache (~${Math.round(depthSpec.approxMB)} MB)`;
  }
  if (srModelHeadingEl) {
    const srSizeLabel = srSpec.approxMB >= 20 ? Math.round(srSpec.approxMB) : srSpec.approxMB.toFixed(1);
    srModelHeadingEl.textContent = `AI SR Model (~${srSizeLabel} MB)`;
  }
}

async function refreshModelStatus(): Promise<void> {
  const depthSpec = getDepthModelSpec((depthModelEl?.value ?? DEFAULT_DEPTH_MODEL_ID) as DepthModelId);
  const srSpec = getSrModelSpec((srModelEl?.value ?? DEFAULT_SR_MODEL_ID) as SrModelId);
  updateModelHeadings();
  try {
    const status = (await chrome.runtime.sendMessage({
      type: 'GET_MODEL_STATUS',
    })) as ModelStatus;
    modelBadgeEl.textContent = formatModelStatusLabel(status, depthSpec.approxMB);
  } catch {
    modelBadgeEl.textContent = formatModelStatusLabel(null, depthSpec.approxMB);
  }
  if (srStatusEl) {
    try {
      const srStatus = (await chrome.runtime.sendMessage({
        type: 'GET_SR_MODEL_STATUS',
      })) as ModelStatus;
      srStatusEl.textContent =
        srStatus?.state === 'idle' && !srStatus.cached
          ? `${srSpec.shortLabel} ONNX (Not Downloaded)`
          : `${srSpec.shortLabel}: ${formatModelStatusLabel(srStatus, srSpec.approxMB)}`;
    } catch {
      srStatusEl.textContent = `${srSpec.shortLabel} ONNX (Not Downloaded)`;
    }
  }
}

async function init(): Promise<void> {
  const settings = await getSettings();
  enabledEl.checked = settings.enabled;
  previewEl.value = settings.previewMode;
  videoResEl.value = settings.videoResolution;
  if (depthPresetEl) {
    depthPresetEl.value = settings.depthPreset;
  }
  if (depthModelEl) {
    depthModelEl.value = settings.depthModel;
  }
  if (srModeEl) {
    srModeEl.value = settings.superResolution;
  }
  if (vrEnvEl) {
    vrEnvEl.value = settings.vrEnvironment;
  }
  if (srModelEl) {
    srModelEl.value = settings.srModel;
  }
  updateModelHeadings();
  depthEl.value = String(settings.depthScale);
  curveEl.value = String(settings.curvature);
  convEl.value = String(settings.convergence);
  distanceEl.value = String(settings.screenDistance);
  comfortEl.checked = settings.comfortMode;
  if (temporalMultiFrameEl) {
    temporalMultiFrameEl.checked = settings.temporalMultiFrame;
  }
  gemmaEl.checked = settings.gemmaAutoTune;
  ollamaUrlEl.value = settings.ollamaEndpoint;
  ollamaModelEl.value = settings.ollamaModel;
  modelBaseUrlEl.value = settings.modelBaseUrl === DEFAULT_MODEL_BASE_URL ? '' : settings.modelBaseUrl;
  if (perfettoEl) {
    perfettoEl.checked = settings.perfettoTracing;
  }

  const persist = () => {
    const selectedDepthModel = (depthModelEl?.value ?? DEFAULT_DEPTH_MODEL_ID) as DepthModelId;
    const selectedSrModel = (srModelEl?.value ?? DEFAULT_SR_MODEL_ID) as SrModelId;
    updateModelHeadings();
    void saveSettings({
      enabled: enabledEl.checked,
      previewMode: previewEl.value as PreviewMode,
      videoResolution: videoResEl.value as VideoResolutionPreset,
      depthPreset: (depthPresetEl?.value ?? 'cinema') as DepthPreset,
      depthModel: selectedDepthModel,
      srModel: selectedSrModel,
      superResolution: (srModeEl?.value ?? 'gpu') as SuperResolutionMode,
      vrEnvironment: (vrEnvEl?.value ?? 'ambient') as VrEnvironmentMode,
      depthScale: Number(depthEl.value),
      curvature: Number(curveEl.value),
      convergence: Number(convEl.value),
      screenDistance: Number(distanceEl.value),
      comfortMode: comfortEl.checked,
      temporalMultiFrame: temporalMultiFrameEl?.checked ?? false,
      gemmaAutoTune: gemmaEl.checked,
      ollamaEndpoint: ollamaUrlEl.value.trim(),
      ollamaModel: ollamaModelEl.value.trim() || 'gemma3:4b',
      modelBaseUrl: modelBaseUrlEl.value.trim() || DEFAULT_MODEL_BASE_URL,
      perfettoTracing: perfettoEl?.checked ?? false,
    }).then(() => refreshModelStatus());
  };

  depthPresetEl?.addEventListener('change', () => {
    const cfg = getDepthPresetConfig(depthPresetEl.value as DepthPreset);
    depthEl.value = String(cfg.depthScale);
    curveEl.value = String(cfg.curvature);
    convEl.value = String(cfg.convergence);
    comfortEl.checked = cfg.comfortMode;
    persist();
  });

  for (const el of [
    enabledEl,
    previewEl,
    videoResEl,
    depthModelEl,
    srModeEl,
    vrEnvEl,
    srModelEl,
    depthEl,
    curveEl,
    convEl,
    distanceEl,
    comfortEl,
    temporalMultiFrameEl,
    gemmaEl,
    ollamaUrlEl,
    ollamaModelEl,
    modelBaseUrlEl,
    perfettoEl,
  ]) {
    el?.addEventListener('change', persist);
  }

  preloadBtn.addEventListener('click', () => {
    preloadBtn.disabled = true;
    const poll = window.setInterval(() => void refreshModelStatus(), 400);
    void chrome.runtime.sendMessage({ type: 'PRELOAD_MODEL' }).finally(() => {
      clearInterval(poll);
      preloadBtn.disabled = false;
      void refreshModelStatus();
    });
  });

  preloadSrBtn?.addEventListener('click', () => {
    preloadSrBtn.disabled = true;
    const poll = window.setInterval(() => void refreshModelStatus(), 400);
    void chrome.runtime.sendMessage({ type: 'PRELOAD_SR_MODEL' }).finally(() => {
      clearInterval(poll);
      preloadSrBtn.disabled = false;
      void refreshModelStatus();
    });
  });

  clearBtn.addEventListener('click', () => {
    void chrome.runtime.sendMessage({ type: 'CLEAR_MODEL_CACHE' }).then(() => refreshModelStatus());
  });

  if (incognitoStatusEl) {
    chrome.extension?.isAllowedIncognitoAccess?.((allowed) => {
      incognitoStatusEl.textContent = allowed
        ? 'Incognito: Allowed (split isolated mode)'
        : 'Incognito: Enable "Allow in Incognito" in chrome://extensions';
    });
  }

  await refreshModelStatus();
}

void init();
