import {
  DEFAULT_MODEL_BASE_URL,
  formatModelStatusLabel,
} from '../shared/model_cache';
import { getSettings, saveSettings } from '../shared/storage';
import type {
  ModelStatus,
  PreviewMode,
  VideoResolutionPreset,
} from '../shared/types';

const enabledEl = document.getElementById('enabled') as HTMLInputElement;
const autoPageEl = document.getElementById('auto-spatialize-page') as HTMLInputElement;
const previewEl = document.getElementById('preview-mode') as HTMLSelectElement;
const videoResEl = document.getElementById('video-res') as HTMLSelectElement;
const depthEl = document.getElementById('depth') as HTMLInputElement;
const curveEl = document.getElementById('curve') as HTMLInputElement;
const convEl = document.getElementById('conv') as HTMLInputElement;
const distanceEl = document.getElementById('distance') as HTMLInputElement;
const comfortEl = document.getElementById('comfort') as HTMLInputElement;
const gemmaEl = document.getElementById('gemma-tune') as HTMLInputElement;
const ollamaUrlEl = document.getElementById('ollama-endpoint') as HTMLInputElement;
const ollamaModelEl = document.getElementById('ollama-model') as HTMLInputElement;
const modelBaseUrlEl = document.getElementById('model-base-url') as HTMLInputElement;
const modelBadgeEl = document.getElementById('model-badge') as HTMLSpanElement;
const preloadBtn = document.getElementById('preload-model') as HTMLButtonElement;
const clearBtn = document.getElementById('clear-cache') as HTMLButtonElement;

async function refreshModelStatus(): Promise<void> {
  try {
    const status = (await chrome.runtime.sendMessage({
      type: 'GET_MODEL_STATUS',
    })) as ModelStatus;
    modelBadgeEl.textContent = formatModelStatusLabel(status);
  } catch {
    modelBadgeEl.textContent = 'Not Downloaded (~26 MB)';
  }
}

async function init(): Promise<void> {
  const settings = await getSettings();
  enabledEl.checked = settings.enabled;
  autoPageEl.checked = settings.autoSpatializePage;
  previewEl.value = settings.previewMode;
  videoResEl.value = settings.videoResolution;
  depthEl.value = String(settings.depthScale);
  curveEl.value = String(settings.curvature);
  convEl.value = String(settings.convergence);
  distanceEl.value = String(settings.screenDistance);
  comfortEl.checked = settings.comfortMode;
  gemmaEl.checked = settings.gemmaAutoTune;
  ollamaUrlEl.value = settings.ollamaEndpoint;
  ollamaModelEl.value = settings.ollamaModel;
  modelBaseUrlEl.value =
    settings.modelBaseUrl === DEFAULT_MODEL_BASE_URL ? '' : settings.modelBaseUrl;

  const persist = () => {
    void saveSettings({
      enabled: enabledEl.checked,
      autoSpatializePage: autoPageEl.checked,
      previewMode: previewEl.value as PreviewMode,
      videoResolution: videoResEl.value as VideoResolutionPreset,
      depthScale: Number(depthEl.value),
      curvature: Number(curveEl.value),
      convergence: Number(convEl.value),
      screenDistance: Number(distanceEl.value),
      comfortMode: comfortEl.checked,
      gemmaAutoTune: gemmaEl.checked,
      ollamaEndpoint: ollamaUrlEl.value.trim(),
      ollamaModel: ollamaModelEl.value.trim() || 'gemma3:4b',
      modelBaseUrl: modelBaseUrlEl.value.trim() || DEFAULT_MODEL_BASE_URL,
    });
  };

  for (const el of [
    enabledEl,
    autoPageEl,
    previewEl,
    videoResEl,
    depthEl,
    curveEl,
    convEl,
    distanceEl,
    comfortEl,
    gemmaEl,
    ollamaUrlEl,
    ollamaModelEl,
    modelBaseUrlEl,
  ]) {
    el.addEventListener('change', persist);
  }

  preloadBtn.addEventListener('click', () => {
    preloadBtn.disabled = true;
    const poll = window.setInterval(() => void refreshModelStatus(), 400);
    void chrome.runtime
      .sendMessage({ type: 'PRELOAD_MODEL' })
      .finally(() => {
        clearInterval(poll);
        preloadBtn.disabled = false;
        void refreshModelStatus();
      });
  });

  clearBtn.addEventListener('click', () => {
    void chrome.runtime
      .sendMessage({ type: 'CLEAR_MODEL_CACHE' })
      .then(() => refreshModelStatus());
  });

  await refreshModelStatus();
}

void init();
