import { isSafeEndpointUrl, sanitizePromptTitle } from './security';
import type { ExtensionSettings, SceneTuning } from './types';
import { applyVrComfortBounds } from './vr_comfort';

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function parseTuningJson(rawText: string, source: SceneTuning['source']): SceneTuning | null {
  if (!rawText) {
    return null;
  }
  const match = rawText.match(/\{[\s\S]*\}/);
  if (!match) {
    return null;
  }
  try {
    const parsed = JSON.parse(match[0]) as Record<string, unknown>;
    const depthScale = Number(parsed.depthScale);
    const convergence = Number(parsed.convergence);
    const curvature = Number(parsed.curvature);
    if (!Number.isFinite(depthScale) || !Number.isFinite(convergence) || !Number.isFinite(curvature)) {
      return null;
    }
    const sceneType =
      typeof parsed.sceneType === 'string' && parsed.sceneType.trim()
        ? parsed.sceneType.trim().slice(0, 32)
        : 'scene';
    const reason = typeof parsed.reason === 'string' ? parsed.reason.trim().slice(0, 120) : undefined;
    return {
      source,
      sceneType,
      depthScale: Number(clamp(depthScale, 0.06, 0.55).toFixed(3)),
      convergence: Number(clamp(convergence, 0.2, 0.85).toFixed(3)),
      curvature: Number(clamp(curvature, 0.0, 0.45).toFixed(3)),
      reason,
    };
  } catch {
    return null;
  }
}

export function tuneFromDepthHistogram(depthU8: Uint8Array, width: number, height: number): SceneTuning {
  const n = Math.max(1, Math.min(depthU8.length, width * height));
  let sum = 0;
  let sumSq = 0;
  let nearCount = 0;
  for (let i = 0; i < n; i++) {
    const v = depthU8[i] / 255;
    sum += v;
    sumSq += v * v;
    if (v > 0.65) {
      nearCount++;
    }
  }
  const mean = sum / n;
  const variance = Math.max(0, sumSq / n - mean * mean);
  const stdDev = Math.sqrt(variance);
  const aspect = width / Math.max(1, height);
  const nearRatio = nearCount / n;

  // Flat graphics / UI / low-contrast depth gets gentler relief to avoid artifacts.
  if (stdDev < 0.14) {
    return {
      source: 'heuristic',
      sceneType: 'flat-ui',
      depthScale: 0.12,
      convergence: 0.68,
      curvature: aspect > 1.5 ? 0.14 : 0.08,
      reason: 'Low depth variance; using subtle VR-safe relief',
    };
  }

  // Foreground person / portrait subject: keep FOCUS: POP convergence (<= 0.45) with
  // distortion-free linear relief so people stand out naturally without warping.
  if (nearRatio > 0.35) {
    return {
      source: 'heuristic',
      sceneType: 'foreground',
      depthScale: 0.28,
      convergence: 0.43,
      curvature: aspect > 1.5 ? 0.06 : 0.04,
      reason: 'FOCUS: POP distortion-free foreground person 3D separation within VAC comfort zone',
    };
  }

  // Wide landscape / medium-shot room with people: keep convergence in FOCUS: POP (0.42..0.44)
  // with calm curvature so horizons, walls, and people stay straight and volumetric.
  return {
    source: 'heuristic',
    sceneType: aspect > 1.5 ? 'cinematic' : 'balanced',
    depthScale: Number(clamp(0.25 + stdDev * 0.2, 0.25, 0.31).toFixed(2)),
    convergence: Number(clamp(0.41 + mean * 0.06, 0.41, 0.44).toFixed(2)),
    curvature: aspect > 1.6 ? 0.07 : 0.05,
    reason: 'FOCUS: POP distortion-free 3D relief with natural people-to-background separation',
  };
}

function summarizeDepthForPrompt(depthU8: Uint8Array, width: number, height: number, title: string): string {
  const heuristic = tuneFromDepthHistogram(depthU8, width, height);
  let sum = 0;
  for (let i = 0; i < depthU8.length; i++) {
    sum += depthU8[i];
  }
  const mean = (sum / Math.max(1, depthU8.length) / 255).toFixed(2);
  const safeTitle = sanitizePromptTitle(title);
  return [
    'Tune 2D-to-3D WebXR stereo projection for maximum visual comfort.',
    `Media title: ${safeTitle || 'untitled'}`,
    `Aspect: ${width}x${height}, meanNormalizedDepth=${mean}, heuristicType=${heuristic.sceneType}.`,
    'Reply ONLY with JSON matching {"sceneType":"landscape|portrait|ui|cinematic|macro",' +
      '"depthScale":0.24..0.40,"convergence":0.38..0.48,"curvature":0.06..0.24,"reason":"short"}. ' +
      'Favor FOCUS: POP convergence (0.40..0.45) so foreground people have vivid 3D volume.',
  ].join('\n');
}

async function tryOllamaGemma(
  endpoint: string,
  model: string,
  prompt: string,
  imageDataUrl: string,
): Promise<SceneTuning | null> {
  const cleanEndpoint = endpoint.trim().replace(/\/+$/, '');
  if (!cleanEndpoint || !isSafeEndpointUrl(cleanEndpoint)) {
    return null;
  }
  const base64Body = imageDataUrl.includes(',') ? imageDataUrl.split(',')[1] : '';
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 4000);
  try {
    const res = await fetch(`${cleanEndpoint}/api/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: model || 'gemma3:4b',
        prompt,
        images: base64Body ? [base64Body] : undefined,
        stream: false,
        format: 'json',
        options: { temperature: 0.1, num_predict: 120 },
      }),
    });
    if (!res.ok) {
      return null;
    }
    const data = (await res.json()) as { response?: string };
    return data.response ? parseTuningJson(data.response, 'ollama-gemma') : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

interface ChromeLanguageModelFactory {
  availability?: () => Promise<string>;
  create: (opts?: Record<string, unknown>) => Promise<{
    prompt: (input: string) => Promise<string>;
    destroy?: () => void;
  }>;
}

async function tryChromeBuiltInAi(prompt: string): Promise<SceneTuning | null> {
  const g = globalThis as unknown as {
    LanguageModel?: ChromeLanguageModelFactory;
    ai?: { languageModel?: ChromeLanguageModelFactory };
  };
  const factory = g.LanguageModel ?? g.ai?.languageModel;
  if (!factory?.create) {
    return null;
  }
  try {
    if (factory.availability) {
      const avail = await factory.availability();
      if (avail === 'unavailable' || avail === 'no') {
        return null;
      }
    }
    const session = await factory.create({
      systemPrompt: 'You tune 3D WebXR stereo displacement parameters concisely in JSON.',
    });
    try {
      const raw = await session.prompt(prompt);
      return parseTuningJson(raw, 'chrome-ai');
    } finally {
      session.destroy?.();
    }
  } catch {
    return null;
  }
}

export async function tuneWithGemmaOrFallback(params: {
  imageDataUrl: string;
  depthU8: Uint8Array;
  width: number;
  height: number;
  title: string;
  settings: ExtensionSettings;
}): Promise<SceneTuning> {
  const { imageDataUrl, depthU8, width, height, title, settings } = params;
  const applyBounds = (tuning: SceneTuning): SceneTuning => {
    const bounded = applyVrComfortBounds({
      depthScale: tuning.depthScale,
      convergence: tuning.convergence,
      curvature: tuning.curvature,
      comfortMode: settings.comfortMode,
    });
    return {
      ...tuning,
      depthScale: bounded.depthScale,
      convergence: bounded.convergence,
      curvature: bounded.curvature,
    };
  };

  const fallback = applyBounds(tuneFromDepthHistogram(depthU8, width, height));

  if (!settings.gemmaAutoTune) {
    return fallback;
  }

  const prompt = summarizeDepthForPrompt(depthU8, width, height, title);

  if (settings.ollamaEndpoint.trim()) {
    const ollamaResult = await tryOllamaGemma(
      settings.ollamaEndpoint,
      settings.ollamaModel,
      prompt,
      imageDataUrl,
    );
    if (ollamaResult) {
      return applyBounds(ollamaResult);
    }
  }

  const chromeAiResult = await tryChromeBuiltInAi(prompt);
  if (chromeAiResult) {
    return applyBounds(chromeAiResult);
  }

  return fallback;
}
