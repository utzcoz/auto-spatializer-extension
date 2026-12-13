import { isSafeEndpointUrl, sanitizePromptTitle } from './security';
import type { ExtensionSettings, SceneTuning } from './types';
import { applyVrComfortBounds } from './vr_comfort';

export const SCENE_TUNING_BOUNDS = {
  /** Clamping bounds for model/Gemma-returned tuning JSON so extreme outputs remain comfortable. */
  minDepthScale: 0.06,
  maxDepthScale: 0.55,
  minConvergence: 0.2,
  maxConvergence: 0.85,
  minCurvature: 0.0,
  maxCurvature: 0.45,
  /** Bounds on sanitized metadata title and reason fields stored/forwarded in prompts. */
  maxSceneTypeChars: 32,
  maxReasonChars: 120,
  /** Depth histogram classification thresholds: elevated near pixel cutoff (>0.65) and ratios. */
  nearPixelThresh: 0.65,
  flatUiMaxStdDev: 0.14,
  foregroundMinNearRatio: 0.35,
  wideAspectThreshold: 1.5,
  ultraWideAspectThreshold: 1.6,
  /** Heuristic profile parameters for low-variance UI, foreground portraits, and balanced/wide scenes. */
  flatUi: { depthScale: 0.12, convergence: 0.68, wideCurvature: 0.14, stdCurvature: 0.08 },
  foreground: { depthScale: 0.28, convergence: 0.43, wideCurvature: 0.06, stdCurvature: 0.04 },
  balanced: {
    depthScaleBase: 0.25,
    depthScaleStdGain: 0.2,
    depthScaleMin: 0.25,
    depthScaleMax: 0.31,
    convBase: 0.41,
    convMeanGain: 0.06,
    convMin: 0.41,
    convMax: 0.44,
    ultraWideCurvature: 0.07,
    stdCurvature: 0.05,
  },
  /** Ollama multimodal request timeout (ms) and deterministic sampling options. */
  ollamaTimeoutMs: 4000,
  ollamaTemperature: 0.1,
  ollamaNumPredict: 120,
} as const;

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
    const B = SCENE_TUNING_BOUNDS;
    const sceneType =
      typeof parsed.sceneType === 'string' && parsed.sceneType.trim()
        ? parsed.sceneType.trim().slice(0, B.maxSceneTypeChars)
        : 'scene';
    const reason =
      typeof parsed.reason === 'string' ? parsed.reason.trim().slice(0, B.maxReasonChars) : undefined;
    return {
      source,
      sceneType,
      depthScale: Number(clamp(depthScale, B.minDepthScale, B.maxDepthScale).toFixed(3)),
      convergence: Number(clamp(convergence, B.minConvergence, B.maxConvergence).toFixed(3)),
      curvature: Number(clamp(curvature, B.minCurvature, B.maxCurvature).toFixed(3)),
      reason,
    };
  } catch {
    return null;
  }
}

export function tuneFromDepthHistogram(depthU8: Uint8Array, width: number, height: number): SceneTuning {
  const B = SCENE_TUNING_BOUNDS;
  const n = Math.max(1, Math.min(depthU8.length, width * height));
  let sum = 0;
  let sumSq = 0;
  let nearCount = 0;
  for (let i = 0; i < n; i++) {
    const v = depthU8[i] / 255;
    sum += v;
    sumSq += v * v;
    if (v > B.nearPixelThresh) {
      nearCount++;
    }
  }
  const mean = sum / n;
  const variance = Math.max(0, sumSq / n - mean * mean);
  const stdDev = Math.sqrt(variance);
  const aspect = width / Math.max(1, height);
  const nearRatio = nearCount / n;

  // Flat graphics / UI / low-contrast depth gets gentler relief to avoid artifacts.
  if (stdDev < B.flatUiMaxStdDev) {
    return {
      source: 'heuristic',
      sceneType: 'flat-ui',
      depthScale: B.flatUi.depthScale,
      convergence: B.flatUi.convergence,
      curvature: aspect > B.wideAspectThreshold ? B.flatUi.wideCurvature : B.flatUi.stdCurvature,
      reason: 'Low depth variance; using subtle VR-safe relief',
    };
  }

  // Foreground person / portrait subject: keep FOCUS: POP convergence (<= 0.45) with
  // distortion-free linear relief so people stand out naturally without warping.
  if (nearRatio > B.foregroundMinNearRatio) {
    return {
      source: 'heuristic',
      sceneType: 'foreground',
      depthScale: B.foreground.depthScale,
      convergence: B.foreground.convergence,
      curvature: aspect > B.wideAspectThreshold ? B.foreground.wideCurvature : B.foreground.stdCurvature,
      reason: 'FOCUS: POP distortion-free foreground person 3D separation within VAC comfort zone',
    };
  }

  // Wide landscape / medium-shot room with people: keep convergence in FOCUS: POP (0.41..0.44)
  // with calm curvature so horizons, walls, and people stay straight and volumetric.
  const Bal = B.balanced;
  return {
    source: 'heuristic',
    sceneType: aspect > B.wideAspectThreshold ? 'cinematic' : 'balanced',
    depthScale: Number(
      clamp(
        Bal.depthScaleBase + stdDev * Bal.depthScaleStdGain,
        Bal.depthScaleMin,
        Bal.depthScaleMax,
      ).toFixed(2),
    ),
    convergence: Number(clamp(Bal.convBase + mean * Bal.convMeanGain, Bal.convMin, Bal.convMax).toFixed(2)),
    curvature: aspect > B.ultraWideAspectThreshold ? Bal.ultraWideCurvature : Bal.stdCurvature,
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
  const timeout = setTimeout(() => controller.abort(), SCENE_TUNING_BOUNDS.ollamaTimeoutMs);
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
        options: {
          temperature: SCENE_TUNING_BOUNDS.ollamaTemperature,
          num_predict: SCENE_TUNING_BOUNDS.ollamaNumPredict,
        },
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
