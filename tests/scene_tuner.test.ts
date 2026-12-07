import { describe, expect, it } from 'vitest';
import { parseTuningJson, tuneFromDepthHistogram } from '../src/shared/scene_tuner';

describe('parseTuningJson', () => {
  it('extracts and clamps fenced JSON from Gemma responses', () => {
    const parsed = parseTuningJson(
      '```json\n' +
        '{"sceneType":"landscape","depthScale":1.8,"convergence":0.1,' +
        '"curvature":0.3,"reason":"wide mountain vista"}\n```',
      'ollama-gemma',
    );
    expect(parsed).toEqual({
      source: 'ollama-gemma',
      sceneType: 'landscape',
      depthScale: 0.55, // clamped from 1.8
      convergence: 0.2, // clamped from 0.1
      curvature: 0.3,
      reason: 'wide mountain vista',
    });
  });

  it('returns null for invalid JSON', () => {
    expect(parseTuningJson('not json', 'chrome-ai')).toBeNull();
  });
});

describe('tuneFromDepthHistogram', () => {
  it('picks subtle relief for flat scenes and stronger relief for foreground scenes', () => {
    const flat = new Uint8Array(64 * 64).fill(128);
    expect(tuneFromDepthHistogram(flat, 64, 64).sceneType).toBe('flat-ui');

    const mixed = new Uint8Array(160 * 90);
    for (let i = 0; i < mixed.length; i++) {
      mixed[i] = i % 2 === 0 ? 230 : 40;
    }
    const fg = tuneFromDepthHistogram(mixed, 160, 90);
    expect(fg.sceneType).toBe('foreground');
    expect(fg.depthScale).toBeGreaterThanOrEqual(0.2);
    expect(fg.convergence).toBeGreaterThanOrEqual(0.6);
  });
});
