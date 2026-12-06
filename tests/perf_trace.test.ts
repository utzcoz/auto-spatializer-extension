import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  isPerfTracingEnabled,
  setPerfTracingEnabled,
  traceAsync,
  traceEnd,
  traceInstant,
  traceStart,
  traceSync,
} from '../src/shared/perf_trace';

describe('perf_trace', () => {
  afterEach(() => {
    setPerfTracingEnabled(false);
    vi.restoreAllMocks();
  });

  it('has zero Performance API calls when disabled', () => {
    setPerfTracingEnabled(false);
    expect(isPerfTracingEnabled()).toBe(false);

    const markSpy = vi.spyOn(performance, 'mark');
    const measureSpy = vi.spyOn(performance, 'measure');
    const clearMarksSpy = vi.spyOn(performance, 'clearMarks');
    const clearMeasuresSpy = vi.spyOn(performance, 'clearMeasures');

    const span = traceStart('AS:test.disabled', 'AutoSpatializer: Pipeline');
    expect(span).toBeNull();
    traceEnd(span, [['k', 1]]);
    traceInstant('AS:test.marker', 'AutoSpatializer: DOM', [['v', true]]);
    const syncVal = traceSync('AS:test.sync', 'AutoSpatializer: Renderer', () => 42);
    expect(syncVal).toBe(42);

    expect(markSpy).not.toHaveBeenCalled();
    expect(measureSpy).not.toHaveBeenCalled();
    expect(clearMarksSpy).not.toHaveBeenCalled();
    expect(clearMeasuresSpy).not.toHaveBeenCalled();
  });

  it('emits DevTools/Perfetto track metadata and cleans up marks/measures when enabled', async () => {
    setPerfTracingEnabled(true);
    expect(isPerfTracingEnabled()).toBe(true);

    const markSpy = vi.spyOn(performance, 'mark');
    const measureSpy = vi.spyOn(performance, 'measure');
    const clearMarksSpy = vi.spyOn(performance, 'clearMarks');
    const clearMeasuresSpy = vi.spyOn(performance, 'clearMeasures');

    const res = await traceAsync(
      'AS:ort.sessionRun',
      'AutoSpatializer: Inference',
      async () => 'ok',
      [
        ['backend', 'wasm'],
        ['width', 252],
      ],
    );
    expect(res).toBe('ok');

    expect(markSpy).toHaveBeenCalledTimes(1);
    expect(measureSpy).toHaveBeenCalledTimes(1);
    const [measureName, measureOpts] = measureSpy.mock.calls[0] as [
      string,
      { detail?: { devtools?: Record<string, unknown> } },
    ];
    expect(measureName).toBe('AS:ort.sessionRun');
    expect(measureOpts.detail?.devtools).toMatchObject({
      dataType: 'track-entry',
      track: 'AutoSpatializer: Inference',
      trackGroup: 'AutoSpatializer',
      properties: [
        ['backend', 'wasm'],
        ['width', 252],
      ],
    });
    expect(clearMarksSpy).toHaveBeenCalledTimes(1);
    expect(clearMeasuresSpy).toHaveBeenCalledWith('AS:ort.sessionRun');

    traceInstant('AS:page.snap', 'AutoSpatializer: Pipeline', [['count', 3]]);
    expect(markSpy).toHaveBeenCalledTimes(2);
    expect(markSpy.mock.calls[1][0]).toBe('AS:page.snap');
    expect(
      (markSpy.mock.calls[1][1] as { detail?: { devtools?: { dataType?: string } } })?.detail
        ?.devtools?.dataType,
    ).toBe('marker');
  });

  it('closes spans even when traced synchronous or async functions throw', async () => {
    setPerfTracingEnabled(true);
    const measureSpy = vi.spyOn(performance, 'measure');
    const clearMarksSpy = vi.spyOn(performance, 'clearMarks');

    expect(() =>
      traceSync('AS:err.sync', 'AutoSpatializer: DOM', () => {
        throw new Error('sync boom');
      }),
    ).toThrow('sync boom');

    await expect(
      traceAsync('AS:err.async', 'AutoSpatializer: Worker', async () => {
        throw new Error('async boom');
      }),
    ).rejects.toThrow('async boom');

    expect(measureSpy).toHaveBeenCalledTimes(2);
    expect(measureSpy.mock.calls[0][0]).toBe('AS:err.sync');
    expect(measureSpy.mock.calls[1][0]).toBe('AS:err.async');
    expect(clearMarksSpy).toHaveBeenCalledTimes(2);
  });
});
