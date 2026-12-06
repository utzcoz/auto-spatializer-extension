export type PerfTraceTrack =
  | 'AutoSpatializer: DOM'
  | 'AutoSpatializer: Pipeline'
  | 'AutoSpatializer: Renderer'
  | 'AutoSpatializer: Worker'
  | 'AutoSpatializer: Inference';

export type PerfTracePropertyValue = string | number | boolean;
export type PerfTraceProperties = Array<[string, PerfTracePropertyValue]>;

export interface PerfTraceSpan {
  name: string;
  startMark: string;
  track: PerfTraceTrack;
}

const TRACK_COLORS: Record<PerfTraceTrack, string> = {
  'AutoSpatializer: DOM': 'secondary',
  'AutoSpatializer: Pipeline': 'primary',
  'AutoSpatializer: Renderer': 'tertiary',
  'AutoSpatializer: Worker': 'secondary-dark',
  'AutoSpatializer: Inference': 'primary-dark',
};

let tracingEnabled = Boolean(
  (globalThis as { __AUTO_SPATIALIZER_TRACE__?: boolean }).__AUTO_SPATIALIZER_TRACE__,
);
let nextSpanId = 0;
let storageInitialized = false;

export function isPerfTracingEnabled(): boolean {
  return tracingEnabled;
}

export function setPerfTracingEnabled(enabled: boolean): void {
  tracingEnabled = Boolean(enabled);
}

/**
 * Syncs `perfettoTracing` flag from `chrome.storage.local` and listens for live toggles.
 * Safe no-op in non-extension or unit test environments where `chrome.storage` is absent.
 */
export function initPerfTracingFromStorage(): void {
  if (storageInitialized || typeof chrome === 'undefined' || !chrome.storage?.local) {
    return;
  }
  storageInitialized = true;
  try {
    void chrome.storage.local
      .get({ perfettoTracing: false })
      .then((res) => {
        setPerfTracingEnabled(Boolean(res?.perfettoTracing));
      })
      .catch(() => {});
    chrome.storage.onChanged?.addListener((changes, areaName) => {
      if (areaName === 'local' && 'perfettoTracing' in changes) {
        setPerfTracingEnabled(Boolean(changes.perfettoTracing.newValue));
      }
    });
  } catch {
    // Ignore storage initialization errors outside active extension contexts.
  }
}

/**
 * Starts a Perfetto (`blink.user_timing`) trace slice when tracing is enabled.
 * Returns `null` immediately with zero allocations when tracing is disabled.
 */
export function traceStart(name: string, track: PerfTraceTrack): PerfTraceSpan | null {
  if (
    !tracingEnabled ||
    typeof performance === 'undefined' ||
    typeof performance.mark !== 'function'
  ) {
    return null;
  }
  const id = ++nextSpanId;
  const startMark = `__as_s:${id}:${name}`;
  try {
    performance.mark(startMark);
    return { name, startMark, track };
  } catch {
    return null;
  }
}

/** Ends a trace slice started with `traceStart()`, emitting Perfetto/DevTools track metadata. */
export function traceEnd(span: PerfTraceSpan | null, properties?: PerfTraceProperties): void {
  if (!span || typeof performance === 'undefined' || typeof performance.measure !== 'function') {
    return;
  }
  try {
    const devtoolsDetail: Record<string, unknown> = {
      dataType: 'track-entry',
      track: span.track,
      trackGroup: 'AutoSpatializer',
      color: TRACK_COLORS[span.track],
    };
    if (properties && properties.length > 0) {
      devtoolsDetail.properties = properties;
    }
    try {
      performance.measure(span.name, {
        start: span.startMark,
        detail: { devtools: devtoolsDetail },
      });
    } catch {
      performance.measure(span.name, span.startMark);
    }
  } catch {
    // Ignore missing mark / measure errors cleanly.
  } finally {
    try {
      performance.clearMarks(span.startMark);
      performance.clearMeasures(span.name);
    } catch {
      // Ignore cleanup errors.
    }
  }
}

/** Emits an instantaneous marker into `blink.user_timing` / Perfetto when tracing is enabled. */
export function traceInstant(
  name: string,
  track: PerfTraceTrack,
  properties?: PerfTraceProperties,
): void {
  if (
    !tracingEnabled ||
    typeof performance === 'undefined' ||
    typeof performance.mark !== 'function'
  ) {
    return;
  }
  try {
    const devtoolsDetail: Record<string, unknown> = {
      dataType: 'marker',
      track: track,
      trackGroup: 'AutoSpatializer',
      color: TRACK_COLORS[track],
    };
    if (properties && properties.length > 0) {
      devtoolsDetail.properties = properties;
    }
    try {
      performance.mark(name, { detail: { devtools: devtoolsDetail } });
    } catch {
      performance.mark(name);
    }
  } catch {
    // Ignore mark errors.
  } finally {
    try {
      performance.clearMarks(name);
    } catch {
      // Ignore cleanup errors.
    }
  }
}

/** Traces a synchronous function, closing the span even if `fn` throws. */
export function traceSync<T>(
  name: string,
  track: PerfTraceTrack,
  fn: () => T,
  properties?: PerfTraceProperties,
): T {
  const span = traceStart(name, track);
  if (!span) {
    return fn();
  }
  try {
    return fn();
  } finally {
    traceEnd(span, properties);
  }
}

/** Traces an async operation, closing the span even if the promise rejects. */
export async function traceAsync<T>(
  name: string,
  track: PerfTraceTrack,
  fn: () => Promise<T>,
  properties?: PerfTraceProperties,
): Promise<T> {
  const span = traceStart(name, track);
  if (!span) {
    return fn();
  }
  try {
    return await fn();
  } finally {
    traceEnd(span, properties);
  }
}
