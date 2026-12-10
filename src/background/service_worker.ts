import { uint8ToBase64 } from '../shared/depth_preprocess';
import { initPerfTracingFromStorage, isPerfTracingEnabled, traceEnd, traceStart } from '../shared/perf_trace';
import { isAllowedImageMime, isSafeImageFetchUrl, shouldIncludeCredentials } from '../shared/security';
import { getSettings } from '../shared/storage';
import type { CaptureSessionInfo, DepthModelId, RuntimeRequest, SrModelId } from '../shared/types';

initPerfTracingFromStorage();

const OFFSCREEN_URL = 'offscreen.html';
const MAX_FETCH_IMAGE_BYTES = 15 * 1024 * 1024;
const CAPTURE_SESSION_TTL_MS = 60_000;
const PENDING_VIDEO_RESUME_TTL_MS = 90_000;
const PENDING_RESUME_STORAGE_KEY = 'as_pending_video_resume';
const ACTIVE_VIEWER_STORAGE_KEY = 'as_active_xr_viewer';

let offscreenCreating: Promise<void> | null = null;
let offscreenKnownReady = false;
let cachedModelBaseUrl: string | null = null;
let cachedSrModelBaseUrl: string | null = null;
let cachedDepthModel: DepthModelId | null = null;
let cachedSrModel: SrModelId | null = null;

chrome.storage?.onChanged?.addListener((changes, areaName) => {
  if (areaName === 'local' && 'modelBaseUrl' in changes) {
    cachedModelBaseUrl =
      typeof changes.modelBaseUrl.newValue === 'string' ? changes.modelBaseUrl.newValue : null;
  }
  if (areaName === 'local' && 'srModelBaseUrl' in changes) {
    cachedSrModelBaseUrl =
      typeof changes.srModelBaseUrl.newValue === 'string' ? changes.srModelBaseUrl.newValue : null;
  }
  if (areaName === 'local' && 'depthModel' in changes) {
    cachedDepthModel =
      typeof changes.depthModel.newValue === 'string' ? (changes.depthModel.newValue as DepthModelId) : null;
  }
  if (areaName === 'local' && 'srModel' in changes) {
    cachedSrModel =
      typeof changes.srModel.newValue === 'string' ? (changes.srModel.newValue as SrModelId) : null;
  }
});
const captureSessions = new Map<string, { info: CaptureSessionInfo; createdAt: number }>();
let activeSpatialSession: {
  tabId: number;
  frameId: number;
  sessionId: string;
} | null = null;
let activeViewerTabId: number | null = null;
let activeViewerSourceTabId: number | null = null;
let activeViewerHydrated = false;
const extensionMutedTabs = new Set<number>();

async function hydrateActiveViewer(): Promise<void> {
  if (activeViewerHydrated) {
    return;
  }
  activeViewerHydrated = true;
  try {
    const res = await chrome.storage?.session?.get?.(ACTIVE_VIEWER_STORAGE_KEY);
    const saved = res?.[ACTIVE_VIEWER_STORAGE_KEY] as
      | { viewerTabId?: number | null; sourceTabId?: number | null }
      | undefined;
    if (saved && activeViewerTabId === null && typeof saved.viewerTabId === 'number') {
      activeViewerTabId = saved.viewerTabId;
      activeViewerSourceTabId = typeof saved.sourceTabId === 'number' ? saved.sourceTabId : null;
    }
  } catch {
    // Session storage unavailable in some test environments.
  }
}

function persistActiveViewer(): void {
  void chrome.storage?.session
    ?.set?.({
      [ACTIVE_VIEWER_STORAGE_KEY]:
        activeViewerTabId !== null
          ? { viewerTabId: activeViewerTabId, sourceTabId: activeViewerSourceTabId }
          : null,
    })
    ?.catch?.(() => {});
}
const pendingVideoResume = new Map<number, { wasInXr: boolean; expiresAt: number }>();
let pendingResumeHydrated = false;

async function hydratePendingVideoResume(): Promise<void> {
  if (pendingResumeHydrated) {
    return;
  }
  pendingResumeHydrated = true;
  try {
    const res = await chrome.storage?.session?.get?.(PENDING_RESUME_STORAGE_KEY);
    const saved = res?.[PENDING_RESUME_STORAGE_KEY] as
      | Record<string, { wasInXr?: boolean; expiresAt?: number }>
      | undefined;
    if (saved && typeof saved === 'object') {
      const now = Date.now();
      for (const [key, val] of Object.entries(saved)) {
        const tabId = Number(key);
        if (
          Number.isInteger(tabId) &&
          val &&
          typeof val.expiresAt === 'number' &&
          val.expiresAt > now &&
          !pendingVideoResume.has(tabId)
        ) {
          pendingVideoResume.set(tabId, {
            wasInXr: Boolean(val.wasInXr),
            expiresAt: val.expiresAt,
          });
        }
      }
    }
  } catch {
    // Session storage unavailable in some test environments; fall back to memory map.
  }
}

function persistPendingVideoResume(): void {
  const now = Date.now();
  const record: Record<string, { wasInXr: boolean; expiresAt: number }> = {};
  for (const [tabId, entry] of pendingVideoResume.entries()) {
    if (entry.expiresAt > now) {
      record[String(tabId)] = entry;
    } else {
      pendingVideoResume.delete(tabId);
    }
  }
  void chrome.storage?.session?.set?.({ [PENDING_RESUME_STORAGE_KEY]: record })?.catch?.(() => {});
}

async function restoreExtensionMutedTabs(excludeTabId?: number): Promise<void> {
  for (const tabId of [...extensionMutedTabs]) {
    if (tabId === excludeTabId) {
      continue;
    }
    extensionMutedTabs.delete(tabId);
    await chrome.tabs.update(tabId, { muted: false }).catch(() => {});
  }
}

async function handleSpatialAudioFocus(
  sender: chrome.runtime.MessageSender,
  sessionId: string,
  active: boolean,
): Promise<void> {
  const tabId = sender.tab?.id;
  const frameId = sender.frameId ?? 0;
  if (typeof tabId !== 'number') {
    return;
  }

  if (active) {
    if (activeViewerTabId !== null && activeViewerTabId !== tabId) {
      const oldViewerId = activeViewerTabId;
      activeViewerTabId = null;
      activeViewerSourceTabId = null;
      await chrome.tabs.remove(oldViewerId).catch(() => {});
    }

    if (activeSpatialSession && activeSpatialSession.tabId !== tabId) {
      const prevTabId = activeSpatialSession.tabId;
      await chrome.tabs
        .sendMessage(prevTabId, {
          type: 'CLOSE_SPATIAL_OVERLAY',
          reason: 'superseded',
        })
        .catch(() => {});
      const prevTab = await chrome.tabs.get(prevTabId).catch(() => null);
      if (prevTab && !prevTab.mutedInfo?.muted) {
        await chrome.tabs.update(prevTabId, { muted: true }).catch(() => {});
        extensionMutedTabs.add(prevTabId);
      }
    }

    await restoreExtensionMutedTabs(
      activeSpatialSession?.tabId !== tabId ? activeSpatialSession?.tabId : undefined,
    );
    if (extensionMutedTabs.has(tabId)) {
      extensionMutedTabs.delete(tabId);
      await chrome.tabs.update(tabId, { muted: false }).catch(() => {});
    }

    activeSpatialSession = { tabId, frameId, sessionId };
    await chrome.tabs
      .sendMessage(tabId, {
        type: 'SYNC_FRAME_AUDIO_FOCUS',
        activeSessionId: sessionId,
        active: true,
      })
      .catch(() => {});
    return;
  }

  if (activeSpatialSession?.sessionId === sessionId) {
    activeSpatialSession = null;
    await chrome.tabs
      .sendMessage(tabId, {
        type: 'SYNC_FRAME_AUDIO_FOCUS',
        activeSessionId: sessionId,
        active: false,
      })
      .catch(() => {});
    await restoreExtensionMutedTabs();
  }
}

function isExtensionPageSender(sender: chrome.runtime.MessageSender, pagePath = ''): boolean {
  const expectedPrefix = chrome.runtime.getURL(pagePath);
  return Boolean(sender.url?.startsWith(expectedPrefix));
}

function pruneExpiredCaptureSessions(now = Date.now()): void {
  for (const [id, entry] of captureSessions) {
    if (now - entry.createdAt > CAPTURE_SESSION_TTL_MS) {
      captureSessions.delete(id);
    }
  }
}

async function hasOffscreenDocument(): Promise<boolean> {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_URL);
  const runtimeWithContexts = chrome.runtime as unknown as {
    getContexts?: (filter: { contextTypes?: string[]; documentUrls?: string[] }) => Promise<Array<unknown>>;
  };
  if (runtimeWithContexts.getContexts) {
    const contexts = await runtimeWithContexts.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT'],
      documentUrls: [offscreenUrl],
    });
    return contexts.length > 0;
  }
  return false;
}

async function ensureOffscreenDocument(): Promise<void> {
  if (await hasOffscreenDocument()) {
    return;
  }
  if (offscreenCreating) {
    await offscreenCreating;
    return;
  }
  offscreenCreating = chrome.offscreen
    .createDocument({
      url: OFFSCREEN_URL,
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: 'Run local WebGPU/WASM ONNX depth estimation for 2D-to-3D WebXR rendering.',
    })
    .catch(async (err) => {
      // Ignore duplicate creation races if another caller just opened it.
      if (!(await hasOffscreenDocument())) {
        throw err;
      }
    })
    .finally(() => {
      offscreenCreating = null;
    });
  await offscreenCreating;
  offscreenKnownReady = true;
}

async function resolveCachedModelConfig(): Promise<{
  modelBaseUrl: string;
  srModelBaseUrl: string;
  depthModel: DepthModelId;
  srModel: SrModelId;
}> {
  if (
    cachedModelBaseUrl !== null &&
    cachedSrModelBaseUrl !== null &&
    cachedDepthModel !== null &&
    cachedSrModel !== null
  ) {
    return {
      modelBaseUrl: cachedModelBaseUrl,
      srModelBaseUrl: cachedSrModelBaseUrl,
      depthModel: cachedDepthModel,
      srModel: cachedSrModel,
    };
  }
  const settings = await getSettings();
  cachedModelBaseUrl = settings.modelBaseUrl;
  cachedSrModelBaseUrl = settings.srModelBaseUrl;
  cachedDepthModel = settings.depthModel;
  cachedSrModel = settings.srModel;
  return {
    modelBaseUrl: cachedModelBaseUrl,
    srModelBaseUrl: cachedSrModelBaseUrl,
    depthModel: cachedDepthModel,
    srModel: cachedSrModel,
  };
}

async function forwardToOffscreen(message: Record<string, unknown>): Promise<unknown> {
  const span = traceStart('AS:sw.forwardToOffscreen', 'AutoSpatializer: Worker');
  try {
    const [{ modelBaseUrl, srModelBaseUrl, depthModel, srModel }] = await Promise.all([
      resolveCachedModelConfig(),
      offscreenKnownReady ? Promise.resolve() : ensureOffscreenDocument(),
    ]);
    const envelope = {
      ...message,
      modelBaseUrl,
      srModelBaseUrl,
      depthModel,
      srModel,
      perfettoTracing: isPerfTracingEnabled(),
      target: 'offscreen',
    };
    try {
      return await chrome.runtime.sendMessage(envelope);
    } catch {
      // Re-create offscreen document once if MV3 suspended or closed it between frames.
      offscreenKnownReady = false;
      await ensureOffscreenDocument();
      return await chrome.runtime.sendMessage(envelope);
    }
  } finally {
    if (span) {
      traceEnd(span, [['type', String(message.type ?? '')]]);
    }
  }
}

async function fetchImageAsDataUrl(url: string, senderUrl?: string): Promise<string> {
  if (!isSafeImageFetchUrl(url)) {
    throw new Error('Blocked unsafe or unsupported image URL');
  }
  const fetchSpan = traceStart('AS:sw.fetchImageDataUrl', 'AutoSpatializer: Worker');
  try {
    const useCredentials = shouldIncludeCredentials(url, senderUrl);
    const credentials: RequestCredentials = useCredentials ? 'include' : 'omit';
    let res: Response;
    try {
      res = await fetch(url, { credentials });
    } catch (err) {
      if (!useCredentials) {
        throw err;
      }
      res = await fetch(url, { credentials: 'omit' });
    }
    if (!res.ok && useCredentials) {
      const retry = await fetch(url, { credentials: 'omit' }).catch(() => null);
      if (retry?.ok) {
        res = retry;
      }
    }
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching image`);
    }
    if (res.url && !isSafeImageFetchUrl(res.url)) {
      throw new Error('Blocked unsafe redirected image URL');
    }
    const mime = isAllowedImageMime(res.headers.get('content-type'));
    if (!mime) {
      throw new Error('Rejected non-image Content-Type from proxied URL');
    }
    const contentLength = Number(res.headers.get('content-length') ?? 0);
    if (contentLength > MAX_FETCH_IMAGE_BYTES) {
      throw new Error('Image exceeds 15 MB size limit');
    }
    const buffer = await res.arrayBuffer();
    if (buffer.byteLength > MAX_FETCH_IMAGE_BYTES) {
      throw new Error('Image exceeds 15 MB size limit');
    }
    const base64 = uint8ToBase64(new Uint8Array(buffer));
    return `data:${mime};base64,${base64}`;
  } finally {
    traceEnd(fetchSpan);
  }
}

async function openTabCaptureViewer(
  sender: chrome.runtime.MessageSender,
  request: Extract<RuntimeRequest, { type: 'OPEN_TAB_CAPTURE_VIEWER' }>,
): Promise<{ ok: boolean; error?: string }> {
  if (!chrome.tabCapture?.getMediaStreamId) {
    return {
      ok: false,
      error: 'Tab capture is unavailable on this platform/browser build',
    };
  }
  const sourceTabId = request.sourceTabId ?? sender.tab?.id;
  if (sourceTabId === undefined) {
    return { ok: false, error: 'Missing source tab id for tab capture' };
  }

  const streamId = await new Promise<string>((resolve, reject) => {
    chrome.tabCapture.getMediaStreamId({ targetTabId: sourceTabId }, (id) => {
      const lastError = chrome.runtime.lastError;
      if (lastError) {
        reject(new Error(lastError.message));
        return;
      }
      if (!id) {
        reject(new Error('Empty tabCapture stream ID'));
        return;
      }
      resolve(id);
    });
  });

  pruneExpiredCaptureSessions();
  const sessionId = crypto.randomUUID();
  captureSessions.set(sessionId, {
    createdAt: Date.now(),
    info: {
      sessionId,
      streamId,
      sourceTabId,
      cropRect: request.cropRect,
      mediaType: request.mediaType,
      title: request.title,
    },
  });

  await hydrateActiveViewer();
  if (activeViewerTabId !== null) {
    const oldViewerId = activeViewerTabId;
    activeViewerTabId = null;
    activeViewerSourceTabId = null;
    persistActiveViewer();
    await chrome.tabs.remove(oldViewerId).catch(() => {});
  }

  const viewerUrl = chrome.runtime.getURL(`viewer.html?session=${encodeURIComponent(sessionId)}`);
  const windowId = request.windowId ?? sender.tab?.windowId;
  const createdTab = await chrome.tabs
    .create(
      typeof windowId === 'number'
        ? { url: viewerUrl, active: true, windowId }
        : { url: viewerUrl, active: true },
    )
    .catch(() => chrome.tabs.create({ url: viewerUrl, active: true }));
  activeViewerTabId = createdTab.id ?? null;
  activeViewerSourceTabId = sourceTabId;
  persistActiveViewer();
  return { ok: true };
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || message.target === 'offscreen') {
    return false;
  }
  if (sender.id !== chrome.runtime.id) {
    return false;
  }

  const req = message as RuntimeRequest | { type: 'RELEASE_SESSION'; sessionId: string };

  if (
    (req.type === 'PRELOAD_MODEL' || req.type === 'PRELOAD_SR_MODEL' || req.type === 'CLEAR_MODEL_CACHE') &&
    !isExtensionPageSender(sender)
  ) {
    sendResponse({ error: 'Unauthorized model cache action' });
    return false;
  }

  if (
    req.type === 'ESTIMATE_DEPTH' ||
    req.type === 'TUNE_SCENE' ||
    req.type === 'GET_MODEL_STATUS' ||
    req.type === 'PRELOAD_MODEL' ||
    req.type === 'CLEAR_MODEL_CACHE' ||
    req.type === 'SUPER_RESOLVE_FRAME' ||
    req.type === 'GET_SR_MODEL_STATUS' ||
    req.type === 'PRELOAD_SR_MODEL' ||
    req.type === 'RELEASE_SESSION'
  ) {
    void forwardToOffscreen(req as Record<string, unknown>)
      .then(sendResponse)
      .catch((err) => {
        sendResponse({
          error: err instanceof Error ? err.message : String(err),
        });
      });
    return true;
  }

  if (req.type === 'FETCH_IMAGE_DATA_URL') {
    void fetchImageAsDataUrl(req.url, sender.url)
      .then((dataUrl) => sendResponse({ dataUrl }))
      .catch((err) => {
        sendResponse({
          error: err instanceof Error ? err.message : String(err),
        });
      });
    return true;
  }

  if (req.type === 'CAPTURE_VISIBLE_TAB') {
    if (!chrome.tabs?.captureVisibleTab) {
      sendResponse({ error: 'Visible tab capture unavailable on this platform' });
      return false;
    }
    const tab = sender.tab;
    const quality = Math.max(55, Math.min(92, Math.round(req.quality ?? 84)));
    const capSpan = traceStart('AS:sw.captureVisibleTab', 'AutoSpatializer: Worker');
    void (async () => {
      try {
        let targetWindowId = tab?.windowId;
        if (tab?.active !== true || targetWindowId === undefined) {
          // On Wayland/Gamescope window focus switches, sender.tab.active can briefly lag;
          // re-check the live active tab before rejecting.
          const [activeTab] = await chrome.tabs
            .query(
              targetWindowId !== undefined
                ? { active: true, windowId: targetWindowId }
                : { active: true, lastFocusedWindow: true },
            )
            .catch(() => []);
          if (!activeTab || (tab?.id !== undefined && activeTab.id !== tab.id)) {
            sendResponse({ error: 'Tab is not active' });
            return;
          }
          targetWindowId = activeTab.windowId;
        }
        const dataUrl = await chrome.tabs.captureVisibleTab(targetWindowId, {
          format: 'jpeg',
          quality,
        });
        sendResponse({ dataUrl });
      } catch (err) {
        sendResponse({
          error: err instanceof Error ? err.message : String(err),
        });
      } finally {
        traceEnd(capSpan);
      }
    })();
    return true;
  }

  if (req.type === 'OPEN_TAB_CAPTURE_VIEWER') {
    void openTabCaptureViewer(sender, req)
      .then(sendResponse)
      .catch((err) => {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      });
    return true;
  }

  if (req.type === 'GET_CAPTURE_SESSION') {
    if (!isExtensionPageSender(sender, 'viewer.html')) {
      sendResponse(null);
      return false;
    }
    pruneExpiredCaptureSessions();
    const entry = captureSessions.get(req.sessionId);
    if (entry) {
      captureSessions.delete(req.sessionId);
    }
    sendResponse(entry?.info ?? null);
    return false;
  }

  if (req.type === 'CLOSE_VIEWER_AND_RETURN') {
    if (!isExtensionPageSender(sender, 'viewer.html')) {
      sendResponse({ ok: false });
      return false;
    }
    const viewerTabId = sender.tab?.id;
    const sourceTabId = req.sourceTabId;
    void (async () => {
      if (typeof sourceTabId === 'number') {
        await chrome.tabs.update(sourceTabId, { active: true }).catch(() => {});
      }
      if (typeof viewerTabId === 'number') {
        await chrome.tabs.remove(viewerTabId).catch(() => {});
      }
      sendResponse({ ok: true });
    })();
    return true;
  }

  if (req.type === 'SPATIAL_AUDIO_FOCUS') {
    void handleSpatialAudioFocus(sender, req.sessionId, req.active).then(() => sendResponse({ ok: true }));
    return true;
  }

  if (req.type === 'SET_PENDING_VIDEO_RESUME') {
    const tabId = sender.tab?.id;
    if (typeof tabId === 'number') {
      pendingVideoResume.set(tabId, {
        wasInXr: Boolean(req.wasInXr),
        expiresAt: Date.now() + PENDING_VIDEO_RESUME_TTL_MS,
      });
      persistPendingVideoResume();
    }
    sendResponse({ ok: typeof tabId === 'number' });
    return false;
  }

  if (req.type === 'CLEAR_PENDING_VIDEO_RESUME') {
    const tabId = sender.tab?.id;
    if (typeof tabId === 'number') {
      pendingVideoResume.delete(tabId);
      persistPendingVideoResume();
    }
    sendResponse({ ok: true });
    return false;
  }

  if (req.type === 'PEEK_PENDING_VIDEO_RESUME') {
    const tabId = sender.tab?.id;
    void (async () => {
      await hydratePendingVideoResume();
      if (typeof tabId === 'number') {
        const entry = pendingVideoResume.get(tabId);
        if (entry && entry.expiresAt > Date.now()) {
          sendResponse({ resume: true, wasInXr: entry.wasInXr });
          return;
        }
        if (entry) {
          pendingVideoResume.delete(tabId);
          persistPendingVideoResume();
        }
      }
      sendResponse({ resume: false, wasInXr: false });
    })();
    return true;
  }

  if (req.type === 'CONSUME_PENDING_VIDEO_RESUME') {
    const tabId = sender.tab?.id;
    void (async () => {
      await hydratePendingVideoResume();
      if (typeof tabId === 'number') {
        const entry = pendingVideoResume.get(tabId);
        pendingVideoResume.delete(tabId);
        persistPendingVideoResume();
        if (entry && entry.expiresAt > Date.now()) {
          sendResponse({ resume: true, wasInXr: entry.wasInXr });
          return;
        }
      }
      sendResponse({ resume: false, wasInXr: false });
    })();
    return true;
  }

  if (req.type === 'FOCUS_TAB_FOR_XR_RESUME') {
    const tabId = sender.tab?.id;
    const windowId = sender.tab?.windowId;
    void (async () => {
      if (typeof windowId === 'number') {
        await chrome.windows?.update?.(windowId, { focused: true }).catch(() => {});
      }
      if (typeof tabId === 'number') {
        await chrome.tabs.update(tabId, { active: true }).catch(() => {});
      }
      sendResponse({ ok: true });
    })();
    return true;
  }

  if (req.type === 'CHECK_CAPTURED_TAB_MEDIA') {
    const tabId = sender.tab?.id;
    void (async () => {
      await hydrateActiveViewer();
      const captured =
        typeof tabId === 'number' && activeViewerTabId !== null && activeViewerSourceTabId === tabId;
      sendResponse({ captured });
    })();
    return true;
  }

  if (req.type === 'VIEWER_READY') {
    const viewerTabId = sender.tab?.id;
    void (async () => {
      await hydrateActiveViewer();
      if (typeof viewerTabId === 'number') {
        activeViewerTabId = viewerTabId;
      }
      if (typeof req.sourceTabId === 'number') {
        activeViewerSourceTabId = req.sourceTabId;
      }
      persistActiveViewer();
      if (typeof activeViewerSourceTabId === 'number') {
        void chrome.tabs
          .sendMessage(activeViewerSourceTabId, { type: 'SYNC_CAPTURED_TAB_MEDIA' })
          .catch(() => {});
      }
      sendResponse({ ok: true });
    })();
    return true;
  }

  if (req.type === 'UPDATE_CAPTURE_MEDIA') {
    const tabId = sender.tab?.id;
    void (async () => {
      await hydrateActiveViewer();
      if (typeof tabId === 'number' && activeViewerTabId !== null && activeViewerSourceTabId === tabId) {
        void chrome.tabs
          .sendMessage(activeViewerTabId, {
            type: 'UPDATE_CAPTURE_MEDIA',
            cropRect: req.cropRect,
            title: req.title,
          })
          .catch(() => {});
      }
      sendResponse({ ok: true });
    })();
    return true;
  }

  if (req.type === 'CAPTURE_VIDEO_STATE') {
    const tabId = sender.tab?.id;
    void (async () => {
      await hydrateActiveViewer();
      if (typeof tabId === 'number' && activeViewerTabId !== null && activeViewerSourceTabId === tabId) {
        void chrome.tabs
          .sendMessage(activeViewerTabId, {
            type: 'CAPTURE_VIDEO_STATE',
            state: req.state,
          })
          .catch(() => {});
      }
      sendResponse({ ok: true });
    })();
    return true;
  }

  if (req.type === 'CAPTURE_VIDEO_ACTION') {
    void (async () => {
      await hydrateActiveViewer();
      const targetTabId = req.sourceTabId ?? activeViewerSourceTabId;
      if (typeof targetTabId === 'number') {
        void chrome.tabs
          .sendMessage(targetTabId, {
            type: 'CAPTURE_VIDEO_ACTION',
            action: req.action,
          })
          .catch(() => {});
      }
      sendResponse({ ok: true });
    })();
    return true;
  }

  return false;
});

chrome.tabs?.onUpdated?.addListener((updatedTabId, changeInfo, tab) => {
  if (changeInfo.status === 'loading') {
    // A real new page load started in this tab: if it was in WebXR, bring the Chromium window
    // back to the foreground cleanly in case beforeunload raced with document teardown.
    void hydratePendingVideoResume().then(async () => {
      const entry = pendingVideoResume.get(updatedTabId);
      if (entry?.wasInXr && entry.expiresAt > Date.now()) {
        if (typeof tab?.windowId === 'number') {
          await chrome.windows?.update?.(tab.windowId, { focused: true }).catch(() => {});
        }
        await chrome.tabs.update(updatedTabId, { active: true }).catch(() => {});
      }
    });
  }
  if (changeInfo.status !== 'complete' && !changeInfo.url) {
    return;
  }
  void hydrateActiveViewer().then(() => {
    if (activeViewerTabId !== null && activeViewerSourceTabId === updatedTabId) {
      // Source tab navigated to a new season/episode page (MPA or SPA) while XR Tab viewer is
      // streaming: ask the source tab's content script to auto-play and sync cropRect + HUD state.
      void chrome.tabs.sendMessage(updatedTabId, { type: 'SYNC_CAPTURED_TAB_MEDIA' }).catch(() => {});
    }
  });
});

chrome.tabs?.onCreated?.addListener((createdTab) => {
  const newTabId = createdTab.id;
  const openerTabId = createdTab.openerTabId;
  if (typeof newTabId !== 'number' || typeof openerTabId !== 'number') {
    return;
  }
  void hydratePendingVideoResume().then(() => {
    const openerEntry = pendingVideoResume.get(openerTabId);
    if (openerEntry && openerEntry.expiresAt > Date.now()) {
      pendingVideoResume.set(newTabId, {
        wasInXr: openerEntry.wasInXr,
        expiresAt: Date.now() + PENDING_VIDEO_RESUME_TTL_MS,
      });
      persistPendingVideoResume();
    }
  });
});

chrome.tabs?.onRemoved?.addListener((removedTabId) => {
  if (pendingVideoResume.delete(removedTabId)) {
    persistPendingVideoResume();
  }
  void hydrateActiveViewer().then(() => {
    if (removedTabId === activeViewerTabId) {
      activeViewerTabId = null;
      activeViewerSourceTabId = null;
      persistActiveViewer();
    } else if (removedTabId === activeViewerSourceTabId) {
      activeViewerSourceTabId = null;
      persistActiveViewer();
    }
  });
  extensionMutedTabs.delete(removedTabId);
  if (activeViewerTabId === removedTabId) {
    activeViewerTabId = null;
  }
  if (activeSpatialSession?.tabId === removedTabId) {
    activeSpatialSession = null;
    void restoreExtensionMutedTabs();
  }
});
