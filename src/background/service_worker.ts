import { uint8ToBase64 } from '../shared/depth_preprocess';
import { getSettings } from '../shared/storage';
import type { CaptureSessionInfo, RuntimeRequest } from '../shared/types';

const OFFSCREEN_URL = 'offscreen.html';
const MAX_FETCH_IMAGE_BYTES = 15 * 1024 * 1024;

let offscreenCreating: Promise<void> | null = null;
const captureSessions = new Map<string, CaptureSessionInfo>();

async function hasOffscreenDocument(): Promise<boolean> {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_URL);
  const runtimeWithContexts = chrome.runtime as unknown as {
    getContexts?: (filter: {
      contextTypes?: string[];
      documentUrls?: string[];
    }) => Promise<Array<unknown>>;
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
      justification:
        'Run local WebGPU/WASM ONNX depth estimation for 2D-to-3D WebXR rendering.',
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
}

async function forwardToOffscreen(
  message: Record<string, unknown>,
): Promise<unknown> {
  const [settings] = await Promise.all([getSettings(), ensureOffscreenDocument()]);
  return chrome.runtime.sendMessage({
    ...message,
    modelBaseUrl: settings.modelBaseUrl,
    target: 'offscreen',
  });
}

async function fetchImageAsDataUrl(url: string): Promise<string> {
  const parsed = new URL(url);
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported image protocol: ${parsed.protocol}`);
  }
  let res: Response;
  try {
    res = await fetch(url, { credentials: 'include' });
  } catch {
    res = await fetch(url);
  }
  if (!res.ok) {
    const retry = await fetch(url).catch(() => null);
    if (retry?.ok) {
      res = retry;
    }
  }
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching image`);
  }
  const contentLength = Number(res.headers.get('content-length') ?? 0);
  if (contentLength > MAX_FETCH_IMAGE_BYTES) {
    throw new Error('Image exceeds 15 MB size limit');
  }
  const buffer = await res.arrayBuffer();
  if (buffer.byteLength > MAX_FETCH_IMAGE_BYTES) {
    throw new Error('Image exceeds 15 MB size limit');
  }
  const mime = res.headers.get('content-type')?.split(';')[0] || 'image/png';
  const base64 = uint8ToBase64(new Uint8Array(buffer));
  return `data:${mime};base64,${base64}`;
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
  const sourceTabId = sender.tab?.id;
  if (sourceTabId === undefined) {
    return { ok: false, error: 'Missing source tab id for tab capture' };
  }

  const streamId = await new Promise<string>((resolve, reject) => {
    chrome.tabCapture.getMediaStreamId(
      { targetTabId: sourceTabId },
      (id) => {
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
      },
    );
  });

  const sessionId = crypto.randomUUID();
  captureSessions.set(sessionId, {
    sessionId,
    streamId,
    sourceTabId,
    cropRect: request.cropRect,
    mediaType: request.mediaType,
    title: request.title,
  });

  const viewerUrl = chrome.runtime.getURL(
    `viewer.html?session=${encodeURIComponent(sessionId)}`,
  );
  await chrome.tabs.create({ url: viewerUrl, active: true });
  return { ok: true };
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || message.target === 'offscreen') {
    return false;
  }

  const req = message as RuntimeRequest | { type: 'RELEASE_SESSION'; sessionId: string };

  if (
    req.type === 'ESTIMATE_DEPTH' ||
    req.type === 'TUNE_SCENE' ||
    req.type === 'GET_MODEL_STATUS' ||
    req.type === 'PRELOAD_MODEL' ||
    req.type === 'CLEAR_MODEL_CACHE' ||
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
    void fetchImageAsDataUrl(req.url)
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
    if (!tab || tab.active !== true || tab.windowId === undefined) {
      sendResponse({ error: 'Tab is not active' });
      return false;
    }
    void chrome.tabs
      .captureVisibleTab(tab.windowId, { format: 'jpeg', quality: 90 })
      .then((dataUrl) => sendResponse({ dataUrl }))
      .catch((err) => {
        sendResponse({
          error: err instanceof Error ? err.message : String(err),
        });
      });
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
    const info = captureSessions.get(req.sessionId) ?? null;
    if (info) {
      captureSessions.delete(req.sessionId);
    }
    sendResponse(info);
    return false;
  }

  if (req.type === 'CLOSE_VIEWER_AND_RETURN') {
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

  return false;
});
