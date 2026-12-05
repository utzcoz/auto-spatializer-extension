import { base64ToUint8 } from '../shared/depth_preprocess';
import { formatModelStatusLabel } from '../shared/model_cache';
import { SpatialRenderer } from '../shared/spatial_renderer';
import { saveSettings } from '../shared/storage';
import {
  IMAGE_DEPTH_MAX_DIM,
  VIDEO_RESOLUTION_MAX_DIM,
  type DepthEstimateResult,
  type ExtensionSettings,
  type ModelStatus,
  type NormalizedRect,
  type PageSpatializeStatus,
  type PreviewMode,
  type SceneTuning,
} from '../shared/types';
import { FrameSource, type FrameSourceInput } from './frame_source';

export interface SpatialOverlayCallbacks {
  onClose: () => void;
  onStatusChange?: (status: PageSpatializeStatus, detail?: string) => void;
  onCaptureHide?: (hidden: boolean) => void;
}

export class SpatialOverlay {
  private readonly target: FrameSourceInput;
  private readonly frameSource: FrameSource;
  private readonly callbacks: SpatialOverlayCallbacks;

  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: SpatialRenderer;
  private readonly statusPill: HTMLSpanElement;
  private readonly xrBtn: HTMLButtonElement;
  private readonly tabCaptureBtn: HTMLButtonElement;
  private readonly refreshPageBtn: HTMLButtonElement;
  private readonly playPauseBtn: HTMLButtonElement;

  private readonly depthInput: HTMLInputElement;
  private readonly curveInput: HTMLInputElement;
  private readonly convInput: HTMLInputElement;
  private readonly distanceInput: HTMLInputElement;
  private readonly comfortInput: HTMLInputElement;
  private readonly previewSelect: HTMLSelectElement;

  private settings: ExtensionSettings;
  private readonly sessionId = crypto.randomUUID();
  private disposed = false;
  private inFlight = false;
  private hasDepthResult = false;
  private hasTuned = false;
  private videoFrameHandle: number | null = null;
  private canvasFrameHandle: number | null = null;
  private statusPollTimer: number | null = null;
  private lastDepthSentAt = 0;
  private lastRefreshAt = 0;
  private triedCroppedFallback = false;

  constructor(
    target: FrameSourceInput,
    settings: ExtensionSettings,
    callbacks: SpatialOverlayCallbacks,
  ) {
    this.target = target;
    this.settings = { ...settings };
    this.callbacks = callbacks;
    this.frameSource = new FrameSource(target);

    this.host = document.createElement('div');
    this.host.setAttribute('data-auto-spatializer-overlay', '1');
    Object.assign(this.host.style, {
      position: 'fixed',
      inset: '0',
      width: '100vw',
      height: '100vh',
      zIndex: '2147483646',
    });
    this.host.style.height = '100dvh';

    this.shadow = this.host.attachShadow({ mode: 'closed' });
    this.shadow.innerHTML = `
      <style>
        * { box-sizing: border-box; }
        .as-root {
          position: fixed;
          inset: 0;
          height: 100vh;
          height: 100dvh;
          display: flex;
          flex-direction: column;
          background: radial-gradient(circle at 50% 35%, #0f172a, #020617 80%);
          color: #f8fafc;
          font: 13px/1.4 system-ui, -apple-system, sans-serif;
          user-select: none;
        }
        .as-topbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          padding: max(10px, env(safe-area-inset-top)) 16px 10px;
          background: rgba(2, 6, 23, 0.78);
          border-bottom: 1px solid rgba(148, 163, 184, 0.2);
          backdrop-filter: blur(10px);
          z-index: 2;
        }
        .as-left, .as-right {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }
        .as-brand {
          font-weight: 700;
          letter-spacing: 0.02em;
          color: #e2e8f0;
        }
        .as-pill {
          padding: 4px 10px;
          border-radius: 999px;
          background: rgba(30, 41, 59, 0.9);
          border: 1px solid rgba(148, 163, 184, 0.28);
          color: #cbd5e1;
          font-size: 12px;
        }
        .as-btn {
          padding: 7px 13px;
          border-radius: 8px;
          border: 1px solid rgba(148, 163, 184, 0.35);
          background: rgba(30, 41, 59, 0.92);
          color: #f8fafc;
          font-weight: 600;
          font-size: 12px;
          cursor: pointer;
        }
        .as-btn:hover { background: rgba(51, 65, 85, 0.95); }
        .as-btn-primary {
          background: #2563eb;
          border-color: #60a5fa;
        }
        .as-btn-primary:hover { background: #1d4ed8; }
        .as-btn-exit {
          background: #dc2626;
          border-color: #fca5a5;
          padding: 8px 16px;
          font-size: 13px;
        }
        .as-btn-exit:hover { background: #b91c1c; }
        .as-stage {
          position: relative;
          flex: 1;
          min-height: 0;
        }
        canvas {
          width: 100%;
          height: 100%;
          display: block;
          cursor: grab;
          touch-action: none;
        }
        canvas:active { cursor: grabbing; }
        .as-controls {
          display: flex;
          align-items: center;
          justify-content: center;
          flex-wrap: wrap;
          gap: 16px;
          padding: 10px 16px max(10px, env(safe-area-inset-bottom));
          background: rgba(2, 6, 23, 0.78);
          border-top: 1px solid rgba(148, 163, 184, 0.2);
          backdrop-filter: blur(10px);
        }
        label {
          display: inline-flex;
          align-items: center;
          gap: 7px;
          color: #cbd5e1;
          font-size: 12px;
        }
        input[type="range"] { width: 110px; accent-color: #38bdf8; }
        select {
          background: #0f172a;
          color: #f8fafc;
          border: 1px solid rgba(148, 163, 184, 0.35);
          border-radius: 6px;
          padding: 4px 8px;
          font-size: 12px;
        }
        @media (max-width: 600px) {
          .as-topbar { padding: max(6px, env(safe-area-inset-top)) 10px 6px; gap: 6px; }
          .as-brand { display: none; }
          .as-pill { font-size: 11px; max-width: 170px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
          .as-btn { padding: 5px 9px; font-size: 11px; }
          .as-btn-exit { padding: 6px 11px; font-size: 11px; }
          .as-controls { padding: 6px 10px max(8px, env(safe-area-inset-bottom)); gap: 8px; }
          input[type="range"] { width: 74px; }
        }
        @media (pointer: coarse) {
          .as-btn { min-height: 36px; }
        }
      </style>
      <div class="as-root">
        <div class="as-topbar">
          <div class="as-left">
            <span class="as-brand">Auto Spatializer 3D</span>
            <span class="as-pill" data-role="status">Initializing local Depth Anything V2...</span>
          </div>
          <div class="as-right">
            <button type="button" class="as-btn" data-role="play-pause" style="display:none">Pause</button>
            <button type="button" class="as-btn" data-role="refresh-page" style="display:none">Refresh Page</button>
            <button type="button" class="as-btn as-btn-primary" data-role="enter-xr">Enter WebXR</button>
            <button type="button" class="as-btn" data-role="tab-capture" style="display:none">Open in XR Tab</button>
            <button type="button" class="as-btn as-btn-exit" data-role="exit">Exit Spatialize</button>
          </div>
        </div>
        <div class="as-stage">
          <canvas data-role="canvas"></canvas>
        </div>
        <div class="as-controls">
          <label>View
            <select data-role="preview-mode">
              <option value="parallax">3D Parallax</option>
              <option value="sbs">Side-by-Side</option>
              <option value="anaglyph">Anaglyph</option>
            </select>
          </label>
          <label>Depth <input type="range" min="0.05" max="0.55" step="0.01" data-role="depth" /></label>
          <label>Curve <input type="range" min="0.00" max="0.45" step="0.01" data-role="curve" /></label>
          <label>Focus <input type="range" min="0.20" max="0.85" step="0.01" data-role="conv" /></label>
          <label>Dist <input type="range" min="1.8" max="4.5" step="0.1" data-role="distance" /></label>
          <label><input type="checkbox" data-role="comfort" /> VR Comfort</label>
        </div>
      </div>
    `;

    this.canvas = this.shadow.querySelector('[data-role="canvas"]')!;
    this.statusPill = this.shadow.querySelector('[data-role="status"]')!;
    this.xrBtn = this.shadow.querySelector('[data-role="enter-xr"]')!;
    this.tabCaptureBtn = this.shadow.querySelector('[data-role="tab-capture"]')!;
    this.refreshPageBtn = this.shadow.querySelector('[data-role="refresh-page"]')!;
    this.playPauseBtn = this.shadow.querySelector('[data-role="play-pause"]')!;
    const exitBtn = this.shadow.querySelector('[data-role="exit"]') as HTMLButtonElement;

    this.depthInput = this.shadow.querySelector('[data-role="depth"]')!;
    this.curveInput = this.shadow.querySelector('[data-role="curve"]')!;
    this.convInput = this.shadow.querySelector('[data-role="conv"]')!;
    this.distanceInput = this.shadow.querySelector('[data-role="distance"]')!;
    this.comfortInput = this.shadow.querySelector('[data-role="comfort"]')!;
    this.previewSelect = this.shadow.querySelector('[data-role="preview-mode"]')!;

    this.syncInputsFromSettings();

    this.renderer = new SpatialRenderer({
      canvas: this.canvas,
      previewMode: this.settings.previewMode,
      depthScale: this.settings.depthScale,
      curvature: this.settings.curvature,
      convergence: this.settings.convergence,
      comfortMode: this.settings.comfortMode,
      screenDistance: this.settings.screenDistance,
      onBeforeFrame: () => this.pushTextureToRenderer(),
      onXrStateChange: (inXr, msg) => {
        if (inXr) {
          this.xrBtn.textContent = 'Exit WebXR';
        } else {
          void this.checkXrCapability();
        }
        if (msg) {
          this.statusPill.textContent = msg;
        }
      },
      onExitRequested: () => this.dispose(),
    });

    exitBtn.addEventListener('click', () => this.dispose());
    this.xrBtn.addEventListener('click', () => void this.toggleXr());
    this.tabCaptureBtn.addEventListener('click', () => void this.openTabCaptureFallback());
    this.refreshPageBtn.addEventListener('click', () => void this.refreshPageSnapshot());

    if (this.frameSource.isPage) {
      this.refreshPageBtn.style.display = 'inline-flex';
      this.tabCaptureBtn.style.display = 'inline-flex';
      this.tabCaptureBtn.textContent = 'Live XR Tab';
    }

    if (this.frameSource.element instanceof HTMLVideoElement) {
      const videoEl = this.frameSource.element;
      this.playPauseBtn.style.display = 'inline-flex';
      this.syncPlayPauseLabel();
      this.playPauseBtn.addEventListener('click', () => {
        if (videoEl.paused) {
          void videoEl.play();
        } else {
          videoEl.pause();
        }
        this.syncPlayPauseLabel();
      });
    }

    const onControlChange = () => {
      const previewMode = this.previewSelect.value as PreviewMode;
      const depthScale = Number(this.depthInput.value);
      const curvature = Number(this.curveInput.value);
      const convergence = Number(this.convInput.value);
      const screenDistance = Number(this.distanceInput.value);
      const comfortMode = this.comfortInput.checked;
      this.settings = {
        ...this.settings,
        previewMode,
        depthScale,
        curvature,
        convergence,
        screenDistance,
        comfortMode,
      };
      this.renderer.setParams({
        previewMode,
        depthScale,
        curvature,
        convergence,
        screenDistance,
        comfortMode,
      });
      void saveSettings({
        previewMode,
        depthScale,
        curvature,
        convergence,
        screenDistance,
        comfortMode,
      });
    };
    this.depthInput.addEventListener('input', onControlChange);
    this.curveInput.addEventListener('input', onControlChange);
    this.convInput.addEventListener('input', onControlChange);
    this.distanceInput.addEventListener('input', onControlChange);
    this.comfortInput.addEventListener('change', onControlChange);
    this.previewSelect.addEventListener('change', onControlChange);

    window.addEventListener('keydown', this.onKeyDown, { capture: true });
    document.documentElement.appendChild(this.host);

    void this.checkXrCapability();
    void this.startDepthPipeline();
  }

  private syncInputsFromSettings(): void {
    this.depthInput.value = String(this.settings.depthScale);
    this.curveInput.value = String(this.settings.curvature);
    this.convInput.value = String(this.settings.convergence);
    this.distanceInput.value = String(this.settings.screenDistance);
    this.comfortInput.checked = this.settings.comfortMode;
    this.previewSelect.value = this.settings.previewMode;
  }

  private syncPlayPauseLabel(): void {
    if (this.frameSource.element instanceof HTMLVideoElement) {
      this.playPauseBtn.textContent = this.frameSource.element.paused ? 'Play' : 'Pause';
    }
  }

  private onKeyDown = (e: KeyboardEvent): void => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      this.dispose();
    }
  };

  private async checkXrCapability(): Promise<void> {
    if (!('xr' in navigator) || !navigator.xr) {
      this.xrBtn.style.display = 'none';
      this.tabCaptureBtn.style.display = 'inline-flex';
      return;
    }
    try {
      const mode = await SpatialRenderer.detectBestXrMode();
      if (mode === 'immersive-vr') {
        this.xrBtn.style.display = 'inline-flex';
        this.xrBtn.textContent = 'Enter WebXR';
      } else if (mode === 'immersive-ar') {
        this.xrBtn.style.display = 'inline-flex';
        this.xrBtn.textContent = 'Enter WebXR (AR)';
      } else {
        this.xrBtn.textContent = 'Enter WebXR';
        this.tabCaptureBtn.style.display = 'inline-flex';
      }
    } catch {
      // Permissions-Policy blocked navigator.xr on this site: surface fallback cleanly.
      this.xrBtn.textContent = 'XR Blocked -> Open XR Tab';
      this.tabCaptureBtn.style.display = 'inline-flex';
    }
  }

  private async toggleXr(): Promise<void> {
    if (this.renderer.isInXr) {
      await this.renderer.exitXr();
      return;
    }
    try {
      await this.renderer.enterXr();
    } catch (err) {
      const name = err instanceof Error ? err.name : '';
      if (name === 'SecurityError' || name === 'NotAllowedError') {
        await this.openTabCaptureFallback();
        return;
      }
      this.statusPill.textContent = `WebXR unavailable (${err instanceof Error ? err.message : 'use XR Tab'})`;
      this.tabCaptureBtn.style.display = 'inline-flex';
    }
  }

  private async openTabCaptureFallback(): Promise<void> {
    const cropRect = this.frameSource.element
      ? computeTopViewportNormalizedRect(this.frameSource.element)
      : null;

    // Temporarily hide overlay before initiating capture so the underlying page media shows cleanly.
    this.callbacks.onCaptureHide?.(true);
    this.host.style.display = 'none';
    const response = (await chrome.runtime.sendMessage({
      type: 'OPEN_TAB_CAPTURE_VIEWER',
      cropRect,
      mediaType: this.frameSource.isLive
        ? 'video'
        : this.frameSource.isPage
          ? 'page'
          : 'image',
      title: this.frameSource.getTitle(),
    })) as { ok?: boolean; error?: string };

    if (response?.ok) {
      this.dispose();
    } else {
      this.host.style.display = 'block';
      this.callbacks.onCaptureHide?.(false);
      this.statusPill.textContent = `XR Tab capture error: ${response?.error ?? 'unknown'}`;
    }
  }

  private async refreshPageSnapshot(): Promise<void> {
    if (!this.frameSource.isPage || this.disposed) {
      return;
    }
    const now = performance.now();
    if (now - this.lastRefreshAt < 600) {
      return;
    }
    this.lastRefreshAt = now;
    this.statusPill.textContent = 'Refreshing page snapshot...';
    this.callbacks.onStatusChange?.('loading', 'Refreshing...');
    this.callbacks.onCaptureHide?.(true);
    this.host.style.display = 'none';
    try {
      await waitTwoAnimationFrames();
      const res = (await chrome.runtime.sendMessage({
        type: 'CAPTURE_VISIBLE_TAB',
      })) as { dataUrl?: string; error?: string };
      if (!res?.dataUrl) {
        this.statusPill.textContent = `Capture failed: ${res?.error ?? 'unknown'}`;
        this.callbacks.onStatusChange?.('active');
        return;
      }
      await this.frameSource.setSnapshotDataUrl(res.dataUrl);
      this.hasTuned = false;
      this.hasDepthResult = false;
      await this.runSingleDepthStep(IMAGE_DEPTH_MAX_DIM, false);
    } finally {
      if (!this.disposed) {
        this.host.style.display = 'block';
        this.callbacks.onCaptureHide?.(false);
      }
    }
  }

  private pushTextureToRenderer(): void {
    const tex = this.frameSource.getColorTextureSource();
    if (!tex) {
      return;
    }
    try {
      this.renderer.updateColorTexture(tex.source, tex.width, tex.height);
    } catch {
      // Cross-origin video texture upload blocked by WebGL: offer tab capture fallback.
      this.tabCaptureBtn.style.display = 'inline-flex';
      this.statusPill.textContent = 'Site restricts canvas readback — click Open in XR Tab';
    }
  }

  private async startDepthPipeline(): Promise<void> {
    this.callbacks.onStatusChange?.('loading');
    this.startStatusPolling();

    if (this.frameSource.isVideo && this.frameSource.element instanceof HTMLVideoElement) {
      const video = this.frameSource.element as HTMLVideoElement & {
        requestVideoFrameCallback?: (cb: () => void) => number;
      };
      const pump = () => {
        if (this.disposed) {
          return;
        }
        const now = performance.now();
        if (!this.inFlight && now - this.lastDepthSentAt >= 75) {
          this.lastDepthSentAt = now;
          const maxDim = VIDEO_RESOLUTION_MAX_DIM[this.settings.videoResolution];
          void this.runSingleDepthStep(maxDim, true);
        }
        if (video.requestVideoFrameCallback) {
          this.videoFrameHandle = video.requestVideoFrameCallback(pump);
        } else {
          this.videoFrameHandle = requestAnimationFrame(pump);
        }
      };
      pump();
      return;
    }

    if (this.frameSource.isCanvas) {
      const maxDim = VIDEO_RESOLUTION_MAX_DIM[this.settings.videoResolution];
      await this.runSingleDepthStep(maxDim, true);
      const tick = () => {
        if (this.disposed) {
          return;
        }
        const now = performance.now();
        if (!this.inFlight && now - this.lastDepthSentAt >= 220) {
          this.lastDepthSentAt = now;
          void this.runSingleDepthStep(maxDim, true);
        }
        this.canvasFrameHandle = requestAnimationFrame(tick);
      };
      if (!this.disposed) {
        this.canvasFrameHandle = requestAnimationFrame(tick);
      }
      return;
    }

    await this.runSingleDepthStep(IMAGE_DEPTH_MAX_DIM, false);
  }

  private async tryCroppedTabFallbackSnapshot(): Promise<boolean> {
    if (!this.frameSource.element || this.disposed) {
      return false;
    }
    const crop = computeTopViewportNormalizedRect(this.frameSource.element);
    if (!crop) {
      return false;
    }
    this.callbacks.onCaptureHide?.(true);
    this.host.style.display = 'none';
    try {
      await waitTwoAnimationFrames();
      const res = (await chrome.runtime.sendMessage({
        type: 'CAPTURE_VISIBLE_TAB',
      })) as { dataUrl?: string; error?: string };
      if (!res?.dataUrl || this.disposed) {
        return false;
      }
      const ok = await this.frameSource.setCroppedSnapshotDataUrl(res.dataUrl, crop);
      if (ok && this.frameSource.isCanvas) {
        this.tabCaptureBtn.style.display = 'inline-flex';
        this.tabCaptureBtn.textContent = 'Live XR Tab';
      }
      return ok;
    } catch {
      return false;
    } finally {
      if (!this.disposed) {
        this.host.style.display = 'block';
        this.callbacks.onCaptureHide?.(false);
      }
    }
  }

  private async runSingleDepthStep(
    maxDim: number,
    isVideo: boolean,
  ): Promise<void> {
    if (this.disposed || this.inFlight) {
      return;
    }
    this.inFlight = true;
    try {
      let capture = await this.frameSource.captureForDepth(maxDim);
      if (
        capture.tainted &&
        !this.triedCroppedFallback &&
        !this.frameSource.isVideo &&
        !this.frameSource.isPage &&
        this.frameSource.element
      ) {
        this.triedCroppedFallback = true;
        const recovered = await this.tryCroppedTabFallbackSnapshot();
        if (recovered && !this.disposed) {
          capture = await this.frameSource.captureForDepth(maxDim);
        }
      }

      if (capture.tainted) {
        this.tabCaptureBtn.style.display = 'inline-flex';
        this.statusPill.textContent = capture.blank
          ? 'Protected/WebGL buffer cannot be read directly — click Open in XR Tab'
          : 'Media protected by site CORS — click Open in XR Tab';
        return;
      }
      if (capture.unchanged || !capture.frame || this.disposed) {
        return;
      }
      const { frame } = capture;

      const result = (await chrome.runtime.sendMessage({
        type: 'ESTIMATE_DEPTH',
        payload: {
          requestId: crypto.randomUUID(),
          sessionId: this.sessionId,
          imageDataUrl: frame.dataUrl,
          maxDim,
          isVideo,
          comfortMode: this.settings.comfortMode,
        },
      })) as DepthEstimateResult;

      if (!result || result.dropped || this.disposed) {
        return;
      }
      if (result.error) {
        this.statusPill.textContent = `Depth error: ${result.error}`;
        return;
      }

      const depthU8 = base64ToUint8(result.depthBase64);
      this.hasDepthResult = true;
      this.stopStatusPolling();
      this.renderer.updateDepthMap(depthU8, result.width, result.height);
      const backendLabel = result.backend === 'webgpu' ? 'WebGPU' : 'WASM';
      this.statusPill.textContent = `Depth Anything V2 (${backendLabel} · ${result.inferenceMs}ms)`;
      this.callbacks.onStatusChange?.('active');

      if (!this.hasTuned && this.settings.gemmaAutoTune) {
        this.hasTuned = true;
        void this.requestAutoTuning(frame.dataUrl, result.depthBase64, result.width, result.height);
      }
    } finally {
      this.inFlight = false;
    }
  }

  private startStatusPolling(): void {
    this.stopStatusPolling();
    this.statusPollTimer = window.setInterval(async () => {
      if (this.disposed || this.hasDepthResult) {
        this.stopStatusPolling();
        return;
      }
      try {
        const status = (await chrome.runtime.sendMessage({
          type: 'GET_MODEL_STATUS',
        })) as ModelStatus;
        if (!this.disposed && !this.hasDepthResult && status) {
          this.statusPill.textContent = formatModelStatusLabel(status);
        }
      } catch {
        // Ignore transient status poll errors.
      }
    }, 450);
  }

  private stopStatusPolling(): void {
    if (this.statusPollTimer !== null) {
      clearInterval(this.statusPollTimer);
      this.statusPollTimer = null;
    }
  }

  private async requestAutoTuning(
    imageDataUrl: string,
    depthBase64: string,
    width: number,
    height: number,
  ): Promise<void> {
    try {
      const tuning = (await chrome.runtime.sendMessage({
        type: 'TUNE_SCENE',
        payload: {
          imageDataUrl,
          depthBase64,
          width,
          height,
          title: this.frameSource.getTitle(),
          settings: this.settings,
        },
      })) as SceneTuning | null;
      if (!tuning || this.disposed) {
        return;
      }
      this.settings = {
        ...this.settings,
        depthScale: tuning.depthScale,
        curvature: tuning.curvature,
        convergence: tuning.convergence,
      };
      this.syncInputsFromSettings();
      this.renderer.setParams({
        depthScale: tuning.depthScale,
        curvature: tuning.curvature,
        convergence: tuning.convergence,
      });
      const tunerTag =
        tuning.source === 'ollama-gemma'
          ? 'Gemma'
          : tuning.source === 'chrome-ai'
            ? 'Chrome AI'
            : 'Auto';
      this.statusPill.textContent = `${this.statusPill.textContent} · ${tunerTag}: ${tuning.sceneType}`;
    } catch {
      // Auto-tuning is optional; ignore errors.
    }
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.stopStatusPolling();
    window.removeEventListener('keydown', this.onKeyDown, true);
    if (
      this.videoFrameHandle !== null &&
      this.frameSource.element instanceof HTMLVideoElement
    ) {
      const video = this.frameSource.element as HTMLVideoElement & {
        cancelVideoFrameCallback?: (id: number) => void;
      };
      if (video.cancelVideoFrameCallback) {
        video.cancelVideoFrameCallback(this.videoFrameHandle);
      } else {
        cancelAnimationFrame(this.videoFrameHandle);
      }
      this.videoFrameHandle = null;
    }
    if (this.canvasFrameHandle !== null) {
      cancelAnimationFrame(this.canvasFrameHandle);
      this.canvasFrameHandle = null;
    }
    void chrome.runtime
      .sendMessage({ type: 'RELEASE_SESSION', sessionId: this.sessionId })
      .catch(() => {});
    this.renderer.dispose();
    this.frameSource.dispose();
    this.host.remove();
    this.callbacks.onStatusChange?.('off');
    this.callbacks.onClose();
  }
}

function waitTwoAnimationFrames(): Promise<void> {
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
  });
}

function computeTopViewportNormalizedRect(el: Element): NormalizedRect | null {
  try {
    const rect = el.getBoundingClientRect();
    let offsetLeft = rect.left;
    let offsetTop = rect.top;
    let win: Window = window;

    while (win !== win.top) {
      const frameEl = win.frameElement;
      if (!frameEl) {
        return null;
      }
      const frameRect = frameEl.getBoundingClientRect();
      offsetLeft += frameRect.left;
      offsetTop += frameRect.top;
      win = win.parent;
    }

    const topW = Math.max(1, win.innerWidth);
    const topH = Math.max(1, win.innerHeight);
    const left = Math.max(0, Math.min(1, offsetLeft / topW));
    const top = Math.max(0, Math.min(1, offsetTop / topH));
    const right = Math.max(0, Math.min(1, (offsetLeft + rect.width) / topW));
    const bottom = Math.max(0, Math.min(1, (offsetTop + rect.height) / topH));
    const width = right - left;
    const height = bottom - top;
    if (width < 0.03 || height < 0.03) {
      return null;
    }
    return { x: left, y: top, width, height };
  } catch {
    return null;
  }
}
