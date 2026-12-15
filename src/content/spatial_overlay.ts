import { base64ToUint8 } from '../shared/depth_preprocess';
import { formatModelStatusLabel, getDepthModelSpec, getSrModelSpec } from '../shared/model_cache';
import { traceEnd, traceStart } from '../shared/perf_trace';
import type { XrSessionMode } from '../shared/platform_compat';
import {
  computeAdaptiveVideoTransitionMs,
  type PreRequestedXrSession,
  SpatialRenderer,
  type XrDepthChangePatch,
  type XrVideoAction,
} from '../shared/spatial_renderer';
import { saveSettings } from '../shared/storage';
import {
  type DepthEstimateResult,
  type DepthPreset,
  type ExtensionSettings,
  IMAGE_DEPTH_MAX_DIM,
  type ModelStatus,
  type NormalizedRect,
  type PreviewMode,
  type SceneTuning,
  type SuperResolutionMode,
  type SuperResolveResult,
  VIDEO_RESOLUTION_MAX_DIM,
  type VrEnvironmentMode,
} from '../shared/types';
import { getDepthPresetConfig } from '../shared/vr_comfort';
import { AudioFocusManager } from './audio_focus';
import { FrameSource, type FrameSourceInput } from './frame_source';
import { SpatialAudioManager } from './spatial_audio';
import {
  findEligiblePageVideos,
  formatMediaTime,
  VideoPlaybackController,
  type VideoPlaybackState,
} from './video_controller';

export interface SpatialOverlayCallbacks {
  onClose: () => void;
  onCaptureHide?: (hidden: boolean) => void;
}

export interface SpatialOverlayOptions {
  autoEnterXr?: boolean;
  resumeFromNavigation?: boolean;
  preferredXrMode?: XrSessionMode | null;
  preRequestedXrSession?: PreRequestedXrSession | null;
  initialHint?: string;
}

const OVERLAY_TIMING_CONFIG = {
  /** Post-completion GPU breather range & scaling vs last inference latency to keep WebXR 90Hz smooth. */
  videoBreatherMinMs: 8,
  videoBreatherMaxMs: 24,
  videoBreatherInferenceRatio: 0.18,
  /** Tier-specific minimum intervals between video depth inferences (90Hz headroom with low lag). */
  lowTierMinGapMs: 33,
  balancedTierMinGapMs: 22,
  /** Minimum delay before retrying deferred paused/queued video depth inference when not inFlight. */
  pendingPumpMinWaitMs: 4,
  /** Polling cadence and max ticks when watching for replacement <video> elements after NEXT/PREV. */
  replacementWatchIntervalMs: 250,
  replacementWatchMaxTicks: 12,
} as const;

export class SpatialOverlay {
  private readonly frameSource: FrameSource;
  private readonly callbacks: SpatialOverlayCallbacks;

  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: SpatialRenderer;
  private readonly statusPill: HTMLSpanElement;
  private readonly xrBtn: HTMLButtonElement;
  private readonly tabCaptureBtn: HTMLButtonElement;
  private readonly playPauseBtn: HTMLButtonElement;
  private readonly videoBar: HTMLDivElement;
  private readonly videoPrevBtn: HTMLButtonElement;
  private readonly videoBackBtn: HTMLButtonElement;
  private readonly videoFwdBtn: HTMLButtonElement;
  private readonly videoNextBtn: HTMLButtonElement;
  private readonly videoCurrentEl: HTMLSpanElement;
  private readonly videoDurationEl: HTMLSpanElement;
  private readonly videoSeekInput: HTMLInputElement;

  private readonly depthPresetSelect: HTMLSelectElement;
  private readonly srModeSelect: HTMLSelectElement;
  private readonly depthInput: HTMLInputElement;
  private readonly depthValEl: HTMLSpanElement;
  private readonly curveInput: HTMLInputElement;
  private readonly convInput: HTMLInputElement;
  private readonly convValEl: HTMLSpanElement;
  private readonly distanceInput: HTMLInputElement;
  private readonly comfortInput: HTMLInputElement;
  private readonly previewSelect: HTMLSelectElement;

  private settings: ExtensionSettings;
  private readonly sessionId = crypto.randomUUID();
  private readonly audioFocus = new AudioFocusManager();
  private readonly spatialAudio = new SpatialAudioManager();
  private readonly videoController: VideoPlaybackController;
  private readonly unsubscribeVideoController: () => void;
  private isScrubbingSeek = false;
  private srColorImage: HTMLImageElement | null = null;
  private srUploadedKey = '';
  private srLastSourceKey = '';
  private srInFlight = false;
  private disposed = false;
  private inFlight = false;
  private pendingVideoDepthPump = false;
  private pendingDepthPumpTimer: number | null = null;
  private hasDepthResult = false;
  private hasTuned = false;
  private videoFrameHandle: number | null = null;
  private canvasFrameHandle: number | null = null;
  private statusPollTimer: number | null = null;
  private lastDepthSentAt = 0;
  private lastDepthCompletedAt = 0;
  private lastDepthInferenceMs = 0;
  private triedCroppedFallback = false;
  private directXrSession = false;
  private pendingDirectXr = false;
  private directXrRetried = false;
  private directXrModeUsed: XrSessionMode | null = null;
  private deferredDepthStarted = false;
  private deferredDepthTimer: number | null = null;
  private oneClickResumeXr = false;
  private resumeFromNavigation = false;
  private pageUnloading = false;
  private wasInXrBeforeUnload = false;
  private watchedVideoEndedAtMs = 0;
  private pendingResumeClearTimer: number | null = null;
  private videoReplacementWatcher: number | null = null;
  private continuousVideoWatchTimer: number | null = null;
  private watchedVideoEl: HTMLVideoElement | null = null;
  private trackedVideoSrc = '';
  private trackedLocationHref = typeof location !== 'undefined' ? location.href : '';
  private spaNavigatedAtMs = 0;
  private spaMissingVideoSinceMs = 0;
  private userRequestedExit = false;
  private userPausedVideo = false;
  private wasVideoPlayingBeforeXr = false;
  private xrAutoResumeGuardUntilMs = 0;
  private xrResumeRecheckTimer: number | null = null;
  private xrResumeSecondTimer: number | null = null;
  private xrResumeCanPlayEl: HTMLVideoElement | null = null;
  private depthEpoch = 0;
  private depthDecodeScratch: Uint8Array | null = null;

  constructor(
    target: FrameSourceInput,
    settings: ExtensionSettings,
    callbacks: SpatialOverlayCallbacks,
    options?: SpatialOverlayOptions,
  ) {
    this.settings = { ...settings };
    this.callbacks = callbacks;
    this.resumeFromNavigation = Boolean(options?.resumeFromNavigation);
    this.frameSource = new FrameSource(target);

    this.host = document.createElement('div');
    this.host.setAttribute('data-auto-spatializer-overlay', '1');
    Object.assign(this.host.style, {
      position: 'fixed',
      inset: '0',
      width: '100vw',
      height: '100vh',
      margin: '0',
      padding: '0',
      border: '0',
      background: 'transparent',
      zIndex: '2147483646',
    });
    this.host.style.height = '100dvh';

    this.shadow = this.host.attachShadow({ mode: 'closed' });
    if (options?.autoEnterXr) {
      this.pendingDirectXr = true;
      this.setHostHiddenForDirectXr(true);
    }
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
          background: radial-gradient(circle at 50% 30%, #1d1730, #100d18 78%);
          color: #eae4f2;
          font: 13px/1.4 'Google Sans', 'Roboto', 'Inter', system-ui, -apple-system, sans-serif;
          user-select: none;
        }
        .as-topbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          padding: max(10px, env(safe-area-inset-top)) 18px 10px;
          background: linear-gradient(180deg, rgba(25, 21, 38, 0.92), rgba(16, 13, 25, 0.86));
          border-bottom: 1px solid rgba(218, 208, 238, 0.2);
          backdrop-filter: blur(18px);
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
          letter-spacing: -0.01em;
          color: #f3eeff;
        }
        .as-pill {
          padding: 5px 12px;
          border-radius: 999px;
          background: #3d3166;
          border: 1px solid rgba(208, 188, 255, 0.34);
          color: #eaddff;
          font-size: 12px;
          font-weight: 500;
        }
        .as-btn {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          gap: 6px;
          padding: 8px 15px;
          border-radius: 999px;
          border: 1px solid rgba(218, 208, 238, 0.22);
          background: linear-gradient(180deg, #312c42, #252134);
          color: #eae4f2;
          font-family: inherit;
          font-weight: 600;
          font-size: 12px;
          white-space: nowrap;
          flex-shrink: 0;
          cursor: pointer;
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
          transition: transform 130ms cubic-bezier(0.34, 1.56, 0.64, 1),
            border-color 140ms ease, background 140ms ease;
        }
        .as-btn:hover {
          border-color: rgba(208, 188, 255, 0.52);
          background: linear-gradient(180deg, #3e3754, #2f2942);
          transform: translateY(-1px);
        }
        .as-btn:active { transform: scale(0.97); }
        .as-btn-primary {
          background: linear-gradient(180deg, #dfd0ff, #bfa5fb);
          border-color: rgba(255, 255, 255, 0.5);
          color: #23005c;
        }
        .as-btn-primary:hover {
          background: linear-gradient(180deg, #ece2ff, #d0bcff);
          border-color: rgba(255, 255, 255, 0.7);
        }
        .as-btn-exit {
          background: linear-gradient(180deg, #6b202b, #51141e);
          border-color: rgba(255, 180, 171, 0.48);
          color: #ffdad6;
          padding: 8px 18px;
          font-size: 13px;
        }
        .as-btn-exit:hover {
          background: linear-gradient(180deg, #7e2633, #5f1823);
          border-color: rgba(255, 180, 171, 0.72);
        }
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
          gap: 12px;
          padding: 11px 18px max(11px, env(safe-area-inset-bottom));
          background: linear-gradient(180deg, rgba(20, 17, 30, 0.90), rgba(14, 12, 23, 0.94));
          border-top: 1px solid rgba(218, 208, 238, 0.2);
          backdrop-filter: blur(18px);
        }
        .as-video-bar {
          display: flex;
          align-items: center;
          justify-content: center;
          flex-wrap: wrap;
          gap: 8px;
          padding: 8px 18px;
          background: rgba(26, 22, 39, 0.90);
          border-top: 1px solid rgba(218, 208, 238, 0.16);
          backdrop-filter: blur(18px);
        }
        .as-video-bar .as-btn {
          padding: 6px 12px;
          font-size: 11px;
        }
        .as-time {
          font: 600 11px/1 ui-monospace, SFMono-Regular, monospace;
          color: #dbd3e8;
          min-width: 38px;
          text-align: center;
        }
        .as-seek {
          appearance: none;
          -webkit-appearance: none;
          flex: 1;
          min-width: 140px;
          max-width: 380px;
          height: 6px;
          border-radius: 999px;
          background: rgba(206, 198, 222, 0.24);
          accent-color: #d0bcff;
          cursor: pointer;
        }
        .as-seek::-webkit-slider-thumb,
        input[type="range"]:not(.as-seek)::-webkit-slider-thumb {
          -webkit-appearance: none;
          width: 7px;
          height: 18px;
          border-radius: 999px;
          background: #f5eeff;
          box-shadow: 0 2px 6px rgba(6, 3, 20, 0.55);
        }
        .as-val {
          font: 600 11px/1 ui-monospace, SFMono-Regular, monospace;
          color: #d0bcff;
          min-width: 32px;
        }
        label {
          display: inline-flex;
          align-items: center;
          gap: 7px;
          color: #beb5cd;
          font-size: 12px;
          font-weight: 500;
        }
        input[type="range"]:not(.as-seek) {
          appearance: none;
          -webkit-appearance: none;
          width: 92px;
          height: 6px;
          border-radius: 999px;
          background: rgba(206, 198, 222, 0.24);
          accent-color: #d0bcff;
          cursor: pointer;
        }
        input[type="checkbox"] {
          appearance: none;
          -webkit-appearance: none;
          width: 38px;
          height: 22px;
          border-radius: 999px;
          background: #352f4b;
          border: 1.5px solid rgba(202, 196, 208, 0.45);
          position: relative;
          cursor: pointer;
        }
        input[type="checkbox"]::after {
          content: '';
          position: absolute;
          top: 50%;
          left: 3px;
          width: 12px;
          height: 12px;
          border-radius: 50%;
          background: #cac4d0;
          transform: translateY(-50%);
          transition: transform 180ms cubic-bezier(0.34, 1.56, 0.64, 1), background 160ms ease;
        }
        input[type="checkbox"]:checked {
          background: #d0bcff;
          border-color: #d0bcff;
        }
        input[type="checkbox"]:checked::after {
          width: 16px;
          height: 16px;
          background: #23005c;
          transform: translate(14px, -50%);
        }
        select {
          background: #282339;
          color: #eae4f2;
          border: 1px solid rgba(218, 208, 238, 0.22);
          border-radius: 12px;
          padding: 5px 10px;
          font-size: 12px;
          font-family: inherit;
          outline: none;
        }
        select:focus {
          border-color: #d0bcff;
          background: #352f4b;
        }
        @media (max-width: 600px) {
          .as-topbar { padding: max(6px, env(safe-area-inset-top)) 10px 6px; gap: 6px; }
          .as-brand { display: none; }
          .as-pill {
            font-size: 11px; max-width: 170px; overflow: hidden;
            text-overflow: ellipsis; white-space: nowrap;
          }
          .as-btn { padding: 6px 10px; font-size: 11px; }
          .as-btn-exit { padding: 6px 12px; font-size: 11px; }
          .as-video-bar { padding: 5px 10px; gap: 5px; }
          .as-seek { min-width: 90px; }
          .as-controls { padding: 6px 10px max(8px, env(safe-area-inset-bottom)); gap: 6px; }
          .as-val { display: none; }
          input[type="range"]:not(.as-seek) { width: 68px; }
        }
        @media (pointer: coarse) {
          .as-btn { min-height: 36px; }
        }
      </style>
      <div class="as-root">
        <div class="as-topbar">
          <div class="as-left">
            <span class="as-brand">Auto Spatializer 3D</span>
            <span class="as-pill" data-role="status">Initializing local Depth Anything...</span>
          </div>
          <div class="as-right">
            <button type="button" class="as-btn as-btn-primary" data-role="enter-xr">Enter WebXR</button>
            <button
              type="button" class="as-btn" data-role="tab-capture" style="display:none"
            >Open in XR Tab</button>
            <button type="button" class="as-btn as-btn-exit" data-role="exit">Exit Spatialize</button>
          </div>
        </div>
        <div class="as-stage">
          <canvas data-role="canvas"></canvas>
        </div>
        <div class="as-video-bar" data-role="video-bar" style="display:none">
          <button
            type="button" class="as-btn" data-role="video-prev" title="Previous video or restart"
          >|&lt; Prev</button>
          <button type="button" class="as-btn" data-role="video-back" title="Back 10 seconds">-10s</button>
          <button type="button" class="as-btn as-btn-primary" data-role="play-pause">Pause</button>
          <button type="button" class="as-btn" data-role="video-fwd" title="Forward 10 seconds">+10s</button>
          <button
            type="button" class="as-btn" data-role="video-next" title="Next video or skip ahead"
          >Next &gt;|</button>
          <span class="as-time" data-role="video-current">0:00</span>
          <input
            type="range" class="as-seek" min="0" max="1000" value="0"
            data-role="video-seek" aria-label="Seek video"
          />
          <span class="as-time" data-role="video-duration">0:00</span>
        </div>
        <div class="as-controls">
          <label>View
            <select data-role="preview-mode">
              <option value="parallax">3D Parallax</option>
              <option value="sbs">Side-by-Side</option>
              <option value="anaglyph">Anaglyph</option>
            </select>
          </label>
          <label>3D Style
            <select data-role="depth-preset">
              <option value="subtle">Subtle</option>
              <option value="cinema">Cinema 3D</option>
              <option value="portrait">People / Portrait</option>
              <option value="popout">Pop-Out</option>
              <option value="extreme">Extreme 3D</option>
            </select>
          </label>
          <label>SR
            <select data-role="sr-mode">
              <option value="off">Off</option>
              <option value="gpu">GPU FSR</option>
              <option value="ai">AI Neural SR</option>
            </select>
          </label>
          <label>Depth
            <input type="range" min="0.05" max="0.55" step="0.01" data-role="depth" />
            <span class="as-val" data-role="depth-val">0.36</span>
          </label>
          <label>Curve <input type="range" min="0.00" max="0.45" step="0.01" data-role="curve" /></label>
          <label>Focus
            <input type="range" min="0.22" max="0.85" step="0.01" data-role="conv" />
            <span class="as-val" data-role="conv-val">0.50</span>
          </label>
          <label>Dist <input type="range" min="1.1" max="4.5" step="0.1" data-role="distance" /></label>
          <label><input type="checkbox" data-role="comfort" /> VR Comfort</label>
        </div>
      </div>
    `;

    this.canvas = this.shadow.querySelector('[data-role="canvas"]')!;
    this.statusPill = this.shadow.querySelector('[data-role="status"]')!;
    this.xrBtn = this.shadow.querySelector('[data-role="enter-xr"]')!;
    this.tabCaptureBtn = this.shadow.querySelector('[data-role="tab-capture"]')!;
    this.videoBar = this.shadow.querySelector('[data-role="video-bar"]')!;
    this.videoPrevBtn = this.shadow.querySelector('[data-role="video-prev"]')!;
    this.videoBackBtn = this.shadow.querySelector('[data-role="video-back"]')!;
    this.playPauseBtn = this.shadow.querySelector('[data-role="play-pause"]')!;
    this.videoFwdBtn = this.shadow.querySelector('[data-role="video-fwd"]')!;
    this.videoNextBtn = this.shadow.querySelector('[data-role="video-next"]')!;
    this.videoCurrentEl = this.shadow.querySelector('[data-role="video-current"]')!;
    this.videoDurationEl = this.shadow.querySelector('[data-role="video-duration"]')!;
    this.videoSeekInput = this.shadow.querySelector('[data-role="video-seek"]')!;
    const exitBtn = this.shadow.querySelector('[data-role="exit"]') as HTMLButtonElement;

    this.depthPresetSelect = this.shadow.querySelector('[data-role="depth-preset"]')!;
    this.srModeSelect = this.shadow.querySelector('[data-role="sr-mode"]')!;
    this.depthInput = this.shadow.querySelector('[data-role="depth"]')!;
    this.depthValEl = this.shadow.querySelector('[data-role="depth-val"]')!;
    this.curveInput = this.shadow.querySelector('[data-role="curve"]')!;
    this.convInput = this.shadow.querySelector('[data-role="conv"]')!;
    this.convValEl = this.shadow.querySelector('[data-role="conv-val"]')!;
    this.distanceInput = this.shadow.querySelector('[data-role="distance"]')!;
    this.comfortInput = this.shadow.querySelector('[data-role="comfort"]')!;
    this.previewSelect = this.shadow.querySelector('[data-role="preview-mode"]')!;

    this.syncInputsFromSettings();

    const initialVideoEl =
      this.frameSource.element instanceof HTMLVideoElement ? this.frameSource.element : null;
    this.videoController = new VideoPlaybackController(initialVideoEl, {
      onSwitchVideo: (nextVideo) => this.switchToVideoElement(nextVideo),
      onBeforePageNavigation: () => this.prepareCrossPageNavigation(),
      onAfterNavTrigger: (direction) => this.watchForReplacementVideo(direction),
    });

    this.renderer = new SpatialRenderer({
      canvas: this.canvas,
      previewMode: this.settings.previewMode,
      depthScale: this.settings.depthScale,
      curvature: this.settings.curvature,
      convergence: this.settings.convergence,
      comfortMode: this.settings.comfortMode,
      depthPreset: this.settings.depthPreset,
      superResolution: this.settings.superResolution,
      vrEnvironment: this.settings.vrEnvironment,
      screenDistance: this.settings.screenDistance,
      onBeforeFrame: () => this.pushTextureToRenderer(),
      onVideoAction: (action) => this.handleXrVideoAction(action),
      onDepthChange: (patch) => this.handleXrDepthChange(patch),
      onSrModeChange: (mode) => this.handleXrSrModeChange(mode),
      onVrEnvironmentChange: (mode) => this.handleXrVrEnvironmentChange(mode),
      onXrPoseUpdate: (pose) => this.spatialAudio.updatePose(pose),
      onXrVisibilityChange: (state) => {
        const activeVid = this.videoController.getVideo();
        if (state === 'visible-blurred' || state === 'hidden') {
          if (activeVid && !activeVid.paused && !activeVid.ended) {
            this.wasVideoPlayingBeforeXr = true;
          }
        } else if (state === 'visible') {
          this.armVideoPlaybackGuard(1800);
        }
      },
      onXrStateChange: (inXr, msg) => {
        if (inXr) {
          this.oneClickResumeXr = false;
          this.wasInXrBeforeUnload = true;
          this.xrBtn.textContent = 'Exit WebXR';
          this.setHostHiddenForDirectXr(true);
          this.armVideoPlaybackGuard(1800);
          void chrome.runtime
            .sendMessage({ type: 'SET_PENDING_VIDEO_RESUME', wasInXr: true })
            .catch(() => {});
          // Start heavy WebGPU neural depth only AFTER OpenXR session setup succeeds so
          // cold first-click Adreno/Turnip Vulkan swapchain init never contends with 100MB ONNX.
          this.scheduleDeferredDepthPipeline(320);
        } else {
          if (this.directXrSession && !this.disposed) {
            if (this.pageUnloading) {
              this.directXrSession = false;
              this.dispose();
              return;
            }
            // If OpenXR/SteamVR aborted a cold first session BEFORE presenting even 1 VR
            // frame, automatically retry once instead of silently bouncing back to off!
            if (this.renderer.xrFramesRendered === 0 && !this.directXrRetried) {
              this.directXrRetried = true;
              const retryMode = this.directXrModeUsed;
              window.setTimeout(() => {
                if (this.disposed || this.renderer.isInXr) {
                  return;
                }
                void this.renderer.enterXr(retryMode ?? undefined).catch((retryErr) => {
                  if (this.disposed) {
                    return;
                  }
                  console.warn('[AutoSpatializer] Cold-start XR auto-retry needed click:', retryErr);
                  this.directXrSession = false;
                  this.oneClickResumeXr = true;
                  this.setHostHiddenForDirectXr(false);
                  this.statusPill.textContent = 'VR runtime ready — click anywhere or Enter WebXR';
                  this.scheduleDeferredDepthPipeline(0);
                  void this.checkXrCapability();
                });
              }, 150);
              return;
            }
            const curVid = this.videoController.getVideo();
            const nearEndOfVideo = Boolean(
              curVid &&
                Number.isFinite(curVid.duration) &&
                curVid.duration > 10 &&
                curVid.currentTime >= curVid.duration - 10,
            );
            const recentlyEndedVideo =
              this.watchedVideoEndedAtMs > 0 && performance.now() - this.watchedVideoEndedAtMs < 20_000;
            if (
              this.wasInXrBeforeUnload &&
              this.frameSource.isVideo &&
              (recentlyEndedVideo || nearEndOfVideo)
            ) {
              void chrome.runtime
                .sendMessage({ type: 'SET_PENDING_VIDEO_RESUME', wasInXr: true })
                .catch(() => {});
              void chrome.runtime.sendMessage({ type: 'FOCUS_TAB_FOR_XR_RESUME' }).catch(() => {});
            } else {
              this.userRequestedExit = true;
            }
            this.directXrSession = false;
            this.dispose();
            return;
          }
          this.setHostHiddenForDirectXr(false);
          this.scheduleDeferredDepthPipeline(0);
          void this.checkXrCapability();
        }
        if (msg) {
          this.statusPill.textContent = msg;
        }
      },
      onExitRequested: () => {
        this.userRequestedExit = true;
        this.dispose();
      },
    });

    this.unsubscribeVideoController = this.videoController.subscribe((state) => {
      this.syncVideoPlaybackUi(state);
    });

    exitBtn.addEventListener('click', () => {
      this.userRequestedExit = true;
      this.dispose();
    });
    this.xrBtn.addEventListener('click', () => void this.toggleXr());
    this.tabCaptureBtn.addEventListener('click', () => void this.openTabCaptureFallback());

    this.playPauseBtn.addEventListener('click', () => this.toggleUserPlayPause());
    this.videoPrevBtn.addEventListener('click', () => this.videoController.previousTrack());
    this.videoBackBtn.addEventListener('click', () => this.videoController.seekBySeconds(-10));
    this.videoFwdBtn.addEventListener('click', () => this.videoController.seekBySeconds(10));
    this.videoNextBtn.addEventListener('click', () => this.videoController.nextTrack());
    this.videoSeekInput.addEventListener('pointerdown', () => {
      this.isScrubbingSeek = true;
    });
    this.videoSeekInput.addEventListener('pointerup', () => {
      this.isScrubbingSeek = false;
    });
    this.videoSeekInput.addEventListener('pointercancel', () => {
      this.isScrubbingSeek = false;
    });
    this.videoSeekInput.addEventListener('input', () => {
      const frac = Number(this.videoSeekInput.value) / 1000;
      this.videoController.seekToFraction(frac);
    });
    this.videoSeekInput.addEventListener('change', () => {
      this.isScrubbingSeek = false;
    });

    this.depthPresetSelect.addEventListener('change', () => {
      const preset = this.depthPresetSelect.value as DepthPreset;
      const cfg = getDepthPresetConfig(preset);
      this.settings = {
        ...this.settings,
        depthPreset: cfg.id,
        depthScale: cfg.depthScale,
        curvature: cfg.curvature,
        convergence: cfg.convergence,
        comfortMode: cfg.comfortMode,
      };
      this.syncInputsFromSettings();
      this.renderer.setParams({
        depthPreset: cfg.id,
        depthScale: cfg.depthScale,
        curvature: cfg.curvature,
        convergence: cfg.convergence,
        comfortMode: cfg.comfortMode,
      });
      void saveSettings({
        depthPreset: cfg.id,
        depthScale: cfg.depthScale,
        curvature: cfg.curvature,
        convergence: cfg.convergence,
        comfortMode: cfg.comfortMode,
      });
    });

    this.srModeSelect.addEventListener('change', () => {
      const mode = this.srModeSelect.value as SuperResolutionMode;
      this.settings = { ...this.settings, superResolution: mode };
      this.renderer.setParams({ superResolution: mode });
      void saveSettings({ superResolution: mode });
      if (mode !== 'ai') {
        this.clearAiSuperResTexture();
      } else {
        void this.maybeRunAiSuperResolution();
      }
    });

    const onControlChange = () => {
      const previewMode = this.previewSelect.value as PreviewMode;
      const depthPreset = this.depthPresetSelect.value as DepthPreset;
      const superResolution = this.srModeSelect.value as SuperResolutionMode;
      const depthScale = Number(this.depthInput.value);
      const curvature = Number(this.curveInput.value);
      const convergence = Number(this.convInput.value);
      const screenDistance = Number(this.distanceInput.value);
      const comfortMode = this.comfortInput.checked;
      this.settings = {
        ...this.settings,
        previewMode,
        depthPreset,
        superResolution,
        depthScale,
        curvature,
        convergence,
        screenDistance,
        comfortMode,
      };
      this.depthValEl.textContent = depthScale.toFixed(2);
      this.convValEl.textContent = convergence.toFixed(2);
      this.renderer.setParams({
        previewMode,
        depthPreset,
        superResolution,
        depthScale,
        curvature,
        convergence,
        screenDistance,
        comfortMode,
      });
      void saveSettings({
        previewMode,
        depthPreset,
        superResolution,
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
    window.addEventListener('beforeunload', this.onWindowPageHide);
    window.addEventListener('pagehide', this.onWindowPageHide);
    document.documentElement.appendChild(this.host);
    const activeMediaEl = this.frameSource.element;
    this.audioFocus.acquire(activeMediaEl);
    if (activeMediaEl instanceof HTMLVideoElement) {
      this.wasVideoPlayingBeforeXr =
        (!activeMediaEl.paused && !activeMediaEl.ended) || this.resumeFromNavigation;
      if (
        (options?.autoEnterXr || this.resumeFromNavigation) &&
        activeMediaEl.paused &&
        !activeMediaEl.ended
      ) {
        this.wasVideoPlayingBeforeXr = true;
        void activeMediaEl.play()?.catch?.(() => {});
        if (this.resumeFromNavigation) {
          this.armVideoPlaybackGuard(5000);
        }
      }
      this.spatialAudio.attach(activeMediaEl);
    }
    if (this.frameSource.isVideo) {
      this.startContinuousVideoWatch();
    }
    void chrome.runtime
      .sendMessage({
        type: 'SPATIAL_AUDIO_FOCUS',
        sessionId: this.sessionId,
        active: true,
      })
      .catch(() => {});
    if (document.querySelector('dialog:modal')) {
      try {
        this.host.setAttribute('popover', 'manual');
        (this.host as HTMLElement & { showPopover?: () => void }).showPopover?.();
      } catch {
        // Fallback gracefully when Popover API is unavailable or blocked.
      }
    }

    if (options?.initialHint) {
      this.statusPill.textContent = options.initialHint;
    }

    // One-click-anywhere WebXR resume after a cold OpenXR startup reset or cross-page navigation
    // where Chromium requires a fresh user click gesture to re-enter immersive WebXR.
    const handleOneClickXrResume = (ev: MouseEvent) => {
      if (!this.oneClickResumeXr || this.disposed || this.renderer.isInXr) {
        return;
      }
      const targetEl = ev.target as HTMLElement | null;
      if (targetEl?.closest?.('button, select, input, label, .bar, .video-bar')) {
        return;
      }
      this.oneClickResumeXr = false;
      // Unlock autoplay synchronously inside this fresh user click gesture before entering VR.
      const v = this.videoController.getVideo();
      if (v && !this.userPausedVideo && v.paused && !v.ended) {
        this.wasVideoPlayingBeforeXr = true;
        void v.play()?.catch?.(() => {});
      }
      void this.tryDirectXrEntry(this.directXrModeUsed, null);
    };
    this.canvas.addEventListener('click', handleOneClickXrResume);
    this.shadow.querySelector('.backdrop')?.addEventListener('click', (ev) => {
      handleOneClickXrResume(ev as MouseEvent);
    });

    if (options?.autoEnterXr) {
      void this.tryDirectXrEntry(options.preferredXrMode ?? null, options.preRequestedXrSession ?? null);
      // Safety net in case enterXr takes unusually long: kick off depth after 1.5s anyway.
      this.scheduleDeferredDepthPipeline(1500);
    } else {
      if (options?.preRequestedXrSession) {
        void options.preRequestedXrSession.promise.then((r) => r.session?.end().catch(() => {}));
      }
      if (this.resumeFromNavigation) {
        this.oneClickResumeXr = true;
      }
      void this.checkXrCapability();
      this.scheduleDeferredDepthPipeline(0);
    }
  }

  private scheduleDeferredDepthPipeline(delayMs: number): void {
    if (this.disposed || this.deferredDepthStarted) {
      return;
    }
    if (this.deferredDepthTimer !== null) {
      clearTimeout(this.deferredDepthTimer);
      this.deferredDepthTimer = null;
    }
    if (delayMs <= 0) {
      this.deferredDepthStarted = true;
      void this.startDepthPipeline();
      return;
    }
    this.deferredDepthTimer = window.setTimeout(() => {
      this.deferredDepthTimer = null;
      if (!this.disposed && !this.deferredDepthStarted) {
        this.deferredDepthStarted = true;
        void this.startDepthPipeline();
      }
    }, delayMs);
  }

  public get id(): string {
    return this.sessionId;
  }

  public acceptGrantedXrSession(preRequested: PreRequestedXrSession): void {
    if (this.disposed || this.renderer.isInXr) {
      void preRequested.promise.then((r) => r.session?.end().catch(() => {}));
      return;
    }
    this.oneClickResumeXr = false;
    void this.tryDirectXrEntry(preRequested.mode, preRequested);
  }

  private syncInputsFromSettings(): void {
    this.depthPresetSelect.value = this.settings.depthPreset;
    this.srModeSelect.value = this.settings.superResolution;
    this.depthInput.value = String(this.settings.depthScale);
    this.depthValEl.textContent = this.settings.depthScale.toFixed(2);
    this.curveInput.value = String(this.settings.curvature);
    this.convInput.value = String(this.settings.convergence);
    this.convValEl.textContent = this.settings.convergence.toFixed(2);
    this.distanceInput.value = String(this.settings.screenDistance);
    this.comfortInput.checked = this.settings.comfortMode;
    this.previewSelect.value = this.settings.previewMode;
  }

  private syncVideoPlaybackUi(state: VideoPlaybackState): void {
    this.videoBar.style.display = state.hasVideo ? 'flex' : 'none';
    this.playPauseBtn.textContent = state.paused ? 'Play' : 'Pause';
    this.videoPrevBtn.title = state.hasPrevButton ? 'Previous track' : 'Restart or back 15s';
    this.videoNextBtn.title = state.hasNextButton ? 'Next track' : 'Forward 15s';
    this.videoCurrentEl.textContent = formatMediaTime(state.currentTime);
    this.videoDurationEl.textContent = state.duration > 0 ? formatMediaTime(state.duration) : '--:--';
    this.videoSeekInput.disabled = !state.canSeek;
    if (!this.isScrubbingSeek) {
      const ratio =
        state.canSeek && state.duration > 0
          ? Math.max(0, Math.min(1, state.currentTime / state.duration))
          : 0;
      this.videoSeekInput.value = String(Math.round(ratio * 1000));
    }
    this.renderer.updateVideoHudState({
      hasVideo: state.hasVideo,
      paused: state.paused,
      currentTime: state.currentTime,
      duration: state.duration,
      canSeek: state.canSeek,
    });
    if (this.frameSource.isVideo) {
      if (!state.paused) {
        this.clearAiSuperResTexture();
      } else if (this.settings.superResolution === 'ai') {
        void this.maybeRunAiSuperResolution();
      }
    }
  }

  private toggleUserPlayPause(): void {
    const v = this.videoController.getVideo();
    if (!v) {
      return;
    }
    const willPause = !v.paused && !v.ended;
    this.userPausedVideo = willPause;
    this.wasVideoPlayingBeforeXr = !willPause;
    this.videoController.togglePlayPause();
  }

  private exitXrForPageLoad(): void {
    if (this.disposed) {
      return;
    }
    this.pageUnloading = true;
    const wasInXr = this.renderer.isInXr || this.wasInXrBeforeUnload;
    if (wasInXr) {
      void this.renderer.exitXr();
      void chrome.runtime.sendMessage({ type: 'SET_PENDING_VIDEO_RESUME', wasInXr: true }).catch(() => {});
      void chrome.runtime.sendMessage({ type: 'FOCUS_TAB_FOR_XR_RESUME' }).catch(() => {});
    }
    this.dispose();
  }

  private onXrGuardCanPlay = (): void => {
    if (this.disposed || this.userPausedVideo || !this.wasVideoPlayingBeforeXr) {
      return;
    }
    if (performance.now() > this.xrAutoResumeGuardUntilMs) {
      this.detachXrGuardCanPlay();
      return;
    }
    const v = this.videoController.getVideo();
    if (v?.paused && !v.ended) {
      void v.play()?.catch?.(() => {});
    }
  };

  private detachXrGuardCanPlay(): void {
    if (this.xrResumeCanPlayEl) {
      this.xrResumeCanPlayEl.removeEventListener('canplay', this.onXrGuardCanPlay);
      this.xrResumeCanPlayEl.removeEventListener('loadeddata', this.onXrGuardCanPlay);
      this.xrResumeCanPlayEl = null;
    }
  }

  private armVideoPlaybackGuard(durationMs: number): void {
    if (this.disposed) {
      return;
    }
    this.xrAutoResumeGuardUntilMs = Math.max(this.xrAutoResumeGuardUntilMs, performance.now() + durationMs);
    const tryResume = () => {
      if (this.disposed || this.userPausedVideo || !this.wasVideoPlayingBeforeXr) {
        return;
      }
      const v = this.videoController.getVideo();
      if (v?.paused && !v.ended) {
        void v.play()?.catch?.(() => {});
      }
    };
    const activeVid = this.videoController.getVideo();
    if (activeVid && activeVid !== this.xrResumeCanPlayEl) {
      this.detachXrGuardCanPlay();
      this.xrResumeCanPlayEl = activeVid;
      activeVid.addEventListener('canplay', this.onXrGuardCanPlay);
      activeVid.addEventListener('loadeddata', this.onXrGuardCanPlay);
    }
    tryResume();
    if (this.xrResumeRecheckTimer !== null) {
      clearTimeout(this.xrResumeRecheckTimer);
    }
    if (this.xrResumeSecondTimer !== null) {
      clearTimeout(this.xrResumeSecondTimer);
    }
    this.xrResumeRecheckTimer = window.setTimeout(() => {
      this.xrResumeRecheckTimer = null;
      tryResume();
    }, 350);
    this.xrResumeSecondTimer = window.setTimeout(() => {
      this.xrResumeSecondTimer = null;
      tryResume();
    }, 1250);
  }

  private handleXrVideoAction(action: XrVideoAction): void {
    switch (action.type) {
      case 'play-pause':
        this.toggleUserPlayPause();
        break;
      case 'prev':
        this.videoController.previousTrack();
        break;
      case 'next':
        this.videoController.nextTrack();
        break;
      case 'seek-delta':
        this.videoController.seekBySeconds(action.deltaSeconds);
        break;
      case 'seek-fraction':
        this.videoController.seekToFraction(action.fraction);
        break;
    }
  }

  private handleXrDepthChange(patch: XrDepthChangePatch): void {
    this.settings = {
      ...this.settings,
      ...patch,
    };
    this.syncInputsFromSettings();
    void saveSettings(patch);
  }

  private handleXrSrModeChange(mode: SuperResolutionMode): void {
    this.settings = {
      ...this.settings,
      superResolution: mode,
    };
    this.syncInputsFromSettings();
    void saveSettings({ superResolution: mode });
    if (mode !== 'ai') {
      this.clearAiSuperResTexture();
    } else {
      void this.maybeRunAiSuperResolution();
    }
  }

  private handleXrVrEnvironmentChange(mode: VrEnvironmentMode): void {
    this.settings = {
      ...this.settings,
      vrEnvironment: mode,
    };
    void saveSettings({ vrEnvironment: mode });
  }

  private clearAiSuperResTexture(): void {
    if (this.srColorImage) {
      this.srColorImage = null;
      this.srUploadedKey = '';
      this.srLastSourceKey = '';
      this.frameSource.invalidateColorTexture();
    }
  }

  private async maybeRunAiSuperResolution(): Promise<void> {
    if (this.disposed || this.srInFlight || this.settings.superResolution !== 'ai') {
      return;
    }
    if (this.frameSource.isVideo && !this.videoController.getState().paused) {
      return;
    }
    const frameKey = this.frameSource.isVideo
      ? `v:${this.videoController.getState().currentTime.toFixed(2)}`
      : `s:${this.frameSource.kind}`;
    if (this.srLastSourceKey === frameKey && this.srColorImage) {
      return;
    }
    this.srInFlight = true;
    try {
      const srScale = getSrModelSpec(this.settings.srModel).scale;
      const srCaptureMaxDim = srScale === 4 ? 640 : 960;
      // Never downscale already high-resolution native video/images (e.g. 1080p/4K) to a
      // small SR input and overwrite crisp native pixels with a blurry hallucinated upscale.
      const nativeTex = this.frameSource.getColorTextureSource();
      const nativeLongest = nativeTex ? Math.max(nativeTex.width, nativeTex.height) : 0;
      if (nativeLongest >= 1920) {
        return;
      }
      const captured = await this.frameSource.captureForSr(srCaptureMaxDim);
      if (!captured?.dataUrl || this.disposed || this.settings.superResolution !== 'ai') {
        return;
      }
      const res = (await chrome.runtime.sendMessage({
        type: 'SUPER_RESOLVE_FRAME',
        payload: {
          requestId: crypto.randomUUID(),
          imageDataUrl: captured.dataUrl,
          maxDim: srCaptureMaxDim,
        },
      })) as SuperResolveResult | undefined;
      if (!res || res.error || !res.dataUrl || this.disposed || this.settings.superResolution !== 'ai') {
        return;
      }
      if (nativeTex && res.width * res.height <= nativeTex.width * nativeTex.height) {
        return;
      }
      if (this.frameSource.isVideo && !this.videoController.getState().paused) {
        return;
      }
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Failed to decode SR output image'));
        el.src = res.dataUrl;
      });
      if (this.disposed || this.settings.superResolution !== 'ai') {
        return;
      }
      this.srLastSourceKey = frameKey;
      this.srUploadedKey = '';
      this.srColorImage = img;
      const backendLabel = res.backend === 'webgpu' ? 'WebGPU' : 'WASM';
      const label = res.modelLabel ?? `AI ${res.scale ?? 2}x SR`;
      const srMeta = `${res.width}x${res.height} · ${backendLabel} · ${res.inferenceMs}ms`;
      this.statusPill.textContent = `${label} (${srMeta})`;
    } catch {
      // Keep original resolution texture gracefully if SR model download/run fails.
    } finally {
      this.srInFlight = false;
    }
  }

  private onKeyDown = (e: KeyboardEvent): void => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      this.userRequestedExit = true;
      this.dispose();
      return;
    }
    if (!this.videoController.hasVideo) {
      return;
    }
    if (e.key === ' ' || e.key.toLowerCase() === 'k') {
      e.preventDefault();
      e.stopPropagation();
      this.toggleUserPlayPause();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      e.stopPropagation();
      this.videoController.seekBySeconds(-5);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      e.stopPropagation();
      this.videoController.seekBySeconds(5);
    } else if (e.key.toLowerCase() === 'j') {
      e.preventDefault();
      e.stopPropagation();
      this.videoController.seekBySeconds(-10);
    } else if (e.key.toLowerCase() === 'l') {
      e.preventDefault();
      e.stopPropagation();
      this.videoController.seekBySeconds(10);
    } else if (e.shiftKey && e.key.toUpperCase() === 'P') {
      e.preventDefault();
      e.stopPropagation();
      this.videoController.previousTrack();
    } else if (e.shiftKey && e.key.toUpperCase() === 'N') {
      e.preventDefault();
      e.stopPropagation();
      this.videoController.nextTrack();
    }
  };

  private setHostHiddenForDirectXr(hidden: boolean): void {
    this.host.style.opacity = hidden ? '0' : '1';
    this.host.style.visibility = hidden ? 'hidden' : 'visible';
    this.host.style.pointerEvents = hidden ? 'none' : 'auto';
  }

  private async tryDirectXrEntry(
    preferredMode: XrSessionMode | null,
    preRequested?: PreRequestedXrSession | null,
  ): Promise<void> {
    try {
      if (this.disposed) {
        if (preRequested) {
          void preRequested.promise.then((r) => r.session?.end().catch(() => {}));
        }
        return;
      }
      const targetMode: XrSessionMode = preferredMode ?? preRequested?.mode ?? 'immersive-vr';
      this.directXrModeUsed = targetMode;
      // Invoke enterXr synchronously with zero prior awaits so navigator.xr.requestSession
      // always runs inside the originating user click activation!
      await this.renderer.enterXr(preferredMode ?? undefined, preRequested);
      if (!this.disposed) {
        this.directXrSession = true;
        this.pendingDirectXr = false;
      }
    } catch (err) {
      if (this.disposed) {
        return;
      }
      this.pendingDirectXr = false;
      const name = err instanceof Error ? err.name : '';
      const message = err instanceof Error ? err.message : String(err);
      const isPermissionsPolicyBlock =
        name === 'SecurityError' &&
        /permissions?\s*policy|feature\s*policy|xr-spatial-tracking|disallowed/i.test(message);
      if (isPermissionsPolicyBlock) {
        await this.openTabCaptureFallback();
        return;
      }
      this.setHostHiddenForDirectXr(false);
      this.scheduleDeferredDepthPipeline(0);
      if (name !== 'NotSupportedError') {
        console.warn('[AutoSpatializer] Direct WebXR entry fell back to 3D overlay:', err);
        this.oneClickResumeXr = true;
        if (this.resumeFromNavigation) {
          // Bring Chromium to front so the headset doesn't stay on an empty void waiting for a
          // click, and keep the new page's video playing continuously while waiting for 1-click VR.
          void chrome.runtime.sendMessage({ type: 'FOCUS_TAB_FOR_XR_RESUME' }).catch(() => {});
          void this.videoController
            .getVideo()
            ?.play()
            ?.catch?.(() => {});
          this.statusPill.textContent = 'Next page playing — click anywhere to resume VR';
        } else {
          this.statusPill.textContent = `Click anywhere or Enter WebXR (${message || name || 'retry'})`;
        }
        this.tabCaptureBtn.style.display = 'inline-flex';
      }
      await this.checkXrCapability();
    }
  }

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
    const v = this.videoController.getVideo();
    if (v && !this.userPausedVideo && v.paused && !v.ended) {
      this.wasVideoPlayingBeforeXr = true;
      void v.play()?.catch?.(() => {});
    }
    try {
      // Call enterXr synchronously inside click gesture (zero prior await).
      await this.renderer.enterXr(this.directXrModeUsed ?? undefined);
    } catch (err) {
      const name = err instanceof Error ? err.name : '';
      const message = err instanceof Error ? err.message : String(err);
      const isPermissionsPolicyBlock =
        name === 'SecurityError' &&
        /permissions?\s*policy|feature\s*policy|xr-spatial-tracking|disallowed/i.test(message);
      if (isPermissionsPolicyBlock) {
        await this.openTabCaptureFallback();
        return;
      }
      this.statusPill.textContent = `WebXR unavailable (${message || 'use XR Tab'})`;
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
      mediaType: this.frameSource.isLive ? 'video' : 'image',
      title: this.frameSource.getTitle(),
    })) as { ok?: boolean; error?: string };

    if (response?.ok) {
      this.dispose();
    } else {
      this.host.style.display = 'block';
      this.setHostHiddenForDirectXr(false);
      this.callbacks.onCaptureHide?.(false);
      this.statusPill.textContent = `XR Tab capture error: ${response?.error ?? 'unknown'}`;
    }
  }

  private async prepareCrossPageNavigation(): Promise<void> {
    if (this.pendingResumeClearTimer !== null) {
      clearTimeout(this.pendingResumeClearTimer);
      this.pendingResumeClearTimer = null;
    }
    const wasInXr = this.renderer.isInXr || this.wasInXrBeforeUnload;
    if (wasInXr) {
      await chrome.runtime.sendMessage({ type: 'SET_PENDING_VIDEO_RESUME', wasInXr: true }).catch(() => {});
    }
  }

  private watchForReplacementVideo(direction: 'prev' | 'next'): void {
    if (this.videoReplacementWatcher !== null) {
      clearInterval(this.videoReplacementWatcher);
      this.videoReplacementWatcher = null;
    }
    const prevVideo = this.videoController.getVideo();
    const prevSrc = prevVideo ? prevVideo.currentSrc || prevVideo.src || '' : '';
    let ticks = 0;

    this.videoReplacementWatcher = window.setInterval(() => {
      if (this.disposed) {
        if (this.videoReplacementWatcher !== null) {
          clearInterval(this.videoReplacementWatcher);
          this.videoReplacementWatcher = null;
        }
        return;
      }
      ticks++;
      const candidates = findEligiblePageVideos();
      if (prevVideo && !prevVideo.isConnected) {
        const replacement = candidates[0] ?? null;
        if (replacement) {
          this.switchToVideoElement(replacement);
          return;
        }
      } else {
        const playingOther = candidates.find((c) => c !== prevVideo && !c.paused && !c.ended);
        if (playingOther) {
          this.switchToVideoElement(playingOther);
          return;
        }
        if (prevVideo) {
          const curSrc = prevVideo.currentSrc || prevVideo.src || '';
          if (curSrc && curSrc !== prevSrc) {
            if (this.videoReplacementWatcher !== null) {
              clearInterval(this.videoReplacementWatcher);
              this.videoReplacementWatcher = null;
            }
            this.lastDepthSentAt = 0;
            this.inFlight = false;
            this.syncVideoPlaybackUi(this.videoController.getState());
            return;
          }
        }
      }
      if (ticks >= OVERLAY_TIMING_CONFIG.replacementWatchMaxTicks && this.videoReplacementWatcher !== null) {
        clearInterval(this.videoReplacementWatcher);
        this.videoReplacementWatcher = null;
      }
    }, OVERLAY_TIMING_CONFIG.replacementWatchIntervalMs);
    void direction;
  }

  private clearPendingDepthPump(): void {
    this.pendingVideoDepthPump = false;
    if (this.pendingDepthPumpTimer !== null) {
      clearTimeout(this.pendingDepthPumpTimer);
      this.pendingDepthPumpTimer = null;
    }
  }

  private cancelVideoFrameLoop(): void {
    this.clearPendingDepthPump();
    if (this.videoFrameHandle !== null && this.frameSource.element instanceof HTMLVideoElement) {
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
  }

  private maybePumpLiveVideoDepth(): void {
    if (
      this.disposed ||
      !this.deferredDepthStarted ||
      !this.frameSource.isVideo ||
      !(this.frameSource.element instanceof HTMLVideoElement)
    ) {
      return;
    }
    const T = OVERLAY_TIMING_CONFIG;
    const renderState = this.renderer.getActiveRenderState();
    const tierMinGapMs =
      renderState.activeTier === 'low'
        ? T.lowTierMinGapMs
        : renderState.activeTier === 'balanced'
          ? T.balancedTierMinGapMs
          : T.videoBreatherMinMs;
    const now = performance.now();
    // Enforce a short post-completion GPU breather (~1-2 WebXR frames) so WebGPU inference
    // never starves the 90Hz WebXR compositor while keeping live depth updates snappy.
    const minGapMs = Math.max(
      tierMinGapMs,
      Math.min(T.videoBreatherMaxMs, Math.round(this.lastDepthInferenceMs * T.videoBreatherInferenceRatio)),
    );
    const elapsedSinceDone =
      this.lastDepthCompletedAt > 0 ? now - this.lastDepthCompletedAt : now - this.lastDepthSentAt;
    if (!this.inFlight && elapsedSinceDone >= minGapMs) {
      this.clearPendingDepthPump();
      this.lastDepthSentAt = now;
      const userMaxDim = VIDEO_RESOLUTION_MAX_DIM[this.settings.videoResolution];
      const maxDim =
        renderState.activeTier !== 'high' ? Math.min(userMaxDim, renderState.initialDepthMaxDim) : userMaxDim;
      void this.runSingleDepthStep(maxDim, true);
    } else {
      this.pendingVideoDepthPump = true;
      if (!this.inFlight && this.pendingDepthPumpTimer === null) {
        const waitMs = Math.max(T.pendingPumpMinWaitMs, Math.ceil(minGapMs - elapsedSinceDone));
        this.pendingDepthPumpTimer = window.setTimeout(() => {
          this.pendingDepthPumpTimer = null;
          if (!this.disposed && this.pendingVideoDepthPump) {
            this.maybePumpLiveVideoDepth();
          }
        }, waitMs);
      }
    }
  }

  private startVideoDepthLoop(video: HTMLVideoElement): void {
    this.cancelVideoFrameLoop();
    const vid = video as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number, meta?: { presentedFrames?: number }) => void) => number;
    };
    const pump = (_ts?: number, meta?: { presentedFrames?: number }) => {
      if (this.disposed || this.frameSource.element !== video) {
        return;
      }
      if (meta) {
        this.frameSource.notifyVideoFramePresented(meta.presentedFrames);
      }
      this.maybePumpLiveVideoDepth();
      if (vid.requestVideoFrameCallback) {
        this.videoFrameHandle = vid.requestVideoFrameCallback(pump);
      } else {
        this.videoFrameHandle = requestAnimationFrame(() => pump());
      }
    };
    pump();
  }

  private onWatchedVideoMetaChange = (): void => {
    if (this.disposed || !this.frameSource.isVideo) {
      return;
    }
    const video = this.watchedVideoEl;
    if (!video) {
      return;
    }
    const curSrc = video.currentSrc || video.src || '';
    if (curSrc && this.trackedVideoSrc && curSrc !== this.trackedVideoSrc) {
      this.handleInPlaceVideoSrcChange(video, curSrc);
    } else if (curSrc && !this.trackedVideoSrc) {
      this.trackedVideoSrc = curSrc;
    }
  };

  private onWatchedVideoEnded = (): void => {
    if (this.disposed || this.userRequestedExit || !this.frameSource.isVideo) {
      return;
    }
    this.watchedVideoEndedAtMs = performance.now();
  };

  private onDocVisibilityChange = (): void => {
    if (
      this.disposed ||
      document.visibilityState !== 'visible' ||
      this.userPausedVideo ||
      !this.frameSource.isVideo
    ) {
      return;
    }
    const v = this.videoController.getVideo();
    if (v?.paused && !v.ended && (this.resumeFromNavigation || this.wasVideoPlayingBeforeXr)) {
      this.wasVideoPlayingBeforeXr = true;
      this.armVideoPlaybackGuard(3000);
    }
  };

  private onWindowPageHide = (): void => {
    this.exitXrForPageLoad();
  };

  private onWatchedVideoPlay = (): void => {
    this.userPausedVideo = false;
    this.wasVideoPlayingBeforeXr = true;
    this.watchedVideoEndedAtMs = 0;
  };

  private onWatchedVideoPause = (): void => {
    const video = this.watchedVideoEl;
    if (video && !this.disposed && this.frameSource.isVideo && !this.renderer.isInXr && !video.ended) {
      this.maybePumpLiveVideoDepth();
    }
    if (!video || this.disposed || this.userPausedVideo || video.ended || !this.wasVideoPlayingBeforeXr) {
      return;
    }
    if (performance.now() <= this.xrAutoResumeGuardUntilMs) {
      void video.play()?.catch?.(() => {});
    }
  };

  private onWatchedVideoSeeked = (): void => {
    if (this.disposed || !this.frameSource.isVideo) {
      return;
    }
    this.depthEpoch++;
    this.watchedVideoEndedAtMs = 0;
    this.clearAiSuperResTexture();
    this.renderer.resetDepthState();
    this.frameSource.invalidateDepthCapture();
    void chrome.runtime.sendMessage({ type: 'RELEASE_SESSION', sessionId: this.sessionId }).catch(() => {});
    this.lastDepthSentAt = 0;
    this.lastDepthCompletedAt = 0;
    this.inFlight = false;
    this.clearPendingDepthPump();
    this.maybePumpLiveVideoDepth();
  };

  private detachWatchedVideoListeners(): void {
    if (!this.watchedVideoEl) {
      return;
    }
    this.watchedVideoEl.removeEventListener('emptied', this.onWatchedVideoMetaChange);
    this.watchedVideoEl.removeEventListener('loadedmetadata', this.onWatchedVideoMetaChange);
    this.watchedVideoEl.removeEventListener('loadstart', this.onWatchedVideoMetaChange);
    this.watchedVideoEl.removeEventListener('ended', this.onWatchedVideoEnded);
    this.watchedVideoEl.removeEventListener('play', this.onWatchedVideoPlay);
    this.watchedVideoEl.removeEventListener('pause', this.onWatchedVideoPause);
    this.watchedVideoEl.removeEventListener('seeked', this.onWatchedVideoSeeked);
    this.watchedVideoEl = null;
  }

  private bindWatchedVideoListeners(video: HTMLVideoElement): void {
    this.detachWatchedVideoListeners();
    this.watchedVideoEl = video;
    this.trackedVideoSrc = video.currentSrc || video.src || '';
    video.addEventListener('emptied', this.onWatchedVideoMetaChange);
    video.addEventListener('loadedmetadata', this.onWatchedVideoMetaChange);
    video.addEventListener('loadstart', this.onWatchedVideoMetaChange);
    video.addEventListener('ended', this.onWatchedVideoEnded);
    video.addEventListener('play', this.onWatchedVideoPlay);
    video.addEventListener('pause', this.onWatchedVideoPause);
    video.addEventListener('seeked', this.onWatchedVideoSeeked);
  }

  private handleInPlaceVideoSrcChange(video: HTMLVideoElement, nextSrc: string): void {
    this.depthEpoch++;
    this.watchedVideoEndedAtMs = 0;
    this.trackedVideoSrc = nextSrc;
    this.clearAiSuperResTexture();
    this.renderer.resetDepthState();
    this.frameSource.rebindVideo(video);
    this.spatialAudio.attach(video);
    void chrome.runtime.sendMessage({ type: 'RELEASE_SESSION', sessionId: this.sessionId }).catch(() => {});
    this.lastDepthSentAt = 0;
    this.lastDepthCompletedAt = 0;
    this.inFlight = false;
    this.clearPendingDepthPump();
    this.hasTuned = false;
    this.syncVideoPlaybackUi(this.videoController.getState());
    if (!this.userPausedVideo) {
      this.wasVideoPlayingBeforeXr = true;
      this.armVideoPlaybackGuard(4000);
    }
  }

  private startContinuousVideoWatch(): void {
    const initial = this.frameSource.element instanceof HTMLVideoElement ? this.frameSource.element : null;
    if (initial) {
      this.bindWatchedVideoListeners(initial);
    }
    document.addEventListener('visibilitychange', this.onDocVisibilityChange);
    if (this.continuousVideoWatchTimer !== null) {
      clearInterval(this.continuousVideoWatchTimer);
    }
    this.continuousVideoWatchTimer = window.setInterval(() => {
      if (this.disposed || !this.frameSource.isVideo) {
        return;
      }
      const now = performance.now();
      // Detect SPA route change (history.pushState URL change without full document reload):
      // keep same-page multi-episode playback running, but auto-exit WebXR if the SPA navigates
      // away to a page with no video left.
      const curHref = typeof location !== 'undefined' ? location.href : '';
      if (curHref && this.trackedLocationHref && curHref !== this.trackedLocationHref) {
        this.trackedLocationHref = curHref;
        this.spaNavigatedAtMs = now;
        this.spaMissingVideoSinceMs = 0;
        if (!this.userPausedVideo) {
          this.wasVideoPlayingBeforeXr = true;
          this.armVideoPlaybackGuard(4500);
        }
      }
      const cur = this.frameSource.element instanceof HTMLVideoElement ? this.frameSource.element : null;
      const candidates = findEligiblePageVideos();
      if (cur && !cur.isConnected) {
        const replacement =
          candidates.find((c) => !c.paused && !c.ended && c.readyState >= 2) ?? candidates[0] ?? null;
        if (replacement) {
          this.spaMissingVideoSinceMs = 0;
          this.switchToVideoElement(replacement);
          return;
        }
        if (this.spaNavigatedAtMs > 0 && this.renderer.isInXr) {
          if (this.spaMissingVideoSinceMs === 0) {
            this.spaMissingVideoSinceMs = now;
          } else if (now - this.spaMissingVideoSinceMs >= 2000) {
            this.exitXrForPageLoad();
          }
        }
        return;
      }
      this.spaMissingVideoSinceMs = 0;
      if (cur) {
        const curSrc = cur.currentSrc || cur.src || '';
        if (curSrc && this.trackedVideoSrc && curSrc !== this.trackedVideoSrc) {
          this.handleInPlaceVideoSrcChange(cur, curSrc);
          return;
        }
        if (curSrc && !this.trackedVideoSrc) {
          this.trackedVideoSrc = curSrc;
        }
        if (cur.ended || cur.paused) {
          const playingOther = candidates.find(
            (c) => c !== cur && !c.paused && !c.ended && c.readyState >= 2,
          );
          if (playingOther) {
            this.switchToVideoElement(playingOther);
            return;
          }
          if (cur.ended) {
            // SPA season transition: a fresh replacement <video> may mount paused before autoplay starts.
            const freshOther = candidates.find(
              (c) => c !== cur && !c.ended && (c.readyState >= 1 || Boolean(c.currentSrc || c.src)),
            );
            if (freshOther) {
              this.switchToVideoElement(freshOther);
            }
          }
        }
      }
    }, 500);
  }

  private switchToVideoElement(nextVideo: HTMLVideoElement): void {
    if (this.disposed) {
      return;
    }
    if (this.videoReplacementWatcher !== null) {
      clearInterval(this.videoReplacementWatcher);
      this.videoReplacementWatcher = null;
    }
    const prevVideo = this.videoController.getVideo();
    if (prevVideo && prevVideo !== nextVideo && prevVideo.isConnected) {
      prevVideo.pause();
    }
    this.cancelVideoFrameLoop();

    this.depthEpoch++;
    this.watchedVideoEndedAtMs = 0;
    this.clearAiSuperResTexture();
    this.renderer.resetDepthState();
    this.frameSource.rebindVideo(nextVideo);
    this.bindWatchedVideoListeners(nextVideo);
    this.videoController.setVideo(nextVideo);
    this.audioFocus.acquire(nextVideo);
    this.spatialAudio.attach(nextVideo);
    void chrome.runtime.sendMessage({ type: 'RELEASE_SESSION', sessionId: this.sessionId }).catch(() => {});

    try {
      nextVideo.scrollIntoView({
        block: 'center',
        behavior: 'instant' as ScrollBehavior,
      });
    } catch {
      // Ignore scroll failures in restricted/headless environments.
    }
    void nextVideo.play()?.catch?.(() => {});
    if (!this.userPausedVideo) {
      this.wasVideoPlayingBeforeXr = true;
      this.armVideoPlaybackGuard(4000);
    }

    this.lastDepthSentAt = 0;
    this.lastDepthCompletedAt = 0;
    this.inFlight = false;
    this.clearPendingDepthPump();
    this.hasTuned = false;
    if (this.frameSource.isVideo) {
      this.startVideoDepthLoop(nextVideo);
    }
  }

  private pushTextureToRenderer(): void {
    if (
      this.frameSource.isVideo &&
      this.frameSource.element instanceof HTMLVideoElement &&
      !this.frameSource.element.isConnected
    ) {
      const candidates = findEligiblePageVideos();
      if (candidates[0]) {
        this.switchToVideoElement(candidates[0]);
      }
    }
    if (
      this.srColorImage?.complete &&
      this.srColorImage.naturalWidth > 0 &&
      !(this.frameSource.isVideo && !this.videoController.getState().paused)
    ) {
      if (this.srUploadedKey !== this.srLastSourceKey) {
        this.renderer.updateColorTexture(
          this.srColorImage,
          this.srColorImage.naturalWidth,
          this.srColorImage.naturalHeight,
        );
        this.srUploadedKey = this.srLastSourceKey;
      }
      return;
    }
    const tex = this.frameSource.getColorTextureSourceIfChanged();
    if (!tex) {
      return;
    }
    try {
      this.renderer.updateColorTexture(tex.source, tex.width, tex.height);
      this.frameSource.confirmColorTextureUploaded(tex.source, tex.width, tex.height);
      // During active WebXR, Chromium pauses/throttles 2D requestVideoFrameCallback; drive
      // live video depth dispatch directly from the 90Hz XR frame callback so depth never stalls.
      if (this.renderer.isInXr && this.frameSource.isVideo) {
        this.maybePumpLiveVideoDepth();
      }
    } catch {
      this.frameSource.invalidateColorTexture();
      // Cross-origin video texture upload blocked by WebGL: offer tab capture fallback.
      this.tabCaptureBtn.style.display = 'inline-flex';
      this.statusPill.textContent = 'Site restricts canvas readback — click Open in XR Tab';
    }
  }

  private async startDepthPipeline(): Promise<void> {
    this.startStatusPolling();

    if (this.frameSource.isVideo && this.frameSource.element instanceof HTMLVideoElement) {
      this.startVideoDepthLoop(this.frameSource.element);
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

    // For low-res static images with AI Super-Resolution enabled, run SR FIRST so Depth
    // Anything V2 estimates sharper silhouettes directly from the super-resolved frame.
    if (this.settings.superResolution === 'ai') {
      await this.maybeRunAiSuperResolution();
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

  private async runSingleDepthStep(maxDim: number, isVideo: boolean): Promise<void> {
    if (this.disposed || this.inFlight) {
      return;
    }
    this.inFlight = true;
    const reqEpoch = this.depthEpoch;
    const capturedVideoTime =
      isVideo && this.frameSource.element instanceof HTMLVideoElement
        ? this.frameSource.element.currentTime
        : null;
    try {
      let capture =
        !isVideo &&
        this.srColorImage?.complete &&
        this.srColorImage.naturalWidth > 0 &&
        this.settings.superResolution === 'ai'
          ? await this.frameSource.captureImageElementForDepth(this.srColorImage, maxDim)
          : await this.frameSource.captureForDepth(maxDim);
      if (
        capture.tainted &&
        !this.triedCroppedFallback &&
        !this.renderer.isInXr &&
        !this.pendingDirectXr &&
        !this.frameSource.isVideo &&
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
      if (isVideo) {
        if (capture.sceneCutDetected) {
          this.renderer.resetDepthState();
        }
        this.renderer.captureDepthRefSnapshot();
      }

      const rtSpan = traceStart('AS:depth.requestRoundTrip', 'AutoSpatializer: Pipeline');
      const preferDepth8 = isVideo && this.renderer.getActiveRenderState().preferDepth8;
      const result = (await chrome.runtime.sendMessage({
        type: 'ESTIMATE_DEPTH',
        payload: {
          requestId: crypto.randomUUID(),
          sessionId: this.sessionId,
          imageDataUrl: frame.dataUrl,
          rawRgbBase64: frame.rawRgbBase64,
          rawWidth: frame.rawRgbBase64 ? frame.width : undefined,
          rawHeight: frame.rawRgbBase64 ? frame.height : undefined,
          maxDim,
          isVideo,
          comfortMode: this.settings.comfortMode,
          temporalMultiFrame: this.settings.temporalMultiFrame,
          preferDepth8,
        },
      })) as DepthEstimateResult;
      traceEnd(
        rtSpan,
        rtSpan
          ? [
              ['isVideo', isVideo],
              ['maxDim', maxDim],
            ]
          : undefined,
      );

      if (!result || result.dropped || this.disposed || reqEpoch !== this.depthEpoch) {
        if (isVideo && !this.disposed) {
          this.renderer.invalidateFlowRef();
        }
        return;
      }
      if (
        capturedVideoTime !== null &&
        this.frameSource.element instanceof HTMLVideoElement &&
        !this.frameSource.element.srcObject &&
        Math.abs(this.frameSource.element.currentTime - capturedVideoTime) > 0.6
      ) {
        if (isVideo && !this.disposed) {
          this.renderer.invalidateFlowRef();
        }
        return;
      }
      if (result.error) {
        if (isVideo && !this.disposed) {
          this.renderer.invalidateFlowRef();
        }
        this.statusPill.textContent = `Depth error: ${result.error}`;
        return;
      }
      if (result.unchanged) {
        this.hasDepthResult = true;
        this.lastDepthInferenceMs = 0;
        this.stopStatusPolling();
        const backendLabel = result.backend === 'webgpu' ? 'WebGPU' : 'WASM';
        const modelFamily = getDepthModelSpec(this.settings.depthModel).familyLabel;
        this.statusPill.textContent = `${modelFamily} (${backendLabel} · 0ms)`;
        return;
      }

      const prevScratch = this.depthDecodeScratch;
      const depthBytes = base64ToUint8(result.depth16Base64 ?? result.depthBase64, prevScratch ?? undefined);
      if (!prevScratch || depthBytes.buffer !== prevScratch.buffer) {
        this.depthDecodeScratch = depthBytes;
      }
      this.hasDepthResult = true;
      this.lastDepthInferenceMs = result.inferenceMs;
      this.stopStatusPolling();
      const transitionMs = isVideo
        ? computeAdaptiveVideoTransitionMs(result.inferenceMs, result.sceneCut)
        : 0;
      this.renderer.updateDepthMap(depthBytes, result.width, result.height, transitionMs, {
        sceneCut: result.sceneCut,
        commitRefSnapshot: isVideo,
      });
      const backendLabel = result.backend === 'webgpu' ? 'WebGPU' : 'WASM';
      const mfTag = result.multiFrame ? ' · 2F' : '';
      const modelFamily = getDepthModelSpec(this.settings.depthModel).familyLabel;
      this.statusPill.textContent = `${modelFamily} (${backendLabel}${mfTag} · ${result.inferenceMs}ms)`;
      if (this.settings.superResolution === 'ai' && (!isVideo || this.videoController.getState().paused)) {
        void this.maybeRunAiSuperResolution();
      }

      if (!this.hasTuned && this.settings.gemmaAutoTune && frame.dataUrl) {
        this.hasTuned = true;
        void this.requestAutoTuning(frame.dataUrl, result.depthBase64, result.width, result.height);
      }
    } finally {
      this.inFlight = false;
      this.lastDepthCompletedAt = performance.now();
      if (
        isVideo &&
        !this.disposed &&
        !this.renderer.isInXr &&
        this.pendingVideoDepthPump &&
        this.pendingDepthPumpTimer === null
      ) {
        const delayMs = Math.max(8, Math.min(24, Math.round(this.lastDepthInferenceMs * 0.18)));
        this.pendingDepthPumpTimer = window.setTimeout(() => {
          this.pendingDepthPumpTimer = null;
          if (!this.disposed && this.pendingVideoDepthPump) {
            this.maybePumpLiveVideoDepth();
          }
        }, delayMs);
      }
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
      let nextDepthScale = tuning.depthScale;
      let nextCurvature = tuning.curvature;
      let nextConvergence = tuning.convergence;
      if (!this.settings.comfortMode) {
        const presetCfg = getDepthPresetConfig(this.settings.depthPreset);
        // Keep active preset's VAC-safe relief & people-stand-out convergence centered around
        // the foreground/background boundary instead of flattening or pushing too close.
        nextDepthScale = Number(
          Math.max(
            Math.max(0.24, presetCfg.depthScale * 0.94),
            Math.min(presetCfg.depthScale * 1.08, this.settings.depthScale * 0.75 + tuning.depthScale * 0.25),
          ).toFixed(3),
        );
        if (this.settings.convergence <= 0.45) {
          // Stay inside FOCUS: POP while preserving stronger popout/extreme convergence targets.
          const minPopConv = Math.min(0.34, presetCfg.convergence);
          nextConvergence = Number(
            Math.max(
              minPopConv,
              Math.min(
                0.45,
                this.settings.convergence + (tuning.convergence - this.settings.convergence) * 0.25,
              ),
            ).toFixed(3),
          );
        } else if (this.settings.convergence <= 0.56) {
          nextConvergence = Number(
            Math.max(
              0.4,
              Math.min(0.56, this.settings.convergence + (tuning.convergence - 0.52) * 0.08),
            ).toFixed(3),
          );
        } else {
          nextConvergence = Number((this.settings.convergence * 0.75 + tuning.convergence * 0.25).toFixed(3));
        }
        nextCurvature = Number((this.settings.curvature * 0.75 + tuning.curvature * 0.25).toFixed(3));
      }
      this.settings = {
        ...this.settings,
        depthScale: nextDepthScale,
        curvature: nextCurvature,
        convergence: nextConvergence,
      };
      this.syncInputsFromSettings();
      this.renderer.setParams({
        depthScale: nextDepthScale,
        curvature: nextCurvature,
        convergence: nextConvergence,
      });
      const tunerTag =
        tuning.source === 'ollama-gemma' ? 'Gemma' : tuning.source === 'chrome-ai' ? 'Chrome AI' : 'Auto';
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
    this.clearPendingDepthPump();
    if (this.pendingResumeClearTimer !== null) {
      clearTimeout(this.pendingResumeClearTimer);
      this.pendingResumeClearTimer = null;
    }
    if (this.videoReplacementWatcher !== null) {
      clearInterval(this.videoReplacementWatcher);
      this.videoReplacementWatcher = null;
    }
    if (this.xrResumeRecheckTimer !== null) {
      clearTimeout(this.xrResumeRecheckTimer);
      this.xrResumeRecheckTimer = null;
    }
    if (this.xrResumeSecondTimer !== null) {
      clearTimeout(this.xrResumeSecondTimer);
      this.xrResumeSecondTimer = null;
    }
    this.detachXrGuardCanPlay();
    if (this.continuousVideoWatchTimer !== null) {
      clearInterval(this.continuousVideoWatchTimer);
      this.continuousVideoWatchTimer = null;
    }
    this.detachWatchedVideoListeners();
    window.removeEventListener('beforeunload', this.onWindowPageHide);
    window.removeEventListener('pagehide', this.onWindowPageHide);
    document.removeEventListener('visibilitychange', this.onDocVisibilityChange);
    if (this.deferredDepthTimer !== null) {
      clearTimeout(this.deferredDepthTimer);
      this.deferredDepthTimer = null;
    }
    if (this.userRequestedExit) {
      void chrome.runtime.sendMessage({ type: 'CLEAR_PENDING_VIDEO_RESUME' }).catch(() => {});
    }
    this.spatialAudio.dispose();
    this.unsubscribeVideoController();
    this.videoController.dispose();
    this.stopStatusPolling();
    window.removeEventListener('keydown', this.onKeyDown, true);
    this.cancelVideoFrameLoop();
    if (this.canvasFrameHandle !== null) {
      cancelAnimationFrame(this.canvasFrameHandle);
      this.canvasFrameHandle = null;
    }
    this.audioFocus.release();
    void chrome.runtime
      .sendMessage({
        type: 'SPATIAL_AUDIO_FOCUS',
        sessionId: this.sessionId,
        active: false,
      })
      .catch(() => {});
    void chrome.runtime.sendMessage({ type: 'RELEASE_SESSION', sessionId: this.sessionId }).catch(() => {});
    this.renderer.dispose();
    this.frameSource.dispose();
    if (this.host.hasAttribute('popover')) {
      try {
        (this.host as HTMLElement & { hidePopover?: () => void }).hidePopover?.();
      } catch {
        // Ignore if popover was not open.
      }
    }
    this.host.remove();
    this.callbacks.onClose();
  }
}

// WebXR-safe animation frame wait: in active `immersive-vr` sessions Chromium pauses
// `window.requestAnimationFrame`, so a 34ms timer fallback guarantees page click/scroll
// snapshot refreshes never stall while inside VR.
function waitOneAnimationFrame(): Promise<void> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve();
    };
    const timer = window.setTimeout(finish, 34);
    requestAnimationFrame(finish);
  });
}

function waitTwoAnimationFrames(): Promise<void> {
  return waitOneAnimationFrame().then(() => waitOneAnimationFrame());
}

export function computeTopViewportNormalizedRect(el: Element): NormalizedRect | null {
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
