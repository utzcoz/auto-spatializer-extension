export type VideoResolutionPreset = 'fast' | 'balanced' | 'quality';
export type PreviewMode = 'parallax' | 'sbs' | 'anaglyph';
export type DepthPreset = 'subtle' | 'cinema' | 'portrait' | 'popout' | 'extreme';
export type DepthModelId =
  | 'v2-small-fp16'
  | 'v2-small-q4'
  | 'moge2-vits'
  | 'distill-small'
  | 'v3-small'
  | 'v3-small-fp16'
  | 'v3-small-q8'
  | 'v3-base';
export type SrModelId =
  | 'swin2sr-realworld-4x'
  | 'realesr-general-x4v3'
  | 'swin2sr-classical-2x'
  | 'swin2sr-light-2x';
export type SuperResolutionMode = 'off' | 'gpu' | 'ai';
export type VrEnvironmentMode = 'ambient' | 'void' | 'venice';

export interface ExtensionSettings {
  settingsVersion?: number;
  enabled: boolean;
  comfortMode: boolean;
  depthPreset: DepthPreset;
  depthModel: DepthModelId;
  srModel: SrModelId;
  superResolution: SuperResolutionMode;
  vrEnvironment: VrEnvironmentMode;
  screenDistance: number;
  depthScale: number;
  curvature: number;
  convergence: number;
  videoResolution: VideoResolutionPreset;
  previewMode: PreviewMode;
  temporalMultiFrame: boolean;
  gemmaAutoTune: boolean;
  ollamaEndpoint: string;
  ollamaModel: string;
  modelBaseUrl: string;
  srModelBaseUrl: string;
  perfettoTracing: boolean;
}

export interface SceneTuning {
  source: 'chrome-ai' | 'ollama-gemma' | 'heuristic';
  sceneType: string;
  depthScale: number;
  convergence: number;
  curvature: number;
  reason?: string;
}

export interface ModelStatus {
  state: 'idle' | 'downloading' | 'loading' | 'ready' | 'error';
  cached?: boolean;
  downloadPercent?: number;
  downloadedMB?: number;
  totalMB?: number;
  backend?: 'webgpu' | 'wasm';
  lastInferenceMs?: number;
  error?: string;
}

export interface NormalizedRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DepthEstimatePayload {
  requestId: string;
  sessionId: string;
  imageDataUrl: string;
  /** Optional zero-JPEG raw 3-channel RGB frame (`width * height * 3` bytes, base64). */
  rawRgbBase64?: string;
  rawWidth?: number;
  rawHeight?: number;
  maxDim: number;
  isVideo: boolean;
  comfortMode?: boolean;
  temporalMultiFrame?: boolean;
  /** Request compact 8-bit depthBase64 payload on low-end GPUs (skips 16-bit depth16Base64). */
  preferDepth8?: boolean;
}

export interface DepthEstimateResult {
  requestId: string;
  sessionId: string;
  width: number;
  height: number;
  depthBase64: string;
  /** Optional 16-bit big-endian packed depth (2 bytes/px) for banding-free R16F upload. */
  depth16Base64?: string;
  /** True when RGB/depth scene-cut detection reset temporal EMA (renderer snaps immediately). */
  sceneCut?: boolean;
  /** True when Depth Anything V3 executed with native S=2 cross-frame temporal attention. */
  multiFrame?: boolean;
  inferenceMs: number;
  backend: 'webgpu' | 'wasm';
  dropped?: boolean;
  /** True when near-static video RGB skipped redundant depth inference on settled frames. */
  unchanged?: boolean;
  error?: string;
}

export interface SuperResolvePayload {
  requestId: string;
  imageDataUrl: string;
  maxDim?: number;
}

export interface SuperResolveResult {
  requestId: string;
  dataUrl: string;
  width: number;
  height: number;
  scale?: number;
  modelLabel?: string;
  inferenceMs: number;
  backend: 'webgpu' | 'wasm';
  error?: string;
}

export interface TuneScenePayload {
  imageDataUrl: string;
  depthBase64: string;
  width: number;
  height: number;
  title: string;
  settings: ExtensionSettings;
}

export interface CaptureSessionInfo {
  sessionId: string;
  streamId: string;
  sourceTabId: number;
  cropRect: NormalizedRect | null;
  mediaType: 'video' | 'image';
  title: string;
}

export type RuntimeRequest =
  | { type: 'ESTIMATE_DEPTH'; payload: DepthEstimatePayload }
  | { type: 'TUNE_SCENE'; payload: TuneScenePayload }
  | { type: 'GET_MODEL_STATUS' }
  | { type: 'PRELOAD_MODEL' }
  | { type: 'CLEAR_MODEL_CACHE' }
  | { type: 'SUPER_RESOLVE_FRAME'; payload: SuperResolvePayload }
  | { type: 'GET_SR_MODEL_STATUS' }
  | { type: 'PRELOAD_SR_MODEL' }
  | { type: 'FETCH_IMAGE_DATA_URL'; url: string }
  | { type: 'CAPTURE_VISIBLE_TAB'; quality?: number }
  | {
      type: 'OPEN_TAB_CAPTURE_VIEWER';
      cropRect: NormalizedRect | null;
      mediaType: 'video' | 'image';
      title: string;
      sourceTabId?: number;
      windowId?: number;
    }
  | { type: 'GET_CAPTURE_SESSION'; sessionId: string }
  | { type: 'CLOSE_VIEWER_AND_RETURN'; sourceTabId?: number }
  | { type: 'SPATIAL_AUDIO_FOCUS'; sessionId: string; active: boolean }
  | { type: 'SET_PENDING_VIDEO_RESUME'; wasInXr: boolean }
  | { type: 'CLEAR_PENDING_VIDEO_RESUME' }
  | { type: 'PEEK_PENDING_VIDEO_RESUME' }
  | { type: 'CONSUME_PENDING_VIDEO_RESUME' }
  | { type: 'FOCUS_TAB_FOR_XR_RESUME' }
  | { type: 'CHECK_CAPTURED_TAB_MEDIA' }
  | { type: 'VIEWER_READY'; sourceTabId?: number }
  | { type: 'UPDATE_CAPTURE_MEDIA'; cropRect: NormalizedRect | null; title?: string }
  | {
      type: 'CAPTURE_VIDEO_STATE';
      state: {
        hasVideo: boolean;
        paused: boolean;
        currentTime: number;
        duration: number;
        canSeek: boolean;
      };
    }
  | {
      type: 'CAPTURE_VIDEO_ACTION';
      sourceTabId?: number;
      action:
        | { type: 'play-pause' }
        | { type: 'prev' }
        | { type: 'next' }
        | { type: 'seek-delta'; deltaSeconds: number }
        | { type: 'seek-fraction'; fraction: number };
    };

export const VIDEO_RESOLUTION_MAX_DIM: Record<VideoResolutionPreset, number> = {
  fast: 196,
  balanced: 252,
  quality: 336,
};

export const IMAGE_DEPTH_MAX_DIM = 392;
