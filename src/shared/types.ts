export type VideoResolutionPreset = 'fast' | 'balanced' | 'quality';
export type PreviewMode = 'parallax' | 'sbs' | 'anaglyph';
export type PageSpatializeStatus = 'off' | 'loading' | 'active';

export interface ExtensionSettings {
  enabled: boolean;
  autoSpatializePage: boolean;
  comfortMode: boolean;
  screenDistance: number;
  depthScale: number;
  curvature: number;
  convergence: number;
  videoResolution: VideoResolutionPreset;
  previewMode: PreviewMode;
  gemmaAutoTune: boolean;
  ollamaEndpoint: string;
  ollamaModel: string;
  modelBaseUrl: string;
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
  maxDim: number;
  isVideo: boolean;
  comfortMode?: boolean;
}

export interface DepthEstimateResult {
  requestId: string;
  sessionId: string;
  width: number;
  height: number;
  depthBase64: string;
  inferenceMs: number;
  backend: 'webgpu' | 'wasm';
  dropped?: boolean;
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
  mediaType: 'video' | 'image' | 'page';
  title: string;
}

export type RuntimeRequest =
  | { type: 'ESTIMATE_DEPTH'; payload: DepthEstimatePayload }
  | { type: 'TUNE_SCENE'; payload: TuneScenePayload }
  | { type: 'GET_MODEL_STATUS' }
  | { type: 'PRELOAD_MODEL' }
  | { type: 'CLEAR_MODEL_CACHE' }
  | { type: 'FETCH_IMAGE_DATA_URL'; url: string }
  | { type: 'CAPTURE_VISIBLE_TAB' }
  | {
      type: 'OPEN_TAB_CAPTURE_VIEWER';
      cropRect: NormalizedRect | null;
      mediaType: 'video' | 'image' | 'page';
      title: string;
    }
  | { type: 'GET_CAPTURE_SESSION'; sessionId: string }
  | { type: 'CLOSE_VIEWER_AND_RETURN'; sourceTabId?: number };

export const VIDEO_RESOLUTION_MAX_DIM: Record<VideoResolutionPreset, number> = {
  fast: 196,
  balanced: 252,
  quality: 336,
};

export const IMAGE_DEPTH_MAX_DIM = 392;
