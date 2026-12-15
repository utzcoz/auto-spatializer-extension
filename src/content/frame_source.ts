import {
  computeModelDimensions,
  computeRgbSceneStats,
  extractRgbU8,
  TEMPORAL_SCENE_CUT_CONSTANTS,
  uint8ToBase64,
} from '../shared/depth_preprocess';
import {
  computeQuickFrameSignature,
  isFrameVisuallyBlank,
  type MediaKind,
  resolveBestImageUrl,
} from '../shared/media_patterns';
import { traceEnd, traceStart } from '../shared/perf_trace';
import { computeSrInputDimensions } from '../shared/sr_preprocess';
import { IMAGE_DEPTH_MAX_DIM, type NormalizedRect } from '../shared/types';
import type { DetectedMedia } from './media_detector';

export type FrameSourceInput = DetectedMedia;

export interface CapturedFrame {
  dataUrl: string;
  /** Optional lossless raw 3-channel RGB frame (`width * height * 3` bytes, base64). */
  rawRgbBase64?: string;
  width: number;
  height: number;
}

export interface DepthCaptureResult {
  frame: CapturedFrame | null;
  tainted: boolean;
  blank?: boolean;
  unchanged?: boolean;
  sceneCutDetected?: boolean;
}

/**
 * Unifies frame extraction and WebGL texture sourcing across `<video>`, `<img>`,
 * `<canvas>`, `<svg><image>`, and CSS `background-image`.
 */
export class FrameSource {
  public readonly kind: MediaKind;
  public element: Element | null;
  private readonly sourceUrl: string | undefined;

  private readonly captureCanvas: HTMLCanvasElement;
  private readonly captureCtx: CanvasRenderingContext2D;
  private offscreenCaptureCanvas: OffscreenCanvas | null = null;
  private offscreenCaptureCtx: OffscreenCanvasRenderingContext2D | null = null;
  private rawRgbScratch: Uint8Array | null = null;
  private lastDepthRgbSnapshot: Uint8Array | null = null;
  private fallbackImage: HTMLImageElement | null = null;
  private fallbackCapturedOnce = false;
  private lastCanvasSignature: number | null = null;
  private consecutiveBlankFrames = 0;
  private imageLoadPromise: Promise<HTMLImageElement | null> | null = null;
  private lastUploadedColorSource: TexImageSource | null = null;
  private lastUploadedColorWidth = 0;
  private lastUploadedColorHeight = 0;
  private lastUploadedVideoTime = -1;
  private lastUploadedAtMs = 0;
  private presentedVideoFrameSeq = 0;
  private lastUploadedVideoFrameSeq = -1;
  private lastUploadedDecodedFrames = -1;
  private hasVideoFrameCallbackSignal = false;
  private lastCapturedVideoTime = -1;
  private lastCapturedVideoWidth = 0;
  private videoFramesCaptured = 0;
  private videoProvenNonBlank = false;
  private colorTextureDirty = true;
  private disposed = false;

  constructor(target: FrameSourceInput) {
    this.captureCanvas = document.createElement('canvas');
    const ctx = this.captureCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Failed to create capture canvas 2D context');
    }
    this.captureCtx = ctx;

    this.kind = target.kind;
    this.element = target.element;
    this.sourceUrl = target.sourceUrl;

    if (target.kind === 'video') {
      const video = target.element as HTMLVideoElement;
      const posterUrl = video.poster || target.sourceUrl;
      if (video.readyState < 2 && posterUrl) {
        void this.ensureLoadedFallbackImage(posterUrl);
      }
    } else if (target.kind === 'svg-image' || target.kind === 'css-bg') {
      if (target.sourceUrl) {
        void this.ensureLoadedFallbackImage(target.sourceUrl);
      }
    }
  }

  public get isVideo(): boolean {
    return this.kind === 'video';
  }

  public get isCanvas(): boolean {
    return this.kind === 'canvas';
  }

  public get isLive(): boolean {
    return this.kind === 'video' || this.kind === 'canvas';
  }

  public getTitle(): string {
    if (this.element instanceof HTMLImageElement && this.element.alt) {
      return this.element.alt;
    }
    const aria = this.element?.getAttribute('aria-label');
    if (aria) {
      return aria;
    }
    return document.title || 'Media';
  }

  public rebindVideo(video: HTMLVideoElement): void {
    if (this.disposed || this.kind !== 'video') {
      return;
    }
    this.element = video;
    this.lastUploadedColorSource = null;
    this.lastUploadedColorWidth = 0;
    this.lastUploadedColorHeight = 0;
    this.lastUploadedVideoTime = -1;
    this.lastUploadedAtMs = 0;
    this.presentedVideoFrameSeq = 0;
    this.lastUploadedVideoFrameSeq = -1;
    this.lastUploadedDecodedFrames = -1;
    this.hasVideoFrameCallbackSignal = false;
    this.lastCapturedVideoTime = -1;
    this.lastCapturedVideoWidth = 0;
    this.videoFramesCaptured = 0;
    this.videoProvenNonBlank = false;
    this.lastDepthRgbSnapshot = null;
    this.fallbackImage = null;
    this.fallbackCapturedOnce = false;
    this.colorTextureDirty = true;
  }

  public invalidateDepthCapture(): void {
    this.lastCapturedVideoTime = -1;
    this.lastCapturedVideoWidth = 0;
    this.lastDepthRgbSnapshot = null;
    this.colorTextureDirty = true;
  }

  private resizeCaptureCanvas(width: number, height: number): void {
    if (this.captureCanvas.width !== width) {
      this.captureCanvas.width = width;
    }
    if (this.captureCanvas.height !== height) {
      this.captureCanvas.height = height;
    }
  }

  /**
   * Crops a full-tab visible screenshot to a normalized sub-rectangle and stores it
   * as the local texture/depth fallback source.
   */
  public async setCroppedSnapshotDataUrl(fullTabDataUrl: string, crop: NormalizedRect): Promise<boolean> {
    if (this.disposed) {
      return false;
    }
    try {
      const fullImg = await loadDataUrlImage(fullTabDataUrl);
      if (this.disposed || fullImg.naturalWidth === 0 || fullImg.naturalHeight === 0) {
        return false;
      }
      const sx = Math.max(0, Math.floor(crop.x * fullImg.naturalWidth));
      const sy = Math.max(0, Math.floor(crop.y * fullImg.naturalHeight));
      const sw = Math.max(
        1,
        Math.min(fullImg.naturalWidth - sx, Math.ceil(crop.width * fullImg.naturalWidth)),
      );
      const sh = Math.max(
        1,
        Math.min(fullImg.naturalHeight - sy, Math.ceil(crop.height * fullImg.naturalHeight)),
      );

      const cropCanvas = document.createElement('canvas');
      cropCanvas.width = sw;
      cropCanvas.height = sh;
      const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });
      if (!cropCtx) {
        return false;
      }
      cropCtx.drawImage(fullImg, sx, sy, sw, sh, 0, 0, sw, sh);

      const sampleW = Math.min(64, sw);
      const sampleH = Math.min(64, sh);
      this.captureCanvas.width = sampleW;
      this.captureCanvas.height = sampleH;
      this.captureCtx.clearRect(0, 0, sampleW, sampleH);
      this.captureCtx.drawImage(cropCanvas, 0, 0, sampleW, sampleH);
      const sampleRgba = this.captureCtx.getImageData(0, 0, sampleW, sampleH).data;
      if (isFrameVisuallyBlank(sampleRgba)) {
        return false;
      }

      const croppedUrl = cropCanvas.toDataURL('image/png');
      const croppedImg = await loadDataUrlImage(croppedUrl);
      if (this.disposed) {
        return false;
      }
      this.fallbackImage = croppedImg;
      this.fallbackCapturedOnce = false;
      this.lastCanvasSignature = null;
      this.colorTextureDirty = true;
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Called from `HTMLVideoElement.requestVideoFrameCallback` whenever Chromium decodes
   * a fresh video frame, avoiding 3x redundant 90Hz GPU `texSubImage2D(video)` stalls
   * on 24/30fps video while keeping playback 100% freeze-free.
   */
  public notifyVideoFramePresented(presentedFrames?: number): void {
    this.hasVideoFrameCallbackSignal = true;
    if (typeof presentedFrames === 'number' && Number.isFinite(presentedFrames)) {
      this.presentedVideoFrameSeq = presentedFrames;
    } else {
      this.presentedVideoFrameSeq++;
    }
  }

  /**
   * Captures a super-resolved image element for depth estimation ("SR first -> Depth").
   */
  public async captureImageElementForDepth(
    img: HTMLImageElement,
    maxDim: number,
  ): Promise<DepthCaptureResult> {
    return this.captureDrawableImage(img, maxDim);
  }

  /**
   * Returns a color texture only if its underlying image/video/canvas frame changed
   * since the last GPU upload, avoiding redundant `gl.texSubImage2D` work on static scenes
   * and preventing 90Hz video-decoder lock contention on 24/30fps streams.
   */
  public getColorTextureSourceIfChanged(): {
    source: TexImageSource;
    width: number;
    height: number;
  } | null {
    if (this.kind === 'video' && this.element instanceof HTMLVideoElement) {
      if (this.element.readyState >= 2 && this.element.videoWidth > 0) {
        const curTime = this.element.currentTime;
        const w = this.element.videoWidth;
        const h = this.element.videoHeight;
        const sameTarget =
          !this.colorTextureDirty &&
          this.lastUploadedColorSource === this.element &&
          this.lastUploadedColorWidth === w &&
          this.lastUploadedColorHeight === h;
        const isStopped = this.element.paused || this.element.ended;
        if (sameTarget && isStopped && this.lastUploadedVideoTime === curTime) {
          return null;
        }
        // Check synchronous decoder frame count (always ticks even when WebXR pauses 2D
        // requestVideoFrameCallback!) so live VR playback stays smooth with zero 22fps stalls.
        const decodedFrames =
          typeof this.element.getVideoPlaybackQuality === 'function'
            ? this.element.getVideoPlaybackQuality().totalVideoFrames
            : -1;
        const decodedAdvanced =
          decodedFrames > 0 &&
          this.lastUploadedDecodedFrames >= 0 &&
          decodedFrames !== this.lastUploadedDecodedFrames;
        if (
          sameTarget &&
          !isStopped &&
          !decodedAdvanced &&
          this.hasVideoFrameCallbackSignal &&
          this.presentedVideoFrameSeq === this.lastUploadedVideoFrameSeq &&
          this.lastUploadedVideoTime === curTime &&
          performance.now() - this.lastUploadedAtMs < 24
        ) {
          return null;
        }
        return { source: this.element, width: w, height: h };
      }
      if (this.fallbackImage?.complete && this.fallbackImage.naturalWidth > 0) {
        return this.checkStaticTextureChanged(
          this.fallbackImage,
          this.fallbackImage.naturalWidth,
          this.fallbackImage.naturalHeight,
        );
      }
      return null;
    }

    if (this.kind === 'canvas' && this.element instanceof HTMLCanvasElement) {
      if (this.fallbackImage?.complete && this.fallbackImage.naturalWidth > 0) {
        return this.checkStaticTextureChanged(
          this.fallbackImage,
          this.fallbackImage.naturalWidth,
          this.fallbackImage.naturalHeight,
        );
      }
      if (this.element.width === 0 || this.element.height === 0) {
        return null;
      }
      return {
        source: this.element,
        width: this.element.width,
        height: this.element.height,
      };
    }

    const img = this.fallbackImage ?? (this.element instanceof HTMLImageElement ? this.element : null);
    if (!img?.complete || img.naturalWidth === 0) {
      return null;
    }
    const lowerSrc = (img.currentSrc || img.src || '').toLowerCase();
    if (lowerSrc.includes('.gif') || lowerSrc.startsWith('data:image/gif')) {
      return { source: img, width: img.naturalWidth, height: img.naturalHeight };
    }
    return this.checkStaticTextureChanged(img, img.naturalWidth, img.naturalHeight);
  }

  public confirmColorTextureUploaded(source: TexImageSource, width: number, height: number): void {
    this.lastUploadedColorSource = source;
    this.lastUploadedColorWidth = width;
    this.lastUploadedColorHeight = height;
    this.lastUploadedVideoTime = source instanceof HTMLVideoElement ? source.currentTime : -1;
    this.lastUploadedDecodedFrames =
      source instanceof HTMLVideoElement && typeof source.getVideoPlaybackQuality === 'function'
        ? source.getVideoPlaybackQuality().totalVideoFrames
        : -1;
    this.lastUploadedVideoFrameSeq = this.presentedVideoFrameSeq;
    this.lastUploadedAtMs = performance.now();
    this.colorTextureDirty = false;
  }

  public invalidateColorTexture(): void {
    this.colorTextureDirty = true;
  }

  private checkStaticTextureChanged(
    source: TexImageSource,
    width: number,
    height: number,
  ): { source: TexImageSource; width: number; height: number } | null {
    if (
      !this.colorTextureDirty &&
      this.lastUploadedColorSource === source &&
      this.lastUploadedColorWidth === width &&
      this.lastUploadedColorHeight === height
    ) {
      return null;
    }
    return { source, width, height };
  }

  public getColorTextureSource(): {
    source: TexImageSource;
    width: number;
    height: number;
  } | null {
    if (this.kind === 'video' && this.element instanceof HTMLVideoElement) {
      if (this.element.readyState >= 2 && this.element.videoWidth > 0) {
        return {
          source: this.element,
          width: this.element.videoWidth,
          height: this.element.videoHeight,
        };
      }
      if (this.fallbackImage?.complete && this.fallbackImage.naturalWidth > 0) {
        return {
          source: this.fallbackImage,
          width: this.fallbackImage.naturalWidth,
          height: this.fallbackImage.naturalHeight,
        };
      }
      return null;
    }

    if (this.kind === 'canvas' && this.element instanceof HTMLCanvasElement) {
      if (this.fallbackImage?.complete && this.fallbackImage.naturalWidth > 0) {
        return {
          source: this.fallbackImage,
          width: this.fallbackImage.naturalWidth,
          height: this.fallbackImage.naturalHeight,
        };
      }
      if (this.element.width === 0 || this.element.height === 0) {
        return null;
      }
      return {
        source: this.element,
        width: this.element.width,
        height: this.element.height,
      };
    }

    const img = this.fallbackImage ?? (this.element instanceof HTMLImageElement ? this.element : null);
    if (!img?.complete || img.naturalWidth === 0) {
      return null;
    }
    return {
      source: img,
      width: img.naturalWidth,
      height: img.naturalHeight,
    };
  }

  /**
   * Captures a high-fidelity aspect-preserving frame for paused-video / still-image AI SR
   * (avoiding 14-px ViT depth distortion, timestamp dedupe skips, and lossy low-q JPEG
   * re-compression by encoding WebP q=0.95 with JPEG q=0.95 fallback).
   */
  public async captureForSr(maxDim: number): Promise<CapturedFrame | null> {
    if (this.disposed) {
      return null;
    }
    const tex = this.getColorTextureSource();
    if (!tex || tex.width <= 0 || tex.height <= 0) {
      return null;
    }
    const dims = computeSrInputDimensions(tex.width, tex.height, maxDim);
    try {
      let dataUrl: string;
      if (
        typeof OffscreenCanvas !== 'undefined' &&
        typeof OffscreenCanvas.prototype.convertToBlob === 'function'
      ) {
        const oc = new OffscreenCanvas(dims.width, dims.height);
        const octx = oc.getContext('2d');
        if (!octx) {
          return null;
        }
        octx.drawImage(tex.source as CanvasImageSource, 0, 0, dims.width, dims.height);
        let blob: Blob;
        try {
          blob = await oc.convertToBlob({ type: 'image/webp', quality: 0.95 });
        } catch {
          blob = await oc.convertToBlob({ type: 'image/jpeg', quality: 0.95 });
        }
        if (this.disposed) {
          return null;
        }
        const mime = blob.type || 'image/webp';
        const bytes = new Uint8Array(await blob.arrayBuffer());
        dataUrl = `data:${mime};base64,${uint8ToBase64(bytes)}`;
      } else {
        this.resizeCaptureCanvas(dims.width, dims.height);
        this.captureCtx.clearRect(0, 0, dims.width, dims.height);
        this.captureCtx.drawImage(tex.source as CanvasImageSource, 0, 0, dims.width, dims.height);
        dataUrl = this.captureCanvas.toDataURL('image/webp', 0.95);
        if (!dataUrl.startsWith('data:image/webp')) {
          dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.95);
        }
      }
      return { dataUrl, width: dims.width, height: dims.height };
    } catch {
      return null;
    }
  }

  public async captureForDepth(maxDim?: number): Promise<DepthCaptureResult> {
    if (this.disposed) {
      return { frame: null, tainted: false };
    }
    const capSpan = traceStart('AS:frame.captureForDepth', 'AutoSpatializer: Pipeline');
    try {
      if (this.kind === 'video' && this.element instanceof HTMLVideoElement) {
        return await this.captureVideoFrame(this.element, maxDim ?? 252);
      }

      if (this.kind === 'canvas' && this.element instanceof HTMLCanvasElement) {
        return await this.captureCanvasElement(this.element, maxDim ?? 252);
      }

      if (this.kind === 'img' && this.element instanceof HTMLImageElement) {
        return await this.captureHtmlImage(this.element, maxDim ?? IMAGE_DEPTH_MAX_DIM);
      }

      // `svg-image` or `css-bg`: backed by `fallbackImage`.
      const loaded =
        this.fallbackImage ?? (this.sourceUrl ? await this.ensureLoadedFallbackImage(this.sourceUrl) : null);
      if (!loaded) {
        return { frame: null, tainted: Boolean(this.sourceUrl) };
      }
      if (!loaded.complete) {
        await waitForImageLoad(loaded).catch(() => {});
      }
      if (this.disposed || !loaded.complete || loaded.naturalWidth === 0) {
        return { frame: null, tainted: true };
      }
      return await this.captureDrawableImage(loaded, maxDim ?? IMAGE_DEPTH_MAX_DIM);
    } finally {
      traceEnd(
        capSpan,
        capSpan
          ? [
              ['kind', this.kind],
              ['maxDim', maxDim ?? (this.isLive ? 252 : IMAGE_DEPTH_MAX_DIM)],
            ]
          : undefined,
      );
    }
  }

  private async captureVideoFrame(video: HTMLVideoElement, maxDim: number): Promise<DepthCaptureResult> {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (video.readyState < 2 || w === 0 || h === 0) {
      if (this.fallbackImage?.complete && this.fallbackImage.naturalWidth > 0) {
        if (this.fallbackCapturedOnce) {
          return { frame: null, tainted: false, unchanged: true };
        }
        const res = await this.captureDrawableImage(this.fallbackImage, maxDim);
        if (res.frame) {
          this.fallbackCapturedOnce = true;
        }
        return res;
      }
      return { frame: null, tainted: false };
    }

    const dims = computeModelDimensions(w, h, maxDim);
    if (
      !video.srcObject &&
      this.lastCapturedVideoTime === video.currentTime &&
      this.lastCapturedVideoWidth === dims.width
    ) {
      return { frame: null, tainted: false, unchanged: true };
    }
    try {
      const shouldCheckBlank = !this.videoProvenNonBlank || this.videoFramesCaptured < 2;
      const pixelCount = dims.width * dims.height;
      // Fast zero-JPEG raw RGB path for live video depth frames (<= 336x224): eliminates
      // JPEG compression ringing on hair/shoulder edges AND avoids async JPEG blob encode +
      // Offscreen createImageBitmap decode (~12-25ms lower end-to-end depth latency).
      if (pixelCount <= 336 * 224) {
        this.resizeCaptureCanvas(dims.width, dims.height);
        this.captureCtx.drawImage(video, 0, 0, dims.width, dims.height);
        const rgba = this.captureCtx.getImageData(0, 0, dims.width, dims.height).data;
        if (shouldCheckBlank) {
          if (!video.paused && video.currentTime > 0 && isFrameVisuallyBlank(rgba)) {
            this.videoProvenNonBlank = false;
            this.consecutiveBlankFrames++;
            if (this.consecutiveBlankFrames >= 2) {
              return { frame: null, tainted: true, blank: true };
            }
            return { frame: null, tainted: false };
          }
          if (video.currentTime > 0) {
            this.videoProvenNonBlank = true;
          }
        }
        const rgbNeeded = pixelCount * 3;
        if (!this.rawRgbScratch || this.rawRgbScratch.length !== rgbNeeded) {
          this.rawRgbScratch = new Uint8Array(rgbNeeded);
        }
        const rgb = extractRgbU8(rgba, dims.width, dims.height, this.rawRgbScratch);
        let sceneCutDetected = false;
        if (this.lastDepthRgbSnapshot && this.lastDepthRgbSnapshot.length === rgb.length) {
          const rgbStats = computeRgbSceneStats(rgb, this.lastDepthRgbSnapshot);
          sceneCutDetected =
            rgbStats.meanDiff >= TEMPORAL_SCENE_CUT_CONSTANTS.hardCutVisualDiffMin &&
            rgbStats.changedFrac >= TEMPORAL_SCENE_CUT_CONSTANTS.hardCutChangedFracMin;
        }
        if (!this.lastDepthRgbSnapshot || this.lastDepthRgbSnapshot.length !== rgb.length) {
          this.lastDepthRgbSnapshot = new Uint8Array(rgb.length);
        }
        this.lastDepthRgbSnapshot.set(rgb);
        const rawRgbBase64 = uint8ToBase64(rgb);
        // Only emit a JPEG dataUrl on frame 0 so optional Gemma auto-tuning still works.
        const dataUrl = this.videoFramesCaptured === 0 ? this.captureCanvas.toDataURL('image/jpeg', 0.9) : '';
        this.consecutiveBlankFrames = 0;
        this.videoFramesCaptured++;
        this.lastCapturedVideoTime = video.currentTime;
        this.lastCapturedVideoWidth = dims.width;
        return {
          frame: { dataUrl, rawRgbBase64, width: dims.width, height: dims.height },
          tainted: false,
          sceneCutDetected,
        };
      }

      // Larger fallback path: offload JPEG encoding off the 90Hz WebXR main thread
      // via OffscreenCanvas.convertToBlob.
      let dataUrl: string;
      if (
        !shouldCheckBlank &&
        typeof OffscreenCanvas !== 'undefined' &&
        typeof OffscreenCanvas.prototype.convertToBlob === 'function'
      ) {
        if (!this.offscreenCaptureCanvas || !this.offscreenCaptureCtx) {
          this.offscreenCaptureCanvas = new OffscreenCanvas(dims.width, dims.height);
          this.offscreenCaptureCtx = this.offscreenCaptureCanvas.getContext('2d');
        } else {
          if (this.offscreenCaptureCanvas.width !== dims.width) {
            this.offscreenCaptureCanvas.width = dims.width;
          }
          if (this.offscreenCaptureCanvas.height !== dims.height) {
            this.offscreenCaptureCanvas.height = dims.height;
          }
        }
        if (this.offscreenCaptureCtx) {
          this.offscreenCaptureCtx.drawImage(video, 0, 0, dims.width, dims.height);
          const blob = await this.offscreenCaptureCanvas.convertToBlob({
            type: 'image/jpeg',
            quality: 0.94,
          });
          if (this.disposed) {
            return { frame: null, tainted: false };
          }
          const buf = await blob.arrayBuffer();
          dataUrl = `data:image/jpeg;base64,${uint8ToBase64(new Uint8Array(buf))}`;
        } else {
          this.resizeCaptureCanvas(dims.width, dims.height);
          this.captureCtx.drawImage(video, 0, 0, dims.width, dims.height);
          dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.94);
        }
      } else {
        this.resizeCaptureCanvas(dims.width, dims.height);
        this.captureCtx.clearRect(0, 0, dims.width, dims.height);
        this.captureCtx.drawImage(video, 0, 0, dims.width, dims.height);
        if (shouldCheckBlank) {
          const rgba = this.captureCtx.getImageData(0, 0, dims.width, dims.height).data;
          if (!video.paused && video.currentTime > 0 && isFrameVisuallyBlank(rgba)) {
            this.videoProvenNonBlank = false;
            this.consecutiveBlankFrames++;
            if (this.consecutiveBlankFrames >= 2) {
              return { frame: null, tainted: true, blank: true };
            }
            return { frame: null, tainted: false };
          }
          if (video.currentTime > 0) {
            this.videoProvenNonBlank = true;
          }
        }
        dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.94);
      }
      this.consecutiveBlankFrames = 0;
      this.videoFramesCaptured++;
      this.lastCapturedVideoTime = video.currentTime;
      this.lastCapturedVideoWidth = dims.width;
      return {
        frame: { dataUrl, width: dims.width, height: dims.height },
        tainted: false,
      };
    } catch {
      return { frame: null, tainted: true };
    }
  }

  private async captureCanvasElement(canvas: HTMLCanvasElement, maxDim: number): Promise<DepthCaptureResult> {
    if (this.fallbackImage) {
      if (this.fallbackCapturedOnce) {
        return { frame: null, tainted: false, unchanged: true };
      }
      if (!this.fallbackImage.complete) {
        await waitForImageLoad(this.fallbackImage).catch(() => {});
      }
      if (!this.fallbackImage.complete || this.fallbackImage.naturalWidth === 0) {
        return { frame: null, tainted: true };
      }
      const res = await this.captureDrawableImage(this.fallbackImage, maxDim);
      if (res.frame) {
        this.fallbackCapturedOnce = true;
      }
      return res;
    }

    if (canvas.width === 0 || canvas.height === 0) {
      return { frame: null, tainted: false };
    }
    const dims = computeModelDimensions(canvas.width, canvas.height, maxDim);
    this.resizeCaptureCanvas(dims.width, dims.height);
    try {
      this.captureCtx.clearRect(0, 0, dims.width, dims.height);
      this.captureCtx.drawImage(canvas, 0, 0, dims.width, dims.height);
      const rgba = this.captureCtx.getImageData(0, 0, dims.width, dims.height).data;
      if (isFrameVisuallyBlank(rgba)) {
        return { frame: null, tainted: true, blank: true };
      }
      const sig = computeQuickFrameSignature(rgba);
      if (sig === this.lastCanvasSignature) {
        return { frame: null, tainted: false, unchanged: true };
      }
      this.lastCanvasSignature = sig;
      const dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.85);
      return {
        frame: { dataUrl, width: dims.width, height: dims.height },
        tainted: false,
      };
    } catch {
      return { frame: null, tainted: true };
    }
  }

  private async captureHtmlImage(imgEl: HTMLImageElement, maxDim: number): Promise<DepthCaptureResult> {
    if (this.fallbackImage) {
      if (!this.fallbackImage.complete) {
        await waitForImageLoad(this.fallbackImage).catch(() => {});
      }
      if (this.fallbackImage.complete && this.fallbackImage.naturalWidth > 0) {
        return this.captureDrawableImage(this.fallbackImage, maxDim);
      }
    }

    if (!imgEl.complete) {
      await waitForImageLoad(imgEl).catch(() => {});
    }

    if (imgEl.complete && imgEl.naturalWidth > 0) {
      const dims = computeModelDimensions(imgEl.naturalWidth, imgEl.naturalHeight, maxDim);
      this.resizeCaptureCanvas(dims.width, dims.height);
      try {
        this.captureCtx.clearRect(0, 0, dims.width, dims.height);
        this.captureCtx.drawImage(imgEl, 0, 0, dims.width, dims.height);
        const dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.9);
        return {
          frame: { dataUrl, width: dims.width, height: dims.height },
          tainted: false,
        };
      } catch {
        // Cross-origin tainted <img>: fall through to CORS/background proxy load below.
      }
    }

    const bestUrl =
      resolveBestImageUrl({
        currentSrc: imgEl.currentSrc,
        src: imgEl.getAttribute('src') ?? imgEl.src,
        srcset: imgEl.getAttribute('srcset') ?? undefined,
        dataSrc: imgEl.getAttribute('data-src') ?? undefined,
        dataOriginal: imgEl.getAttribute('data-original') ?? undefined,
        dataLazySrc: imgEl.getAttribute('data-lazy-src') ?? undefined,
        dataHiResSrc: imgEl.getAttribute('data-hi-res-src') ?? undefined,
        dataSrcset: imgEl.getAttribute('data-srcset') ?? undefined,
        dataUrl: imgEl.getAttribute('data-url') ?? undefined,
        baseUrl: document.baseURI,
      }) ?? this.sourceUrl;

    if (!bestUrl) {
      return { frame: null, tainted: true };
    }

    const proxied = await this.ensureLoadedFallbackImage(bestUrl);
    if (!proxied || this.disposed) {
      return { frame: null, tainted: true };
    }
    return this.captureDrawableImage(proxied, maxDim);
  }

  private async captureDrawableImage(img: HTMLImageElement, maxDim: number): Promise<DepthCaptureResult> {
    if (!img.complete) {
      await waitForImageLoad(img).catch(() => {});
    }
    if (this.disposed || !img.complete || img.naturalWidth === 0) {
      return { frame: null, tainted: true };
    }
    const dims = computeModelDimensions(img.naturalWidth, img.naturalHeight, maxDim);
    this.resizeCaptureCanvas(dims.width, dims.height);
    try {
      this.captureCtx.clearRect(0, 0, dims.width, dims.height);
      this.captureCtx.drawImage(img, 0, 0, dims.width, dims.height);
      const dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.9);
      return {
        frame: { dataUrl, width: dims.width, height: dims.height },
        tainted: false,
      };
    } catch {
      return { frame: null, tainted: true };
    }
  }

  private ensureLoadedFallbackImage(url: string): Promise<HTMLImageElement | null> {
    if (this.fallbackImage?.complete && this.fallbackImage.naturalWidth > 0) {
      return Promise.resolve(this.fallbackImage);
    }
    if (!this.imageLoadPromise) {
      this.imageLoadPromise = loadImageWithProxy(url)
        .then((img) => {
          if (this.disposed || !img) {
            return null;
          }
          this.fallbackImage = img;
          this.fallbackCapturedOnce = false;
          this.colorTextureDirty = true;
          return img;
        })
        .catch(() => null);
    }
    return this.imageLoadPromise;
  }

  public dispose(): void {
    this.disposed = true;
    this.fallbackImage = null;
    this.imageLoadPromise = null;
    this.lastUploadedColorSource = null;
    this.videoFramesCaptured = 0;
    this.videoProvenNonBlank = false;
  }
}

async function loadImageWithProxy(url: string): Promise<HTMLImageElement | null> {
  const lower = url.trim().toLowerCase();
  if (lower.startsWith('data:') || lower.startsWith('blob:')) {
    return loadDirectImage(url, false).catch(() => null);
  }
  try {
    return await loadDirectImage(url, true);
  } catch {
    // Fall back to background service worker fetch when site CDN lacks CORS headers.
  }
  try {
    const res = (await chrome.runtime.sendMessage({
      type: 'FETCH_IMAGE_DATA_URL',
      url,
    })) as { dataUrl?: string; error?: string };
    if (!res?.dataUrl) {
      return null;
    }
    return await loadDataUrlImage(res.dataUrl);
  } catch {
    return null;
  }
}

function loadDirectImage(url: string, anonymousCors: boolean): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (anonymousCors) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Image load error'));
    img.src = url;
  });
}

function waitForImageLoad(img: HTMLImageElement): Promise<void> {
  if (img.complete) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    img.addEventListener('load', () => resolve(), { once: true });
    img.addEventListener('error', () => reject(new Error('Image load error')), {
      once: true,
    });
  });
}

function loadDataUrlImage(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode fetched image'));
    img.src = dataUrl;
  });
}
