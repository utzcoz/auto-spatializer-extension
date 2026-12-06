import {
  forwardDirectionFromQuat,
  type QuatLike,
  upDirectionFromQuat,
  type Vec3Like,
  type VrAnchor,
} from '../shared/vr_comfort';

export interface XrAudioPose {
  listenerPos: Vec3Like;
  listenerForward: Vec3Like;
  listenerUp: Vec3Like;
  screenWorldPos: Vec3Like;
  screenForward: Vec3Like;
}

interface SpatialAudioGraph {
  ctx: AudioContext;
  source: MediaElementAudioSourceNode;
  panner: PannerNode;
  gain: GainNode;
  spatialConnected: boolean;
}

const audioGraphs = new WeakMap<HTMLVideoElement, SpatialAudioGraph>();

/**
 * Computes world-space listener pose and virtual screen sound-source coordinates
 * from a WebXR viewer transform and the gravity-aligned cinema anchor.
 */
export function computeXrAudioPose(
  listenerPos: Vec3Like,
  listenerQuat: QuatLike,
  anchor: VrAnchor,
  screenDistance: number,
): XrAudioPose {
  const sinY = Math.sin(anchor.yaw);
  const cosY = Math.cos(anchor.yaw);
  const dist = Math.max(0.5, screenDistance);
  return {
    listenerPos: { x: listenerPos.x, y: listenerPos.y, z: listenerPos.z },
    listenerForward: forwardDirectionFromQuat(listenerQuat),
    listenerUp: upDirectionFromQuat(listenerQuat),
    screenWorldPos: {
      x: anchor.x - sinY * dist,
      y: anchor.y - 0.04,
      z: anchor.z - cosY * dist,
    },
    screenForward: {
      x: sinY,
      y: 0,
      z: cosY,
    },
  };
}

/**
 * Verifies whether routing a `<video>` element through Web Audio's
 * `createMediaElementSource` is safe from CORS zero-silencing.
 * Allows MSE `blob:` streams (YouTube, Bilibili, Twitch), `data:`, `srcObject`,
 * CORS-enabled elements, and same-origin media.
 */
export function canSafelySpatializeVideoAudio(
  video: HTMLVideoElement,
  pageOrigin?: string,
): boolean {
  if (video.srcObject) {
    return true;
  }
  const cors = (video.crossOrigin || '').toLowerCase();
  if (cors === 'anonymous' || cors === 'use-credentials') {
    return true;
  }
  const rawSrc = (video.currentSrc || video.src || '').trim();
  if (!rawSrc) {
    return false;
  }
  if (rawSrc.startsWith('blob:') || rawSrc.startsWith('data:')) {
    return true;
  }
  try {
    const origin =
      pageOrigin ??
      (typeof window !== 'undefined' && window.location ? window.location.origin : '');
    if (!origin || origin === 'null') {
      return false;
    }
    const resolved = new URL(rawSrc, origin);
    return resolved.origin === origin;
  } catch {
    return false;
  }
}

function setAudioParamSmooth(param: AudioParam | undefined, value: number, now: number): void {
  if (!param || !Number.isFinite(value)) {
    return;
  }
  if (typeof param.setTargetAtTime === 'function') {
    param.setTargetAtTime(value, now, 0.015);
  } else {
    param.value = value;
  }
}

/**
 * Converts HTMLVideoElement playback into real-time HRTF 3D spatial audio
 * anchored to the virtual 3D cinema screen and dynamically driven by HMD pose.
 */
export class SpatialAudioManager {
  private activeVideo: HTMLVideoElement | null = null;
  private activeGraph: SpatialAudioGraph | null = null;
  private lastPose: XrAudioPose | null = null;
  private disposed = false;

  public get isActive(): boolean {
    return Boolean(this.activeGraph?.spatialConnected);
  }

  public attach(video: HTMLVideoElement | null): boolean {
    if (this.disposed) {
      return false;
    }
    if (video === this.activeVideo && this.activeGraph?.spatialConnected) {
      this.resumeContextIfNeeded();
      return true;
    }
    this.detach();
    if (!video || !canSafelySpatializeVideoAudio(video)) {
      return false;
    }

    const AudioCtxCtor =
      typeof window !== 'undefined'
        ? (window.AudioContext ??
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext)
        : undefined;
    if (!AudioCtxCtor) {
      return false;
    }

    try {
      let graph = audioGraphs.get(video);
      if (!graph) {
        const ctx = new AudioCtxCtor();
        const source = ctx.createMediaElementSource(video);
        const panner = ctx.createPanner();
        panner.panningModel = 'HRTF';
        panner.distanceModel = 'inverse';
        panner.refDistance = 1.4;
        panner.maxDistance = 14;
        panner.rolloffFactor = 0.65;
        panner.coneInnerAngle = 110;
        panner.coneOuterAngle = 220;
        panner.coneOuterGain = 0.58;
        const gain = ctx.createGain();
        gain.gain.value = 1.0;
        graph = { ctx, source, panner, gain, spatialConnected: false };
        audioGraphs.set(video, graph);
      }

      try {
        graph.source.disconnect();
      } catch {
        // Ignore if not previously connected.
      }
      try {
        graph.panner.disconnect();
        graph.gain.disconnect();
      } catch {
        // Ignore if not previously connected.
      }

      graph.source.connect(graph.panner);
      graph.panner.connect(graph.gain);
      graph.gain.connect(graph.ctx.destination);
      graph.spatialConnected = true;

      this.activeVideo = video;
      this.activeGraph = graph;
      this.resumeContextIfNeeded();
      if (this.lastPose) {
        this.applyPose(graph, this.lastPose);
      }
      return true;
    } catch {
      return false;
    }
  }

  public updatePose(pose: XrAudioPose): void {
    this.lastPose = pose;
    if (!this.activeGraph?.spatialConnected || this.disposed) {
      return;
    }
    this.resumeContextIfNeeded();
    this.applyPose(this.activeGraph, pose);
  }

  private resumeContextIfNeeded(): void {
    const ctx = this.activeGraph?.ctx;
    if (ctx && ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      void ctx.resume().catch(() => {});
    }
  }

  private applyPose(graph: SpatialAudioGraph, pose: XrAudioPose): void {
    const { ctx, panner } = graph;
    const now = ctx.currentTime;
    const listener = ctx.listener as AudioListener & {
      setPosition?: (x: number, y: number, z: number) => void;
      setOrientation?: (
        fx: number,
        fy: number,
        fz: number,
        ux: number,
        uy: number,
        uz: number,
      ) => void;
    };

    if (listener.positionX) {
      setAudioParamSmooth(listener.positionX, pose.listenerPos.x, now);
      setAudioParamSmooth(listener.positionY, pose.listenerPos.y, now);
      setAudioParamSmooth(listener.positionZ, pose.listenerPos.z, now);
    } else if (typeof listener.setPosition === 'function') {
      listener.setPosition(pose.listenerPos.x, pose.listenerPos.y, pose.listenerPos.z);
    }

    if (listener.forwardX) {
      setAudioParamSmooth(listener.forwardX, pose.listenerForward.x, now);
      setAudioParamSmooth(listener.forwardY, pose.listenerForward.y, now);
      setAudioParamSmooth(listener.forwardZ, pose.listenerForward.z, now);
      setAudioParamSmooth(listener.upX, pose.listenerUp.x, now);
      setAudioParamSmooth(listener.upY, pose.listenerUp.y, now);
      setAudioParamSmooth(listener.upZ, pose.listenerUp.z, now);
    } else if (typeof listener.setOrientation === 'function') {
      listener.setOrientation(
        pose.listenerForward.x,
        pose.listenerForward.y,
        pose.listenerForward.z,
        pose.listenerUp.x,
        pose.listenerUp.y,
        pose.listenerUp.z,
      );
    }

    const legacyPanner = panner as PannerNode & {
      setPosition?: (x: number, y: number, z: number) => void;
      setOrientation?: (x: number, y: number, z: number) => void;
    };
    if (panner.positionX) {
      setAudioParamSmooth(panner.positionX, pose.screenWorldPos.x, now);
      setAudioParamSmooth(panner.positionY, pose.screenWorldPos.y, now);
      setAudioParamSmooth(panner.positionZ, pose.screenWorldPos.z, now);
    } else if (typeof legacyPanner.setPosition === 'function') {
      legacyPanner.setPosition(pose.screenWorldPos.x, pose.screenWorldPos.y, pose.screenWorldPos.z);
    }

    if (panner.orientationX) {
      setAudioParamSmooth(panner.orientationX, pose.screenForward.x, now);
      setAudioParamSmooth(panner.orientationY, pose.screenForward.y, now);
      setAudioParamSmooth(panner.orientationZ, pose.screenForward.z, now);
    } else if (typeof legacyPanner.setOrientation === 'function') {
      legacyPanner.setOrientation(pose.screenForward.x, pose.screenForward.y, pose.screenForward.z);
    }
  }

  public detach(): void {
    const graph = this.activeGraph;
    this.activeVideo = null;
    this.activeGraph = null;
    if (!graph) {
      return;
    }
    try {
      graph.source.disconnect();
      graph.panner.disconnect();
      graph.gain.disconnect();
      // Restore direct stereo pass-through so normal page playback stays unaffected.
      graph.source.connect(graph.ctx.destination);
    } catch {
      // Ignore disconnect errors during tab teardown.
    }
    graph.spatialConnected = false;
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.detach();
  }
}
