import { afterEach, describe, expect, it } from 'vitest';
import {
  canSafelySpatializeVideoAudio,
  computeXrAudioPose,
  SpatialAudioManager,
} from '../src/content/spatial_audio';

describe('spatial_audio', () => {
  const originalAudioCtx = (globalThis as Record<string, unknown>).window;

  afterEach(() => {
    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      writable: true,
      value: originalAudioCtx,
    });
  });

  it('computes world-space HMD listener orientation and anchored virtual screen position', () => {
    const halfPi4 = Math.sin(Math.PI / 4);
    // Anchor yaw +90 deg (looking left along -X), screen 3.0m ahead -> screen at (-3, 1.56, 0)
    const pose = computeXrAudioPose(
      { x: 0, y: 1.6, z: 0 },
      { x: 0, y: halfPi4, z: 0, w: halfPi4 },
      { x: 0, y: 1.6, z: 0, yaw: Math.PI / 2 },
      3.0,
    );
    expect(pose.listenerForward.x).toBeCloseTo(-1, 3);
    expect(pose.listenerForward.z).toBeCloseTo(0, 3);
    expect(pose.listenerUp.y).toBeCloseTo(1, 3);
    expect(pose.screenWorldPos.x).toBeCloseTo(-3.0, 3);
    expect(pose.screenWorldPos.y).toBeCloseTo(1.56, 3);
    expect(pose.screenWorldPos.z).toBeCloseTo(0, 3);
    expect(pose.screenForward.x).toBeCloseTo(1, 3);
  });

  it('gates CORS-unsafe cross-origin videos while allowing blob, same-origin, and CORS videos', () => {
    const makeVideo = (overrides: Record<string, unknown>) =>
      ({
        srcObject: null,
        crossOrigin: null,
        currentSrc: '',
        src: '',
        ...overrides,
      }) as unknown as HTMLVideoElement;

    expect(
      canSafelySpatializeVideoAudio(
        makeVideo({ currentSrc: 'blob:https://www.youtube.com/abc-123' }),
        'https://www.youtube.com',
      ),
    ).toBe(true);
    expect(
      canSafelySpatializeVideoAudio(
        makeVideo({ currentSrc: 'https://example.com/media/v.mp4' }),
        'https://example.com',
      ),
    ).toBe(true);
    expect(
      canSafelySpatializeVideoAudio(
        makeVideo({
          currentSrc: 'https://cdn.other.com/v.mp4',
          crossOrigin: 'anonymous',
        }),
        'https://example.com',
      ),
    ).toBe(true);
    expect(
      canSafelySpatializeVideoAudio(
        makeVideo({ currentSrc: 'https://cdn.other.com/v.mp4' }),
        'https://example.com',
      ),
    ).toBe(false);
  });

  it('routes audio through HRTF panner, tracks HMD pose updates, and restores direct stereo on detach', () => {
    const makeParam = () => ({
      value: 0,
      lastTarget: null as number | null,
      setTargetAtTime(v: number) {
        this.value = v;
        this.lastTarget = v;
      },
    });
    const connections: Array<{ from: string; to: string }> = [];
    const pannerNode = {
      panningModel: 'equalpower',
      distanceModel: 'inverse',
      refDistance: 1,
      maxDistance: 10000,
      rolloffFactor: 1,
      coneInnerAngle: 360,
      coneOuterAngle: 360,
      coneOuterGain: 0,
      positionX: makeParam(),
      positionY: makeParam(),
      positionZ: makeParam(),
      orientationX: makeParam(),
      orientationY: makeParam(),
      orientationZ: makeParam(),
      connect(dest: { id?: string }) {
        connections.push({ from: 'panner', to: dest.id ?? 'unknown' });
      },
      disconnect() {},
    };
    const gainNode = {
      id: 'gain',
      gain: { value: 1 },
      connect(dest: { id?: string }) {
        connections.push({ from: 'gain', to: dest.id ?? 'unknown' });
      },
      disconnect() {},
    };
    const sourceNode = {
      connect(dest: { id?: string }) {
        connections.push({
          from: 'source',
          to: dest === pannerNode ? 'panner' : (dest.id ?? 'unknown'),
        });
      },
      disconnect() {},
    };
    const listener = {
      positionX: makeParam(),
      positionY: makeParam(),
      positionZ: makeParam(),
      forwardX: makeParam(),
      forwardY: makeParam(),
      forwardZ: makeParam(),
      upX: makeParam(),
      upY: makeParam(),
      upZ: makeParam(),
    };
    let createSourceCalls = 0;

    class MockAudioContext {
      public currentTime = 0.5;
      public state: AudioContextState = 'running';
      public destination = { id: 'destination' };
      public listener = listener;
      createMediaElementSource() {
        createSourceCalls++;
        return sourceNode;
      }
      createPanner() {
        return pannerNode;
      }
      createGain() {
        return gainNode;
      }
      async resume() {
        this.state = 'running';
      }
    }

    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      writable: true,
      value: {
        location: { origin: 'https://example.com' },
        AudioContext: MockAudioContext,
      },
    });

    const video = {
      srcObject: null,
      crossOrigin: null,
      currentSrc: 'blob:https://example.com/stream-1',
      src: '',
    } as unknown as HTMLVideoElement;

    const mgr = new SpatialAudioManager();
    expect(mgr.attach(video)).toBe(true);
    expect(mgr.isActive).toBe(true);
    expect(pannerNode.panningModel).toBe('HRTF');

    const pose = computeXrAudioPose(
      { x: 0.2, y: 1.65, z: -0.1 },
      { x: 0, y: 0, z: 0, w: 1 },
      { x: 0, y: 1.65, z: 0, yaw: 0 },
      2.8,
    );
    mgr.updatePose(pose);
    expect(listener.positionX.lastTarget).toBeCloseTo(0.2, 4);
    expect(listener.forwardZ.lastTarget).toBeCloseTo(-1, 4);
    expect(pannerNode.positionZ.lastTarget).toBeCloseTo(-2.8, 4);

    // Detaching restores direct source -> destination stereo pass-through
    mgr.detach();
    expect(mgr.isActive).toBe(false);
    expect(connections.at(-1)).toEqual({ from: 'source', to: 'destination' });

    // Re-attaching the same video reuses the cached MediaElementAudioSourceNode
    expect(mgr.attach(video)).toBe(true);
    expect(createSourceCalls).toBe(1);
    mgr.dispose();
  });
});
