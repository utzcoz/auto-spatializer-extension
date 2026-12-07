// Minimal WebXR Device API declarations for TypeScript DOM builds without
// requiring external global polyfills.

interface XRSystem {
  isSessionSupported(mode: 'immersive-vr' | 'immersive-ar' | 'inline'): Promise<boolean>;
  requestSession(
    mode: 'immersive-vr' | 'immersive-ar' | 'inline',
    options?: {
      requiredFeatures?: string[];
      optionalFeatures?: string[];
    },
  ): Promise<XRSession>;
}

interface XRRigidTransform {
  readonly position: DOMPointReadOnly;
  readonly orientation: DOMPointReadOnly;
  readonly matrix: Float32Array;
  readonly inverse: XRRigidTransform;
}

interface XRView {
  readonly eye: 'none' | 'left' | 'right';
  readonly projectionMatrix: Float32Array;
  readonly transform: XRRigidTransform;
  readonly recommendedViewportScale?: number;
  requestViewportScale?(scale: number | null): void;
}

interface XRViewport {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

interface XRWebGLLayerInit {
  antialias?: boolean;
  depth?: boolean;
  stencil?: boolean;
  alpha?: boolean;
  ignoreDepthValues?: boolean;
  framebufferScaleFactor?: number;
}

declare class XRWebGLLayer {
  constructor(session: XRSession, context: WebGL2RenderingContext, layerInit?: XRWebGLLayerInit);
  readonly framebuffer: WebGLFramebuffer | null;
  readonly framebufferWidth?: number;
  readonly framebufferHeight?: number;
  getViewport(view: XRView): XRViewport | undefined;
  static getNativeFramebufferScaleFactor?(session: XRSession): number;
}

interface XRReferenceSpace extends EventTarget {}
interface XRSpace extends EventTarget {}

interface XRInputSource {
  readonly targetRaySpace: XRSpace;
  readonly gripSpace?: XRSpace | null;
  readonly targetRayMode?: 'gaze' | 'tracked-pointer' | 'screen' | 'transient-pointer';
  readonly handedness?: 'none' | 'left' | 'right';
  readonly gamepad?: Gamepad | null;
}

interface XRPose {
  readonly transform: XRRigidTransform;
  readonly emulatedPosition?: boolean;
}

interface XRViewerPose extends XRPose {
  readonly views: readonly XRView[];
}

interface XRFrame {
  readonly session: XRSession;
  getViewerPose(referenceSpace: XRReferenceSpace): XRViewerPose | null;
  getPose(space: XRSpace, baseSpace: XRSpace): XRPose | null;
}

interface XRInputSourceEvent extends Event {
  readonly frame: XRFrame;
  readonly inputSource: XRInputSource;
}

interface XRSession extends EventTarget {
  readonly renderState: { readonly baseLayer?: XRWebGLLayer };
  readonly supportedFrameRates?: Float32Array;
  readonly visibilityState?: 'visible' | 'visible-blurred' | 'hidden';
  readonly inputSources?: Iterable<XRInputSource>;
  updateRenderState(state: { baseLayer?: XRWebGLLayer }): Promise<void>;
  updateTargetFrameRate?(rate: number): Promise<void>;
  requestReferenceSpace(
    type: 'viewer' | 'local' | 'local-floor' | 'bounded-floor' | 'unbounded',
  ): Promise<XRReferenceSpace>;
  requestAnimationFrame(callback: (time: number, frame: XRFrame) => void): number;
  end(): Promise<void>;
  addEventListener(
    type: 'select' | 'selectstart' | 'selectend' | 'squeeze' | 'squeezestart' | 'squeezeend',
    listener: (event: XRInputSourceEvent) => void,
  ): void;
  addEventListener(type: 'end' | 'visibilitychange' | 'inputsourceschange', listener: () => void): void;
  addEventListener(type: string, listener: EventListenerOrEventListenerObject): void;
}

interface Navigator {
  readonly xr?: XRSystem;
}

interface WebGLContextAttributes {
  xrCompatible?: boolean;
}

interface WebGL2RenderingContext {
  makeXRCompatible(): Promise<void>;
}
