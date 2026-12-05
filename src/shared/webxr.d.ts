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
  constructor(
    session: XRSession,
    context: WebGL2RenderingContext,
    layerInit?: XRWebGLLayerInit,
  );
  readonly framebuffer: WebGLFramebuffer | null;
  getViewport(view: XRView): XRViewport | undefined;
  static getNativeFramebufferScaleFactor?(session: XRSession): number;
}

interface XRReferenceSpace extends EventTarget {}
interface XRSpace extends EventTarget {}

interface XRInputSource {
  readonly targetRaySpace: XRSpace;
  readonly targetRayMode?: 'gaze' | 'tracked-pointer' | 'screen' | 'transient-pointer';
}

interface XRPose {
  readonly transform: XRRigidTransform;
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
  updateRenderState(state: { baseLayer?: XRWebGLLayer }): Promise<void>;
  requestReferenceSpace(
    type: 'viewer' | 'local' | 'local-floor' | 'bounded-floor' | 'unbounded',
  ): Promise<XRReferenceSpace>;
  requestAnimationFrame(
    callback: (time: number, frame: XRFrame) => void,
  ): number;
  end(): Promise<void>;
  addEventListener(
    type: 'select',
    listener: (event: XRInputSourceEvent) => void,
  ): void;
  addEventListener(type: 'end', listener: () => void): void;
  addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject,
  ): void;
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
