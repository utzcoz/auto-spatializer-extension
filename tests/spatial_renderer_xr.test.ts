import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { computeRgbSceneStats, TEMPORAL_SCENE_CUT_CONSTANTS } from '../src/shared/depth_preprocess';
import {
  computeAdaptiveVideoTransitionMs,
  computeContinuousTransitionStart16,
  computeGpuSrTargetDimensions,
  computePanelCanvasSize,
  computePerceptualLocalDepthBoost,
  computeTwoLayerStretchAlpha,
  fitButtonLayout,
  OPTICAL_FLOW_CONSTANTS,
  SpatialRenderer,
  XR_HUD_AUTO_HIDE_MS,
  XR_STICK_SEEK_CONSTANTS,
  type XrVideoAction,
} from '../src/shared/spatial_renderer';
import { buildXrControlPanels } from '../src/shared/vr_comfort';

interface DrawCallRecord {
  kind: 'elements' | 'arrays';
  program: string;
  viewport: [number, number, number, number];
  scissor: [number, number, number, number];
  scissorTest: boolean;
  blend: boolean;
  colorMask: [boolean, boolean, boolean, boolean];
  depthMask: boolean;
  texUnit0: number | null;
  texUnit1: number | null;
  texUnit2: number | null;
  uniformSamplers: Record<string, number>;
  eyeProjMatrixFirstElem: number | null;
}

class MockWebGL2 {
  public readonly VERTEX_SHADER = 0x8b31;
  public readonly FRAGMENT_SHADER = 0x8b30;
  public readonly COMPILE_STATUS = 0x8b81;
  public readonly LINK_STATUS = 0x8b82;
  public readonly TEXTURE_2D = 0x0de1;
  public readonly TEXTURE_MIN_FILTER = 0x2801;
  public readonly TEXTURE_MAG_FILTER = 0x2800;
  public readonly LINEAR = 0x2601;
  public readonly LINEAR_MIPMAP_LINEAR = 0x2703;
  public readonly TEXTURE_WRAP_S = 0x2802;
  public readonly TEXTURE_WRAP_T = 0x2803;
  public readonly CLAMP_TO_EDGE = 0x812f;
  public readonly REPEAT = 0x2901;
  public readonly UNPACK_ALIGNMENT = 0x0cf5;
  public readonly RGBA = 0x1908;
  public readonly RGBA16F = 0x881a;
  public readonly HALF_FLOAT = 0x140b;
  public readonly R8 = 0x8229;
  public readonly R16F = 0x822d;
  public readonly RED = 0x1903;
  public readonly UNSIGNED_BYTE = 0x1401;
  public readonly NO_ERROR = 0;
  public enableHalfFloatExt = false;
  public readonly ARRAY_BUFFER = 0x8892;
  public readonly ELEMENT_ARRAY_BUFFER = 0x8893;
  public readonly STATIC_DRAW = 0x88e4;
  public readonly DYNAMIC_DRAW = 0x88e8;
  public readonly FLOAT = 0x1406;
  public readonly UNSIGNED_SHORT = 0x1403;
  public readonly TRIANGLES = 0x0004;
  public readonly TRIANGLE_STRIP = 0x0005;
  public readonly LINES = 0x0001;
  public readonly TEXTURE0 = 0x84c0;
  public readonly TEXTURE1 = 0x84c1;
  public readonly TEXTURE2 = 0x84c2;
  public readonly TEXTURE3 = 0x84c3;
  public readonly FRAMEBUFFER = 0x8d40;
  public readonly COLOR_ATTACHMENT0 = 0x8ce0;
  public readonly FRAMEBUFFER_COMPLETE = 0x8cd5;
  public readonly SCISSOR_TEST = 0x0c11;
  public readonly BLEND = 0x0be2;
  public readonly DEPTH_TEST = 0x0b71;
  public readonly CULL_FACE = 0x0b44;
  public readonly POLYGON_OFFSET_FILL = 0x8037;
  public readonly BACK = 0x0405;
  public readonly SRC_ALPHA = 0x0302;
  public readonly ONE_MINUS_SRC_ALPHA = 0x0303;
  public readonly COLOR_BUFFER_BIT = 0x4000;
  public readonly DEPTH_BUFFER_BIT = 0x0100;
  public readonly MAX_RENDERBUFFER_SIZE = 0x84e8;

  private nextTextureId = 1;
  private nextProgramId = 0;
  private readonly programNames = [
    'screen',
    'panel',
    'ray',
    'env',
    'jbu',
    'inpaint',
    'envAmb',
    'flowDownsample',
    'flow',
    'easu',
    'bezel',
  ];

  public activeUnit = 0;
  public boundTextures = new Map<number, number | null>([
    [0, null],
    [1, null],
    [2, null],
  ]);
  public currentProgram = 'none';
  public currentViewport: [number, number, number, number] = [0, 0, 0, 0];
  public currentScissor: [number, number, number, number] = [0, 0, 0, 0];
  public scissorTestEnabled = false;
  public blendEnabled = false;
  public cullFaceEnabled = false;
  public currentColorMask: [boolean, boolean, boolean, boolean] = [true, true, true, true];
  public currentDepthMask = true;
  public projFirstElemByProgram = new Map<string, number>();
  public samplersByProgram = new Map<string, Record<string, number>>();
  public floatsByProgram = new Map<string, Record<string, number>>();
  public clearEvents: Array<{ scissorTest: boolean; blend: boolean }> = [];
  public drawCalls: DrawCallRecord[] = [];
  public textureUploads: Array<{ unit: number; texId: number | null; kind: string }> = [];
  public textureInternalFormats = new Map<number, number>();
  public generateMipmapCalls = 0;

  createShader(): object {
    return {};
  }
  shaderSource(): void {}
  compileShader(): void {}
  getShaderParameter(): boolean {
    return true;
  }
  getShaderInfoLog(): string {
    return '';
  }
  deleteShader(): void {}

  createProgram(): { name: string } {
    const name = this.programNames[this.nextProgramId] ?? `prog_${this.nextProgramId}`;
    this.nextProgramId++;
    this.samplersByProgram.set(name, {});
    this.floatsByProgram.set(name, {});
    return { name };
  }
  attachShader(): void {}
  linkProgram(): void {}
  getProgramParameter(): boolean {
    return true;
  }
  getProgramInfoLog(): string {
    return '';
  }
  deleteProgram(): void {}

  getUniformLocation(prog: { name: string }, uniform: string): { prog: string; uniform: string } {
    return { prog: prog.name, uniform };
  }

  createVertexArray(): object {
    return {};
  }
  bindVertexArray(): void {}
  deleteVertexArray(): void {}
  createBuffer(): object {
    return {};
  }
  bindBuffer(): void {}
  bufferData(): void {}
  bufferSubData(): void {}
  deleteBuffer(): void {}
  enableVertexAttribArray(): void {}
  vertexAttribPointer(): void {}

  createTexture(): number {
    return this.nextTextureId++;
  }
  activeTexture(unit: number): void {
    this.activeUnit = unit - this.TEXTURE0;
  }
  bindTexture(_target: number, tex: number | null): void {
    this.boundTextures.set(this.activeUnit, tex);
  }
  deleteTexture(): void {}
  texParameteri(): void {}
  pixelStorei(): void {}
  getExtension(name?: string): object | null {
    if (
      this.enableHalfFloatExt &&
      (name === 'EXT_color_buffer_float' || name === 'EXT_color_buffer_half_float')
    ) {
      return {};
    }
    return null;
  }
  getError(): number {
    return this.NO_ERROR;
  }
  getParameter(pname: number): number {
    if (pname === this.MAX_RENDERBUFFER_SIZE) {
      return 8192;
    }
    return 1;
  }
  texParameterf(): void {}
  generateMipmap(): void {
    this.generateMipmapCalls++;
  }
  texImage2D(_target?: number, _level?: number, internalFormat?: number): void {
    this.textureUploads.push({
      unit: this.activeUnit,
      texId: this.boundTextures.get(this.activeUnit) ?? null,
      kind: 'texImage2D',
    });
    if (typeof internalFormat === 'number') {
      this.textureInternalFormats.set(this.activeUnit, internalFormat);
    }
  }
  texSubImage2D(): void {
    this.textureUploads.push({
      unit: this.activeUnit,
      texId: this.boundTextures.get(this.activeUnit) ?? null,
      kind: 'texSubImage2D',
    });
  }

  useProgram(prog: { name: string } | null): void {
    this.currentProgram = prog?.name ?? 'none';
  }
  uniform1i(loc: { prog: string; uniform: string } | null, value: number): void {
    if (!loc) return;
    const map = this.samplersByProgram.get(loc.prog) ?? {};
    map[loc.uniform] = value;
    this.samplersByProgram.set(loc.prog, map);
  }
  uniform1f(loc: { prog: string; uniform: string } | null, value: number): void {
    if (!loc) return;
    const map = this.floatsByProgram.get(loc.prog) ?? {};
    map[loc.uniform] = value;
    this.floatsByProgram.set(loc.prog, map);
  }
  uniform2f(): void {}
  uniform3f(): void {}
  uniform4f(): void {}
  uniformMatrix3fv(): void {}
  uniformMatrix4fv(
    loc: { prog: string; uniform: string } | null,
    _transpose: boolean,
    mat: Float32Array,
  ): void {
    if (loc && loc.uniform === 'uProj') {
      this.projFirstElemByProgram.set(loc.prog, mat[0] ?? 0);
    }
  }

  createFramebuffer(): object {
    return {};
  }
  deleteFramebuffer(): void {}
  framebufferTexture2D(): void {}
  checkFramebufferStatus(): number {
    return this.FRAMEBUFFER_COMPLETE;
  }
  bindFramebuffer(): void {}
  polygonOffset(): void {}
  viewport(x: number, y: number, w: number, h: number): void {
    this.currentViewport = [x, y, w, h];
  }
  scissor(x: number, y: number, w: number, h: number): void {
    this.currentScissor = [x, y, w, h];
  }
  enable(cap: number): void {
    if (cap === this.SCISSOR_TEST) this.scissorTestEnabled = true;
    if (cap === this.BLEND) this.blendEnabled = true;
    if (cap === this.CULL_FACE) this.cullFaceEnabled = true;
  }
  disable(cap: number): void {
    if (cap === this.SCISSOR_TEST) this.scissorTestEnabled = false;
    if (cap === this.BLEND) this.blendEnabled = false;
    if (cap === this.CULL_FACE) this.cullFaceEnabled = false;
  }
  cullFace(): void {}
  blendFunc(): void {}
  colorMask(r: boolean, g: boolean, b: boolean, a: boolean): void {
    this.currentColorMask = [r, g, b, a];
  }
  depthMask(flag: boolean): void {
    this.currentDepthMask = flag;
  }
  clearColor(): void {}
  clear(): void {
    this.clearEvents.push({
      scissorTest: this.scissorTestEnabled,
      blend: this.blendEnabled,
    });
  }

  private recordDraw(kind: 'elements' | 'arrays'): void {
    this.drawCalls.push({
      kind,
      program: this.currentProgram,
      viewport: [...this.currentViewport],
      scissor: [...this.currentScissor],
      scissorTest: this.scissorTestEnabled,
      blend: this.blendEnabled,
      colorMask: [...this.currentColorMask],
      depthMask: this.currentDepthMask,
      texUnit0: this.boundTextures.get(0) ?? null,
      texUnit1: this.boundTextures.get(1) ?? null,
      texUnit2: this.boundTextures.get(2) ?? null,
      uniformSamplers: { ...(this.samplersByProgram.get(this.currentProgram) ?? {}) },
      eyeProjMatrixFirstElem: this.projFirstElemByProgram.get(this.currentProgram) ?? null,
    });
  }

  drawElements(): void {
    this.recordDraw('elements');
  }
  drawArrays(): void {
    this.recordDraw('arrays');
  }

  makeXRCompatible(): Promise<void> {
    return Promise.resolve();
  }
  isContextLost(): boolean {
    return false;
  }
}

describe('SpatialRenderer stereo WebXR rendering', () => {
  const originalGlobals = new Map<string, PropertyDescriptor | undefined>();

  function setGlobal(name: string, value: unknown): void {
    if (!originalGlobals.has(name)) {
      originalGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    }
    Object.defineProperty(globalThis, name, {
      configurable: true,
      writable: true,
      value,
    });
  }

  beforeEach(() => {
    setGlobal('window', {
      devicePixelRatio: 1,
      addEventListener: () => {},
      removeEventListener: () => {},
    });
    setGlobal('document', {
      createElement: () => ({
        width: 0,
        height: 0,
        getContext: () => ({
          fillStyle: '',
          strokeStyle: '',
          lineWidth: 1,
          lineCap: 'round',
          lineJoin: 'round',
          font: '',
          textAlign: 'center',
          textBaseline: 'middle',
          save: () => {},
          restore: () => {},
          beginPath: () => {},
          moveTo: () => {},
          lineTo: () => {},
          closePath: () => {},
          roundRect: () => {},
          clearRect: () => {},
          fillRect: () => {},
          arc: () => {},
          fill: () => {},
          stroke: () => {},
          fillText: () => {},
          measureText: (text: string) => ({ width: text.length * 16 }),
          createLinearGradient: () => ({ addColorStop: () => {} }),
          createRadialGradient: () => ({ addColorStop: () => {} }),
        }),
      }),
    });
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0',
      hardwareConcurrency: 8,
    });
    setGlobal('requestAnimationFrame', () => 1);
    setGlobal('cancelAnimationFrame', () => {});
  });

  afterEach(() => {
    for (const [name, desc] of originalGlobals.entries()) {
      if (desc) {
        Object.defineProperty(globalThis, name, desc);
      } else {
        delete (globalThis as Record<string, unknown>)[name];
      }
    }
    originalGlobals.clear();
  });

  it('keeps video color/depth textures isolated from overlay buttons across both stereo eyes', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    const leftView = {
      eye: 'left',
      projectionMatrix: new Float32Array([1.1, 0, 0, 0, 0, 1.1, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0]),
      transform: {
        inverse: {
          matrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.032, -1.6, 0, 1]),
        },
      },
    };
    const rightView = {
      eye: 'right',
      projectionMatrix: new Float32Array([1.2, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0]),
      transform: {
        inverse: {
          matrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -0.032, -1.6, 0, 1]),
        },
      },
    };

    const viewports = new Map<object, { x: number; y: number; width: number; height: number }>([
      [leftView, { x: 0, y: 0, width: 1024, height: 1024 }],
      [rightView, { x: 1024, y: 0, width: 1024, height: 1024 }],
    ]);

    class MockXRWebGLLayer {
      public readonly framebuffer = { id: 'xr-fb' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport(view: object) {
        return viewports.get(view);
      }
    }
    setGlobal('XRWebGLLayer', MockXRWebGLLayer);

    let xrRafCallback: ((time: number, frame: unknown) => void) | null = null;
    const fakeSession = {
      renderState: { baseLayer: null as unknown },
      inputSources: [],
      updateRenderState: async (state: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = state.baseLayer;
      },
      requestReferenceSpace: async () => ({}),
      addEventListener: () => {},
      requestAnimationFrame: (cb: (time: number, frame: unknown) => void) => {
        xrRafCallback = cb;
        return 1;
      },
      end: async () => {},
    };

    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async (mode: string) => mode === 'immersive-vr',
        requestSession: async () => fakeSession,
      },
    });

    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'sbs',
      depthScale: 0.28,
      curvature: 0.16,
      convergence: 0.65,
      comfortMode: true,
      screenDistance: 2.8,
    });

    await renderer.enterXr();
    expect(xrRafCallback).not.toBeNull();

    const makeFrame = () => ({
      getViewerPose: () => ({
        transform: {
          position: { x: 0, y: 1.6, z: 0 },
          orientation: { x: 0, y: 0, z: 0, w: 1 },
        },
        views: [leftView, rightView],
      }),
    });

    // Run Frame 1
    gl.drawCalls = [];
    gl.clearEvents = [];
    xrRafCallback!(16, makeFrame());

    // Simulate activeTexture(TEXTURE2) left behind by overlays before next frame
    // updates video & depth textures.
    // Upload native 1080p video + depth on Frame 2
    gl.textureUploads = [];
    renderer.updateColorTexture({} as TexImageSource, 1920, 1080);
    renderer.updateDepthMap(new Uint8Array(256 * 144), 256, 144);
    expect(gl.textureUploads).toEqual([
      { unit: 0, texId: 1, kind: 'texImage2D' },
      { unit: 1, texId: 2, kind: 'texImage2D' },
    ]);

    // Run Frame 2
    gl.drawCalls = [];
    gl.clearEvents = [];
    xrRafCallback!(32, makeFrame());

    expect(gl.clearEvents).toEqual([{ scissorTest: false, blend: false }]);
    expect(gl.scissorTestEnabled).toBe(false);

    // Shared RGB-guided JBU (1 pass) + 2-step background inpainting (2 passes) +
    // 16x8 ambient EMA (1 pass) run ONCE per frame.
    expect(gl.drawCalls.filter((c) => c.program === 'jbu')).toHaveLength(1);
    expect(gl.drawCalls.filter((c) => c.program === 'inpaint')).toHaveLength(2);
    expect(gl.drawCalls.filter((c) => c.program === 'envAmb')).toHaveLength(1);

    // Pure 360° IBL sky dome draws once per eye with zero video-reflection floor pass.
    expect(gl.drawCalls.filter((c) => c.program === 'env')).toHaveLength(2);
    expect(gl.cullFaceEnabled).toBe(false);

    // Two-Layer depth-safe rendering issues Layer 0 (inpainted background) + Layer 1a (solid
    // core) + Layer 1b (depth-read-only AA rim) per eye (3 passes x 2 eyes = 6 draws); native
    // 1080p bypasses Pass-1 SR and stays directly on unit 0 isolated from HUD panels on unit 2.
    const screenDraws = gl.drawCalls.filter((c) => c.program === 'screen');
    expect(screenDraws).toHaveLength(6);

    for (const draw of screenDraws) {
      expect(draw.texUnit0).toBe(1);
      expect(draw.uniformSamplers.uColorTex).toBe(0);
      expect(draw.uniformSamplers.uGuidedDepthTex).toBe(5);
      expect(draw.uniformSamplers.uBgInpaintTex).toBe(7);
      expect(draw.scissorTest).toBe(true);
      expect(draw.blend).toBe(true);
    }

    expect(screenDraws[0].viewport).toEqual([0, 0, 1024, 1024]);
    expect(screenDraws[0].scissor).toEqual([0, 0, 1024, 1024]);
    expect(screenDraws[0].eyeProjMatrixFirstElem).toBeCloseTo(1.1, 4);
    expect(screenDraws[1].viewport).toEqual([0, 0, 1024, 1024]);
    expect(screenDraws[1].eyeProjMatrixFirstElem).toBeCloseTo(1.1, 4);
    expect(screenDraws[2].viewport).toEqual([0, 0, 1024, 1024]);
    expect(screenDraws[2].eyeProjMatrixFirstElem).toBeCloseTo(1.1, 4);

    expect(screenDraws[3].viewport).toEqual([1024, 0, 1024, 1024]);
    expect(screenDraws[3].scissor).toEqual([1024, 0, 1024, 1024]);
    expect(screenDraws[3].eyeProjMatrixFirstElem).toBeCloseTo(1.2, 4);
    expect(screenDraws[4].viewport).toEqual([1024, 0, 1024, 1024]);
    expect(screenDraws[4].eyeProjMatrixFirstElem).toBeCloseTo(1.2, 4);
    expect(screenDraws[5].viewport).toEqual([1024, 0, 1024, 1024]);
    expect(screenDraws[5].eyeProjMatrixFirstElem).toBeCloseTo(1.2, 4);

    // Two-layer cliff rejection helper keeps smooth curved faces 100% solid and rejects stretched walls.
    expect(computeTwoLayerStretchAlpha(0.84, 0.85, 1.5, 0.02)).toBe(1);
    expect(computeTwoLayerStretchAlpha(0.55, 0.85, 60.0, 0.45)).toBe(0);

    // Both eyes must render HUD panels (9 per eye without video, including dock-bg &
    // env-mode) on dedicated TEXTURE2 with BLEND enabled.
    const panelDraws = gl.drawCalls.filter((c) => c.program === 'panel');
    expect(panelDraws).toHaveLength(18);
    expect(panelDraws.slice(0, 2).map((d) => d.texUnit2)).toEqual([5, 3]);
    expect(panelDraws.slice(9, 11).map((d) => d.texUnit2)).toEqual([5, 3]);
    for (const panelDraw of panelDraws) {
      expect(panelDraw.uniformSamplers.uPanelTex).toBe(2);
      expect(panelDraw.texUnit0).toBe(1);
      expect(panelDraw.texUnit1).toBe(2);
      expect(panelDraw.blend).toBe(true);
      expect(panelDraw.scissorTest).toBe(true);
    }

    renderer.dispose();
  });

  it('renders video seek/transport HUD without clobbering video textures and ray clicks', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    const leftView = {
      eye: 'left',
      projectionMatrix: new Float32Array([1.1, 0, 0, 0, 0, 1.1, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0]),
      transform: {
        inverse: {
          matrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.032, -1.6, 0, 1]),
        },
      },
    };
    const rightView = {
      eye: 'right',
      projectionMatrix: new Float32Array([1.2, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0]),
      transform: {
        inverse: {
          matrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -0.032, -1.6, 0, 1]),
        },
      },
    };

    class VideoXRWebGLLayer {
      public readonly framebuffer = { id: 'xr-fb' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport(view: object) {
        return view === leftView
          ? { x: 0, y: 0, width: 1024, height: 1024 }
          : { x: 1024, y: 0, width: 1024, height: 1024 };
      }
    }
    setGlobal('XRWebGLLayer', VideoXRWebGLLayer);

    let xrRafCallback: ((time: number, frame: unknown) => void) | null = null;
    let selectHandler: ((ev: unknown) => void) | null = null;
    const fakeSession = {
      renderState: { baseLayer: null as unknown },
      inputSources: [],
      updateRenderState: async (state: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = state.baseLayer;
      },
      requestReferenceSpace: async () => ({}),
      addEventListener: (ev: string, fn: (e: unknown) => void) => {
        if (ev === 'select') selectHandler = fn;
      },
      requestAnimationFrame: (cb: (time: number, frame: unknown) => void) => {
        xrRafCallback = cb;
        return 1;
      },
      end: async () => {},
    };

    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async (mode: string) => mode === 'immersive-vr',
        requestSession: async () => fakeSession,
      },
    });

    const videoActions: unknown[] = [];
    const depthPatches: unknown[] = [];
    const srModes: string[] = [];
    const envModes: string[] = [];
    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.34,
      curvature: 0.18,
      convergence: 0.62,
      comfortMode: false,
      depthPreset: 'cinema',
      screenDistance: 2.8,
      onVideoAction: (a) => videoActions.push(a),
      onDepthChange: (p) => depthPatches.push(p),
      onSrModeChange: (m) => srModes.push(m),
      onVrEnvironmentChange: (m) => envModes.push(m),
    });

    renderer.updateVideoHudState({
      hasVideo: true,
      paused: false,
      currentTime: 25,
      duration: 100,
      canSeek: true,
    });

    await renderer.enterXr('immersive-vr');
    gl.drawCalls = [];
    xrRafCallback!(16, {
      getViewerPose: () => ({
        transform: {
          position: { x: 0, y: 1.6, z: 0 },
          orientation: { x: 0, y: 0, z: 0, w: 1 },
        },
        views: [leftView, rightView],
      }),
    });

    const screenDraws = gl.drawCalls.filter((c) => c.program === 'screen');
    expect(screenDraws).toHaveLength(6);
    for (const d of screenDraws) {
      expect(d.texUnit0).toBe(1);
      expect(d.uniformSamplers.uGuidedDepthTex).toBe(5);
    }
    const panelDraws = gl.drawCalls.filter((c) => c.program === 'panel');
    expect(panelDraws).toHaveLength(30);

    // Helper to orient a forward-facing ray through (tx, ty, tz) in world space from viewer (0, 1.6, 0).
    const fireSelectAt = (tx: number, ty: number, tz: number) => {
      const dx = tx;
      const dy = ty - 1.6;
      const dz = tz;
      const len = Math.hypot(dx, dy, dz);
      const vx = dx / len;
      const vy = dy / len;
      const vz = dz / len;
      const qx = vy;
      const qy = -vx;
      const qw = 1 - vz;
      const qlen = Math.hypot(qx, qy, qw) || 1;
      selectHandler?.({
        inputSource: { targetRaySpace: {} },
        frame: {
          getPose: () => ({
            transform: {
              position: { x: 0, y: 1.6, z: 0 },
              orientation: { x: qx / qlen, y: qy / qlen, z: 0, w: qw / qlen },
            },
          }),
        },
      });
    };

    const panels = buildXrControlPanels(2.8, true);
    const panelAt = (id: string) => panels.find((p) => p.id === id)!;
    const playPanel = panelAt('video-play-pause');
    const seekPanel = panelAt('video-seek');
    const presetPanel = panelAt('depth-preset');
    const srPanel = panelAt('sr-mode');
    const envPanel = panelAt('env-mode');

    // Play/pause center button
    fireSelectAt(playPanel.x, 1.6 + playPanel.y, playPanel.z);
    // Seek bar midpoint -> fraction ~0.5
    fireSelectAt(seekPanel.x, 1.6 + seekPanel.y, seekPanel.z);
    // Depth preset button -> cycles 'cinema' -> 'portrait'
    fireSelectAt(presetPanel.x, 1.6 + presetPanel.y, presetPanel.z);
    // SR mode button -> cycles 'gpu' -> 'ai'
    fireSelectAt(srPanel.x, 1.6 + srPanel.y, srPanel.z);
    // ENV mode button -> cycles 'ambient' -> 'void' -> 'venice' -> 'ambient'
    fireSelectAt(envPanel.x, 1.6 + envPanel.y, envPanel.z);
    fireSelectAt(envPanel.x, 1.6 + envPanel.y, envPanel.z);
    fireSelectAt(envPanel.x, 1.6 + envPanel.y, envPanel.z);

    expect(videoActions[0]).toEqual({ type: 'play-pause' });
    expect((videoActions[1] as { type: string; fraction: number }).type).toBe('seek-fraction');
    expect((videoActions[1] as { type: string; fraction: number }).fraction).toBeCloseTo(0.5, 1);
    expect(depthPatches[0]).toMatchObject({ depthPreset: 'portrait' });
    expect(srModes[0]).toBe('ai');
    expect(envModes).toEqual(['void', 'venice', 'ambient']);

    renderer.dispose();
  });

  it('calls requestSession synchronously before makeXRCompatible with preferredMode', async () => {
    const gl = new MockWebGL2();
    const callOrder: string[] = [];
    gl.makeXRCompatible = () => {
      callOrder.push('makeXRCompatible');
      return Promise.resolve();
    };
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    class OrderedXRWebGLLayer {
      public readonly framebuffer = { id: 'xr-fb' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      constructor() {
        callOrder.push('XRWebGLLayer');
      }
      getViewport() {
        return { x: 0, y: 0, width: 512, height: 512 };
      }
    }
    setGlobal('XRWebGLLayer', OrderedXRWebGLLayer);

    let isSessionSupportedCalls = 0;
    const fakeSession = {
      renderState: { baseLayer: null as unknown },
      inputSources: [],
      updateRenderState: async () => {},
      requestReferenceSpace: async () => ({}),
      addEventListener: () => {},
      requestAnimationFrame: () => 1,
      end: async () => {},
    };
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => {
          isSessionSupportedCalls++;
          return true;
        },
        requestSession: async (mode: string) => {
          callOrder.push(`requestSession:${mode}`);
          return fakeSession;
        },
      },
    });

    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'sbs',
      depthScale: 0.28,
      curvature: 0.16,
      convergence: 0.65,
    });

    await renderer.enterXr('immersive-vr');
    expect(isSessionSupportedCalls).toBe(0);
    expect(callOrder).toEqual(['requestSession:immersive-vr', 'makeXRCompatible', 'XRWebGLLayer']);

    renderer.dispose();
  });

  it('fits every XR button icon and label cleanly inside panel bounds without clipping', () => {
    const casesById: Record<string, Array<{ label: string; hasIcon: boolean }>> = {
      recenter: [
        { label: 'RECENTER', hasIcon: true },
        { label: 'CENTER', hasIcon: true },
      ],
      exit: [
        { label: 'EXIT SPATIALIZE', hasIcon: true },
        { label: 'EXIT', hasIcon: true },
      ],
      'sr-mode': [
        { label: 'SR: AI 2X', hasIcon: true },
        { label: 'SR: GPU', hasIcon: true },
        { label: 'SR: OFF', hasIcon: true },
      ],
      'depth-preset': [
        { label: 'EXTREME', hasIcon: true },
        { label: 'POP-OUT', hasIcon: true },
        { label: 'PEOPLE', hasIcon: true },
        { label: 'CINEMA', hasIcon: true },
        { label: 'SUBTLE', hasIcon: true },
      ],
      'depth-minus': [{ label: '3D -', hasIcon: false }],
      'depth-plus': [{ label: '3D +', hasIcon: false }],
      'depth-focus': [
        { label: 'FOCUS: DEEP', hasIcon: true },
        { label: 'FOCUS: MID', hasIcon: true },
        { label: 'FOCUS: POP', hasIcon: true },
      ],
      'video-prev': [{ label: 'PREV', hasIcon: true }],
      'video-back': [{ label: '-10s', hasIcon: true }],
      'video-play-pause': [
        { label: 'PAUSE', hasIcon: true },
        { label: 'PLAY', hasIcon: true },
      ],
      'video-fwd': [{ label: '+10s', hasIcon: true }],
      'video-next': [{ label: 'NEXT', hasIcon: true }],
    };

    for (const hasVideo of [false, true]) {
      const panels = buildXrControlPanels(2.8, hasVideo);
      for (const panel of panels) {
        const variants = casesById[panel.id];
        if (!variants) continue;
        const { w, h } = computePanelCanvasSize(panel.width, panel.height);
        for (const variant of variants) {
          const layout = fitButtonLayout(
            w,
            h,
            variant.label,
            variant.hasIcon,
            (fontPx) => variant.label.length * fontPx * 0.65,
          );
          expect(layout.fits).toBe(true);
          expect(layout.fontPx).toBeGreaterThanOrEqual(14);
          if (variant.hasIcon) {
            expect(layout.iconCenterX - layout.iconRadius).toBeGreaterThanOrEqual(layout.pad);
            expect(layout.textLeftX).toBeGreaterThan(layout.iconCenterX + layout.iconRadius);
          }
          expect(layout.textLeftX + layout.textMaxW).toBeLessThanOrEqual(w - layout.pad);
        }
      }
    }
  });

  it('auto-dismisses XR HUD after 3s, wakes on click, requests full scale, allocates prevDepth', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    const requestedViewportScales: number[] = [];
    const makeView = (eye: 'left' | 'right') => ({
      eye,
      projectionMatrix: new Float32Array(16),
      transform: {
        position: { x: eye === 'left' ? -0.032 : 0.032, y: 1.6, z: 0 },
        orientation: { x: 0, y: 0, z: 0, w: 1 },
        inverse: { matrix: new Float32Array(16) },
      },
      requestViewportScale: (scale: number) => requestedViewportScales.push(scale),
    });

    class FakeLayer {
      public readonly framebuffer = { id: 'xr-fb' };
      public readonly framebufferWidth = 4096;
      public readonly framebufferHeight = 2048;
      static getNativeFramebufferScaleFactor(): number {
        return 1.85;
      }
      getViewport(v: { eye: string }) {
        return v.eye === 'left'
          ? { x: 0, y: 0, width: 2048, height: 2048 }
          : { x: 2048, y: 0, width: 2048, height: 2048 };
      }
    }
    setGlobal('XRWebGLLayer', FakeLayer);

    let xrRaf: ((t: number, frame: unknown) => void) | null = null;
    let selectCb: ((ev: unknown) => void) | null = null;
    const fakeSession = {
      renderState: { baseLayer: null as unknown },
      inputSources: [],
      updateRenderState: async (s: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = s.baseLayer;
      },
      requestReferenceSpace: async () => ({}),
      addEventListener: (ev: string, fn: (e: unknown) => void) => {
        if (ev === 'select') selectCb = fn;
      },
      requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
        xrRaf = cb;
        return 1;
      },
      end: async () => {},
    };
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => true,
        requestSession: async () => fakeSession,
      },
    });

    let fakeNow = 1000;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeNow);
    const poses: unknown[] = [];
    const actions: unknown[] = [];
    try {
      const renderer = new SpatialRenderer({
        canvas: fakeCanvas,
        previewMode: 'parallax',
        depthScale: 0.44,
        curvature: 0.16,
        convergence: 0.46,
        onVideoAction: (a) => actions.push(a),
        onXrPoseUpdate: (p) => poses.push(p),
      });

      // Verify prevDepthTex uses texImage2D on its first full-size upload (fixing 2x2 flicker bug).
      gl.textureUploads = [];
      renderer.updateDepthMap(new Uint8Array(16 * 16).fill(100), 16, 16, 160);
      renderer.updateDepthMap(new Uint8Array(16 * 16).fill(110), 16, 16, 160);
      const unit3Uploads = gl.textureUploads.filter((u) => u.unit === 3);
      expect(unit3Uploads.length).toBe(1);
      expect(unit3Uploads[0].kind).toBe('texImage2D');

      await renderer.enterXr('immersive-vr');
      const fakeFrame = {
        getViewerPose: () => ({
          transform: {
            position: { x: 0, y: 1.6, z: 0 },
            orientation: { x: 0, y: 0, z: 0, w: 1 },
          },
          views: [makeView('left'), makeView('right')],
        }),
      };

      // Frame 1 at t=1000ms: HUD visible, viewport scale 1.0 requested, HMD pose emitted.
      gl.drawCalls = [];
      xrRaf!(fakeNow, fakeFrame);
      expect(renderer.isHudVisible).toBe(true);
      expect(gl.drawCalls.filter((c) => c.program === 'panel').length).toBeGreaterThan(0);
      expect(requestedViewportScales).toEqual([1.0, 1.0]);
      expect(poses.length).toBe(1);

      // Advance past 3000ms with no hover/select: HUD auto-dismisses, 0 panel draws.
      fakeNow += XR_HUD_AUTO_HIDE_MS + 100;
      gl.drawCalls = [];
      xrRaf!(fakeNow, fakeFrame);
      expect(renderer.isHudVisible).toBe(false);
      expect(gl.drawCalls.filter((c) => c.program === 'panel')).toHaveLength(0);

      // Trigger click while hidden wakes HUD without firing any hidden button.
      (selectCb as ((ev: unknown) => void) | null)?.({
        inputSource: { targetRaySpace: {} },
        frame: {
          getPose: () => ({
            transform: {
              position: { x: 0, y: 1.6, z: 0 },
              orientation: { x: 0, y: 0, z: 0, w: 1 },
            },
          }),
        },
      });
      expect(renderer.isHudVisible).toBe(true);
      expect(actions).toHaveLength(0);

      // Next XR frame draws panels again.
      gl.drawCalls = [];
      xrRaf!(fakeNow + 16, fakeFrame);
      expect(gl.drawCalls.filter((c) => c.program === 'panel').length).toBeGreaterThan(0);

      renderer.dispose();
    } finally {
      nowSpy.mockRestore();
    }
  });

  it('wakes hidden HUD and draws 3D ray on select/squeeze/gamepad without stray clicks', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    const makeView = (eye: 'left' | 'right') => ({
      eye,
      projectionMatrix: new Float32Array(16),
      transform: {
        position: { x: eye === 'left' ? -0.032 : 0.032, y: 1.6, z: 0 },
        orientation: { x: 0, y: 0, z: 0, w: 1 },
        inverse: { matrix: new Float32Array(16) },
      },
    });

    class FakeLayer {
      public readonly framebuffer = { id: 'xr-fb' };
      public readonly framebufferWidth = 3456;
      public readonly framebufferHeight = 1728;
      getViewport(v: { eye: string }) {
        return v.eye === 'left'
          ? { x: 0, y: 0, width: 1728, height: 1728 }
          : { x: 1728, y: 0, width: 1728, height: 1728 };
      }
    }
    setGlobal('XRWebGLLayer', FakeLayer);

    // Controller aimed directly at the center PLAY/PAUSE panel from anchor-local (0, 0, 0).
    const playPanelDefault = buildXrControlPanels(2.7, true).find((p) => p.id === 'video-play-pause')!;
    const pitchDown = Math.atan2(playPanelDefault.y, Math.abs(playPanelDefault.z));
    const controllerQuat = {
      x: Math.sin(pitchDown / 2),
      y: 0,
      z: 0,
      w: Math.cos(pitchDown / 2),
    };
    const rightController = {
      targetRaySpace: { id: 'right-ray' },
      targetRayMode: 'tracked-pointer' as const,
      gamepad: {
        buttons: [
          { pressed: false, value: 0 }, // trigger
          { pressed: false, value: 0 }, // grip
          { pressed: false, value: 0 },
          { pressed: false, value: 0 },
          { pressed: false, value: 0 }, // A button
        ],
        axes: [0, 0],
      },
    };

    const listeners = new Map<string, (ev: unknown) => void>();
    let xrRaf: ((t: number, frame: unknown) => void) | null = null;
    const fakeSession = {
      renderState: { baseLayer: null as unknown },
      inputSources: [rightController],
      updateRenderState: async (s: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = s.baseLayer;
      },
      requestReferenceSpace: async () => ({}),
      addEventListener: (ev: string, fn: (e: unknown) => void) => {
        listeners.set(ev, fn);
      },
      requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
        xrRaf = cb;
        return 1;
      },
      end: async () => {},
    };
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => true,
        requestSession: async () => fakeSession,
      },
    });

    let fakeNow = 2000;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeNow);
    const actions: unknown[] = [];
    try {
      const renderer = new SpatialRenderer({
        canvas: fakeCanvas,
        previewMode: 'parallax',
        depthScale: 0.44,
        curvature: 0.16,
        convergence: 0.46,
        onVideoAction: (a) => actions.push(a),
      });
      renderer.updateVideoHudState({
        hasVideo: true,
        paused: false,
        currentTime: 10,
        duration: 100,
        canSeek: true,
      });

      await renderer.enterXr('immersive-vr');
      const makeFrame = (aimAtPanel: boolean) => ({
        getViewerPose: () => ({
          transform: {
            position: { x: 0, y: 1.6, z: 0 },
            orientation: { x: 0, y: 0, z: 0, w: 1 },
          },
          views: [makeView('left'), makeView('right')],
        }),
        getPose: () => ({
          transform: {
            position: { x: 0, y: 1.6, z: 0 },
            orientation: aimAtPanel ? controllerQuat : { x: 0, y: 0, z: 0, w: 1 },
          },
        }),
      });

      // Frame 1: aiming straight ahead (away from HUD), HUD visible + laser ray drawn for both eyes.
      gl.drawCalls = [];
      xrRaf!(fakeNow, makeFrame(false));
      expect(renderer.isHudVisible).toBe(true);
      expect(gl.drawCalls.filter((c) => c.program === 'ray')).toHaveLength(2);

      // Auto-hide HUD after 3s of no hover or button press.
      fakeNow += XR_HUD_AUTO_HIDE_MS + 100;
      gl.drawCalls = [];
      xrRaf!(fakeNow, makeFrame(false));
      expect(renderer.isHudVisible).toBe(false);
      expect(gl.drawCalls.filter((c) => c.program === 'ray')).toHaveLength(0);

      // 1) Wake via `selectstart` while aiming directly at PLAY/PAUSE:
      //    HUD wakes immediately, and matching `select` release MUST NOT accidentally pause video!
      listeners.get('selectstart')?.({ inputSource: rightController, frame: makeFrame(true) });
      expect(renderer.isHudVisible).toBe(true);
      listeners.get('select')?.({ inputSource: rightController, frame: makeFrame(true) });
      listeners.get('selectend')?.({ inputSource: rightController, frame: makeFrame(true) });
      expect(actions).toHaveLength(0);

      // Next frame renders both HUD panels and 3D laser rays.
      gl.drawCalls = [];
      xrRaf!(fakeNow + 16, makeFrame(true));
      expect(gl.drawCalls.filter((c) => c.program === 'ray')).toHaveLength(2);

      // Auto-hide again while aiming away.
      fakeNow += XR_HUD_AUTO_HIDE_MS + 100;
      xrRaf!(fakeNow, makeFrame(false));
      expect(renderer.isHudVisible).toBe(false);

      // 2) Wake via analog gamepad trigger pull (OpenXR bindings where `select` doesn't fire):
      rightController.gamepad.buttons[0] = { pressed: false, value: 0.45 };
      gl.drawCalls = [];
      xrRaf!(fakeNow + 16, makeFrame(true));
      expect(renderer.isHudVisible).toBe(true);
      expect(gl.drawCalls.filter((c) => c.program === 'ray')).toHaveLength(2);
      expect(actions).toHaveLength(0);

      // Release wake pull -> suppressed (no accidental click).
      rightController.gamepad.buttons[0] = { pressed: false, value: 0 };
      fakeNow += 50;
      xrRaf!(fakeNow, makeFrame(true));
      expect(actions).toHaveLength(0);

      // 3) After wake suppression expires, a deliberate gamepad trigger press+release clicks PLAY/PAUSE!
      fakeNow += 500;
      rightController.gamepad.buttons[0] = { pressed: true, value: 1 };
      xrRaf!(fakeNow, makeFrame(true));
      rightController.gamepad.buttons[0] = { pressed: false, value: 0 };
      fakeNow += 32;
      xrRaf!(fakeNow, makeFrame(true));
      expect(actions).toEqual([{ type: 'play-pause' }]);

      renderer.dispose();
    } finally {
      nowSpy.mockRestore();
    }
  });

  it('reuses a synchronously pre-requested XRSession in enterXr without requesting twice', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    let requestCalls = 0;
    const fakeSession = {
      renderState: { baseLayer: null as unknown },
      inputSources: [],
      updateRenderState: async (state: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = state.baseLayer;
      },
      requestReferenceSpace: async () => ({}),
      addEventListener: () => {},
      requestAnimationFrame: () => 1,
      end: async () => {},
    };
    class MockXRWebGLLayer {
      public readonly framebuffer = { id: 'xr-fb-pre' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport() {
        return { x: 0, y: 0, width: 1024, height: 1024 };
      }
    }
    setGlobal('XRWebGLLayer', MockXRWebGLLayer);
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => true,
        requestSession: async () => {
          requestCalls++;
          return fakeSession;
        },
      },
    });

    // Synchronously initiate requestSession BEFORE constructing SpatialRenderer (mirrors click handler).
    const pre = SpatialRenderer.preRequestXrSession('immersive-vr');
    expect(pre).not.toBeNull();
    expect(requestCalls).toBe(1);

    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.36,
      curvature: 0.14,
      convergence: 0.5,
    });
    await renderer.enterXr('immersive-vr', pre);
    expect(requestCalls).toBe(1);
    expect(renderer.isInXr).toBe(true);
    renderer.dispose();
  });

  it('supports 16-bit R16F depth, byte-boundary C0 interpolation, and instant sceneCut snaps', () => {
    // 1. Verify 16-bit C0 interpolation crosses 256-step byte boundaries smoothly without wrap snaps.
    const prev16 = new Uint8Array([127, 250, 10, 0]);
    const next16 = new Uint8Array([128, 6, 20, 0]);
    const mid16 = computeContinuousTransitionStart16(prev16, next16, 0.5);
    const val0 = (mid16[0] << 8) | mid16[1];
    expect(val0).toBe(Math.round((127 * 256 + 250 + (128 * 256 + 6)) * 0.5));
    expect(mid16[0]).toBe(128);
    expect(mid16[1]).toBe(0);

    // 2. Verify adaptive video transition timing: 0ms on cut, brisk on fast WebGPU, <= 75ms on slow WASM.
    expect(computeAdaptiveVideoTransitionMs(40, true)).toBe(0);
    expect(computeAdaptiveVideoTransitionMs(40, false)).toBe(45);
    expect(computeAdaptiveVideoTransitionMs(200, false)).toBe(75);

    // 3. Verify SpatialRenderer allocates RGBA16F guidedDepthTex when half-float FBO is supported,
    // uploads 16-bit depth to R16F, skips prevDepthTex on sceneCut=true, and clears state cleanly.
    const gl = new MockWebGL2();
    gl.enableHalfFloatExt = true;
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;
    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.28,
      curvature: 0.1,
      convergence: 0.54,
    });
    expect(gl.textureInternalFormats.get(5)).toBe(gl.RGBA16F);
    gl.textureUploads = [];
    const frameA = new Uint8Array(16 * 16 * 2);
    const frameB = new Uint8Array(16 * 16 * 2);
    for (let i = 0; i < 16 * 16; i++) {
      frameA[i * 2] = 100;
      frameB[i * 2] = 105;
    }
    renderer.updateDepthMap(frameA, 16, 16, 100);
    renderer.updateDepthMap(frameB, 16, 16, 100, { sceneCut: true });
    // sceneCut=true must skip prevDepthTex crossfade upload on unit 3
    expect(gl.textureUploads.filter((u) => u.unit === 3)).toHaveLength(0);
    // Smooth update without sceneCut uploads prevDepthTex on unit 3
    renderer.updateDepthMap(frameA, 16, 16, 100, { sceneCut: false });
    expect(gl.textureUploads.filter((u) => u.unit === 3)).toHaveLength(1);
    // resetDepthState clears depth & prevDepthTex so next frame never crossfades against stale depth
    gl.textureUploads = [];
    renderer.resetDepthState();
    renderer.updateDepthMap(frameB, 16, 16, 100, { sceneCut: false });
    // Only resetDepthState's 2x2 neutral upload should have hit unit 3.
    expect(gl.textureUploads.filter((u) => u.unit === 3)).toHaveLength(1);
    renderer.dispose();
  });

  it('runs GPU optical-flow depth advection only after committed video ref snapshot', () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;
    let rafCb: (() => void) | null = null;
    setGlobal('requestAnimationFrame', (cb: () => void) => {
      rafCb = cb;
      return 1;
    });
    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.28,
      curvature: 0.1,
      convergence: 0.54,
    });
    const fakeImg = { width: 320, height: 180 } as unknown as HTMLCanvasElement;
    const depth = new Uint8Array(16 * 16).fill(128);
    renderer.updateColorTexture(fakeImg, 320, 180);
    renderer.updateDepthMap(depth, 16, 16, 0);

    // Static photo without commitRefSnapshot should skip optical-flow advection.
    gl.drawCalls = [];
    rafCb!();
    expect(gl.drawCalls.filter((c) => c.program === 'flow')).toHaveLength(0);

    // Capturing a video ref snapshot + committing depth activates coarse flow pass.
    gl.drawCalls = [];
    renderer.captureDepthRefSnapshot();
    expect(gl.drawCalls.filter((c) => c.program === 'flowDownsample')).toHaveLength(1);
    renderer.updateDepthMap(depth, 16, 16, 45, { commitRefSnapshot: true });
    renderer.updateColorTexture(fakeImg, 320, 180);
    gl.drawCalls = [];
    rafCb!();
    expect(gl.drawCalls.filter((c) => c.program === 'flowDownsample')).toHaveLength(1);
    expect(gl.drawCalls.filter((c) => c.program === 'flow')).toHaveLength(1);

    // Scene cut or resetDepthState clears flow reference so stale motion is never advected.
    renderer.updateDepthMap(depth, 16, 16, 0, { sceneCut: true, commitRefSnapshot: true });
    renderer.updateColorTexture(fakeImg, 320, 180);
    gl.drawCalls = [];
    rafCb!();
    expect(gl.drawCalls.filter((c) => c.program === 'flow')).toHaveLength(0);

    renderer.captureDepthRefSnapshot();
    renderer.updateDepthMap(depth, 16, 16, 45, { commitRefSnapshot: true });
    renderer.resetDepthState();
    renderer.updateColorTexture(fakeImg, 320, 180);
    gl.drawCalls = [];
    rafCb!();
    expect(gl.drawCalls.filter((c) => c.program === 'flow')).toHaveLength(0);
    renderer.dispose();
  });

  it('handles XR refspace reset, zero-pose startup, HUD gamepad RECENTER, and thumbstick click', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    let resetCb: (() => void) | null = null;
    let xrRaf: ((t: number, f: unknown) => void) | null = null;
    const thumbBtn = { pressed: false, value: 0 };
    const faceBtn = { pressed: false, value: 0 };
    const controllerSource = {
      targetRayMode: 'tracked-pointer',
      targetRaySpace: {},
      gamepad: {
        buttons: [
          { pressed: false, value: 0 },
          { pressed: false, value: 0 },
          { pressed: false, value: 0 },
          thumbBtn,
          faceBtn,
        ],
        axes: [],
      },
    };
    const secondController = {
      targetRayMode: 'tracked-pointer',
      targetRaySpace: {},
      gamepad: { buttons: [], axes: [] },
    };
    const fakeSession = {
      renderState: { baseLayer: null as unknown },
      inputSources: [controllerSource, secondController],
      updateRenderState: async (s: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = s.baseLayer;
      },
      requestReferenceSpace: async () => ({
        addEventListener: (ev: string, fn: () => void) => {
          if (ev === 'reset') resetCb = fn;
        },
      }),
      addEventListener: () => {},
      requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
        xrRaf = cb;
        return 1;
      },
      end: async () => {},
    };
    class FakeLayer {
      public readonly framebuffer = { id: 'xr-fb-recenter' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport() {
        return { x: 0, y: 0, width: 1024, height: 1024 };
      }
    }
    setGlobal('XRWebGLLayer', FakeLayer);
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => true,
        requestSession: async () => fakeSession,
      },
    });

    const poses: Array<{ screenWorldPos: { x: number; y: number; z: number } }> = [];
    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.28,
      curvature: 0.1,
      convergence: 0.54,
      onXrPoseUpdate: (p) => poses.push(p),
    });
    await renderer.enterXr('immersive-vr');
    expect(resetCb).not.toBeNull();

    const makeFrame = (
      pos: { x: number; y: number; z: number },
      quat: { x: number; y: number; z: number; w: number },
    ) => ({
      getViewerPose: () => ({
        transform: { position: pos, orientation: quat },
        views: [
          {
            eye: 'left',
            projectionMatrix: new Float32Array(16),
            transform: { position: pos, orientation: quat, inverse: { matrix: new Float32Array(16) } },
          },
        ],
      }),
      getPose: () => ({
        transform: { position: pos, orientation: quat },
      }),
    });

    // 1. Frame 1 delivers zero/identity startup pose; Frame 2 delivers real head turned 90° right.
    const yawRight90 = { x: 0, y: -Math.SQRT1_2, z: 0, w: Math.SQRT1_2 };
    xrRaf!(16, makeFrame({ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0, w: 1 }));
    xrRaf!(32, makeFrame({ x: 0, y: 1.6, z: 0 }, yawRight90));
    // Screen should have re-anchored along +X (not stuck at -Z to the left!).
    expect(poses[poses.length - 1].screenWorldPos.x).toBeGreaterThan(2.0);

    // 2. OpenXR reference space 'reset' recenters cleanly back to -Z when head faces forward.
    resetCb!();
    xrRaf!(48, makeFrame({ x: 0, y: 1.6, z: 0 }, { x: 0, y: 0, z: 0, w: 1 }));
    expect(poses[poses.length - 1].screenWorldPos.z).toBeLessThan(-2.0);
    expect(Math.abs(poses[poses.length - 1].screenWorldPos.x)).toBeLessThan(0.1);

    // 3. Thumbstick click (buttons[3]) recenters immediately on the same frame without crashing.
    thumbBtn.pressed = true;
    thumbBtn.value = 1;
    xrRaf!(64, makeFrame({ x: 0, y: 1.6, z: 0 }, yawRight90));
    expect(poses[poses.length - 1].screenWorldPos.x).toBeGreaterThan(2.0);
    thumbBtn.pressed = false;
    thumbBtn.value = 0;

    renderer.dispose();
  });

  it('upscales <1080p media to 1080p via Catmull-Rom FBO and keeps >=1080p original quality', () => {
    // Sub-1080p landscape (360p, 480p, 720p, 900p) -> 1920x1080
    expect(computeGpuSrTargetDimensions(640, 360, 1920, 1080)).toEqual({
      active: true,
      width: 1920,
      height: 1080,
    });
    expect(computeGpuSrTargetDimensions(854, 480, 1920, 1080)).toEqual({
      active: true,
      width: 1920,
      height: 1080,
    });
    expect(computeGpuSrTargetDimensions(1280, 720, 1920, 1080)).toEqual({
      active: true,
      width: 1920,
      height: 1080,
    });
    expect(computeGpuSrTargetDimensions(1600, 900, 1920, 1080)).toEqual({
      active: true,
      width: 1920,
      height: 1080,
    });
    // Sub-1080p portrait -> 1080x1920; native >=1080p portrait & landscape bypass untouched
    expect(computeGpuSrTargetDimensions(720, 1280, 1920, 1080)).toEqual({
      active: true,
      width: 1080,
      height: 1920,
    });
    expect(computeGpuSrTargetDimensions(1080, 1920, 1920, 1080)).toEqual({
      active: false,
      width: 1080,
      height: 1920,
    });
    expect(computeGpuSrTargetDimensions(1920, 1080, 1920, 1080)).toEqual({
      active: false,
      width: 1920,
      height: 1080,
    });
    expect(computeGpuSrTargetDimensions(3840, 2160, 1920, 1080)).toEqual({
      active: false,
      width: 3840,
      height: 2160,
    });

    let rafCb: (() => void) | null = null;
    setGlobal('requestAnimationFrame', (cb: () => void) => {
      rafCb = cb;
      return 1;
    });
    setGlobal('cancelAnimationFrame', () => {});
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1920,
      clientHeight: 1080,
      width: 1920,
      height: 1080,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1920, height: 1080 }),
    } as unknown as HTMLCanvasElement;

    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.28,
      curvature: 0.1,
      convergence: 0.54,
      superResolution: 'gpu',
    });

    // Sub-HD 854x480 upload triggers Pass-1 Catmull-Rom once at 1920x1080 on TEXTURE14.
    renderer.updateColorTexture({ width: 854, height: 480 } as unknown as HTMLCanvasElement, 854, 480);
    gl.drawCalls = [];
    rafCb!();
    const easuFirst = gl.drawCalls.filter((c) => c.program === 'easu');
    expect(easuFirst).toHaveLength(1);
    expect(easuFirst[0].viewport).toEqual([0, 0, 1920, 1080]);
    const screenDraws = gl.drawCalls.filter((c) => c.program === 'screen');
    expect(screenDraws.length).toBeGreaterThanOrEqual(2);
    expect(screenDraws[0].uniformSamplers.uColorTex).toBe(14);

    // Unchanged frame skips EASU completely (0 redundant FBO draws).
    gl.drawCalls = [];
    rafCb!();
    expect(gl.drawCalls.filter((c) => c.program === 'easu')).toHaveLength(0);

    // Turning SR off bypasses EASU and routes screen shader back to TEXTURE0.
    renderer.setParams({ superResolution: 'off' });
    gl.drawCalls = [];
    rafCb!();
    expect(gl.drawCalls.filter((c) => c.program === 'easu')).toHaveLength(0);
    expect(gl.drawCalls.filter((c) => c.program === 'screen')[0].uniformSamplers.uColorTex).toBe(0);

    // 720p media also defaults to 1080p (1920x1080) Pass-1 Catmull-Rom upscaling!
    renderer.setParams({ superResolution: 'gpu' });
    renderer.updateColorTexture({ width: 1280, height: 720 } as unknown as HTMLCanvasElement, 1280, 720);
    gl.drawCalls = [];
    rafCb!();
    const easu720 = gl.drawCalls.filter((c) => c.program === 'easu');
    expect(easu720).toHaveLength(1);
    expect(easu720[0].viewport).toEqual([0, 0, 1920, 1080]);
    expect(gl.drawCalls.filter((c) => c.program === 'screen')[0].uniformSamplers.uColorTex).toBe(14);

    // Native 1080p bypasses EASU completely even when SR is 'gpu'.
    renderer.updateColorTexture({ width: 1920, height: 1080 } as unknown as HTMLCanvasElement, 1920, 1080);
    gl.drawCalls = [];
    rafCb!();
    expect(gl.drawCalls.filter((c) => c.program === 'easu')).toHaveLength(0);
    expect(gl.drawCalls.filter((c) => c.program === 'screen')[0].uniformSamplers.uColorTex).toBe(0);

    renderer.dispose();

    // Low-end 4-core devices use single-pass SGSR (0 intermediate EASU FBO draws, TEXTURE0 direct).
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0',
      hardwareConcurrency: 4,
    });
    const lowGl = new MockWebGL2();
    const lowCanvas = {
      ...fakeCanvas,
      getContext: (kind: string) => (kind === 'webgl2' ? lowGl : null),
    } as unknown as HTMLCanvasElement;
    const lowEndRenderer = new SpatialRenderer({
      canvas: lowCanvas,
      previewMode: 'parallax',
      depthScale: 0.28,
      curvature: 0.1,
      convergence: 0.54,
      superResolution: 'gpu',
    });
    lowEndRenderer.updateColorTexture({ width: 854, height: 480 } as unknown as HTMLCanvasElement, 854, 480);
    lowGl.drawCalls = [];
    rafCb!();
    expect(lowGl.drawCalls.filter((c) => c.program === 'easu')).toHaveLength(0);
    expect(lowGl.drawCalls.filter((c) => c.program === 'screen')[0].uniformSamplers.uColorTex).toBe(0);
    lowEndRenderer.dispose();
  });

  it('recenters in video mode via CENTER, null-pose select, thumbstick over dock, and blur', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    let xrRaf: ((t: number, f: unknown) => void) | null = null;
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const thumbBtn = { pressed: false, value: 0 };
    const controllerSource = {
      targetRayMode: 'tracked-pointer',
      targetRaySpace: {},
      gamepad: {
        buttons: [
          { pressed: false, value: 0 },
          { pressed: false, value: 0 },
          { pressed: false, value: 0 },
          thumbBtn,
        ],
        axes: [],
      },
    };
    const fakeSession = {
      visibilityState: 'visible' as 'visible' | 'visible-blurred' | 'hidden',
      renderState: { baseLayer: null as unknown },
      inputSources: [controllerSource],
      updateRenderState: async (s: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = s.baseLayer;
      },
      requestReferenceSpace: async () => ({
        addEventListener: () => {},
      }),
      addEventListener: (ev: string, fn: (e: unknown) => void) => {
        const list = listeners.get(ev) ?? [];
        list.push(fn);
        listeners.set(ev, list);
      },
      requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
        xrRaf = cb;
        return 1;
      },
      end: async () => {},
    };
    class FakeLayer {
      public readonly framebuffer = { id: 'xr-fb-video-recenter' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport() {
        return { x: 0, y: 0, width: 1024, height: 1024 };
      }
    }
    setGlobal('XRWebGLLayer', FakeLayer);
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/158.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => true,
        requestSession: async () => fakeSession,
      },
    });

    const poses: Array<{ screenWorldPos: { x: number; y: number; z: number } }> = [];
    const videoActions: string[] = [];
    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.34,
      curvature: 0.1,
      convergence: 0.44,
      screenDistance: 2.8,
      onXrPoseUpdate: (p) => poses.push(p),
      onVideoAction: (a) => videoActions.push(a.type),
    });
    renderer.updateVideoHudState({
      hasVideo: true,
      paused: false,
      currentTime: 12,
      duration: 120,
      canSeek: true,
    });
    await renderer.enterXr('immersive-vr');

    const videoPanels = buildXrControlPanels(2.8, true);
    const recenterPanel = videoPanels.find((p) => p.id === 'recenter')!;
    const exitPanel = videoPanels.find((p) => p.id === 'exit')!;
    const playPausePanel = videoPanels.find((p) => p.id === 'video-play-pause')!;
    const controllerSource2 = {
      targetRayMode: 'tracked-pointer' as const,
      targetRaySpace: { kind: 'ray2' } as unknown as XRSpace,
      gamepad: { buttons: [{ pressed: false, value: 0 }], axes: [0, 0] },
    } as unknown as XRInputSource;
    (fakeSession.inputSources as unknown as XRInputSource[]).push(controllerSource2);

    // Compute a unit quaternion whose local -Z forward points from (0, 1.6, 0) to (lx, 1.6 + ly, lz).
    const quatLookingAt = (lx: number, ly: number, lz: number) => {
      const yaw = Math.atan2(-lx, -lz);
      const horiz = Math.hypot(lx, lz);
      const pitch = Math.atan2(ly, horiz);
      const cy = Math.cos(yaw * 0.5);
      const sy = Math.sin(yaw * 0.5);
      const cp = Math.cos(pitch * 0.5);
      const sp = Math.sin(pitch * 0.5);
      // q = Ry(yaw) * Rx(pitch)
      return { x: cy * sp, y: sy * cp, z: -sy * sp, w: cy * cp };
    };

    const headFwd = { x: 0, y: 0, z: 0, w: 1 };
    const headRight90 = { x: 0, y: -Math.SQRT1_2, z: 0, w: Math.SQRT1_2 };
    const headLeft90 = { x: 0, y: Math.SQRT1_2, z: 0, w: Math.SQRT1_2 };
    const rayToRecenterTop = quatLookingAt(
      recenterPanel.x,
      recenterPanel.y + recenterPanel.height * 0.48,
      recenterPanel.z,
    );
    const rayToExit = quatLookingAt(exitPanel.x, exitPanel.y, exitPanel.z);
    const rayToPlayPause = quatLookingAt(playPausePanel.x, playPausePanel.y, playPausePanel.z);

    let lastFrameHeadPos = { x: 0, y: 1.6, z: 0 };
    const makeFrame = (
      headQuat: { x: number; y: number; z: number; w: number },
      rayQuat: { x: number; y: number; z: number; w: number } | null,
      headPos = { x: 0, y: 1.6, z: 0 },
      ray2Quat: { x: number; y: number; z: number; w: number } | null = null,
    ) => {
      lastFrameHeadPos = headPos;
      return {
        getViewerPose: () => ({
          transform: { position: headPos, orientation: headQuat },
          views: [
            {
              eye: 'left',
              projectionMatrix: new Float32Array(16),
              transform: {
                position: headPos,
                orientation: headQuat,
                inverse: { matrix: new Float32Array(16) },
              },
            },
          ],
        }),
        getPose: (space?: unknown) => {
          const q = space === controllerSource2.targetRaySpace ? ray2Quat : rayQuat;
          return q ? { transform: { position: lastFrameHeadPos, orientation: q } } : null;
        },
      };
    };

    // Frame 1: anchor established facing -Z.
    xrRaf!(16, makeFrame(headFwd, rayToRecenterTop));
    expect(poses.at(-1)!.screenWorldPos.z).toBeLessThan(-2.0);

    // 1. Native `select` aimed at top border of video-mode CENTER recenters to +X
    //    (and must never be stolen by neighboring `video-next`!).
    const selectHandlers = listeners.get('select') ?? [];
    for (const fn of selectHandlers) {
      fn({ inputSource: controllerSource, frame: makeFrame(headRight90, rayToRecenterTop) });
    }
    xrRaf!(32, makeFrame(headRight90, null));
    expect(videoActions).toEqual([]);
    expect(poses.at(-1)!.screenWorldPos.x).toBeGreaterThan(2.0);

    // 2. Thumbstick click (buttons[3]) recenters back to -Z EVEN WHILE hovering the video play/pause panel.
    // Rotate rayToPlayPause into the +X-anchored world space by rotating around Y by -90°.
    const rayToPlayPauseFromRight = quatLookingAt(-playPausePanel.z, playPausePanel.y, playPausePanel.x);
    thumbBtn.pressed = true;
    thumbBtn.value = 1;
    xrRaf!(48, makeFrame(headFwd, rayToPlayPauseFromRight));
    expect(poses.at(-1)!.screenWorldPos.z).toBeLessThan(-2.0);
    thumbBtn.pressed = false;
    thumbBtn.value = 0;

    // 3. Hover CENTER on a normal frame, then fire `select` whose frame.getPose returns null ->
    //    live hover fallback recenters cleanly to -X.
    xrRaf!(64, makeFrame(headFwd, rayToRecenterTop));
    for (const fn of selectHandlers) {
      fn({ inputSource: controllerSource, frame: makeFrame(headLeft90, null) });
    }
    xrRaf!(80, makeFrame(headLeft90, null));
    expect(poses.at(-1)!.screenWorldPos.x).toBeLessThan(-2.0);

    // 4. System overlay recenter (visible-blurred -> visible with delayed pose jump 2 frames later)
    //    recenters to +X even when OpenXR local-floor does not emit onreset.
    const visHandlers = listeners.get('visibilitychange') ?? [];
    fakeSession.visibilityState = 'visible-blurred';
    for (const fn of visHandlers) fn({});
    fakeSession.visibilityState = 'visible';
    for (const fn of visHandlers) fn({});
    // Frame 1 after blur still has old pose; Frame 2 delivers the recentered pose.
    xrRaf!(96, makeFrame(headLeft90, null));
    xrRaf!(112, makeFrame(headRight90, null));
    expect(poses.at(-1)!.screenWorldPos.x).toBeGreaterThan(2.0);

    // 5. Direct non-blurring SteamVR origin-snap recenter (single-frame teleport from +X back
    //    to origin -Z) recenters immediately without requiring visibilitychange or onreset.
    xrRaf!(128, makeFrame(headFwd, null));
    expect(poses.at(-1)!.screenWorldPos.z).toBeLessThan(-2.0);

    // 6. Trigger-press (`selectstart`) aimed at CENTER followed by wrist recoil off-panel on
    //    trigger release (`select`), even while holding capacitive grip (`buttons[1]`) after a
    //    `squeezestart` event, still recenters cleanly to -X.
    const squeezeStartHandlers = listeners.get('squeezestart') ?? [];
    const selectStartHandlers = listeners.get('selectstart') ?? [];
    controllerSource.gamepad.buttons[1] = { pressed: false, value: 0.75 };
    for (const fn of squeezeStartHandlers) fn({ inputSource: controllerSource });
    xrRaf!(144, makeFrame(headFwd, rayToRecenterTop));
    for (const fn of selectStartHandlers) {
      fn({ inputSource: controllerSource, frame: makeFrame(headFwd, rayToRecenterTop) });
    }
    const rayOffPanel = quatLookingAt(0, 1.5, -2.0);
    for (const fn of selectHandlers) {
      fn({ inputSource: controllerSource, frame: makeFrame(headLeft90, rayOffPanel) });
    }
    xrRaf!(160, makeFrame(headLeft90, rayOffPanel));
    expect(poses.at(-1)!.screenWorldPos.x).toBeLessThan(-2.0);

    // 7. Light thumb rest on touchpad (`buttons[2].value = 0.35`) must NOT latch `wasActive` and
    //    block a deliberate click (`pressed = true`) from recentering back to -Z.
    const padBtn = controllerSource.gamepad.buttons[2];
    padBtn.value = 0.35;
    xrRaf!(176, makeFrame(headLeft90, rayOffPanel));
    padBtn.pressed = true;
    padBtn.value = 1.0;
    xrRaf!(192, makeFrame(headFwd, rayOffPanel));
    expect(poses.at(-1)!.screenWorldPos.z).toBeLessThan(-2.0);
    padBtn.pressed = false;
    padBtn.value = 0;

    // 8. Two-controller active setup: second hand hovers play/pause while first hand presses CENTER
    //    and recoils onto adjacent EXIT at `select` -> MUST recenter to +X and NEVER exit.
    xrRaf!(208, makeFrame(headFwd, rayToRecenterTop, undefined, rayToPlayPause));
    for (const fn of selectStartHandlers) {
      fn({ inputSource: controllerSource, frame: makeFrame(headFwd, rayToRecenterTop) });
    }
    for (const fn of selectHandlers) {
      fn({ inputSource: controllerSource, frame: makeFrame(headRight90, rayToExit) });
    }
    xrRaf!(220, makeFrame(headRight90, rayToExit));
    expect(renderer.isInXr).toBe(true);
    expect(videoActions).toEqual([]);
    expect(poses.at(-1)!.screenWorldPos.x).toBeGreaterThan(2.0);

    // 9. Rapid head movement while facing away (headRight90 at seatedPos) must NOT falsely
    //    auto-recenter; then single-frame yaw teleport back to headFwd (yaw=0) recenters cleanly.
    const seatedPos = { x: 0.65, y: 1.6, z: 0.45 };
    xrRaf!(236, makeFrame(headRight90, null, seatedPos));
    expect(poses.at(-1)!.screenWorldPos.x).toBeGreaterThan(2.0);
    xrRaf!(247, makeFrame(headFwd, null, seatedPos));
    expect(poses.at(-1)!.screenWorldPos.z).toBeLessThan(-1.5);

    // 10. Slow (1500ms) small-angle (0.22 rad) origin-snap recenter triggers recenter cleanly.
    const yaw22 = { x: 0, y: Math.sin(0.11), z: 0, w: Math.cos(0.11) };
    xrRaf!(260, makeFrame(yaw22, null, { x: 0.25, y: 1.6, z: 0.15 }));
    xrRaf!(1760, makeFrame(headFwd, null, { x: 0, y: 1.6, z: 0 }));
    expect(poses.at(-1)!.screenWorldPos.z).toBeLessThan(-2.0);

    // 11. Post-blur where pose already snapped to origin while xrAnchor was rotated triggers recenter.
    xrRaf!(1776, makeFrame(headRight90, null));
    fakeSession.visibilityState = 'visible-blurred';
    for (const fn of visHandlers) fn({});
    fakeSession.visibilityState = 'visible';
    for (const fn of visHandlers) fn({});
    xrRaf!(1792, makeFrame(headFwd, null));
    expect(poses.at(-1)!.screenWorldPos.z).toBeLessThan(-2.0);

    renderer.dispose();
  });

  it('amplifies curved foreground depth via perceptual local contrast without planar/cliff leak', () => {
    // Convex foreground nose peak gets sculptural JND boost
    const boosted = computePerceptualLocalDepthBoost(0.88, 0.8, 0.04);
    expect(boosted).toBeGreaterThan(0.91);
    // Flat tilted plane (center == coherent neighbor mean) -> exact zero distortion
    expect(computePerceptualLocalDepthBoost(0.75, 0.75, 0.02)).toBe(0.75);
    // Steep silhouette cliff (maxNbrDiff >= 0.14) -> exact zero halo/tearing
    expect(computePerceptualLocalDepthBoost(0.85, 0.35, 0.5)).toBe(0.85);
    // Background region (depth <= 0.42) -> untouched
    expect(computePerceptualLocalDepthBoost(0.25, 0.2, 0.03)).toBe(0.25);
  });

  it('enforces WebXR GPU pass counts and zero generateMipmap flushes on high & low tiers', async () => {
    const runXrTelemetryCase = async (cores: number, srcW: number, srcH: number) => {
      setGlobal('navigator', {
        userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0',
        hardwareConcurrency: cores,
        xr: {
          isSessionSupported: async (mode: string) => mode === 'immersive-vr',
          requestSession: async () => session,
        },
      });
      const gl = new MockWebGL2();
      const canvas = {
        clientWidth: 1280,
        clientHeight: 720,
        width: 1280,
        height: 720,
        getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
        addEventListener: () => {},
        removeEventListener: () => {},
        getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
      } as unknown as HTMLCanvasElement;
      let xrRaf: ((t: number, f: unknown) => void) | null = null;
      const baseLayer = {
        framebuffer: {},
        framebufferWidth: 2048,
        framebufferHeight: 1024,
        getViewport: (v: { eye: string }) =>
          v.eye === 'left'
            ? { x: 0, y: 0, width: 1024, height: 1024 }
            : { x: 1024, y: 0, width: 1024, height: 1024 },
      };
      const session = {
        visibilityState: 'visible',
        renderState: { baseLayer: null as unknown },
        inputSources: [],
        updateRenderState: (s: { baseLayer?: unknown }) => {
          if (s.baseLayer) session.renderState.baseLayer = s.baseLayer;
        },
        requestReferenceSpace: async () => ({}),
        requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
          xrRaf = cb;
          return 1;
        },
        cancelAnimationFrame: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
        end: async () => {},
      };
      setGlobal(
        'XRWebGLLayer',
        class {
          constructor() {
            Object.assign(this, baseLayer);
          }
          static getNativeFramebufferScaleFactor(): number {
            return 1.0;
          }
        },
      );
      const renderer = new SpatialRenderer({
        canvas,
        previewMode: 'parallax',
        depthScale: 0.29,
        curvature: 0.0,
        convergence: 0.445,
        superResolution: 'gpu',
      });
      renderer.updateColorTexture({ width: srcW, height: srcH } as unknown as HTMLCanvasElement, srcW, srcH);
      renderer.updateDepthMap(new Uint8Array(64 * 36).fill(160), 64, 36);
      await renderer.enterXr('immersive-vr');
      const eyeProj = new Float32Array([1.2, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0]);
      const eyeMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const frame = {
        session,
        getViewerPose: () => ({
          transform: { position: { x: 0, y: 1.6, z: 0 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
          views: [
            {
              eye: 'left',
              projectionMatrix: eyeProj,
              transform: { position: { x: -0.032, y: 1.6, z: 0 }, inverse: { matrix: eyeMat } },
            },
            {
              eye: 'right',
              projectionMatrix: eyeProj,
              transform: { position: { x: 0.032, y: 1.6, z: 0 }, inverse: { matrix: eyeMat } },
            },
          ],
        }),
      };
      // Frame 1 initializes static HUD panel textures once; Frame 2 simulates a live 90Hz video
      // frame upload (`updateColorTexture`) and must emit ZERO steady-state `generateMipmap` flushes.
      xrRaf!(16, frame);
      renderer.updateColorTexture({ width: srcW, height: srcH } as unknown as HTMLCanvasElement, srcW, srcH);
      gl.drawCalls = [];
      gl.generateMipmapCalls = 0;
      xrRaf!(27, frame);
      const metrics = {
        mipmaps: gl.generateMipmapCalls,
        easu: gl.drawCalls.filter((c) => c.program === 'easu').length,
        inpaint: gl.drawCalls.filter((c) => c.program === 'inpaint').length,
        screen: gl.drawCalls.filter((c) => c.program === 'screen').length,
      };
      return { metrics, renderer, gl, frame, xrRaf: xrRaf! };
    };

    // High-tier 1080p WebXR frame: 0 mipmap flushes, 0 EASU, 2 inpaint, 6 screen draws (3 per eye).
    const hi1080 = await runXrTelemetryCase(8, 1920, 1080);
    expect(hi1080.metrics.mipmaps).toBe(0);
    expect(hi1080.metrics.easu).toBe(0);
    expect(hi1080.metrics.inpaint).toBe(2);
    expect(hi1080.metrics.screen).toBe(6);
    hi1080.renderer.dispose();

    // High-tier 480p WebXR frame + runtime thermal downgrade/recovery.
    const hi480 = await runXrTelemetryCase(8, 854, 480);
    expect(hi480.metrics.mipmaps).toBe(0);
    expect(hi480.metrics.easu).toBe(1);
    expect(hi480.metrics.inpaint).toBe(2);
    expect(hi480.metrics.screen).toBe(6);

    // Sustained over-budget 18ms XR frames step activeTier down to 'low', shedding EASU & viewport
    // scale while preserving anti-tear structural passes (2-pass inpaint, 2-pass Layer 1, R16F JBU).
    let ts = 38;
    for (let i = 0; i < 32; i++) {
      ts += 18;
      hi480.xrRaf(ts, hi480.frame);
    }
    const throttled = hi480.renderer.getActiveRenderState();
    expect(throttled.activeTier).toBe('low');
    expect(throttled.activeSrPasses).toBe(1);
    expect(throttled.activeLayer1Passes).toBe(2);
    expect(throttled.activeInpaintPasses).toBe(2);
    expect(throttled.activeJbuFastMode).toBe(false);
    expect(throttled.preferDepth8).toBe(false);
    expect(throttled.activeXrViewportScale).toBeLessThanOrEqual(0.75);
    hi480.renderer.updateColorTexture({ width: 854, height: 480 } as unknown as HTMLCanvasElement, 854, 480);
    hi480.gl.drawCalls = [];
    ts += 18;
    hi480.xrRaf(ts, hi480.frame);
    expect(hi480.gl.drawCalls.filter((c) => c.program === 'easu').length).toBe(0);
    expect(hi480.gl.drawCalls.filter((c) => c.program === 'inpaint').length).toBe(2);
    expect(hi480.gl.drawCalls.filter((c) => c.program === 'screen').length).toBe(6);

    // Sustained under-budget 8.5ms XR frames recover cleanly back to 'high'.
    for (let i = 0; i < 120; i++) {
      ts += 8.5;
      hi480.xrRaf(ts, hi480.frame);
    }
    const recovered = hi480.renderer.getActiveRenderState();
    expect(recovered.activeTier).toBe('high');
    expect(recovered.activeXrViewportScale).toBe(1.0);
    hi480.renderer.dispose();

    // Balanced 6-core 480p WebXR frame: 0 mipmap flushes, 0 EASU, 1 inpaint pass, 4 screen draws.
    const bal480 = await runXrTelemetryCase(6, 854, 480);
    expect(bal480.metrics.mipmaps).toBe(0);
    expect(bal480.metrics.easu).toBe(0);
    expect(bal480.metrics.inpaint).toBe(1);
    expect(bal480.metrics.screen).toBe(4);
    expect(bal480.gl.floatsByProgram.get('screen')?.uLowEndSr).toBe(2);
    expect(bal480.renderer.getActiveRenderState().activeXrViewportScale).toBe(0.78);
    // Crossfade inpaint throttling on balanced tier: small tick refreshes JBU while skipping inpaint.
    let fakeNow = 1000;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeNow);
    try {
      bal480.renderer.updateDepthMap(new Uint8Array(64 * 36).fill(180), 64, 36, 400);
      bal480.xrRaf(38, bal480.frame);
      fakeNow += 36;
      bal480.gl.drawCalls = [];
      bal480.xrRaf(49, bal480.frame);
      expect(bal480.gl.drawCalls.filter((c) => c.program === 'jbu').length).toBe(1);
      expect(bal480.gl.drawCalls.filter((c) => c.program === 'inpaint').length).toBe(0);
    } finally {
      nowSpy.mockRestore();
    }
    bal480.renderer.dispose();

    // Low-end 4-core 480p WebXR frame: 0 mipmap flushes, 0 flow, 0 EASU, 1 inpaint, 4 screen draws.
    const lo480 = await runXrTelemetryCase(4, 854, 480);
    lo480.renderer.captureDepthRefSnapshot();
    lo480.renderer.updateDepthMap(new Uint8Array(64 * 36).fill(170), 64, 36, 0, {
      commitRefSnapshot: true,
    });
    lo480.gl.drawCalls = [];
    lo480.xrRaf(40, lo480.frame);
    expect(lo480.metrics.mipmaps).toBe(0);
    expect(lo480.metrics.easu).toBe(0);
    expect(lo480.metrics.inpaint).toBe(1);
    expect(lo480.metrics.screen).toBe(4);
    expect(lo480.gl.drawCalls.filter((c) => c.program === 'flow').length).toBe(0);
    expect(lo480.gl.floatsByProgram.get('screen')?.uLowEndSr).toBe(2);
    expect(lo480.renderer.getActiveRenderState().activeEnableOpticalFlow).toBe(false);
    expect(lo480.renderer.getActiveRenderState().preferDepth8).toBe(true);
    expect(lo480.renderer.getActiveRenderState().activeXrViewportScale).toBe(0.68);
    // Verify low-tier ambient mood throttling skips intermediate envAmb FBO draws across consecutive frames.
    lo480.renderer.updateColorTexture({ width: 854, height: 480 } as unknown as HTMLCanvasElement, 854, 480);
    lo480.gl.drawCalls = [];
    lo480.xrRaf(51, lo480.frame);
    lo480.xrRaf(62, lo480.frame);
    lo480.xrRaf(73, lo480.frame);
    expect(lo480.gl.drawCalls.filter((c) => c.program === 'envAmb').length).toBeLessThan(3);
    lo480.renderer.dispose();
  });

  it('seeks video via controller stick left/right with repeat and hysteresis', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    let xrRaf: ((t: number, f: unknown) => void) | null = null;
    const thumbBtn = { pressed: false, value: 0 };
    const gamepad: {
      mapping: string;
      buttons: Array<{ pressed: boolean; value: number }>;
      axes: number[];
    } = {
      mapping: 'xr-standard',
      buttons: [
        { pressed: false, value: 0 },
        { pressed: false, value: 0 },
        { pressed: false, value: 0 },
        thumbBtn,
      ],
      axes: [0, 0, 0, 0],
    };
    const fakeSession = {
      visibilityState: 'visible',
      renderState: { baseLayer: null as unknown },
      inputSources: [{ targetRayMode: 'tracked-pointer', targetRaySpace: {}, gamepad }],
      updateRenderState: async (s: { baseLayer: unknown }) => {
        fakeSession.renderState.baseLayer = s.baseLayer;
      },
      requestReferenceSpace: async () => ({ addEventListener: () => {} }),
      addEventListener: () => {},
      requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
        xrRaf = cb;
        return 1;
      },
      end: async () => {},
    };
    class FakeLayer {
      public readonly framebuffer = { id: 'xr-fb-stick-seek' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport() {
        return { x: 0, y: 0, width: 1024, height: 1024 };
      }
    }
    setGlobal('XRWebGLLayer', FakeLayer);
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => true,
        requestSession: async () => fakeSession,
      },
    });

    const poses: Array<{ screenWorldPos: { x: number; y: number; z: number } }> = [];
    const actions: XrVideoAction[] = [];
    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.34,
      curvature: 0.1,
      convergence: 0.44,
      screenDistance: 2.8,
      onXrPoseUpdate: (p) => poses.push(p),
      onVideoAction: (a) => actions.push(a),
    });
    renderer.updateVideoHudState({
      hasVideo: true,
      paused: false,
      currentTime: 30,
      duration: 120,
      canSeek: true,
    });
    await renderer.enterXr('immersive-vr');

    const headFwd = { x: 0, y: 0, z: 0, w: 1 };
    const headRight90 = { x: 0, y: -Math.SQRT1_2, z: 0, w: Math.SQRT1_2 };
    const makeFrame = (headQuat = headFwd) => ({
      getViewerPose: () => ({
        transform: { position: { x: 0, y: 1.6, z: 0 }, orientation: headQuat },
        views: [
          {
            eye: 'left',
            projectionMatrix: new Float32Array(16),
            transform: {
              position: { x: 0, y: 1.6, z: 0 },
              orientation: headQuat,
              inverse: { matrix: new Float32Array(16) },
            },
          },
        ],
      }),
      getPose: () => null,
    });

    let fakeNow = 1000;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeNow);
    try {
      // Cold frame establishes anchor; advance past HUD auto-hide so HUD starts hidden.
      xrRaf!(fakeNow, makeFrame());
      fakeNow += XR_HUD_AUTO_HIDE_MS + 100;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toEqual([]);

      // 1. xr-standard thumbstick right emits +10s immediately, even while HUD was hidden.
      gamepad.axes = [0, 0, 0.85, 0];
      fakeNow += 16;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toEqual([{ type: 'seek-delta', deltaSeconds: XR_STICK_SEEK_CONSTANTS.stepSeconds }]);

      // 2. Sustained hold must NOT repeat before initialRepeatDelayMs (420ms),
      //    then auto-repeats once >= 420ms and again after repeatIntervalMs (220ms).
      fakeNow += 250;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(1);
      fakeNow += 200;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(2);
      fakeNow += 230;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(3);

      // 3. Hysteresis: lowering from 0.85 -> 0.40 stays latched without re-firing;
      //    returning below releaseThreshold (<0.30) re-arms next flick.
      gamepad.axes = [0, 0, 0.4, 0];
      fakeNow += 50;
      xrRaf!(fakeNow, makeFrame());
      gamepad.axes = [0, 0, 0.85, 0];
      fakeNow += 50;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(3);
      gamepad.axes = [0, 0, 0.1, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());
      gamepad.axes = [0, 0, 0.85, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(4);

      // Center stick before next check.
      gamepad.axes = [0, 0, 0, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());

      // 4. Thumbstick left emits -10s immediately.
      gamepad.axes = [0, 0, -0.85, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());
      expect(actions.at(-1)).toEqual({
        type: 'seek-delta',
        deltaSeconds: -XR_STICK_SEEK_CONSTANTS.stepSeconds,
      });
      gamepad.axes = [0, 0, 0, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());

      // 5. Vertical and diagonal deflections must NOT trigger horizontal seeks.
      const beforeGuardCount = actions.length;
      gamepad.axes = [0, 0, 0.65, 0.7];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());
      gamepad.axes = [0, 0, 0, -0.9];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(beforeGuardCount);

      // 6. xr-standard touchpad axes [0.9, 0, 0, 0] must NOT seek; 2-axis gamepad [0.85, 0] DOES seek.
      gamepad.axes = [0.9, 0, 0, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(beforeGuardCount);

      gamepad.axes = [0.85, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());
      expect(actions).toHaveLength(beforeGuardCount + 1);
      expect(actions.at(-1)).toEqual({ type: 'seek-delta', deltaSeconds: 10 });
      gamepad.axes = [0, 0, 0, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame());

      // 7. Thumbstick click while tilted right recenters instead of seeking.
      const countBeforeClick = actions.length;
      gamepad.axes = [0, 0, 0.85, 0];
      thumbBtn.pressed = true;
      thumbBtn.value = 1.0;
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame(headRight90));
      expect(actions).toHaveLength(countBeforeClick);
      expect(poses.at(-1)!.screenWorldPos.x).toBeGreaterThan(2.0);
      thumbBtn.pressed = false;
      thumbBtn.value = 0;
      gamepad.axes = [0, 0, 0, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame(headRight90));

      // 8. Image mode (hasVideo: false) must never emit seek actions from stick deflections.
      renderer.updateVideoHudState({
        hasVideo: false,
        paused: true,
        currentTime: 0,
        duration: 0,
        canSeek: false,
      });
      gamepad.axes = [0, 0, 0.85, 0];
      fakeNow += 20;
      xrRaf!(fakeNow, makeFrame(headRight90));
      expect(actions).toHaveLength(countBeforeClick);
    } finally {
      nowSpy.mockRestore();
    }
    renderer.dispose();
  });

  it('draws depth-tested cinema bezel before screen in immersive-vr and skips in AR and 2D', async () => {
    const gl = new MockWebGL2();
    const fakeCanvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;

    let xrRaf: ((t: number, f: unknown) => void) | null = null;
    const sessionEndListeners: Array<() => void> = [];
    const makeSession = () => {
      const s = {
        visibilityState: 'visible',
        renderState: { baseLayer: null as unknown },
        inputSources: [],
        updateRenderState: async (st: { baseLayer: unknown }) => {
          s.renderState.baseLayer = st.baseLayer;
        },
        requestReferenceSpace: async () => ({ addEventListener: () => {} }),
        addEventListener: (ev: string, cb: () => void) => {
          if (ev === 'end') sessionEndListeners.push(cb);
        },
        requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
          xrRaf = cb;
          return 1;
        },
        end: async () => {
          for (const cb of sessionEndListeners.splice(0)) cb();
        },
      };
      return s;
    };
    class FakeLayer {
      public readonly framebuffer = { id: 'xr-fb-bezel' };
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport() {
        return { x: 0, y: 0, width: 1024, height: 1024 };
      }
    }
    let nextSession = makeSession();
    setGlobal('XRWebGLLayer', FakeLayer);
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0',
      hardwareConcurrency: 8,
      xr: {
        isSessionSupported: async () => true,
        requestSession: async () => nextSession,
      },
    });
    const makeFrame = () => ({
      getViewerPose: () => ({
        transform: { position: { x: 0, y: 1.65, z: 0 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
        views: [
          {
            eye: 'left',
            projectionMatrix: new Float32Array(16),
            transform: {
              inverse: { matrix: new Float32Array(16) },
              position: { x: -0.0315, y: 1.65, z: 0 },
            },
          },
          {
            eye: 'right',
            projectionMatrix: new Float32Array(16),
            transform: {
              inverse: { matrix: new Float32Array(16) },
              position: { x: 0.0315, y: 1.65, z: 0 },
            },
          },
        ],
      }),
    });

    const renderer = new SpatialRenderer({
      canvas: fakeCanvas,
      previewMode: 'parallax',
      depthScale: 0.36,
      curvature: 0,
      convergence: 0.448,
      screenDistance: 2.7,
      vrEnvironment: 'ambient',
    });

    // 1. Must draw depth-tested bezel per eye AFTER Layer 0 screen and BEFORE Layer 1 screen in VR.
    await renderer.enterXr('immersive-vr');
    gl.drawCalls = [];
    xrRaf!(16, makeFrame());
    const progSeq = gl.drawCalls.map((c) => c.program);
    const bezelIndices = progSeq.flatMap((p, idx) => (p === 'bezel' ? [idx] : []));
    const bezelDraws = gl.drawCalls.filter((c) => c.program === 'bezel');
    expect(bezelDraws).toHaveLength(2);
    expect(bezelDraws[0].depthMask).toBe(true);
    expect(bezelDraws[1].depthMask).toBe(true);
    // Eye 0: env -> screen(Layer 0) -> bezel -> screen(Layer 1 core) -> screen(Layer 1 rim)
    expect(progSeq[bezelIndices[0] - 1]).toBe('screen');
    expect(progSeq[bezelIndices[0] + 1]).toBe('screen');
    // Eye 1: env -> screen(Layer 0) -> bezel -> screen(Layer 1 core) -> screen(Layer 1 rim)
    expect(progSeq[bezelIndices[1] - 1]).toBe('screen');
    expect(progSeq[bezelIndices[1] + 1]).toBe('screen');

    // 2. Must NOT draw bezel in desktop 2D preview.
    await nextSession.end();
    gl.drawCalls = [];
    (renderer as unknown as { renderDesktopFrame: () => void }).renderDesktopFrame();
    expect(gl.drawCalls.filter((c) => c.program === 'bezel')).toHaveLength(0);

    // 3. Must NOT draw bezel in immersive-ar passthrough.
    nextSession = makeSession();
    await renderer.enterXr('immersive-ar');
    gl.drawCalls = [];
    xrRaf!(32, makeFrame());
    expect(gl.drawCalls.filter((c) => c.program === 'bezel')).toHaveLength(0);
    renderer.dispose();
  });

  it('keeps high tier on steady 72Hz/80Hz VR sessions while still downgrading on 18ms overload', async () => {
    const runCadence = async (deltaMs: number, sessionFrameRate?: number) => {
      const gl = new MockWebGL2();
      const canvas = {
        clientWidth: 1280,
        clientHeight: 720,
        width: 1280,
        height: 720,
        getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
        addEventListener: () => {},
        removeEventListener: () => {},
        getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
      } as unknown as HTMLCanvasElement;
      let xrRaf: ((t: number, f: unknown) => void) | null = null;
      const session = {
        visibilityState: 'visible',
        frameRate: sessionFrameRate,
        renderState: { baseLayer: null as unknown },
        inputSources: [],
        updateRenderState: (s: { baseLayer?: unknown }) => {
          if (s.baseLayer) session.renderState.baseLayer = s.baseLayer;
        },
        requestReferenceSpace: async () => ({ addEventListener: () => {} }),
        requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
          xrRaf = cb;
          return 1;
        },
        addEventListener: () => {},
        end: async () => {},
      };
      class FakeLayer {
        public readonly framebuffer = {};
        static getNativeFramebufferScaleFactor(): number {
          return 1.0;
        }
        getViewport() {
          return { x: 0, y: 0, width: 1024, height: 1024 };
        }
      }
      setGlobal('XRWebGLLayer', FakeLayer);
      setGlobal('navigator', {
        userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0',
        hardwareConcurrency: 8,
        xr: { isSessionSupported: async () => true, requestSession: async () => session },
      });
      const eyeProj = new Float32Array([1.2, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0]);
      const eyeMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const frame = {
        getViewerPose: () => ({
          transform: { position: { x: 0, y: 1.6, z: 0 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
          views: [
            {
              eye: 'left',
              projectionMatrix: eyeProj,
              transform: { position: { x: -0.032, y: 1.6, z: 0 }, inverse: { matrix: eyeMat } },
            },
            {
              eye: 'right',
              projectionMatrix: eyeProj,
              transform: { position: { x: 0.032, y: 1.6, z: 0 }, inverse: { matrix: eyeMat } },
            },
          ],
        }),
      };
      const renderer = new SpatialRenderer({
        canvas,
        previewMode: 'parallax',
        depthScale: 0.36,
        curvature: 0,
        convergence: 0.445,
        superResolution: 'gpu',
      });
      await renderer.enterXr('immersive-vr');
      let ts = 16;
      for (let i = 0; i < 40; i++) {
        ts += deltaMs;
        xrRaf!(ts, frame);
      }
      const state = renderer.getActiveRenderState();
      if (deltaMs < 15) {
        for (let i = 0; i < 32; i++) {
          ts += 18;
          xrRaf!(ts, frame);
        }
        const overloaded = renderer.getActiveRenderState();
        renderer.dispose();
        return { steady: state, overloaded };
      }
      renderer.dispose();
      return { steady: state, overloaded: state };
    };

    // Assert severe 18ms overload cuts fill rate while preserving anti-tear structural passes.
    const assertOverloadPreservesAntiTear = (ov: ReturnType<SpatialRenderer['getActiveRenderState']>) => {
      expect(ov.activeTier).toBe('low');
      expect(ov.activeXrViewportScale).toBeLessThanOrEqual(0.75);
      expect(ov.activeSrPasses).toBe(1);
      expect(ov.activeLayer1Passes).toBe(2);
      expect(ov.activeInpaintPasses).toBe(2);
      expect(ov.activeJbuFastMode).toBe(false);
      expect(ov.preferDepth8).toBe(false);
      expect(ov.activeEnableOpticalFlow).toBe(false);
    };

    // 1. Explicit 72Hz session.frameRate stays in high tier cleanly across 40 frames.
    const hz72Explicit = await runCadence(13.89, 72);
    expect(hz72Explicit.steady.activeTier).toBe('high');
    expect(hz72Explicit.steady.activeLayer1Passes).toBe(2);
    expect(hz72Explicit.steady.activeXrViewportScale).toBe(1.0);
    expect(hz72Explicit.steady.activeJbuFastMode).toBe(false);
    assertOverloadPreservesAntiTear(hz72Explicit.overloaded);

    // 2. Implicit 72Hz (13.89ms VSync without session.frameRate) stays high, downgrades at 18ms.
    const hz72Implicit = await runCadence(13.89);
    expect(hz72Implicit.steady.activeTier).toBe('high');
    expect(hz72Implicit.steady.activeLayer1Passes).toBe(2);
    expect(hz72Implicit.steady.activeXrViewportScale).toBe(1.0);
    assertOverloadPreservesAntiTear(hz72Implicit.overloaded);

    // 3. Implicit 80Hz (12.5ms VSync without session.frameRate) stays high, downgrades at 18ms.
    const hz80Implicit = await runCadence(12.5);
    expect(hz80Implicit.steady.activeTier).toBe('high');
    expect(hz80Implicit.steady.activeLayer1Passes).toBe(2);
    expect(hz80Implicit.steady.activeXrViewportScale).toBe(1.0);
    assertOverloadPreservesAntiTear(hz80Implicit.overloaded);

    // 4. High-refresh 120Hz & 144Hz headsets at 90fps (11.1ms) use 90Hz floor and keep 'high' tier.
    const hz120At90fps = await runCadence(11.1, 120);
    expect(hz120At90fps.steady.activeTier).toBe('high');
    expect(hz120At90fps.steady.activeLayer1Passes).toBe(2);
    expect(hz120At90fps.steady.activeXrViewportScale).toBe(1.0);
    expect(hz120At90fps.steady.activeEnableOpticalFlow).toBe(true);

    const hz144At90fps = await runCadence(11.1, 144);
    expect(hz144At90fps.steady.activeTier).toBe('high');
    expect(hz144At90fps.steady.activeLayer1Passes).toBe(2);
    expect(hz144At90fps.steady.activeXrViewportScale).toBe(1.0);

    // 5. High-tier mild thermal throttle (12.2ms) drops to 'balanced' without disabling anti-tear stages.
    const mildThermal = await runCadence(12.2, 120);
    expect(mildThermal.steady.activeTier).toBe('balanced');
    expect(mildThermal.steady.activeSrPasses).toBe(1);
    expect(mildThermal.steady.activeXrViewportScale).toBe(0.85);
    expect(mildThermal.steady.activeLayer1Passes).toBe(2);
    expect(mildThermal.steady.activeJbuFastMode).toBe(false);
    expect(mildThermal.steady.activeInpaintPasses).toBe(2);
    expect(mildThermal.steady.activeEnableOpticalFlow).toBe(true);

    // 6. 144Hz headset running at steady 72Hz half-rate (13.89ms) locks cadence & stays 'high',
    //    while genuine 18ms overload still drops to 'low' while keeping anti-tear passes intact.
    const hz144At72HalfRate = await runCadence(13.89, 144);
    expect(hz144At72HalfRate.steady.activeTier).toBe('high');
    expect(hz144At72HalfRate.steady.activeLayer1Passes).toBe(2);
    expect(hz144At72HalfRate.steady.activeXrViewportScale).toBe(1.0);
    assertOverloadPreservesAntiTear(hz144At72HalfRate.overloaded);
  });

  it('expires flow, syncs thermal inpaint, and flags pre-dispatch cuts', async () => {
    const gl = new MockWebGL2();
    const canvas = {
      clientWidth: 1280,
      clientHeight: 720,
      width: 1280,
      height: 720,
      getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
      addEventListener: () => {},
      removeEventListener: () => {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    } as unknown as HTMLCanvasElement;
    let xrRaf: ((t: number, f: unknown) => void) | null = null;
    const session = {
      visibilityState: 'visible',
      frameRate: 90,
      renderState: { baseLayer: null as unknown },
      inputSources: [],
      updateRenderState: (s: { baseLayer?: unknown }) => {
        if (s.baseLayer) session.renderState.baseLayer = s.baseLayer;
      },
      requestReferenceSpace: async () => ({ addEventListener: () => {} }),
      requestAnimationFrame: (cb: (t: number, f: unknown) => void) => {
        xrRaf = cb;
        return 1;
      },
      addEventListener: () => {},
      end: async () => {},
    };
    class FakeLayer {
      public readonly framebuffer = {};
      static getNativeFramebufferScaleFactor(): number {
        return 1.0;
      }
      getViewport() {
        return { x: 0, y: 0, width: 1024, height: 1024 };
      }
    }
    setGlobal('XRWebGLLayer', FakeLayer);
    setGlobal('navigator', {
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0',
      hardwareConcurrency: 8,
      xr: { isSessionSupported: async () => true, requestSession: async () => session },
    });
    const eyeProj = new Float32Array([1.2, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0]);
    const eyeMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const frame = {
      getViewerPose: () => ({
        transform: { position: { x: 0, y: 1.6, z: 0 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
        views: [
          {
            eye: 'left',
            projectionMatrix: eyeProj,
            transform: { position: { x: -0.032, y: 1.6, z: 0 }, inverse: { matrix: eyeMat } },
          },
          {
            eye: 'right',
            projectionMatrix: eyeProj,
            transform: { position: { x: 0.032, y: 1.6, z: 0 }, inverse: { matrix: eyeMat } },
          },
        ],
      }),
    };

    let fakeNowMs = 1000;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeNowMs);
    const renderer = new SpatialRenderer({
      canvas,
      previewMode: 'parallax',
      depthScale: 0.36,
      curvature: 0,
      convergence: 0.445,
      superResolution: 'gpu',
    });
    await renderer.enterXr('immersive-vr');
    renderer.updateColorTexture({ width: 640, height: 360 } as unknown as TexImageSource, 640, 360);
    renderer.captureDepthRefSnapshot();
    const depth = new Uint8Array(64).fill(140);
    renderer.updateDepthMap(depth, 8, 8, 0, { commitRefSnapshot: true });

    // 1. Fresh optical flow reference enables uHasFlow = 1.0 on initial frame.
    let xrTs = 16;
    xrRaf!(xrTs, frame);
    expect(gl.floatsByProgram.get('jbu')?.uHasFlow).toBe(1.0);

    // 2. Advancing past maxFlowRefAgeMs forces JBU refresh & resets uHasFlow = 0.0 automatically.
    const jbuCallsBeforeExpiry = gl.drawCalls.filter((c) => c.program === 'jbu').length;
    fakeNowMs += OPTICAL_FLOW_CONSTANTS.maxFlowRefAgeMs + 25;
    xrTs += 11.1;
    xrRaf!(xrTs, frame);
    expect(gl.drawCalls.filter((c) => c.program === 'jbu').length).toBe(jbuCallsBeforeExpiry + 1);
    expect(gl.floatsByProgram.get('jbu')?.uHasFlow).toBe(0.0);

    // 3. Explicit invalidateFlowRef() disables active uHasFlow immediately.
    renderer.captureDepthRefSnapshot();
    renderer.updateDepthMap(depth, 8, 8, 0, { commitRefSnapshot: true });
    xrTs += 11.1;
    xrRaf!(xrTs, frame);
    expect(gl.floatsByProgram.get('jbu')?.uHasFlow).toBe(1.0);
    renderer.invalidateFlowRef();
    xrTs += 11.1;
    xrRaf!(xrTs, frame);
    expect(gl.floatsByProgram.get('jbu')?.uHasFlow).toBe(0.0);

    // 4. mildHighThermal (activeTier === 'balanced', activeInpaintPasses === 2) syncs Layer 0
    //    2-pass BG_INPAINT on every tiny crossfade step (< 0.14) without freezing behind Layer 1.
    for (let i = 0; i < 20; i++) {
      xrTs += 12.2;
      xrRaf!(xrTs, frame);
    }
    expect(renderer.getActiveRenderState().activeTier).toBe('balanced');
    expect(renderer.getActiveRenderState().activeInpaintPasses).toBe(2);
    renderer.updateDepthMap(new Uint8Array(64).fill(156), 8, 8, 70);
    const inpaintBefore = gl.drawCalls.filter((c) => c.program === 'inpaint').length;
    fakeNowMs += 20;
    xrTs += 12.2;
    xrRaf!(xrTs, frame);
    const inpaintAfterStep1 = gl.drawCalls.filter((c) => c.program === 'inpaint').length;
    expect(inpaintAfterStep1 - inpaintBefore).toBe(2);
    fakeNowMs += 15;
    xrTs += 12.2;
    xrRaf!(xrTs, frame);
    const inpaintAfterStep2 = gl.drawCalls.filter((c) => c.program === 'inpaint').length;
    expect(inpaintAfterStep2 - inpaintAfterStep1).toBe(2);

    // 5. Pre-dispatch RGB hard scene cut detection triggers on Scene A -> B, not mild pan.
    const pxCount = 64 * 36;
    const sceneA = new Uint8Array(pxCount * 3);
    const scenePan = new Uint8Array(pxCount * 3);
    const sceneB = new Uint8Array(pxCount * 3);
    for (let i = 0; i < pxCount; i++) {
      sceneA[i * 3] = 20;
      sceneA[i * 3 + 1] = 35;
      sceneA[i * 3 + 2] = 60;
      scenePan[i * 3] = 38;
      scenePan[i * 3 + 1] = 48;
      scenePan[i * 3 + 2] = 74;
      sceneB[i * 3] = 220;
      sceneB[i * 3 + 1] = 200;
      sceneB[i * 3 + 2] = 185;
    }
    const panStats = computeRgbSceneStats(scenePan, sceneA);
    expect(
      panStats.meanDiff >= TEMPORAL_SCENE_CUT_CONSTANTS.hardCutVisualDiffMin &&
        panStats.changedFrac >= TEMPORAL_SCENE_CUT_CONSTANTS.hardCutChangedFracMin,
    ).toBe(false);
    const cutStats = computeRgbSceneStats(sceneB, sceneA);
    expect(
      cutStats.meanDiff >= TEMPORAL_SCENE_CUT_CONSTANTS.hardCutVisualDiffMin &&
        cutStats.changedFrac >= TEMPORAL_SCENE_CUT_CONSTANTS.hardCutChangedFracMin,
    ).toBe(true);

    nowSpy.mockRestore();
    renderer.dispose();
  });
});
