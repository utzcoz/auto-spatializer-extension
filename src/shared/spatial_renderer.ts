import {
  computeOptimalMeshGrid,
  computeSafeXrScaleFactor,
  getPlatformRuntimeInfo,
  selectPreferredXrMode,
  type XrSessionMode,
} from './platform_compat';
import type { NormalizedRect, PreviewMode } from './types';
import {
  applyVrComfortBounds,
  buildAnchorModelMatrix,
  computeAnchorFromViewerTransform,
  computeComfortableScreenSize,
  forwardDirectionFromQuat,
  intersectRayWithAnchoredPanel,
  type LocalPanelBounds,
  type VrAnchor,
} from './vr_comfort';

const DESKTOP_Z = -2.35;
const BACKDROP_RGB = [0.032, 0.048, 0.092] as const;

const RECENTER_PANEL: LocalPanelBounds = {
  x: -0.33,
  y: -0.82,
  z: -2.05,
  width: 0.56,
  height: 0.14,
};

const EXIT_PANEL: LocalPanelBounds = {
  x: 0.33,
  y: -0.82,
  z: -2.05,
  width: 0.56,
  height: 0.14,
};

const SCREEN_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aUv;

uniform sampler2D uDepthTex;
uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
uniform vec2 uScreenSize;
uniform vec2 uDepthTexel;
uniform vec4 uCropRect;
uniform float uScreenZ;
uniform float uDepthScale;
uniform float uConvergence;
uniform float uCurvature;
uniform float uPopOutScale;
uniform float uEdgeFeather;
uniform float uDepthBlend;

out vec2 vTexUv;
out vec2 vMeshUv;

float sampleGaussianDepth(vec2 uv) {
  vec2 tx = uDepthTexel;
  float sum = 0.0;
  sum += texture(uDepthTex, uv + vec2(-tx.x, -tx.y)).r * 0.075;
  sum += texture(uDepthTex, uv + vec2(0.0,   -tx.y)).r * 0.125;
  sum += texture(uDepthTex, uv + vec2(tx.x,  -tx.y)).r * 0.075;
  sum += texture(uDepthTex, uv + vec2(-tx.x,  0.0)).r  * 0.125;
  sum += texture(uDepthTex, uv).r                      * 0.200;
  sum += texture(uDepthTex, uv + vec2(tx.x,   0.0)).r  * 0.125;
  sum += texture(uDepthTex, uv + vec2(-tx.x,  tx.y)).r * 0.075;
  sum += texture(uDepthTex, uv + vec2(0.0,    tx.y)).r * 0.125;
  sum += texture(uDepthTex, uv + vec2(tx.x,   tx.y)).r * 0.075;
  return sum;
}

void main() {
  float rawDepth = sampleGaussianDepth(aUv);
  float disp = (rawDepth - uConvergence) * uDepthScale;
  if (disp > 0.0) {
    disp *= uPopOutScale;
  }

  // Taper displacement smoothly to 0 at borders so edges sit flush on the
  // stereo window (prevents double-vision stereo window violations).
  float fx = smoothstep(0.0, uEdgeFeather, aUv.x) *
             smoothstep(0.0, uEdgeFeather, 1.0 - aUv.x);
  float fy = smoothstep(0.0, uEdgeFeather, aUv.y) *
             smoothstep(0.0, uEdgeFeather, 1.0 - aUv.y);
  disp *= fx * fy * uDepthBlend;

  float centeredX = aUv.x - 0.5;
  float centeredY = 0.5 - aUv.y;
  float curveZ = uCurvature * (centeredX * centeredX) * 0.95;

  vec3 localPos = vec3(
    centeredX * uScreenSize.x,
    centeredY * uScreenSize.y - 0.04,
    uScreenZ + curveZ + disp
  );

  vTexUv = uCropRect.xy + aUv * uCropRect.zw;
  vMeshUv = aUv;
  gl_Position = uProj * uView * uModel * vec4(localPos, 1.0);
}
`;

const SCREEN_FRAG = `#version 300 es
precision highp float;

in vec2 vTexUv;
in vec2 vMeshUv;
uniform sampler2D uColorTex;
uniform vec3 uBackdropColor;
uniform float uPortalFeather;
uniform float uArPassthrough;
out vec4 outColor;

void main() {
  vec4 texel = texture(uColorTex, vTexUv);
  // Soft rounded portal feather around the screen boundary avoids harsh
  // rectangular stereo edges and glare inside VR headsets.
  vec2 q = abs(vMeshUv - 0.5) - (0.5 - vec2(uPortalFeather));
  float cornerDist = length(max(q, 0.0));
  float mask = 1.0 - smoothstep(uPortalFeather * 0.25, uPortalFeather, cornerDist);
  if (uArPassthrough > 0.5) {
    outColor = vec4(texel.rgb, mask);
  } else {
    outColor = vec4(mix(uBackdropColor, texel.rgb, mask), 1.0);
  }
}
`;

const PANEL_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
uniform vec3 uOffset;

out vec2 vUv;

void main() {
  vUv = aUv;
  vec3 pos = vec3(aPos.x + uOffset.x, aPos.y + uOffset.y, uOffset.z);
  gl_Position = uProj * uView * uModel * vec4(pos, 1.0);
}
`;

const PANEL_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uPanelTex;
uniform float uHighlight;
out vec4 outColor;

void main() {
  vec4 c = texture(uPanelTex, vUv);
  c.rgb = mix(c.rgb, vec3(1.0), uHighlight * 0.22);
  outColor = c;
}
`;

const FLOOR_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPosXZ;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;

out vec2 vXZ;

void main() {
  vXZ = aPosXZ;
  vec4 world = uModel * vec4(aPosXZ.x, -1.45, aPosXZ.y - 2.6, 1.0);
  gl_Position = uProj * uView * world;
}
`;

const FLOOR_FRAG = `#version 300 es
precision highp float;

in vec2 vXZ;
uniform vec3 uBackdropColor;
out vec4 outColor;

void main() {
  float dist = length(vXZ);
  float ring = smoothstep(0.95, 1.0, cos(dist * 5.0));
  float gridX = smoothstep(0.97, 1.0, abs(cos(vXZ.x * 2.2)));
  float gridZ = smoothstep(0.97, 1.0, abs(cos(vXZ.y * 2.2)));
  float pattern = max(ring * 0.7, max(gridX, gridZ) * 0.35);
  float fade = exp(-dist * 0.34);
  vec3 gridColor = mix(uBackdropColor, vec3(0.14, 0.24, 0.42), pattern * fade * 0.55);
  outColor = vec4(gridColor, 1.0);
}
`;

const RAY_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;

uniform mat4 uProj;
uniform mat4 uView;

void main() {
  gl_Position = uProj * uView * vec4(aPos, 1.0);
}
`;

const RAY_FRAG = `#version 300 es
precision highp float;

out vec4 outColor;

void main() {
  outColor = vec4(0.35, 0.82, 0.98, 0.9);
}
`;

const IDENTITY_MAT4 = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

export interface SpatialRendererOptions {
  canvas: HTMLCanvasElement;
  previewMode: PreviewMode;
  depthScale: number;
  curvature: number;
  convergence: number;
  comfortMode?: boolean;
  screenDistance?: number;
  cropRect?: NormalizedRect | null;
  onBeforeFrame?: () => void;
  onXrStateChange?: (inXr: boolean, message?: string) => void;
  onExitRequested?: () => void;
}

function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error('Failed to create WebGL shader');
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(info);
  }
  return shader;
}

function linkProgram(
  gl: WebGL2RenderingContext,
  vertSource: string,
  fragSource: string,
): WebGLProgram {
  const vert = compileShader(gl, gl.VERTEX_SHADER, vertSource);
  const frag = compileShader(gl, gl.FRAGMENT_SHADER, fragSource);
  const prog = gl.createProgram();
  if (!prog) {
    throw new Error('Failed to create WebGL program');
  }
  gl.attachShader(prog, vert);
  gl.attachShader(prog, frag);
  gl.linkProgram(prog);
  gl.deleteShader(vert);
  gl.deleteShader(frag);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'Unknown program link error';
    gl.deleteProgram(prog);
    throw new Error(info);
  }
  return prog;
}

function perspectiveMatrix(
  fovYRad: number,
  aspect: number,
  near: number,
  far: number,
): Float32Array {
  const f = 1 / Math.tan(fovYRad / 2);
  const nf = 1 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / Math.max(0.01, aspect);
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

/**
 * Keeps horizontal FOV wide enough to frame the full 16:9 spatial screen on
 * narrow desktop SBS viewports and portrait Android screens without clipping.
 */
function responsiveDesktopFovY(aspect: number): number {
  const baseFovY = Math.PI / 3.4;
  if (aspect >= 1.18) {
    return baseFovY;
  }
  const halfTan = Math.tan(baseFovY / 2) * (1.18 / Math.max(0.32, aspect));
  return Math.min(Math.PI * 0.62, 2 * Math.atan(halfTan));
}

function viewMatrixFromOrbit(
  eyeX: number,
  eyeY: number,
  yaw: number,
  pitch: number,
): Float32Array {
  const tx = 0;
  const ty = 0;
  const tz = DESKTOP_Z;
  const radius = Math.abs(DESKTOP_Z);
  const cx = tx + radius * Math.sin(yaw) + eyeX;
  const cy = ty + radius * Math.sin(pitch) + eyeY;
  const cz = tz + radius * Math.cos(yaw) * Math.cos(pitch);

  let zx = cx - tx;
  let zy = cy - ty;
  let zz = cz - tz;
  const zLen = Math.hypot(zx, zy, zz) || 1;
  zx /= zLen;
  zy /= zLen;
  zz /= zLen;

  let xx = zz;
  const xy = 0;
  let xz = -zx;
  const xLen = Math.hypot(xx, xy, xz) || 1;
  xx /= xLen;
  xz /= xLen;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * cx + xy * cy + xz * cz),
    -(yx * cx + yy * cy + yz * cz),
    -(zx * cx + zy * cy + zz * cz),
    1,
  ]);
}

function createButtonTexture(
  gl: WebGL2RenderingContext,
  label: string,
  fill: string,
  stroke: string,
): WebGLTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.roundRect(6, 6, 500, 116, 26);
    ctx.fill();
    ctx.lineWidth = 4;
    ctx.strokeStyle = stroke;
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 40px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, 256, 65);
  }
  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  return tex;
}

export class SpatialRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly screenProgram: WebGLProgram;
  private readonly panelProgram: WebGLProgram;
  private readonly floorProgram: WebGLProgram;
  private readonly rayProgram: WebGLProgram;

  private readonly screenVao: WebGLVertexArrayObject;
  private readonly panelVao: WebGLVertexArrayObject;
  private readonly floorVao: WebGLVertexArrayObject;
  private readonly rayVao: WebGLVertexArrayObject;
  private readonly rayVbo: WebGLBuffer;

  private readonly screenIndexCount: number;
  private readonly colorTex: WebGLTexture;
  private readonly depthTex: WebGLTexture;
  private readonly exitPanelTex: WebGLTexture;
  private readonly recenterPanelTex: WebGLTexture;

  private readonly uScreenProj: WebGLUniformLocation | null;
  private readonly uScreenView: WebGLUniformLocation | null;
  private readonly uScreenModel: WebGLUniformLocation | null;
  private readonly uScreenSize: WebGLUniformLocation | null;
  private readonly uDepthTexel: WebGLUniformLocation | null;
  private readonly uCropRect: WebGLUniformLocation | null;
  private readonly uScreenZ: WebGLUniformLocation | null;
  private readonly uDepthScale: WebGLUniformLocation | null;
  private readonly uConvergence: WebGLUniformLocation | null;
  private readonly uCurvature: WebGLUniformLocation | null;
  private readonly uPopOutScale: WebGLUniformLocation | null;
  private readonly uEdgeFeather: WebGLUniformLocation | null;
  private readonly uDepthBlend: WebGLUniformLocation | null;
  private readonly uPortalFeather: WebGLUniformLocation | null;
  private readonly uScreenBackdrop: WebGLUniformLocation | null;
  private readonly uArPassthrough: WebGLUniformLocation | null;
  private readonly uColorTexLoc: WebGLUniformLocation | null;
  private readonly uDepthTexLoc: WebGLUniformLocation | null;

  private readonly uPanelProj: WebGLUniformLocation | null;
  private readonly uPanelView: WebGLUniformLocation | null;
  private readonly uPanelModel: WebGLUniformLocation | null;
  private readonly uPanelOffset: WebGLUniformLocation | null;
  private readonly uPanelTexLoc: WebGLUniformLocation | null;
  private readonly uPanelHighlight: WebGLUniformLocation | null;

  private readonly uFloorProj: WebGLUniformLocation | null;
  private readonly uFloorView: WebGLUniformLocation | null;
  private readonly uFloorModel: WebGLUniformLocation | null;
  private readonly uFloorBackdrop: WebGLUniformLocation | null;

  private readonly uRayProj: WebGLUniformLocation | null;
  private readonly uRayView: WebGLUniformLocation | null;

  private previewMode: PreviewMode;
  private depthScale: number;
  private curvature: number;
  private convergence: number;
  private comfortMode: boolean;
  private screenDistance: number;
  private cropRect: NormalizedRect;

  private mediaAspect = 16 / 9;
  private firstDepthAtMs: number | null = null;
  private depthTexel = [1 / 252, 1 / 140];

  private yaw = 0;
  private pitch = 0;
  private targetYaw = 0;
  private targetPitch = 0;
  private isDragging = false;
  private activePointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;

  private readonly gridCols: number;
  private readonly gridRows: number;
  private rafId: number | null = null;
  private xrSession: XRSession | null = null;
  private xrMode: XrSessionMode | null = null;
  private xrRefSpace: XRReferenceSpace | null = null;
  private xrAnchor: VrAnchor | null = null;
  private hoverRecenter = false;
  private hoverExit = false;
  private controllerRays: Array<[number, number, number, number, number, number]> = [];
  private disposed = false;

  private readonly onBeforeFrame?: () => void;
  private readonly onXrStateChange?: (inXr: boolean, message?: string) => void;
  private readonly onExitRequested?: () => void;
  private readonly cleanupPointerListeners: () => void;

  constructor(options: SpatialRendererOptions) {
    this.canvas = options.canvas;
    this.previewMode = options.previewMode;
    this.depthScale = options.depthScale;
    this.curvature = options.curvature;
    this.convergence = options.convergence;
    this.comfortMode = options.comfortMode ?? true;
    this.screenDistance = options.screenDistance ?? 2.8;
    this.cropRect = options.cropRect ?? { x: 0, y: 0, width: 1, height: 1 };
    this.onBeforeFrame = options.onBeforeFrame;
    this.onXrStateChange = options.onXrStateChange;
    this.onExitRequested = options.onExitRequested;

    const { platform, hardwareConcurrency } = getPlatformRuntimeInfo();
    const grid = computeOptimalMeshGrid(platform, hardwareConcurrency);
    this.gridCols = grid.cols;
    this.gridRows = grid.rows;

    const gl =
      this.canvas.getContext('webgl2', {
        alpha: true,
        antialias: true,
        powerPreference: 'high-performance',
        xrCompatible: true,
      }) ??
      this.canvas.getContext('webgl2', {
        alpha: true,
        antialias: true,
      });
    if (!gl) {
      throw new Error('WebGL2 context unavailable');
    }
    this.gl = gl;

    this.screenProgram = linkProgram(gl, SCREEN_VERT, SCREEN_FRAG);
    this.panelProgram = linkProgram(gl, PANEL_VERT, PANEL_FRAG);
    this.floorProgram = linkProgram(gl, FLOOR_VERT, FLOOR_FRAG);
    this.rayProgram = linkProgram(gl, RAY_VERT, RAY_FRAG);

    this.uScreenProj = gl.getUniformLocation(this.screenProgram, 'uProj');
    this.uScreenView = gl.getUniformLocation(this.screenProgram, 'uView');
    this.uScreenModel = gl.getUniformLocation(this.screenProgram, 'uModel');
    this.uScreenSize = gl.getUniformLocation(this.screenProgram, 'uScreenSize');
    this.uDepthTexel = gl.getUniformLocation(this.screenProgram, 'uDepthTexel');
    this.uCropRect = gl.getUniformLocation(this.screenProgram, 'uCropRect');
    this.uScreenZ = gl.getUniformLocation(this.screenProgram, 'uScreenZ');
    this.uDepthScale = gl.getUniformLocation(this.screenProgram, 'uDepthScale');
    this.uConvergence = gl.getUniformLocation(this.screenProgram, 'uConvergence');
    this.uCurvature = gl.getUniformLocation(this.screenProgram, 'uCurvature');
    this.uPopOutScale = gl.getUniformLocation(this.screenProgram, 'uPopOutScale');
    this.uEdgeFeather = gl.getUniformLocation(this.screenProgram, 'uEdgeFeather');
    this.uDepthBlend = gl.getUniformLocation(this.screenProgram, 'uDepthBlend');
    this.uPortalFeather = gl.getUniformLocation(this.screenProgram, 'uPortalFeather');
    this.uScreenBackdrop = gl.getUniformLocation(this.screenProgram, 'uBackdropColor');
    this.uArPassthrough = gl.getUniformLocation(this.screenProgram, 'uArPassthrough');
    this.uColorTexLoc = gl.getUniformLocation(this.screenProgram, 'uColorTex');
    this.uDepthTexLoc = gl.getUniformLocation(this.screenProgram, 'uDepthTex');

    this.uPanelProj = gl.getUniformLocation(this.panelProgram, 'uProj');
    this.uPanelView = gl.getUniformLocation(this.panelProgram, 'uView');
    this.uPanelModel = gl.getUniformLocation(this.panelProgram, 'uModel');
    this.uPanelOffset = gl.getUniformLocation(this.panelProgram, 'uOffset');
    this.uPanelTexLoc = gl.getUniformLocation(this.panelProgram, 'uPanelTex');
    this.uPanelHighlight = gl.getUniformLocation(this.panelProgram, 'uHighlight');

    this.uFloorProj = gl.getUniformLocation(this.floorProgram, 'uProj');
    this.uFloorView = gl.getUniformLocation(this.floorProgram, 'uView');
    this.uFloorModel = gl.getUniformLocation(this.floorProgram, 'uModel');
    this.uFloorBackdrop = gl.getUniformLocation(this.floorProgram, 'uBackdropColor');

    this.uRayProj = gl.getUniformLocation(this.rayProgram, 'uProj');
    this.uRayView = gl.getUniformLocation(this.rayProgram, 'uView');

    const { vao, indexCount } = this.createScreenMesh(gl);
    this.screenVao = vao;
    this.screenIndexCount = indexCount;
    this.panelVao = this.createPanelMesh(gl, EXIT_PANEL.width, EXIT_PANEL.height);
    this.floorVao = this.createFloorMesh(gl);
    const { rayVao, rayVbo } = this.createRayMesh(gl);
    this.rayVao = rayVao;
    this.rayVbo = rayVbo;

    this.colorTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      2,
      2,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([15, 23, 42, 255, 15, 23, 42, 255, 15, 23, 42, 255, 15, 23, 42, 255]),
    );

    this.depthTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.R8,
      2,
      2,
      0,
      gl.RED,
      gl.UNSIGNED_BYTE,
      new Uint8Array([128, 128, 128, 128]),
    );

    this.recenterPanelTex = createButtonTexture(
      gl,
      'RECENTER',
      '#1e293b',
      '#94a3b8',
    );
    this.exitPanelTex = createButtonTexture(
      gl,
      'EXIT SPATIALIZE',
      '#b91c1c',
      '#fecaca',
    );

    this.cleanupPointerListeners = this.attachPointerOrbit();
    this.startDesktopLoop();
  }

  private createScreenMesh(gl: WebGL2RenderingContext): {
    vao: WebGLVertexArrayObject;
    indexCount: number;
  } {
    const cols = this.gridCols;
    const rows = this.gridRows;
    const vertCount = (cols + 1) * (rows + 1);
    const uvs = new Float32Array(vertCount * 2);
    let ptr = 0;
    for (let y = 0; y <= rows; y++) {
      const v = y / rows;
      for (let x = 0; x <= cols; x++) {
        uvs[ptr++] = x / cols;
        uvs[ptr++] = v;
      }
    }

    const indices = new Uint16Array(cols * rows * 6);
    let iPtr = 0;
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const i0 = y * (cols + 1) + x;
        const i1 = i0 + 1;
        const i2 = i0 + (cols + 1);
        const i3 = i2 + 1;
        indices[iPtr++] = i0;
        indices[iPtr++] = i2;
        indices[iPtr++] = i1;
        indices[iPtr++] = i1;
        indices[iPtr++] = i2;
        indices[iPtr++] = i3;
      }
    }

    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);

    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const ebo = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    gl.bindVertexArray(null);
    return { vao, indexCount: indices.length };
  }

  private createPanelMesh(
    gl: WebGL2RenderingContext,
    width: number,
    height: number,
  ): WebGLVertexArrayObject {
    const hw = width / 2;
    const hh = height / 2;
    const verts = new Float32Array([
      -hw, -hh, 0, 1,
      hw, -hh, 1, 1,
      -hw, hh, 0, 0,
      hw, hh, 1, 0,
    ]);
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 8);
    gl.bindVertexArray(null);
    return vao;
  }

  private createFloorMesh(gl: WebGL2RenderingContext): WebGLVertexArrayObject {
    const r = 8.5;
    const verts = new Float32Array([
      -r, -r,
      r, -r,
      -r, r,
      r, r,
    ]);
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return vao;
  }

  private createRayMesh(gl: WebGL2RenderingContext): {
    rayVao: WebGLVertexArrayObject;
    rayVbo: WebGLBuffer;
  } {
    const rayVao = gl.createVertexArray()!;
    gl.bindVertexArray(rayVao);
    const rayVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, rayVbo);
    gl.bufferData(gl.ARRAY_BUFFER, 24, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return { rayVao, rayVbo };
  }

  private attachPointerOrbit(): () => void {
    const onDown = (e: PointerEvent) => {
      if (this.activePointerId !== null) {
        return;
      }
      this.activePointerId = e.pointerId;
      this.isDragging = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unsupported in emulated environments.
      }
    };
    const onMove = (e: PointerEvent) => {
      if (this.isDragging) {
        if (this.activePointerId !== null && e.pointerId !== this.activePointerId) {
          return;
        }
        const dx = e.clientX - this.lastPointerX;
        const dy = e.clientY - this.lastPointerY;
        this.lastPointerX = e.clientX;
        this.lastPointerY = e.clientY;
        this.targetYaw = Math.max(-0.28, Math.min(0.28, this.targetYaw + dx * 0.0022));
        this.targetPitch = Math.max(-0.18, Math.min(0.18, this.targetPitch - dy * 0.0022));
      } else if (e.pointerType === 'mouse' || !e.pointerType) {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const nx = (e.clientX - rect.left) / rect.width - 0.5;
          const ny = (e.clientY - rect.top) / rect.height - 0.5;
          this.targetYaw = nx * 0.12;
          this.targetPitch = -ny * 0.08;
        }
      }
    };
    const onUp = (e: PointerEvent) => {
      if (this.activePointerId === null || e.pointerId === this.activePointerId) {
        this.isDragging = false;
        this.activePointerId = null;
        try {
          if (this.canvas.hasPointerCapture(e.pointerId)) {
            this.canvas.releasePointerCapture(e.pointerId);
          }
        } catch {
          // Ignore release failures.
        }
      }
    };
    this.canvas.addEventListener('pointerdown', onDown);
    this.canvas.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
    return () => {
      this.canvas.removeEventListener('pointerdown', onDown);
      this.canvas.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
    };
  }

  public updateColorTexture(
    source: TexImageSource,
    width: number,
    height: number,
  ): void {
    if (this.disposed || width <= 0 || height <= 0) {
      return;
    }
    const croppedW = width * this.cropRect.width;
    const croppedH = height * this.cropRect.height;
    this.mediaAspect = Math.max(0.25, Math.min(4, croppedW / Math.max(1, croppedH)));

    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  }

  public updateDepthMap(depth: Uint8Array, width: number, height: number): void {
    if (this.disposed || width <= 0 || height <= 0) {
      return;
    }
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.R8,
      width,
      height,
      0,
      gl.RED,
      gl.UNSIGNED_BYTE,
      depth,
    );
    this.depthTexel = [1 / width, 1 / height];
    if (this.firstDepthAtMs === null) {
      this.firstDepthAtMs = performance.now();
    }
  }

  public setParams(params: {
    previewMode?: PreviewMode;
    depthScale?: number;
    curvature?: number;
    convergence?: number;
    comfortMode?: boolean;
    screenDistance?: number;
    cropRect?: NormalizedRect;
  }): void {
    if (params.previewMode !== undefined) this.previewMode = params.previewMode;
    if (params.depthScale !== undefined) this.depthScale = params.depthScale;
    if (params.curvature !== undefined) this.curvature = params.curvature;
    if (params.convergence !== undefined) this.convergence = params.convergence;
    if (params.comfortMode !== undefined) this.comfortMode = params.comfortMode;
    if (params.screenDistance !== undefined) this.screenDistance = params.screenDistance;
    if (params.cropRect !== undefined) this.cropRect = params.cropRect;
  }

  public recenter(): void {
    this.xrAnchor = null;
  }

  public get isInXr(): boolean {
    return this.xrSession !== null;
  }

  /**
   * Probes `immersive-vr` (Linux/Windows OpenXR & Android XR/Quest/Cardboard) and falls
   * back to `immersive-ar` (Android ARCore Chrome) when VR is unavailable.
   */
  public static async detectBestXrMode(): Promise<XrSessionMode | null> {
    if (typeof navigator === 'undefined' || !('xr' in navigator) || !navigator.xr) {
      return null;
    }
    const vr = await navigator.xr.isSessionSupported('immersive-vr').catch(() => false);
    if (vr) {
      return selectPreferredXrMode({ vr: true, ar: false });
    }
    const ar = await navigator.xr.isSessionSupported('immersive-ar').catch(() => false);
    return selectPreferredXrMode({ vr: false, ar });
  }

  public async enterXr(): Promise<void> {
    if (this.disposed || this.xrSession) {
      return;
    }
    if (!('xr' in navigator) || !navigator.xr) {
      throw new Error('WebXR unavailable in this page context');
    }

    const mode = (await SpatialRenderer.detectBestXrMode()) ?? 'immersive-vr';
    if (typeof this.gl.makeXRCompatible === 'function') {
      try {
        await this.gl.makeXRCompatible();
      } catch (err) {
        if (this.gl.isContextLost()) {
          throw err;
        }
        console.warn('[AutoSpatializer] makeXRCompatible skipped on single-GPU/polyfill path:', err);
      }
    }

    let session: XRSession;
    try {
      session = await navigator.xr.requestSession(mode, {
        optionalFeatures: ['local-floor', 'bounded-floor'],
      });
    } catch {
      session = await navigator.xr.requestSession(mode);
    }

    this.xrSession = session;
    this.xrMode = mode;
    this.xrAnchor = null;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    const { platform } = getPlatformRuntimeInfo();
    const nativeScale =
      typeof XRWebGLLayer.getNativeFramebufferScaleFactor === 'function'
        ? XRWebGLLayer.getNativeFramebufferScaleFactor(session)
        : undefined;
    const scaleFactor = computeSafeXrScaleFactor(nativeScale, platform);

    const layer = new XRWebGLLayer(session, this.gl, {
      framebufferScaleFactor: scaleFactor,
      alpha: mode === 'immersive-ar',
    });
    await session.updateRenderState({ baseLayer: layer });

    try {
      this.xrRefSpace = await session.requestReferenceSpace('local-floor');
    } catch {
      try {
        this.xrRefSpace = await session.requestReferenceSpace('local');
      } catch {
        this.xrRefSpace = await session.requestReferenceSpace('viewer');
      }
    }

    session.addEventListener('select', (event) => {
      this.handleXrSelect(event);
    });
    session.addEventListener('end', () => {
      this.xrSession = null;
      this.xrMode = null;
      this.xrRefSpace = null;
      this.xrAnchor = null;
      this.hoverRecenter = false;
      this.hoverExit = false;
      this.controllerRays = [];
      this.onXrStateChange?.(false);
      if (!this.disposed) {
        this.startDesktopLoop();
      }
    });

    const modeLabel = mode === 'immersive-ar' ? 'AR' : 'VR';
    this.onXrStateChange?.(true, `WebXR ${modeLabel} session active`);
    session.requestAnimationFrame(this.onXrFrame);
  }

  public async exitXr(): Promise<void> {
    if (this.xrSession) {
      try {
        await this.xrSession.end();
      } catch {
        this.xrSession = null;
        this.xrMode = null;
      }
    }
  }

  private getButtonPanelsForDistance(): {
    recenter: LocalPanelBounds;
    exit: LocalPanelBounds;
  } {
    const z = -Math.min(2.2, Math.max(1.4, this.screenDistance * 0.76));
    return {
      recenter: { ...RECENTER_PANEL, z },
      exit: { ...EXIT_PANEL, z },
    };
  }

  private handleXrSelect(event: XRInputSourceEvent): void {
    if (!this.xrRefSpace || !this.xrAnchor) {
      return;
    }
    const pose = event.frame.getPose(
      event.inputSource.targetRaySpace,
      this.xrRefSpace,
    );
    if (!pose) {
      return;
    }
    const origin = pose.transform.position;
    const dir = forwardDirectionFromQuat(pose.transform.orientation);
    const panels = this.getButtonPanelsForDistance();

    const recenterHit = intersectRayWithAnchoredPanel(
      origin,
      dir,
      this.xrAnchor,
      panels.recenter,
    );
    if (recenterHit.hit) {
      this.recenter();
      return;
    }

    const exitHit = intersectRayWithAnchoredPanel(
      origin,
      dir,
      this.xrAnchor,
      panels.exit,
    );
    if (exitHit.hit) {
      void this.exitXr().finally(() => {
        this.onExitRequested?.();
      });
    }
  }

  private updateControllerInteractions(frame: XRFrame): void {
    this.hoverRecenter = false;
    this.hoverExit = false;
    this.controllerRays = [];

    if (!this.xrSession || !this.xrRefSpace || !this.xrAnchor) {
      return;
    }

    const panels = this.getButtonPanelsForDistance();
    const sources = (this.xrSession as unknown as {
      inputSources?: Iterable<XRInputSource>;
    }).inputSources;
    if (!sources) {
      return;
    }

    for (const source of sources) {
      const pose = frame.getPose(source.targetRaySpace, this.xrRefSpace);
      if (!pose) {
        continue;
      }
      const o = pose.transform.position;
      const d = forwardDirectionFromQuat(pose.transform.orientation);

      let rayLength = 2.6;
      const rHit = intersectRayWithAnchoredPanel(o, d, this.xrAnchor, panels.recenter);
      const eHit = intersectRayWithAnchoredPanel(o, d, this.xrAnchor, panels.exit);
      if (rHit.hit) {
        this.hoverRecenter = true;
        rayLength = Math.min(rayLength, rHit.t);
      }
      if (eHit.hit) {
        this.hoverExit = true;
        rayLength = Math.min(rayLength, eHit.t);
      }

      if (source.targetRayMode !== 'gaze') {
        this.controllerRays.push([
          o.x,
          o.y,
          o.z,
          o.x + d.x * rayLength,
          o.y + d.y * rayLength,
          o.z + d.z * rayLength,
        ]);
      }
    }
  }

  private onXrFrame = (_time: number, frame: XRFrame): void => {
    if (this.disposed || !this.xrSession || !this.xrRefSpace) {
      return;
    }
    this.xrSession.requestAnimationFrame(this.onXrFrame);
    this.onBeforeFrame?.();

    const pose = frame.getViewerPose(this.xrRefSpace);
    const baseLayer = this.xrSession.renderState.baseLayer;
    if (!pose || !baseLayer) {
      return;
    }

    if (!this.xrAnchor) {
      this.xrAnchor = computeAnchorFromViewerTransform(
        pose.transform.position,
        pose.transform.orientation,
      );
    }

    this.updateControllerInteractions(frame);
    const modelMatrix = buildAnchorModelMatrix(this.xrAnchor);

    const isArPassthrough = this.xrMode === 'immersive-ar';
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, baseLayer.framebuffer);
    if (isArPassthrough) {
      gl.clearColor(0, 0, 0, 0);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    } else {
      gl.clearColor(BACKDROP_RGB[0], BACKDROP_RGB[1], BACKDROP_RGB[2], 1.0);
      gl.disable(gl.BLEND);
    }
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    for (const view of pose.views) {
      const vp = baseLayer.getViewport(view);
      if (!vp) {
        continue;
      }
      gl.viewport(vp.x, vp.y, vp.width, vp.height);
      this.drawScene(
        view.projectionMatrix,
        view.transform.inverse.matrix,
        modelMatrix,
        true,
        isArPassthrough,
      );
    }
  };

  private startDesktopLoop(): void {
    const tick = () => {
      if (this.disposed || this.xrSession) {
        return;
      }
      this.rafId = requestAnimationFrame(tick);
      this.onBeforeFrame?.();

      this.yaw += (this.targetYaw - this.yaw) * 0.12;
      this.pitch += (this.targetPitch - this.pitch) * 0.12;
      this.renderDesktopFrame();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private renderDesktopFrame(): void {
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.BLEND);
    gl.colorMask(true, true, true, true);
    gl.clearColor(BACKDROP_RGB[0], BACKDROP_RGB[1], BACKDROP_RGB[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const ipdHalf = 0.031;
    if (this.previewMode === 'sbs') {
      const halfW = Math.floor(w / 2);
      const sbsAspect = halfW / Math.max(1, h);
      const proj = perspectiveMatrix(responsiveDesktopFovY(sbsAspect), sbsAspect, 0.05, 50);
      gl.viewport(0, 0, halfW, h);
      this.drawScene(proj, viewMatrixFromOrbit(-ipdHalf, 0, this.yaw, this.pitch), IDENTITY_MAT4, false);
      gl.viewport(halfW, 0, w - halfW, h);
      this.drawScene(proj, viewMatrixFromOrbit(ipdHalf, 0, this.yaw, this.pitch), IDENTITY_MAT4, false);
    } else if (this.previewMode === 'anaglyph') {
      const anaAspect = w / Math.max(1, h);
      const proj = perspectiveMatrix(responsiveDesktopFovY(anaAspect), anaAspect, 0.05, 50);
      gl.viewport(0, 0, w, h);
      gl.colorMask(true, false, false, true);
      this.drawScene(proj, viewMatrixFromOrbit(-ipdHalf, 0, this.yaw, this.pitch), IDENTITY_MAT4, false);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.colorMask(false, true, true, true);
      this.drawScene(proj, viewMatrixFromOrbit(ipdHalf, 0, this.yaw, this.pitch), IDENTITY_MAT4, false);
      gl.colorMask(true, true, true, true);
    } else {
      const monoAspect = w / Math.max(1, h);
      const proj = perspectiveMatrix(responsiveDesktopFovY(monoAspect), monoAspect, 0.05, 50);
      gl.viewport(0, 0, w, h);
      this.drawScene(proj, viewMatrixFromOrbit(0, 0, this.yaw, this.pitch), IDENTITY_MAT4, false);
    }
  }

  private drawScene(
    proj: Float32Array,
    view: Float32Array,
    model: Float32Array,
    isXr: boolean,
    isArPassthrough = false,
  ): void {
    const gl = this.gl;
    const distance = isXr ? this.screenDistance : Math.abs(DESKTOP_Z);
    const screenSize = computeComfortableScreenSize(this.mediaAspect, distance);

    const bounds = applyVrComfortBounds({
      depthScale: this.depthScale,
      convergence: this.convergence,
      curvature: this.curvature,
      comfortMode: this.comfortMode,
    });

    const depthBlend =
      this.firstDepthAtMs === null
        ? 0
        : Math.min(1, (performance.now() - this.firstDepthAtMs) / 420);

    if (isXr && !isArPassthrough) {
      // Grounded theater horizon floor helps prevent vestibular disorientation.
      gl.useProgram(this.floorProgram);
      gl.bindVertexArray(this.floorVao);
      gl.uniformMatrix4fv(this.uFloorProj, false, proj);
      gl.uniformMatrix4fv(this.uFloorView, false, view);
      gl.uniformMatrix4fv(this.uFloorModel, false, model);
      gl.uniform3f(this.uFloorBackdrop, BACKDROP_RGB[0], BACKDROP_RGB[1], BACKDROP_RGB[2]);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    gl.useProgram(this.screenProgram);
    gl.bindVertexArray(this.screenVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.uniform1i(this.uColorTexLoc, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.uniform1i(this.uDepthTexLoc, 1);

    gl.uniformMatrix4fv(this.uScreenProj, false, proj);
    gl.uniformMatrix4fv(this.uScreenView, false, view);
    gl.uniformMatrix4fv(this.uScreenModel, false, model);
    gl.uniform2f(this.uScreenSize, screenSize.width, screenSize.height);
    gl.uniform2f(this.uDepthTexel, this.depthTexel[0], this.depthTexel[1]);
    gl.uniform4f(
      this.uCropRect,
      this.cropRect.x,
      this.cropRect.y,
      this.cropRect.width,
      this.cropRect.height,
    );
    gl.uniform1f(this.uScreenZ, -distance);
    gl.uniform1f(this.uDepthScale, bounds.depthScale);
    gl.uniform1f(this.uConvergence, bounds.convergence);
    gl.uniform1f(this.uCurvature, bounds.curvature);
    gl.uniform1f(this.uPopOutScale, bounds.popOutScale);
    gl.uniform1f(this.uEdgeFeather, bounds.edgeFeather);
    gl.uniform1f(this.uDepthBlend, depthBlend);
    gl.uniform1f(this.uPortalFeather, this.comfortMode ? 0.038 : 0.015);
    gl.uniform3f(this.uScreenBackdrop, BACKDROP_RGB[0], BACKDROP_RGB[1], BACKDROP_RGB[2]);
    gl.uniform1f(this.uArPassthrough, isArPassthrough ? 1 : 0);

    gl.drawElements(gl.TRIANGLES, this.screenIndexCount, gl.UNSIGNED_SHORT, 0);

    if (isXr) {
      const panels = this.getButtonPanelsForDistance();
      gl.useProgram(this.panelProgram);
      gl.bindVertexArray(this.panelVao);
      gl.uniformMatrix4fv(this.uPanelProj, false, proj);
      gl.uniformMatrix4fv(this.uPanelView, false, view);
      gl.uniformMatrix4fv(this.uPanelModel, false, model);

      // Draw RECENTER button
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.recenterPanelTex);
      gl.uniform1i(this.uPanelTexLoc, 0);
      gl.uniform3f(this.uPanelOffset, panels.recenter.x, panels.recenter.y, panels.recenter.z);
      gl.uniform1f(this.uPanelHighlight, this.hoverRecenter ? 1 : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // Draw EXIT SPATIALIZE button
      gl.bindTexture(gl.TEXTURE_2D, this.exitPanelTex);
      gl.uniform3f(this.uPanelOffset, panels.exit.x, panels.exit.y, panels.exit.z);
      gl.uniform1f(this.uPanelHighlight, this.hoverExit ? 1 : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      if (this.controllerRays.length > 0) {
        gl.useProgram(this.rayProgram);
        gl.bindVertexArray(this.rayVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.rayVbo);
        gl.uniformMatrix4fv(this.uRayProj, false, proj);
        gl.uniformMatrix4fv(this.uRayView, false, view);
        for (const ray of this.controllerRays) {
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(ray));
          gl.drawArrays(gl.LINES, 0, 2);
        }
      }
    }

    gl.bindVertexArray(null);
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.cleanupPointerListeners();
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.xrSession) {
      void this.xrSession.end().catch(() => {});
      this.xrSession = null;
    }
    const gl = this.gl;
    gl.deleteTexture(this.colorTex);
    gl.deleteTexture(this.depthTex);
    gl.deleteTexture(this.recenterPanelTex);
    gl.deleteTexture(this.exitPanelTex);
    gl.deleteVertexArray(this.screenVao);
    gl.deleteVertexArray(this.panelVao);
    gl.deleteVertexArray(this.floorVao);
    gl.deleteVertexArray(this.rayVao);
    gl.deleteBuffer(this.rayVbo);
    gl.deleteProgram(this.screenProgram);
    gl.deleteProgram(this.panelProgram);
    gl.deleteProgram(this.floorProgram);
    gl.deleteProgram(this.rayProgram);
  }
}
