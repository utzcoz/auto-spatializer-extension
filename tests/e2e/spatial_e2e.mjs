import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const DIST_DIR = path.join(ROOT_DIR, 'dist');
const MODELS_DIR = path.join(ROOT_DIR, 'models');
const TEST_PAGE = path.join(ROOT_DIR, 'tests', 'test_page.html');
const PROFILE_DIR = path.join(os.tmpdir(), `as-e2e-${Date.now()}-${process.pid}`);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function findChromeBinary() {
  const candidates = [];
  if (process.env.CHROME_BIN) {
    candidates.push(process.env.CHROME_BIN);
  }
  if (process.platform === 'win32') {
    const pf = process.env.ProgramFiles || 'C:\\Program Files';
    const pf86 = process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)';
    const localApp = process.env.LOCALAPPDATA || '';
    candidates.push(
      path.join(pf, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf86, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      localApp && path.join(localApp, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf, 'Chromium', 'Application', 'chrome.exe'),
      path.join(pf86, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
    );
  } else {
    candidates.push(
      '/usr/bin/google-chrome',
      '/usr/bin/google-chrome-stable',
      '/usr/bin/chromium',
      '/usr/bin/chromium-browser',
      '/snap/bin/chromium',
    );
  }
  for (const bin of candidates) {
    if (bin && fs.existsSync(bin)) {
      return bin;
    }
  }
  throw new Error(
    `Could not find Chrome/Chromium binary. Set CHROME_BIN. ` +
      `Checked: ${candidates.filter(Boolean).join(', ')}`,
  );
}

/**
 * Decodes an 8-bit RGB or RGBA PNG buffer from CDP `Page.captureScreenshot` into RGBA pixels
 * using Node's built-in `zlib` so no external image dependencies are needed.
 */
function decodePng(pngBuffer) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  assert(pngBuffer.subarray(0, 8).equals(sig), 'Invalid PNG signature');

  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatChunks = [];

  let offset = 8;
  while (offset + 12 <= pngBuffer.length) {
    const len = pngBuffer.readUInt32BE(offset);
    const type = pngBuffer.subarray(offset + 4, offset + 8).toString('ascii');
    const data = pngBuffer.subarray(offset + 8, offset + 8 + len);
    offset += 12 + len;

    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }

  assert.equal(bitDepth, 8, `Expected 8-bit PNG, got ${bitDepth}`);
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 0;
  assert(bpp > 0, `Unsupported PNG colorType ${colorType}`);

  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * bpp;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const prevRow = new Uint8Array(stride);
  const curRow = new Uint8Array(stride);

  function paeth(a, b, c) {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
  }

  let rawOff = 0;
  for (let y = 0; y < height; y++) {
    const filterType = raw[rawOff++];
    for (let x = 0; x < stride; x++) {
      const f = raw[rawOff++];
      const a = x >= bpp ? curRow[x - bpp] : 0;
      const b = prevRow[x];
      const c = x >= bpp ? prevRow[x - bpp] : 0;
      let val = f;
      if (filterType === 1) val = (f + a) & 0xff;
      else if (filterType === 2) val = (f + b) & 0xff;
      else if (filterType === 3) val = (f + ((a + b) >> 1)) & 0xff;
      else if (filterType === 4) val = (f + paeth(a, b, c)) & 0xff;
      curRow[x] = val;
    }
    for (let x = 0; x < width; x++) {
      const srcIdx = x * bpp;
      const dstIdx = (y * width + x) * 4;
      rgba[dstIdx] = curRow[srcIdx];
      rgba[dstIdx + 1] = curRow[srcIdx + 1];
      rgba[dstIdx + 2] = curRow[srcIdx + 2];
      rgba[dstIdx + 3] = bpp === 4 ? curRow[srcIdx + 3] : 255;
    }
    prevRow.set(curRow);
  }
  return { width, height, rgba };
}

function regionStats(img, x0Frac, y0Frac, x1Frac, y1Frac) {
  const x0 = Math.max(0, Math.floor(img.width * x0Frac));
  const x1 = Math.min(img.width, Math.ceil(img.width * x1Frac));
  const y0 = Math.max(0, Math.floor(img.height * y0Frac));
  const y1 = Math.min(img.height, Math.ceil(img.height * y1Frac));

  let count = 0;
  let sumLum = 0;
  let sumLumSq = 0;
  let sumRB = 0;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * img.width + x) * 4;
      const r = img.rgba[i];
      const g = img.rgba[i + 1];
      const b = img.rgba[i + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      sumLum += lum;
      sumLumSq += lum * lum;
      sumRB += Math.abs(r - b);
      count++;
    }
  }
  const meanLum = sumLum / Math.max(1, count);
  const variance = Math.max(0, sumLumSq / Math.max(1, count) - meanLum * meanLum);
  return {
    meanLum,
    stdDev: Math.sqrt(variance),
    meanRBDiff: sumRB / Math.max(1, count),
  };
}

function compareHorizontalRegions(imgA, imgB, x0Frac, y0Frac, x1Frac, y1Frac, shiftBFrac = 0) {
  const x0 = Math.max(0, Math.floor(imgA.width * x0Frac));
  const x1 = Math.min(imgA.width, Math.ceil(imgA.width * x1Frac));
  const y0 = Math.max(0, Math.floor(imgA.height * y0Frac));
  const y1 = Math.min(imgA.height, Math.ceil(imgA.height * y1Frac));
  const shiftPx = Math.round(imgB.width * shiftBFrac);

  let diffSum = 0;
  let count = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const bx = x + shiftPx;
      if (bx < 0 || bx >= imgB.width || y >= imgB.height) continue;
      const ia = (y * imgA.width + x) * 4;
      const ib = (y * imgB.width + bx) * 4;
      diffSum +=
        (Math.abs(imgA.rgba[ia] - imgB.rgba[ib]) +
          Math.abs(imgA.rgba[ia + 1] - imgB.rgba[ib + 1]) +
          Math.abs(imgA.rgba[ia + 2] - imgB.rgba[ib + 2])) /
        3;
      count++;
    }
  }
  return diffSum / Math.max(1, count);
}

/** Compares SBS left-eye vs right-eye regions within fractional eye coordinates [ex0..ex1]. */
function sbsEyeDisparity(img, ex0, ey0, ex1, ey1) {
  const halfW = Math.floor(img.width / 2);
  const xStart = Math.max(0, Math.floor(halfW * ex0));
  const xEnd = Math.min(halfW, Math.ceil(halfW * ex1));
  const yStart = Math.max(0, Math.floor(img.height * ey0));
  const yEnd = Math.min(img.height, Math.ceil(img.height * ey1));

  let diffSum = 0;
  let maxDiff = 0;
  let changed = 0;
  let count = 0;
  for (let y = yStart; y < yEnd; y++) {
    for (let x = xStart; x < xEnd; x++) {
      const ia = (y * img.width + x) * 4;
      const ib = (y * img.width + (x + halfW)) * 4;
      const d =
        (Math.abs(img.rgba[ia] - img.rgba[ib]) +
          Math.abs(img.rgba[ia + 1] - img.rgba[ib + 1]) +
          Math.abs(img.rgba[ia + 2] - img.rgba[ib + 2])) /
        3;
      diffSum += d;
      if (d > maxDiff) maxDiff = d;
      if (d > 5) changed++;
      count++;
    }
  }
  return {
    mean: diffSum / Math.max(1, count),
    max: maxDiff,
    changedFrac: changed / Math.max(1, count),
  };
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = [];
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}`));
          else p.resolve(msg.result);
        }
      } else if (msg.method) {
        for (const fn of this.listeners) fn(msg);
      }
    });
  }
  onEvent(fn) {
    this.listeners.push(fn);
  }
  ready() {
    return new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
  }
  send(method, params = {}, sessionId) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    this.ws.send(JSON.stringify(payload));
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
    });
  }
  close() {
    this.ws.close();
  }
}

function buildWebXrMockScript(supportedModes) {
  return `(() => {
    function makePerspective(fovY, aspect, near, far) {
      const f = 1 / Math.tan(fovY / 2);
      const nf = 1 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0,
      ]);
    }
    function quatFromForward(tx, ty, tz) {
      const len = Math.hypot(tx, ty, tz) || 1;
      const dx = tx / len, dy = ty / len, dz = tz / len;
      const qx = dy, qy = -dx, qz = 0, qw = 1 - dz;
      const qlen = Math.hypot(qx, qy, qz, qw) || 1;
      return { x: qx / qlen, y: qy / qlen, z: qz / qlen, w: qw / qlen };
    }
    function makeViewMatrix(eyeOffsetX, headYaw, headPos = { x: 0, y: 1.65, z: 0 }) {
      const c = Math.cos(-headYaw), s = Math.sin(-headYaw);
      const px = headPos.x + eyeOffsetX * c, py = headPos.y, pz = headPos.z - eyeOffsetX * s;
      const tx = -(px * c - pz * s);
      const ty = -py;
      const tz = -(px * s + pz * c);
      return new Float32Array([
        c, 0, s, 0,
        0, 1, 0, 0,
        -s, 0, c, 0,
        tx, ty, tz, 1,
      ]);
    }

    const state = {
      supportedModes: ${JSON.stringify(supportedModes)},
      headYaw: 0,
      headPos: { x: 0, y: 1.65, z: 0 },
      controllerOri: { x: 0, y: 0, z: 0, w: 1 },
      sessions: [],
      framesRendered: 0,
      eyesRendered: 0,
      endedCount: 0,
      makeXrCompatibleCalls: 0,
      lastFrameTime: -1,
      lastFrameDtMs: -1,
      frameLog: [],
      pendingYawChange: null,
    };
    window.__XR_TEST_STATE__ = state;

    if (typeof WebGL2RenderingContext !== 'undefined') {
      WebGL2RenderingContext.prototype.makeXRCompatible = async function () {
        state.makeXrCompatibleCalls++;
      };
    }

    class MockXRWebGLLayer {
      constructor(session, gl, init = {}) {
        this.framebuffer = null;
        this.gl = gl;
        this.init = init;
        this.scaleFactor = init.framebufferScaleFactor ?? 1.0;
      }
      getViewport(view) {
        const w = Math.max(64, this.gl.drawingBufferWidth || 1280);
        const h = Math.max(64, this.gl.drawingBufferHeight || 720);
        if (view.eye === 'right') {
          return { x: Math.floor(w / 2), y: 0, width: Math.floor(w / 2), height: h };
        }
        return { x: 0, y: 0, width: view.eye === 'left' ? Math.floor(w / 2) : w, height: h };
      }
      static getNativeFramebufferScaleFactor() {
        return 1.25;
      }
    }
    window.XRWebGLLayer = MockXRWebGLLayer;

    class MockXRSession extends EventTarget {
      constructor(mode) {
        super();
        this.mode = mode;
        this.visibilityState = 'visible';
        this.renderState = {};
        this.ended = false;
        this.inputSources = [
          {
            targetRayMode: 'tracked-pointer',
            targetRaySpace: { kind: 'ray' },
            gamepad: {
              mapping: 'xr-standard',
              buttons: [
                { pressed: false, value: 0 },
                { pressed: false, value: 0 },
                { pressed: false, value: 0 },
                { pressed: false, value: 0 },
              ],
              axes: [0, 0, 0, 0],
            },
          },
        ];
      }
      async updateRenderState(s) {
        this.renderState = { ...this.renderState, ...s };
      }
      async requestReferenceSpace(type) {
        return { type };
      }
      requestAnimationFrame(cb) {
        if (this.ended) return 0;
        return window.requestAnimationFrame((t) => {
          if (this.ended) return;
          if (state.pendingYawChange) {
            state.pendingYawChange.remaining--;
            if (state.pendingYawChange.remaining <= 0) {
              state.headYaw = state.pendingYawChange.yaw;
              state.pendingYawChange = null;
            }
          }
          const proj = makePerspective(Math.PI / 2.6, 0.9, 0.05, 50);
          const halfIpd = 0.0315;
          const makeView = (eye, ox) => ({
            eye,
            projectionMatrix: proj,
            transform: {
              position: { x: state.headPos.x + ox, y: state.headPos.y, z: state.headPos.z },
              orientation: quatFromForward(-Math.sin(state.headYaw), 0, -Math.cos(state.headYaw)),
              inverse: { matrix: makeViewMatrix(ox, state.headYaw, state.headPos) },
            },
          });
          const frame = {
            session: this,
            getViewerPose: () => ({
              transform: {
                position: { x: state.headPos.x, y: state.headPos.y, z: state.headPos.z },
                orientation: quatFromForward(-Math.sin(state.headYaw), 0, -Math.cos(state.headYaw)),
              },
              views: [makeView('left', -halfIpd), makeView('right', halfIpd)],
            }),
            getPose: () => ({
              transform: {
                position: { x: state.headPos.x, y: state.headPos.y, z: state.headPos.z },
                orientation: state.controllerOri,
              },
            }),
          };
          if (state.lastFrameTime >= 0) {
            state.lastFrameDtMs = t - state.lastFrameTime;
          }
          state.lastFrameTime = t;
          state.framesRendered++;
          state.eyesRendered += 2;
          state.frameLog.push({
            f: state.framesRendered,
            t: Math.round(t),
            dt: Math.round(state.lastFrameDtMs),
            yaw: state.headYaw,
          });
          if (state.frameLog.length > 15) state.frameLog.shift();
          cb(t, frame);
        });
      }
      async end() {
        if (this.ended) return;
        this.ended = true;
        state.endedCount++;
        this.dispatchEvent(new Event('end'));
      }
    }

    state.fireSelectAt = (tx, ty, tz) => {
      const s = state.sessions.at(-1);
      if (!s || s.ended) return false;
      state.controllerOri = quatFromForward(tx, ty - state.headPos.y, tz);
      const frame = {
        session: s,
        getPose: () => ({
          transform: {
            position: { x: state.headPos.x, y: state.headPos.y, z: state.headPos.z },
            orientation: state.controllerOri,
          },
        }),
      };
      const ev = new Event('select');
      ev.frame = frame;
      ev.inputSource = s.inputSources[0];
      s.dispatchEvent(ev);
      return true;
    };

    state.fireSelectStartAndRecoil = (sx, sy, sz, ex, ey, ez) => {
      const s = state.sessions.at(-1);
      if (!s || s.ended) return false;
      const startOri = quatFromForward(sx, sy - state.headPos.y, sz);
      state.controllerOri = startOri;
      const startEv = new Event('selectstart');
      startEv.frame = {
        session: s,
        getPose: () => ({
          transform: {
            position: { x: state.headPos.x, y: state.headPos.y, z: state.headPos.z },
            orientation: startOri,
          },
        }),
      };
      startEv.inputSource = s.inputSources[0];
      s.dispatchEvent(startEv);

      const endOri = quatFromForward(ex, ey - state.headPos.y, ez);
      state.controllerOri = endOri;
      const selEv = new Event('select');
      selEv.frame = {
        session: s,
        getPose: () => ({
          transform: {
            position: { x: state.headPos.x, y: state.headPos.y, z: state.headPos.z },
            orientation: endOri,
          },
        }),
      };
      selEv.inputSource = s.inputSources[0];
      s.dispatchEvent(selEv);

      const endEv = new Event('selectend');
      endEv.frame = selEv.frame;
      endEv.inputSource = s.inputSources[0];
      s.dispatchEvent(endEv);
      return true;
    };

    state.fireSqueezeStart = () => {
      const s = state.sessions.at(-1);
      if (!s || s.ended) return false;
      const ev = new Event('squeezestart');
      ev.inputSource = s.inputSources[0];
      s.dispatchEvent(ev);
      return true;
    };

    state.setVisibility = (vis) => {
      const s = state.sessions.at(-1);
      if (!s || s.ended) return false;
      s.visibilityState = vis;
      s.dispatchEvent(new Event('visibilitychange'));
      return true;
    };

    state.scheduleYawAfterFrames = (nextYaw, delayFrames) => {
      state.pendingYawChange = { yaw: nextYaw, remaining: Math.max(1, delayFrames) };
      return true;
    };

    state.setButton = (index, pressed, value) => {
      const s = state.sessions.at(-1);
      if (!s || s.ended) return false;
      const btn = s.inputSources[0]?.gamepad?.buttons?.[index];
      if (!btn) return false;
      btn.pressed = Boolean(pressed);
      btn.value = Number(value);
      return true;
    };

    state.setAxes = (axes) => {
      const s = state.sessions.at(-1);
      if (!s || s.ended || !s.inputSources[0]?.gamepad) return false;
      s.inputSources[0].gamepad.axes = Array.from(axes, Number);
      return true;
    };

    Object.defineProperty(navigator, 'xr', {
      configurable: true,
      value: {
        isSessionSupported: async (mode) => Boolean(state.supportedModes[mode]),
        requestSession: async (mode) => {
          if (!state.supportedModes[mode]) {
            throw new DOMException('Unsupported XR mode ' + mode, 'NotSupportedError');
          }
          const session = new MockXRSession(mode);
          state.sessions.push(session);
          return session;
        },
      },
    });
    return true;
  })()`;
}

async function run() {
  assert(
    fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx')),
    'Missing local models/model_q4.onnx; run npm run download-model first.',
  );
  assert(fs.existsSync(path.join(DIST_DIR, 'manifest.json')), 'Missing dist/; run npm run build first.');

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/' || urlPath === '/test_page.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      fs.createReadStream(TEST_PAGE).pipe(res);
      return;
    }
    if (urlPath === '/season1.html' || urlPath === '/season2.html') {
      const isSeason2 = urlPath === '/season2.html';
      const html = [
        '<!doctype html><html><head><meta charset="utf-8">',
        `<title>${isSeason2 ? 'Season 2 Episode 1' : 'Season 1 Finale'}</title>`,
        '<style>body{margin:0;background:#111;display:flex;align-items:center;',
        'justify-content:center;height:100vh}</style></head><body>',
        '<video id="season-video" width="640" height="360" playsinline',
        isSeason2 ? '' : ' muted',
        ' style="width:640px;height:360px;background:#222"></video>',
        '<script>',
        'const c = document.createElement("canvas"); c.width = 640; c.height = 360;',
        'const ctx = c.getContext("2d"); let f = 0;',
        'function draw() {',
        `  ctx.fillStyle = ${isSeason2 ? '"#243a5e"' : '"#2e2244"'};`,
        '  ctx.fillRect(0, 0, 640, 360);',
        '  ctx.fillStyle = "#f0c898";',
        '  ctx.beginPath(); ctx.arc(320 + Math.sin(f * 0.1) * 30, 150, 60, 0, 6.28); ctx.fill();',
        '  ctx.fillStyle = "#5aa2e8"; ctx.fillRect(240, 210, 160, 150); f++;',
        '}',
        'draw(); setInterval(draw, 66);',
        'const v = document.getElementById("season-video");',
        'v.srcObject = c.captureStream(15);',
        ...(isSeason2
          ? [
              // Reproduce a newly navigated season page whose player / autoplay policy keeps the
              // video paused until a real user click activates the document (works across worlds).
              'window.__PLAY_BLOCKED_COUNT__ = 0;',
              'v.addEventListener("play", () => {',
              '  const active = Boolean(navigator.userActivation && navigator.userActivation.isActive);',
              '  if (!active) {',
              '    window.__PLAY_BLOCKED_COUNT__++;',
              '    v.pause();',
              '  }',
              '});',
            ]
          : ['void v.play();']),
        '</script></body></html>',
      ].join('\n');
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(html);
      return;
    }
    if (urlPath.startsWith('/models/')) {
      const file = path.join(MODELS_DIR, path.basename(urlPath));
      if (fs.existsSync(file)) {
        res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    res.writeHead(404);
    res.end('Not found');
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;
  const chromeBin = findChromeBinary();
  console.log(`[E2E] Browser: ${chromeBin} | Fixture: ${baseUrl}`);

  const chrome = spawn(
    chromeBin,
    [
      '--headless=new',
      `--user-data-dir=${PROFILE_DIR}`,
      '--remote-debugging-port=0',
      '--enable-unsafe-extension-debugging',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-gpu-sandbox',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      'about:blank',
    ],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  );

  const wsUrl = await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('DevTools startup timeout')), 15000);
    let buf = '';
    chrome.stderr.on('data', (chunk) => {
      buf += chunk.toString();
      const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timeout);
        resolve(m[1]);
      }
    });
  });

  const cdp = new CdpClient(wsUrl);
  await cdp.ready();

  try {
    const loaded = await cdp.send('Extensions.loadUnpacked', { path: DIST_DIR });
    const extId = loaded.id;
    console.log(`[E2E] Loaded extension: ${extId}`);

    // Configure top-level storage setting so first-use download pulls from local HTTP mirror
    const popupTarget = await cdp.send('Target.createTarget', {
      url: `chrome-extension://${extId}/popup.html`,
    });
    const { sessionId: popupSession } = await cdp.send('Target.attachToTarget', {
      targetId: popupTarget.targetId,
      flatten: true,
    });
    await sleep(500);
    await cdp.send(
      'Runtime.evaluate',
      {
        expression:
          `chrome.storage.local.set({ settingsVersion: 9, depthModel: 'v2-small-q4', ` +
          `modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)} })`,
        awaitPromise: true,
      },
      popupSession,
    );
    await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });

    const pageTarget = await cdp.send('Target.createTarget', {
      url: `${baseUrl}/test_page.html`,
    });
    const { sessionId: pageSession } = await cdp.send('Target.attachToTarget', {
      targetId: pageTarget.targetId,
      flatten: true,
    });

    const contexts = [];
    const runtimeErrors = [];
    cdp.onEvent((msg) => {
      if (msg.method === 'Runtime.executionContextCreated') {
        contexts.push(msg.params.context);
      } else if (msg.method === 'Runtime.executionContextDestroyed') {
        const idx = contexts.findIndex((c) => c.id === msg.params.executionContextId);
        if (idx >= 0) contexts.splice(idx, 1);
      } else if (msg.method === 'Runtime.executionContextsCleared') {
        contexts.length = 0;
      } else if (msg.method === 'Runtime.exceptionThrown') {
        runtimeErrors.push(msg.params.exceptionDetails.text);
      }
    });

    await cdp.send('Runtime.enable', {}, pageSession);
    await cdp.send('Page.enable', {}, pageSession);
    await cdp.send('DOM.enable', {}, pageSession);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 1600, height: 1200, deviceScaleFactor: 1, mobile: false },
      pageSession,
    );

    const frameTree = await cdp.send('Page.getFrameTree', {}, pageSession);
    const topFrameId = frameTree.frameTree.frame.id;
    await sleep(2000);

    function getExtensionContextId() {
      const extCtx = contexts.findLast(
        (c) =>
          c.auxData &&
          c.auxData.frameId === topFrameId &&
          c.auxData.isDefault === false &&
          c.origin?.startsWith('chrome-extension://'),
      );
      if (extCtx) return extCtx.id;
      return contexts.findLast(
        (c) => c.auxData && c.auxData.frameId === topFrameId && c.auxData.isDefault === false,
      )?.id;
    }

    async function inspectDomState() {
      const { root } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true }, pageSession);
      const state = {
        topDetectorButtons: [],
        iframeDetectorButtons: [],
        topPageToggles: [],
        iframePageToggles: 0,
        overlays: [],
      };

      function attrMapOf(node) {
        const attrs = node.attributes || [];
        const map = {};
        for (let i = 0; i < attrs.length; i += 2) map[attrs[i]] = attrs[i + 1];
        return map;
      }

      function readText(node) {
        if (!node) return '';
        if (node.nodeValue) return node.nodeValue;
        return (node.children || []).map(readText).join('');
      }

      function walkOverlay(sr, info) {
        for (const c of sr.children || []) walkOverlayNode(c, info);
      }

      function walkOverlayNode(n, info) {
        const a = attrMapOf(n);
        if (a['data-role'] === 'status') info.statusText = readText(n).trim();
        if (a['data-role'] === 'exit') info.exitNodeId = n.nodeId;
        if (a['data-role'] === 'enter-xr') {
          info.xrNodeId = n.nodeId;
          info.xrText = readText(n).trim();
        }
        if (a['data-role'] === 'canvas') info.canvasNodeId = n.nodeId;
        if (a['data-role'] === 'preview-mode') info.previewSelectNodeId = n.nodeId;
        if (a['data-role'] === 'depth') info.depthNodeId = n.nodeId;
        if (a['data-role'] === 'conv') info.convNodeId = n.nodeId;
        if (a['data-role'] === 'comfort') info.comfortNodeId = n.nodeId;
        for (const c of n.children || []) walkOverlayNode(c, info);
      }

      function walkToggle(sr, inIframe) {
        for (const c of sr.children || []) {
          if (c.nodeName === 'BUTTON') {
            if (inIframe) state.iframePageToggles++;
            else state.topPageToggles.push({ nodeId: c.nodeId, text: readText(c).trim() });
          } else {
            walkToggle(c, inIframe);
          }
        }
      }

      function walkDetectorButtons(node, list) {
        const a = attrMapOf(node);
        if (node.nodeName === 'BUTTON' && (a.class || '').includes('as-btn')) {
          if (!(a.style || '').includes('display: none')) {
            list.push({ nodeId: node.nodeId, title: a.title || '' });
          }
        }
        for (const c of node.children || []) walkDetectorButtons(c, list);
      }

      function walk(node, inIframe) {
        const a = attrMapOf(node);
        const nextInIframe = inIframe || node.nodeName === 'IFRAME';
        if (a['data-auto-spatializer-toggle'] && node.shadowRoots?.[0]) {
          if (nextInIframe) state.iframePageToggles++;
          else walkToggle(node.shadowRoots[0], false);
        }
        if (a['data-auto-spatializer-overlay'] && node.shadowRoots?.[0]) {
          const info = { nodeId: node.nodeId, hostStyle: a.style || '' };
          walkOverlay(node.shadowRoots[0], info);
          state.overlays.push(info);
        }
        if (a['data-auto-spatializer-host'] && node.shadowRoots?.[0]) {
          walkDetectorButtons(
            node.shadowRoots[0],
            nextInIframe ? state.iframeDetectorButtons : state.topDetectorButtons,
          );
        }
        for (const c of node.children || []) walk(c, nextInIframe);
        for (const sr of node.shadowRoots || []) walk(sr, nextInIframe);
        if (node.contentDocument) walk(node.contentDocument, true);
      }

      walk(root, false);
      return state;
    }

    async function clickNode(nodeId) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId }, pageSession);
      const q = box.model.content;
      const x = (q[0] + q[4]) / 2;
      const y = (q[1] + q[5]) / 2;
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y }, pageSession);
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x, y, button: 'left', clickCount: 1 },
        pageSession,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 },
        pageSession,
      );
      return { x, y, box };
    }

    async function waitForOverlayDepthReady(timeoutMs = 45000) {
      const deadline = Date.now() + timeoutMs;
      while (Date.now() < deadline) {
        const s = await inspectDomState();
        const ov = s.overlays[0];
        if (ov?.statusText?.includes('Depth Anything V2 (')) {
          return ov;
        }
        await sleep(300);
      }
      const last = await inspectDomState();
      throw new Error(
        `Timed out waiting for Depth Anything V2 inference. Status: ${last.overlays[0]?.statusText}`,
      );
    }

    async function captureNodePng(nodeId) {
      const { model } = await cdp.send('DOM.getBoxModel', { nodeId }, pageSession);
      const q = model.content;
      const clip = {
        x: q[0],
        y: q[1],
        width: Math.max(16, q[4] - q[0]),
        height: Math.max(16, q[5] - q[1]),
        scale: 1,
      };
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png', clip }, pageSession);
      return decodePng(Buffer.from(data, 'base64'));
    }

    async function setShadowControlValue(nodeId, value, eventName = 'input') {
      const { object } = await cdp.send('DOM.resolveNode', { nodeId }, pageSession);
      await cdp.send(
        'Runtime.callFunctionOn',
        {
          objectId: object.objectId,
          functionDeclaration: `function(val, evName) {
            if (this.type === 'checkbox') this.checked = Boolean(val);
            else this.value = String(val);
            this.dispatchEvent(new Event(evName, { bubbles: true }));
          }`,
          arguments: [{ value }, { value: eventName }],
        },
        pageSession,
      );
    }

    async function closeActiveOverlayViaExit() {
      const s = await inspectDomState();
      if (s.overlays.length === 0) return;
      assert(s.overlays[0].exitNodeId, 'Missing Exit Spatialize button');
      await clickNode(s.overlays[0].exitNodeId);
      await sleep(350);
      const after = await inspectDomState();
      assert.equal(after.overlays.length, 0, 'Overlay did not close on Exit Spatialize click');
    }

    if (process.env.E2E_ONLY_SUITE !== '5') {
      // =========================================================================
      // SUITE 1: Multi-Pattern Detection & Non-Breaking Spatialization
      // =========================================================================
      console.log('\n--- Suite 1: Multi-Pattern Detection & Non-Breaking Spatialization ---');
      const initCounts = await inspectDomState();
      assert.equal(initCounts.topPageToggles.length, 0, 'Full-page toggle must not be injected');
      assert.equal(initCounts.iframePageToggles, 0, 'Expected 0 PageToggleButtons inside iframe');
      assert.equal(
        initCounts.topDetectorButtons.length,
        7,
        `Expected 7 deduplicated top buttons, found ${initCounts.topDetectorButtons.length}: ` +
          `${JSON.stringify(initCounts.topDetectorButtons)}`,
      );
      assert.equal(initCounts.iframeDetectorButtons.length, 1, 'Expected 1 iframe media button');

      const targetSelectors = [
        { label: 'css-bg', pick: (btns) => btns.find((b) => b.title.includes('css-bg')) },
        { label: 'canvas', pick: (btns) => btns.find((b) => b.title.includes('canvas')) },
        { label: 'svg-image', pick: (btns) => btns.find((b) => b.title.includes('svg-image')) },
        { label: 'video', pick: (btns) => btns.find((b) => b.title.includes('video')) },
        {
          label: 'shadow-dom-img',
          pick: (btns) => btns.filter((b) => b.title.includes('Spatialize img ')).at(-1),
        },
      ];
      for (const item of targetSelectors) {
        const fresh = await inspectDomState();
        const btn = item.pick(fresh.topDetectorButtons);
        assert(btn, `Missing detector button for ${item.label}`);
        await clickNode(btn.nodeId);
        const ov = await waitForOverlayDepthReady();
        console.log(`  [PASS] Pattern [${item.label}] -> ${ov.statusText}`);
        await closeActiveOverlayViaExit();
      }

      const hostVideoState = await cdp.send(
        'Runtime.evaluate',
        {
          expression:
            "(() => { const v = document.getElementById('test-video'); " +
            'return { paused: v.paused, width: v.videoWidth }; })()',
          returnByValue: true,
        },
        pageSession,
      );
      assert.equal(hostVideoState.result.value.paused, false, 'Host <video> must remain playing');
      assert(hostVideoState.result.value.width > 0);
      console.log(
        '  [PASS] Suite 1 complete (7+1 patterns detected, poster deduplicated, host video unbroken)',
      );

      // =========================================================================
      // SUITE 2: Pixel-Level 3D Spatial Output Verification (SBS / Parallax / Anaglyph)
      // =========================================================================
      console.log('\n--- Suite 2: Pixel-Level 3D Spatial Output Verification ---');
      const firstImgBtn = (await inspectDomState()).topDetectorButtons.find((b) =>
        b.title.includes('Spatialize img '),
      );
      assert(firstImgBtn, 'Missing standard <img> button');
      await clickNode(firstImgBtn.nodeId);
      let ov = await waitForOverlayDepthReady();
      await sleep(600); // wait for 420ms depth fade-in to reach 100%

      const parallaxCenter = await captureNodePng(ov.canvasNodeId);
      const parallaxStats = regionStats(parallaxCenter, 0.25, 0.2, 0.75, 0.8);
      assert(
        parallaxStats.stdDev > 18,
        `Expected vivid spatial render variance, got stdDev=${parallaxStats.stdDev.toFixed(2)}`,
      );
      console.log(`  [PASS] 2A Non-blank 3D render (center stdDev=${parallaxStats.stdDev.toFixed(1)})`);

      // 2B: Side-by-Side Stereo Disparity
      await setShadowControlValue(ov.previewSelectNodeId, 'sbs', 'change');
      await sleep(250);
      const sbsImgDefault = await captureNodePng(ov.canvasNodeId);
      const sbsLeftStats = regionStats(sbsImgDefault, 0.1, 0.2, 0.4, 0.8);
      const sbsRightStats = regionStats(sbsImgDefault, 0.6, 0.2, 0.9, 0.8);
      assert(
        sbsLeftStats.stdDev > 15 && sbsRightStats.stdDev > 15,
        'SBS eyes must both contain rendered content',
      );
      const defaultCenterDisp = sbsEyeDisparity(sbsImgDefault, 0.2, 0.2, 0.8, 0.8);
      console.log(
        `  [INFO] 2B SBS stats: mean=${defaultCenterDisp.mean.toFixed(2)}, ` +
          `max=${defaultCenterDisp.max.toFixed(1)}, ` +
          `changedFrac=${(defaultCenterDisp.changedFrac * 100).toFixed(2)}%`,
      );
      assert(
        defaultCenterDisp.max > 25 && defaultCenterDisp.changedFrac > 0.004,
        `Expected measurable 3D stereo disparity between SBS eyes, got ${JSON.stringify(defaultCenterDisp)}`,
      );
      console.log(
        `  [PASS] 2B SBS stereo disparity (max=${defaultCenterDisp.max.toFixed(1)}, ` +
          `changed=${(defaultCenterDisp.changedFrac * 100).toFixed(2)}%, ` +
          `mean=${defaultCenterDisp.mean.toFixed(2)})`,
      );

      // 2C: Interactive 3D Orbit Parallax
      await setShadowControlValue(ov.previewSelectNodeId, 'parallax', 'change');
      await sleep(250);
      const beforeOrbit = await captureNodePng(ov.canvasNodeId);
      const cBox = await cdp.send('DOM.getBoxModel', { nodeId: ov.canvasNodeId }, pageSession);
      const cq = cBox.model.content;
      const cx = (cq[0] + cq[4]) / 2;
      const cy = (cq[1] + cq[5]) / 2;
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x: cx - 100, y: cy, button: 'left', clickCount: 1 },
        pageSession,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseMoved', x: cx + 110, y: cy - 40 },
        pageSession,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x: cx + 110, y: cy - 40, button: 'left', clickCount: 1 },
        pageSession,
      );
      await sleep(450);
      const afterOrbit = await captureNodePng(ov.canvasNodeId);
      const orbitDiff = compareHorizontalRegions(beforeOrbit, afterOrbit, 0.2, 0.2, 0.8, 0.8);
      assert(orbitDiff > 2.0, `Expected 3D orbit drag parallax change, got ${orbitDiff.toFixed(2)}`);
      console.log(`  [PASS] 2C Interactive 3D parallax orbit (${orbitDiff.toFixed(2)} mean px shift)`);

      // 2D: Anaglyph Stereo Channel Separation
      await setShadowControlValue(ov.previewSelectNodeId, 'anaglyph', 'change');
      await sleep(250);
      const anaglyphImg = await captureNodePng(ov.canvasNodeId);
      const anaStats = regionStats(anaglyphImg, 0.25, 0.25, 0.75, 0.75);
      assert(
        anaStats.meanRBDiff > 8.0,
        `Expected anaglyph R/B stereo separation, got ${anaStats.meanRBDiff.toFixed(2)}`,
      );
      console.log(`  [PASS] 2D Anaglyph stereo separation (|R-B|=${anaStats.meanRBDiff.toFixed(2)})`);

      // =========================================================================
      // SUITE 3: Quantitative VR Comfort & Live WebXR Verification
      // =========================================================================
      console.log('\n--- Suite 3: Quantitative VR Comfort & Live WebXR Verification ---');
      await setShadowControlValue(ov.previewSelectNodeId, 'sbs', 'change');
      await setShadowControlValue(ov.depthNodeId, '0.28', 'input');
      await setShadowControlValue(ov.comfortNodeId, true, 'change');
      await sleep(300);

      const comfortSbs = await captureNodePng(ov.canvasNodeId);
      // 3A: Stereo window edge depth tapering -> outer mesh perimeter converges cleanly on the screen plane
      // while interior foreground/background carries stronger stereo disparity.
      const innerDisp = sbsEyeDisparity(comfortSbs, 0.25, 0.38, 0.75, 0.68).mean;
      const outerMarginDisp = sbsEyeDisparity(comfortSbs, 0.02, 0.1, 0.08, 0.9).mean;
      assert(
        outerMarginDisp < innerDisp * 0.75,
        `Expected stereo window edge tapering: ` +
          `margin=${outerMarginDisp.toFixed(2)} vs inner=${innerDisp.toFixed(2)}`,
      );
      console.log(
        `  [PASS] 3A Stereo window edge feathering ` +
          `(margin=${outerMarginDisp.toFixed(2)} < inner=${innerDisp.toFixed(2)})`,
      );

      // 3B: Calm soft-portal corners (Adaptive Ambient Mood dimmed twilight, zero harsh glare)
      const tlCorner = regionStats(comfortSbs, 0.005, 0.005, 0.04, 0.05);
      const trCorner = regionStats(comfortSbs, 0.46, 0.005, 0.495, 0.05);
      assert(
        tlCorner.meanLum > 6 && tlCorner.meanLum < 95 && trCorner.meanLum > 6 && trCorner.meanLum < 95,
        `Expected calm Adaptive Ambient Mood portal corners (6..95), ` +
          `got ${tlCorner.meanLum.toFixed(1)}, ${trCorner.meanLum.toFixed(1)}`,
      );
      console.log(
        `  [PASS] 3B Portal vignette corners calm Adaptive Ambient Mood ` +
          `(lum=${tlCorner.meanLum.toFixed(1)}, ${trCorner.meanLum.toFixed(1)})`,
      );

      // 3C: VR Comfort Bounds Enforcement (Comfort ON caps excessive depth/pop-out vs Comfort OFF)
      await setShadowControlValue(ov.depthNodeId, '0.55', 'input');
      await setShadowControlValue(ov.convNodeId, '0.20', 'input');
      await setShadowControlValue(ov.comfortNodeId, true, 'change');
      await sleep(250);
      const highDepthComfortOn = await captureNodePng(ov.canvasNodeId);
      const dispOn = sbsEyeDisparity(highDepthComfortOn, 0.2, 0.2, 0.8, 0.8).mean;

      await setShadowControlValue(ov.comfortNodeId, false, 'change');
      await sleep(250);
      const highDepthComfortOff = await captureNodePng(ov.canvasNodeId);
      const dispOff = sbsEyeDisparity(highDepthComfortOff, 0.2, 0.2, 0.8, 0.8).mean;
      assert(
        dispOn < dispOff * 0.95,
        `Expected VR Comfort ON to cap extreme disparity ` +
          `(${dispOn.toFixed(2)}) below Comfort OFF (${dispOff.toFixed(2)})`,
      );
      console.log(
        `  [PASS] 3C VR comfort disparity cap ` +
          `(comfortOn=${dispOn.toFixed(2)} < comfortOff=${dispOff.toFixed(2)})`,
      );

      // Reset comfort defaults & inject live WebXR emulator into isolated content-script world (Check 3D)
      await setShadowControlValue(ov.comfortNodeId, true, 'change');
      await setShadowControlValue(ov.depthNodeId, '0.20', 'input');
      await setShadowControlValue(ov.convNodeId, '0.72', 'input');

      const extCtxId = getExtensionContextId();
      assert(extCtxId, 'Could not locate content-script isolated execution context for WebXR check');

      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: buildWebXrMockScript({ 'immersive-vr': true, 'immersive-ar': false }),
          returnByValue: true,
        },
        pageSession,
      );

      await clickNode(ov.xrNodeId);
      // Wait until cold-start auto-reanchor window (>15 frames) settles before turning headYaw
      for (let i = 0; i < 120; i++) {
        const fRes = await cdp.send(
          'Runtime.evaluate',
          {
            contextId: extCtxId,
            expression: 'window.__XR_TEST_STATE__?.framesRendered ?? 0',
            returnByValue: true,
          },
          pageSession,
        );
        if (Number(fRes.result.value) > 16) break;
        await sleep(100);
      }
      ov = (await inspectDomState()).overlays[0];
      assert(ov, 'Overlay closed unexpectedly on Enter WebXR');
      assert.equal(ov.xrText, 'Exit WebXR');
      assert(ov.statusText.includes('WebXR VR session active'), `Unexpected XR status: ${ov.statusText}`);

      // Simulate +35 deg head turn and confirm session stays anchored & rendering both eyes
      await cdp.send(
        'Runtime.evaluate',
        { contextId: extCtxId, expression: 'window.__XR_TEST_STATE__.headYaw = 0.61;' },
        pageSession,
      );
      await sleep(250);
      const xrStats = await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression:
            '({ frames: window.__XR_TEST_STATE__.framesRendered, ' +
            'eyes: window.__XR_TEST_STATE__.eyesRendered, ' +
            'scale: window.__XR_TEST_STATE__.sessions.at(-1)?.renderState?.baseLayer?.scaleFactor, ' +
            'makeXrCompatibleCalls: window.__XR_TEST_STATE__.makeXrCompatibleCalls })',
          returnByValue: true,
        },
        pageSession,
      );
      assert(xrStats.result.value.makeXrCompatibleCalls >= 1, 'Expected gl.makeXRCompatible() call');
      assert(xrStats.result.value.frames >= 4, 'Expected active WebXR rAF stereo frame loop');
      assert.equal(xrStats.result.value.eyes, xrStats.result.value.frames * 2);

      // Ensure HUD is awake (in case CPU load exceeded the 3s auto-hide timer), then trigger
      // RECENTER panel hit via tracked controller ray (-0.53, 0.7722, -1.68).
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: `(() => {
            const st = window.__XR_TEST_STATE__;
            st.fireSqueezeStart();
            st.fireSelectAt(-0.53, 0.7722, -1.68);
            return st.framesRendered;
          })()`,
          returnByValue: true,
        },
        pageSession,
      );
      // Wait for at least 2 XR frames so RECENTER re-anchors to headYaw=0.61 deterministically.
      const recenterTargetFrames =
        Number(
          (
            await cdp.send(
              'Runtime.evaluate',
              {
                contextId: extCtxId,
                expression: 'window.__XR_TEST_STATE__.framesRendered',
                returnByValue: true,
              },
              pageSession,
            )
          ).result.value,
        ) + 2;
      for (let i = 0; i < 60; i++) {
        await sleep(50);
        const fRes = await cdp.send(
          'Runtime.evaluate',
          {
            contextId: extCtxId,
            expression: 'window.__XR_TEST_STATE__.framesRendered',
            returnByValue: true,
          },
          pageSession,
        );
        if (Number(fRes.result.value) >= recenterTargetFrames) break;
      }
      assert.equal((await inspectDomState()).overlays.length, 1, 'RECENTER must keep session open');

      // Verify RECENTER actually moved the anchor to headYaw=0.61:
      // aiming at the old unrotated +0.53 position must miss EXIT, while aiming at the
      // rotated EXIT panel position (+0.53*cos(0.61) - 1.68*sin(0.61), ...) must hit & exit!
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: 'window.__XR_TEST_STATE__.fireSelectAt(0.53, 0.7722, -1.68)',
        },
        pageSession,
      );
      await sleep(150);
      assert.equal(
        (await inspectDomState()).overlays.length,
        1,
        'Old unrotated EXIT target should miss after RECENTER',
      );

      const yaw = 0.61;
      const lx = 0.53;
      const lz = -1.68;
      const exitX = (lx * Math.cos(yaw) + lz * Math.sin(yaw)).toFixed(4);
      const exitZ = (-lx * Math.sin(yaw) + lz * Math.cos(yaw)).toFixed(4);
      const exitExpr = `window.__XR_TEST_STATE__.fireSelectAt(${exitX}, 0.7722, ${exitZ})`;
      await cdp.send('Runtime.evaluate', { contextId: extCtxId, expression: exitExpr }, pageSession);
      await sleep(450);
      assert.equal(
        (await inspectDomState()).overlays.length,
        0,
        'EXIT SPATIALIZE ray select must exit overlay',
      );
      const endedRes = await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: 'window.__XR_TEST_STATE__.endedCount',
          returnByValue: true,
        },
        pageSession,
      );
      assert.equal(endedRes.result.value, 1, 'Expected XRSession.end() on in-VR Exit trigger');
      console.log(
        `  [PASS] 3D Live WebXR immersive-vr verified (${xrStats.result.value.frames} ` +
          `stereo frames, scale=${xrStats.result.value.scale}, RECENTER + EXIT ray panels work)`,
      );

      // Check 3E: Direct WebXR entry on media click (Android ARCore immersive-ar) & clean exit
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: buildWebXrMockScript({ 'immersive-vr': false, 'immersive-ar': true }),
          returnByValue: true,
        },
        pageSession,
      );
      const reImgBtn = (await inspectDomState()).topDetectorButtons.find((b) =>
        b.title.includes('Spatialize img '),
      );
      await clickNode(reImgBtn.nodeId);
      let directArOv = null;
      for (let i = 0; i < 30; i++) {
        directArOv = (await inspectDomState()).overlays[0] ?? null;
        if (directArOv && directArOv.xrText === 'Exit WebXR') {
          break;
        }
        await sleep(100);
      }
      assert(directArOv, 'Expected direct XR overlay host mounted');
      assert.equal(
        directArOv.xrText,
        'Exit WebXR',
        `Expected direct AR WebXR entry without intermediate button, got ${directArOv.xrText}`,
      );
      assert(
        directArOv.hostStyle.includes('visibility: hidden'),
        `Expected intermediate 2D overlay hidden during direct XR entry, got style=${directArOv.hostStyle}`,
      );
      await sleep(250);
      const arDirectStats = await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression:
            '({ frames: window.__XR_TEST_STATE__.framesRendered, ' +
            'eyes: window.__XR_TEST_STATE__.eyesRendered })',
          returnByValue: true,
        },
        pageSession,
      );
      assert(arDirectStats.result.value.frames >= 1, 'Expected active AR WebXR frames on direct media click');
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: 'void window.__XR_TEST_STATE__.sessions.at(-1).end()',
        },
        pageSession,
      );
      await sleep(350);
      assert.equal(
        (await inspectDomState()).overlays.length,
        0,
        'Exiting direct WebXR session must return straight to page with no intermediate overlay',
      );
      console.log('  [PASS] 3E Direct WebXR entry on 3D button click (immersive-ar) + direct exit verified');

      // Check 3F: 360° Equirectangular Venice Sky Dome (vrEnvironment='venice') full 360° yaw sweep
      const popupTarget360 = await cdp.send('Target.createTarget', {
        url: `chrome-extension://${extId}/popup.html`,
      });
      const { sessionId: popupSession360 } = await cdp.send('Target.attachToTarget', {
        targetId: popupTarget360.targetId,
        flatten: true,
      });
      await sleep(300);
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `chrome.storage.local.set({ vrEnvironment: 'venice' })`,
          awaitPromise: true,
        },
        popupSession360,
      );
      await cdp.send('Target.closeTarget', { targetId: popupTarget360.targetId });

      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: buildWebXrMockScript({ 'immersive-vr': true, 'immersive-ar': false }),
          returnByValue: true,
        },
        pageSession,
      );
      const reImgBtn360 = (await inspectDomState()).topDetectorButtons.find((b) =>
        b.title.includes('Spatialize img '),
      );
      await clickNode(reImgBtn360.nodeId);
      let veniceOv = null;
      for (let i = 0; i < 30; i++) {
        veniceOv = (await inspectDomState()).overlays[0] ?? null;
        if (veniceOv && veniceOv.xrText === 'Exit WebXR') break;
        await sleep(100);
      }
      assert(veniceOv, 'Expected 360° Venice WebXR overlay active');
      // Sweep headYaw through 0°, 90°, 180° (across ±180° equirectangular wrap seam), and 270°
      for (const yawRad of [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2]) {
        await cdp.send(
          'Runtime.evaluate',
          { contextId: extCtxId, expression: `window.__XR_TEST_STATE__.headYaw = ${yawRad};` },
          pageSession,
        );
        await sleep(120);
      }
      const veniceStats = await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression:
            '({ frames: window.__XR_TEST_STATE__.framesRendered, ' +
            'eyes: window.__XR_TEST_STATE__.eyesRendered })',
          returnByValue: true,
        },
        pageSession,
      );
      assert(
        veniceStats.result.value.frames >= 4,
        `Expected stereo WebXR frames across full 360° sky dome sweep, ` +
          `got ${veniceStats.result.value.frames}`,
      );
      assert.equal(veniceStats.result.value.eyes, veniceStats.result.value.frames * 2);
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: 'void window.__XR_TEST_STATE__.sessions.at(-1).end()',
        },
        pageSession,
      );
      await sleep(300);
      assert.equal(
        (await inspectDomState()).overlays.length,
        0,
        'Exiting 360° Venice WebXR session must close overlay cleanly',
      );
      console.log(
        `  [PASS] 3F 360° equirectangular Venice IBL sky dome verified across ` +
          `0°/90°/180°/270° yaw sweep (${veniceStats.result.value.frames} stereo frames)`,
      );

      // =========================================================================
      // SUITE 4: Android Mobile Viewport Compatibility
      // =========================================================================
      console.log('\n--- Suite 4: Android Mobile Viewport Compatibility ---');
      // Reset to non-XR desktop browser before Android mobile viewport test
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: extCtxId,
          expression: buildWebXrMockScript({ 'immersive-vr': false, 'immersive-ar': false }),
          returnByValue: true,
        },
        pageSession,
      );

      // Emulate Android mobile viewport + UA + touch and reload so Android runtime &
      // viewport paths execute live.
      await cdp.send(
        'Emulation.setUserAgentOverride',
        {
          userAgent:
            'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 ' +
            '(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36',
          platform: 'Android',
        },
        pageSession,
      );
      await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 }, pageSession);
      await cdp.send(
        'Emulation.setDeviceMetricsOverride',
        { width: 390, height: 844, deviceScaleFactor: 2, mobile: true },
        pageSession,
      );
      await cdp.send('Page.reload', {}, pageSession);
      let mobileDom = await inspectDomState();
      let mobileBtn = mobileDom.topDetectorButtons[0];
      const mobileDeadline = Date.now() + 10000;
      while (!mobileBtn && Date.now() < mobileDeadline) {
        await sleep(250);
        mobileDom = await inspectDomState();
        mobileBtn = mobileDom.topDetectorButtons[0];
      }
      assert(
        mobileBtn,
        `Missing detector button on 390x844 mobile layout after reload ` +
          `(state=${JSON.stringify(mobileDom)}, errors=${JSON.stringify(runtimeErrors)})`,
      );
      await clickNode(mobileBtn.nodeId);
      ov = await waitForOverlayDepthReady();
      const exitBox = await cdp.send('DOM.getBoxModel', { nodeId: ov.exitNodeId }, pageSession);
      const eq = exitBox.model.content;
      assert(
        eq[0] >= 0 && eq[4] <= 390 && eq[1] >= 0 && eq[5] <= 844,
        `Exit Spatialize clipped out of 390x844 Android viewport: ${JSON.stringify(eq)}`,
      );
      await cdp.send(
        'Input.dispatchTouchEvent',
        { type: 'touchStart', touchPoints: [{ x: 150, y: 400, id: 1 }] },
        pageSession,
      );
      await cdp.send(
        'Input.dispatchTouchEvent',
        { type: 'touchMove', touchPoints: [{ x: 240, y: 380, id: 1 }] },
        pageSession,
      );
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }, pageSession);
      await sleep(200);
      await closeActiveOverlayViaExit();
      console.log('  [PASS] 4B Android 390x844 touch viewport & Exit button bounds verified');
    }

    // =========================================================================
    // SUITE 5: Auto-Exit WebXR on New Page Load & Clean Popup Controls
    // =========================================================================
    console.log('\n--- Suite 5: Auto-Exit WebXR on New Page Load ---');
    await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: false }, pageSession);
    await cdp.send(
      'Emulation.setUserAgentOverride',
      { userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/145.0.0.0 Safari/537.36' },
      pageSession,
    );
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false },
      pageSession,
    );

    // 5A: Open Season 1 video page, enable WebXR mock, and enter immersive-vr via 3D button
    await cdp.send('Page.navigate', { url: `${baseUrl}/season1.html` }, pageSession);
    let s1Btn = null;
    const s1Deadline = Date.now() + 12000;
    while (!s1Btn && Date.now() < s1Deadline) {
      await sleep(250);
      const urlRes = await cdp.send(
        'Runtime.evaluate',
        { expression: 'location.pathname', returnByValue: true },
        pageSession,
      );
      if (urlRes.result.value !== '/season1.html') {
        continue;
      }
      const s1Dom = await inspectDomState();
      s1Btn = s1Dom.topDetectorButtons.find((b) => b.title.includes('video')) ?? null;
    }
    assert(s1Btn, 'Missing detector button on /season1.html');
    const s1ExtCtxId = getExtensionContextId();
    assert(s1ExtCtxId, 'Missing isolated content-script context on /season1.html');
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: buildWebXrMockScript({ 'immersive-vr': true, 'immersive-ar': false }),
        returnByValue: true,
      },
      pageSession,
    );
    await sleep(150);
    const freshS1Btn =
      (await inspectDomState()).topDetectorButtons.find((b) => b.title.includes('video')) ?? s1Btn;
    const s1ClickPos = await clickNode(freshS1Btn.nodeId);
    let s1XrOv = null;
    for (let i = 0; i < 40; i++) {
      s1XrOv = (await inspectDomState()).overlays[0] ?? null;
      if (s1XrOv && s1XrOv.xrText === 'Exit WebXR') {
        break;
      }
      await sleep(100);
    }
    if (s1XrOv?.xrText !== 'Exit WebXR') {
      const dbg = await cdp.send(
        'Runtime.evaluate',
        {
          contextId: s1ExtCtxId,
          expression:
            '({ sessions: window.__XR_TEST_STATE__?.sessions?.length, ' +
            'frames: window.__XR_TEST_STATE__?.framesRendered, ' +
            'ended: window.__XR_TEST_STATE__?.endedCount, ' +
            'hasXr: Boolean(navigator.xr) })',
          returnByValue: true,
        },
        pageSession,
      );
      assert.fail(
        `Expected active immersive-vr session on /season1.html ` +
          `(ov=${JSON.stringify(s1XrOv)}, click=${JSON.stringify({ x: s1ClickPos.x, y: s1ClickPos.y })}, ` +
          `xr=${JSON.stringify(dbg.result.value)}, errs=${JSON.stringify(runtimeErrors)})`,
      );
    }
    // Wait until cold-start auto-reanchor window (>15 frames) settles before recenter tests.
    for (let i = 0; i < 40; i++) {
      const fRes = await cdp.send(
        'Runtime.evaluate',
        {
          contextId: s1ExtCtxId,
          expression: 'window.__XR_TEST_STATE__?.framesRendered ?? 0',
          returnByValue: true,
        },
        pageSession,
      );
      if (Number(fRes.result.value) > 16) break;
      await sleep(80);
    }
    console.log('  [PASS] 5A Season 1 video entered immersive-vr');

    // 5B: Video-Mode Controller & OpenXR Runtime Recenter Regression Suite
    // Default video distance=2.7m -> absZ=2.2m, scale=2.2/1.68=1.309524, dockTopY=-1.012
    const vidScale = 2.2 / 1.68;
    const vidDockTopY = -2.2 * 0.46;
    const vidPlayPauseY = 1.65 + (vidDockTopY - 0.222 * vidScale);
    const vidRecenterX = 0.67 * vidScale;
    const vidRecenterY = 1.65 + (vidDockTopY - 0.362 * vidScale);
    const vidZ = -2.2;
    const rotXZ = (lx, lz, yaw) => ({
      x: lx * Math.cos(yaw) + lz * Math.sin(yaw),
      z: -lx * Math.sin(yaw) + lz * Math.cos(yaw),
    });
    const getS1VideoPaused = async () => {
      const r = await cdp.send(
        'Runtime.evaluate',
        { expression: 'Boolean(document.getElementById("season-video")?.paused)', returnByValue: true },
        pageSession,
      );
      return Boolean(r.result.value);
    };
    const clickPlayPauseAtYaw = async (yaw) => {
      const p = rotXZ(0, vidZ, yaw);
      const expr =
        `window.__XR_TEST_STATE__.fireSelectAt(` +
        `${p.x.toFixed(4)}, ${vidPlayPauseY.toFixed(4)}, ${p.z.toFixed(4)})`;
      await cdp.send('Runtime.evaluate', { contextId: s1ExtCtxId, expression: expr }, pageSession);
      await sleep(140);
    };
    const assertAnchorMovedTo = async (oldYaw, newYaw, label) => {
      const p0 = await getS1VideoPaused();
      await clickPlayPauseAtYaw(oldYaw);
      const pAfterOld = await getS1VideoPaused();
      if (pAfterOld !== p0) {
        const stRes = await cdp.send(
          'Runtime.evaluate',
          {
            contextId: s1ExtCtxId,
            expression:
              '({ frames: window.__XR_TEST_STATE__?.framesRendered, ' +
              'dt: window.__XR_TEST_STATE__?.lastFrameDtMs, ' +
              'yaw: window.__XR_TEST_STATE__?.headYaw, ' +
              'log: window.__XR_TEST_STATE__?.frameLog })',
            returnByValue: true,
          },
          pageSession,
        );
        assert.fail(
          `${label}: old anchor yaw=${oldYaw} should miss play/pause ` +
            `(p0=${p0}, pAfterOld=${pAfterOld}, xr=${JSON.stringify(stRes.result.value)})`,
        );
      }
      await clickPlayPauseAtYaw(newYaw);
      const pAfterNew = await getS1VideoPaused();
      assert.notEqual(pAfterNew, p0, `${label}: new anchor yaw=${newYaw} must hit play/pause`);
      // Restore playing state for next check.
      if (pAfterNew) {
        await clickPlayPauseAtYaw(newYaw);
      }
    };

    const waitXrFrames = async (minDelta = 2) => {
      const startRes = await cdp.send(
        'Runtime.evaluate',
        {
          contextId: s1ExtCtxId,
          expression: 'window.__XR_TEST_STATE__?.framesRendered ?? 0',
          returnByValue: true,
        },
        pageSession,
      );
      const target = Number(startRes.result.value) + minDelta;
      const deadline = Date.now() + 25000;
      while (Date.now() < deadline) {
        await sleep(40);
        const curRes = await cdp.send(
          'Runtime.evaluate',
          {
            contextId: s1ExtCtxId,
            expression: 'window.__XR_TEST_STATE__?.framesRendered ?? 0',
            returnByValue: true,
          },
          pageSession,
        );
        if (Number(curRes.result.value) >= target) {
          return;
        }
      }
    };

    // 5B-1: Held capacitive grip (buttons[1]) + squeezestart + selectstart->select wrist recoil
    //       on video-mode CENTER must NOT be swallowed and must recenter to yaw=0.75.
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const st = window.__XR_TEST_STATE__;
          st.headYaw = 0.75;
          st.setButton(1, false, 0.75);
        })()`,
      },
      pageSession,
    );
    await waitXrFrames(2);
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const st = window.__XR_TEST_STATE__;
          st.fireSqueezeStart();
          st.fireSelectStartAndRecoil(
            ${vidRecenterX.toFixed(4)}, ${vidRecenterY.toFixed(4)}, ${vidZ},
            0, 2.3, ${vidZ}
          );
        })()`,
      },
      pageSession,
    );
    await waitXrFrames(2);
    await assertAnchorMovedTo(0, 0.75, '5B-1 grip-held + recoil CENTER recenter');

    // 5B-2: Direct non-blurring OpenXR origin-snap recenter (single-frame teleport from 0.75 to 0
    //       at (0, 1.65, 0) + identity) must recenter back to yaw=0 (regression: isZeroIdentityPose).
    await cdp.send(
      'Runtime.evaluate',
      { contextId: s1ExtCtxId, expression: 'window.__XR_TEST_STATE__.headYaw = 0;' },
      pageSession,
    );
    await waitXrFrames(2);
    await assertAnchorMovedTo(0.75, 0, '5B-2 direct non-blurring origin-snap recenter');

    // 5B-3: Delayed post-blur OpenXR recenter (visible-blurred -> visible, pose jumps 2 frames later).
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const st = window.__XR_TEST_STATE__;
          st.setVisibility('visible-blurred');
          st.setVisibility('visible');
          st.scheduleYawAfterFrames(-0.65, 2);
        })()`,
      },
      pageSession,
    );
    await waitXrFrames(4);
    await assertAnchorMovedTo(0, -0.65, '5B-3 delayed post-blur runtime recenter');

    // 5B-4: Light trackpad thumb rest (buttons[2].value=0.35) must NOT latch and block a real click.
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const st = window.__XR_TEST_STATE__;
          st.headYaw = 0.55;
          st.setButton(2, false, 0.35);
        })()`,
      },
      pageSession,
    );
    await waitXrFrames(2);
    // Anchor must still be at -0.65 before deliberate click!
    const beforePadClick = await getS1VideoPaused();
    await clickPlayPauseAtYaw(-0.65);
    assert.notEqual(
      await getS1VideoPaused(),
      beforePadClick,
      '5B-4 light trackpad touch must not prematurely recenter away from yaw=-0.65',
    );
    if (await getS1VideoPaused()) {
      await clickPlayPauseAtYaw(-0.65);
    }
    await cdp.send(
      'Runtime.evaluate',
      { contextId: s1ExtCtxId, expression: 'window.__XR_TEST_STATE__.setButton(2, true, 1.0);' },
      pageSession,
    );
    await waitXrFrames(2);
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const st = window.__XR_TEST_STATE__;
          st.setButton(2, false, 0);
          st.setButton(1, false, 0);
        })()`,
      },
      pageSession,
    );
    await waitXrFrames(2);
    await assertAnchorMovedTo(-0.65, 0.55, '5B-4 trackpad deliberate click after thumb rest');

    // 5B-6: CENTER trigger-press (`selectstart`) that recoils onto adjacent EXIT (`0.91 * vidScale`)
    //       MUST recenter cleanly to yaw=0.82 AND keep the WebXR session open!
    const vidExitX = 0.91 * vidScale;
    const vidCenterAt55 = rotXZ(vidRecenterX, vidZ, 0.55);
    const vidExitAt55 = rotXZ(vidExitX, vidZ, 0.55);
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const st = window.__XR_TEST_STATE__;
          st.headYaw = 0.82;
          st.fireSelectStartAndRecoil(
            ${vidCenterAt55.x.toFixed(4)}, ${vidRecenterY.toFixed(4)}, ${vidCenterAt55.z.toFixed(4)},
            ${vidExitAt55.x.toFixed(4)}, ${vidRecenterY.toFixed(4)}, ${vidExitAt55.z.toFixed(4)}
          );
        })()`,
      },
      pageSession,
    );
    await waitXrFrames(2);
    assert.equal(
      (await inspectDomState()).overlays.length,
      1,
      '5B-6 CENTER recoil onto EXIT must not close XR',
    );
    await assertAnchorMovedTo(0.55, 0.82, '5B-6 CENTER recoil onto EXIT recenters cleanly');

    // 5B-7: Seated off-origin (x=0.65, z=0.45) single-frame runtime recenter yaw teleport back to 0.
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: 'window.__XR_TEST_STATE__.headPos = { x: 0.65, y: 1.65, z: 0.45 };',
      },
      pageSession,
    );
    await waitXrFrames(2);
    await cdp.send(
      'Runtime.evaluate',
      { contextId: s1ExtCtxId, expression: 'window.__XR_TEST_STATE__.headYaw = 0;' },
      pageSession,
    );
    await waitXrFrames(2);
    await assertAnchorMovedTo(0.82, 0, '5B-7 seated off-origin runtime recenter');
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: 'window.__XR_TEST_STATE__.headPos = { x: 0, y: 1.65, z: 0 };',
      },
      pageSession,
    );
    await waitXrFrames(2);

    // 5B-5: Controller thumbstick left/right rewinds (-10s) and fast-forwards (+10s) playback.
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const v = document.getElementById('season-video');
          let fakeTime = 30;
          Object.defineProperty(v, 'duration', { configurable: true, get: () => 120 });
          Object.defineProperty(v, 'currentTime', {
            configurable: true,
            get: () => fakeTime,
            set: (val) => { fakeTime = Number(val); },
          });
          window.__XR_TEST_STATE__.setAxes([0, 0, 0.85, 0]);
        })()`,
      },
      pageSession,
    );
    await waitXrFrames(2);
    const afterFwdTime = (
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: s1ExtCtxId,
          expression: 'document.getElementById("season-video").currentTime',
          returnByValue: true,
        },
        pageSession,
      )
    ).result.value;
    assert.equal(afterFwdTime, 40, '5B-5 thumbstick right must fast-forward +10s');

    await cdp.send(
      'Runtime.evaluate',
      { contextId: s1ExtCtxId, expression: 'window.__XR_TEST_STATE__.setAxes([0, 0, 0, 0]);' },
      pageSession,
    );
    await waitXrFrames(2);
    await cdp.send(
      'Runtime.evaluate',
      { contextId: s1ExtCtxId, expression: 'window.__XR_TEST_STATE__.setAxes([0, 0, -0.85, 0]);' },
      pageSession,
    );
    await waitXrFrames(2);
    const afterRewTime = (
      await cdp.send(
        'Runtime.evaluate',
        {
          contextId: s1ExtCtxId,
          expression: 'document.getElementById("season-video").currentTime',
          returnByValue: true,
        },
        pageSession,
      )
    ).result.value;
    assert.equal(afterRewTime, 30, '5B-5 thumbstick left must rewind -10s');

    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          const v = document.getElementById('season-video');
          window.__XR_TEST_STATE__.setAxes([0, 0, 0, 0]);
          delete v.duration;
          delete v.currentTime;
        })()`,
      },
      pageSession,
    );
    console.log(
      '  [PASS] 5B Video-mode controller & runtime recenter + thumbstick seek verified ' +
        '(grip+recoil CENTER, origin-snap, delayed blur, trackpad non-latch, stick +/-10s)',
    );

    // Record XRSession.end() calls in same-origin sessionStorage so we can verify after navigation.
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: s1ExtCtxId,
        expression: `(() => {
          sessionStorage.setItem('__xr_ended_on_unload', '0');
          const sess = window.__XR_TEST_STATE__?.sessions?.at(-1);
          if (!sess) return false;
          const origEnd = sess.end.bind(sess);
          sess.end = () => {
            const next = Number(sessionStorage.getItem('__xr_ended_on_unload') || '0') + 1;
            sessionStorage.setItem('__xr_ended_on_unload', String(next));
            return origEnd();
          };
          return true;
        })()`,
        returnByValue: true,
      },
      pageSession,
    );

    // 5C: Navigate to /season2.html -> WebXR must exit cleanly on unload & new page has 0 overlays
    await cdp.send(
      'Runtime.evaluate',
      { expression: `window.location.href = ${JSON.stringify(`${baseUrl}/season2.html`)};` },
      pageSession,
    );
    let s2Btn = null;
    const s2Deadline = Date.now() + 12000;
    while (Date.now() < s2Deadline) {
      await sleep(250);
      const urlRes = await cdp.send(
        'Runtime.evaluate',
        { expression: 'location.pathname', returnByValue: true },
        pageSession,
      );
      if (urlRes.result.value === '/season2.html') {
        const s2Dom = await inspectDomState();
        s2Btn = s2Dom.topDetectorButtons.find((b) => b.title.includes('video')) ?? null;
        if (s2Btn) {
          break;
        }
      }
    }
    await sleep(900);
    const s2FinalDom = await inspectDomState();
    const unloadEndRes = await cdp.send(
      'Runtime.evaluate',
      { expression: `Number(sessionStorage.getItem('__xr_ended_on_unload') || '0')`, returnByValue: true },
      pageSession,
    );
    assert.equal(
      unloadEndRes.result.value,
      1,
      `Expected XRSession.end() to fire exactly once on page load, got ${unloadEndRes.result.value}`,
    );
    assert.equal(
      s2FinalDom.overlays.length,
      0,
      'New page load must stay cleanly exited from WebXR with 0 auto-opened overlays',
    );
    assert(s2Btn, 'Expected normal 3D detector button ready on /season2.html');
    console.log('  [PASS] 5C New page load auto-exited WebXR cleanly (end()=1, overlays=0, 3D button ready)');

    // 5D: Verify popup Nonstop Cross-Page VR (XR Tab) controls were removed
    const verifyPopup = await cdp.send('Target.createTarget', {
      url: `chrome-extension://${extId}/popup.html`,
    });
    const { sessionId: verifyPopupSession } = await cdp.send('Target.attachToTarget', {
      targetId: verifyPopup.targetId,
      flatten: true,
    });
    await sleep(450);
    const popupCheck = await cdp.send(
      'Runtime.evaluate',
      {
        expression: `({
          hasToggle: Boolean(document.getElementById('nonstop-cross-page-vr')),
          hasLaunchBtn: Boolean(document.getElementById('launch-xr-tab')),
        })`,
        returnByValue: true,
      },
      verifyPopupSession,
    );
    await cdp.send('Target.closeTarget', { targetId: verifyPopup.targetId });
    assert.equal(popupCheck.result.value.hasToggle, false, 'Nonstop Cross-Page VR toggle should be removed');
    assert.equal(popupCheck.result.value.hasLaunchBtn, false, 'Launch XR Tab button should be removed');
    console.log('  [PASS] 5D Popup XR Tab toggle & launch button confirmed removed');

    assert.equal(runtimeErrors.length, 0, `Unexpected runtime exceptions: ${JSON.stringify(runtimeErrors)}`);
    console.log('\n[ALL E2E SUITES PASSED] 0 runtime/WebGL errors across all 5 suites.');
  } finally {
    cdp.close();
    chrome.kill('SIGKILL');
    await sleep(300);
    server.close();
    try {
      fs.rmSync(PROFILE_DIR, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    } catch {
      // Ignore transient Chromium lockfile cleanup race on Windows/Linux.
    }
  }
}

run().catch((err) => {
  console.error('[E2E FAILED]', err);
  process.exit(1);
});
