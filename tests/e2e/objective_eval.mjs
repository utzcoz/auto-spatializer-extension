#!/usr/bin/env node
/**
 * Live Chrome WebGL2/WebXR Objective Spatializer Evaluation Runner
 *
 * Launches real Chrome with the built MV3 extension, spatializes a synthetic
 * foreground-person + straight-grid reference scene, and measures pixel-level
 * objective metrics:
 *   1. Stereo SBS Disparity (overall & foreground-vs-background separation)
 *   2. Center-Eye Straight-Line Non-Waving Linearity (verifies ray-aligned geometry)
 *   3. Stereo Window Edge Feathering Ratio
 *   4. VR Comfort Mode Disparity Reduction Ratio
 *   5. Inference Latency & Zero Runtime/WebGL Errors
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '../..');
const distDir = path.join(rootDir, 'dist');

function findChromeBinary() {
  for (const candidate of [
    process.env.CHROME_PATH,
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ]) {
    if (candidate && fs.existsSync(candidate)) return candidate;
  }
  throw new Error('No Chrome/Chromium binary found (set CHROME_PATH)');
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function decodePngRgba(pngBuffer) {
  let offset = 8;
  let width = 0;
  let height = 0;
  let colorType = 6;
  const idat = [];
  while (offset < pngBuffer.length) {
    const len = pngBuffer.readUInt32BE(offset);
    const type = pngBuffer.toString('ascii', offset + 4, offset + 8);
    const data = pngBuffer.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      colorType = data[9];
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const bpp = colorType === 6 ? 4 : 3;
  const stride = width * bpp;
  const unpacked = new Uint8Array(width * height * bpp);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const srcRow = y * (stride + 1) + 1;
    const dstRow = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? unpacked[dstRow + x - bpp] : 0;
      const b = y > 0 ? unpacked[dstRow - stride + x] : 0;
      const c = x >= bpp && y > 0 ? unpacked[dstRow - stride + x - bpp] : 0;
      let val = raw[srcRow + x];
      if (filter === 1) val = (val + a) & 0xff;
      else if (filter === 2) val = (val + b) & 0xff;
      else if (filter === 3) val = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        val = (val + pr) & 0xff;
      }
      unpacked[dstRow + x] = val;
    }
  }
  if (bpp === 4) {
    return { width, height, rgba: unpacked };
  }
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0, j = 0; i < unpacked.length; i += 3, j += 4) {
    rgba[j] = unpacked[i];
    rgba[j + 1] = unpacked[i + 1];
    rgba[j + 2] = unpacked[i + 2];
    rgba[j + 3] = 255;
  }
  return { width, height, rgba };
}

function sbsDisparity(img, ex0, ey0, ex1, ey1) {
  const halfW = Math.floor(img.width / 2);
  const x0 = Math.max(0, Math.floor(halfW * ex0));
  const x1 = Math.min(halfW, Math.ceil(halfW * ex1));
  const y0 = Math.max(0, Math.floor(img.height * ey0));
  const y1 = Math.min(img.height, Math.ceil(img.height * ey1));
  let sum = 0;
  let max = 0;
  let count = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const ia = (y * img.width + x) * 4;
      const ib = (y * img.width + x + halfW) * 4;
      const d =
        (Math.abs(img.rgba[ia] - img.rgba[ib]) +
          Math.abs(img.rgba[ia + 1] - img.rgba[ib + 1]) +
          Math.abs(img.rgba[ia + 2] - img.rgba[ib + 2])) /
        3;
      sum += d;
      if (d > max) max = d;
      count++;
    }
  }
  return { mean: sum / Math.max(1, count), max };
}

/**
 * Measures straightness (horizontal stdDev in px) of bright vertical reference
 * bars rendered on the background grid in center-eye parallax view.
 * Ray-aligned projection keeps straight vertical bars straight (< 1.5px jitter).
 */
function measureVerticalLineLinearity(img, xMinFrac, xMaxFrac, y0Frac, y1Frac) {
  const x0 = Math.floor(img.width * xMinFrac);
  const x1 = Math.ceil(img.width * xMaxFrac);
  const y0 = Math.floor(img.height * y0Frac);
  const y1 = Math.ceil(img.height * y1Frac);
  const peaks = [];
  for (let y = y0; y < y1; y += 2) {
    let bestX = -1;
    let bestLum = -1;
    for (let x = x0; x < x1; x++) {
      const i = (y * img.width + x) * 4;
      const lum = img.rgba[i] * 0.299 + img.rgba[i + 1] * 0.587 + img.rgba[i + 2] * 0.114;
      if (lum > bestLum) {
        bestLum = lum;
        bestX = x;
      }
    }
    if (bestLum > 170) peaks.push(bestX);
  }
  if (peaks.length < 10) return { samples: peaks.length, stdDevPx: 99 };
  const mean = peaks.reduce((a, b) => a + b, 0) / peaks.length;
  const variance = peaks.reduce((s, v) => s + (v - mean) * (v - mean), 0) / peaks.length;
  return { samples: peaks.length, stdDevPx: Math.sqrt(variance) };
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 1;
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
  ready() {
    return new Promise((res, rej) => {
      this.ws.addEventListener('open', res, { once: true });
      this.ws.addEventListener('error', rej, { once: true });
    });
  }
  onEvent(fn) {
    this.listeners.push(fn);
  }
  send(method, params = {}, sessionId) {
    const id = this.id++;
    const body = { id, method, params };
    if (sessionId) body.sessionId = sessionId;
    this.ws.send(JSON.stringify(body));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject, method }));
  }
  close() {
    this.ws.close();
  }
}

const EVAL_HTML = `<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Objective Spatializer Eval Scene</title></head>
<body style="margin:0;background:#0b1120;display:flex;align-items:center;
  justify-content:center;height:100vh;">
  <canvas id="scene" width="960" height="540" style="width:960px;height:540px;"></canvas>
  <script>
    const c = document.getElementById('scene');
    const ctx = c.getContext('2d');
    // Architectural background with crisp vertical reference stripes (left & right walls)
    const bg = ctx.createLinearGradient(0, 0, 0, 540);
    bg.addColorStop(0, '#1e293b');
    bg.addColorStop(1, '#0f172a');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 960, 540);
    // Perspective floor & ceiling lines
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 3;
    for (let i = 0; i <= 10; i++) {
      ctx.beginPath();
      ctx.moveTo(0, 340 + i * 20);
      ctx.lineTo(960, 340 + i * 20);
      ctx.stroke();
    }
    // Crisp bright vertical reference pillars on left (x=180) and right (x=780)
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(173, 40, 14, 460);
    ctx.fillRect(773, 40, 14, 460);
    // Foreground portrait silhouette (head + shoulders + high-contrast clothing)
    ctx.fillStyle = '#020617';
    ctx.beginPath();
    ctx.ellipse(480, 480, 175, 190, 0, 0, Math.PI * 2);
    ctx.fill();
    const jacket = ctx.createLinearGradient(340, 300, 620, 540);
    jacket.addColorStop(0, '#38bdf8');
    jacket.addColorStop(1, '#1d4ed8');
    ctx.fillStyle = jacket;
    ctx.beginPath();
    ctx.ellipse(480, 490, 155, 175, 0, 0, Math.PI * 2);
    ctx.fill();
    // Face & hair
    ctx.fillStyle = '#fde68a';
    ctx.beginPath();
    ctx.ellipse(480, 215, 72, 92, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#1e1b4b';
    ctx.beginPath();
    ctx.arc(480, 180, 74, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(454, 210, 7, 0, Math.PI * 2);
    ctx.arc(506, 210, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#9a3412';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(480, 240, 24, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();
  </script>
</body>
</html>`;

async function run() {
  assert(
    fs.existsSync(path.join(distDir, 'manifest.json')),
    'dist/ missing — run ./scripts/build-venv.sh first',
  );
  const iblAssetPath = path.join(distDir, 'assets/venice_sunrise_ibl.jpg');
  assert(fs.existsSync(iblAssetPath), 'Packaged IBL asset dist/assets/venice_sunrise_ibl.jpg missing');
  const iblBytes = fs.readFileSync(iblAssetPath);
  assert.equal(iblBytes[0], 0xff, 'Expected valid JPEG SOI byte 0 for packaged IBL');
  assert.equal(iblBytes[1], 0xd8, 'Expected valid JPEG SOI byte 1 for packaged IBL');
  assert(iblBytes.length > 500_000, 'Expected high-resolution 4K packaged IBL (>500 KB)');
  const chromeBin = findChromeBinary();

  const modelsDir = path.join(rootDir, 'models');
  const server = http.createServer((req, res) => {
    const reqUrl = req.url || '/';
    if (reqUrl.startsWith('/models/')) {
      const file = path.join(modelsDir, path.basename(reqUrl));
      if (fs.existsSync(file)) {
        res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(EVAL_HTML);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;
  const url = `${baseUrl}/`;

  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-obj-eval-'));
  const chrome = spawn(
    chromeBin,
    [
      `--user-data-dir=${userDataDir}`,
      '--remote-debugging-port=0',
      '--enable-unsafe-extension-debugging',
      '--no-first-run',
      '--no-default-browser-check',
      '--window-size=1280,820',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
      '--ignore-gpu-blocklist',
      '--headless=new',
      'about:blank',
    ],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  );

  let wsUrl = '';
  const stderrLines = [];
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools')), 15000);
    chrome.stderr.on('data', (chunk) => {
      const text = chunk.toString();
      stderrLines.push(text);
      const m = text.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        wsUrl = m[1];
        clearTimeout(timer);
        resolve();
      }
    });
  });

  const cdp = new CdpClient(wsUrl);
  await cdp.ready();

  try {
    const loaded = await cdp.send('Extensions.loadUnpacked', { path: distDir });
    const extId = loaded.id;
    if (fs.existsSync(path.join(modelsDir, 'model_q4.onnx'))) {
      const popupTarget = await cdp.send('Target.createTarget', {
        url: `chrome-extension://${extId}/popup.html`,
      });
      const { sessionId: popupSession } = await cdp.send('Target.attachToTarget', {
        targetId: popupTarget.targetId,
        flatten: true,
      });
      await sleep(400);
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
    }

    const pageTarget = await cdp.send('Target.createTarget', { url });
    const { sessionId } = await cdp.send('Target.attachToTarget', {
      targetId: pageTarget.targetId,
      flatten: true,
    });

    const runtimeErrors = [];
    cdp.onEvent((msg) => {
      if (msg.sessionId === sessionId && msg.method === 'Runtime.exceptionThrown') {
        runtimeErrors.push(msg.params.exceptionDetails?.text || 'exception');
      }
    });

    await cdp.send('Page.enable', {}, sessionId);
    await cdp.send('DOM.enable', {}, sessionId);
    await cdp.send('Runtime.enable', {}, sessionId);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 1280, height: 820, deviceScaleFactor: 1, mobile: false },
      sessionId,
    );
    await sleep(1600);

    async function inspect() {
      const { root } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true }, sessionId);
      const out = { buttons: [], overlay: null };
      const attrs = (n) => {
        const m = {};
        const a = n.attributes || [];
        for (let i = 0; i < a.length; i += 2) m[a[i]] = a[i + 1];
        return m;
      };
      const textOf = (n) => {
        if (n.nodeType === 3) return n.nodeValue || '';
        return (n.children || []).map(textOf).join('');
      };
      const walkOverlay = (n, info) => {
        const m = attrs(n);
        if (m['data-role'] === 'status') info.status = textOf(n).trim();
        if (m['data-role'] === 'preview-mode') info.previewId = n.nodeId;
        if (m['data-role'] === 'comfort') info.comfortId = n.nodeId;
        if (m['data-role'] === 'canvas') info.canvasId = n.nodeId;
        for (const c of n.children || []) walkOverlay(c, info);
      };
      const walk = (n) => {
        const m = attrs(n);
        if (m['data-auto-spatializer-host'] && n.shadowRoots?.[0]) {
          const walkHost = (hn) => {
            if (hn.nodeName === 'BUTTON') out.buttons.push(hn.nodeId);
            for (const c of hn.children || []) walkHost(c);
          };
          walkHost(n.shadowRoots[0]);
        }
        if (m['data-auto-spatializer-overlay'] && n.shadowRoots?.[0]) {
          out.overlay = {};
          walkOverlay(n.shadowRoots[0], out.overlay);
        }
        for (const c of n.children || []) walk(c);
        for (const sr of n.shadowRoots || []) walk(sr);
      };
      walk(root);
      return out;
    }

    async function clickNode(nodeId) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId }, sessionId);
      const q = box.model.content;
      const x = (q[0] + q[4]) / 2;
      const y = (q[1] + q[5]) / 2;
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x, y, button: 'left', clickCount: 1 },
        sessionId,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 },
        sessionId,
      );
    }

    async function setVal(nodeId, value, evName) {
      const { object } = await cdp.send('DOM.resolveNode', { nodeId }, sessionId);
      await cdp.send(
        'Runtime.callFunctionOn',
        {
          objectId: object.objectId,
          functionDeclaration: `function(v, ev) {
            if (this.type === 'checkbox') this.checked = Boolean(v);
            else this.value = String(v);
            this.dispatchEvent(new Event(ev, { bubbles: true }));
          }`,
          arguments: [{ value }, { value: evName }],
        },
        sessionId,
      );
    }

    async function captureCanvasPng(nodeId) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId }, sessionId);
      const q = box.model.content;
      const { data } = await cdp.send(
        'Page.captureScreenshot',
        {
          format: 'png',
          clip: {
            x: q[0],
            y: q[1],
            width: Math.max(16, q[4] - q[0]),
            height: Math.max(16, q[5] - q[1]),
            scale: 1,
          },
        },
        sessionId,
      );
      return decodePngRgba(Buffer.from(data, 'base64'));
    }

    const s0 = await inspect();
    assert(s0.buttons.length >= 1, 'Expected 3D button on synthetic portrait canvas');
    await clickNode(s0.buttons[0]);

    let ov = null;
    for (let i = 0; i < 60; i++) {
      const st = await inspect();
      if (st.overlay?.status?.includes('Depth Anything V2 (') && st.overlay.status.includes('ms)')) {
        ov = st.overlay;
        break;
      }
      await sleep(250);
    }
    assert(ov, 'Timed out waiting for Depth Anything V2 inference');
    await sleep(600); // allow 420ms depth relief fade-in to reach 100%

    // 1. Center-eye straight-line non-waving check (left & right vertical reference pillars)
    const centerImg = await captureCanvasPng(ov.canvasId);
    const leftLine = measureVerticalLineLinearity(centerImg, 0.1, 0.38, 0.25, 0.72);
    const rightLine = measureVerticalLineLinearity(centerImg, 0.62, 0.9, 0.25, 0.72);

    // 2. SBS stereo separation (default portrait + FOCUS: POP)
    await setVal(ov.previewId, 'sbs', 'change');
    await sleep(350);
    const sbsPop = await captureCanvasPng(ov.canvasId);
    const fgDisp = sbsDisparity(sbsPop, 0.36, 0.24, 0.64, 0.78);
    const overallPop = sbsDisparity(sbsPop, 0.14, 0.18, 0.86, 0.82);

    // 3. Comfort mode disparity reduction + stereo-window border feathering
    await setVal(ov.comfortId, true, 'change');
    await sleep(350);
    const sbsComfort = await captureCanvasPng(ov.canvasId);
    const comfortEdgeDisp = sbsDisparity(sbsComfort, 0.01, 0.24, 0.05, 0.78);
    const overallComfort = sbsDisparity(sbsComfort, 0.14, 0.18, 0.86, 0.82);

    const linearityStdPx = Math.max(leftLine.stdDevPx, rightLine.stdDevPx);
    const edgeFeatherRatio = comfortEdgeDisp.mean / Math.max(0.01, overallPop.mean);
    const comfortRatio = overallComfort.mean / Math.max(0.01, overallPop.mean);

    const summary = {
      status: ov.status,
      runtimeErrors: runtimeErrors.length,
      centerLineLinearityStdPx: Number(linearityStdPx.toFixed(3)),
      sbsForegroundDisparityMean: Number(fgDisp.mean.toFixed(2)),
      sbsForegroundDisparityMax: Number(fgDisp.max.toFixed(1)),
      sbsOverallPopMean: Number(overallPop.mean.toFixed(2)),
      sbsComfortMean: Number(overallComfort.mean.toFixed(2)),
      comfortDisparityRatio: Number(comfortRatio.toFixed(3)),
      edgeFeatherRatio: Number(edgeFeatherRatio.toFixed(3)),
    };

    console.log('\n=== Live WebGL2/ORT Objective Pixel Evaluation ===');
    console.log(JSON.stringify(summary, null, 2));

    assert.equal(runtimeErrors.length, 0, `Runtime errors: ${runtimeErrors.join('; ')}`);
    assert(
      linearityStdPx < 2.0,
      `Center-eye vertical line waving too high: stdDev=${linearityStdPx.toFixed(2)}px`,
    );
    assert(
      fgDisp.mean >= 0.8 && fgDisp.max >= 25,
      `Foreground SBS stereo too weak: mean=${fgDisp.mean.toFixed(2)}, max=${fgDisp.max.toFixed(1)}`,
    );
    assert(
      edgeFeatherRatio < 0.2,
      `Stereo window edge feathering too high: ratio=${edgeFeatherRatio.toFixed(3)}`,
    );
    assert(
      overallComfort.mean < overallPop.mean,
      `Comfort mode (${overallComfort.mean.toFixed(2)}) did not reduce ` +
        `disparity below POP (${overallPop.mean.toFixed(2)})`,
    );

    console.log('[OBJECTIVE LIVE PIXEL EVAL PASSED]');
  } finally {
    cdp.close();
    chrome.kill('SIGTERM');
    await new Promise((r) => chrome.once('exit', r));
    server.close();
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // Ignore transient temp dir cleanup races.
    }
  }
}

run().catch((err) => {
  console.error('[OBJECTIVE LIVE PIXEL EVAL FAILED]', err);
  process.exit(1);
});
