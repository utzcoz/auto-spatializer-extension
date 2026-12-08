#!/usr/bin/env node
/**
 * Generates 1280x800 showcase screenshots (README + Chrome Web Store ready)
 * using real Linux Chrome with the built MV3 extension loaded from dist/.
 *
 * Outputs to docs/screenshots/:
 *   01-hover-launcher.png       — Non-breaking "3D WebXR" floating hover pill
 *   02-spatial-3d-parallax.png  — Live 3D Parallax overlay with local AI depth & toolbar
 *   03-stereoscopic-sbs.png     — Live Stereoscopic Side-by-Side (SBS) + GPU SR
 *   04-360-panorama-spatial.png — Live 4K 360° equirectangular panorama spatialization
 *   05-extension-popup.png      — Material 3 Expressive popup over the live spatial page
 */
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const distDir = path.join(rootDir, 'dist');
const fixturesDir = path.join(rootDir, 'tests', 'e2e', 'fixtures');
const publicAssetsDir = path.join(rootDir, 'public', 'assets');
const modelsDir = path.join(rootDir, 'models');
const outDir = path.join(rootDir, 'docs', 'screenshots');

const SHOT_W = 1280;
const SHOT_H = 800;

function findChromeBinary() {
  for (const candidate of [
    process.env.CHROME_PATH,
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ]) {
    if (candidate && fs.existsSync(candidate)) return candidate;
  }
  throw new Error('No Linux Chrome/Chromium binary found (set CHROME_PATH)');
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 1;
    this.pending = new Map();
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}`));
          else p.resolve(msg.result);
        }
      }
    });
  }
  ready() {
    return new Promise((res, rej) => {
      this.ws.addEventListener('open', res, { once: true });
      this.ws.addEventListener('error', rej, { once: true });
    });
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

function makeGalleryPageHtml() {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Spatial Media Showcase</title>
  <style>
    * { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at 20% 0%, #1d2542 0%, #0d111d 55%, #080b12 100%);
      color: #eef2ff;
    }
    .topbar {
      height: 58px; padding: 0 32px; display: flex; align-items: center;
      justify-content: space-between; border-bottom: 1px solid rgba(148, 163, 184, 0.14);
      background: rgba(11, 15, 26, 0.72); backdrop-filter: blur(12px);
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; }
    .dot {
      width: 10px; height: 10px; border-radius: 50%;
      background: linear-gradient(135deg, #60a5fa, #a78bfa);
    }
    .pills { display: flex; gap: 10px; font-size: 13px; color: #cbd5e1; }
    .pill {
      padding: 6px 14px; border-radius: 999px;
      background: rgba(148, 163, 184, 0.12); border: 1px solid rgba(148, 163, 184, 0.18);
    }
    .pill.active {
      background: rgba(99, 102, 241, 0.28); color: #e0e7ff;
      border-color: rgba(129, 140, 248, 0.5);
    }
    .grid {
      display: grid; grid-template-columns: 1.55fr 1fr; gap: 24px;
      padding: 28px 32px; height: calc(100% - 58px); align-items: stretch;
    }
    .card {
      background: rgba(15, 23, 42, 0.66); border: 1px solid rgba(148, 163, 184, 0.16);
      border-radius: 22px; overflow: hidden; display: flex; flex-direction: column;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.42);
    }
    .card img { width: 100%; flex: 1; min-height: 0; object-fit: cover; display: block; }
    .meta {
      padding: 16px 20px; display: flex; justify-content: space-between; align-items: center;
      background: rgba(15, 23, 42, 0.88);
    }
    .title { font-size: 16px; font-weight: 600; color: #f8fafc; }
    .sub { font-size: 13px; color: #94a3b8; margin-top: 3px; }
    .tag {
      font-size: 12px; font-weight: 600; padding: 5px 11px; border-radius: 999px;
      background: rgba(56, 189, 248, 0.16); color: #7dd3fc;
      border: 1px solid rgba(56, 189, 248, 0.32);
    }
    .stack { display: flex; flex-direction: column; gap: 22px; min-height: 0; }
    .stack .card { flex: 1; min-height: 0; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand"><span class="dot"></span>Curated Photography &amp; 360° Gallery</div>
    <div class="pills">
      <span class="pill active">Featured</span>
      <span class="pill">Portraits</span>
      <span class="pill">Architecture</span>
      <span class="pill">360° Panoramas</span>
    </div>
  </header>
  <main class="grid">
    <article class="card">
      <img id="hero-portrait" src="/fixtures/portrait_person.jpg" alt="Warm cafe portrait" />
      <div class="meta">
        <div>
          <div class="title">Morning Cafe Portrait</div>
          <div class="sub">Hover any photo or video to spatialize locally into 3D &amp; WebXR</div>
        </div>
        <span class="tag">HD Portrait</span>
      </div>
    </article>
    <div class="stack">
      <article class="card">
        <img id="card-arch" src="/fixtures/architecture_detail.jpg" alt="Historic courtyard archway" />
        <div class="meta">
          <div>
            <div class="title">Renaissance Courtyard</div>
            <div class="sub">Depth-layered arches &amp; stonework</div>
          </div>
          <span class="tag">Architecture</span>
        </div>
      </article>
      <article class="card">
        <img id="card-pano" src="/fixtures/panorama_360.jpg" alt="Venice sunrise 360 panorama" />
        <div class="meta">
          <div>
            <div class="title">Venice Sunrise 360°</div>
            <div class="sub">4K Equirectangular Panorama</div>
          </div>
          <span class="tag">360° VR</span>
        </div>
      </article>
    </div>
  </main>
</body>
</html>`;
}

function makeCleanMediaHtml(src, width, height) {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    html, body {
      margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
      background: #090d16; display: flex; align-items: center; justify-content: center;
    }
    img { width: ${width}px; height: ${height}px; object-fit: cover; display: block; }
  </style>
</head>
<body><img id="target-media" src="${src}" width="${width}" height="${height}" alt="Target" /></body>
</html>`;
}

function makePopupShowcaseHtml(bgDataUrl, popupDataUrl) {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    html, body {
      margin: 0; padding: 0; width: ${SHOT_W}px; height: ${SHOT_H}px; overflow: hidden;
      position: relative; background: #090d16;
    }
    .bg {
      position: absolute; inset: 0; width: 100%; height: 100%;
      background-image: url(${JSON.stringify(bgDataUrl)});
      background-size: cover; background-position: center;
      filter: brightness(0.74) saturate(1.06);
    }
    .popup-shell {
      position: absolute; top: 20px; right: 32px; width: 412px;
      border-radius: 22px; overflow: hidden;
      box-shadow: 0 28px 80px rgba(0, 0, 0, 0.78), 0 0 0 1px rgba(168, 179, 207, 0.28);
      background: #0f131f;
    }
    .popup-img {
      width: 412px; height: 756px;
      background-image: url(${JSON.stringify(popupDataUrl)});
      background-size: 100% 100%; background-repeat: no-repeat;
    }
  </style>
</head>
<body>
  <div class="bg"></div>
  <div class="popup-shell"><div class="popup-img"></div></div>
</body>
</html>`;
}

async function run() {
  if (!fs.existsSync(path.join(distDir, 'manifest.json'))) {
    console.log('Building extension into dist/...');
    execFileSync('npm', ['run', 'build'], { cwd: rootDir, stdio: 'inherit' });
  }
  assert(fs.existsSync(path.join(distDir, 'manifest.json')), 'dist/manifest.json missing');
  fs.mkdirSync(outDir, { recursive: true });

  const chromeBin = findChromeBinary();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-screenshots-'));
  let popupShowcaseHtml = '';

  const server = http.createServer((req, res) => {
    const reqUrl = (req.url || '/').split('?')[0];
    if (reqUrl.startsWith('/models/')) {
      const file = path.join(modelsDir, path.basename(reqUrl));
      if (fs.existsSync(file)) {
        res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    if (reqUrl.startsWith('/fixtures/')) {
      const base = path.basename(reqUrl);
      const file =
        base === 'panorama_360.jpg'
          ? path.join(publicAssetsDir, 'venice_sunrise_ibl.jpg')
          : path.join(fixturesDir, base);
      if (fs.existsSync(file)) {
        res.writeHead(200, { 'Content-Type': 'image/jpeg' });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    if (reqUrl === '/popup-showcase') {
      res.end(popupShowcaseHtml);
    } else if (reqUrl === '/portrait') {
      res.end(makeCleanMediaHtml('/fixtures/portrait_person.jpg', 960, 540));
    } else if (reqUrl === '/architecture') {
      res.end(makeCleanMediaHtml('/fixtures/architecture_detail.jpg', 960, 540));
    } else if (reqUrl === '/panorama360') {
      res.end(makeCleanMediaHtml('/fixtures/panorama_360.jpg', 960, 480));
    } else {
      res.end(makeGalleryPageHtml());
    }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  const chrome = spawn(
    chromeBin,
    [
      `--user-data-dir=${userDataDir}`,
      '--remote-debugging-port=0',
      '--enable-unsafe-extension-debugging',
      '--no-first-run',
      '--no-default-browser-check',
      `--window-size=${SHOT_W},${SHOT_H}`,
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
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools')), 15000);
    chrome.stderr.on('data', (chunk) => {
      const m = chunk.toString().match(/DevTools listening on (ws:\/\/[^\s]+)/);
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

    // Configure local Depth Anything V2 Q4 model and GPU SR for fast deterministic captures
    const setupTarget = await cdp.send('Target.createTarget', {
      url: `chrome-extension://${extId}/popup.html`,
    });
    const { sessionId: setupSession } = await cdp.send('Target.attachToTarget', {
      targetId: setupTarget.targetId,
      flatten: true,
    });
    await cdp.send('Page.enable', {}, setupSession);
    await cdp.send('Runtime.enable', {}, setupSession);
    await sleep(450);
    if (fs.existsSync(path.join(modelsDir, 'model_q4.onnx'))) {
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `chrome.storage.local.set({
            settingsVersion: 10,
            depthModel: 'v2-small-q4',
            modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)},
            superResolution: 'gpu',
            vrEnvironment: 'ambient',
            comfortMode: false,
            temporalMultiFrame: false,
            lastSeenReleaseVersion: ''
          })`,
          awaitPromise: true,
        },
        setupSession,
      );
    }
    await cdp.send('Target.closeTarget', { targetId: setupTarget.targetId });

    // Create main 1280x800 page tab
    const pageTarget = await cdp.send('Target.createTarget', { url: `${baseUrl}/gallery` });
    const { sessionId } = await cdp.send('Target.attachToTarget', {
      targetId: pageTarget.targetId,
      flatten: true,
    });
    await cdp.send('Page.enable', {}, sessionId);
    await cdp.send('DOM.enable', {}, sessionId);
    await cdp.send('Runtime.enable', {}, sessionId);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: SHOT_W, height: SHOT_H, deviceScaleFactor: 1, mobile: false },
      sessionId,
    );

    async function waitImagesLoaded() {
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `Promise.all(Array.from(document.images).map((img) =>
            img.complete && img.naturalWidth > 0
              ? Promise.resolve()
              : new Promise((r) => { img.onload = r; img.onerror = r; })
          ))`,
          awaitPromise: true,
        },
        sessionId,
      );
      await sleep(750);
    }

    async function inspect() {
      const { root } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true }, sessionId);
      const out = { buttons: [], overlay: null };
      const attrs = (n) => {
        const m = {};
        const a = n.attributes || [];
        for (let i = 0; i < a.length; i += 2) m[a[i]] = a[i + 1];
        return m;
      };
      const textOf = (n) => (n.nodeType === 3 ? n.nodeValue || '' : (n.children || []).map(textOf).join(''));
      const walkOverlay = (n, info) => {
        const m = attrs(n);
        if (m['data-role'] === 'status') info.status = textOf(n).trim();
        if (m['data-role'] === 'preview-mode') info.previewId = n.nodeId;
        if (m['data-role'] === 'sr-mode') info.srModeId = n.nodeId;
        if (m['data-role'] === 'canvas') info.canvasId = n.nodeId;
        if (m['data-role'] === 'exit') info.exitId = n.nodeId;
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

    async function getElementRect(selector) {
      const res = await cdp.send(
        'Runtime.evaluate',
        {
          expression: `(() => {
            const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
            return { left: r.left, top: r.top, right: r.right, bottom: r.bottom, w: r.width, h: r.height };
          })()`,
          returnByValue: true,
        },
        sessionId,
      );
      return res.result.value;
    }

    async function findButtonCenter(selector) {
      const rect = await getElementRect(selector);
      const st = await inspect();
      let best = null;
      let bestDist = Number.POSITIVE_INFINITY;
      for (const btnId of st.buttons) {
        try {
          const box = await cdp.send('DOM.getBoxModel', { nodeId: btnId }, sessionId);
          const q = box.model.content;
          const bx = (q[0] + q[4]) / 2;
          const by = (q[1] + q[5]) / 2;
          const inside =
            bx >= rect.left - 24 && bx <= rect.right + 24 && by >= rect.top - 24 && by <= rect.bottom + 24;
          const d = Math.hypot(bx - rect.right, by - rect.top);
          if (inside && d < bestDist) {
            bestDist = d;
            best = { bx, by };
          }
        } catch {
          // Ignore detached button
        }
      }
      assert(best, `No 3D WebXR launcher button found for ${selector}`);
      return best;
    }

    async function clickAt(x, y) {
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y }, sessionId);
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

    async function waitForDepthReady(timeoutMs = 30000) {
      const deadline = Date.now() + timeoutMs;
      while (Date.now() < deadline) {
        const st = await inspect();
        if (st.overlay?.status && /(WebGPU|WASM|Ready|ms\))/i.test(st.overlay.status)) {
          await sleep(550);
          return st.overlay;
        }
        await sleep(220);
      }
      throw new Error('Timed out waiting for depth inference');
    }

    async function setSelectVal(nodeId, val) {
      const { object } = await cdp.send('DOM.resolveNode', { nodeId }, sessionId);
      await cdp.send(
        'Runtime.callFunctionOn',
        {
          objectId: object.objectId,
          functionDeclaration: `function(v) {
            this.value = v;
            this.dispatchEvent(new Event('change', { bubbles: true }));
          }`,
          arguments: [{ value: val }],
        },
        sessionId,
      );
    }

    async function dragOrbit(dx, dy) {
      const x0 = SHOT_W / 2;
      const y0 = SHOT_H / 2 - 20;
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: x0, y: y0 }, sessionId);
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x: x0, y: y0, button: 'left', clickCount: 1 },
        sessionId,
      );
      for (let i = 1; i <= 10; i++) {
        await cdp.send(
          'Input.dispatchMouseEvent',
          { type: 'mouseMoved', x: x0 + (dx * i) / 10, y: y0 + (dy * i) / 10, buttons: 1 },
          sessionId,
        );
        await sleep(25);
      }
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x: x0 + dx, y: y0 + dy, button: 'left', clickCount: 1 },
        sessionId,
      );
      await sleep(500);
    }

    async function saveShot(filename) {
      const shot = await cdp.send('Page.captureScreenshot', { format: 'png' }, sessionId);
      const outPath = path.join(outDir, filename);
      fs.writeFileSync(outPath, Buffer.from(shot.data, 'base64'));
      console.log(`Saved ${path.relative(rootDir, outPath)} (${SHOT_W}x${SHOT_H})`);
      return `data:image/png;base64,${shot.data}`;
    }

    // 1. Hover launcher overlay on gallery page
    await cdp.send('Page.navigate', { url: `${baseUrl}/gallery` }, sessionId);
    await waitImagesLoaded();
    const heroRect = await getElementRect('#hero-portrait');
    await cdp.send(
      'Input.dispatchMouseEvent',
      { type: 'mouseMoved', x: heroRect.left + heroRect.w * 0.5, y: heroRect.top + heroRect.h * 0.45 },
      sessionId,
    );
    await sleep(350);
    const heroBtn = await findButtonCenter('#hero-portrait');
    await cdp.send(
      'Input.dispatchMouseEvent',
      { type: 'mouseMoved', x: heroBtn.bx, y: heroBtn.by },
      sessionId,
    );
    await sleep(250);
    const galleryDataUrl = await saveShot('01-hover-launcher.png');

    // 2. Live 3D Parallax overlay (portrait with subtle 3D orbit + floating dock)
    await clickAt(heroBtn.bx, heroBtn.by);
    const ovPortrait = await waitForDepthReady();
    await setSelectVal(ovPortrait.previewId, 'parallax');
    await sleep(350);
    await dragOrbit(105, -24);
    await saveShot('02-spatial-3d-parallax.png');

    // 3. Stereoscopic Side-by-Side (SBS) + GPU Super-Resolution (architecture)
    await cdp.send('Page.navigate', { url: `${baseUrl}/architecture` }, sessionId);
    await waitImagesLoaded();
    const archBtn = await findButtonCenter('#target-media');
    await clickAt(archBtn.bx, archBtn.by);
    const ovArch = await waitForDepthReady();
    await setSelectVal(ovArch.previewId, 'sbs');
    await setSelectVal(ovArch.srModeId, 'gpu');
    await sleep(450);
    await saveShot('03-stereoscopic-sbs.png');

    // 4. 4K 360° Equirectangular Panorama spatialization
    await cdp.send('Page.navigate', { url: `${baseUrl}/panorama360` }, sessionId);
    await waitImagesLoaded();
    const panoBtn = await findButtonCenter('#target-media');
    await clickAt(panoBtn.bx, panoBtn.by);
    const ovPano = await waitForDepthReady();
    await setSelectVal(ovPano.previewId, 'parallax');
    await sleep(350);
    await dragOrbit(-90, 12);
    await saveShot('04-360-panorama-spatial.png');

    // 5. Material 3 Expressive extension popup over the gallery page (captured after model
    //    cache is warm, with scrollbars hidden and clean non-injected showcase composite)
    const popupTarget = await cdp.send('Target.createTarget', {
      url: `chrome-extension://${extId}/popup.html`,
    });
    const { sessionId: popupSession } = await cdp.send('Target.attachToTarget', {
      targetId: popupTarget.targetId,
      flatten: true,
    });
    await cdp.send('Page.enable', {}, popupSession);
    await cdp.send('Runtime.enable', {}, popupSession);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 412, height: 756, deviceScaleFactor: 2, mobile: false },
      popupSession,
    );
    await sleep(600);
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(() => {
          const s = document.createElement('style');
          s.textContent = 'html,body,* { scrollbar-width: none !important; } ' +
            '::-webkit-scrollbar { display: none !important; } ' +
            'html, body { overflow: hidden !important; width: 412px !important; }';
          document.head.appendChild(s);
        })()`,
      },
      popupSession,
    );
    await sleep(200);
    const popupPng = await cdp.send('Page.captureScreenshot', { format: 'png' }, popupSession);
    const popupDataUrl = `data:image/png;base64,${popupPng.data}`;
    await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });

    // Render showcase composite on about:blank so no content script injects extra pills
    popupShowcaseHtml = makePopupShowcaseHtml(galleryDataUrl, popupDataUrl);
    const frameTree = await cdp.send('Page.getFrameTree', {}, sessionId);
    await cdp.send('Page.navigate', { url: 'about:blank' }, sessionId);
    await sleep(150);
    await cdp.send(
      'Page.setDocumentContent',
      { frameId: frameTree.frameTree.frame.id, html: popupShowcaseHtml },
      sessionId,
    );
    await sleep(300);
    await saveShot('05-extension-popup.png');
  } finally {
    cdp.close();
    chrome.kill('SIGTERM');
    await new Promise((r) => chrome.once('exit', r));
    server.close();
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // Ignore temp cleanup race
    }
  }
}

run().catch((err) => {
  console.error('[SCREENSHOTS FAILED]', err);
  process.exit(1);
});
