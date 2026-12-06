import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const DIST_DIR = path.join(ROOT_DIR, 'dist');
const MODELS_DIR = path.join(ROOT_DIR, 'models');
const UI_PAGE = path.join(ROOT_DIR, 'tests', 'common_ui_page.html');
const PROFILE_DIR = path.join(os.tmpdir(), `as-ui-e2e-${Date.now()}-${process.pid}`);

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
    `Could not find Chrome/Chromium binary. Set CHROME_BIN. Checked: ${candidates.filter(Boolean).join(', ')}`,
  );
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

async function run() {
  assert(
    fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx')),
    'Missing local models/model_q4.onnx; run npm run download-model first.',
  );
  assert(
    fs.existsSync(path.join(DIST_DIR, 'manifest.json')),
    'Missing dist/; run npm run build first.',
  );

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/' || urlPath === '/common_ui_page.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      fs.createReadStream(UI_PAGE).pipe(res);
      return;
    }
    if (urlPath === '/video-page-1.html' || urlPath === '/video-page-2.html') {
      const isPage2 = urlPath === '/video-page-2.html';
      const rel = isPage2
        ? '<link rel="prev" href="/video-page-1.html" /><a rel="prev" id="nav-prev" href="/video-page-1.html">Previous Video</a>'
        : '<link rel="next" href="/video-page-2.html" /><a rel="next" id="nav-next" href="/video-page-2.html">Next Video</a>';
      const color = isPage2 ? '#2563eb' : '#16a34a';
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(`<!DOCTYPE html>
<html>
  <head><meta charset="utf-8" /><title>Cross-Page Video ${isPage2 ? '2' : '1'}</title></head>
  <body style="margin:0; padding:24px; background:#0f172a; color:#f8fafc; font-family:system-ui,sans-serif;">
    <h1 id="page-title">Video Page ${isPage2 ? '2' : '1'}</h1>
    ${rel}
    <div style="margin-top:16px;">
      <video id="page-video" width="640" height="360" autoplay muted loop playsinline style="display:block; background:#000;"></video>
    </div>
    <script>
      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 360;
      const ctx = canvas.getContext('2d');
      let tick = 0;
      function draw() {
        tick++;
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, 640, 360);
        ctx.fillStyle = '${color}';
        ctx.beginPath();
        ctx.arc(320 + Math.sin(tick * 0.1) * 90, 180, 60, 0, Math.PI * 2);
        ctx.fill();
        requestAnimationFrame(draw);
      }
      draw();
      const v = document.getElementById('page-video');
      v.srcObject = canvas.captureStream(24);
      v.play().catch(() => {});
    </script>
  </body>
</html>`);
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
  console.log(`[UI-E2E] Browser: ${chromeBin} | Fixture: ${baseUrl}`);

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
    const loaded = await cdp.send('Extensions.loadUnpacked', {
      path: DIST_DIR,
      enableInIncognito: true,
    });
    const extId = loaded.id;
    console.log(`[UI-E2E] Loaded extension: ${extId}`);

    // Configure local model mirror for offline headless test execution
    const setupTarget = await cdp.send('Target.createTarget', {
      url: `chrome-extension://${extId}/popup.html`,
    });
    const { sessionId: setupSession } = await cdp.send('Target.attachToTarget', {
      targetId: setupTarget.targetId,
      flatten: true,
    });
    await sleep(500);
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `chrome.storage.local.set({ enabled: true, settingsVersion: 9, depthModel: 'v2-small-q4', modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)} })`,
        awaitPromise: true,
      },
      setupSession,
    );
    await cdp.send('Target.closeTarget', { targetId: setupTarget.targetId });

    const pageTarget = await cdp.send('Target.createTarget', {
      url: `${baseUrl}/common_ui_page.html`,
    });
    const { sessionId: pageSession } = await cdp.send('Target.attachToTarget', {
      targetId: pageTarget.targetId,
      flatten: true,
    });

    const runtimeErrors = [];
    cdp.onEvent((msg) => {
      if (msg.method === 'Runtime.exceptionThrown') {
        runtimeErrors.push(msg.params.exceptionDetails.text);
      }
    });

    await cdp.send('Runtime.enable', {}, pageSession);
    await cdp.send('Page.enable', {}, pageSession);
    await cdp.send('DOM.enable', {}, pageSession);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 1440, height: 1200, deviceScaleFactor: 1, mobile: false },
      pageSession,
    );
    await sleep(1600);

    async function inspectExtensionDom(sess = pageSession) {
      const { root } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true }, sess);
      const state = {
        detectorButtons: [],
        pageToggles: [],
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

      function walkOverlayNode(n, info) {
        const a = attrMapOf(n);
        if (a['data-role'] === 'status') info.statusText = readText(n).trim();
        if (a['data-role'] === 'exit') info.exitNodeId = n.nodeId;
        if (a['data-role'] === 'canvas') info.canvasNodeId = n.nodeId;
        if (a['data-role'] === 'play-pause') {
          info.playPauseNodeId = n.nodeId;
          info.playPauseText = readText(n).trim();
          info.playPauseStyle = a.style || '';
        }
        if (a['data-role'] === 'video-prev') info.videoPrevNodeId = n.nodeId;
        if (a['data-role'] === 'video-next') info.videoNextNodeId = n.nodeId;
        if (a['data-role'] === 'depth-preset') info.depthPresetNodeId = n.nodeId;
        for (const c of n.children || []) walkOverlayNode(c, info);
      }

      function walkDetectorButtons(node, list) {
        const a = attrMapOf(node);
        if (node.nodeName === 'BUTTON' && (a.class || '').includes('as-btn')) {
          if (!(a.style || '').includes('display: none')) {
            list.push({ nodeId: node.nodeId, title: a.title || '', style: a.style || '' });
          }
        }
        for (const c of node.children || []) walkDetectorButtons(c, list);
      }

      function walk(node) {
        const a = attrMapOf(node);
        if (a['data-auto-spatializer-toggle'] && node.shadowRoots?.[0]) {
          let toggleBtnId = null;
          for (const c of node.shadowRoots[0].children || []) {
            if (c.nodeName === 'BUTTON') {
              toggleBtnId = c.nodeId;
              break;
            }
          }
          state.pageToggles.push({
            nodeId: toggleBtnId,
            hostStyle: a.style || '',
          });
        }
        if (a['data-auto-spatializer-overlay'] && node.shadowRoots?.[0]) {
          const info = { nodeId: node.nodeId };
          for (const c of node.shadowRoots[0].children || []) walkOverlayNode(c, info);
          state.overlays.push(info);
        }
        if (a['data-auto-spatializer-host'] && node.shadowRoots?.[0]) {
          const layer = (node.shadowRoots[0].children || []).find((c) =>
            (attrMapOf(c).class || '').includes('as-layer'),
          );
          if (!layer || !(attrMapOf(layer).style || '').includes('display: none')) {
            walkDetectorButtons(node.shadowRoots[0], state.detectorButtons);
          }
        }
        for (const c of node.children || []) walk(c);
        for (const sr of node.shadowRoots || []) walk(sr);
      }

      walk(root);
      return state;
    }

    async function clickNode(nodeId, sess = pageSession) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId }, sess);
      const q = box.model.content;
      const x = (q[0] + q[4]) / 2;
      const y = (q[1] + q[5]) / 2;
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y }, sess);
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x, y, button: 'left', clickCount: 1 },
        sess,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 },
        sess,
      );
      return { x, y, q };
    }

    async function clickPageSelector(selector, sess = pageSession) {
      const { root } = await cdp.send('DOM.getDocument', { depth: 1 }, sess);
      const { nodeId } = await cdp.send(
        'DOM.querySelector',
        { nodeId: root.nodeId, selector },
        sess,
      );
      assert(nodeId > 0, `Selector not found: ${selector}`);
      await clickNode(nodeId, sess);
    }

    async function evalPage(expression, sess = pageSession) {
      const res = await cdp.send(
        'Runtime.evaluate',
        { expression, returnByValue: true, awaitPromise: true },
        sess,
      );
      return res.result.value;
    }

    async function waitForOverlayDepthReady(timeoutMs = 20000, sess = pageSession) {
      const deadline = Date.now() + timeoutMs;
      while (Date.now() < deadline) {
        const s = await inspectExtensionDom(sess);
        const ov = s.overlays[0];
        if (ov?.statusText?.includes('Depth Anything V2 (')) {
          return ov;
        }
        await sleep(300);
      }
      throw new Error('Timed out waiting for Depth Anything V2 status in overlay');
    }

    async function exitViaButton(sess = pageSession) {
      const s = await inspectExtensionDom(sess);
      assert.equal(s.overlays.length, 1);
      await clickNode(s.overlays[0].exitNodeId, sess);
      await sleep(350);
      assert.equal(
        (await inspectExtensionDom(sess)).overlays.length,
        0,
        'Overlay remained open after Exit',
      );
    }

    // =========================================================================
    // SUITE A: Nav, Forms, Small Icons, Gradients & Zero False Positives
    // =========================================================================
    console.log('\n--- Suite A: Common Nav/Form UI & Zero False Positives ---');
    const initDom = await inspectExtensionDom();
    assert.equal(
      initDom.detectorButtons.length,
      3,
      `Expected exactly 3 visible buttons (video, product img, slide 1), got ${initDom.detectorButtons.length}: ${JSON.stringify(initDom.detectorButtons)}`,
    );

    await clickPageSelector('#nav-search');
    await cdp.send('Input.insertText', { text: 'alps' }, pageSession);
    await evalPage(`(() => {
      const sel = document.getElementById('nav-category');
      sel.value = 'photos';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await clickPageSelector('#nav-action');
    const navStatus = await evalPage(`document.getElementById('nav-status').textContent`);
    assert.equal(navStatus, 'Filter: photos | "alps"');

    await clickPageSelector('#comment-input');
    await cdp.send('Input.insertText', { text: 'Great relief' }, pageSession);
    await clickPageSelector('#notes-input');
    await cdp.send('Input.insertText', { text: 'Smooth edges' }, pageSession);
    await clickPageSelector('#subscribe-check');
    await clickPageSelector('#submit-form-btn');
    const formStatus = await evalPage(`document.getElementById('form-status').textContent`);
    assert.equal(formStatus, 'Saved: Great relief | 12 chars | sub=true');
    console.log(
      '  [PASS] Suite A passed (3 valid buttons, 0 false positives on avatar/logo/gradient/hidden, nav & form responsive)',
    );

    // =========================================================================
    // SUITE B: Video Player Chrome, Click Shield, Audio Focus & Esc Key
    // =========================================================================
    console.log('\n--- Suite B: Video Player Chrome, Audio Isolation & Esc Exit ---');
    await clickPageSelector('#player-mute-btn');
    assert.equal(await evalPage(`document.getElementById('player-video').muted`), false);
    await evalPage(`document.getElementById('bg-audio').muted = false`);
    await clickPageSelector('#player-shield');
    assert.equal(await evalPage(`document.getElementById('player-video').paused`), true);
    await clickPageSelector('#player-play-btn');
    assert.equal(await evalPage(`document.getElementById('player-video').paused`), false);

    const videoBtn = (await inspectExtensionDom()).detectorButtons.find((b) =>
      b.title.includes('video'),
    );
    assert(videoBtn, 'Missing 3D WebXR button over shielded video player');
    await clickNode(videoBtn.nodeId);
    let ov = await waitForOverlayDepthReady();
    // Active spatialized video stays unmuted while competing audio on the page is muted
    assert.equal(await evalPage(`document.getElementById('player-video').muted`), false);
    assert.equal(await evalPage(`document.getElementById('bg-audio').muted`), true);
    assert(
      ov.playPauseNodeId && !ov.playPauseStyle.includes('display: none'),
      'Expected overlay Play/Pause button for video',
    );
    assert.equal(ov.playPauseText, 'Pause');

    await clickNode(ov.playPauseNodeId);
    await sleep(150);
    assert.equal(await evalPage(`document.getElementById('player-video').paused`), true);
    ov = (await inspectExtensionDom()).overlays[0];
    assert.equal(ov.playPauseText, 'Play');

    await clickNode(ov.playPauseNodeId);
    await sleep(150);
    assert.equal(await evalPage(`document.getElementById('player-video').paused`), false);

    // Exit via Escape hotkey -> background audio mute state is restored cleanly
    await cdp.send(
      'Input.dispatchKeyEvent',
      { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 },
      pageSession,
    );
    await cdp.send(
      'Input.dispatchKeyEvent',
      { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 },
      pageSession,
    );
    await sleep(350);
    assert.equal((await inspectExtensionDom()).overlays.length, 0, 'Escape key must close overlay');
    assert.equal(await evalPage(`document.getElementById('bg-audio').muted`), false);

    // Host video controls continue working normally
    await clickPageSelector('#player-play-btn');
    assert.equal(await evalPage(`document.getElementById('player-video').paused`), true);
    console.log(
      '  [PASS] Suite B passed (host click-shield, audio focus mutes overlapping audio & restores on Esc)',
    );

    // =========================================================================
    // SUITE C: Product Card State Preservation & Carousel Switching
    // =========================================================================
    console.log('\n--- Suite C: Product Card State, Audio Isolation & Carousel ---');
    await clickPageSelector('#like-btn');
    await clickPageSelector('#cart-btn');
    assert.equal(await evalPage(`document.getElementById('like-count').textContent`), '1');
    assert.equal(await evalPage(`document.getElementById('cart-btn').textContent`), 'In Cart');

    const productBtn = (await inspectExtensionDom()).detectorButtons.find((b) =>
      b.title.includes('img'),
    );
    await clickNode(productBtn.nodeId);
    await waitForOverlayDepthReady();
    // Spatializing a non-video image mutes unmuted background video/audio until Exit
    assert.equal(await evalPage(`document.getElementById('player-video').muted`), true);
    assert.equal(await evalPage(`document.getElementById('bg-audio').muted`), true);
    await exitViaButton();
    assert.equal(await evalPage(`document.getElementById('player-video').muted`), false);
    assert.equal(await evalPage(`document.getElementById('bg-audio').muted`), false);
    assert.equal(await evalPage(`document.getElementById('like-count').textContent`), '1');
    assert.equal(await evalPage(`document.getElementById('cart-btn').textContent`), 'In Cart');

    await clickPageSelector('#carousel-next');
    await sleep(450);
    assert.equal(
      await evalPage(`document.getElementById('carousel-indicator').textContent`),
      'Slide 2 / 2',
    );
    const slideBtns = (await inspectExtensionDom()).detectorButtons.filter((b) =>
      b.title.includes('img'),
    );
    assert.equal(slideBtns.length, 2, 'Expected product img + Carousel Slide 2 buttons');
    await clickNode(slideBtns[1].nodeId);
    await waitForOverlayDepthReady();
    await exitViaButton();
    console.log(
      '  [PASS] Suite C passed (like/cart state intact, carousel slide 2 detected & spatialized)',
    );

    // =========================================================================
    // SUITE D: Modal Lightbox, Hidden Tab, <details> Accordion & Scroll Clamping
    // =========================================================================
    console.log('\n--- Suite D: Modal Lightbox, Tabs, Accordion & Scroll ---');
    await clickPageSelector('#open-lightbox-btn');
    await sleep(450);
    const modalOpenBtns = (await inspectExtensionDom()).detectorButtons;
    assert.equal(
      modalOpenBtns.length,
      1,
      `Expected 1 unoccluded lightbox button with modal backdrop open, got ${modalOpenBtns.length}`,
    );
    await clickNode(modalOpenBtns.at(-1).nodeId);
    await waitForOverlayDepthReady();
    await exitViaButton();
    assert.equal(
      await evalPage(`document.getElementById('photo-modal').hidden`),
      false,
      'Lightbox must remain open after exiting 3D',
    );
    await clickPageSelector('#close-lightbox-btn');
    await sleep(400);
    assert.equal(
      (await inspectExtensionDom()).detectorButtons.length,
      3,
      'Lightbox close should restore 3 buttons',
    );

    await clickPageSelector('#tab-btn-media');
    await sleep(450);
    const mediaTabBtns = (await inspectExtensionDom()).detectorButtons;
    assert(
      mediaTabBtns.some((b) => b.title.includes('canvas')),
      'Expected <canvas> button when Media tab opens',
    );
    assert(
      mediaTabBtns.some((b) => b.title.includes('svg-image')),
      'Expected <svg><image> button when Media tab opens',
    );
    await clickNode(mediaTabBtns.find((b) => b.title.includes('canvas')).nodeId);
    await waitForOverlayDepthReady();
    await exitViaButton();

    await evalPage(
      `document.getElementById('accordion-media').scrollIntoView({ block: 'center' })`,
    );
    await sleep(150);
    await clickPageSelector('#accordion-summary');
    await sleep(450);
    const accordionBtns = (await inspectExtensionDom()).detectorButtons;
    assert(
      accordionBtns.length >= 4,
      'Expected bonus <details> accordion <img> to get a 3D WebXR button',
    );

    // Resize shorter viewport & scroll to verify sticky/viewport button clamping
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 1440, height: 700, deviceScaleFactor: 1, mobile: false },
      pageSession,
    );
    await evalPage(`window.scrollTo(0, 320)`);
    await sleep(400);
    const scrolledBtns = (await inspectExtensionDom()).detectorButtons;
    assert(scrolledBtns.length > 0, 'Expected visible detector buttons after scroll');
    for (const btn of scrolledBtns) {
      const { model } = await cdp.send('DOM.getBoxModel', { nodeId: btn.nodeId }, pageSession);
      const q = model.content;
      assert(
        q[0] >= 0 && q[4] <= 1440 && q[1] >= 0 && q[5] <= 700,
        `Floating 3D WebXR button out of scrolled viewport bounds: ${JSON.stringify(q)}`,
      );
    }

    await evalPage(`window.scrollTo(0, 0)`);
    await evalPage(`document.getElementById('floating-popover').hidden = true`);
    await sleep(250);
    console.log(
      `  [PASS] Suite D passed (modal, hidden tab, <details>, and ${scrolledBtns.length} scrolled media buttons)`,
    );

    // =========================================================================
    // SUITE E: Popup UI Live Enable/Disable Toggle
    // =========================================================================
    console.log('\n--- Suite E: Extension Popup Live Toggle ---');
    const popupTarget = await cdp.send('Target.createTarget', {
      url: `chrome-extension://${extId}/popup.html`,
    });
    const { sessionId: popupSession } = await cdp.send('Target.attachToTarget', {
      targetId: popupTarget.targetId,
      flatten: true,
    });
    await sleep(400);

    // Disable extension from popup UI -> verify page buttons & page toggle hide live
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(() => { const el = document.getElementById('enabled'); el.checked = false; el.dispatchEvent(new Event('change', { bubbles: true })); })()`,
      },
      popupSession,
    );
    await sleep(350);
    const disabledDom = await inspectExtensionDom();
    assert.equal(
      disabledDom.detectorButtons.length,
      0,
      'Disabling in popup must hide all 3D WebXR buttons',
    );

    // Re-enable extension from popup UI -> verify buttons restore live
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(() => { const el = document.getElementById('enabled'); el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true })); })()`,
      },
      popupSession,
    );
    await sleep(350);
    const enabledDom = await inspectExtensionDom();
    assert(
      enabledDom.detectorButtons.length > 0,
      'Re-enabling in popup must restore 3D WebXR buttons',
    );
    await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });
    console.log('  [PASS] Suite E passed (Popup enable/disable updates live tab UI immediately)');

    // =========================================================================
    // SUITE F: Split Incognito Mode Verification
    // =========================================================================
    console.log('\n--- Suite F: Split Incognito Mode Support ---');
    const preIncogTargets = await cdp.send('Target.getTargets');
    const normalPageInfo = preIncogTargets.targetInfos.find(
      (t) => t.targetId === pageTarget.targetId,
    );
    const normalContextId = normalPageInfo?.browserContextId;
    await cdp.send('Target.closeTarget', { targetId: pageTarget.targetId });

    const incogPopupTarget = await cdp.send('Target.createTarget', {
      url: `chrome-extension://${extId}/popup.html`,
    });
    const { sessionId: incogPopupSession } = await cdp.send('Target.attachToTarget', {
      targetId: incogPopupTarget.targetId,
      flatten: true,
    });
    await sleep(500);

    let badgeText = '';
    for (let i = 0; i < 20; i++) {
      const incogBadge = await cdp.send(
        'Runtime.evaluate',
        {
          expression: `document.getElementById('incognito-status')?.textContent || ''`,
          returnByValue: true,
        },
        incogPopupSession,
      );
      badgeText = incogBadge.result.value;
      if (badgeText) break;
      await sleep(150);
    }
    assert.equal(
      badgeText,
      'Incognito: Allowed (split isolated mode)',
      `Expected Incognito allowed status in popup, got: "${badgeText}"`,
    );
    await cdp.send('Target.closeTarget', { targetId: incogPopupTarget.targetId });

    const { browserContextId: incogContextId } = await cdp.send('Target.createBrowserContext');
    assert(
      incogContextId && incogContextId !== normalContextId,
      'Expected isolated Incognito browserContextId',
    );

    try {
      const incogPageTarget = await cdp.send('Target.createTarget', {
        url: `${baseUrl}/common_ui_page.html`,
        browserContextId: incogContextId,
      });
      const { sessionId: incogSession } = await cdp.send('Target.attachToTarget', {
        targetId: incogPageTarget.targetId,
        flatten: true,
      });
      await cdp.send('Runtime.enable', {}, incogSession);
      await cdp.send('DOM.enable', {}, incogSession);
      await cdp.send(
        'Emulation.setDeviceMetricsOverride',
        { width: 1440, height: 1100, deviceScaleFactor: 1, mobile: false },
        incogSession,
      );
      await sleep(1200);

      const incogDom = await inspectExtensionDom(incogSession);
      assert(
        incogDom.detectorButtons.length >= 2,
        `Expected detector buttons in Incognito window, got ${incogDom.detectorButtons.length}`,
      );
      assert.equal(incogDom.pageToggles.length, 0, 'Full-page toggle must not appear in Incognito');

      const incogImgBtn = incogDom.detectorButtons.find((b) => b.title.includes('img'));
      assert(incogImgBtn, 'Missing 3D WebXR img button in Incognito window');
      await clickNode(incogImgBtn.nodeId, incogSession);
      const incogOv = await waitForOverlayDepthReady(20000, incogSession);
      console.log(`  [PASS] Suite F Incognito spatialize -> ${incogOv.statusText}`);

      const incogTargets = await cdp.send('Target.getTargets');
      const splitSw = incogTargets.targetInfos.find(
        (t) =>
          t.type === 'service_worker' &&
          t.browserContextId === incogContextId &&
          t.url === `chrome-extension://${extId}/background.js`,
      );
      assert(splitSw, 'Expected dedicated split-mode service worker in Incognito context');

      await exitViaButton(incogSession);
      await cdp.send('Target.closeTarget', { targetId: incogPageTarget.targetId });
    } finally {
      try {
        await cdp.send('Target.disposeBrowserContext', { browserContextId: incogContextId });
      } catch {
        // Ignore browser context cleanup race during shutdown.
      }
    }

    assert.equal(
      runtimeErrors.length,
      0,
      `Unexpected runtime exceptions: ${JSON.stringify(runtimeErrors)}`,
    );

    // =========================================================================
    // SUITE G: Cross-Page Video Next / Prev Navigation & Auto-Resume
    // =========================================================================
    console.log('\n--- Suite G: Cross-Page Video Next / Prev Navigation & Resume ---');
    const navTarget = await cdp.send('Target.createTarget', {
      url: `${baseUrl}/video-page-1.html`,
    });
    const { sessionId: navSession } = await cdp.send('Target.attachToTarget', {
      targetId: navTarget.targetId,
      flatten: true,
    });
    await cdp.send('Runtime.enable', {}, navSession);
    await cdp.send('Page.enable', {}, navSession);
    await cdp.send('DOM.enable', {}, navSession);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false },
      navSession,
    );
    await sleep(1400);

    const p1Dom = await inspectExtensionDom(navSession);
    const p1VideoBtn = p1Dom.detectorButtons.find((b) => b.title.includes('video'));
    assert(p1VideoBtn, 'Missing 3D WebXR video button on video-page-1.html');
    await clickNode(p1VideoBtn.nodeId, navSession);
    const p1Ov = await waitForOverlayDepthReady(20000, navSession);
    assert(p1Ov.videoNextNodeId, 'Missing built-in video-next button on overlay');

    await clickNode(p1Ov.videoNextNodeId, navSession);
    let reachedPage2 = false;
    for (let i = 0; i < 40; i++) {
      const pathRes = await cdp.send(
        'Runtime.evaluate',
        { expression: 'window.location.pathname', returnByValue: true },
        navSession,
      );
      if (pathRes.result.value === '/video-page-2.html') {
        reachedPage2 = true;
        break;
      }
      await sleep(150);
    }
    assert(reachedPage2, 'Expected Next (>|) button to navigate to /video-page-2.html');

    const p2Ov = await waitForOverlayDepthReady(20000, navSession);
    assert(
      p2Ov.videoPrevNodeId,
      'Expected spatializer overlay with video-prev button to auto-resume on page 2',
    );

    await clickNode(p2Ov.videoPrevNodeId, navSession);
    let returnedPage1 = false;
    for (let i = 0; i < 40; i++) {
      const pathRes = await cdp.send(
        'Runtime.evaluate',
        { expression: 'window.location.pathname', returnByValue: true },
        navSession,
      );
      if (pathRes.result.value === '/video-page-1.html') {
        returnedPage1 = true;
        break;
      }
      await sleep(150);
    }
    assert(returnedPage1, 'Expected Prev (|<) button to navigate back to /video-page-1.html');
    await waitForOverlayDepthReady(20000, navSession);
    await exitViaButton(navSession);
    await cdp.send('Target.closeTarget', { targetId: navTarget.targetId });
    console.log(
      '  [PASS] Suite G passed (cross-page Next -> video-page-2 -> Prev -> video-page-1 with auto-resume)',
    );

    console.log(
      '\n[ALL COMMON UI & INCOGNITO E2E SUITES PASSED] 0 runtime errors across all 7 suites.',
    );
  } finally {
    cdp.close();
    chrome.kill('SIGKILL');
    await sleep(300);
    server.close();
    try {
      fs.rmSync(PROFILE_DIR, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    } catch {
      // Ignore transient lockfile cleanup race.
    }
  }
}

run().catch((err) => {
  console.error('[UI-E2E FAILED]', err);
  process.exit(1);
});
