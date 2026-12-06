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
const TEST_PAGE = path.join(ROOT_DIR, 'tests', 'test_page.html');
const UI_PAGE = path.join(ROOT_DIR, 'tests', 'common_ui_page.html');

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

async function readStreamChunks(cdp, handle) {
  const buffers = [];
  while (true) {
    const chunk = await cdp.send('IO.read', { handle, size: 1024 * 1024 });
    if (chunk.data) {
      buffers.push(Buffer.from(chunk.data, chunk.base64Encoded ? 'base64' : 'utf8'));
    }
    if (chunk.eof) {
      break;
    }
  }
  await cdp.send('IO.close', { handle }).catch(() => {});
  return Buffer.concat(buffers);
}

async function captureTracingSession(cdp, streamFormat, actionFn) {
  const completePromise = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Tracing.tracingComplete timeout')), 20000);
    const handler = (msg) => {
      if (msg.method === 'Tracing.tracingComplete') {
        clearTimeout(timer);
        resolve(msg.params);
      }
    };
    cdp.onEvent(handler);
  });

  await cdp.send('Tracing.start', {
    transferMode: 'ReturnAsStream',
    streamFormat,
    traceConfig: {
      recordMode: 'recordUntilFull',
      includedCategories: [
        'blink.user_timing',
        'devtools.timeline',
        'gpu',
        'webgl',
        'xr',
        'v8.execute',
      ],
    },
  });

  await actionFn();
  await cdp.send('Tracing.end');
  const complete = await completePromise;
  assert(complete.stream, `Expected CDP Tracing IO stream for format=${streamFormat}`);
  return readStreamChunks(cdp, complete.stream);
}

function summarizeAsSpans(traceEvents) {
  const stats = new Map();
  const openAsync = new Map();

  const recordSpan = (name, durUs) => {
    const cur = stats.get(name) || { count: 0, totalUs: 0, maxUs: 0 };
    cur.count++;
    cur.totalUs += Math.max(0, durUs);
    if (durUs > cur.maxUs) cur.maxUs = durUs;
    stats.set(name, cur);
  };

  for (const ev of traceEvents) {
    if (!ev || typeof ev.name !== 'string' || !ev.name.startsWith('AS:')) {
      continue;
    }
    const cat = String(ev.cat || '');
    if (!cat.includes('blink.user_timing')) {
      continue;
    }
    if (ev.ph === 'X') {
      recordSpan(ev.name, typeof ev.dur === 'number' ? ev.dur : 0);
    } else if (ev.ph === 'b' || ev.ph === 'B') {
      const key = `${ev.pid}:${ev.tid}:${ev.id ?? ev.name}`;
      openAsync.set(key, { name: ev.name, ts: ev.ts || 0 });
    } else if (ev.ph === 'e' || ev.ph === 'E') {
      const key = `${ev.pid}:${ev.tid}:${ev.id ?? ev.name}`;
      const start = openAsync.get(key);
      if (start) {
        openAsync.delete(key);
        recordSpan(start.name, (ev.ts || 0) - start.ts);
      }
    }
  }
  return stats;
}

async function run() {
  assert(
    fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx')) &&
      fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx_data')),
    'Missing local models/model_q4.onnx(.onnx_data); run npm run download-model first.',
  );
  assert(
    fs.existsSync(path.join(DIST_DIR, 'manifest.json')),
    'Missing dist/; run npm run build first.',
  );

  const args = process.argv.slice(2);
  const outIdx = args.indexOf('--out');
  const outPath = outIdx !== -1 ? path.resolve(args[outIdx + 1]) : null;

  const profileDir = path.join(os.tmpdir(), `as-perfetto-e2e-${Date.now()}-${process.pid}`);
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/' || urlPath === '/test_page.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      fs.createReadStream(TEST_PAGE).pipe(res);
      return;
    }
    if (urlPath === '/common_ui_page.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      fs.createReadStream(UI_PAGE).pipe(res);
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

  const chrome = spawn(
    chromeBin,
    [
      '--headless=new',
      `--user-data-dir=${profileDir}`,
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

  const runtimeErrors = [];
  cdp.onEvent((msg) => {
    if (msg.method === 'Runtime.exceptionThrown') {
      runtimeErrors.push(msg.params.exceptionDetails.text);
    }
  });

  try {
    const loaded = await cdp.send('Extensions.loadUnpacked', { path: DIST_DIR });
    const extId = loaded.id;

    // Enable perfettoTracing + local model mirror in extension storage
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
        expression: `chrome.storage.local.set({
          settingsVersion: 9,
          depthModel: 'v2-small-q4',
          modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)},
          perfettoTracing: true,
        })`,
        awaitPromise: true,
      },
      popupSession,
    );
    await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });

    async function inspectDom(sessionId) {
      const { root } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true }, sessionId);
      const out = { topDetectorButtons: [], topPageToggles: [], overlays: [] };
      const attrMap = (n) => {
        const a = n.attributes || [];
        const m = {};
        for (let i = 0; i < a.length; i += 2) m[a[i]] = a[i + 1];
        return m;
      };
      const readText = (n) => (!n ? '' : n.nodeValue || (n.children || []).map(readText).join(''));
      const walkOverlay = (n, info) => {
        const a = attrMap(n);
        if (a['data-role'] === 'status') info.statusText = readText(n).trim();
        if (a['data-role'] === 'exit') info.exitNodeId = n.nodeId;
        for (const c of n.children || []) walkOverlay(c, info);
      };
      const walkToggle = (n) => {
        if (n.nodeName === 'BUTTON')
          out.topPageToggles.push({ nodeId: n.nodeId, text: readText(n).trim() });
        for (const c of n.children || []) walkToggle(c);
      };
      const walkButtons = (n) => {
        const a = attrMap(n);
        if (
          n.nodeName === 'BUTTON' &&
          (a.class || '').includes('as-btn') &&
          !(a.style || '').includes('display: none')
        ) {
          out.topDetectorButtons.push({ nodeId: n.nodeId, title: a.title || '' });
        }
        for (const c of n.children || []) walkButtons(c);
      };
      const walk = (n, inIframe) => {
        const a = attrMap(n);
        const childIframe = inIframe || n.nodeName === 'IFRAME';
        if (a['data-auto-spatializer-toggle'] && n.shadowRoots?.[0] && !childIframe) {
          for (const c of n.shadowRoots[0].children || []) walkToggle(c);
        }
        if (a['data-auto-spatializer-overlay'] && n.shadowRoots?.[0]) {
          const info = {};
          for (const c of n.shadowRoots[0].children || []) walkOverlay(c, info);
          out.overlays.push(info);
        }
        if (a['data-auto-spatializer-host'] && n.shadowRoots?.[0] && !childIframe) {
          for (const c of n.shadowRoots[0].children || []) walkButtons(c);
        }
        for (const c of n.children || []) walk(c, childIframe);
        for (const sr of n.shadowRoots || []) walk(sr, childIframe);
      };
      walk(root, false);
      return out;
    }

    async function clickNode(sessionId, nodeId) {
      await cdp.send('DOM.scrollIntoViewIfNeeded', { nodeId }, sessionId).catch(() => {});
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

    async function waitStatusMatch(sessionId, substr, timeoutMs = 25000) {
      const deadline = Date.now() + timeoutMs;
      while (Date.now() < deadline) {
        const s = await inspectDom(sessionId);
        const txt = s.overlays[0]?.statusText || '';
        if (txt.includes(substr)) return { s, txt };
        await sleep(50);
      }
      throw new Error(`Timeout waiting for status matching "${substr}"`);
    }

    const exerciseExtensionWorkflow = async () => {
      // 1) test_page.html: scroll detector + static image + video
      const page1Target = await cdp.send('Target.createTarget', {
        url: `${baseUrl}/test_page.html`,
      });
      const { sessionId: p1 } = await cdp.send('Target.attachToTarget', {
        targetId: page1Target.targetId,
        flatten: true,
      });
      await cdp.send('Runtime.enable', {}, p1);
      await cdp.send('DOM.enable', {}, p1);
      await cdp.send(
        'Emulation.setDeviceMetricsOverride',
        { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false },
        p1,
      );
      await sleep(1200);

      // Trigger scroll so MediaDetector updatePositions runs while tracing
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `window.scrollTo(0, 60); window.dispatchEvent(new Event('scroll'));`,
        },
        p1,
      );
      await sleep(150);

      const s1 = await inspectDom(p1);
      const imgBtn = s1.topDetectorButtons.find((b) => b.title.includes('img'));
      assert(imgBtn, 'Missing img button on test_page');
      await clickNode(p1, imgBtn.nodeId);
      const imgDone = await waitStatusMatch(p1, 'Depth Anything V2 (');
      await sleep(250);
      await clickNode(p1, imgDone.s.overlays[0].exitNodeId);
      await sleep(250);

      const sVid = await inspectDom(p1);
      const vidBtn = sVid.topDetectorButtons.find((b) => b.title.includes('video'));
      if (vidBtn) {
        await clickNode(p1, vidBtn.nodeId);
        await waitStatusMatch(p1, 'Depth Anything V2 (');
        await sleep(300);
        const sVidExit = await inspectDom(p1);
        if (sVidExit.overlays[0]?.exitNodeId) {
          await clickNode(p1, sVidExit.overlays[0].exitNodeId);
          await sleep(200);
        }
      }
      await cdp.send('Target.closeTarget', { targetId: page1Target.targetId });

      // 2) common_ui_page.html: media detection + media spatialize on complex UI page
      const page2Target = await cdp.send('Target.createTarget', {
        url: `${baseUrl}/common_ui_page.html`,
      });
      const { sessionId: p2 } = await cdp.send('Target.attachToTarget', {
        targetId: page2Target.targetId,
        flatten: true,
      });
      await cdp.send('Runtime.enable', {}, p2);
      await cdp.send('DOM.enable', {}, p2);
      await cdp.send(
        'Emulation.setDeviceMetricsOverride',
        { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false },
        p2,
      );
      await sleep(1200);

      const s2 = await inspectDom(p2);
      assert(s2.topDetectorButtons.length >= 1, 'Missing media detector button on common_ui_page');
      await clickNode(p2, s2.topDetectorButtons[0].nodeId);
      await waitStatusMatch(p2, 'Depth Anything', 30000);
      await sleep(250);
      await cdp.send('Target.closeTarget', { targetId: page2Target.targetId });
    };

    console.log('[PERFETTO-E2E] Recording Chrome trace (blink.user_timing + gpu + webgl + xr)...');
    const jsonBuf = await captureTracingSession(cdp, 'json', exerciseExtensionWorkflow);
    const parsed = JSON.parse(jsonBuf.toString('utf8'));
    const traceEvents = Array.isArray(parsed) ? parsed : parsed.traceEvents || [];
    const spanStats = summarizeAsSpans(traceEvents);

    const requiredSpans = [
      // Renderer / Content
      'AS:dom.mediaDetectorUpdatePositions',
      'AS:depth.requestRoundTrip',
      'AS:gl.renderDesktopFrame',
      'AS:gl.updateColorTexture',
      'AS:gl.updateDepthMap',
      // Service Worker
      'AS:sw.forwardToOffscreen',
      // Offscreen ORT
      'AS:ort.estimateDepth',
      'AS:ort.decodeImage',
      'AS:ort.rgbaToNchw',
      'AS:ort.sessionRun',
      'AS:ort.normalizeDepth',
    ];

    console.log('[PERFETTO-E2E] Captured AS:* span summary:');
    for (const [name, st] of [...spanStats.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const meanMs = st.totalUs / Math.max(1, st.count) / 1000;
      const maxMs = st.maxUs / 1000;
      console.log(
        `  ${name.padEnd(36)} count=${String(st.count).padStart(3)}  mean=${meanMs.toFixed(2)}ms  max=${maxMs.toFixed(2)}ms`,
      );
    }

    for (const reqName of requiredSpans) {
      assert(
        spanStats.has(reqName) && spanStats.get(reqName).count >= 1,
        `Missing required Perfetto blink.user_timing span "${reqName}". Found: ${[...spanStats.keys()].join(', ')}`,
      );
    }

    if (outPath) {
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      if (outPath.endsWith('.pftrace')) {
        console.log(`[PERFETTO-E2E] Capturing native Perfetto .pftrace protobuf to ${outPath}...`);
        const protoBuf = await captureTracingSession(cdp, 'proto', exerciseExtensionWorkflow);
        assert(
          protoBuf.byteLength > 1024,
          `Expected non-trivial .pftrace binary, got ${protoBuf.byteLength} bytes`,
        );
        fs.writeFileSync(outPath, protoBuf);
        console.log(
          `[PERFETTO-E2E] Wrote ${protoBuf.byteLength} bytes to ${outPath} (open at ui.perfetto.dev)`,
        );
      } else {
        fs.writeFileSync(outPath, jsonBuf);
        console.log(`[PERFETTO-E2E] Wrote JSON trace (${jsonBuf.byteLength} bytes) to ${outPath}`);
      }
    }

    assert.equal(
      runtimeErrors.length,
      0,
      `Unexpected runtime errors: ${JSON.stringify(runtimeErrors)}`,
    );
    console.log(
      `\n[PERFETTO TRACE E2E PASSED] Verified all ${requiredSpans.length} required AS:* Perfetto spans across Content Renderer, Service Worker, and Offscreen ORT.`,
    );
  } finally {
    try {
      cdp.close();
    } catch {
      // Ignore close race.
    }
    chrome.kill('SIGKILL');
    server.closeAllConnections?.();
    server.close();
    fs.rmSync(profileDir, { recursive: true, force: true });
  }
}

run().catch((err) => {
  console.error('[PERFETTO TRACE E2E FAILED]', err);
  process.exit(1);
});
