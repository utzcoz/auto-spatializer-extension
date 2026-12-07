import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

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
    `Could not find Chrome/Chromium binary. Set CHROME_BIN. ` +
      `Checked: ${candidates.filter(Boolean).join(', ')}`,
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

function measureSync(warmupIters, timedIters, fn) {
  for (let i = 0; i < warmupIters; i++) {
    fn(i);
  }
  const t0 = performance.now();
  for (let i = 0; i < timedIters; i++) {
    fn(i);
  }
  const elapsed = performance.now() - t0;
  return elapsed / timedIters;
}

async function runMicroBenchmarks() {
  const buildRes = await esbuild.build({
    stdin: {
      contents: `
        export {
          rgbaToNchwFloat32,
          normalizeDepthMap,
          uint8ToBase64,
          base64ToUint8,
        } from './src/shared/depth_preprocess';
      `,
      resolveDir: ROOT_DIR,
      loader: 'ts',
    },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
  });

  const modB64 = Buffer.from(buildRes.outputFiles[0].text).toString('base64');
  const modUrl = `data:text/javascript;base64,${modB64}`;
  const mod = await import(modUrl);

  const makeRgba = (w, h) => {
    const buf = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      buf[i * 4] = (i * 17) & 0xff;
      buf[i * 4 + 1] = (i * 53) & 0xff;
      buf[i * 4 + 2] = (i * 97) & 0xff;
      buf[i * 4 + 3] = 255;
    }
    return buf;
  };
  const makeRawDepth = (w, h) => {
    const buf = new Float32Array(w * h);
    for (let i = 0; i < buf.length; i++) {
      buf[i] = Math.sin(i * 0.013) * 12 + (i % w) * 0.05;
    }
    return buf;
  };

  const rgba252 = makeRgba(252, 140);
  const rgba392 = makeRgba(392, 224);
  const depth252 = makeRawDepth(252, 140);
  const depth392 = makeRawDepth(392, 224);
  const u8_392 = mod.normalizeDepthMap(depth392, 392, 224, null, 0).depthU8;

  // Prepare reusable output buffer if signature supports a 4th arg
  // (keeps benchmark fair pre/post optimization).
  const reusableOut252 = new Float32Array(3 * 252 * 140);
  const reusableOut392 = new Float32Array(3 * 392 * 224);

  const rgbaToNchw252Ms = measureSync(40, 400, () => {
    mod.rgbaToNchwFloat32(rgba252, 252, 140, reusableOut252);
  });
  const rgbaToNchw392Ms = measureSync(40, 400, () => {
    mod.rgbaToNchwFloat32(rgba392, 392, 224, reusableOut392);
  });

  let ema252 = mod.normalizeDepthMap(depth252, 252, 140, null, 0).nextState;
  const normalizeDepth252Ms = measureSync(40, 400, () => {
    ema252 = mod.normalizeDepthMap(depth252, 252, 140, ema252, 0.22).nextState;
  });

  const normalizeDepth392Ms = measureSync(40, 400, () => {
    mod.normalizeDepthMap(depth392, 392, 224, null, 0);
  });

  const base64Roundtrip392Ms = measureSync(40, 400, () => {
    const b64 = mod.uint8ToBase64(u8_392);
    mod.base64ToUint8(b64);
  });

  return {
    rgbaToNchw252Ms,
    rgbaToNchw392Ms,
    normalizeDepth252Ms,
    normalizeDepth392Ms,
    base64Roundtrip392Ms,
  };
}

async function runChromeBenchmarks() {
  assert(
    fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx')) &&
      fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx_data')),
    'Missing models/model_q4.onnx(.onnx_data); run npm run download-model first.',
  );
  assert(fs.existsSync(path.join(DIST_DIR, 'manifest.json')), 'Missing dist/; run npm run build first.');

  const profileDir = path.join(os.tmpdir(), `as-bench-${Date.now()}-${process.pid}`);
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

  try {
    const loaded = await cdp.send('Extensions.loadUnpacked', { path: DIST_DIR });
    const extId = loaded.id;

    // Configure local model mirror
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
        expression: `chrome.storage.local.set({ modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)} })`,
        awaitPromise: true,
      },
      popupSession,
    );
    await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });

    // Helper for test_page & common_ui_page extension interactions
    async function attachInstrumentedPage(url, injectGlInstrument = false) {
      const target = await cdp.send('Target.createTarget', { url });
      const { sessionId } = await cdp.send('Target.attachToTarget', {
        targetId: target.targetId,
        flatten: true,
      });
      const contexts = [];
      cdp.onEvent((msg) => {
        if (msg.method === 'Runtime.executionContextCreated') {
          contexts.push(msg.params.context);
        }
      });
      await cdp.send('Runtime.enable', {}, sessionId);
      await cdp.send('Page.enable', {}, sessionId);
      await cdp.send('DOM.enable', {}, sessionId);
      const frameTree = await cdp.send('Page.getFrameTree', {}, sessionId);
      const topFrameId = frameTree.frameTree.frame.id;
      await cdp.send(
        'Emulation.setDeviceMetricsOverride',
        { width: 1600, height: 1200, deviceScaleFactor: 1, mobile: false },
        sessionId,
      );

      if (injectGlInstrument) {
        await cdp.send(
          'Page.addScriptToEvaluateOnNewDocument',
          {
            source: `(() => {
              const stats = { texImage2D: 0, texSubImage2D: 0, rafCount: 0, rafTotalMs: 0 };
              window.__GL_BENCH_STATS__ = stats;
              const origTex = WebGL2RenderingContext.prototype.texImage2D;
              WebGL2RenderingContext.prototype.texImage2D = function (...args) {
                stats.texImage2D++;
                return origTex.apply(this, args);
              };
              const origSub = WebGL2RenderingContext.prototype.texSubImage2D;
              WebGL2RenderingContext.prototype.texSubImage2D = function (...args) {
                stats.texSubImage2D++;
                return origSub.apply(this, args);
              };
            })()`,
          },
          sessionId,
        );
        contexts.length = 0;
        await cdp.send('Page.reload', { ignoreCache: false }, sessionId);
      }

      await sleep(1600);
      return { targetId: target.targetId, sessionId, contexts, topFrameId };
    }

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
        if (n.nodeName === 'BUTTON') out.topPageToggles.push({ nodeId: n.nodeId, text: readText(n).trim() });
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

    async function waitStatusMatch(sessionId, substr, timeoutMs = 25000) {
      const deadline = Date.now() + timeoutMs;
      while (Date.now() < deadline) {
        const s = await inspectDom(sessionId);
        const txt = s.overlays[0]?.statusText || '';
        if (txt.includes(substr)) return { s, txt };
        await sleep(25);
      }
      throw new Error(`Timeout waiting for status matching "${substr}"`);
    }

    // --- E2E Bench 2: Static Image Cold + Warm Latency & Steady-State Video Inference Throughput ---
    console.log('[BENCH] Attaching test_page.html...');
    const page1 = await attachInstrumentedPage(`${baseUrl}/test_page.html`, false);
    const s1 = await inspectDom(page1.sessionId);
    const imgBtn = s1.topDetectorButtons.find((b) => b.title.includes('img'));
    assert(imgBtn, 'Missing img button');

    const tCold0 = performance.now();
    await clickNode(page1.sessionId, imgBtn.nodeId);
    const coldRes = await waitStatusMatch(page1.sessionId, 'Depth Anything V2 (');
    const coldStaticImageMs = performance.now() - tCold0;
    const coldOrtMatch = coldRes.txt.match(/(\d+)ms/);
    const coldStaticOrtMs = coldOrtMatch ? Number(coldOrtMatch[1]) : 0;
    console.log(`[BENCH] Cold static img: ${coldStaticImageMs.toFixed(1)}ms (ORT ${coldStaticOrtMs}ms)`);

    // Exit and test warm static image latency (model session already resident)
    await clickNode(page1.sessionId, coldRes.s.overlays[0].exitNodeId);
    await sleep(350);

    const s1b = await inspectDom(page1.sessionId);
    const imgBtn2 =
      s1b.topDetectorButtons.find((b) => b.title.includes('picture')) ||
      s1b.topDetectorButtons.find((b) => b.title.includes('img'));
    const tWarm0 = performance.now();
    await clickNode(page1.sessionId, imgBtn2.nodeId);
    const warmRes = await waitStatusMatch(page1.sessionId, 'Depth Anything V2 (');
    const warmStaticImageMs = performance.now() - tWarm0;
    const warmOrtMatch = warmRes.txt.match(/(\d+)ms/);
    const warmStaticOrtMs = warmOrtMatch ? Number(warmOrtMatch[1]) : 0;
    console.log(`[BENCH] Warm static img: ${warmStaticImageMs.toFixed(1)}ms (ORT ${warmStaticOrtMs}ms)`);

    // Close and re-open the exact same static image to benchmark static depth cache hit rate
    await clickNode(page1.sessionId, warmRes.s.overlays[0].exitNodeId);
    await sleep(350);
    const s1c = await inspectDom(page1.sessionId);
    const imgBtn2Repeat =
      s1c.topDetectorButtons.find((b) => b.title.includes('picture')) ||
      s1c.topDetectorButtons.find((b) => b.title.includes('img'));
    const tRepeat0 = performance.now();
    await clickNode(page1.sessionId, imgBtn2Repeat.nodeId);
    const repeatRes = await waitStatusMatch(page1.sessionId, 'Depth Anything V2 (');
    const repeatStaticImageMs = performance.now() - tRepeat0;
    const repeatOrtMatch = repeatRes.txt.match(/(\d+)ms/);
    const repeatStaticOrtMs = repeatOrtMatch ? Number(repeatOrtMatch[1]) : 0;
    console.log(
      `[BENCH] Repeat static img: ${repeatStaticImageMs.toFixed(1)}ms (ORT ${repeatStaticOrtMs}ms)`,
    );

    // Measure GPU texture uploads on static spatialized image over 1.5s
    const extCtx = page1.contexts.find(
      (c) =>
        c.auxData?.frameId === page1.topFrameId &&
        c.auxData?.isDefault === false &&
        c.origin?.startsWith('chrome-extension://'),
    );
    await clickNode(page1.sessionId, repeatRes.s.overlays[0].exitNodeId);
    await sleep(350);

    assert(extCtx, 'Expected extension isolated context');
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: extCtx.id,
        expression: `(() => {
          const stats = { texImage2D: 0, texSubImage2D: 0, rafCount: 0, rafCpuMs: 0 };
          window.__GL_STATS__ = stats;
          const origTex = WebGL2RenderingContext.prototype.texImage2D;
          WebGL2RenderingContext.prototype.texImage2D = function (...a) {
            stats.texImage2D++;
            return origTex.apply(this, a);
          };
          const origSub = WebGL2RenderingContext.prototype.texSubImage2D;
          WebGL2RenderingContext.prototype.texSubImage2D = function (...a) {
            stats.texSubImage2D++;
            return origSub.apply(this, a);
          };
          const origRaf = window.requestAnimationFrame.bind(window);
          window.requestAnimationFrame = (cb) => origRaf((ts) => {
            const t = performance.now();
            const r = cb(ts);
            stats.rafCpuMs += performance.now() - t;
            stats.rafCount++;
            return r;
          });
        })()`,
      },
      page1.sessionId,
    );

    const sStaticGl = await inspectDom(page1.sessionId);
    const imgBtnGl = sStaticGl.topDetectorButtons.find((b) => b.title.includes('img'));
    await clickNode(page1.sessionId, imgBtnGl.nodeId);
    await waitStatusMatch(page1.sessionId, 'Depth Anything V2 (');
    const beforeSample = await cdp.send(
      'Runtime.evaluate',
      {
        contextId: extCtx.id,
        expression: `({ ...window.__GL_STATS__ })`,
        returnByValue: true,
      },
      page1.sessionId,
    );
    await sleep(1500);
    const afterSample = await cdp.send(
      'Runtime.evaluate',
      {
        contextId: extCtx.id,
        expression: `({ ...window.__GL_STATS__ })`,
        returnByValue: true,
      },
      page1.sessionId,
    );
    const b = beforeSample.result.value;
    const a = afterSample.result.value;
    const staticSteadyRafCount = Math.max(1, a.rafCount - b.rafCount);
    const staticSteadyRafCpuMs = (a.rafCpuMs - b.rafCpuMs) / staticSteadyRafCount;
    const staticSteadyTexImage2D = a.texImage2D - b.texImage2D;
    const staticSteadyTexSubImage2D = a.texSubImage2D - b.texSubImage2D;
    console.log(
      `[BENCH] Static GL steady 1.5s: rAF=${staticSteadyRafCount} ` +
        `mean=${staticSteadyRafCpuMs.toFixed(3)}ms, ` +
        `texImage2D=${staticSteadyTexImage2D}, texSubImage2D=${staticSteadyTexSubImage2D}`,
    );

    const sExitGl = await inspectDom(page1.sessionId);
    await clickNode(page1.sessionId, sExitGl.overlays[0].exitNodeId);
    await sleep(350);

    // Measure continuous <video> steady-state inference throughput via instrumented
    // chrome.runtime.sendMessage.
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: extCtx.id,
        expression: `(() => {
          const vstats = { frames: 0, dropped: 0, totalRoundTripMs: 0, totalInferMs: 0 };
          window.__VIDEO_BENCH__ = vstats;
          const origSend = chrome.runtime.sendMessage.bind(chrome.runtime);
          chrome.runtime.sendMessage = function (msg, ...rest) {
            if (msg && msg.type === 'ESTIMATE_DEPTH' && msg.payload?.isVideo) {
              const t0 = performance.now();
              return Promise.resolve(origSend(msg, ...rest)).then((res) => {
                const dt = performance.now() - t0;
                if (res?.dropped) {
                  vstats.dropped++;
                } else if (res && !res.error) {
                  vstats.frames++;
                  vstats.totalRoundTripMs += dt;
                  vstats.totalInferMs += res.inferenceMs || 0;
                }
                return res;
              });
            }
            return origSend(msg, ...rest);
          };
        })()`,
      },
      page1.sessionId,
    );

    const sVid = await inspectDom(page1.sessionId);
    const vidBtn = sVid.topDetectorButtons.find((b) => b.title.includes('video'));
    assert(vidBtn, 'Missing video button');
    await clickNode(page1.sessionId, vidBtn.nodeId);
    await waitStatusMatch(page1.sessionId, 'Depth Anything V2 (');
    // Reset after warmup frame and observe ~3 seconds of continuous video spatialization
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: extCtx.id,
        expression:
          'Object.assign(window.__VIDEO_BENCH__, ' +
          '{ frames: 0, dropped: 0, totalRoundTripMs: 0, totalInferMs: 0 })',
      },
      page1.sessionId,
    );
    await sleep(3200);
    const vidRes = await cdp.send(
      'Runtime.evaluate',
      {
        contextId: extCtx.id,
        expression: `({ ...window.__VIDEO_BENCH__ })`,
        returnByValue: true,
      },
      page1.sessionId,
    );
    const vr = vidRes.result.value;
    const videoMeanRoundTripMs = vr.frames > 0 ? vr.totalRoundTripMs / vr.frames : 0;
    const videoMeanInferMs = vr.frames > 0 ? vr.totalInferMs / vr.frames : 0;
    const videoFps = vr.frames / 3.2;

    await cdp.send('Target.closeTarget', { targetId: page1.targetId });

    // --- E2E Bench 3: Detector scroll layout overhead on common_ui_page.html ---
    const page2 = await attachInstrumentedPage(`${baseUrl}/common_ui_page.html`, false);
    const page2ExtCtx = page2.contexts.find(
      (c) =>
        c.auxData?.frameId === page2.topFrameId &&
        c.auxData?.isDefault === false &&
        c.origin?.startsWith('chrome-extension://'),
    );
    assert(page2ExtCtx, 'Expected extension isolated context on common_ui_page');
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: page2ExtCtx.id,
        expression: `(() => {
          window.__DETECTOR_SCROLL_BENCH__ = { rafCalls: 0, rafCpuMs: 0 };
          const origRaf = window.requestAnimationFrame.bind(window);
          window.requestAnimationFrame = (cb) => origRaf((ts) => {
            const t0 = performance.now();
            const r = cb(ts);
            window.__DETECTOR_SCROLL_BENCH__.rafCpuMs += performance.now() - t0;
            window.__DETECTOR_SCROLL_BENCH__.rafCalls++;
            return r;
          });
        })()`,
      },
      page2.sessionId,
    );
    // Add 120 dense media cards temporarily, measure 20 scroll layout passes, then remove them cleanly
    const detectorScrollRes = await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(async () => {
          const host = document.createElement('section');
          host.id = '__bench_cards__';
          host.style.cssText = 'display:grid;grid-template-columns:repeat(4,1fr);gap:8px;padding:12px;';
          const svgMarkup =
            '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160">' +
            '<rect width="240" height="160" fill="#1e3a8a"/>' +
            '<circle cx="120" cy="80" r="40" fill="#f97316"/></svg>';
          const svg = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svgMarkup);
          for (let i = 0; i < 120; i++) {
            const card = document.createElement('div');
            card.style.cssText = 'overflow:hidden;border-radius:8px;background:#0f172a;';
            const img = document.createElement('img');
            img.src = svg;
            img.width = 240;
            img.height = 160;
            img.style.cssText = 'width:100%;height:160px;display:block;';
            card.appendChild(img);
            host.appendChild(card);
          }
          document.body.appendChild(host);
          await new Promise((r) => setTimeout(r, 450));
          return true;
        })()`,
        awaitPromise: true,
        returnByValue: true,
      },
      page2.sessionId,
    );
    void detectorScrollRes;
    await cdp.send(
      'Runtime.evaluate',
      {
        contextId: page2ExtCtx.id,
        expression: `Object.assign(window.__DETECTOR_SCROLL_BENCH__, { rafCalls: 0, rafCpuMs: 0 })`,
      },
      page2.sessionId,
    );
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(async () => {
          for (let i = 0; i < 20; i++) {
            window.scrollTo(0, (i % 2 === 0 ? 1 : -1) * 40 + i * 25);
            window.dispatchEvent(new Event('scroll'));
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          }
          document.getElementById('__bench_cards__')?.remove();
          window.scrollTo(0, 0);
          await new Promise((r) => setTimeout(r, 250));
        })()`,
        awaitPromise: true,
      },
      page2.sessionId,
    );
    const detectorStatsRes = await cdp.send(
      'Runtime.evaluate',
      {
        contextId: page2ExtCtx.id,
        expression: `({ ...window.__DETECTOR_SCROLL_BENCH__ })`,
        returnByValue: true,
      },
      page2.sessionId,
    );
    const dsr = detectorStatsRes.result.value;
    const detectorScrollMeanMs = dsr.rafCalls > 0 ? dsr.rafCpuMs / dsr.rafCalls : 0;
    console.log(
      `[BENCH] MediaDetector scroll rAF: calls=${dsr.rafCalls}, mean=${detectorScrollMeanMs.toFixed(3)}ms`,
    );

    await cdp.send('Target.closeTarget', { targetId: page2.targetId });

    return {
      detectorScrollMeanMs,
      coldStaticImageMs,
      coldStaticOrtMs,
      warmStaticImageMs,
      warmStaticOrtMs,
      repeatStaticImageMs,
      repeatStaticOrtMs,
      staticSteadyRafCount,
      staticSteadyRafCpuMs,
      staticSteadyTexImage2D,
      staticSteadyTexSubImage2D,
      videoFramesIn3_2s: vr.frames,
      videoMeanRoundTripMs,
      videoMeanInferMs,
      videoFps,
    };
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

async function main() {
  const args = process.argv.slice(2);
  const outIdx = args.indexOf('--out');
  const outPath = outIdx !== -1 ? args[outIdx + 1] : null;

  console.log('[BENCH] Running CPU hot-path micro-benchmarks...');
  const micro = await runMicroBenchmarks();
  console.log('[BENCH] Micro-benchmarks:', JSON.stringify(micro, null, 2));

  console.log('\n[BENCH] Running Chrome MV3 + WebGL2 + ORT E2E benchmarks...');
  const e2e = await runChromeBenchmarks();
  console.log('[BENCH] Chrome E2E benchmarks:', JSON.stringify(e2e, null, 2));

  const combined = { timestamp: new Date().toISOString(), micro, e2e };
  if (outPath) {
    fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
    fs.writeFileSync(path.resolve(outPath), JSON.stringify(combined, null, 2));
    console.log(`\n[BENCH] Wrote results to ${outPath}`);
  }
}

main().catch((err) => {
  console.error('[BENCH FAILED]', err);
  process.exit(1);
});
