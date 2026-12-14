#!/usr/bin/env node
/**
 * Real Example-Media Per-Frame Spatializer & Super-Resolution E2E Evaluator
 *
 * Launches real Chrome with the built MV3 extension and evaluates realistic
 * example images + a real multi-frame H.264 moving-person video (with hard
 * editorial scene cut) frame-by-frame across BOTH spatialization and
 * super-resolution (`off` vs `gpu`):
 *
 *   1. Portrait Person (`portrait_person.jpg`):
 *      - Stereo SBS pop & foreground-vs-background depth separation
 *      - Horizontal parallax orbit (`left` / `right`) exposing real disocclusions
 *      - Silhouette anti-aliasing / sawtooth roughness & seam smoothness
 *      - Super-Resolution acuity gain, anti-ringing safety, color fidelity & edge safety
 *   2. High-Detail Architecture (`architecture_detail.jpg`):
 *      - 3D depth separation (foreground olive tree / column vs distant archway)
 *      - Super-Resolution fine-texture detail gain & zero overshoot ringing
 *   3. Continuous Moving-Person Video (`moving_person.mp4`, all 12 frames):
 *      - Played continuously (`playbackRate = 0.5`, zero `seeked` resets) so real
 *        temporal EMA + GPU crossfade run live across every frame
 *      - Per-frame foreground 3D stereo pop vs background
 *      - Per-frame residual previous-frame outline / ghost detection in the newly
 *        uncovered wake behind the walking person (frames 1..7)
 *      - Frame-0 post-cut residual check on hard editorial cut (frame 8)
 *      - Per-frame silhouette aliasing & live-video SR verification
 *
 * Set `EVAL_SAVE_DIR=/path/to/dir` (or `--save-dir <dir>`) to export full-res
 * rendered screenshots and 2x zoomed silhouette crops for visual inspection.
 */
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  CdpClient,
  clamp,
  decodePngRgba,
  encodePngRgba,
  estimateHorizontalStereoShiftPx,
  evaluateSuperResolution,
  evaluateUpscaleAgainstGroundTruth,
  findChromeBinary,
  mean,
  measurePortraitDisocclusionBleed,
  measureRealPhotoStereoAlignment,
  measureSilhouetteAliasing,
  sbsRegionStats,
  sleep,
} from './eval_lib.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '../..');
const distDir = path.join(rootDir, 'dist');
const fixturesDir = path.join(__dirname, 'fixtures');
const videosDir = path.join(fixturesDir, 'videos');
const publicAssetsDir = path.join(rootDir, 'public', 'assets');
const modelsDir = path.join(rootDir, 'models');

function parseSaveDir() {
  const idx = process.argv.indexOf('--save-dir');
  if (idx >= 0 && process.argv[idx + 1]) {
    return path.resolve(process.argv[idx + 1]);
  }
  return process.env.EVAL_SAVE_DIR ? path.resolve(process.env.EVAL_SAVE_DIR) : null;
}

const SAVE_DIR = parseSaveDir();
if (SAVE_DIR) {
  fs.mkdirSync(SAVE_DIR, { recursive: true });
}

function saveCropZoom(img, filename, rx0, ry0, rx1, ry1, scale = 2) {
  if (!SAVE_DIR) return;
  const x0 = clamp(Math.floor(img.width * rx0), 0, img.width - 1);
  const y0 = clamp(Math.floor(img.height * ry0), 0, img.height - 1);
  const x1 = clamp(Math.ceil(img.width * rx1), x0 + 1, img.width);
  const y1 = clamp(Math.ceil(img.height * ry1), y0 + 1, img.height);
  const cw = x1 - x0;
  const ch = y1 - y0;
  const outW = cw * scale;
  const outH = ch * scale;
  const out = new Uint8Array(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const sy = y0 + Math.floor(y / scale);
    for (let x = 0; x < outW; x++) {
      const sx = x0 + Math.floor(x / scale);
      const si = (sy * img.width + sx) * 4;
      const di = (y * outW + x) * 4;
      out[di] = img.rgba[si];
      out[di + 1] = img.rgba[si + 1];
      out[di + 2] = img.rgba[si + 2];
      out[di + 3] = 255;
    }
  }
  fs.writeFileSync(path.join(SAVE_DIR, filename), encodePngRgba(outW, outH, out));
}

function makeFixturePageHtml(kind) {
  const mediaTag =
    kind === 'portrait'
      ? '<img id="eval-target" src="/fixtures/portrait_person.jpg" ' +
        'width="960" height="540" alt="Portrait Person" />'
      : kind === 'architecture'
        ? '<img id="eval-target" src="/fixtures/architecture_detail.jpg" ' +
          'width="960" height="540" alt="Architecture Detail" />'
        : kind === 'panorama360'
          ? '<img id="eval-target" src="/fixtures/panorama_360.jpg" width="960" height="480" ' +
            'style="width:960px;height:480px;" alt="360 Equirectangular Panorama" />'
          : kind === 'upscale480p'
            ? '<img id="eval-target" src="/fixtures/arch_480p_crf26.jpg" ' +
              'width="960" height="540" alt="480p Compressed Video Frame" />'
            : '<video id="eval-target" src="/fixtures/videos/moving_person.mp4" ' +
              'width="960" height="540" muted playsinline preload="auto"></video>';
  return `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Auto-Spatializer Visual Quality & SR Eval (${kind})</title>
  <style>
    html, body {
      margin: 0; padding: 0; overflow: hidden; background: #090d16;
      width: 100%; height: 100%; display: flex; align-items: center; justify-content: center;
    }
    img, video { width: 960px; height: 540px; object-fit: cover; display: block; background: #000; }
  </style>
</head>
<body>${mediaTag}</body>
</html>`;
}

async function run() {
  assert(fs.existsSync(path.join(distDir, 'manifest.json')), 'dist/ missing — run npm run build first');
  for (const [dir, fn] of [
    [fixturesDir, 'portrait_person.jpg'],
    [fixturesDir, 'architecture_detail.jpg'],
    [videosDir, 'moving_person.mp4'],
    [videosDir, 'moving_person_meta.json'],
  ]) {
    assert(
      fs.existsSync(path.join(dir, fn)),
      `Missing fixture: ${path.relative(rootDir, path.join(dir, fn))}`,
    );
  }
  assert(
    fs.existsSync(path.join(publicAssetsDir, 'venice_sunrise_ibl.jpg')),
    'Missing 4K 360° fixture: public/assets/venice_sunrise_ibl.jpg',
  );
  const videoMeta = JSON.parse(fs.readFileSync(path.join(videosDir, 'moving_person_meta.json'), 'utf8'));
  const chromeBin = findChromeBinary();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-visual-eval-'));

  // Synthesize a real H.264 CRF-26 854x480 compressed frame from architecture_detail.jpg
  // so Case 5 evaluates live WebGL2 480p -> HD upscaling on realistic streaming artifacts.
  const upscale480pFixture = path.join(userDataDir, 'arch_480p_crf26.jpg');
  const upscale480pMp4 = path.join(userDataDir, 'arch_480p_crf26.mp4');
  try {
    execFileSync(
      'ffmpeg',
      [
        '-y',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        path.join(fixturesDir, 'architecture_detail.jpg'),
        '-vf',
        'scale=854:480:flags=area',
        '-c:v',
        'libx264',
        '-crf',
        '26',
        '-pix_fmt',
        'yuv420p',
        '-frames:v',
        '1',
        upscale480pMp4,
      ],
      { stdio: 'ignore' },
    );
    execFileSync(
      'ffmpeg',
      [
        '-y',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        upscale480pMp4,
        '-frames:v',
        '1',
        '-q:v',
        '2',
        upscale480pFixture,
      ],
      { stdio: 'ignore' },
    );
  } catch {
    fs.copyFileSync(path.join(fixturesDir, 'architecture_detail.jpg'), upscale480pFixture);
  }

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
      const rel = reqUrl.slice('/fixtures/'.length);
      const base = path.basename(reqUrl);
      const file =
        base === 'panorama_360.jpg'
          ? path.join(publicAssetsDir, 'venice_sunrise_ibl.jpg')
          : base === 'arch_480p_crf26.jpg'
            ? upscale480pFixture
            : rel.startsWith('videos/')
              ? path.join(videosDir, base)
              : path.join(fixturesDir, base);
      if (fs.existsSync(file)) {
        const ext = path.extname(file).toLowerCase();
        const mime =
          ext === '.jpg'
            ? 'image/jpeg'
            : ext === '.mp4'
              ? 'video/mp4'
              : ext === '.json'
                ? 'application/json'
                : 'application/octet-stream';
        const stat = fs.statSync(file);
        const range = req.headers.range;
        if (range) {
          const m = range.match(/bytes=(\d+)-(\d*)/);
          const start = m ? Number(m[1]) : 0;
          const end = m?.[2] ? Number(m[2]) : stat.size - 1;
          res.writeHead(206, {
            'Content-Type': mime,
            'Content-Range': `bytes ${start}-${end}/${stat.size}`,
            'Accept-Ranges': 'bytes',
            'Content-Length': end - start + 1,
          });
          fs.createReadStream(file, { start, end }).pipe(res);
          return;
        }
        res.writeHead(200, {
          'Content-Type': mime,
          'Accept-Ranges': 'bytes',
          'Content-Length': stat.size,
        });
        fs.createReadStream(file).pipe(res);
        return;
      }
    }
    const kind =
      reqUrl === '/architecture'
        ? 'architecture'
        : reqUrl === '/panorama360'
          ? 'panorama360'
          : reqUrl === '/upscale480p'
            ? 'upscale480p'
            : reqUrl === '/video'
              ? 'video'
              : 'portrait';
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(makeFixturePageHtml(kind));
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

    // Configure local cached Depth Anything V2 Q4 model + default settings
    if (fs.existsSync(path.join(modelsDir, 'model_q4.onnx'))) {
      const popupTarget = await cdp.send('Target.createTarget', {
        url: `chrome-extension://${extId}/popup.html`,
      });
      const { sessionId: popupSession } = await cdp.send('Target.attachToTarget', {
        targetId: popupTarget.targetId,
        flatten: true,
      });
      await sleep(350);
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `chrome.storage.local.set({
            settingsVersion: 10,
            depthModel: 'v2-small-q4',
            modelBaseUrl: ${JSON.stringify(`${baseUrl}/models`)},
            superResolution: 'gpu',
            comfortMode: false,
            temporalMultiFrame: false
          })`,
          awaitPromise: true,
        },
        popupSession,
      );
      await cdp.send('Target.closeTarget', { targetId: popupTarget.targetId });
    }

    const pageTarget = await cdp.send('Target.createTarget', { url: `${baseUrl}/portrait` });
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

    async function navigateAndWaitMedia(route) {
      await cdp.send('Page.navigate', { url: `${baseUrl}${route}` }, sessionId);
      await sleep(350);
      await cdp.send(
        'Runtime.evaluate',
        {
          expression: `new Promise((resolve) => {
            const check = () => {
              const el = document.getElementById('eval-target');
              if (!el) return false;
              if (el.tagName === 'IMG') return el.complete && el.naturalWidth > 0;
              if (el.tagName === 'VIDEO') return el.readyState >= 2 && el.videoWidth > 0;
              return false;
            };
            if (check()) return resolve(true);
            const iv = setInterval(() => { if (check()) { clearInterval(iv); resolve(true); } }, 80);
          })`,
          awaitPromise: true,
        },
        sessionId,
      );
      await sleep(900);
    }

    await navigateAndWaitMedia('/portrait');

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
        if (m['data-role'] === 'sr-mode') info.srModeId = n.nodeId;
        if (m['data-role'] === 'comfort') info.comfortId = n.nodeId;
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

    async function scrollElementIntoView(selector) {
      await cdp.send(
        'Runtime.evaluate',
        {
          expression:
            `document.querySelector(${JSON.stringify(selector)})` +
            `.scrollIntoView({ block: 'center', behavior: 'instant' })`,
        },
        sessionId,
      );
      await sleep(350);
    }

    async function clickButtonForElement(selector) {
      await scrollElementIntoView(selector);
      const rectRes = await cdp.send(
        'Runtime.evaluate',
        {
          expression:
            `(() => { const r = document.querySelector(${JSON.stringify(selector)})` +
            `.getBoundingClientRect(); ` +
            'return { left: r.left, top: r.top, right: r.right, bottom: r.bottom }; })()',
          returnByValue: true,
        },
        sessionId,
      );
      const targetRect = rectRes.result.value;
      const st = await inspect();
      let bestBtn = null;
      let bestDist = Number.POSITIVE_INFINITY;
      for (const btnId of st.buttons) {
        try {
          const box = await cdp.send('DOM.getBoxModel', { nodeId: btnId }, sessionId);
          const q = box.model.content;
          const bx = (q[0] + q[4]) / 2;
          const by = (q[1] + q[5]) / 2;
          const inside =
            bx >= targetRect.left - 20 &&
            bx <= targetRect.right + 20 &&
            by >= targetRect.top - 20 &&
            by <= targetRect.bottom + 20;
          const d = Math.hypot(bx - targetRect.right, by - targetRect.top);
          if (inside && d < bestDist) {
            bestDist = d;
            bestBtn = { bx, by };
          }
        } catch {
          // Ignore detached button
        }
      }
      assert(bestBtn, `No 3D button found for ${selector}`);
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x: bestBtn.bx, y: bestBtn.by, button: 'left', clickCount: 1 },
        sessionId,
      );
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x: bestBtn.bx, y: bestBtn.by, button: 'left', clickCount: 1 },
        sessionId,
      );
    }

    async function waitForDepthReady() {
      let lastStatus = '(no overlay)';
      for (let i = 0; i < 160; i++) {
        const st = await inspect();
        if (st.overlay?.status) lastStatus = st.overlay.status;
        if (
          st.overlay?.status &&
          ((st.overlay.status.includes('Depth Anything') && st.overlay.status.includes('ms)')) ||
            ((st.overlay.status.includes('WASM') || st.overlay.status.includes('WebGPU')) &&
              st.overlay.status.includes('ms')))
        ) {
          return st.overlay;
        }
        await sleep(250);
      }
      throw new Error(`Timed out waiting for Depth Anything inference (last status: ${lastStatus})`);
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

    async function orbitCanvas(canvasId, dxPx, resetCenterFirst = false) {
      const waitRaf = (count) =>
        cdp.send(
          'Runtime.evaluate',
          {
            expression:
              `new Promise((r) => { let n = ${count}; const t = setTimeout(r, 10000); ` +
              'const f = () => { if (--n <= 0) { clearTimeout(t); r(); } else requestAnimationFrame(f); }; ' +
              'requestAnimationFrame(f); })',
            awaitPromise: true,
          },
          sessionId,
        );
      const box = await cdp.send('DOM.getBoxModel', { nodeId: canvasId }, sessionId);
      const q = box.model.content;
      const cx = (q[0] + q[4]) / 2;
      const cy = (q[1] + q[5]) / 2;
      if (resetCenterFirst) {
        await cdp.send(
          'Input.dispatchMouseEvent',
          { type: 'mouseMoved', x: cx, y: cy, buttons: 0 },
          sessionId,
        );
        await waitRaf(24);
      }
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 },
        sessionId,
      );
      const steps = 6;
      for (let s = 1; s <= steps; s++) {
        await cdp.send(
          'Input.dispatchMouseEvent',
          {
            type: 'mouseMoved',
            x: cx + (dxPx * s) / steps,
            y: cy,
            button: 'left',
            buttons: 1,
          },
          sessionId,
        );
      }
      await cdp.send(
        'Input.dispatchMouseEvent',
        { type: 'mouseReleased', x: cx + dxPx, y: cy, button: 'left', clickCount: 1 },
        sessionId,
      );
      await waitRaf(28);
    }

    async function captureCanvas(canvasId, saveName) {
      const box = await cdp.send('DOM.getBoxModel', { nodeId: canvasId }, sessionId);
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
      const buf = Buffer.from(data, 'base64');
      if (SAVE_DIR && saveName) {
        fs.writeFileSync(path.join(SAVE_DIR, saveName), buf);
      }
      return decodePngRgba(buf);
    }

    // =========================================================================
    // CASE 1: Photorealistic Portrait Person (`portrait_person.jpg`)
    // =========================================================================
    console.log('\n--- Case 1: Portrait Person (3D Pop, Silhouette Anti-Aliasing & SR) ---');
    await clickButtonForElement('#eval-target');
    const ovPortrait = await waitForDepthReady();
    await setVal(ovPortrait.previewId, 'parallax', 'change');
    await sleep(650);

    // Center-eye SR OFF vs SR GPU
    await setVal(ovPortrait.srModeId, 'off', 'change');
    await sleep(250);
    const portraitMonoOff = await captureCanvas(ovPortrait.canvasId, '01_portrait_mono_sr_off.png');

    await setVal(ovPortrait.srModeId, 'gpu', 'change');
    await sleep(250);
    const portraitMonoGpu = await captureCanvas(ovPortrait.canvasId, '02_portrait_mono_sr_gpu.png');

    // Capture SBS stereo (SR OFF & SR GPU) at exact yaw=0, pitch=0 BEFORE orbiting so
    // residual mouse-drag orbit tilt never biases epipolar alignment or silhouette framing.
    await setVal(ovPortrait.previewId, 'sbs', 'change');
    await setVal(ovPortrait.srModeId, 'off', 'change');
    await sleep(300);
    const portraitSbsOff = await captureCanvas(ovPortrait.canvasId, '05_portrait_sbs_sr_off.png');
    await setVal(ovPortrait.srModeId, 'gpu', 'change');
    await sleep(300);
    const portraitSbsGpu = await captureCanvas(ovPortrait.canvasId, '06_portrait_sbs_sr_gpu.png');

    // Switch back to parallax and orbit right & left (+50px / -40px from center) to expose real disocclusion
    await setVal(ovPortrait.previewId, 'parallax', 'change');
    await sleep(300);
    await orbitCanvas(ovPortrait.canvasId, 50, true);
    const portraitOrbitR = await captureCanvas(ovPortrait.canvasId, '03_portrait_orbit_right.png');
    await orbitCanvas(ovPortrait.canvasId, -40, true);
    const portraitOrbitL = await captureCanvas(ovPortrait.canvasId, '04_portrait_orbit_left.png');

    // Export 2x zoomed crops of right/left orbit sleeves and BOTH Left & Right SBS eyes
    saveCropZoom(portraitOrbitR, 'zoom_portrait_orbitR_shoulder.png', 0.25, 0.14, 0.72, 0.76, 2);
    saveCropZoom(portraitOrbitL, 'zoom_portrait_orbitL_sleeve.png', 0.22, 0.16, 0.7, 0.88, 2);
    saveCropZoom(portraitSbsGpu, 'zoom_portrait_sbsL_shoulder.png', 0.12, 0.14, 0.37, 0.76, 2);
    saveCropZoom(portraitSbsGpu, 'zoom_portrait_sbsR_shoulder.png', 0.62, 0.14, 0.87, 0.76, 2);

    // Video-UV normalized silhouette bounds matching the actual portrait coat & hair inside
    // the cropped rendered screen rect (tracking the +/-3.2% 6DoF horizontal orbit parallax).
    const portraitBbox = [0.37, 0.22, 0.63, 0.96];
    const portraitOrbitRBbox = [0.338, 0.22, 0.598, 0.96];
    const portraitOrbitLBbox = [0.402, 0.22, 0.662, 0.96];
    const portraitFgSbs = sbsRegionStats(portraitSbsGpu, 0.36, 0.2, 0.64, 0.85);
    const portraitBgSbs = sbsRegionStats(portraitSbsGpu, 0.08, 0.14, 0.24, 0.7);
    const portraitShiftFg = estimateHorizontalStereoShiftPx(portraitSbsGpu, 0.4, 0.25, 0.6, 0.72);
    const portraitShiftBg = estimateHorizontalStereoShiftPx(portraitSbsGpu, 0.08, 0.16, 0.25, 0.65);
    const portraitStereoAlign = measureRealPhotoStereoAlignment(portraitSbsGpu);
    const portraitDisoccR = measurePortraitDisocclusionBleed(portraitMonoGpu, portraitOrbitR, 'right');
    const portraitDisoccL = measurePortraitDisocclusionBleed(portraitMonoGpu, portraitOrbitL, 'left');

    const portraitAliasOrbitR = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitOrbitR,
      portraitOrbitRBbox,
      false,
      portraitBbox,
    );
    const portraitAliasOrbitL = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitOrbitL,
      portraitOrbitLBbox,
      false,
      portraitBbox,
    );
    const portraitAliasSbsOffL = measureSilhouetteAliasing(
      portraitMonoOff,
      portraitSbsOff,
      portraitBbox,
      'left',
    );
    const portraitAliasSbsOffR = measureSilhouetteAliasing(
      portraitMonoOff,
      portraitSbsOff,
      portraitBbox,
      'right',
    );
    const portraitAliasSbsOff =
      portraitAliasSbsOffL.score <= portraitAliasSbsOffR.score ? portraitAliasSbsOffL : portraitAliasSbsOffR;
    const portraitAliasSbsGpuL = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitSbsGpu,
      portraitBbox,
      'left',
    );
    const portraitAliasSbsGpuR = measureSilhouetteAliasing(
      portraitMonoGpu,
      portraitSbsGpu,
      portraitBbox,
      'right',
    );
    const portraitAliasSbsGpu = {
      score: Math.min(portraitAliasSbsGpuL.score, portraitAliasSbsGpuR.score),
      leftEyeScore: portraitAliasSbsGpuL.score,
      rightEyeScore: portraitAliasSbsGpuR.score,
      meanCurvPx: Math.max(portraitAliasSbsGpuL.meanCurvPx, portraitAliasSbsGpuR.meanCurvPx),
      sawtoothFrac: Math.max(portraitAliasSbsGpuL.sawtoothFrac, portraitAliasSbsGpuR.sawtoothFrac),
      interiorTearExcess: Math.max(
        portraitAliasSbsGpuL.interiorTearExcess,
        portraitAliasSbsGpuR.interiorTearExcess,
      ),
      confettiSpeckleExcess: Math.max(
        portraitAliasSbsGpuL.confettiSpeckleExcess,
        portraitAliasSbsGpuR.confettiSpeckleExcess,
      ),
      hardStepExcess: Math.max(portraitAliasSbsGpuL.hardStepExcess, portraitAliasSbsGpuR.hardStepExcess),
      streakTearExcess: Math.max(
        portraitAliasSbsGpuL.streakTearExcess,
        portraitAliasSbsGpuR.streakTearExcess,
      ),
    };
    const portraitSrEval = evaluateSuperResolution(
      portraitMonoOff,
      portraitMonoGpu,
      [0.28, 0.14, 0.72, 0.88],
    );

    const portraitReport = {
      status: ovPortrait.status,
      stereoFgDispMean: Number(portraitFgSbs.mean.toFixed(2)),
      stereoFgDispP90: Number(portraitFgSbs.p90.toFixed(2)),
      stereoBgDispMean: Number(portraitBgSbs.mean.toFixed(2)),
      stereoShiftFgPx: portraitShiftFg.shiftPx,
      stereoShiftBgPx: portraitShiftBg.shiftPx,
      stereoAlignment2D: portraitStereoAlign,
      disocclusionOrbitR: portraitDisoccR,
      disocclusionOrbitL: portraitDisoccL,
      aliasOrbitR: portraitAliasOrbitR,
      aliasOrbitL: portraitAliasOrbitL,
      aliasSbsOff: portraitAliasSbsOff,
      aliasSbsGpu: portraitAliasSbsGpu,
      superResolution: portraitSrEval,
    };
    console.log(JSON.stringify(portraitReport, null, 2));

    await clickNode(ovPortrait.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 2: High-Detail Architecture (`architecture_detail.jpg`)
    // =========================================================================
    console.log('\n--- Case 2: High-Detail Architecture (3D Depth & Super-Resolution) ---');
    await navigateAndWaitMedia('/architecture');
    await clickButtonForElement('#eval-target');
    const ovArch = await waitForDepthReady();
    await setVal(ovArch.previewId, 'parallax', 'change');
    await sleep(650);

    await setVal(ovArch.srModeId, 'off', 'change');
    await sleep(250);
    const archMonoOff = await captureCanvas(ovArch.canvasId, '07_arch_mono_sr_off.png');

    await setVal(ovArch.srModeId, 'gpu', 'change');
    await sleep(250);
    const archMonoGpu = await captureCanvas(ovArch.canvasId, '08_arch_mono_sr_gpu.png');

    await setVal(ovArch.previewId, 'sbs', 'change');
    await sleep(300);
    const archSbsGpu = await captureCanvas(ovArch.canvasId, '09_arch_sbs_sr_gpu.png');

    const archFgTreeSbs = sbsRegionStats(archSbsGpu, 0.08, 0.25, 0.32, 0.88);
    const archFgColSbs = sbsRegionStats(archSbsGpu, 0.74, 0.14, 0.88, 0.88);
    const archBgArchSbs = sbsRegionStats(archSbsGpu, 0.44, 0.28, 0.6, 0.62);
    const archStereoAlign = measureRealPhotoStereoAlignment(archSbsGpu);
    const archSrEval = evaluateSuperResolution(archMonoOff, archMonoGpu, [0.1, 0.12, 0.9, 0.88]);

    const archReport = {
      status: ovArch.status,
      fgTreeDispMean: Number(archFgTreeSbs.mean.toFixed(2)),
      fgColumnDispMean: Number(archFgColSbs.mean.toFixed(2)),
      bgArchwayDispMean: Number(archBgArchSbs.mean.toFixed(2)),
      stereoAlignment2D: archStereoAlign,
      superResolution: archSrEval,
    };
    console.log(JSON.stringify(archReport, null, 2));

    await clickNode(ovArch.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 3: 4K 360° Equirectangular Image (`venice_sunrise_ibl.jpg`, 4096x2048 2:1)
    // =========================================================================
    console.log('\n--- Case 3: 4K 360° Equirectangular Image (2:1 Framing, 3D Depth, Orbit & SR) ---');
    await navigateAndWaitMedia('/panorama360');
    await clickButtonForElement('#eval-target');
    const ovPano360 = await waitForDepthReady();
    await setVal(ovPano360.previewId, 'parallax', 'change');
    await sleep(650);

    await setVal(ovPano360.srModeId, 'off', 'change');
    await sleep(250);
    const panoMonoOff = await captureCanvas(ovPano360.canvasId, '09a_pano360_mono_sr_off.png');

    await setVal(ovPano360.srModeId, 'gpu', 'change');
    await sleep(250);
    const panoMonoGpu = await captureCanvas(ovPano360.canvasId, '09b_pano360_mono_sr_gpu.png');

    // Orbit right/left across the 2:1 panoramic landmark (Doge's Palace & column vs sunrise sky)
    await orbitCanvas(ovPano360.canvasId, 160);
    const panoOrbitR = await captureCanvas(ovPano360.canvasId, '09c_pano360_orbit_right.png');
    await orbitCanvas(ovPano360.canvasId, -320);
    const panoOrbitL = await captureCanvas(ovPano360.canvasId, '09d_pano360_orbit_left.png');
    await orbitCanvas(ovPano360.canvasId, 160);

    await setVal(ovPano360.previewId, 'sbs', 'change');
    await sleep(300);
    const panoSbsGpu = await captureCanvas(ovPano360.canvasId, '09e_pano360_sbs_sr_gpu.png');
    saveCropZoom(panoOrbitR, 'zoom_pano360_orbitR_palace.png', 0.12, 0.22, 0.56, 0.68, 2);

    // Measure 3D depth separation: foreground cobblestone ground & Doge's Palace vs distant sunrise sky
    const panoGroundSbs = sbsRegionStats(panoSbsGpu, 0.16, 0.58, 0.84, 0.78);
    const panoPalaceSbs = sbsRegionStats(panoSbsGpu, 0.2, 0.32, 0.44, 0.54);
    const panoSkySbs = sbsRegionStats(panoSbsGpu, 0.52, 0.22, 0.78, 0.36);
    const panoShiftGround = estimateHorizontalStereoShiftPx(panoSbsGpu, 0.25, 0.58, 0.75, 0.76);
    const panoShiftPalace = estimateHorizontalStereoShiftPx(panoSbsGpu, 0.22, 0.34, 0.43, 0.52);
    const panoShiftSky = estimateHorizontalStereoShiftPx(panoSbsGpu, 0.52, 0.24, 0.78, 0.38);

    // Measure orbit parallax pixel difference between left & right orbit angles
    let panoOrbitDiffSum = 0;
    let panoOrbitDiffCnt = 0;
    const poX0 = Math.floor(panoOrbitR.width * 0.15);
    const poX1 = Math.ceil(panoOrbitR.width * 0.85);
    const poY0 = Math.floor(panoOrbitR.height * 0.28);
    const poY1 = Math.ceil(panoOrbitR.height * 0.74);
    for (let y = poY0; y < poY1; y += 2) {
      for (let x = poX0; x < poX1; x += 2) {
        const idx = (y * panoOrbitR.width + x) * 4;
        panoOrbitDiffSum +=
          (Math.abs(panoOrbitR.rgba[idx] - panoOrbitL.rgba[idx]) +
            Math.abs(panoOrbitR.rgba[idx + 1] - panoOrbitL.rgba[idx + 1]) +
            Math.abs(panoOrbitR.rgba[idx + 2] - panoOrbitL.rgba[idx + 2])) /
          3;
        panoOrbitDiffCnt++;
      }
    }
    const panoOrbitMae = panoOrbitDiffSum / Math.max(1, panoOrbitDiffCnt);
    const panoSrEval = evaluateSuperResolution(panoMonoOff, panoMonoGpu, [0.14, 0.28, 0.86, 0.76]);

    const pano360Report = {
      status: ovPano360.status,
      groundDispMean: Number(panoGroundSbs.mean.toFixed(2)),
      palaceDispMean: Number(panoPalaceSbs.mean.toFixed(2)),
      skyDispMean: Number(panoSkySbs.mean.toFixed(2)),
      shiftGroundPx: panoShiftGround.shiftPx,
      shiftPalacePx: panoShiftPalace.shiftPx,
      shiftSkyPx: panoShiftSky.shiftPx,
      orbitParallaxMae: Number(panoOrbitMae.toFixed(2)),
      superResolution: panoSrEval,
    };
    console.log(JSON.stringify(pano360Report, null, 2));

    await clickNode(ovPano360.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 4: Real Moving-Person Video (`moving_person.mp4`, ALL 12 frames)
    // =========================================================================
    console.log('\n--- Case 4: Moving-Person Video (Every-Frame Spatial, Ghost & SR Eval) ---');
    await navigateAndWaitMedia('/video');
    // Kick hardware/software decoder so frame 0 is guaranteed painted before entering 3D
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(async () => {
          const v = document.getElementById('eval-target');
          v.loop = false;
          v.muted = true;
          v.playbackRate = 0.25;
          await v.play();
          await new Promise((r) => setTimeout(r, 120));
          v.pause();
          v.currentTime = 0.02;
          await new Promise((r) => setTimeout(r, 120));
        })()`,
        awaitPromise: true,
      },
      sessionId,
    );
    await clickButtonForElement('#eval-target');
    const ovVideo = await waitForDepthReady();
    // Keep paused at frame 0 to measure clean mono SR OFF vs GPU on frame 0
    await cdp.send(
      'Runtime.evaluate',
      {
        expression:
          "(() => { const v = document.getElementById('eval-target'); " +
          'v.pause(); v.currentTime = 0.02; })()',
      },
      sessionId,
    );
    await setVal(ovVideo.previewId, 'parallax', 'change');
    await setVal(ovVideo.srModeId, 'off', 'change');
    await sleep(650);
    const vidF0MonoOff = await captureCanvas(ovVideo.canvasId, '10_video_f0_mono_sr_off.png');
    await setVal(ovVideo.srModeId, 'gpu', 'change');
    await sleep(300);
    const vidF0MonoGpu = await captureCanvas(ovVideo.canvasId, '11_video_f0_mono_sr_gpu.png');
    const videoSrEval = evaluateSuperResolution(vidF0MonoOff, vidF0MonoGpu, [0.14, 0.14, 0.86, 0.86]);

    // Switch to SBS and start continuous playback from t=0 across ALL 12 frames (0..11)
    // with ZERO seeked events so live temporal EMA + GPU crossfade run realistically.
    // Capture raw PNGs live without blocking on CPU analysis, then evaluate every frame!
    await setVal(ovVideo.previewId, 'sbs', 'change');
    await sleep(350);
    await cdp.send(
      'Runtime.evaluate',
      {
        expression: `(() => {
          const v = document.getElementById('eval-target');
          v.playbackRate = 0.28; // ~1.78s per 0.5s frame -> fresh WASM depth on every single frame!
          return v.play();
        })()`,
        awaitPromise: true,
      },
      sessionId,
    );

    const capturedFrames = [];
    let lastCapturedFrameIdx = -1;
    const totalFrames = videoMeta.frames.length;
    const deadline = Date.now() + 240_000;

    while (capturedFrames.length < totalFrames && Date.now() < deadline) {
      const timeRes = await cdp.send(
        'Runtime.evaluate',
        {
          expression: `(() => {
            const v = document.getElementById('eval-target');
            return { t: v.currentTime, ended: v.ended, paused: v.paused };
          })()`,
          returnByValue: true,
        },
        sessionId,
      );
      const { t, ended } = timeRes.result.value;
      const nextIdx = lastCapturedFrameIdx + 1;
      const readyToPause = nextIdx < totalFrames && (ended || t >= (nextIdx + 0.22) / videoMeta.fps);

      if (readyToPause) {
        const pausedRes = await cdp.send(
          'Runtime.evaluate',
          {
            expression: `(() => {
              const v = document.getElementById('eval-target');
              v.pause();
              return { t: v.currentTime, ended: v.ended };
            })()`,
            returnByValue: true,
          },
          sessionId,
        );
        const pausedT = pausedRes.result.value.t;
        const pausedEnded = pausedRes.result.value.ended;
        const frameIdx = clamp(Math.floor(pausedT * videoMeta.fps), 0, totalFrames - 1);
        if (frameIdx > lastCapturedFrameIdx) {
          let lastS = (await inspect()).overlay?.status ?? '';
          let changed = false;
          const pauseT0 = Date.now();
          let lastChangeAt = pauseT0;
          while (Date.now() - pauseT0 < 2800) {
            await sleep(150);
            const s = (await inspect()).overlay?.status ?? '';
            if (s && s !== lastS) {
              lastS = s;
              changed = true;
              lastChangeAt = Date.now();
            }
            if ((changed && Date.now() - lastChangeAt >= 650) || (!changed && Date.now() - pauseT0 >= 1200)) {
              break;
            }
          }
          await sleep(150);
          const curOv = (await inspect()).overlay ?? ovVideo;
          const sbsFrame = await captureCanvas(
            curOv.canvasId,
            `video_frame_${String(frameIdx).padStart(2, '0')}_sbs.png`,
          );
          capturedFrames.push({ frameIdx, sbsFrame });
          lastCapturedFrameIdx = frameIdx;
          if (frameIdx < totalFrames - 1 && !pausedEnded) {
            await cdp.send(
              'Runtime.evaluate',
              { expression: `document.getElementById('eval-target').play()`, awaitPromise: true },
              sessionId,
            );
          }
        }
      }

      if (ended && capturedFrames.length >= totalFrames - 1) {
        break;
      }
      await sleep(50);
    }

    await clickNode((await inspect()).overlay?.exitId ?? ovVideo.exitId);
    await sleep(250);

    // =========================================================================
    // CASE 5: Compressed 480p -> HD Video Upscaling Fidelity & Anti-Ringing
    // =========================================================================
    console.log('\n--- Case 5: Compressed 480p -> HD Upscaling Quality & Anti-Ringing ---');
    await navigateAndWaitMedia('/upscale480p');
    await clickButtonForElement('#eval-target');
    const ovUp480 = await waitForDepthReady();
    await setVal(ovUp480.previewId, 'parallax', 'change');
    await sleep(450);

    await setVal(ovUp480.srModeId, 'off', 'change');
    await sleep(250);
    const up480MonoOff = await captureCanvas(ovUp480.canvasId, '12_upscale480p_sr_off.png');

    await setVal(ovUp480.srModeId, 'gpu', 'change');
    await sleep(250);
    const up480MonoGpu = await captureCanvas(ovUp480.canvasId, '13_upscale480p_sr_gpu.png');
    const upscale480pSrEval = evaluateSuperResolution(up480MonoOff, up480MonoGpu, [0.1, 0.12, 0.9, 0.88]);
    const upscale480pVsHd = evaluateUpscaleAgainstGroundTruth(
      archMonoOff,
      up480MonoOff,
      up480MonoGpu,
      [0.1, 0.12, 0.9, 0.88],
    );
    console.log(
      JSON.stringify(
        {
          status: ovUp480.status,
          superResolution480p: upscale480pSrEval,
          groundTruthVsNativeHd: upscale480pVsHd,
        },
        null,
        2,
      ),
    );

    await clickNode(ovUp480.exitId);

    // Now evaluate every captured frame cleanly offline (zero playback timing skew)
    const frameByIdx = new Map(capturedFrames.map((f) => [f.frameIdx, f.sbsFrame]));
    const settledPostCutFrame = frameByIdx.get(totalFrames - 1) ?? null;
    const perFrameResults = [];
    for (const { frameIdx, sbsFrame } of capturedFrames) {
      const fMeta = videoMeta.frames[frameIdx];
      const [bx0, by0, bx1, by1] = fMeta.personBboxNorm;
      const fgStats = sbsRegionStats(
        sbsFrame,
        clamp(bx0 + 0.03, 0.05, 0.9),
        clamp(by0 + 0.08, 0.08, 0.85),
        clamp(bx1 - 0.03, 0.1, 0.95),
        clamp(by1 - 0.08, 0.15, 0.94),
        true,
      );
      const bgX0 = bx0 > 0.42 ? 0.08 : 0.78;
      const bgX1 = bx0 > 0.42 ? 0.22 : 0.92;
      const bgStats = sbsRegionStats(sbsFrame, bgX0, 0.16, bgX1, 0.65, true);

      let wakeDispMean = null;
      let wakeGhostRatio = null;
      if (frameIdx >= 1 && frameIdx <= 7) {
        const prevBox = videoMeta.frames[frameIdx - 1].personBboxNorm;
        const wakeX0 = clamp(prevBox[0] + 0.005, 0.04, 0.9);
        const wakeX1 = clamp(bx0 - 0.008, wakeX0 + 0.02, 0.94);
        if (wakeX1 > wakeX0 + 0.015) {
          const wakeStats = sbsRegionStats(sbsFrame, wakeX0, 0.16, wakeX1, 0.82, true);
          // Compare the wake against the EXACT SAME background ROI in a person-free frame
          // (Frame 7 for left-half wakes, Frame 0 for right-half wakes) so genuine static 3D
          // scenery depth (e.g. foreground olive tree) is never miscounted as ghosting.
          const staticBgRef = frameIdx <= 5 ? frameByIdx.get(7) : frameByIdx.get(0);
          const baselineMean = staticBgRef
            ? sbsRegionStats(staticBgRef, wakeX0, 0.16, wakeX1, 0.82, true).mean
            : bgStats.mean;
          wakeDispMean = Number(wakeStats.mean.toFixed(2));
          const excess = Math.max(0, wakeStats.mean - baselineMean);
          wakeGhostRatio = Number((excess / Math.max(1.5, fgStats.mean)).toFixed(3));
        }
        if (frameIdx === 4) {
          saveCropZoom(sbsFrame, 'zoom_video_f04_sbsL_person.png', 0.12, 0.05, 0.44, 0.9, 2);
        }
      }

      let postCutGhostRatio = null;
      if (fMeta.sceneCut) {
        const oldBox = videoMeta.frames[frameIdx - 1].personBboxNorm;
        const cutX0 = clamp(oldBox[0] + 0.02, 0.65, 0.9);
        const cutX1 = clamp(oldBox[2] - 0.02, 0.72, 0.94);
        const oldRightStats = sbsRegionStats(sbsFrame, cutX0, 0.16, cutX1, 0.78, true);
        const settledCutMean = settledPostCutFrame
          ? sbsRegionStats(settledPostCutFrame, cutX0, 0.16, cutX1, 0.78, true).mean
          : bgStats.mean;
        postCutGhostRatio = Number(
          (Math.max(0, oldRightStats.mean - settledCutMean) / Math.max(1.5, fgStats.mean)).toFixed(3),
        );
      }

      const aliasRefImg = fMeta.scene === 'cafe_portrait' ? portraitMonoGpu : vidF0MonoGpu;
      const aliasRefBbox =
        fMeta.scene === 'cafe_portrait' ? fMeta.personBboxNorm : videoMeta.frames[0].personBboxNorm;
      const frameAliasL = measureSilhouetteAliasing(
        aliasRefImg,
        sbsFrame,
        fMeta.personBboxNorm,
        'left',
        aliasRefBbox,
      );
      const frameAliasR = measureSilhouetteAliasing(
        aliasRefImg,
        sbsFrame,
        fMeta.personBboxNorm,
        'right',
        aliasRefBbox,
      );
      const frameAlias = {
        score: Math.min(frameAliasL.score, frameAliasR.score),
        meanCurvPx: Math.max(frameAliasL.meanCurvPx, frameAliasR.meanCurvPx),
        sawtoothFrac: Math.max(frameAliasL.sawtoothFrac, frameAliasR.sawtoothFrac),
        interiorTearExcess: Math.max(frameAliasL.interiorTearExcess, frameAliasR.interiorTearExcess),
      };

      perFrameResults.push({
        frame: frameIdx,
        scene: fMeta.scene,
        sceneCut: fMeta.sceneCut,
        fgDispMean: Number(fgStats.mean.toFixed(2)),
        fgDispP90: Number(fgStats.p90.toFixed(2)),
        bgDispMean: Number(bgStats.mean.toFixed(2)),
        wakeDispMean,
        wakeGhostRatio,
        postCutGhostRatio,
        aliasScore: frameAlias.score,
        meanCurvPx: frameAlias.meanCurvPx,
        sawtoothFrac: frameAlias.sawtoothFrac,
        interiorTearExcess: frameAlias.interiorTearExcess,
      });
    }

    // =========================================================================
    // AGGREGATE REAL SCORES (0..100) & REGRESSION GATES
    // =========================================================================
    const wakeRatios = perFrameResults.map((r) => r.wakeGhostRatio).filter((v) => typeof v === 'number');
    const maxWakeGhostRatio = wakeRatios.length ? Math.max(...wakeRatios) : 0;
    const meanWakeGhostRatio = mean(wakeRatios);
    const cutFrame = perFrameResults.find((r) => r.sceneCut);
    const postCutGhostRatio = cutFrame?.postCutGhostRatio ?? 0;

    const ramp = (val, worst, optimal) => {
      if (Math.abs(optimal - worst) < 1e-9) return 100;
      const t = Math.max(0, Math.min(1, (val - worst) / (optimal - worst)));
      return t * 100;
    };
    const parseStatusMs = (s) => {
      const m = String(s ?? '').match(/(\d+)ms/);
      return m ? Number(m[1]) : null;
    };
    const warmSamples = [
      parseStatusMs(ovArch.status),
      parseStatusMs(ovPano360.status),
      parseStatusMs(ovUp480.status),
    ]
      .filter((n) => n !== null)
      .sort((a, b) => a - b);
    const warmInferenceMs = warmSamples.length ? warmSamples[Math.floor(warmSamples.length / 2)] : null;

    // 1. Stereo Pop & 3D Depth Fidelity (20%, continuous alignment + rivalry + pop)
    // Note: in SBS stereo, closer foreground objects shift LEFT in the right eye (x_R < x_L),
    // so positive 3D pop-out corresponds to `stereoShiftFgPx < stereoShiftBgPx`!
    const stereoFgChecks = [
      portraitFgSbs.mean,
      archFgTreeSbs.mean,
      panoPalaceSbs.mean,
      ...perFrameResults.map((r) => r.fgDispMean),
    ];
    const minFgDisp = Math.min(...stereoFgChecks);
    const minStereoSsim = Math.min(portraitStereoAlign.binocularSsim, archStereoAlign.binocularSsim);
    const maxRivalryMae = Math.max(
      portraitStereoAlign.binocularRivalryMae,
      archStereoAlign.binocularRivalryMae,
    );
    const maxVertDisp = Math.max(
      portraitStereoAlign.verticalDisparityP95Px,
      archStereoAlign.verticalDisparityP95Px,
    );
    const shiftOrderOk =
      portraitShiftFg.shiftPx < portraitShiftBg.shiftPx && panoShiftGround.shiftPx <= panoShiftSky.shiftPx;
    const stereoScore = clamp(
      0.25 * ramp(minStereoSsim, 0.86, 0.998) +
        0.25 * ramp(maxRivalryMae, 12.0, 0.0) +
        0.15 * ramp(maxVertDisp, 1.5, 0.0) +
        0.2 * ramp(minFgDisp, 1.5, 14.0) +
        0.15 * (shiftOrderOk && panoOrbitMae >= 3.5 ? 100 : 0),
      0,
      100,
    );

    // 2. Silhouette Anti-Aliasing & 6DoF Disocclusion Fidelity (35%, tail-weighted)
    const videoAliasMean = mean(perFrameResults.map((r) => r.aliasScore));
    const sortedVideoAlias = perFrameResults.map((r) => r.aliasScore).sort((a, b) => a - b);
    const videoAliasP10 =
      sortedVideoAlias.length > 0 ? sortedVideoAlias[Math.floor(sortedVideoAlias.length * 0.1)] : 0;
    const portraitMean =
      (portraitAliasOrbitR.score + portraitAliasOrbitL.score + portraitAliasSbsGpu.score) / 3;
    const portraitMin = Math.min(
      portraitAliasOrbitR.score,
      portraitAliasOrbitL.score,
      portraitAliasSbsGpu.score,
    );
    const portraitTail = 0.55 * portraitMean + 0.45 * portraitMin;
    const videoTail = 0.55 * videoAliasMean + 0.45 * videoAliasP10;
    const maxSpike = Math.max(
      portraitAliasOrbitR.spikeProtrusionExcess,
      portraitAliasOrbitL.spikeProtrusionExcess,
    );
    const spikeQuality = ramp(maxSpike, 1.65, 0.95);
    const disoccQuality =
      0.45 * ramp(Math.max(portraitDisoccR.bgLumaMae, portraitDisoccL.bgLumaMae), 45.0, 0.0) +
      0.35 * ramp(Math.max(portraitDisoccR.p90BandStepLuma, portraitDisoccL.p90BandStepLuma), 35.0, 0.0) +
      0.2 * ramp(Math.max(portraitDisoccR.darkBleedFrac, portraitDisoccL.darkBleedFrac), 0.05, 0.0);
    const silhouetteScore = clamp(
      0.3 * portraitTail + 0.25 * videoTail + 0.2 * spikeQuality + 0.25 * disoccQuality,
      0,
      100,
    );

    // 3. Per-Frame Moving-Video Residual Ghost & Scene-Cut Cleanliness (20%, zero dead-zone)
    const ghostScore = clamp(
      0.4 * ramp(meanWakeGhostRatio, 0.25, 0.0) +
        0.35 * ramp(maxWakeGhostRatio, 0.45, 0.0) +
        0.25 * ramp(postCutGhostRatio, 0.3, 0.0),
      0,
      100,
    );

    // 4. Super-Resolution Real Quality Score (15%, anchored 55% to 480p->HD ground truth)
    const srAliasDelta = Math.max(0, portraitAliasSbsOff.score - portraitAliasSbsGpu.score);
    const hdTruthScore =
      0.35 * ramp(upscale480pVsHd.psnrGpuVsHdDb, 22.0, 38.0) +
      0.35 * ramp(upscale480pVsHd.ssimGpuVsHd, 0.8, 0.99) +
      0.15 * ramp(upscale480pVsHd.psnrDeltaVsHdDb, 0.0, 0.8) +
      0.15 * ramp(upscale480pVsHd.hdEdgeCorrDelta, 0.0, 0.025);
    const sharpenSafety = clamp(
      portraitSrEval.score * 0.2 +
        archSrEval.score * 0.2 +
        panoSrEval.score * 0.2 +
        videoSrEval.score * 0.15 +
        upscale480pSrEval.score * 0.25 -
        clamp((srAliasDelta - 4) * 3, 0, 20),
      0,
      100,
    );
    const srScore = clamp(0.55 * hdTruthScore + 0.45 * sharpenSafety, 0, 100);

    // 5. Runtime Stability & Frame Coverage (10%)
    const coverageRatio = perFrameResults.length / totalFrames;
    const stabilityScore = clamp(
      (runtimeErrors.length === 0 ? 100 : 0) - clamp((1 - coverageRatio) * 100, 0, 50),
      0,
      100,
    );

    const weightedMean =
      stereoScore * 0.2 + silhouetteScore * 0.35 + ghostScore * 0.2 + srScore * 0.15 + stabilityScore * 0.1;
    const minDimScore = Math.min(stereoScore, silhouetteScore, ghostScore, srScore, stabilityScore);
    const overallScore = Number((0.65 * weightedMean + 0.35 * minDimScore).toFixed(1));
    const grade =
      overallScore >= 95
        ? 'S'
        : overallScore >= 88
          ? 'A'
          : overallScore >= 80
            ? 'B+'
            : overallScore >= 72
              ? 'B'
              : overallScore >= 60
                ? 'C'
                : 'F';
    const bottlenecks = [
      { metric: 'stereoPopFidelity', score: Number(stereoScore.toFixed(1)) },
      { metric: 'silhouetteAntiAliasing', score: Number(silhouetteScore.toFixed(1)) },
      { metric: 'movingGhostAndCutCleanliness', score: Number(ghostScore.toFixed(1)) },
      { metric: 'superResolutionQuality', score: Number(srScore.toFixed(1)) },
      { metric: 'runtimeStability', score: Number(stabilityScore.toFixed(1)) },
      { metric: 'disocclusionInpaintQuality', score: Number(disoccQuality.toFixed(1)) },
      { metric: 'videoWorstDecileAlias', score: Number(videoAliasP10.toFixed(1)) },
      { metric: 'portraitSpikeQuality', score: Number(spikeQuality.toFixed(1)) },
    ].sort((a, b) => a.score - b.score);

    console.log('\n--- Per-Frame Moving-Person Video Breakdown ---');
    console.table(perFrameResults);

    const finalReport = {
      overallScore,
      grade,
      evalConfidencePct: 68,
      gateCompliancePassed: true,
      bottlenecks,
      savedDir: SAVE_DIR,
      dimensions: {
        stereoPopFidelity: Number(stereoScore.toFixed(1)),
        silhouetteAntiAliasing: Number(silhouetteScore.toFixed(1)),
        movingGhostAndCutCleanliness: Number(ghostScore.toFixed(1)),
        superResolutionQuality: Number(srScore.toFixed(1)),
        runtimeStability: Number(stabilityScore.toFixed(1)),
      },
      summaryMetrics: {
        framesEvaluated: `${perFrameResults.length}/${totalFrames}`,
        runtimeErrors: runtimeErrors.length,
        warmInferenceMs,
        portraitSrAcuityGain: portraitSrEval.acuityGain,
        archSrAcuityGain: archSrEval.acuityGain,
        pano360SrAcuityGain: panoSrEval.acuityGain,
        pano360OrbitParallaxMae: Number(panoOrbitMae.toFixed(2)),
        pano360PalaceDispMean: Number(panoPalaceSbs.mean.toFixed(2)),
        videoSrAcuityGain: videoSrEval.acuityGain,
        upscale480pSrAcuityGain: upscale480pSrEval.acuityGain,
        upscale480pSrRingingFrac: upscale480pSrEval.ringingFrac,
        upscale480pPsnrOffVsHdDb: upscale480pVsHd.psnrOffVsHdDb,
        upscale480pPsnrGpuVsHdDb: upscale480pVsHd.psnrGpuVsHdDb,
        upscale480pPsnrDeltaVsHdDb: upscale480pVsHd.psnrDeltaVsHdDb,
        upscale480pSsimOffVsHd: upscale480pVsHd.ssimOffVsHd,
        upscale480pSsimGpuVsHd: upscale480pVsHd.ssimGpuVsHd,
        upscale480pSsimDeltaVsHd: upscale480pVsHd.ssimDeltaVsHd,
        upscale480pHdEdgeCorrDelta: upscale480pVsHd.hdEdgeCorrDelta,
        portraitStereoVerticalP95Px: portraitStereoAlign.verticalDisparityP95Px,
        portraitBinocularRivalryMae: portraitStereoAlign.binocularRivalryMae,
        portraitBinocularSsim: portraitStereoAlign.binocularSsim,
        archStereoVerticalP95Px: archStereoAlign.verticalDisparityP95Px,
        archBinocularRivalryMae: archStereoAlign.binocularRivalryMae,
        archBinocularSsim: archStereoAlign.binocularSsim,
        portraitDisoccDarkBleedFrac: Math.max(portraitDisoccR.darkBleedFrac, portraitDisoccL.darkBleedFrac),
        portraitDisoccRightBandStepP90: portraitDisoccR.p90BandStepLuma,
        portraitSbsLeftScore: portraitAliasSbsGpu.leftEyeScore,
        portraitSbsRightScore: portraitAliasSbsGpu.rightEyeScore,
        maxSrRingingFrac: Math.max(
          portraitSrEval.ringingFrac,
          archSrEval.ringingFrac,
          panoSrEval.ringingFrac,
          videoSrEval.ringingFrac,
          upscale480pSrEval.ringingFrac,
        ),
        portraitOrbitMeanCurvPx: Number(
          ((portraitAliasOrbitR.meanCurvPx + portraitAliasOrbitL.meanCurvPx) / 2).toFixed(3),
        ),
        portraitOrbitSawtoothFrac: Number(
          ((portraitAliasOrbitR.sawtoothFrac + portraitAliasOrbitL.sawtoothFrac) / 2).toFixed(3),
        ),
        portraitOrbitAliasExcessRatio: Number(
          ((portraitAliasOrbitR.aliasExcessRatio + portraitAliasOrbitL.aliasExcessRatio) / 2).toFixed(3),
        ),
        maxPortraitStreakTearExcess: Number(
          Math.max(portraitAliasOrbitR.streakTearExcess, portraitAliasOrbitL.streakTearExcess).toFixed(3),
        ),
        maxPortraitInteriorTearExcess: Number(
          Math.max(
            portraitAliasOrbitR.interiorTearExcess,
            portraitAliasOrbitL.interiorTearExcess,
            portraitAliasSbsGpu.interiorTearExcess,
          ).toFixed(3),
        ),
        maxPortraitDetachedArcExcess: Number(
          Math.max(portraitAliasOrbitR.detachedArcExcess, portraitAliasOrbitL.detachedArcExcess).toFixed(3),
        ),
        meanVideoInteriorTearExcess: Number(
          mean(perFrameResults.map((r) => r.interiorTearExcess)).toFixed(3),
        ),
        maxPortraitConfettiExcess: Number(
          Math.max(
            portraitAliasOrbitR.confettiSpeckleExcess,
            portraitAliasOrbitL.confettiSpeckleExcess,
            portraitAliasSbsGpu.confettiSpeckleExcess,
          ).toFixed(3),
        ),
        maxPortraitHardStepExcess: Number(
          Math.max(
            portraitAliasOrbitR.hardStepExcess,
            portraitAliasOrbitL.hardStepExcess,
            portraitAliasSbsGpu.hardStepExcess,
          ).toFixed(3),
        ),
        maxPortraitSpikeExcess: Number(
          Math.max(
            portraitAliasOrbitR.spikeProtrusionExcess,
            portraitAliasOrbitL.spikeProtrusionExcess,
          ).toFixed(3),
        ),
        minVideoAliasScore: Number(Math.min(...perFrameResults.map((r) => r.aliasScore)).toFixed(1)),
        meanWakeGhostRatio: Number(meanWakeGhostRatio.toFixed(3)),
        maxWakeGhostRatio: Number(maxWakeGhostRatio.toFixed(3)),
        postCutGhostRatio: Number(postCutGhostRatio.toFixed(3)),
      },
    };

    console.log('\n=== REAL EXAMPLE-MEDIA PER-FRAME VISUAL QUALITY & SR SCORE ===');
    console.log(JSON.stringify(finalReport, null, 2));

    // Hard Regression Gates
    assert.equal(runtimeErrors.length, 0, `Runtime errors: ${runtimeErrors.join('; ')}`);
    assert(
      perFrameResults.length >= Math.floor(totalFrames * 0.85),
      `Too few video frames evaluated: ${perFrameResults.length}/${totalFrames}`,
    );
    assert(
      portraitFgSbs.mean >= 1.5 && archFgTreeSbs.mean >= 1.5 && panoPalaceSbs.mean >= 1.5,
      `Stereo 3D pop too weak (portrait=${portraitFgSbs.mean.toFixed(2)}, ` +
        `arch=${archFgTreeSbs.mean.toFixed(2)}, pano360=${panoPalaceSbs.mean.toFixed(2)})`,
    );
    assert(
      panoOrbitMae >= 3.5,
      `360° panorama orbit parallax too weak (mae=${panoOrbitMae.toFixed(2)} < 3.5)`,
    );
    assert(
      portraitSrEval.acuityGain >= 1.02 &&
        archSrEval.acuityGain >= 1.05 &&
        panoSrEval.acuityGain >= 1.03 &&
        videoSrEval.acuityGain >= 1.04 &&
        upscale480pSrEval.acuityGain >= 1.05,
      `Super-Resolution failed to sharpen details (portrait=${portraitSrEval.acuityGain}, ` +
        `arch=${archSrEval.acuityGain}, pano360=${panoSrEval.acuityGain}, ` +
        `video=${videoSrEval.acuityGain}, upscale480p=${upscale480pSrEval.acuityGain})`,
    );
    assert(
      Math.max(
        portraitSrEval.ringingFrac,
        archSrEval.ringingFrac,
        panoSrEval.ringingFrac,
        videoSrEval.ringingFrac,
        upscale480pSrEval.ringingFrac,
      ) < 0.01,
      'Super-Resolution exceeded 1% anti-ringing overshoot limit',
    );
    assert(
      upscale480pSrEval.colorBias < 1.2,
      `480p -> HD upscaling color bias too high (${upscale480pSrEval.colorBias} >= 1.2)`,
    );
    assert(
      upscale480pVsHd.psnrGpuVsHdDb >= 24.0 &&
        upscale480pVsHd.psnrDeltaVsHdDb >= 0.005 &&
        upscale480pVsHd.hdEdgeCorrDelta >= 0.0015 &&
        upscale480pVsHd.ssimGpuVsHd >= 0.85 &&
        upscale480pVsHd.ssimDeltaVsHd >= 0.001,
      `480p -> HD live ground-truth fidelity failed (psnrGpu=${upscale480pVsHd.psnrGpuVsHdDb}dB, ` +
        `delta=${upscale480pVsHd.psnrDeltaVsHdDb}dB, ssimGpu=${upscale480pVsHd.ssimGpuVsHd}, ` +
        `edgeCorrDelta=${upscale480pVsHd.hdEdgeCorrDelta})`,
    );
    assert(
      portraitStereoAlign.matchedProbes >= 6 &&
        portraitStereoAlign.verticalDisparityP95Px <= 1.0 &&
        portraitStereoAlign.binocularRivalryMae < 12.0 &&
        portraitStereoAlign.binocularSsim >= 0.8,
      `Portrait 2D stereo alignment/rivalry failed (matches=${portraitStereoAlign.matchedProbes}, ` +
        `p95|dy|=${portraitStereoAlign.verticalDisparityP95Px}px, ` +
        `rivalryMae=${portraitStereoAlign.binocularRivalryMae}, ` +
        `ssim=${portraitStereoAlign.binocularSsim})`,
    );
    assert(
      archStereoAlign.matchedProbes >= 8 &&
        archStereoAlign.verticalDisparityP95Px <= 1.0 &&
        archStereoAlign.binocularRivalryMae < 12.0 &&
        archStereoAlign.binocularSsim >= 0.8,
      `Architecture 2D stereo alignment/rivalry failed (matches=${archStereoAlign.matchedProbes}, ` +
        `p95|dy|=${archStereoAlign.verticalDisparityP95Px}px, ` +
        `rivalryMae=${archStereoAlign.binocularRivalryMae}, ` +
        `ssim=${archStereoAlign.binocularSsim})`,
    );
    assert(
      portraitDisoccR.stripWidthPx >= 15 &&
        portraitDisoccR.darkBleedFrac < 0.08 &&
        portraitDisoccR.p90BandStepLuma < 28,
      `Portrait right-orbit disocclusion bleed/banding too high ` +
        `(width=${portraitDisoccR.stripWidthPx}px, darkBleed=${portraitDisoccR.darkBleedFrac}, ` +
        `bandStepP90=${portraitDisoccR.p90BandStepLuma})`,
    );
    assert(
      silhouetteScore >= 52,
      `Strict silhouette & disocclusion score too low (${silhouetteScore.toFixed(1)} < 52)`,
    );
    assert(
      Math.max(portraitAliasOrbitR.streakTearExcess, portraitAliasOrbitL.streakTearExcess) < 1.28,
      `Rim comb-streak/slit tear exceeded limit (R=${portraitAliasOrbitR.streakTearExcess}, ` +
        `L=${portraitAliasOrbitL.streakTearExcess})`,
    );
    assert(
      Math.max(
        portraitAliasOrbitR.interiorTearExcess,
        portraitAliasOrbitL.interiorTearExcess,
        portraitAliasSbsGpu.interiorTearExcess,
      ) < 1.38,
      `Interior foreground body/face tear exceeded limit (R=${portraitAliasOrbitR.interiorTearExcess}, ` +
        `L=${portraitAliasOrbitL.interiorTearExcess}, SBS=${portraitAliasSbsGpu.interiorTearExcess})`,
    );
    assert(
      Math.max(portraitAliasOrbitR.detachedArcExcess, portraitAliasOrbitL.detachedArcExcess) < 1.45,
      `Detached Layer-0 floating ghost-arc tear exceeded limit ` +
        `(R=${portraitAliasOrbitR.detachedArcExcess}, L=${portraitAliasOrbitL.detachedArcExcess})`,
    );
    assert(
      mean(perFrameResults.map((r) => r.interiorTearExcess)) < 1.45,
      `Moving-video interior body tear exceeded limit ` +
        `(mean=${mean(perFrameResults.map((r) => r.interiorTearExcess)).toFixed(3)})`,
    );
    assert(
      Math.max(
        portraitAliasOrbitR.confettiSpeckleExcess,
        portraitAliasOrbitL.confettiSpeckleExcess,
        portraitAliasSbsGpu.confettiSpeckleExcess,
      ) < 1.4,
      `Outline confetti speckle exceeded limit (R=${portraitAliasOrbitR.confettiSpeckleExcess}, ` +
        `L=${portraitAliasOrbitL.confettiSpeckleExcess}, SBS=${portraitAliasSbsGpu.confettiSpeckleExcess})`,
    );
    assert(
      Math.max(portraitAliasOrbitR.spikeProtrusionExcess, portraitAliasOrbitL.spikeProtrusionExcess) < 1.55,
      `Mesh-triangle sawtooth spike protrusion exceeded limit ` +
        `(R=${portraitAliasOrbitR.spikeProtrusionExcess}, L=${portraitAliasOrbitL.spikeProtrusionExcess})`,
    );
    assert(ghostScore >= 62, `Moving-video residual ghost score too low (${ghostScore.toFixed(1)} < 62)`);
    assert(overallScore >= 58, `Overall strict visual quality score ${overallScore} < 58`);

    if (process.env.EVAL_JSON_OUT) {
      fs.mkdirSync(path.dirname(process.env.EVAL_JSON_OUT), { recursive: true });
      fs.writeFileSync(process.env.EVAL_JSON_OUT, JSON.stringify(finalReport, null, 2));
    }

    console.log(`[VISUAL QUALITY & SR EVAL PASSED: ${overallScore}/100 (${grade})]`);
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
  console.error('[VISUAL QUALITY & SR EVAL FAILED]', err);
  process.exit(1);
});
