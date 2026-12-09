#!/usr/bin/env node
/**
 * Generates the Chrome Web Store Small Promo Tile (exact 440x280 24-bit RGB PNG)
 * using real Linux Chrome and saves it to docs/store/promo-small-440x280.png.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const outDir = path.join(rootDir, 'docs', 'store');
const outPath = path.join(outDir, 'promo-small-440x280.png');
const iconPath = path.join(rootDir, 'public', 'icons', 'icon128.png');
const portraitPath = path.join(rootDir, 'tests', 'e2e', 'fixtures', 'portrait_person.jpg');

const TILE_W = 440;
const TILE_H = 280;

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

function toDataUrl(filePath, mime) {
  return `data:${mime};base64,${fs.readFileSync(filePath).toString('base64')}`;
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

function buildPromoHtml(iconUrl, portraitUrl) {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    * { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0; width: ${TILE_W}px; height: ${TILE_H}px; overflow: hidden;
      font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
      background:
        radial-gradient(circle at 18% 20%, rgba(129, 140, 248, 0.34) 0%, transparent 48%),
        radial-gradient(circle at 82% 76%, rgba(56, 189, 248, 0.28) 0%, transparent 50%),
        radial-gradient(circle at 52% 96%, rgba(168, 85, 247, 0.22) 0%, transparent 46%),
        linear-gradient(135deg, #0b0e1a 0%, #12172c 54%, #090c17 100%);
      color: #f8fafc;
      position: relative;
    }
    .grid-lines {
      position: absolute; inset: 0;
      background-image:
        linear-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.06) 1px, transparent 1px);
      background-size: 28px 28px;
      mask-image: radial-gradient(circle at 58% 50%, rgba(0, 0, 0, 0.9), transparent 82%);
    }
    .layout {
      position: relative; z-index: 2; width: 100%; height: 100%;
      display: flex; align-items: center; justify-content: space-between;
      padding: 24px 22px 24px 24px; gap: 14px;
    }
    .left {
      width: 204px; display: flex; flex-direction: column; align-items: flex-start;
    }
    .icon-wrap {
      width: 58px; height: 58px; border-radius: 16px; padding: 3px;
      background: linear-gradient(145deg, rgba(196, 181, 253, 0.45), rgba(56, 189, 248, 0.28));
      box-shadow: 0 10px 26px rgba(99, 102, 241, 0.38);
      margin-bottom: 14px;
    }
    .icon-wrap img {
      width: 100%; height: 100%; display: block; border-radius: 13px;
    }
    h1 {
      margin: 0; font-size: 25px; line-height: 1.08; font-weight: 800;
      letter-spacing: -0.025em;
      background: linear-gradient(180deg, #ffffff 15%, #dbeafe 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .subtitle {
      margin: 9px 0 15px 0; font-size: 13.5px; line-height: 1.35; font-weight: 500;
      color: #cbd5e1;
    }
    .badges {
      display: flex; gap: 7px; flex-wrap: nowrap;
    }
    .badge {
      font-size: 10.5px; font-weight: 700; letter-spacing: 0.02em;
      padding: 5px 9px; border-radius: 999px; white-space: nowrap;
    }
    .badge.primary {
      background: linear-gradient(135deg, #c4b5fd, #a5b4fc);
      color: #1e1b4b;
      box-shadow: 0 4px 14px rgba(165, 180, 252, 0.35);
    }
    .badge.glass {
      background: rgba(15, 23, 42, 0.72);
      border: 1px solid rgba(148, 163, 184, 0.28);
      color: #bae6fd;
    }
    .right {
      width: 186px; height: 224px; position: relative;
      perspective: 680px; display: flex; align-items: center; justify-content: center;
    }
    .layer-back {
      position: absolute; width: 158px; height: 194px; border-radius: 18px;
      transform: rotateY(-17deg) rotateX(4deg) translateZ(-26px) translateX(-14px) translateY(8px);
      background: linear-gradient(145deg, rgba(56, 189, 248, 0.34), rgba(168, 85, 247, 0.28));
      border: 1px solid rgba(125, 211, 252, 0.42);
      box-shadow: 0 18px 40px rgba(0, 0, 0, 0.52);
    }
    .card-3d {
      position: relative; width: 162px; height: 196px; border-radius: 18px; overflow: hidden;
      transform: rotateY(-17deg) rotateX(4deg) translateX(6px);
      border: 1.5px solid rgba(224, 231, 255, 0.45);
      box-shadow:
        -6px 12px 32px rgba(0, 0, 0, 0.62),
        0 0 0 1px rgba(56, 189, 248, 0.25),
        0 0 28px rgba(129, 140, 248, 0.32);
      background: #0f172a;
    }
    .card-3d img {
      width: 100%; height: 100%; object-fit: cover; object-position: center 22%;
      display: block; filter: contrast(1.04) saturate(1.06);
    }
    .card-3d::after {
      content: ''; position: absolute; inset: 0;
      background: linear-gradient(180deg, rgba(15, 23, 42, 0.02) 48%, rgba(11, 14, 26, 0.72) 100%);
    }
    .xr-pill {
      position: absolute; top: 10px; right: 10px; z-index: 3;
      display: inline-flex; align-items: center; gap: 5px;
      padding: 4px 9px; border-radius: 999px;
      background: rgba(196, 181, 253, 0.94); color: #1e1b4b;
      font-size: 10px; font-weight: 800; letter-spacing: 0.01em;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.36);
    }
    .xr-dot {
      width: 5px; height: 5px; border-radius: 50%; background: #4338ca;
    }
    .depth-tag {
      position: absolute; left: 10px; right: 10px; bottom: 10px; z-index: 3;
      display: flex; align-items: center; justify-content: space-between;
      font-size: 10px; font-weight: 700; color: #e2e8f0;
    }
    .depth-chip {
      padding: 3px 7px; border-radius: 999px;
      background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.32);
      backdrop-filter: blur(8px);
    }
  </style>
</head>
<body>
  <div class="grid-lines"></div>
  <div class="layout">
    <div class="left">
      <div class="icon-wrap"><img src="${iconUrl}" alt="Auto Spatializer icon" /></div>
      <h1>Auto<br />Spatializer</h1>
      <p class="subtitle">Instant 2D to 3D &amp; WebXR — 100% local AI depth</p>
      <div class="badges">
        <span class="badge primary">WebXR · SBS</span>
        <span class="badge glass">Private AI</span>
      </div>
    </div>
    <div class="right">
      <div class="layer-back"></div>
      <div class="card-3d">
        <img src="${portraitUrl}" alt="Spatialized 3D preview" />
        <div class="xr-pill"><span class="xr-dot"></span>3D WebXR</div>
        <div class="depth-tag">
          <span class="depth-chip">Depth 3D</span>
          <span class="depth-chip">1080p SR</span>
        </div>
      </div>
    </div>
  </div>
</body>
</html>`;
}

async function run() {
  fs.mkdirSync(outDir, { recursive: true });
  const chromeBin = findChromeBinary();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-promo-tile-'));

  const chrome = spawn(
    chromeBin,
    [
      `--user-data-dir=${userDataDir}`,
      '--remote-debugging-port=0',
      '--no-first-run',
      '--no-default-browser-check',
      `--window-size=${TILE_W},${TILE_H}`,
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
    const target = await cdp.send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await cdp.send('Target.attachToTarget', {
      targetId: target.targetId,
      flatten: true,
    });
    await cdp.send('Page.enable', {}, sessionId);
    await cdp.send(
      'Emulation.setDeviceMetricsOverride',
      { width: TILE_W, height: TILE_H, deviceScaleFactor: 1, mobile: false },
      sessionId,
    );
    const frameTree = await cdp.send('Page.getFrameTree', {}, sessionId);
    const html = buildPromoHtml(toDataUrl(iconPath, 'image/png'), toDataUrl(portraitPath, 'image/jpeg'));
    await cdp.send('Page.setDocumentContent', { frameId: frameTree.frameTree.frame.id, html }, sessionId);
    await sleep(300);
    const shot = await cdp.send('Page.captureScreenshot', { format: 'png' }, sessionId);
    fs.writeFileSync(outPath, Buffer.from(shot.data, 'base64'));
    console.log(`Saved ${path.relative(rootDir, outPath)} (${TILE_W}x${TILE_H})`);
  } finally {
    cdp.close();
    chrome.kill('SIGTERM');
    await new Promise((r) => chrome.once('exit', r));
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // Ignore temp cleanup race
    }
  }
}

run().catch((err) => {
  console.error('[PROMO TILE FAILED]', err);
  process.exit(1);
});
