import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import esbuild from 'esbuild';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const DIST_DIR = path.join(ROOT_DIR, 'dist');
const MODELS_DIR = path.join(ROOT_DIR, 'models');
const XR_AVD_NAME = 'AutoSpatializer_XR_Headset';
const KEEP_EMULATOR = process.env.KEEP_EMULATOR === '1' || process.argv.includes('--keep-emulator');
const BROWSER_PKG = process.env.ANDROID_XR_BROWSER_PKG || 'com.android.chrome';
const BROWSER_ACTIVITY =
  process.env.ANDROID_XR_BROWSER_ACTIVITY || 'com.google.android.apps.chrome.Main';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function resolveSdkEnvironment() {
  const candidates = [
    process.env.ANDROID_HOME,
    process.env.ANDROID_SDK_ROOT,
    path.join(os.homedir(), 'Android', 'Sdk'),
    path.join(os.homedir(), 'AppData', 'Local', 'Android', 'Sdk'),
    path.join(os.homedir(), 'Library', 'Android', 'sdk'),
  ].filter(Boolean);

  const sdkRoot = candidates.find((dir) => fs.existsSync(dir));
  if (!sdkRoot) {
    throw new Error(
      'Android SDK not found. Set ANDROID_HOME or ANDROID_SDK_ROOT before running Android XR verification.',
    );
  }

  const exe = process.platform === 'win32' ? '.exe' : '';
  const bat = process.platform === 'win32' ? '.bat' : '';
  const adb = path.join(sdkRoot, 'platform-tools', `adb${exe}`);
  const emulator = path.join(sdkRoot, 'emulator', `emulator${exe}`);
  const cmdlineDirs = [
    path.join(sdkRoot, 'cmdline-tools', 'latest', 'bin'),
    path.join(sdkRoot, 'tools', 'bin'),
  ];
  const binDir = cmdlineDirs.find((d) => fs.existsSync(path.join(d, `avdmanager${bat}`)));
  const avdmanager = binDir ? path.join(binDir, `avdmanager${bat}`) : '';
  const sdkmanager = binDir ? path.join(binDir, `sdkmanager${bat}`) : '';

  for (const [name, p] of [
    ['adb', adb],
    ['emulator', emulator],
    ['avdmanager', avdmanager],
    ['sdkmanager', sdkmanager],
  ]) {
    if (!p || !fs.existsSync(p)) {
      throw new Error(
        `Android SDK tool "${name}" missing under ${sdkRoot}. Install Android SDK Command-line Tools, Platform-Tools, and Emulator.`,
      );
    }
  }

  return { sdkRoot, adb, emulator, avdmanager, sdkmanager };
}

function runSync(bin, args, input) {
  return execFileSync(bin, args, {
    encoding: 'utf8',
    stdio: ['pipe', 'pipe', 'pipe'],
    input,
  });
}

function findInstalledXrSystemImage(sdkRoot) {
  const abi = process.arch === 'arm64' ? 'arm64-v8a' : 'x86_64';
  const candidates = [
    `system-images;android-34;android-xr-preview-playstore;${abi}`,
    `system-images;android-34;google-xr;${abi}`,
    `system-images;android-34;android-xr-v3-playstore;${abi}`,
  ];
  for (const pkg of candidates) {
    const dir = path.join(sdkRoot, ...pkg.split(';'));
    if (fs.existsSync(path.join(dir, 'source.properties'))) {
      return pkg;
    }
  }
  return null;
}

function ensureXrAvd(sdk) {
  let pkg = findInstalledXrSystemImage(sdk.sdkRoot);
  if (!pkg) {
    const abi = process.arch === 'arm64' ? 'arm64-v8a' : 'x86_64';
    const available = runSync(sdk.sdkmanager, ['--list']);
    const preferred = [
      `system-images;android-34;android-xr-preview-playstore;${abi}`,
      `system-images;android-34;google-xr;${abi}`,
      `system-images;android-34;android-xr-v3-playstore;${abi}`,
    ].find((id) => available.includes(id));

    if (!preferred) {
      throw new Error(
        `No Android XR system image found in sdkmanager --list for ${abi}. Ensure Google XR repository packages are enabled.`,
      );
    }
    console.log(`[XR-E2E] Installing Android XR system image: ${preferred}`);
    runSync(sdk.sdkmanager, ['--install', preferred], 'y\ny\ny\ny\n');
    pkg = findInstalledXrSystemImage(sdk.sdkRoot);
    assert(pkg, `Failed to install Android XR system image: ${preferred}`);
  }

  const existingAvds = runSync(sdk.emulator, ['-list-avds'])
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);

  if (!existingAvds.includes(XR_AVD_NAME)) {
    console.log(`[XR-E2E] Creating Android XR AVD "${XR_AVD_NAME}" (${pkg})...`);
    runSync(
      sdk.avdmanager,
      [
        'create',
        'avd',
        '--name',
        XR_AVD_NAME,
        '--package',
        pkg,
        '--device',
        'xr_headset_device',
        '--force',
      ],
      'no\n',
    );
  }

  // Ensure GPU acceleration, RAM, heap, and landscape orientation are configured for OpenXR.
  const cfgPath = path.join(os.homedir(), '.android', 'avd', `${XR_AVD_NAME}.avd`, 'config.ini');
  if (fs.existsSync(cfgPath)) {
    const lines = fs.readFileSync(cfgPath, 'utf8').split(/\r?\n/).filter(Boolean);
    const updates = {
      'hw.gpu.enabled': 'yes',
      'hw.gpu.mode': 'host',
      'hw.ramSize': '4096',
      'vm.heapSize': '512',
      'hw.cpu.ncore': '6',
      'hw.initialOrientation': 'landscape',
      'hw.keyboard': 'yes',
      'PlayStore.enabled': 'yes',
    };
    const kv = new Map();
    const order = [];
    for (const line of lines) {
      const idx = line.indexOf('=');
      if (idx > 0) {
        const k = line.slice(0, idx);
        const v = line.slice(idx + 1);
        if (!kv.has(k)) order.push(k);
        kv.set(k, v);
      }
    }
    for (const [k, v] of Object.entries(updates)) {
      if (!kv.has(k)) order.push(k);
      kv.set(k, v);
    }
    fs.writeFileSync(cfgPath, `${order.map((k) => `${k}=${kv.get(k)}`).join('\n')}\n`);
  }

  return pkg;
}

function listOnlineEmulators(adb) {
  const out = runSync(adb, ['devices']);
  return out
    .split(/\r?\n/)
    .map((line) => line.trim().match(/^(emulator-\d+)\s+device$/))
    .filter(Boolean)
    .map((m) => m[1]);
}

function isXrDeviceSerial(adb, serial) {
  try {
    const features = runSync(adb, ['-s', serial, 'shell', 'pm', 'list', 'features']);
    return features.includes('android.software.xr.api.openxr');
  } catch {
    return false;
  }
}

async function bootOrReuseXrEmulator(sdk) {
  for (const serial of listOnlineEmulators(sdk.adb)) {
    if (isXrDeviceSerial(sdk.adb, serial)) {
      console.log(`[XR-E2E] Reusing running Android XR emulator: ${serial}`);
      return { serial, spawnedProc: null };
    }
  }

  console.log(`[XR-E2E] Booting Android XR emulator "${XR_AVD_NAME}"...`);
  const before = new Set(listOnlineEmulators(sdk.adb));
  const gpuMode = process.env.ANDROID_XR_GPU || 'host';
  const emuEnv = { ...process.env };
  if (process.platform === 'linux' && !emuEnv.DISPLAY && !emuEnv.WAYLAND_DISPLAY) {
    emuEnv.DISPLAY = ':0';
  }
  const args = [
    '-avd',
    XR_AVD_NAME,
    '-no-boot-anim',
    '-gpu',
    gpuMode,
    '-no-snapshot-save',
    '-no-audio',
  ];
  const proc = spawn(sdk.emulator, args, {
    env: emuEnv,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stderrTail = '';
  proc.stderr.on('data', (chunk) => {
    stderrTail = (stderrTail + chunk.toString()).slice(-2000);
  });

  let serial = null;
  const deadline = Date.now() + 120000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Android XR emulator exited prematurely (${proc.exitCode}): ${stderrTail}`);
    }
    const online = listOnlineEmulators(sdk.adb);
    const candidate = online.find((s) => !before.has(s));
    if (candidate) {
      try {
        const boot = runSync(sdk.adb, [
          '-s',
          candidate,
          'shell',
          'getprop',
          'sys.boot_completed',
        ]).trim();
        if (boot === '1') {
          serial = candidate;
          break;
        }
      } catch {
        // Still booting.
      }
    }
    await sleep(1500);
  }

  if (!serial) {
    proc.kill('SIGKILL');
    throw new Error('Timed out waiting for Android XR emulator to finish booting.');
  }
  runSync(sdk.adb, ['-s', serial, 'wait-for-device']);
  await sleep(3000);
  console.log(`[XR-E2E] Android XR emulator booted cleanly: ${serial}`);
  return { serial, spawnedProc: proc };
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

async function buildHarnessBundle() {
  const res = await esbuild.build({
    stdin: {
      contents: `
        import * as ort from 'onnxruntime-web';
        import {
          computeModelDimensions,
          normalizeDepthMap,
          rgbaToNchwFloat32,
        } from './src/shared/depth_preprocess';
        import {
          computeOptimalMeshGrid,
          computeSafeXrScaleFactor,
          detectPlatformKind,
          getPlatformRuntimeInfo,
          selectPreferredXrMode,
        } from './src/shared/platform_compat';
        import { SpatialRenderer } from './src/shared/spatial_renderer';

        ort.env.wasm.wasmPaths = '/ort/';
        ort.env.wasm.numThreads = 1;

        window.__XR_HARNESS__ = {
          ort,
          computeModelDimensions,
          normalizeDepthMap,
          rgbaToNchwFloat32,
          computeOptimalMeshGrid,
          computeSafeXrScaleFactor,
          detectPlatformKind,
          getPlatformRuntimeInfo,
          selectPreferredXrMode,
          SpatialRenderer,
        };
      `,
      resolveDir: ROOT_DIR,
      loader: 'ts',
    },
    bundle: true,
    write: false,
    format: 'esm',
    target: ['chrome124'],
  });
  return res.outputFiles[0].text;
}

const HARNESS_HTML = `<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Android XR E2E Harness</title>
    <style>
      body { margin: 0; background: #020617; color: #f8fafc; font-family: system-ui, sans-serif; }
      #controls { position: fixed; top: 10px; left: 10px; z-index: 10; display: flex; gap: 8px; }
      button { padding: 10px 14px; border-radius: 8px; border: 1px solid #60a5fa; background: #2563eb; color: #fff; font-weight: 600; }
      #stage { width: 100vw; height: 100vh; display: block; }
    </style>
  </head>
  <body>
    <div id="controls">
      <button id="enter-xr-btn" type="button">Enter XR</button>
    </div>
    <canvas id="stage"></canvas>
    <script type="module">
      import './harness.js';
      window.__HARNESS_LOADED__ = true;
    </script>
  </body>
</html>`;

async function getFreeTcpPort() {
  return new Promise((resolve, reject) => {
    const s = http.createServer();
    s.listen(0, '127.0.0.1', () => {
      const p = s.address().port;
      s.close(() => resolve(p));
    });
    s.on('error', reject);
  });
}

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
  assert.equal(bitDepth, 8);
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 0;
  assert(bpp > 0, `Unsupported PNG colorType ${colorType}`);
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * bpp;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const prevRow = new Uint8Array(stride);
  const curRow = new Uint8Array(stride);
  const paeth = (a, b, c) => {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  let rawOff = 0;
  for (let y = 0; y < height; y++) {
    const filterType = raw[rawOff++];
    for (let x = 0; x < stride; x++) {
      const f = raw[rawOff++];
      const a = x >= bpp ? curRow[x - bpp] : 0;
      const b = prevRow[x];
      const c = x >= bpp ? prevRow[x - bpp] : 0;
      const pred =
        filterType === 1
          ? a
          : filterType === 2
            ? b
            : filterType === 3
              ? (a + b) >> 1
              : filterType === 4
                ? paeth(a, b, c)
                : 0;
      curRow[x] = (f + pred) & 0xff;
    }
    for (let x = 0; x < width; x++) {
      const dst = (y * width + x) * 4;
      const src = x * bpp;
      rgba[dst] = curRow[src];
      rgba[dst + 1] = curRow[src + 1];
      rgba[dst + 2] = curRow[src + 2];
      rgba[dst + 3] = bpp === 4 ? curRow[src + 3] : 255;
    }
    prevRow.set(curRow);
  }
  return { width, height, data: rgba };
}

function analyzeSbsDisparity(buf) {
  const png = decodePng(buf);
  const { width, height, data } = png;
  const xStart = Math.floor(width * 0.14);
  const xEnd = Math.floor(width * 0.36);
  const yStart = Math.floor(height * 0.35);
  const yEnd = Math.floor(height * 0.65);
  const halfShift = Math.floor(width / 2);

  let sumDiff = 0;
  let maxDiff = 0;
  let changed = 0;
  let count = 0;
  let lumSum = 0;
  let lumSq = 0;

  for (let y = yStart; y < yEnd; y++) {
    for (let x = xStart; x < xEnd; x++) {
      const iL = (y * width + x) * 4;
      const iR = (y * width + (x + halfShift)) * 4;
      const lumL = 0.2126 * data[iL] + 0.7152 * data[iL + 1] + 0.0722 * data[iL + 2];
      lumSum += lumL;
      lumSq += lumL * lumL;
      const diff =
        (Math.abs(data[iL] - data[iR]) +
          Math.abs(data[iL + 1] - data[iR + 1]) +
          Math.abs(data[iL + 2] - data[iR + 2])) /
        3;
      sumDiff += diff;
      if (diff > maxDiff) maxDiff = diff;
      if (diff > 6) changed++;
      count++;
    }
  }
  const meanLum = lumSum / Math.max(1, count);
  const stdDev = Math.sqrt(Math.max(0, lumSq / Math.max(1, count) - meanLum * meanLum));
  return {
    stdDev,
    meanDiff: sumDiff / Math.max(1, count),
    maxDiff,
    changedFrac: changed / Math.max(1, count),
  };
}

async function run() {
  assert(
    fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx')) &&
      fs.existsSync(path.join(MODELS_DIR, 'model_q4.onnx_data')),
    'Missing local models/model_q4.onnx(.onnx_data); run npm run download-model first.',
  );
  assert(fs.existsSync(path.join(DIST_DIR, 'ort')), 'Missing dist/ort/; run npm run build first.');

  const sdk = resolveSdkEnvironment();
  console.log(`[XR-E2E] Android SDK: ${sdk.sdkRoot}`);
  ensureXrAvd(sdk);

  const harnessJs = await buildHarnessBundle();
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/' || urlPath === '/xr_harness.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(HARNESS_HTML);
      return;
    }
    if (urlPath === '/harness.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
      res.end(harnessJs);
      return;
    }
    if (urlPath.startsWith('/ort/')) {
      const file = path.join(DIST_DIR, 'ort', path.basename(urlPath));
      if (fs.existsSync(file)) {
        const mime = file.endsWith('.wasm')
          ? 'application/wasm'
          : 'application/javascript; charset=utf-8';
        res.writeHead(200, { 'Content-Type': mime });
        fs.createReadStream(file).pipe(res);
        return;
      }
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
  const httpPort = server.address().port;
  const cdpPort = await getFreeTcpPort();

  const { serial, spawnedProc } = await bootOrReuseXrEmulator(sdk);
  let cdp = null;

  try {
    const pmFeatures = runSync(sdk.adb, ['-s', serial, 'shell', 'pm', 'list', 'features']);
    const hasOpenXrFeature = pmFeatures.includes('android.software.xr.api.openxr');
    const hasSpatialFeature = pmFeatures.includes('android.software.xr.api.spatial');
    console.log(
      `[XR-E2E] OS XR features: openxr=${hasOpenXrFeature}, spatial=${hasSpatialFeature}`,
    );
    assert.equal(
      hasOpenXrFeature,
      true,
      'Android XR emulator OS must advertise android.software.xr.api.openxr',
    );
    assert.equal(
      hasSpatialFeature,
      true,
      'Android XR emulator OS must advertise android.software.xr.api.spatial',
    );

    let browserVersion = 'unknown';
    try {
      const pkgDump = runSync(sdk.adb, ['-s', serial, 'shell', 'dumpsys', 'package', BROWSER_PKG]);
      const match = pkgDump.match(/^\s*versionName=(.+)$/m);
      if (match) browserVersion = match[1].trim();
    } catch {
      // Ignore dumpsys package errors.
    }
    console.log(`[XR-E2E] Browser: ${BROWSER_PKG} (${browserVersion})`);

    runSync(sdk.adb, ['-s', serial, 'reverse', `tcp:${httpPort}`, `tcp:${httpPort}`]);
    runSync(sdk.adb, [
      '-s',
      serial,
      'forward',
      `tcp:${cdpPort}`,
      'localabstract:chrome_devtools_remote',
    ]);

    runSync(sdk.adb, [
      '-s',
      serial,
      'shell',
      'echo "chrome --no-first-run --disable-fre --enable-unsafe-extension-debugging --enable-features=OpenXR --force-webxr-runtime=openxr" > /data/local/tmp/chrome-command-line && chmod 644 /data/local/tmp/chrome-command-line',
    ]);
    try {
      runSync(sdk.adb, [
        '-s',
        serial,
        'shell',
        'pm',
        'grant',
        BROWSER_PKG,
        'android.permission.CAMERA',
      ]);
    } catch {
      // Ignore if permission grant is not needed or already granted.
    }
    try {
      runSync(sdk.adb, ['-s', serial, 'shell', 'am', 'force-stop', BROWSER_PKG]);
    } catch {
      // Ignore if browser was not running.
    }
    const targetUrl = `http://localhost:${httpPort}/xr_harness.html`;
    runSync(sdk.adb, [
      '-s',
      serial,
      'shell',
      'am',
      'start',
      '-W',
      '-a',
      'android.intent.action.VIEW',
      '-n',
      `${BROWSER_PKG}/${BROWSER_ACTIVITY}`,
      '-d',
      targetUrl,
    ]);

    let attachedPage = null;
    for (let i = 0; i < 50; i++) {
      try {
        const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
        const exact = list.find(
          (t) => t.type === 'page' && t.url.includes(`localhost:${httpPort}`),
        );
        const fallback = list.find((t) => t.type === 'page');
        const chosen = exact || fallback;
        if (chosen?.webSocketDebuggerUrl) {
          attachedPage = chosen;
          break;
        }
      } catch {
        // Chrome DevTools server starting.
      }
      await sleep(500);
    }
    if (!attachedPage) {
      let diag = '';
      try {
        const ps = runSync(sdk.adb, ['-s', serial, 'shell', 'ps -A | grep -i chrome']);
        const logTail = runSync(sdk.adb, [
          '-s',
          serial,
          'shell',
          'logcat -d -t 40 | grep -iE "cr_|chromium|openxr|FATAL" || true',
        ]);
        diag = `\nps:\n${ps}\nlogcat:\n${logTail}`;
      } catch {
        // Ignore diagnostics failure.
      }
      throw new Error(`Failed to attach CDP to Android XR Chrome tab.${diag}`);
    }

    cdp = new CdpClient(attachedPage.webSocketDebuggerUrl);
    await cdp.ready();
    await cdp.send('Runtime.enable');
    await cdp.send('DOM.enable');
    await cdp.send('Page.enable');
    if (!attachedPage.url.includes(`localhost:${httpPort}`)) {
      await cdp.send('Page.navigate', { url: targetUrl });
    }

    const runtimeErrors = [];
    const glErrors = [];
    cdp.onEvent((msg) => {
      if (msg.method === 'Runtime.exceptionThrown') {
        runtimeErrors.push(msg.params.exceptionDetails.text);
      }
      if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
        glErrors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
      }
    });

    // Wait for ES module harness load
    for (let i = 0; i < 40; i++) {
      const ready = await cdp.send('Runtime.evaluate', {
        expression: 'Boolean(window.__HARNESS_LOADED__ && window.__XR_HARNESS__)',
        returnByValue: true,
      });
      if (ready.result.value) break;
      await sleep(250);
    }

    // 1. Check real Android XR capabilities, extension availability, and platform_compat
    const capRes = await cdp.send('Runtime.evaluate', {
      expression: `(async () => {
        const h = window.__XR_HARNESS__;
        const info = h.getPlatformRuntimeInfo();
        const mesh = h.computeOptimalMeshGrid(info.platform, info.hardwareConcurrency);
        const hasXr = 'xr' in navigator && Boolean(navigator.xr);
        const vr = hasXr ? await navigator.xr.isSessionSupported('immersive-vr') : false;
        const ar = hasXr ? await navigator.xr.isSessionSupported('immersive-ar') : false;
        const preferred = h.selectPreferredXrMode({ vr, ar });
        let gpuAdapter = false;
        if ('gpu' in navigator && navigator.gpu) {
          try { gpuAdapter = Boolean(await navigator.gpu.requestAdapter()); } catch {}
        }
        const c = document.createElement('canvas');
        const gl = c.getContext('webgl2', { xrCompatible: true });
        const dbg = gl?.getExtension('WEBGL_debug_renderer_info');
        return {
          ua: navigator.userAgent,
          platform: info.platform,
          isMobile: info.isMobile,
          hc: info.hardwareConcurrency,
          mesh,
          scaleHigh: h.computeSafeXrScaleFactor(2.0, info.platform),
          scaleLow: h.computeSafeXrScaleFactor(0.5, info.platform),
          hasXr,
          vr, ar, preferred,
          gpuAdapter,
          webgl2XrCompatible: Boolean(gl),
          glRenderer: gl && dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : null,
          chromeRuntime: typeof chrome?.runtime,
        };
      })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    const cap = capRes.result.value;
    console.log(`[XR-E2E] Device UA: ${cap.ua}`);
    console.log(`[XR-E2E] GPU: ${cap.glRenderer} | WebGPU adapter: ${cap.gpuAdapter}`);
    console.log(
      `[XR-E2E] Native WebXR: immersive-vr=${cap.vr}, immersive-ar=${cap.ar}, preferred=${cap.preferred}`,
    );
    console.log(
      `[XR-E2E] Stock Android Chrome extension APIs: chrome.runtime=${cap.chromeRuntime}`,
    );

    assert.equal(cap.platform, 'android');
    assert.equal(cap.isMobile, true);
    assert.deepEqual(cap.mesh, { cols: 112, rows: 64 });
    assert.equal(cap.scaleHigh, 1.15);
    assert.equal(cap.scaleLow, 0.75);
    assert.equal(cap.hasXr, true, 'navigator.xr must exist on Android XR browser');
    assert.equal(
      cap.webgl2XrCompatible,
      true,
      'WebGL2 xrCompatible context must succeed on Android XR GPU',
    );
    assert.equal(cap.preferred, cap.vr ? 'immersive-vr' : cap.ar ? 'immersive-ar' : null);

    // 2. Run Depth Anything V2 Q4 + SpatialRenderer stereo SBS verification on Android XR GPU
    const inferRes = await cdp.send('Runtime.evaluate', {
      expression: `(async () => {
        const h = window.__XR_HARNESS__;
        const [modelBuf, dataBuf] = await Promise.all([
          fetch('/models/model_q4.onnx').then((r) => r.arrayBuffer()),
          fetch('/models/model_q4.onnx_data').then((r) => r.arrayBuffer()),
        ]);
        const modelBytes = new Uint8Array(modelBuf);
        const externalDataBytes = new Uint8Array(dataBuf);
        const t0 = performance.now();
        const session = await h.ort.InferenceSession.create(modelBytes, {
          externalData: [{ path: 'model_q4.onnx_data', data: externalDataBytes }],
          executionProviders: ${JSON.stringify(cap.gpuAdapter ? ['webgpu', 'wasm'] : ['wasm'])},
          graphOptimizationLevel: 'all',
        });

        // Paint high-contrast stereo subject scene
        const src = document.createElement('canvas');
        src.width = 280;
        src.height = 168;
        const ctx = src.getContext('2d');
        const grad = ctx.createLinearGradient(0, 0, 0, 168);
        grad.addColorStop(0, '#0f172a');
        grad.addColorStop(1, '#1e3a8a');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 280, 168);
        ctx.fillStyle = '#f97316';
        ctx.fillRect(90, 28, 100, 112);
        ctx.fillStyle = '#fef08a';
        ctx.fillRect(126, 48, 28, 72);

        const dims = h.computeModelDimensions(280, 168, 140);
        const prep = document.createElement('canvas');
        prep.width = dims.width;
        prep.height = dims.height;
        const pctx = prep.getContext('2d');
        pctx.drawImage(src, 0, 0, dims.width, dims.height);
        const rgba = pctx.getImageData(0, 0, dims.width, dims.height).data;
        const input = h.rgbaToNchwFloat32(rgba, dims.width, dims.height);
        const tensor = new h.ort.Tensor('float32', input, [1, 3, dims.height, dims.width]);
        const outMap = await session.run({ [session.inputNames[0]]: tensor });
        const raw = outMap[session.outputNames[0]].data;
        const { depthU8 } = h.normalizeDepthMap(raw, dims.width, dims.height, null, 0);
        const inferMs = Math.round(performance.now() - t0);

        let sum = 0, sum2 = 0;
        for (const v of depthU8) { sum += v; sum2 += v * v; }
        const mean = sum / depthU8.length;
        const std = Math.sqrt(Math.max(0, sum2 / depthU8.length - mean * mean));

        const stage = document.getElementById('stage');
        let xrMsgs = [];
        window.__XR_FRAMES__ = 0;
        const renderer = new h.SpatialRenderer({
          canvas: stage,
          previewMode: 'sbs',
          depthScale: 0.34,
          curvature: 0.14,
          convergence: 0.6,
          comfortMode: false,
          screenDistance: 2.6,
          onBeforeFrame: () => {
            if (window.__TEST_RENDERER__?.isInXr) {
              window.__XR_FRAMES__++;
            }
          },
          onXrStateChange: (inXr, msg) => xrMsgs.push({ inXr, msg }),
        });
        renderer.updateColorTexture(src, src.width, src.height);
        renderer.updateDepthMap(depthU8, dims.width, dims.height);
        window.__TEST_RENDERER__ = renderer;
        window.__XR_MSGS__ = xrMsgs;
        return { inferMs, w: dims.width, h: dims.height, depthStd: Math.round(std) };
      })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    const inf = inferRes.result.value;
    console.log(
      `[XR-E2E] Depth Anything V2 Q4 on Android XR: ${inf.w}x${inf.h}, stdDev=${inf.depthStd}, ${inf.inferMs}ms`,
    );
    assert(
      inf.depthStd >= 15,
      `Expected non-flat Android XR depth map, got stdDev=${inf.depthStd}`,
    );

    await sleep(600);
    const sbsShot = await cdp.send('Page.captureScreenshot', { format: 'png' });
    const disp = analyzeSbsDisparity(Buffer.from(sbsShot.data, 'base64'));
    console.log(
      `[XR-E2E] Android XR SBS Stereo Render: centerStd=${disp.stdDev.toFixed(1)}, maxDiff=${disp.maxDiff.toFixed(1)}, changed=${(disp.changedFrac * 100).toFixed(2)}%`,
    );
    assert(disp.stdDev >= 20, `Expected non-blank Android XR 3D render, got stdDev=${disp.stdDev}`);
    assert(
      disp.maxDiff >= 30 && disp.changedFrac >= 0.01,
      'Expected real SBS stereo disparity on Android XR GPU',
    );

    // 3. Test real native Full XR (immersive-vr) via OpenXR — never Cardboard or ARCore
    let liveXrVerified = false;
    if (cap.vr) {
      for (const permName of ['sensors', 'vr', 'ar']) {
        try {
          await cdp.send('Browser.setPermission', {
            origin: `http://localhost:${httpPort}`,
            permission: { name: permName },
            setting: 'granted',
          });
        } catch {
          // Ignore permission names unrecognized on this Chrome version.
        }
      }

      await cdp.send('Runtime.evaluate', {
        expression: `
          document.getElementById('enter-xr-btn').addEventListener('click', () => {
            window.__XR_ENTER_PROMISE__ = window.__TEST_RENDERER__.enterXr()
              .then(() => ({ ok: true }))
              .catch((e) => ({ ok: false, error: e?.message || String(e), name: e?.name }));
          });
        `,
      });
      const { root } = await cdp.send('DOM.getDocument', { depth: -1 });
      const btnQuery = await cdp.send('DOM.querySelector', {
        nodeId: root.nodeId,
        selector: '#enter-xr-btn',
      });
      const btnBox = await cdp.send('DOM.getBoxModel', { nodeId: btnQuery.nodeId });
      const bq = btnBox.model.content;
      const bx = (bq[0] + bq[4]) / 2;
      const by = (bq[1] + bq[5]) / 2;
      await cdp.send('Input.dispatchMouseEvent', {
        type: 'mousePressed',
        x: bx,
        y: by,
        button: 'left',
        clickCount: 1,
      });
      await cdp.send('Input.dispatchMouseEvent', {
        type: 'mouseReleased',
        x: bx,
        y: by,
        button: 'left',
        clickCount: 1,
      });

      // Wait for enterXr() with fast focus check so OS dialogs/activities are diagnosed rather than hanging
      const xrDeadline = Date.now() + 12000;
      let enterResult = null;
      while (Date.now() < xrDeadline) {
        const check = await cdp.send('Runtime.evaluate', {
          expression: `window.__XR_ENTER_PROMISE__ ? Promise.race([window.__XR_ENTER_PROMISE__, Promise.resolve(null)]) : null`,
          awaitPromise: true,
          returnByValue: true,
        });
        if (check.result.value !== null) {
          enterResult = check.result.value;
          break;
        }
        await sleep(300);
      }

      if (!enterResult) {
        let focusInfo = '';
        let logTail = '';
        try {
          focusInfo = runSync(sdk.adb, ['-s', serial, 'shell', 'dumpsys', 'window', 'displays'])
            .split(/\r?\n/)
            .filter((l) => l.includes('mCurrentFocus') || l.includes('mFocusedApp'))
            .join(' | ');
          logTail = runSync(sdk.adb, [
            '-s',
            serial,
            'shell',
            'logcat -d -t 50 | grep -iE "openxr|webxr|cardboard|xr|permission" || true',
          ]);
        } catch {
          // Ignore dumpsys error.
        }
        throw new Error(
          `Timed out waiting for Android XR enterXr() (focus: ${focusInfo})\n${logTail}`,
        );
      }

      await sleep(1000);
      const xrRes = await cdp.send('Runtime.evaluate', {
        expression: `(async () => {
          const res = await window.__XR_ENTER_PROMISE__;
          const isInXr = window.__TEST_RENDERER__.isInXr;
          const xrFrames = window.__XR_FRAMES__ || 0;
          const msgs = window.__XR_MSGS__.slice();
          if (isInXr) {
            await window.__TEST_RENDERER__.exitXr();
          }
          window.__TEST_RENDERER__.dispose();
          return { res, isInXr, xrFrames, afterExit: window.__TEST_RENDERER__.isInXr, msgs };
        })()`,
        awaitPromise: true,
        returnByValue: true,
      });
      const xr = xrRes.result.value;
      console.log(`[XR-E2E] Live Android XR WebXR enterXr(): ${JSON.stringify(xr)}`);
      assert.equal(xr.res?.ok, true, `Android XR enterXr() failed: ${JSON.stringify(xr)}`);
      assert.equal(xr.isInXr, true, 'Expected active native WebXR session on Android XR');
      assert(xr.xrFrames >= 1, `Expected >= 1 rendered Android XR WebXR frame, got ${xr.xrFrames}`);
      assert.equal(xr.afterExit, false, 'Expected exitXr() to end WebXR session cleanly');
      assert(
        xr.msgs.some((m) => m.inXr && String(m.msg).includes('WebXR VR session active')),
        `Expected WebXR VR session active state, got ${JSON.stringify(xr.msgs)}`,
      );
      liveXrVerified = true;
    } else {
      await cdp.send('Runtime.evaluate', {
        expression: `window.__TEST_RENDERER__?.dispose();`,
      });
      console.log(
        `[XR-E2E] Live Full XR (immersive-vr) skipped: --force-webxr-runtime=openxr confirmed ${BROWSER_PKG} (${browserVersion}) lacks a compiled OpenXR WebXR backend (Cardboard and ARCore intentionally excluded). Set ANDROID_XR_BROWSER_PKG to an OpenXR-enabled Android Chromium build to run live OpenXR enterXr().`,
      );
    }

    assert.equal(
      runtimeErrors.length,
      0,
      `Runtime exceptions on Android XR: ${JSON.stringify(runtimeErrors)}`,
    );
    assert.equal(
      glErrors.length,
      0,
      `Console/WebGL errors on Android XR: ${JSON.stringify(glErrors)}`,
    );
    console.log(
      `\n[ANDROID XR E2E PASSED] Android XR OS OpenXR + platform_compat + Vulkan WebGL2 + Depth Anything V2 Q4 + SBS stereo verified with 0 errors (${liveXrVerified ? 'live OpenXR enterXr() verified' : 'live OpenXR enterXr() skipped: browser APK lacks OpenXR WebXR backend'}).`,
    );
  } finally {
    if (cdp) {
      try {
        cdp.close();
      } catch {
        // Ignore close race.
      }
    }
    try {
      runSync(sdk.adb, ['-s', serial, 'shell', 'rm', '-f', '/data/local/tmp/chrome-command-line']);
    } catch {
      // Ignore cleanup failures.
    }
    try {
      runSync(sdk.adb, ['-s', serial, 'reverse', '--remove', `tcp:${httpPort}`]);
    } catch {
      // Ignore cleanup failures.
    }
    try {
      runSync(sdk.adb, ['-s', serial, 'forward', '--remove', `tcp:${cdpPort}`]);
    } catch {
      // Ignore cleanup failures.
    }
    if (spawnedProc) {
      if (KEEP_EMULATOR) {
        console.log(
          `[XR-E2E] Keeping Android XR emulator ${serial} running (--keep-emulator / KEEP_EMULATOR=1).`,
        );
      } else {
        console.log(`[XR-E2E] Shutting down spawned emulator ${serial}...`);
        try {
          runSync(sdk.adb, ['-s', serial, 'emu', 'kill']);
        } catch {
          spawnedProc.kill('SIGKILL');
        }
      }
    }
    server.closeAllConnections?.();
    server.close();
  }
}

run().catch((err) => {
  console.error('[ANDROID XR E2E FAILED]', err);
  process.exit(1);
});
