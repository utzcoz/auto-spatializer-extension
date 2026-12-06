import { cpSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DIST = join(ROOT, 'dist');
const PUBLIC_DIR = join(ROOT, 'public');
const ORT_DIST_DIR = join(ROOT, 'node_modules/onnxruntime-web/dist');

rmSync(DIST, { recursive: true, force: true });
mkdirSync(DIST, { recursive: true });
cpSync(PUBLIC_DIR, DIST, { recursive: true });

// Keep ONNX model weights out of dist/ — downloaded on first use and cached
// locally in browser Cache Storage. Bundle only the ORT WebGPU/WASM runtime.
mkdirSync(join(DIST, 'ort'), { recursive: true });
for (const entry of readdirSync(ORT_DIST_DIR)) {
  if (entry.endsWith('.wasm') || (entry.startsWith('ort-wasm-') && entry.endsWith('.mjs'))) {
    cpSync(join(ORT_DIST_DIR, entry), join(DIST, 'ort', entry));
  }
}

const commonOptions = {
  bundle: true,
  sourcemap: true,
  target: ['chrome124'],
  logLevel: 'info',
};

// Content script must be a single self-contained IIFE.
await esbuild.build({
  ...commonOptions,
  entryPoints: [join(ROOT, 'src/content/index.ts')],
  outfile: join(DIST, 'content.js'),
  format: 'iife',
});

// Extension pages & MV3 module service worker use ESM.
await esbuild.build({
  ...commonOptions,
  entryPoints: {
    background: join(ROOT, 'src/background/service_worker.ts'),
    offscreen: join(ROOT, 'src/offscreen/inference.ts'),
    viewer: join(ROOT, 'src/viewer/viewer.ts'),
    popup: join(ROOT, 'src/popup/popup.ts'),
  },
  outdir: DIST,
  format: 'esm',
  splitting: false,
});

console.log('Built extension cleanly into dist/ (on-demand model download enabled)');
