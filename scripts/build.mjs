import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';
import {
  buildReleaseNotesPayload,
  collectRecentVersionReleases,
  collectTagDiff,
} from './generate-release-summary.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DIST = join(ROOT, 'dist');
const PUBLIC_DIR = join(ROOT, 'public');
const ORT_DIST_DIR = join(ROOT, 'node_modules/onnxruntime-web/dist');
const NO_SOURCEMAP =
  process.argv.includes('--no-sourcemap') ||
  process.env.BUILD_SOURCEMAP === '0' ||
  process.env.BUILD_SOURCEMAP === 'false';

// onnxruntime-web's default browser bundle (`ort.bundle.min.mjs`) uses only the
// JSEP runtime (handling both WebGPU and WASM SIMD fallback). Bundling only the
// active JSEP pair avoids ~61 MB of unused asyncify/jspi/plain WASM binaries.
const REQUIRED_ORT_FILES = ['ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm'];

rmSync(DIST, { recursive: true, force: true });
mkdirSync(DIST, { recursive: true });
cpSync(PUBLIC_DIR, DIST, { recursive: true });

// Bundle recent 5 versions' tag-diff release notes into dist/release-notes.json
// so the popup displays "What's New" automatically after extension updates.
const manifestJson = JSON.parse(readFileSync(join(DIST, 'manifest.json'), 'utf8'));
const targetTag = process.env.TAG || `v${manifestJson.version}`;
const diff = collectTagDiff('HEAD', null, ROOT);
const recentReleases = collectRecentVersionReleases({
  targetRef: 'HEAD',
  tag: targetTag,
  version: manifestJson.version,
  cwd: ROOT,
});
const releaseNotesPayload = buildReleaseNotesPayload({
  version: manifestJson.version,
  tag: targetTag,
  prevTag: diff.prevTag,
  commits: diff.commits,
  releases: recentReleases,
});
writeFileSync(join(DIST, 'release-notes.json'), `${JSON.stringify(releaseNotesPayload, null, 2)}\n`);

// Keep ONNX model weights out of dist/ — downloaded on first use and cached
// locally in browser Cache Storage. Bundle only the active ORT JSEP runtime.
mkdirSync(join(DIST, 'ort'), { recursive: true });
for (const entry of REQUIRED_ORT_FILES) {
  const srcPath = join(ORT_DIST_DIR, entry);
  if (!existsSync(srcPath)) {
    throw new Error(`Missing required onnxruntime-web runtime file: ${srcPath}`);
  }
  cpSync(srcPath, join(DIST, 'ort', entry));
}

const commonOptions = {
  bundle: true,
  sourcemap: !NO_SOURCEMAP,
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

console.log(
  `Built extension cleanly into dist/ (on-demand model download enabled, sourcemap=${!NO_SOURCEMAP})`,
);
