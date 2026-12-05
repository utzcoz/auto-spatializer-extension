import { existsSync, mkdirSync, statSync, createWriteStream } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const MODELS_DIR = join(ROOT, 'models');
const BASE_URL =
  'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/onnx';

const FILES = [
  { name: 'model_q4.onnx', minBytes: 100 * 1024 },
  { name: 'model_q4.onnx_data', minBytes: 15 * 1024 * 1024 },
];

mkdirSync(MODELS_DIR, { recursive: true });

async function downloadFile(name, minBytes) {
  const dest = join(MODELS_DIR, name);
  if (existsSync(dest)) {
    const size = statSync(dest).size;
    if (size >= minBytes) {
      console.log(`[skip] ${name} already present (${(size / 1024 / 1024).toFixed(2)} MB)`);
      return;
    }
  }

  const url = `${BASE_URL}/${name}`;
  console.log(`[fetch] ${url}`);
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok || !res.body) {
    throw new Error(`Failed to download ${url}: HTTP ${res.status} ${res.statusText}`);
  }

  const tmp = `${dest}.tmp`;
  await pipeline(Readable.fromWeb(res.body), createWriteStream(tmp));
  const { renameSync } = await import('node:fs');
  renameSync(tmp, dest);

  const size = statSync(dest).size;
  if (size < minBytes) {
    throw new Error(`Downloaded ${name} looks truncated (${size} bytes < ${minBytes})`);
  }
  console.log(`[done] ${name} (${(size / 1024 / 1024).toFixed(2)} MB)`);
}

for (const file of FILES) {
  await downloadFile(file.name, file.minBytes);
}
