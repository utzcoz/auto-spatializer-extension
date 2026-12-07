import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const SR_BENCH_MODEL_DIR = path.join(ROOT, '.benchmark-models', 'sr');

export const COMMERCIAL_SR_BENCH_FILES = [
  {
    rel: 'espcn-3x/super-resolution-10.onnx',
    url: 'https://huggingface.co/onnxmodelzoo/super-resolution-10/resolve/main/super-resolution-10.onnx',
  },
  {
    rel: 'realesr-general-x4v3/realesr-general-x4v3.onnx',
    url:
      'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/' +
      'realesr-general-x4v3.onnx',
  },
  {
    rel: 'swin2sr-light-2x-fp16/model_fp16.onnx',
    url: 'https://huggingface.co/Xenova/swin2SR-lightweight-x2-64/resolve/main/onnx/model_fp16.onnx',
  },
  {
    rel: 'swin2sr-light-2x-q4/model_q4.onnx',
    url: 'https://huggingface.co/Xenova/swin2SR-lightweight-x2-64/resolve/main/onnx/model_q4.onnx',
  },
  {
    rel: 'swin2sr-realworld-4x-fp16/model_fp16.onnx',
    url:
      'https://huggingface.co/onnx-community/swin2SR-realworld-sr-x4-64-bsrgan-psnr-ONNX/' +
      'resolve/main/onnx/model_fp16.onnx',
  },
  {
    rel: 'realesrgan-x2-fp16/real_esrgan_x2_fp16.onnx',
    url: 'https://huggingface.co/wide-video/real-esrgan-v1.0.0/resolve/main/real_esrgan_x2_fp16.onnx',
  },
];

async function downloadFile({ rel, url }) {
  const dst = path.join(SR_BENCH_MODEL_DIR, rel);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  if (fs.existsSync(dst) && fs.statSync(dst).size > 1024) {
    const mb = (fs.statSync(dst).size / 1e6).toFixed(2);
    console.log(`[CACHED] ${rel} (${mb} MB)`);
    return;
  }
  const tmp = `${dst}.part`;
  console.log(`[FETCH ] ${rel} ...`);
  const res = await fetch(url, { headers: { 'User-Agent': 'auto-spatializer-sr-bench/1.0' } });
  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status} downloading ${url}`);
  }
  const stream = fs.createWriteStream(tmp);
  const reader = res.body.getReader();
  let bytes = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      stream.write(value);
      bytes += value.byteLength;
    }
    await new Promise((resolve, reject) => {
      stream.on('finish', resolve);
      stream.on('error', reject);
      stream.end();
    });
    fs.renameSync(tmp, dst);
    console.log(`[OK    ] ${rel} (${(bytes / 1e6).toFixed(2)} MB)`);
  } catch (err) {
    stream.destroy();
    if (fs.existsSync(tmp)) fs.rmSync(tmp, { force: true });
    throw err;
  }
}

async function runPool(items, concurrency, fn) {
  let idx = 0;
  const workers = Array.from({ length: concurrency }, async () => {
    while (idx < items.length) {
      const cur = items[idx++];
      await fn(cur);
    }
  });
  await Promise.all(workers);
}

async function main() {
  const filterArg = process.argv.find((a) => a.startsWith('--filter='));
  const filter = filterArg ? filterArg.slice('--filter='.length).trim() : '';
  const targets = filter
    ? COMMERCIAL_SR_BENCH_FILES.filter((f) => f.rel.includes(filter))
    : COMMERCIAL_SR_BENCH_FILES;
  fs.mkdirSync(SR_BENCH_MODEL_DIR, { recursive: true });
  console.log(
    `Downloading ${targets.length} commercial SR ONNX benchmark file(s) into .benchmark-models/sr/ ...`,
  );
  await runPool(targets, 4, downloadFile);
  console.log('SR benchmark model setup complete.');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error('[SR SETUP FAILED]', err);
    process.exit(1);
  });
}
