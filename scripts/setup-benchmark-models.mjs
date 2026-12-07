import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const BENCH_MODEL_DIR = path.join(ROOT, '.benchmark-models');

export const COMMERCIAL_BENCH_FILES = [
  {
    rel: 'v2-small-q4/model_q4.onnx',
    url: 'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/onnx/model_q4.onnx',
  },
  {
    rel: 'v2-small-q4/model_q4.onnx_data',
    url:
      'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/' +
      'onnx/model_q4.onnx_data',
  },
  {
    rel: 'v2-small-fp16/model_fp16.onnx',
    url:
      'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/' +
      'onnx/model_fp16.onnx',
  },
  {
    rel: 'v2-small-fp16/model_fp16.onnx_data',
    url:
      'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/' +
      'onnx/model_fp16.onnx_data',
  },
  {
    rel: 'v3-small/model.onnx',
    url: 'https://huggingface.co/onnx-community/depth-anything-v3-small/resolve/main/onnx/model.onnx',
  },
  {
    rel: 'v3-small/model.onnx_data',
    url: 'https://huggingface.co/onnx-community/depth-anything-v3-small/resolve/main/onnx/model.onnx_data',
  },
  {
    rel: 'v3-small-fp16/model_fp16.onnx',
    url: 'https://huggingface.co/en970/depth-anything-v3-small-onnx/resolve/main/onnx/model_fp16.onnx',
  },
  {
    rel: 'v3-small-q8/model_quantized.onnx',
    url: 'https://huggingface.co/en970/depth-anything-v3-small-onnx/resolve/main/onnx/model_quantized.onnx',
  },
  {
    rel: 'v3-base/model.onnx',
    url: 'https://huggingface.co/onnx-community/depth-anything-v3-base/resolve/main/onnx/model.onnx',
  },
  {
    rel: 'v3-base/model.onnx_data',
    url: 'https://huggingface.co/onnx-community/depth-anything-v3-base/resolve/main/onnx/model.onnx_data',
  },
  {
    rel: 'distill-small-fp32/model.onnx',
    url:
      'https://huggingface.co/FuryTMP/Distill-Any-Depth-Small-onnx/resolve/main/' +
      'Distill%20Any%20Depth%20Small/model.onnx',
  },
  {
    rel: 'moge2-vits/model.onnx',
    url: 'https://huggingface.co/Ruicheng/moge-2-vits-normal-onnx/resolve/main/model.onnx',
  },
];

async function downloadFile({ rel, url }) {
  const dst = path.join(BENCH_MODEL_DIR, rel);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  if (fs.existsSync(dst) && fs.statSync(dst).size > 1024) {
    const mb = (fs.statSync(dst).size / 1e6).toFixed(1);
    console.log(`[CACHED] ${rel} (${mb} MB)`);
    return;
  }
  const tmp = `${dst}.part`;
  console.log(`[FETCH ] ${rel} ...`);
  const res = await fetch(url, { headers: { 'User-Agent': 'auto-spatializer-bench/1.0' } });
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
    console.log(`[OK    ] ${rel} (${(bytes / 1e6).toFixed(1)} MB)`);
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
    ? COMMERCIAL_BENCH_FILES.filter((f) => f.rel.includes(filter))
    : COMMERCIAL_BENCH_FILES;
  fs.mkdirSync(BENCH_MODEL_DIR, { recursive: true });
  console.log(`Downloading ${targets.length} commercial ONNX benchmark file(s) into .benchmark-models/ ...`);
  await runPool(targets, 4, downloadFile);
  console.log('Benchmark model setup complete.');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error('[SETUP FAILED]', err);
    process.exit(1);
  });
}
