import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web/wasm';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DIST = join(ROOT, 'dist');
const MODEL_PATH = join(ROOT, 'models/model_q4.onnx');
const MODEL_DATA_PATH = join(ROOT, 'models/model_q4.onnx_data');

ort.env.wasm.wasmPaths = `${pathToFileURL(join(DIST, 'ort')).href}/`;
ort.env.wasm.numThreads = 1;

const width = 140;
const height = 140;
const inputData = new Float32Array(1 * 3 * height * width);
for (let y = 0; y < height; y++) {
  for (let x = 0; x < width; x++) {
    const idx = y * width + x;
    const isBox = x > 40 && x < 100 && y > 40 && y < 100;
    const r = isBox ? 230 : 40 + (x % 60);
    const g = isBox ? 90 : 80 + (y % 80);
    const b = isBox ? 60 : 150;
    inputData[idx] = (r / 255 - 0.485) / 0.229;
    inputData[width * height + idx] = (g / 255 - 0.456) / 0.224;
    inputData[2 * width * height + idx] = (b / 255 - 0.406) / 0.225;
  }
}

const modelBytes = new Uint8Array(readFileSync(MODEL_PATH));
const externalBytes = new Uint8Array(readFileSync(MODEL_DATA_PATH));

const session = await ort.InferenceSession.create(modelBytes, {
  executionProviders: ['wasm'],
  externalData: [{ path: 'model_q4.onnx_data', data: externalBytes }],
});

const inputName = session.inputNames[0];
const outputName = session.outputNames[0];
const tensor = new ort.Tensor('float32', inputData, [1, 3, height, width]);
const results = await session.run({ [inputName]: tensor });
const output = results[outputName];

assert.ok(output, `Missing output tensor "${outputName}"`);
assert.deepEqual(output.dims, [1, height, width]);

const vals = output.data;
let min = Infinity;
let max = -Infinity;
for (let i = 0; i < vals.length; i++) {
  assert.ok(Number.isFinite(vals[i]), `Non-finite depth at index ${i}`);
  if (vals[i] < min) min = vals[i];
  if (vals[i] > max) max = vals[i];
}
assert.ok(max - min > 0.01, `Expected non-constant depth output, got [${min}, ${max}]`);
console.log(
  `[PASS] Depth Anything V2 Q4 verified (${output.dims.join('x')}, ` +
    `range=[${min.toFixed(3)}, ${max.toFixed(3)}])`,
);
