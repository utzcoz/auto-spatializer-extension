#!/usr/bin/env node
/**
 * Fast RSI (Recursive Self-Improvement) Performance & Quality Benchmark Harness.
 * Bundles the live TypeScript modules in-memory via esbuild and reports:
 *   1) All 9 objective evaluation gates (including Video Depth Anything TGM/TAE,
 *      SGSR single-pass mobile upscaling, and Low-End Device Performance Budget).
 *   2) High-precision CPU hot-path micro-benchmarks (median & p95 ms).
 *   3) Low-End vs High-End tile-GPU roofline (VRAM MB, tex fetches/frame, draws/eye).
 */
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

function bench(name, warmup, iters, fn) {
  for (let i = 0; i < warmup; i++) fn(i);
  const samples = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    fn(i);
    samples.push(performance.now() - t0);
  }
  samples.sort((a, b) => a - b);
  const median = samples[Math.floor(samples.length * 0.5)];
  const p95 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.95))];
  return {
    name,
    medianMs: Number(median.toFixed(3)),
    p95Ms: Number(p95.toFixed(3)),
  };
}

async function main() {
  const built = await esbuild.build({
    stdin: {
      contents: `
        export { evaluateSpatializerObjective, formatEvaluationSummary } from './src/shared/spatial_eval';
        export {
          extractRgbU8,
          preSharpenRgbaInPlace,
          rgbaToNchwFloat32,
          normalizeDepthMap,
          resizeRgbU8,
          unpackDepth16ToFloat32,
        } from './src/shared/depth_preprocess';
        export {
          computeAdaptiveRenderTier,
          estimateRenderTierRoofline,
        } from './src/shared/platform_compat';
        export {
          applyGpuFsr2PassFilter,
          applyLowEndSinglePassSgsrFilter,
        } from './src/shared/spatial_renderer';
      `,
      resolveDir: ROOT_DIR,
      loader: 'ts',
    },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
  });

  const modUrl = `data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`;
  const mod = await import(modUrl);

  const report = mod.evaluateSpatializerObjective();
  console.log(mod.formatEvaluationSummary(report));

  const makeRgba = (w, h) => {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      out[i * 4] = (i * 19) & 0xff;
      out[i * 4 + 1] = (i * 53) & 0xff;
      out[i * 4 + 2] = (i * 97) & 0xff;
      out[i * 4 + 3] = 255;
    }
    return out;
  };
  const makeDepth = (w, h) => {
    const out = new Float32Array(w * h);
    for (let i = 0; i < out.length; i++) {
      out[i] = 15 + (i % w > w * 0.3 && i % w < w * 0.7 ? 75 : 0) + Math.sin(i * 0.05) * 2.5;
    }
    return out;
  };

  const rgba252 = makeRgba(252, 140);
  const rgb252 = new Uint8Array(252 * 140 * 3);
  const nchw252 = new Float32Array(252 * 140 * 3);
  const depth252 = makeDepth(252, 140);
  const depthU8_252 = new Uint8Array(252 * 140);
  const depth16_252 = new Uint8Array(252 * 140 * 2);
  const smooth252 = new Float32Array(252 * 140);
  const unpack252 = new Float32Array(252 * 140);
  let st252 = null;

  const rgba336 = makeRgba(336, 196);
  const rgb336 = new Uint8Array(336 * 196 * 3);
  const depth336 = makeDepth(336, 196);
  const depthU8_336 = new Uint8Array(336 * 196);
  const depth16_336 = new Uint8Array(336 * 196 * 2);
  const smooth336 = new Float32Array(336 * 196);
  let st336 = null;
  const resizedRgb = new Uint8Array(252 * 140 * 3);

  const rgb154 = new Uint8Array(154 * 84 * 3);
  const depth154 = makeDepth(154, 84);
  const depthU8_154 = new Uint8Array(154 * 84);
  const depth16_154 = new Uint8Array(154 * 84 * 2);
  const smooth154 = new Float32Array(154 * 84);
  let st154 = null;

  const rgb182 = new Uint8Array(182 * 98 * 3);
  const depth182 = makeDepth(182, 98);
  const depthU8_182 = new Uint8Array(182 * 98);
  const depth16_182 = new Uint8Array(182 * 98 * 2);
  const smooth182 = new Float32Array(182 * 98);
  let st182 = null;

  const sr480 = new Uint8Array(85 * 48 * 3);
  for (let i = 0; i < sr480.length; i++) sr480[i] = (i * 29) & 0xff;

  const tExt = bench('extractRgbU8 (252x140)', 8, 40, () => mod.extractRgbU8(rgba252, 252, 140, rgb252));
  const tSharp = bench('preSharpenRgbaInPlace (252x140)', 8, 40, () =>
    mod.preSharpenRgbaInPlace(rgba252, 252, 140, 0.25),
  );
  const tNchw = bench('rgbaToNchwFloat32 (252x140)', 8, 40, () =>
    mod.rgbaToNchwFloat32(rgba252, 252, 140, nchw252),
  );
  const tNormLow = bench('normalizeDepthMap low (154x84)', 6, 35, () => {
    const r = mod.normalizeDepthMap(depth154, 154, 84, st154, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: rgb154,
      outDepthU8: depthU8_154,
      outDepth16: depth16_154,
      outSmoothed: smooth154,
      outRgb: rgb154,
    });
    st154 = r.nextState;
  });
  const tNormBal = bench('normalizeDepthMap balanced (182x98)', 6, 35, () => {
    const r = mod.normalizeDepthMap(depth182, 182, 98, st182, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: rgb182,
      outDepthU8: depthU8_182,
      outDepth16: depth16_182,
      outSmoothed: smooth182,
      outRgb: rgb182,
    });
    st182 = r.nextState;
  });
  const tNorm252 = bench('normalizeDepthMap full (252x140)', 6, 30, () => {
    const r = mod.normalizeDepthMap(depth252, 252, 140, st252, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: rgb252,
      outDepthU8: depthU8_252,
      outDepth16: depth16_252,
      outSmoothed: smooth252,
      outRgb: rgb252,
    });
    st252 = r.nextState;
  });
  const tNorm336 = bench('normalizeDepthMap full (336x196)', 6, 25, () => {
    mod.extractRgbU8(rgba336, 336, 196, rgb336);
    const r = mod.normalizeDepthMap(depth336, 336, 196, st336, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: rgb336,
      outDepthU8: depthU8_336,
      outDepth16: depth16_336,
      outSmoothed: smooth336,
      outRgb: rgb336,
    });
    st336 = r.nextState;
  });
  const tResize = bench('resizeRgbU8 (336x196 -> 252x140)', 6, 35, () =>
    mod.resizeRgbU8(rgb336, 336, 196, 252, 140, resizedRgb),
  );
  const tUnpack = bench('unpackDepth16ToFloat32 (252x140)', 8, 40, () =>
    mod.unpackDepth16ToFloat32(depth16_252, unpack252),
  );
  const tFsr = bench('applyGpuFsr2PassFilter (85x48 -> 192x108)', 4, 15, () =>
    mod.applyGpuFsr2PassFilter(sr480, 85, 48, 192, 108, 0.5),
  );
  const tSgsr = bench('applyLowEndSinglePassSgsrFilter (85x48 -> 192x108)', 4, 15, () =>
    mod.applyLowEndSinglePassSgsrFilter(sr480, 85, 48, 192, 108, 0.48),
  );
  const timings = [
    tExt,
    tSharp,
    tNchw,
    tNormLow,
    tNormBal,
    tNorm252,
    tNorm336,
    tResize,
    tUnpack,
    tFsr,
    tSgsr,
  ];

  console.log('\n=== CPU Hot-Path Micro-Benchmarks ===');
  console.table(timings);

  const tiers = {
    high: mod.computeAdaptiveRenderTier({ platform: 'linux', hardwareConcurrency: 12, maxTextureSize: 8192 }),
    balanced: mod.computeAdaptiveRenderTier({
      platform: 'linux',
      hardwareConcurrency: 6,
      maxTextureSize: 8192,
      avgFrameMs: 11.8,
      targetFrameMs: 11.1,
    }),
    low: mod.computeAdaptiveRenderTier({ platform: 'android', hardwareConcurrency: 4, maxTextureSize: 4096 }),
  };
  const rooflines = Object.fromEntries(
    Object.entries(tiers).map(([k, cfg]) => [k, { tier: cfg.tier, ...mod.estimateRenderTierRoofline(cfg) }]),
  );
  console.log('\n=== Tile-GPU Analytical Roofline (per 90Hz stereo frame) ===');
  console.table(rooflines);

  const highFetches = rooflines.high.estimatedTexFetchesPerFrameM;
  const summary = {
    overallScore: report.overallScore,
    grade: report.grade,
    strictVrScore: report.strictVrScore,
    strictGrade: report.strictGrade,
    evalConfidencePct: report.evalConfidencePct,
    bottlenecks: report.bottlenecks,
    passed: report.passed,
    scores: Object.fromEntries(Object.entries(report.categories).map(([k, v]) => [k, v.score])),
    cpuTotal252Ms: Number(
      (tExt.medianMs + tSharp.medianMs + tNchw.medianMs + tNorm252.medianMs + tUnpack.medianMs).toFixed(3),
    ),
    lowEndNormMs: tNormLow.medianMs,
    balancedNormMs: tNormBal.medianMs,
    balancedVramMb: rooflines.balanced.offscreenVramMb,
    balancedTexFetchesM: rooflines.balanced.estimatedTexFetchesPerFrameM,
    balancedTexFetchSavingsRatio: Number(
      (highFetches / rooflines.balanced.estimatedTexFetchesPerFrameM).toFixed(2),
    ),
    lowEndVramMb: rooflines.low.offscreenVramMb,
    lowEndTexFetchesM: rooflines.low.estimatedTexFetchesPerFrameM,
    lowEndTexFetchSavingsRatio: Number((highFetches / rooflines.low.estimatedTexFetchesPerFrameM).toFixed(2)),
  };
  console.log('\nRSI_SUMMARY:', JSON.stringify(summary));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
