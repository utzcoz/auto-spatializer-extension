#!/usr/bin/env node
/**
 * Unified Real-VR Strict Evaluation & Confidence Scorecard.
 *
 * Aggregates all 4 independent evaluation layers:
 *   Layer 1: Analytical & adversarial noisy-depth simulation (src/shared/spatial_eval.ts)
 *   Layer 2: Live WebGL2 + ONNX synthetic pixel pipeline (tests/e2e/objective_eval.mjs)
 *   Layer 3: Live real-media visual quality & 480p->HD SR (tests/e2e/visual_quality_eval.mjs)
 *   Layer 4: Live 10-video multi-pattern & 6DoF orbit suite (tests/e2e/video_patterns_eval.mjs)
 *
 * Usage:
 *   node scripts/vr_eval_scorecard.mjs
 *   node scripts/vr_eval_scorecard.mjs --fast
 *   node scripts/vr_eval_scorecard.mjs --from-dir=/tmp/vr-eval
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

function argVal(prefix) {
  const hit = process.argv.find((a) => a.startsWith(prefix));
  return hit ? hit.slice(prefix.length) : null;
}

const FAST_MODE = process.argv.includes('--fast');
const FROM_DIR = argVal('--from-dir=');
const USER_OUT_DIR = argVal('--out-dir=');
const outDir = FROM_DIR
  ? path.resolve(FROM_DIR)
  : USER_OUT_DIR
    ? path.resolve(USER_OUT_DIR)
    : fs.mkdtempSync(path.join(os.tmpdir(), 'as-vr-scorecard-'));

function classifyStrictGrade(score) {
  if (score >= 95) return 'S';
  if (score >= 88) return 'A';
  if (score >= 80) return 'B+';
  if (score >= 72) return 'B';
  if (score >= 60) return 'C';
  return 'F';
}

async function runLayer1(jsonPath) {
  const built = await esbuild.build({
    stdin: {
      contents: `export { evaluateSpatializerObjective } from './src/shared/spatial_eval';`,
      resolveDir: rootDir,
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
  fs.mkdirSync(path.dirname(jsonPath), { recursive: true });
  fs.writeFileSync(jsonPath, JSON.stringify(report, null, 2));
  return report;
}

function runE2eScript(scriptRel, jsonPath) {
  execFileSync('node', [path.join(rootDir, scriptRel)], {
    cwd: rootDir,
    stdio: 'inherit',
    env: { ...process.env, EVAL_JSON_OUT: jsonPath },
  });
  return JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
}

function readJsonIfExists(filePath) {
  return fs.existsSync(filePath) ? JSON.parse(fs.readFileSync(filePath, 'utf8')) : null;
}

async function main() {
  if (!FROM_DIR) fs.mkdirSync(outDir, { recursive: true });

  const l1Path = path.join(outDir, 'layer1.json');
  const l2Path = path.join(outDir, 'layer2.json');
  const l3Path = path.join(outDir, 'layer3.json');
  const l4Path = path.join(outDir, 'layer4.json');

  const layer1 = FROM_DIR ? readJsonIfExists(l1Path) : await runLayer1(l1Path);
  const layer2 = FROM_DIR ? readJsonIfExists(l2Path) : runE2eScript('tests/e2e/objective_eval.mjs', l2Path);
  const layer3 = FROM_DIR
    ? readJsonIfExists(l3Path)
    : runE2eScript('tests/e2e/visual_quality_eval.mjs', l3Path);
  const layer4 = FAST_MODE
    ? null
    : FROM_DIR
      ? readJsonIfExists(l4Path)
      : runE2eScript('tests/e2e/video_patterns_eval.mjs', l4Path);

  const activeLayers = [];
  if (layer1) {
    activeLayers.push({
      id: 'layer1_analytical',
      label: 'Layer 1 (Analytical & Noisy-Depth Sim)',
      weight: 0.15,
      confidenceWeight: 38,
      score: layer1.strictVrScore,
      passed: Boolean(layer1.passed),
    });
  }
  if (layer2) {
    activeLayers.push({
      id: 'layer2_live_pixel',
      label: 'Layer 2 (Live WebGL2 Pixel Pipeline)',
      weight: 0.15,
      confidenceWeight: 14,
      score: layer2.strictPixelScore,
      passed: Boolean(layer2.gateCompliancePassed),
    });
  }
  if (layer3) {
    activeLayers.push({
      id: 'layer3_real_media',
      label: 'Layer 3 (Real Media, 480p->HD SR & Orbit)',
      weight: 0.35,
      confidenceWeight: 18,
      score: layer3.overallScore,
      passed: Boolean(layer3.gateCompliancePassed),
    });
  }
  if (layer4) {
    activeLayers.push({
      id: 'layer4_video_patterns',
      label: 'Layer 4 (10-Video Pattern & Orbit Suite)',
      weight: 0.35,
      confidenceWeight: 18,
      score: layer4.strictAggregateScore,
      passed: Boolean(layer4.gateCompliancePassed),
    });
  }

  if (activeLayers.length === 0) {
    throw new Error(`No layer JSON files found in ${outDir}`);
  }

  const totalWeight = activeLayers.reduce((s, l) => s + l.weight, 0);
  const weightedMean = activeLayers.reduce((s, l) => s + l.score * (l.weight / totalWeight), 0);
  const minLayerScore = Math.min(...activeLayers.map((l) => l.score));
  const realVrScore = Number((0.65 * weightedMean + 0.35 * minLayerScore).toFixed(1));
  const strictGrade = classifyStrictGrade(realVrScore);
  const gateCompliancePassed = activeLayers.every((l) => l.passed);

  const l4Ci = layer4?.ci95HalfWidth ?? 0;
  const crossVar =
    activeLayers.length > 1
      ? activeLayers.reduce((s, l) => s + (l.score - weightedMean) ** 2, 0) / (activeLayers.length - 1)
      : 0;
  const crossSe = Math.sqrt(crossVar / activeLayers.length) * 1.96;
  const ci95HalfWidth = Number(Math.hypot(l4Ci * (layer4 ? 0.55 : 0), crossSe).toFixed(1));

  const rawConfPct = activeLayers.reduce((s, l) => s + l.confidenceWeight, 0);
  const evalConfidencePct = FAST_MODE || !layer4 ? Math.min(70, rawConfPct) : rawConfPct;
  const unmeasuredPhysicalHmdGaps = [
    ...(layer4 ? [] : ['Skipped 10-video temporal motion & multi-subject orbit suite (-18%)']),
    'Physical HMD optics & real accommodation-vergence comfort (-4%)',
    'On-device 72-90Hz mobile GPU thermal pacing & motion-to-photon lag (-4%)',
    'Human binocular psychophysics across diverse IPDs (-4%)',
  ];

  const allBottlenecks = [];
  for (const b of layer1?.bottlenecks ?? []) {
    allBottlenecks.push({ source: 'Layer 1', item: b.category, score: b.score, detail: 'headroom' });
  }
  for (const b of layer2?.bottlenecks ?? []) {
    allBottlenecks.push({ source: 'Layer 2', item: b.metric, score: b.score, detail: 'subscore' });
  }
  for (const b of layer3?.bottlenecks ?? []) {
    allBottlenecks.push({ source: 'Layer 3', item: b.metric, score: b.score, detail: 'dimension' });
  }
  for (const b of layer4?.bottlenecks ?? []) {
    allBottlenecks.push({ source: 'Layer 4', item: b.video, score: b.strictScore, detail: b.tightestGate });
  }
  const topBottlenecks = allBottlenecks.sort((a, b) => a.score - b.score).slice(0, 5);

  const stabilityTerms = [];
  if (layer1?.categories) {
    const gH = layer1.categories.geometricDistortionFidelity?.headroomScore;
    const sH = layer1.categories.antiWavingAndTemporalStability?.headroomScore;
    if (typeof gH === 'number' && typeof sH === 'number') {
      stabilityTerms.push({ w: 0.25, v: 0.5 * gH + 0.5 * sH });
    }
  }
  if (layer2?.subscores) {
    const lS = layer2.subscores.linearityScore;
    const aS = layer2.subscores.stereoAlignmentScore;
    if (typeof lS === 'number' && typeof aS === 'number') {
      stabilityTerms.push({ w: 0.25, v: 0.5 * lS + 0.5 * aS });
    }
  }
  if (layer3?.dimensions) {
    const ghS = layer3.dimensions.movingGhostAndCutCleanliness;
    const stS = layer3.dimensions.stereoPopFidelity;
    if (typeof ghS === 'number' && typeof stS === 'number') {
      stabilityTerms.push({ w: 0.25, v: 0.5 * ghS + 0.5 * stS });
    }
  }
  if (layer4 && typeof layer4.strictAggregateScore === 'number') {
    stabilityTerms.push({ w: 0.25, v: layer4.strictAggregateScore });
  }
  const stabilityWeightSum = stabilityTerms.reduce((s, x) => s + x.w, 0);
  const stabilityAndAntiDistortionScore =
    stabilityWeightSum > 0
      ? Number(stabilityTerms.reduce((s, x) => s + x.v * (x.w / stabilityWeightSum), 0).toFixed(1))
      : 0;

  const scorecard = {
    realVrScore,
    stabilityAndAntiDistortionScore,
    ci95HalfWidth,
    strictGrade,
    gateCompliancePassed,
    evalConfidencePct,
    mode: FAST_MODE ? 'fast' : 'full',
    layers: activeLayers,
    topBottlenecks,
    unmeasuredPhysicalHmdGaps,
  };

  console.log('\n=== UNIFIED REAL-VR STRICT SCORECARD ===');
  console.log(
    `Score: ${realVrScore}/100 ± ${ci95HalfWidth} (Grade ${strictGrade}) | ` +
      `Stability & Anti-Distortion: ${stabilityAndAntiDistortionScore}/100 | ` +
      `Gate Compliance: ${gateCompliancePassed ? 'PASS' : 'FAIL'} | ` +
      `Eval Confidence: ${evalConfidencePct}%`,
  );
  console.table(
    activeLayers.map((l) => ({
      layer: l.label,
      weight: l.weight,
      score: l.score,
      passed: l.passed,
      confPct: l.confidenceWeight,
    })),
  );
  console.log('Top 5 Real-VR Bottlenecks:');
  console.table(topBottlenecks);
  console.log('Confidence Gaps (unmeasured in headless eval):');
  for (const g of unmeasuredPhysicalHmdGaps) {
    console.log(`  - ${g}`);
  }
  console.log('SCORECARD_JSON:', JSON.stringify(scorecard));

  if (!FROM_DIR && !USER_OUT_DIR) {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
  if (!gateCompliancePassed) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error('[REAL-VR SCORECARD FAILED]', err);
  process.exit(1);
});
