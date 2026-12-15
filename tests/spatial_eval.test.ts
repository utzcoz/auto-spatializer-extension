import { describe, expect, it } from 'vitest';
import { evaluateSpatializerObjective, formatEvaluationSummary } from '../src/shared/spatial_eval';
import {
  computeLayer1VertexDepth,
  evalOpticalFlowConsensusTs,
  OPTICAL_FLOW_CONSTANTS,
  simulateBgInpaint2Pass,
} from '../src/shared/spatial_renderer';

describe('Objective Spatializer Evaluation System', () => {
  it('passes all 12 quantitative quality & performance gates with overall score >= 95', () => {
    const report = evaluateSpatializerObjective();
    console.log(formatEvaluationSummary(report));

    expect(report.passed).toBe(true);
    expect(report.overallScore).toBeGreaterThanOrEqual(95);
    expect(report.overallHeadroomScore).toBeGreaterThanOrEqual(60);
    expect(report.overallHeadroomScore).toBeLessThan(95);
    expect(report.strictVrScore).toBeGreaterThanOrEqual(60);
    expect(report.strictVrScore).toBeLessThan(90);
    expect(report.evalConfidencePct).toBe(38);
    expect(report.bottlenecks.length).toBe(3);
    expect(report.bottlenecks[0].score).toBeLessThanOrEqual(report.bottlenecks[1].score);

    // 1. Theatrical two-layer pop-out (~1.5° fusion span, Shibata comfort VAC & 78°x54° FOV)
    const stereo = report.categories.stereoPopAndDepth;
    expect(stereo.passed).toBe(true);
    expect(stereo.metrics.defaultDistanceMeters).toBe(2.7);
    expect(stereo.metrics.nearVergenceDeg).toBeLessThanOrEqual(2.55);
    expect(stereo.metrics.focalDiopterOffset).toBeLessThanOrEqual(0.18);
    expect(stereo.metrics.totalVergenceSpanDeg).toBeGreaterThanOrEqual(1.1);
    expect(stereo.metrics.totalVergenceSpanDeg).toBeLessThanOrEqual(1.85);
    expect(stereo.metrics.midgroundZ).toBeLessThanOrEqual(stereo.metrics.screenZ + 0.02);
    expect(stereo.metrics.popAheadOfScreenMeters).toBeGreaterThanOrEqual(0.9);
    expect(stereo.metrics.popAheadOfPanelMeters).toBeGreaterThanOrEqual(0.2);
    expect(stereo.metrics.backgroundBehindScreenMeters).toBeGreaterThanOrEqual(1.4);
    expect(stereo.metrics.faceRoundnessMeters).toBeGreaterThanOrEqual(0.06);
    expect(stereo.metrics.noseReliefMeters).toBeGreaterThanOrEqual(0.012);
    expect(stereo.metrics.edgePopViolationMeters).toBeLessThanOrEqual(0.025);
    expect(stereo.metrics.stereoBorderOverhangDeg).toBeGreaterThanOrEqual(0.5);
    expect(stereo.metrics.twoLayerSmoothFaceAlpha).toBeGreaterThanOrEqual(0.99);
    expect(stereo.metrics.twoLayerCliffStretchAlpha).toBeLessThanOrEqual(0.01);
    expect(stereo.metrics.swayDisoccWidthFrac).toBeLessThanOrEqual(0.065);
    expect(stereo.metrics.inpaintReachSafetyRatio).toBeGreaterThanOrEqual(1.5);
    expect(stereo.metrics.panumFusionMarginDeg).toBeGreaterThanOrEqual(0.2);
    expect(stereo.metrics.depthNoiseAmpArcmin).toBeLessThanOrEqual(3.5);
    expect(stereo.metrics.screen16x9FovHDeg).toBeGreaterThanOrEqual(74);
    expect(stereo.metrics.screen16x9FovHDeg).toBeLessThanOrEqual(82);
    expect(stereo.metrics.screenPortraitFovVDeg).toBeLessThanOrEqual(56);
    expect(stereo.metrics.narrowHmdClampedFovHDeg).toBeLessThanOrEqual(66);
    expect(stereo.metrics.hudClearsScreen).toBe(true);

    // 2. Rigid 6DoF world-anchored parallax & high temporal stability
    const antiWave = report.categories.antiWavingAndTemporalStability;
    expect(antiWave.passed).toBe(true);
    expect(antiWave.metrics.maxHeadMorphErrorMeters).toBeLessThanOrEqual(0.0001);
    expect(antiWave.metrics.rigidHeadParallaxDeg).toBeGreaterThanOrEqual(1.5);
    expect(antiWave.metrics.staticBackgroundJitterU8).toBeLessThan(1.5);
    expect(antiWave.metrics.bgQuantilePumpDriftU8).toBeLessThanOrEqual(8.0);
    expect(antiWave.metrics.enteringSubjectFalseCuts).toBe(0);
    expect(antiWave.metrics.temporalGradientError).toBeLessThan(0.003);
    expect(antiWave.metrics.temporalAlignmentError).toBeLessThan(0.006);
    expect(antiWave.metrics.sceneCutFirstFrameConvergence).toBeGreaterThanOrEqual(0.8);
    expect(antiWave.metrics.nonStaticBoundsJumpU8).toBeLessThanOrEqual(12.0);

    // 3. Monotonic flicker-free overlapping transitions, NaN-safe RCAS & smooth-pan EMA stability
    const antiFlicker = report.categories.antiFlickerSmoothness;
    expect(antiFlicker.passed).toBe(true);
    expect(antiFlicker.metrics.maxTransitionDip).toBe(0);
    expect(antiFlicker.metrics.maxOverlapSnap).toBeLessThanOrEqual(0.01);
    expect(antiFlicker.metrics.rcasWhiteSafe).toBe(true);
    expect(antiFlicker.metrics.rcasHighlightBounded).toBe(true);
    expect(antiFlicker.metrics.smoothPanFalseResets).toBe(0);

    // 4. Zero clipped HUD buttons & zero overlaps
    const hud = report.categories.hudLegibilityAndLayout;
    expect(hud.passed).toBe(true);
    expect(hud.metrics.clippedButtons).toBe(0);
    expect(hud.metrics.overlappingPanelPairs).toBe(0);
    expect(hud.metrics.minFontPx).toBeGreaterThanOrEqual(14);

    // 5. HMD-tracked HRTF spatial audio fidelity
    const audio = report.categories.spatialAudioFidelity;
    expect(audio.passed).toBe(true);
    expect(audio.metrics.rightEarLateralizationDot).toBeGreaterThan(0.99);
    expect(audio.metrics.corsGateAccuracy).toBe(1);

    // 6. Full WebXR native resolution utilization
    const res = report.categories.xrMaxResolutionUtilization;
    expect(res.passed).toBe(true);
    expect(res.metrics.desktopNativeUtilRatio).toBe(1);
    expect(res.metrics.androidNativeUtilRatio).toBe(1);

    // 7. Sub-pixel silhouette anti-aliasing, unconditional cliff rejection & confetti suppression
    const aa = report.categories.silhouetteAntiAliasing;
    expect(aa.passed).toBe(true);
    expect(aa.metrics.smoothFaceAlpha).toBeGreaterThanOrEqual(0.99);
    expect(aa.metrics.cliffStretchAlpha).toBeLessThanOrEqual(0.02);
    expect(aa.metrics.fgOverMidgroundAlpha).toBeLessThanOrEqual(0.02);
    expect(aa.metrics.plungeStretchAlpha).toBeLessThanOrEqual(0.02);
    expect(aa.metrics.outerCliffTriangleAlpha).toBeLessThanOrEqual(0.01);
    expect(aa.metrics.moderateOverhangPreserved).toBe(true);
    expect(aa.metrics.bgHaloGhostLeakAlpha).toBeLessThanOrEqual(0.01);
    expect(aa.metrics.confettiIslandAlpha).toBeLessThanOrEqual(0.05);
    expect(aa.metrics.maxSinglePixelAlphaStep).toBeLessThanOrEqual(0.62);
    expect(aa.metrics.intermediateAaSamples).toBeGreaterThanOrEqual(2);
    expect(aa.metrics.inpaintFgBleedFrac).toBeLessThanOrEqual(0.01);
    expect(aa.metrics.inpaintBgMaeU8).toBeLessThanOrEqual(5.0);
    expect(aa.metrics.inpaintSeamU8).toBeLessThanOrEqual(4.0);
    expect(aa.metrics.inpaintOnionBandingStepU8).toBeLessThanOrEqual(4.0);
    expect(aa.metrics.nested3PlaneMidFillMaeU8).toBeLessThanOrEqual(8.0);
    expect(aa.metrics.nested3PlaneFgBleedFrac).toBeLessThanOrEqual(0.01);
    expect(aa.metrics.nested3PlaneMidCliffAlpha).toBeLessThanOrEqual(0.01);

    // 8. 480p -> 720p/1080p upscaling quality, strict anti-ringing & low-end SGSR fidelity
    const up = report.categories.videoUpscalingQuality;
    expect(up.passed).toBe(true);
    expect(up.metrics.psnr720DeltaDb).toBeGreaterThanOrEqual(1.2);
    expect(up.metrics.psnr1080DeltaDb).toBeGreaterThanOrEqual(1.2);
    expect(up.metrics.ssim1080Delta).toBeGreaterThanOrEqual(0.01);
    expect(up.metrics.diagEdgePsnrDeltaDb).toBeGreaterThanOrEqual(2.0);
    expect(up.metrics.compressedPsnr1080DeltaDb).toBeGreaterThanOrEqual(1.0);
    expect(up.metrics.flatNoiseAmplRatio).toBeLessThanOrEqual(1.08);
    expect(up.metrics.acuityGain1080).toBeGreaterThanOrEqual(1.04);
    expect(up.metrics.ringingOvershootFrac).toBeLessThanOrEqual(0.001);
    expect(up.metrics.colorBiasU8).toBeLessThanOrEqual(0.8);
    expect(up.metrics.lowEndSinglePassPsnrDeltaDb).toBeGreaterThanOrEqual(0.8);
    expect(up.metrics.lowEndSinglePassAcuityGain).toBeGreaterThanOrEqual(1.04);
    expect(up.metrics.lowEndSinglePassRingingFrac).toBeLessThanOrEqual(0.002);
    expect(up.metrics.srShaderParity).toBe(true);

    // 9. Low-end device CPU, memory & tile-GPU real-time budget
    const lowEnd = report.categories.lowEndDevicePerformance;
    expect(lowEnd.passed).toBe(true);
    expect(lowEnd.metrics.cpuSpeedupVsNaiveRef).toBeGreaterThanOrEqual(1.35);
    expect(lowEnd.metrics.zeroAllocSteadyState).toBe(true);
    expect(lowEnd.metrics.lowEndVramMb).toBeLessThanOrEqual(5.0);
    expect(lowEnd.metrics.lowEndTexFetchSavingsRatio).toBeGreaterThanOrEqual(1.8);
    expect(lowEnd.metrics.lowEndSinglePassSr).toBe(true);
    expect(lowEnd.metrics.lowEndLayer1Passes).toBe(1);
    expect(lowEnd.metrics.thermalDowngradeWorks).toBe(true);
    // 10. People-in-Video 3D volume, sculptural face relief & FOCUS: POP default
    const people = report.categories.peopleInVideo3dFidelity;
    expect(people.passed).toBe(true);
    expect(people.metrics.defaultFocusCategory).toBe('pop');
    expect(people.metrics.mediumShotTorsoPopMeters).toBeGreaterThanOrEqual(0.48);
    expect(people.metrics.mediumShotHeadPopMeters).toBeGreaterThanOrEqual(0.72);
    expect(people.metrics.personBodyToFaceVolumeMeters).toBeGreaterThanOrEqual(0.34);
    expect(people.metrics.personCheekToNoseMeters).toBeGreaterThanOrEqual(0.095);
    expect(people.metrics.personCheekToNoseMeters).toBeLessThanOrEqual(0.195);
    expect(people.metrics.personIntraBodyStereoArcmin).toBeGreaterThanOrEqual(14.0);
    expect(people.metrics.personUpperSlopeRetention).toBeGreaterThanOrEqual(0.7);
    expect(people.metrics.faceDisparityJnd).toBeGreaterThanOrEqual(4.5);
    expect(people.metrics.personCardboardRoundnessRatio).toBeGreaterThanOrEqual(0.68);
    expect(people.metrics.figureGroundSeparationArcmin).toBeGreaterThanOrEqual(18.0);
    expect(people.metrics.perceptualBoostPlanarLeak).toBeLessThanOrEqual(0.001);
    expect(people.metrics.autoTunerPreservesPopFocus).toBe(true);
    expect(people.metrics.propSkyPersonPopMeters).toBeGreaterThanOrEqual(0.65);
    expect(people.metrics.propSkySubjectUtilization).toBeGreaterThanOrEqual(0.65);
    expect(people.metrics.propPeakAheadOfPersonMeters).toBeGreaterThanOrEqual(0.12);
    expect(people.metrics.propInternalReliefMeters).toBeGreaterThanOrEqual(0.015);

    // 11. Geometric distortion & stereo projective linearity
    const geom = report.categories.geometricDistortionFidelity;
    expect(geom.passed).toBe(true);
    expect(geom.metrics.disparityNonlinearityRatio).toBeLessThanOrEqual(1.18);
    expect(geom.metrics.convergenceSlopeKinkRatio).toBeLessThanOrEqual(1.05);
    expect(geom.metrics.maxPlanarLineBendDeg).toBeLessThanOrEqual(0.08);
    expect(geom.metrics.maxMonoRadialShiftDeg).toBeLessThanOrEqual(0.05);
    expect(geom.metrics.maxMonoLineShearDeg).toBeLessThanOrEqual(0.05);
    expect(geom.metrics.maxMonoSurfaceAnisotropy).toBeLessThanOrEqual(1.03);
    expect(geom.metrics.maxDepthJitterSwimArcmin).toBeLessThanOrEqual(0.5);
    expect(geom.metrics.minBinocularJacobianStationary).toBeGreaterThanOrEqual(0.65);
    expect(geom.metrics.minBinocularJacobianHeadSway).toBeGreaterThanOrEqual(0.18);
    expect(geom.metrics.meshInvertedTriangleCount).toBe(0);
    expect(geom.metrics.meshP99ConformalDistortion).toBeLessThanOrEqual(1.45);
    expect(geom.metrics.presetMatrixMinJStat).toBeGreaterThanOrEqual(0.5);
    expect(geom.metrics.presetMatrixMinJSway).toBeGreaterThanOrEqual(0.0);
    expect(geom.metrics.presetMatrixMaxVergenceDeg).toBeLessThanOrEqual(3.0);
    expect(geom.metrics.shaderConstantParity).toBe(true);
    expect(geom.metrics.maxBorderFoldSlope).toBeLessThanOrEqual(4.2);
    expect(geom.metrics.interiorSlopeFalseLiftError).toBeLessThanOrEqual(0.002);
    expect(geom.metrics.ring1BgSupportLift).toBeGreaterThanOrEqual(0.95);
    expect(geom.metrics.normalizePlanarRmsError).toBeLessThanOrEqual(0.025);
    expect(geom.metrics.localDetailNoiseAmpRatio).toBeLessThanOrEqual(1.15);

    // 12. Wild media, JBU boundary recall & perceptual rate guards
    const wild = report.categories.productionWildMediaAndBoundaryFidelity;
    expect(wild.passed).toBe(true);
    expect(wild.metrics.jbuBoundaryF1).toBeGreaterThanOrEqual(0.85);
    expect(wild.metrics.jbuSameColorEdgeRetention).toBeGreaterThanOrEqual(0.85);
    expect(wild.metrics.jbuShaderParity).toBe(true);
    expect(wild.metrics.linearDepthSpearmanRho).toBeGreaterThanOrEqual(0.99);
    expect(wild.metrics.linearDepthDelta125).toBeGreaterThanOrEqual(0.95);
    expect(wild.metrics.maxSmoothDisparityGradient).toBeLessThanOrEqual(0.45);
    expect(wild.metrics.maxSustainedVergenceSlewDegPerSec).toBeLessThanOrEqual(3.0);
    expect(wild.metrics.letterboxDetectOk).toBe(true);
    expect(wild.metrics.pillarboxDetectOk).toBe(true);
    expect(wild.metrics.blackFadeRejectedOk).toBe(true);
    expect(wild.metrics.letterboxBorderStepMax).toBeLessThanOrEqual(0.02);
    expect(wild.metrics.blackFadeStd).toBeLessThanOrEqual(0.01);
    expect(wild.metrics.subtitleIntraBoxStd).toBeLessThanOrEqual(0.02);
    expect(wild.metrics.wakeReleaseResidual).toBeLessThanOrEqual(0.12);
    expect(wild.metrics.staticBgLockDrift).toBeLessThanOrEqual(0.015);
    expect(wild.metrics.fastMotionFalseCut).toBe(false);
    expect(wild.metrics.realCutDetected).toBe(true);
    expect(wild.metrics.noisyDepthFlickerAmplRatio).toBeLessThanOrEqual(0.85);
    expect(wild.metrics.noisyJbuBoundaryF1).toBeGreaterThanOrEqual(0.72);
    expect(wild.metrics.noisyInpaintBleedMaeU8).toBeLessThanOrEqual(18.0);
  });

  it('lifts foreground-over-midground cliff vertices without lifting smooth interior slopes', () => {
    const smoothSlope = computeLayer1VertexDepth(0.7, 0.45, 0.8);
    expect(smoothSlope.isRealFg).toBe(true);
    expect(smoothSlope.cliffLift).toBe(0);
    expect(smoothSlope.rawDepth).toBeCloseTo(0.7, 4);

    // Steep cliff (drop = 0.20 > deepDropMin) MUST lift onto the coplanar plateau to avoid slits
    const steepRimCliff = computeLayer1VertexDepth(0.66, 0.15, 0.86, 0.15);
    expect(steepRimCliff.isRealFg).toBe(false);
    expect(steepRimCliff.cliffLift).toBe(1);
    expect(steepRimCliff.rawDepth).toBeCloseTo(0.86, 4);

    // Mid-depth background vertex (0.42 over 0.05 far-wall envelope) beside a 0.80 foreground coat
    const midgroundCliff = computeLayer1VertexDepth(0.42, 0.05, 0.8);
    expect(midgroundCliff.isRealFg).toBe(false);
    expect(midgroundCliff.cliffLift).toBe(1);
    expect(midgroundCliff.rawDepth).toBeCloseTo(0.8, 4);
  });

  it('rejects outerRimHalo bokeh fringes as background inpaint donors while filling behind them', () => {
    const w = 48;
    const h = 32;
    const rgb = new Float32Array(w * h * 3);
    const guidedR = new Float32Array(w * h);
    const guidedB = new Float32Array(w * h);
    const guidedA = new Float32Array(w * h);
    const guidedG = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const inY = y >= 4 && y <= 27;
        const isFg = inY && x >= 12 && x <= 31;
        const isOuterHalo = inY && ((x >= 10 && x <= 11) || (x >= 32 && x <= 33));
        guidedR[idx] = isFg ? 0.9 : 0.15;
        guidedB[idx] = 0.15;
        guidedG[idx] = isFg && (x === 12 || x === 31) ? 0.75 : 0.0;
        guidedA[idx] = isFg ? 1.0 : isOuterHalo ? 0.96 : 0.0;
        const c = isFg || isOuterHalo ? [230, 50, 40] : [40, 150, 180];
        rgb[idx * 3] = c[0];
        rgb[idx * 3 + 1] = c[1];
        rgb[idx * 3 + 2] = c[2];
      }
    }
    const out = simulateBgInpaint2Pass(rgb, guidedR, guidedB, guidedA, w, h, guidedG);
    let bleedPx = 0;
    let maxR = 0;
    let minB = 255;
    let total = 0;
    for (let y = 8; y <= 23; y++) {
      for (let x = 15; x <= 28; x++) {
        const i = (y * w + x) * 4;
        maxR = Math.max(maxR, out[i]);
        minB = Math.min(minB, out[i + 2]);
        if (out[i] > out[i + 2]) bleedPx++;
        total++;
      }
    }
    expect(total).toBeGreaterThan(0);
    expect(bleedPx).toBe(0);
    expect(maxR).toBeLessThan(60);
    expect(minB).toBeGreaterThan(160);
  });

  it('rejects isolated single-block and chaotic optical-flow outliers while keeping coherent motion', () => {
    const maxFlowUv: [number, number] = [
      OPTICAL_FLOW_CONSTANTS.maxFlowTexels / 128,
      OPTICAL_FLOW_CONSTANTS.maxFlowTexels / 72,
    ];
    // 1. Isolated single rogue block with zero neighbor support must output zero flow.
    const isolated = evalOpticalFlowConsensusTs(
      [1.0, 0.5, 0.9],
      [
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
      ],
      maxFlowUv,
    );
    expect(Math.hypot(isolated[0], isolated[1])).toBe(0);

    // 2. Divergent opposing vectors across neighbors must collapse toward zero.
    const opposing = evalOpticalFlowConsensusTs(
      [0.95, 0.5, 0.85],
      [
        [0.15, 0.5, 0.7],
        [0.15, 0.5, 0.7],
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
      ],
      maxFlowUv,
    );
    expect(Math.hypot(opposing[0], opposing[1])).toBeLessThanOrEqual(maxFlowUv[0] * 0.05);

    // 3. Coherent moving subject across neighborhood must preserve >= 70% advection strength.
    const coherent = evalOpticalFlowConsensusTs(
      [0.9, 0.5, 0.8],
      [
        [0.9, 0.5, 0.75],
        [0.9, 0.5, 0.75],
        [0.9, 0.5, 0.75],
        [0.5, 0.5, 0],
      ],
      maxFlowUv,
    );
    expect(coherent[0]).toBeGreaterThanOrEqual(maxFlowUv[0] * 0.7);
  });
});
