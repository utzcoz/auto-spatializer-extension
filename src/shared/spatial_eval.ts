import { canSafelySpatializeVideoAudio, computeXrAudioPose } from '../content/spatial_audio';
import {
  convertLinearDepthToDisparity,
  cropRgbU8,
  detectLetterboxBounds,
  extractRgbU8,
  normalizeDepthMap,
  preSharpenRgbaInPlace,
  rgbaToNchwFloat32,
  scatterActiveFloat32ToFrame,
  type TemporalDepthState,
  unpackDepth16ToFloat32,
} from './depth_preprocess';
import {
  computeAdaptiveRenderTier,
  computeSafeXrScaleFactor,
  estimateRenderTierRoofline,
} from './platform_compat';
import { tuneFromDepthHistogram } from './scene_tuner';
import {
  applyGpuEasuRcasFilter,
  applyGpuFsr2PassFilter,
  applyLowEndSinglePassSgsrFilter,
  BG_INPAINT_CONSTANTS,
  computeAdaptiveVideoTransitionMs,
  computeContinuousTransitionStart,
  computeJacobianUvDepthSlope,
  computeLayer1VertexDepth,
  computePanelCanvasSize,
  computePerceptualLocalDepthBoost,
  computeRcasLobe,
  computeRgssSilhouetteCoverage,
  computeTwoLayerStretchAlpha,
  evalFgMemberAlphaTs,
  evalOpticalFlowConsensusTs,
  evalOuterCliffAlphaTs,
  evaluateDepthTransitionEase,
  fitButtonLayout,
  isStretchedOuterCliffTriangle,
  JBU_GUIDED_CONSTANTS,
  OPTICAL_FLOW_CONSTANTS,
  SILHOUETTE_FRAG_CONSTANTS,
  SPATIAL_BG_INPAINT_FRAG_SOURCE,
  SPATIAL_COARSE_FLOW_FRAG_SOURCE,
  SPATIAL_EASU_FRAG_SOURCE,
  SPATIAL_JBU_GUIDED_FRAG_SOURCE,
  SPATIAL_SCREEN_FRAG_SOURCE,
  SPATIAL_SCREEN_VERT_SOURCE,
  SR_UPSCALER_CONSTANTS,
  shouldAcceptCliffNeighbor,
  simulateBgInpaint2Pass,
  simulateJbuGuidedDepth,
  VIDEO_TRANSITION_CONFIG,
} from './spatial_renderer';
import { DEFAULT_SETTINGS } from './storage';
import {
  applyVrComfortBounds,
  buildXrControlPanels,
  classifyFocusCategory,
  computeComfortableScreenSize,
  computeXrEffectiveDepthScale,
  DEPTH_PRESET_ORDER,
  extractXrBinocularFovTangents,
  getDepthPresetConfig,
  projectSpatialVertex,
  SPATIAL_PROJECTION_CONSTANTS,
} from './vr_comfort';

export interface EvalCategoryResult<TMetrics extends Record<string, number | boolean | string>> {
  name: string;
  score: number;
  headroomScore: number;
  passed: boolean;
  metrics: TMetrics;
  issues: string[];
}

export type StrictVrGrade = 'S' | 'A' | 'B+' | 'B' | 'C' | 'F';

export interface SpatializerEvaluationReport {
  overallScore: number;
  overallHeadroomScore: number;
  strictVrScore: number;
  strictGrade: StrictVrGrade;
  evalConfidencePct: number;
  confidenceGaps: string[];
  bottlenecks: Array<{ category: string; score: number }>;
  grade: 'A+' | 'A' | 'B' | 'C' | 'F';
  passed: boolean;
  categories: {
    stereoPopAndDepth: EvalCategoryResult<{
      defaultDistanceMeters: number;
      screenZ: number;
      panelZ: number;
      foregroundZ: number;
      midgroundZ: number;
      backgroundZ: number;
      popAheadOfScreenMeters: number;
      popAheadOfPanelMeters: number;
      backgroundBehindScreenMeters: number;
      faceRoundnessMeters: number;
      noseReliefMeters: number;
      edgePopViolationMeters: number;
      stereoBorderOverhangDeg: number;
      nearVergenceDeg: number;
      focalDiopterOffset: number;
      totalDepthSpanMeters: number;
      totalVergenceSpanDeg: number;
      comfortDisparityRatio: number;
      screen16x9FovHDeg: number;
      screen16x9FovVDeg: number;
      screenPortraitFovVDeg: number;
      narrowHmdClampedFovHDeg: number;
      hudClearsScreen: boolean;
      twoLayerSmoothFaceAlpha: number;
      twoLayerCliffStretchAlpha: number;
      swayDisoccWidthFrac: number;
      inpaintReachSafetyRatio: number;
      panumFusionMarginDeg: number;
      depthNoiseAmpArcmin: number;
    }>;
    antiWavingAndTemporalStability: EvalCategoryResult<{
      maxHeadMorphErrorMeters: number;
      rigidHeadParallaxDeg: number;
      staticBackgroundJitterU8: number;
      bgQuantilePumpDriftU8: number;
      enteringSubjectFalseCuts: number;
      temporalGradientError: number;
      temporalAlignmentError: number;
      silhouetteEdgeRetention: number;
      sceneCutFirstFrameConvergence: number;
      nonStaticBoundsJumpU8: number;
    }>;
    antiFlickerSmoothness: EvalCategoryResult<{
      maxTransitionDip: number;
      maxOverlapSnap: number;
      maxSingleFrameStep: number;
      monotonicTransitions: boolean;
      rcasWhiteSafe: boolean;
      rcasHighlightBounded: boolean;
      smoothPanFalseResets: number;
    }>;
    hudLegibilityAndLayout: EvalCategoryResult<{
      evaluatedVariants: number;
      clippedButtons: number;
      overlappingPanelPairs: number;
      minFontPx: number;
      maxAspectDistortion: number;
    }>;
    spatialAudioFidelity: EvalCategoryResult<{
      maxOrthonormalityError: number;
      rightEarLateralizationDot: number;
      corsGateAccuracy: number;
    }>;
    xrMaxResolutionUtilization: EvalCategoryResult<{
      desktopNativeUtilRatio: number;
      androidNativeUtilRatio: number;
      gpuCapRespected: boolean;
    }>;
    silhouetteAntiAliasing: EvalCategoryResult<{
      smoothFaceAlpha: number;
      cliffStretchAlpha: number;
      fgOverMidgroundAlpha: number;
      plungeStretchAlpha: number;
      outerCliffTriangleAlpha: number;
      moderateOverhangPreserved: boolean;
      bgHaloGhostLeakAlpha: number;
      confettiIslandAlpha: number;
      maxSinglePixelAlphaStep: number;
      intermediateAaSamples: number;
      inpaintFgBleedFrac: number;
      inpaintBgMaeU8: number;
      inpaintSeamU8: number;
      inpaintOnionBandingStepU8: number;
      nested3PlaneMidFillMaeU8: number;
      nested3PlaneFgBleedFrac: number;
      nested3PlaneMidCliffAlpha: number;
    }>;
    videoUpscalingQuality: EvalCategoryResult<{
      psnr720DeltaDb: number;
      psnr1080DeltaDb: number;
      ssim1080Delta: number;
      diagEdgePsnrDeltaDb: number;
      compressedPsnr1080DeltaDb: number;
      flatNoiseAmplRatio: number;
      acuityGain1080: number;
      mtfGain1080: number;
      effectivePpdRatio: number;
      temporalShimmerRatio: number;
      ringingOvershootFrac: number;
      colorBiasU8: number;
      lowEndSinglePassPsnrDeltaDb: number;
      lowEndSinglePassAcuityGain: number;
      lowEndSinglePassRingingFrac: number;
      srShaderParity: boolean;
    }>;
    lowEndDevicePerformance: EvalCategoryResult<{
      cpuPipelineMs252: number;
      cpuSpeedupVsNaiveRef: number;
      zeroAllocSteadyState: boolean;
      lowEndVramMb: number;
      lowEndTexFetchSavingsRatio: number;
      lowEndSinglePassSr: boolean;
      lowEndLayer1Passes: number;
      thermalDowngradeWorks: boolean;
    }>;
    peopleInVideo3dFidelity: EvalCategoryResult<{
      defaultFocusCategory: string;
      mediumShotTorsoPopMeters: number;
      mediumShotHeadPopMeters: number;
      personBodyToFaceVolumeMeters: number;
      personCheekToNoseMeters: number;
      personIntraBodyStereoArcmin: number;
      personUpperSlopeRetention: number;
      faceDisparityJnd: number;
      personCardboardRoundnessRatio: number;
      figureGroundSeparationArcmin: number;
      perceptualBoostPlanarLeak: number;
      autoTunerPreservesPopFocus: boolean;
      propSkyPersonPopMeters: number;
      propSkySubjectUtilization: number;
      propPeakAheadOfPersonMeters: number;
      propInternalReliefMeters: number;
    }>;
    geometricDistortionFidelity: EvalCategoryResult<{
      disparityNonlinearityRatio: number;
      convergenceSlopeKinkRatio: number;
      maxPlanarLineBendDeg: number;
      maxMonoRadialShiftDeg: number;
      maxMonoLineShearDeg: number;
      maxMonoSurfaceAnisotropy: number;
      maxDepthJitterSwimArcmin: number;
      minBinocularJacobianStationary: number;
      minBinocularJacobianHeadSway: number;
      meshInvertedTriangleCount: number;
      meshP99ConformalDistortion: number;
      presetMatrixMinJStat: number;
      presetMatrixMinJSway: number;
      presetMatrixMaxVergenceDeg: number;
      shaderConstantParity: boolean;
      maxBorderFoldSlope: number;
      interiorSlopeFalseLiftError: number;
      ring1BgSupportLift: number;
      normalizePlanarRmsError: number;
      localDetailNoiseAmpRatio: number;
    }>;
    productionWildMediaAndBoundaryFidelity: EvalCategoryResult<{
      jbuBoundaryF1: number;
      jbuSameColorEdgeRetention: number;
      jbuShaderParity: boolean;
      linearDepthSpearmanRho: number;
      linearDepthDelta125: number;
      maxSmoothDisparityGradient: number;
      maxSustainedVergenceSlewDegPerSec: number;
      letterboxDetectOk: boolean;
      pillarboxDetectOk: boolean;
      blackFadeRejectedOk: boolean;
      letterboxBorderStepMax: number;
      blackFadeStd: number;
      subtitleIntraBoxStd: number;
      wakeReleaseResidual: number;
      staticBgLockDrift: number;
      fastMotionFalseCut: boolean;
      realCutDetected: boolean;
      noisyDepthFlickerAmplRatio: number;
      noisyJbuBoundaryF1: number;
      noisyInpaintBleedMaeU8: number;
    }>;
  };
}

const HUMAN_IPD_METERS = 0.064;
const VR_OPTICAL_FOCAL_DIOPTERS = 0.5; // Standard 2.0m VR lens focal plane

function vergenceDegAtZ(zMeters: number): number {
  const dist = Math.max(0.25, -zMeters);
  return (2 * Math.atan((HUMAN_IPD_METERS * 0.5) / dist) * 180) / Math.PI;
}

function clampScore(v: number): number {
  return Math.round(Math.max(0, Math.min(100, v)) * 10) / 10;
}

export function classifyStrictVrGrade(score: number): StrictVrGrade {
  if (score >= 95) return 'S';
  if (score >= 88) return 'A';
  if (score >= 80) return 'B+';
  if (score >= 72) return 'B';
  if (score >= 60) return 'C';
  return 'F';
}

/** Smooth continuous [0..100] optical headroom score from worst -> physical optimum. */
function headroomRamp(value: number, worst: number, optimal: number): number {
  if (Math.abs(optimal - worst) < 1e-9) return 100;
  const t = Math.max(0, Math.min(1, (value - worst) / (optimal - worst)));
  return t * 100;
}

export function evaluateStereoPopAndDepth(): SpatializerEvaluationReport['categories']['stereoPopAndDepth'] {
  const dist = DEFAULT_SETTINGS.screenDistance;
  const preset = DEFAULT_SETTINGS.depthPreset;
  const cfg = getDepthPresetConfig(preset);
  const bounds = applyVrComfortBounds({
    depthScale: DEFAULT_SETTINGS.depthScale,
    convergence: DEFAULT_SETTINGS.convergence,
    curvature: DEFAULT_SETTINGS.curvature,
    comfortMode: DEFAULT_SETTINGS.comfortMode,
  });
  const screenSize = computeComfortableScreenSize(16 / 9, dist);
  const portraitSize = computeComfortableScreenSize(9 / 16, dist);
  const effectiveDepth = computeXrEffectiveDepthScale(
    bounds.depthScale,
    dist,
    preset,
    DEFAULT_SETTINGS.comfortMode,
  );
  const videoPanels = buildXrControlPanels(dist, true);
  const interactivePanel = videoPanels.find((p) => p.id === 'video-play-pause')!;
  const dockBg = videoPanels.find((p) => p.id === 'dock-bg')!;
  const panelZ = interactivePanel.z;

  const projectAt = (rawDepth: number, comfortMode = false, u = 0.5, v = 0.45) => {
    const b = comfortMode
      ? applyVrComfortBounds({
          depthScale: DEFAULT_SETTINGS.depthScale,
          convergence: DEFAULT_SETTINGS.convergence,
          curvature: DEFAULT_SETTINGS.curvature,
          comfortMode: true,
        })
      : bounds;
    const eff = comfortMode ? computeXrEffectiveDepthScale(b.depthScale, dist, preset, true) : effectiveDepth;
    return projectSpatialVertex({
      u,
      v,
      rawDepth,
      screenWidth: screenSize.width,
      screenHeight: screenSize.height,
      screenDistance: dist,
      depthScale: eff,
      convergence: b.convergence,
      curvature: b.curvature,
      popOutScale: b.popOutScale,
      edgeFeather: b.edgeFeather,
      depthContrast: comfortMode ? Math.min(cfg.depthContrast, 1.1) : cfg.depthContrast,
    });
  };

  const fg100 = projectAt(1.0, false);
  const fg = projectAt(0.95, false);
  const fg80 = projectAt(0.8, false);
  const mid45 = projectAt(0.45, false);
  const bg = projectAt(0.05, false);
  const fgComfort = projectAt(0.95, true);
  const bgComfort = projectAt(0.05, true);

  // VR Comfort stereo window violation probe along all 4 outer borders
  const borderSamples = [
    projectAt(0.95, true, 0.005, 0.5),
    projectAt(0.95, true, 0.995, 0.5),
    projectAt(0.95, true, 0.5, 0.005),
    projectAt(0.95, true, 0.5, 0.995),
  ];
  const edgePopViolationMeters = Number(Math.max(0, ...borderSamples.map((s) => s.z - s.screenZ)).toFixed(4));

  // Binocular + 6DoF border overhang: foreground at right border vs recessed background
  const fgEdge = projectAt(0.95, false, 0.99, 0.5);
  const bgEdge = projectAt(0.05, false, 0.99, 0.5);
  const halfIpd = HUMAN_IPD_METERS * 0.5;
  const stereoBorderOverhangDeg = Number(
    (
      ((Math.abs(Math.atan2(fgEdge.x + halfIpd, -fgEdge.z) - Math.atan2(bgEdge.x + halfIpd, -bgEdge.z)) +
        Math.abs(Math.atan2(fgEdge.x - halfIpd, -fgEdge.z) - Math.atan2(bgEdge.x - halfIpd, -bgEdge.z))) *
        180) /
      Math.PI
    ).toFixed(3),
  );

  const screenZ = -dist;
  const popAheadOfScreenMeters = Number((fg.z - screenZ).toFixed(4));
  const popAheadOfPanelMeters = Number((fg.z - panelZ).toFixed(4));
  const backgroundBehindScreenMeters = Number((screenZ - bg.z).toFixed(4));
  const faceRoundnessMeters = Number((fg.z - fg80.z).toFixed(4));
  const noseReliefMeters = Number((fg100.z - fg.z).toFixed(4));
  const totalDepthSpanMeters = Number((fg.z - bg.z).toFixed(4));
  const nearVergenceDeg = Number(vergenceDegAtZ(fg.z).toFixed(3));
  const farVergenceDeg = vergenceDegAtZ(bg.z);
  const focalDiopterOffset = Number(
    Math.abs(1 / Math.max(0.25, -fg.z) - VR_OPTICAL_FOCAL_DIOPTERS).toFixed(3),
  );
  const totalVergenceSpanDeg = Number((nearVergenceDeg - farVergenceDeg).toFixed(3));
  const comfortSpan = vergenceDegAtZ(fgComfort.z) - vergenceDegAtZ(bgComfort.z);
  const comfortDisparityRatio = Number((comfortSpan / Math.max(0.01, totalVergenceSpanDeg)).toFixed(3));

  // Angular FOV sizing & narrow-HMD binocular overlap containment
  const screen16x9FovHDeg = Number(
    ((2 * Math.atan(screenSize.width / (2 * dist)) * 180) / Math.PI).toFixed(1),
  );
  const screen16x9FovVDeg = Number(
    ((2 * Math.atan(screenSize.height / (2 * dist)) * 180) / Math.PI).toFixed(1),
  );
  const screenPortraitFovVDeg = Number(
    ((2 * Math.atan(portraitSize.height / (2 * dist)) * 180) / Math.PI).toFixed(1),
  );
  // Simulate a narrow 68° binocular-overlap HMD projection matrix (tan(34°) ≈ 0.6745)
  const narrowP = new Float32Array(16);
  narrowP[0] = 1 / Math.tan((34 * Math.PI) / 180);
  narrowP[5] = 1 / Math.tan((36 * Math.PI) / 180);
  const narrowBounds = extractXrBinocularFovTangents([narrowP, narrowP]);
  const narrowScreen = computeComfortableScreenSize(16 / 9, dist, narrowBounds);
  const narrowHmdClampedFovHDeg = Number(
    ((2 * Math.atan(narrowScreen.width / (2 * dist)) * 180) / Math.PI).toFixed(1),
  );

  // Verify HUD dock top edge sits right along the lower edge of the 16:9 screen (closer to
  // center FOV for sharp lens legibility without intruding into the main video content).
  const screenBottomTan = (screenSize.height * 0.5 + 0.04) / dist;
  const dockTopTan = -(dockBg.y + dockBg.height * 0.5) / Math.max(0.5, -dockBg.z);
  const hudClearsScreen = dockTopTan >= screenBottomTan - 0.035 && dockTopTan <= 0.5;

  // Verify Two-Layer disocclusion keeps smooth curved faces 100% solid (vertUvSlope=1.5) while
  // discarding stretched foreground-to-background rubber-wall cliff triangles (vertUvSlope=60).
  const twoLayerSmoothFaceAlpha = Number(computeTwoLayerStretchAlpha(0.84, 0.85, 1.5, 0.02).toFixed(3));
  const twoLayerCliffStretchAlpha = Number(computeTwoLayerStretchAlpha(0.55, 0.85, 60.0, 0.45).toFixed(3));

  // Coupled Z-span -> 6DoF disocclusion width -> inpaint safety & ViT depth-noise sensitivity guards
  const invZSpan = 1 / Math.max(0.25, -fg.z) - 1 / Math.max(0.25, -bg.z);
  const swayAngle = 0.15 * invZSpan;
  const swayDisoccWidthFrac = Number((swayAngle / Math.max(1e-4, screenSize.width / dist)).toFixed(4));
  const inpaintReachSafetyRatio = Number((0.094 / Math.max(1e-4, swayDisoccWidthFrac)).toFixed(2));
  const panumFusionMarginDeg = Number((1.85 - totalVergenceSpanDeg).toFixed(3));
  const depthNoiseAmpArcmin = Number((0.03 * invZSpan * HUMAN_IPD_METERS * (180 / Math.PI) * 60).toFixed(2));

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  // 1. Theatrical VR stereo window with Shibata +/-0.25 D focal comfort & zero divergence
  if (nearVergenceDeg > 2.55) {
    issues.push(`Near vergence (${nearVergenceDeg} deg) exceeds 2.55 deg zero-dizziness ceiling`);
  }
  if (focalDiopterOffset > 0.18) {
    issues.push(`Foreground VAC offset (${focalDiopterOffset} D) exceeds 0.18 D focal comfort zone`);
  }
  if (totalVergenceSpanDeg < 1.1 || totalVergenceSpanDeg > 1.85) {
    issues.push(`Total vergence span (${totalVergenceSpanDeg} deg) outside [1.10, 1.85] deg`);
  }
  // 2. Strong theatrical foreground pop-out ahead of screen & HUD plus deep background room
  if (mid45.z > screenZ + 0.02) {
    issues.push(
      `Midground (d=0.45 -> ${mid45.z.toFixed(2)}m) bloats ahead of screen (${screenZ.toFixed(2)}m)`,
    );
  }
  if (popAheadOfScreenMeters < 0.9) {
    issues.push(`Foreground people pop-out (${popAheadOfScreenMeters.toFixed(2)}m) is too weak (< 0.90m)`);
  }
  if (popAheadOfPanelMeters < 0.2) {
    issues.push(
      `Foreground (${fg.z.toFixed(2)}m) does not stand cleanly ahead of HUD panel (${panelZ.toFixed(2)}m)`,
    );
  }
  if (backgroundBehindScreenMeters < 1.4) {
    issues.push(`Background recession (${backgroundBehindScreenMeters.toFixed(2)}m) is too flat (< 1.40m)`);
  }
  // 3. Sculptural non-clipping 3D volume (catches flat cardboard ceiling!)
  if (faceRoundnessMeters < 0.06) {
    issues.push(
      `Foreground faces are clipped flat (z(0.95)-z(0.80) = ${faceRoundnessMeters.toFixed(3)}m < 0.06m)`,
    );
  }
  if (noseReliefMeters < 0.012) {
    issues.push(`Near peak is hard-clamped flat (z(1.0)-z(0.95) = ${noseReliefMeters.toFixed(3)}m < 0.012m)`);
  }
  if (edgePopViolationMeters > 0.025) {
    issues.push(`Stereo window edge violation (${edgePopViolationMeters.toFixed(3)}m ahead of frame border)`);
  }
  if (stereoBorderOverhangDeg < 0.5) {
    issues.push(`Binocular border overhang (${stereoBorderOverhangDeg} deg) < 0.50 deg`);
  }
  // 5. Cinema FOV size & binocular fit (immersive 78°x54° theater scale inside lens sweet spot)
  if (screen16x9FovHDeg < 74 || screen16x9FovHDeg > 82) {
    issues.push(`16:9 horizontal FOV (${screen16x9FovHDeg} deg) outside cinema target [74, 82] deg`);
  }
  if (screenPortraitFovVDeg > 56) {
    issues.push(`Portrait vertical FOV (${screenPortraitFovVDeg} deg) exceeds 56 deg comfort limit`);
  }
  if (narrowHmdClampedFovHDeg > 66) {
    issues.push(`Narrow HMD FOV clamping failed (${narrowHmdClampedFovHDeg} deg > 66 deg)`);
  }
  if (!hudClearsScreen) {
    issues.push('HUD dock overlaps the bottom edge of the enlarged 16:9 screen');
  }
  if (comfortDisparityRatio >= 0.6) {
    issues.push(`Comfort mode ratio (${comfortDisparityRatio}) does not sufficiently reduce stereo`);
  }
  if (twoLayerSmoothFaceAlpha < 0.99 || twoLayerCliffStretchAlpha > 0.01) {
    issues.push(
      `Two-layer disocclusion alpha failed ` +
        `(smooth=${twoLayerSmoothFaceAlpha}, cliff=${twoLayerCliffStretchAlpha})`,
    );
  }
  if (swayDisoccWidthFrac > 0.065) {
    issues.push(`6DoF head-sway disocclusion width (${swayDisoccWidthFrac} > 0.065 screen width)`);
  }
  if (inpaintReachSafetyRatio < 1.5) {
    issues.push(`Inpaint reach safety ratio (${inpaintReachSafetyRatio}x < 1.5x head-sway hole width)`);
  }
  if (panumFusionMarginDeg < 0.2) {
    issues.push(`Panum fusion margin (${panumFusionMarginDeg} deg < 0.20 deg before diplopia)`);
  }
  if (depthNoiseAmpArcmin > 3.5) {
    issues.push(`3% ViT noise stereo swim (${depthNoiseAmpArcmin} arcmin > 3.5 arcmin)`);
  }

  let score = 100;
  if (nearVergenceDeg > 2.55) score -= 25;
  if (focalDiopterOffset > 0.18) score -= 20;
  if (totalVergenceSpanDeg < 1.1 || totalVergenceSpanDeg > 1.85) score -= 15;
  if (mid45.z > screenZ + 0.02) score -= 20;
  if (popAheadOfScreenMeters < 0.9) score -= 20;
  if (popAheadOfPanelMeters < 0.2) score -= 15;
  if (backgroundBehindScreenMeters < 1.4) score -= 10;
  if (faceRoundnessMeters < 0.06 || noseReliefMeters < 0.012) score -= 25;
  if (edgePopViolationMeters > 0.025) score -= 20;
  if (stereoBorderOverhangDeg < 0.5) score -= 15;
  if (screen16x9FovHDeg < 74 || screen16x9FovHDeg > 82) score -= 20;
  if (screenPortraitFovVDeg > 56 || narrowHmdClampedFovHDeg > 66 || !hudClearsScreen) score -= 15;
  if (comfortDisparityRatio >= 0.6) score -= 15;
  if (twoLayerSmoothFaceAlpha < 0.99 || twoLayerCliffStretchAlpha > 0.01) score -= 20;
  if (swayDisoccWidthFrac > 0.065 || inpaintReachSafetyRatio < 1.5) score -= 15;
  if (panumFusionMarginDeg < 0.2 || depthNoiseAmpArcmin > 3.5) score -= 15;

  const headroomScore = clampScore(
    headroomRamp(focalDiopterOffset, 0.22, 0.0) * 0.2 +
      headroomRamp(popAheadOfScreenMeters, 0.75, 1.3) * 0.2 +
      headroomRamp(backgroundBehindScreenMeters, 1.0, 2.4) * 0.15 +
      headroomRamp(stereoBorderOverhangDeg, 0.35, 0.9) * 0.15 +
      headroomRamp(comfortDisparityRatio, 0.65, 0.22) * 0.1 +
      headroomRamp(inpaintReachSafetyRatio, 1.2, 2.6) * 0.1 +
      headroomRamp(depthNoiseAmpArcmin, 4.5, 1.5) * 0.1,
  );

  return {
    name: 'Stereo Pop, VAC Comfort & Cinema FOV',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      defaultDistanceMeters: dist,
      screenZ,
      panelZ: Number(panelZ.toFixed(4)),
      foregroundZ: Number(fg.z.toFixed(4)),
      midgroundZ: Number(mid45.z.toFixed(4)),
      backgroundZ: Number(bg.z.toFixed(4)),
      popAheadOfScreenMeters,
      popAheadOfPanelMeters,
      backgroundBehindScreenMeters,
      faceRoundnessMeters,
      noseReliefMeters,
      edgePopViolationMeters,
      stereoBorderOverhangDeg,
      nearVergenceDeg,
      focalDiopterOffset,
      totalDepthSpanMeters,
      totalVergenceSpanDeg,
      comfortDisparityRatio,
      screen16x9FovHDeg,
      screen16x9FovVDeg,
      screenPortraitFovVDeg,
      narrowHmdClampedFovHDeg,
      hudClearsScreen,
      twoLayerSmoothFaceAlpha,
      twoLayerCliffStretchAlpha,
      swayDisoccWidthFrac,
      inpaintReachSafetyRatio,
      panumFusionMarginDeg,
      depthNoiseAmpArcmin,
    },
    issues,
  };
}

type EvalCategories = SpatializerEvaluationReport['categories'];

export function evaluateAntiWavingAndTemporalStability(): EvalCategories['antiWavingAndTemporalStability'] {
  const dist = DEFAULT_SETTINGS.screenDistance;
  const screenSize = computeComfortableScreenSize(16 / 9, dist);
  const cfg = getDepthPresetConfig(DEFAULT_SETTINGS.depthPreset);

  // 1. Rigid world-anchored 6DoF mesh stability & genuine head-motion parallax across UV/depth
  const headPositions = [
    { x: 0, y: 0, z: 0 },
    { x: 0.25, y: 0.12, z: -0.15 },
    { x: -0.22, y: -0.08, z: 0.18 },
  ];
  const baseBounds = applyVrComfortBounds({
    depthScale: DEFAULT_SETTINGS.depthScale,
    convergence: DEFAULT_SETTINGS.convergence,
    curvature: cfg.curvature,
    comfortMode: DEFAULT_SETTINGS.comfortMode,
  });
  const baseEff = computeXrEffectiveDepthScale(
    baseBounds.depthScale,
    dist,
    DEFAULT_SETTINGS.depthPreset,
    DEFAULT_SETTINGS.comfortMode,
  );
  let maxHeadMorphErrorMeters = 0;
  for (const headLocalPos of headPositions) {
    for (const u of [0.15, 0.3, 0.5, 0.7, 0.85]) {
      for (const v of [0.2, 0.5, 0.8]) {
        for (const d of [0.0, 0.25, 0.5, 0.75, 1.0]) {
          const centerVert = projectSpatialVertex({
            u,
            v,
            rawDepth: d,
            screenWidth: screenSize.width,
            screenHeight: screenSize.height,
            screenDistance: dist,
            depthScale: baseEff,
            convergence: baseBounds.convergence,
            curvature: cfg.curvature,
            popOutScale: baseBounds.popOutScale,
            edgeFeather: baseBounds.edgeFeather,
            depthContrast: cfg.depthContrast,
            headLocalPos: { x: 0, y: 0, z: 0 },
          });
          const movedVert = projectSpatialVertex({
            u,
            v,
            rawDepth: d,
            screenWidth: screenSize.width,
            screenHeight: screenSize.height,
            screenDistance: dist,
            depthScale: baseEff,
            convergence: baseBounds.convergence,
            curvature: cfg.curvature,
            popOutScale: baseBounds.popOutScale,
            edgeFeather: baseBounds.edgeFeather,
            depthContrast: cfg.depthContrast,
            headLocalPos,
          });
          maxHeadMorphErrorMeters = Math.max(
            maxHeadMorphErrorMeters,
            Math.hypot(movedVert.x - centerVert.x, movedVert.y - centerVert.y, movedVert.z - centerVert.z),
          );
        }
      }
    }
  }
  const fgRig = projectSpatialVertex({
    u: 0.5,
    v: 0.45,
    rawDepth: 0.95,
    screenWidth: screenSize.width,
    screenHeight: screenSize.height,
    screenDistance: dist,
    depthScale: baseEff,
    convergence: baseBounds.convergence,
    curvature: cfg.curvature,
    popOutScale: baseBounds.popOutScale,
    edgeFeather: baseBounds.edgeFeather,
    depthContrast: cfg.depthContrast,
  });
  const bgRig = projectSpatialVertex({
    u: 0.5,
    v: 0.45,
    rawDepth: 0.05,
    screenWidth: screenSize.width,
    screenHeight: screenSize.height,
    screenDistance: dist,
    depthScale: baseEff,
    convergence: baseBounds.convergence,
    curvature: cfg.curvature,
    popOutScale: baseBounds.popOutScale,
    edgeFeather: baseBounds.edgeFeather,
    depthContrast: cfg.depthContrast,
  });
  const fgA0 = Math.atan2(fgRig.x, -fgRig.z);
  const bgA0 = Math.atan2(bgRig.x, -bgRig.z);
  const fgA1 = Math.atan2(fgRig.x - 0.15, -fgRig.z);
  const bgA1 = Math.atan2(bgRig.x - 0.15, -bgRig.z);
  const rigidHeadParallaxDeg = Number(((Math.abs(fgA1 - bgA1 - (fgA0 - bgA0)) * 180) / Math.PI).toFixed(3));

  // 2. Multi-frame synthetic video stability under affine jitter + patch noise
  const w = 28;
  const h = 16;
  const makePortraitFrame = (scaleJitter: number, offsetJitter: number, noiseAmp: number, phase: number) => {
    const raw = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const isPerson = x >= 10 && x <= 17 && y >= 3 && y <= 14;
        const base = isPerson ? 95 : 15;
        const ripple = Math.sin(x * 1.7 + y * 2.3 + phase) * noiseAmp;
        raw[y * w + x] = (base + ripple) * (1 + scaleJitter) + offsetJitter;
      }
    }
    return raw;
  };

  let state: TemporalDepthState | null = null;
  let prevU8: Uint8Array | null = null;
  let jitterSqSum = 0;
  let jitterCount = 0;
  let tgmErrSum = 0;
  let tgmCount = 0;
  let lastEdgeContrast = 0;
  for (let f = 0; f < 10; f++) {
    const scaleJitter = ((f % 3) - 1) * 0.05;
    const offsetJitter = ((f % 2) * 2 - 1) * 3.0;
    const raw = makePortraitFrame(scaleJitter, offsetJitter, 2.5, f * 1.1);
    const res = normalizeDepthMap(raw, w, h, state, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
    });
    if (prevU8 && f >= 2) {
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x <= 7; x++) {
          const d = res.depthU8[y * w + x] - prevU8[y * w + x];
          jitterSqSum += d * d;
          jitterCount++;
        }
        // Video Depth Anything (CVPR 2025) Temporal Gradient Matching (TGM) error:
        // measures frame-to-frame spatial gradient drift |(D_t(x+1)-D_t(x)) - (D_{t-1}(x+1)-D_{t-1}(x))|.
        for (let x = 1; x < w - 2; x++) {
          const gCur = (res.depthU8[y * w + x + 1] - res.depthU8[y * w + x]) / 255;
          const gPrev = (prevU8[y * w + x + 1] - prevU8[y * w + x]) / 255;
          tgmErrSum += Math.abs(gCur - gPrev);
          tgmCount++;
        }
      }
    }
    lastEdgeContrast = (res.depthU8[8 * w + 10] - res.depthU8[8 * w + 9]) / 255;
    prevU8 = res.depthU8;
    state = res.nextState;
  }
  const staticBackgroundJitterU8 = Number(Math.sqrt(jitterSqSum / Math.max(1, jitterCount)).toFixed(3));
  const temporalAlignmentError = Number((staticBackgroundJitterU8 / 255).toFixed(5));
  const temporalGradientError = Number((tgmErrSum / Math.max(1, tgmCount)).toFixed(5));
  const silhouetteEdgeRetention = Number(Math.max(0, lastEdgeContrast).toFixed(3));

  // 3. Hard scene-cut single-frame convergence (invert background <-> foreground)
  const cutRaw = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const isPerson = x >= 10 && x <= 17 && y >= 3 && y <= 14;
      cutRaw[y * w + x] = isPerson ? 10 : 100;
    }
  }
  const cutRes = normalizeDepthMap(cutRaw, w, h, state, 0.24, {
    enhanceSubjects: true,
    motionAdaptive: true,
    spatialSmooth: true,
  });
  // Pixel (2, 2) flipped from deep background (~15) to foreground (~100)
  const sceneCutFirstFrameConvergence = Number((cutRes.depthU8[2 * w + 2] / 255).toFixed(3));

  // 4. Realistic approaching-subject quantile-pumping stability + entering-subject cut immunity:
  //    Person grows in BOTH raw disparity (75 -> 135) and area (10% -> 38%) while a stationary
  //    textured room (static RGB wall=28, mid=20, far=12) stays fixed.
  const pw = 64;
  const ph = 36;
  let pumpState: TemporalDepthState | null = null;
  let bgBaseU8 = -1;
  let bgQuantilePumpDriftU8 = 0;
  for (let f = 0; f < 12; f++) {
    const raw = new Float32Array(pw * ph);
    const rgb = new Uint8Array(pw * ph * 3);
    const radiusX = 6 + f * 1.4;
    const radiusY = 7 + f * 1.2;
    const fgRaw = 75 + f * 5.5;
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        const i = y * pw + x;
        let d = x >= pw - 5 ? 12 : x < 24 ? 28 : 20;
        rgb[i * 3] = x >= pw - 5 ? 200 : 40;
        rgb[i * 3 + 1] = 60;
        rgb[i * 3 + 2] = 90;
        const dx = (x - pw * 0.5) / radiusX;
        const dy = (y - ph * 0.58) / radiusY;
        if (dx * dx + dy * dy <= 1.0) {
          d = fgRaw + (1 - dx * dx - dy * dy) * 10;
          rgb[i * 3] = 220;
          rgb[i * 3 + 1] = 170;
          rgb[i * 3 + 2] = 130;
        }
        raw[i] = d;
      }
    }
    const res = normalizeDepthMap(raw, pw, ph, pumpState, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb,
    });
    const wallU8 = res.depthU8[4 * pw + 6];
    if (f === 0) {
      bgBaseU8 = wallU8;
    } else {
      bgQuantilePumpDriftU8 = Math.max(bgQuantilePumpDriftU8, Math.abs(wallU8 - bgBaseU8));
    }
    pumpState = res.nextState;
  }
  bgQuantilePumpDriftU8 = Number(bgQuantilePumpDriftU8.toFixed(2));

  // 5. Subject entering an empty room from offscreen must NOT trigger false scene-cut EMA resets.
  let enterState: TemporalDepthState | null = null;
  let enteringSubjectFalseCuts = 0;
  for (let f = 0; f < 10; f++) {
    const raw = new Float32Array(pw * ph);
    const rgb = new Uint8Array(pw * ph * 3);
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        const i = y * pw + x;
        let d = x >= pw - 5 ? 12 : x < 20 ? 30 : 22;
        rgb[i * 3] = 40;
        rgb[i * 3 + 1] = 65;
        rgb[i * 3 + 2] = 95;
        if (f >= 4) {
          const cx = pw - 2 - (f - 4) * 3.5;
          const dx = (x - cx) / 8;
          const dy = (y - ph * 0.55) / 11;
          if (dx * dx + dy * dy <= 1.0) {
            d = 95;
            rgb[i * 3] = 230;
            rgb[i * 3 + 1] = 120;
            rgb[i * 3 + 2] = 80;
          }
        }
        raw[i] = d;
      }
    }
    const res = normalizeDepthMap(raw, pw, ph, enterState, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb,
    });
    if (f >= 1 && res.sceneCut) enteringSubjectFalseCuts++;
    enterState = res.nextState;
  }

  // 6. Non-static shot bounds stability (prevents random curHi spikes pumping midground depth)
  const nbw = 40;
  const nbh = 24;
  let nbState: TemporalDepthState | null = null;
  let prevNbU8 = -1;
  let nonStaticBoundsJumpU8 = 0;
  for (let f = 0; f < 6; f++) {
    const raw = new Float32Array(nbw * nbh);
    const rgb = new Uint8Array(nbw * nbh * 3);
    const spikeHi = f === 3 ? 135 : 90;
    for (let y = 0; y < nbh; y++) {
      for (let x = 0; x < nbw; x++) {
        const i = y * nbw + x;
        if (x >= 24) {
          // 40% frame changes RGB >=34 u8 (> changedPixelMaxChThresh=28) -> non-static shot
          // while remaining below hardCutChangedFracMin (0.52) so it tests non-cut temporal EMA.
          const anim = ((x + f * 7) & 1) * 34;
          rgb[i * 3] = 70 + anim;
          rgb[i * 3 + 1] = 100 + anim;
          rgb[i * 3 + 2] = 135;
          raw[i] = x >= 38 && y < 14 ? spikeHi : x >= 28 ? 90 : 20;
        } else {
          // Midground patch with minor +-9 u8 lighting flicker at constant true depth d=50
          const flick = (f % 2) * 9;
          rgb[i * 3] = 85 + flick;
          rgb[i * 3 + 1] = 95 + flick;
          rgb[i * 3 + 2] = 110 + flick;
          raw[i] = y < 4 && x < 8 ? 20 : 50;
        }
      }
    }
    const res = normalizeDepthMap(raw, nbw, nbh, nbState, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb,
    });
    const probeU8 = res.depthU8[12 * nbw + 4];
    if (f >= 1) {
      nonStaticBoundsJumpU8 = Math.max(nonStaticBoundsJumpU8, Math.abs(probeU8 - prevNbU8));
    }
    prevNbU8 = probeU8;
    nbState = res.nextState;
  }
  nonStaticBoundsJumpU8 = Number(nonStaticBoundsJumpU8.toFixed(2));

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (maxHeadMorphErrorMeters > 0.0001) {
    issues.push(`Mesh morphed under head translation (${maxHeadMorphErrorMeters.toFixed(5)} m > 0.0001 m)`);
  }
  if (rigidHeadParallaxDeg < 1.5) {
    issues.push(`Rigid 6DoF head parallax (${rigidHeadParallaxDeg} deg) < 1.5 deg`);
  }
  if (staticBackgroundJitterU8 > 3.5) {
    issues.push(`Background temporal RMS jitter (${staticBackgroundJitterU8} u8) > 3.5`);
  }
  if (bgQuantilePumpDriftU8 > 8.0) {
    issues.push(
      `Background quantile-pumping drift (${bgQuantilePumpDriftU8} u8) > 8.0 during subject approach`,
    );
  }
  if (enteringSubjectFalseCuts > 0) {
    issues.push(`${enteringSubjectFalseCuts} false scene-cut reset(s) when subject entered static room`);
  }
  if (temporalGradientError > 0.015) {
    issues.push(`Temporal Gradient Matching (TGM) error (${temporalGradientError}) > 0.015`);
  }
  if (silhouetteEdgeRetention < 0.72) {
    issues.push(`Silhouette edge retention (${silhouetteEdgeRetention}) < 0.72`);
  }
  if (sceneCutFirstFrameConvergence < 0.8) {
    issues.push(`Scene-cut convergence (${sceneCutFirstFrameConvergence}) < 0.80`);
  }
  if (nonStaticBoundsJumpU8 > 12.0) {
    issues.push(`Non-static foreground spike jump (${nonStaticBoundsJumpU8} u8) > 12.0 u8`);
  }

  let score = 100;
  if (maxHeadMorphErrorMeters > 0.0001) score -= 25;
  if (rigidHeadParallaxDeg < 1.5) score -= 15;
  score -= Math.min(25, Math.max(0, staticBackgroundJitterU8 - 1.0) * 6);
  score -= Math.min(20, Math.max(0, bgQuantilePumpDriftU8 - 8.0) * 3);
  score -= enteringSubjectFalseCuts * 15;
  score -= Math.min(15, Math.max(0, temporalGradientError - 0.006) * 1500);
  if (silhouetteEdgeRetention < 0.72) score -= 20;
  if (sceneCutFirstFrameConvergence < 0.8) score -= 20;
  score -= Math.min(20, Math.max(0, nonStaticBoundsJumpU8 - 12.0) * 1.5);

  const headroomScore = clampScore(
    headroomRamp(rigidHeadParallaxDeg, 1.2, 2.5) * 0.16 +
      headroomRamp(staticBackgroundJitterU8, 3.0, 0.0) * 0.18 +
      headroomRamp(bgQuantilePumpDriftU8, 12.0, 0.0) * 0.2 +
      headroomRamp(temporalGradientError, 0.01, 0.0) * 0.1 +
      headroomRamp(silhouetteEdgeRetention, 0.7, 1.0) * 0.12 +
      headroomRamp(nonStaticBoundsJumpU8, 25.0, 0.0) * 0.14 +
      (enteringSubjectFalseCuts === 0 ? 10 : 0),
  );

  return {
    name: 'Anti-Waving & Temporal Stability',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      maxHeadMorphErrorMeters: Number(maxHeadMorphErrorMeters.toFixed(6)),
      rigidHeadParallaxDeg,
      staticBackgroundJitterU8,
      bgQuantilePumpDriftU8,
      enteringSubjectFalseCuts,
      temporalGradientError,
      temporalAlignmentError,
      silhouetteEdgeRetention,
      sceneCutFirstFrameConvergence,
      nonStaticBoundsJumpU8,
    },
    issues,
  };
}

export function evaluateAntiFlickerSmoothness(): EvalCategories['antiFlickerSmoothness'] {
  // 1. Test real C0-continuous overlapping GPU depth transitions via computeContinuousTransitionStart
  //    when a new depth map arrives mid-crossfade (at 55ms of a 110ms transition).
  const durationMs = 110;
  const evalEase = (elapsedMs: number) => evaluateDepthTransitionEase(elapsedMs / durationMs);
  let prevBuf: Uint8Array = new Uint8Array([80]);
  let targetBuf: Uint8Array = new Uint8Array([180]);
  const samples: number[] = [];
  for (let ms = 0; ms <= 55; ms += 11) {
    const lerp = evalEase(ms);
    samples.push((prevBuf[0] * (1 - lerp) + targetBuf[0] * lerp) / 255);
  }
  const displayedBeforeOverlap = samples[samples.length - 1];
  // New depth update arrives mid-transition (target = 220)
  prevBuf = computeContinuousTransitionStart(prevBuf, targetBuf, evalEase(55));
  targetBuf = new Uint8Array([220]);
  const displayedAtOverlapStart = prevBuf[0] / 255;
  const maxOverlapSnap = Number(Math.abs(displayedAtOverlapStart - displayedBeforeOverlap).toFixed(5));
  for (let ms = 11; ms <= durationMs; ms += 11) {
    const lerp = evalEase(ms);
    samples.push((prevBuf[0] * (1 - lerp) + targetBuf[0] * lerp) / 255);
  }

  let maxDip = 0;
  let maxStep = 0;
  let monotonic = true;
  for (let i = 1; i < samples.length; i++) {
    const delta = samples[i] - samples[i - 1];
    if (delta < -1e-3) {
      monotonic = false;
      maxDip = Math.max(maxDip, -delta);
    }
    maxStep = Math.max(maxStep, Math.abs(delta));
  }

  // 2. Test real AMD FSR 1.0 RCAS math on pure white, near-white highlights, black, and edges
  const rcasCases: Array<[number, number, number, number, number]> = [
    [1.0, 1.0, 1.0, 1.0, 1.0],
    [0.999, 1.0, 1.0, 1.0, 1.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 1.0, 1.0],
    [0.5, 0.4, 0.6, 0.5, 0.5],
  ];
  let rcasWhiteSafe = true;
  for (const [c, n, s, w, e] of rcasCases) {
    const wRcas = computeRcasLobe(c, n, s, w, e, 0.42, 0);
    if (!Number.isFinite(wRcas) || wRcas > 0 || wRcas < -0.2201) {
      rcasWhiteSafe = false;
    }
  }
  // Highlight near 0.96 must smoothly roll off sharpening (hitMax = (1-0.96)/(-0.16) = -0.25 ->
  // at 0.985 with 0.95 neighbors: hitMax = 0.015 / -0.20 = -0.075 * 0.609 = -0.0457)
  const hiLobe = computeRcasLobe(0.985, 0.95, 0.95, 0.95, 0.95, 0.42, 0);
  const rcasHighlightBounded = Number.isFinite(hiLobe) && Math.abs(hiLobe) < 0.08;

  // 3. Test real normalizeDepthMap during smooth camera pan (must NOT trigger false scene-cut EMA resets)
  const panW = 28;
  const panH = 16;
  let panState: TemporalDepthState | null = null;
  let prevPanBg = -1;
  let smoothPanFalseResets = 0;
  for (let f = 0; f < 10; f++) {
    const raw = new Float32Array(panW * panH);
    const cx = 10 + f * 0.6;
    for (let y = 0; y < panH; y++) {
      for (let x = 0; x < panW; x++) {
        const isPerson = Math.abs(x - cx) <= 3.5 && y >= 3 && y <= 14;
        raw[y * panW + x] = isPerson ? 95 : 15 + ((f % 2) * 2 - 1) * 1.5;
      }
    }
    const res = normalizeDepthMap(raw, panW, panH, panState, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
    });
    const bgSample = res.depthU8[2 * panW + 2];
    if (f >= 2 && Math.abs(bgSample - prevPanBg) > 8) {
      smoothPanFalseResets++;
    }
    prevPanBg = bgSample;
    panState = res.nextState;
  }

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (!monotonic || maxDip > 0) issues.push(`Non-monotonic depth transition (dip=${maxDip})`);
  if (maxOverlapSnap > 0.01) {
    issues.push(`Overlapping depth update snapped discontinuously (${maxOverlapSnap})`);
  }
  if (maxStep > 0.14) issues.push(`Abrupt per-frame depth jump (${maxStep.toFixed(3)})`);
  if (!rcasWhiteSafe) issues.push('RCAS shader emitted NaN or out-of-range lobe on bright/dark pixels');
  if (!rcasHighlightBounded) {
    issues.push(`RCAS highlight limiter broken (lobe=${hiLobe.toFixed(4)} on 0.985 highlight)`);
  }
  if (smoothPanFalseResets > 0) {
    issues.push(`${smoothPanFalseResets} false EMA scene-cut resets during smooth pan`);
  }

  let score = 100;
  if (!monotonic) score -= 35;
  if (maxOverlapSnap > 0.01) score -= 25;
  score -= Math.min(20, Math.max(0, maxStep - 0.1) * 200);
  if (!rcasWhiteSafe) score -= 40;
  if (!rcasHighlightBounded) score -= 20;
  score -= smoothPanFalseResets * 15;

  const headroomScore = clampScore(
    headroomRamp(maxStep, 0.14, 0.025) * 0.4 +
      headroomRamp(maxOverlapSnap, 0.01, 0.0) * 0.25 +
      (monotonic && rcasWhiteSafe && rcasHighlightBounded && smoothPanFalseResets === 0 ? 35 : 0),
  );

  return {
    name: 'Anti-Flicker, RCAS Safety & Temporal Continuity',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      maxTransitionDip: Number(maxDip.toFixed(5)),
      maxOverlapSnap,
      maxSingleFrameStep: Number(maxStep.toFixed(4)),
      monotonicTransitions: monotonic,
      rcasWhiteSafe,
      rcasHighlightBounded,
      smoothPanFalseResets,
    },
    issues,
  };
}

export function evaluateHudLegibilityAndLayout(): EvalCategories['hudLegibilityAndLayout'] {
  const variantsById: Record<string, Array<{ label: string; hasIcon: boolean }>> = {
    recenter: [
      { label: 'RECENTER', hasIcon: true },
      { label: 'CENTER', hasIcon: true },
    ],
    exit: [
      { label: 'EXIT SPATIALIZE', hasIcon: true },
      { label: 'EXIT', hasIcon: true },
    ],
    'sr-mode': [
      { label: 'SR: AI 2X', hasIcon: true },
      { label: 'SR: GPU', hasIcon: true },
      { label: 'SR: OFF', hasIcon: true },
    ],
    'env-mode': [
      { label: 'ENV: AMBIENT', hasIcon: false },
      { label: 'ENV: VOID', hasIcon: false },
      { label: 'ENV: VENICE', hasIcon: false },
    ],
    'depth-preset': [
      { label: 'EXTREME', hasIcon: true },
      { label: 'POP-OUT', hasIcon: true },
      { label: 'PEOPLE', hasIcon: true },
      { label: 'CINEMA', hasIcon: true },
      { label: 'SUBTLE', hasIcon: true },
    ],
    'depth-minus': [{ label: '3D -', hasIcon: false }],
    'depth-plus': [{ label: '3D +', hasIcon: false }],
    'depth-focus': [
      { label: 'FOCUS: DEEP', hasIcon: true },
      { label: 'FOCUS: MID', hasIcon: true },
      { label: 'FOCUS: POP', hasIcon: true },
    ],
    'video-prev': [{ label: 'PREV', hasIcon: true }],
    'video-back': [{ label: '-10s', hasIcon: true }],
    'video-play-pause': [
      { label: 'PAUSE', hasIcon: true },
      { label: 'PLAY', hasIcon: true },
    ],
    'video-fwd': [{ label: '+10s', hasIcon: true }],
    'video-next': [{ label: 'NEXT', hasIcon: true }],
  };

  let evaluatedVariants = 0;
  let clippedButtons = 0;
  let overlappingPanelPairs = 0;
  let minFontPx = Infinity;
  let maxAspectDistortion = 0;

  for (const hasVideo of [false, true]) {
    const panels = buildXrControlPanels(DEFAULT_SETTINGS.screenDistance, hasVideo);
    const interactive = panels.filter((p) => p.id !== 'dock-bg');
    for (let i = 0; i < interactive.length; i++) {
      for (let j = i + 1; j < interactive.length; j++) {
        const a = interactive[i];
        const b = interactive[j];
        const ox = Math.abs(a.x - b.x) < (a.width + b.width) / 2 - 0.005;
        const oy = Math.abs(a.y - b.y) < (a.height + b.height) / 2 - 0.005;
        if (ox && oy) overlappingPanelPairs++;
      }
    }
    for (const panel of panels) {
      const { w, h } = computePanelCanvasSize(panel.width, panel.height);
      const worldAspect = panel.width / panel.height;
      const canvasAspect = w / h;
      const distortion = Math.abs(canvasAspect - worldAspect) / worldAspect;
      maxAspectDistortion = Math.max(maxAspectDistortion, distortion);

      const variants = variantsById[panel.id];
      if (!variants) continue;
      for (const variant of variants) {
        evaluatedVariants++;
        const layout = fitButtonLayout(
          w,
          h,
          variant.label,
          variant.hasIcon,
          (fontPx) => variant.label.length * fontPx * 0.65,
        );
        minFontPx = Math.min(minFontPx, layout.fontPx);
        const iconClipped =
          variant.hasIcon &&
          (layout.iconCenterX - layout.iconRadius < layout.pad ||
            layout.textLeftX <= layout.iconCenterX + layout.iconRadius);
        const textClipped = !layout.fits || layout.textLeftX + layout.textMaxW > w - layout.pad;
        if (iconClipped || textClipped) {
          clippedButtons++;
        }
      }
    }
  }

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (clippedButtons > 0) issues.push(`${clippedButtons} button variants clipped`);
  if (overlappingPanelPairs > 0) issues.push(`${overlappingPanelPairs} overlapping HUD panels`);
  if (minFontPx < 14) issues.push(`Minimum button font (${minFontPx}px) < 14px`);
  if (maxAspectDistortion > 0.03) {
    issues.push(`Canvas aspect distortion (${(maxAspectDistortion * 100).toFixed(1)}%) > 3%`);
  }

  let score = 100;
  score -= clippedButtons * 25;
  score -= overlappingPanelPairs * 25;
  if (minFontPx < 14) score -= 15;
  if (maxAspectDistortion > 0.03) score -= 15;

  const headroomScore = clampScore(
    (clippedButtons === 0 && overlappingPanelPairs === 0 ? 50 : 0) +
      headroomRamp(Number.isFinite(minFontPx) ? minFontPx : 0, 14, 48) * 0.25 +
      headroomRamp(maxAspectDistortion, 0.03, 0.0) * 0.25,
  );

  return {
    name: 'HUD Button Legibility & Layout',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      evaluatedVariants,
      clippedButtons,
      overlappingPanelPairs,
      minFontPx: Number.isFinite(minFontPx) ? minFontPx : 0,
      maxAspectDistortion: Number(maxAspectDistortion.toFixed(4)),
    },
    issues,
  };
}

export function evaluateSpatialAudioFidelity(): EvalCategories['spatialAudioFidelity'] {
  let maxOrthonormalityError = 0;
  const anchor = { x: 0, y: 1.6, z: 0, yaw: 0 };
  for (let deg = 0; deg < 360; deg += 30) {
    const rad = (deg * Math.PI) / 180;
    const pose = computeXrAudioPose(
      { x: 0, y: 1.6, z: 0 },
      { x: 0, y: Math.sin(rad / 2), z: 0, w: Math.cos(rad / 2) },
      anchor,
      DEFAULT_SETTINGS.screenDistance,
    );
    const f = pose.listenerForward;
    const u = pose.listenerUp;
    const dot = Math.abs(f.x * u.x + f.y * u.y + f.z * u.z);
    const normF = Math.abs(Math.hypot(f.x, f.y, f.z) - 1);
    const normU = Math.abs(Math.hypot(u.x, u.y, u.z) - 1);
    maxOrthonormalityError = Math.max(maxOrthonormalityError, dot, normF, normU);
  }

  // Turn head +90 deg left: screen at (0, 1.56, -2.0) must align with listener's RIGHT ear (0, 0, -1)
  const leftPose = computeXrAudioPose(
    { x: 0, y: 1.6, z: 0 },
    { x: 0, y: Math.sin(Math.PI / 4), z: 0, w: Math.cos(Math.PI / 4) },
    anchor,
    DEFAULT_SETTINGS.screenDistance,
  );
  const f = leftPose.listenerForward;
  const u = leftPose.listenerUp;
  // right = forward x up
  const rx = f.y * u.z - f.z * u.y;
  const ry = f.z * u.x - f.x * u.z;
  const rz = f.x * u.y - f.y * u.x;
  const sx = leftPose.screenWorldPos.x - leftPose.listenerPos.x;
  const sy = leftPose.screenWorldPos.y - leftPose.listenerPos.y;
  const sz = leftPose.screenWorldPos.z - leftPose.listenerPos.z;
  const sLen = Math.hypot(sx, sy, sz) || 1;
  const rightEarLateralizationDot = Number(((rx * sx + ry * sy + rz * sz) / sLen).toFixed(4));

  // CORS gate matrix
  const corsChecks: Array<[boolean, boolean]> = [
    [
      canSafelySpatializeVideoAudio(
        {
          srcObject: null,
          crossOrigin: null,
          currentSrc: 'blob:https://youtube.com/1',
          src: '',
        } as unknown as HTMLVideoElement,
        'https://youtube.com',
      ),
      true,
    ],
    [
      canSafelySpatializeVideoAudio(
        {
          srcObject: null,
          crossOrigin: null,
          currentSrc: 'https://site.com/a.mp4',
          src: '',
        } as unknown as HTMLVideoElement,
        'https://site.com',
      ),
      true,
    ],
    [
      canSafelySpatializeVideoAudio(
        {
          srcObject: null,
          crossOrigin: 'anonymous',
          currentSrc: 'https://cdn.other/a.mp4',
          src: '',
        } as unknown as HTMLVideoElement,
        'https://site.com',
      ),
      true,
    ],
    [
      canSafelySpatializeVideoAudio(
        {
          srcObject: null,
          crossOrigin: null,
          currentSrc: 'https://cdn.other/a.mp4',
          src: '',
        } as unknown as HTMLVideoElement,
        'https://site.com',
      ),
      false,
    ],
  ];
  const corsCorrect = corsChecks.filter(([got, exp]) => got === exp).length;
  const corsGateAccuracy = corsCorrect / corsChecks.length;

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (maxOrthonormalityError > 1e-3) {
    issues.push(`Audio listener basis error (${maxOrthonormalityError}) > 1e-3`);
  }
  if (rightEarLateralizationDot < 0.98) {
    issues.push(`HMD yaw lateralization dot (${rightEarLateralizationDot}) < 0.98`);
  }
  if (corsGateAccuracy < 1) {
    issues.push(`Spatial audio CORS safety gate accuracy (${corsGateAccuracy}) < 1.0`);
  }

  let score = 100;
  if (maxOrthonormalityError > 1e-3) score -= 30;
  if (rightEarLateralizationDot < 0.98) score -= 35;
  score -= (1 - corsGateAccuracy) * 40;

  const headroomScore = clampScore(
    headroomRamp(maxOrthonormalityError, 1e-3, 0) * 0.3 +
      headroomRamp(rightEarLateralizationDot, 0.97, 1.0) * 0.4 +
      corsGateAccuracy * 30,
  );

  return {
    name: 'Spatial Audio HMD Tracking',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      maxOrthonormalityError: Number(maxOrthonormalityError.toFixed(6)),
      rightEarLateralizationDot,
      corsGateAccuracy,
    },
    issues,
  };
}

export function evaluateXrMaxResolutionUtilization(): EvalCategories['xrMaxResolutionUtilization'] {
  const desktopTargets = [1.25, 1.8, 2.5, 4.0];
  const desktopUtil =
    desktopTargets.reduce((sum, s) => sum + computeSafeXrScaleFactor(s, 'linux', 8192) / s, 0) /
    desktopTargets.length;
  const androidTargets = [1.25, 1.5, 2.0];
  const androidUtil =
    androidTargets.reduce((sum, s) => sum + computeSafeXrScaleFactor(s, 'android', 8192) / s, 0) /
    androidTargets.length;
  const gpuCapRespected =
    computeSafeXrScaleFactor(3.0, 'linux', 2048) <= 1.0 &&
    computeSafeXrScaleFactor(6.0, 'linux', 8192) <= 4.0;

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (desktopUtil < 0.99) issues.push(`Desktop XR native resolution utilization (${desktopUtil}) < 0.99`);
  if (androidUtil < 0.99) issues.push(`Android XR native resolution utilization (${androidUtil}) < 0.99`);
  if (!gpuCapRespected) issues.push('GPU MAX_RENDERBUFFER_SIZE safety cap failed');

  let score = 100;
  score -= (1 - desktopUtil) * 50;
  score -= (1 - androidUtil) * 30;
  if (!gpuCapRespected) score -= 25;

  const headroomScore = clampScore(desktopUtil * 45 + androidUtil * 35 + (gpuCapRespected ? 20 : 0));

  return {
    name: 'WebXR Max Resolution Utilization',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      desktopNativeUtilRatio: Number(desktopUtil.toFixed(3)),
      androidNativeUtilRatio: Number(androidUtil.toFixed(3)),
      gpuCapRespected,
    },
    issues,
  };
}

export function evaluateSilhouetteAntiAliasing(): EvalCategories['silhouetteAntiAliasing'] {
  // Test the ACTUAL production SCREEN_FRAG silhouette operators (`evalFgMemberAlphaTs` &
  // `evalOuterCliffAlphaTs`, sharing constants directly with GLSL) plus 8-tap RGSS and
  // 2-pass directional `BG_INPAINT_FRAG` background disocclusion inpainting.
  const smoothFaceAlpha = Number(
    Math.min(
      evalFgMemberAlphaTs(0.84, 0.2, 0.85, 0.02, 0.096),
      computeRgssSilhouetteCoverage(
        0.85,
        0.84,
        [0.85, 0.84, 0.85, 0.84, 0.85, 0.84, 0.85, 0.84],
        1.5,
        0.02,
        0.01,
      ),
    ).toFixed(4),
  );
  // Pure background behind a lifted foreground quad (0.85) must vanish cleanly.
  const cliffStretchAlpha = Number(
    Math.max(
      evalFgMemberAlphaTs(0.18, 0.18, 0.85, 0.65, 0.14),
      computeRgssSilhouetteCoverage(
        0.55,
        0.85,
        [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
        112.0,
        0.45,
        0.35,
      ),
    ).toFixed(4),
  );
  // Foreground-over-midground overhang (mid-depth patron/bookshelf 0.32 over 0.05 far window
  // behind a lifted 0.80 coat quad): deepDrop must cleanly cut it to ~0 (prevents coat spikes!).
  const fgOverMidgroundAlpha = Number(evalFgMemberAlphaTs(0.32, 0.05, 0.8, 0.45, 0.12).toFixed(4));
  // Downward-plunge stretched cliff triangle dragging foreground coat texel (0.85) down to 0.45.
  const plungeStretchAlpha = Number(evalFgMemberAlphaTs(0.85, 0.15, 0.45, 0.5, 0.12).toFixed(4));
  // Wide-subject 8.8% rBg2 boundary protection + Ring-1 mid-depth background lifting
  // (e.g. seated patron/bookshelf d=0.50 beside coat d=0.90 over far window d=0.08 MUST lift
  // to prevent triangular mesh teeth, while wide-subject interior slope 0.78 beside 0.88 MUST NOT!)
  const wideSubjectInteriorProtected =
    !shouldAcceptCliffNeighbor(0.86, 0.15, 0.8, 0.8) &&
    !shouldAcceptCliffNeighbor(0.88, 0.1, 0.78, 0.76) &&
    shouldAcceptCliffNeighbor(0.85, 0.15, 0.15, 0.15) &&
    shouldAcceptCliffNeighbor(0.95, 0.72, 0.72, 0.72) &&
    shouldAcceptCliffNeighbor(0.9, 0.08, 0.5, 0.48);
  const outerTipDiscarded =
    isStretchedOuterCliffTriangle(0.0, 0.01) &&
    isStretchedOuterCliffTriangle(0.0, 0.5) &&
    !isStretchedOuterCliffTriangle(1.0, 0.0) &&
    !isStretchedOuterCliffTriangle(0.5, 0.5) &&
    !isStretchedOuterCliffTriangle(0.0, 0.0) &&
    evalOuterCliffAlphaTs(0.0, 1.0, 0.85, 0.15) >= 0.99 &&
    wideSubjectInteriorProtected;
  const stretchedCliffUvSlope = computeJacobianUvDepthSlope(
    0.7 / 40,
    0.0,
    1 / (320 * 40),
    0.0,
    0.0,
    1 / (180 * 4),
  );
  const outerCliffTriangleAlpha = outerTipDiscarded
    ? Number(
        Math.max(
          evalOuterCliffAlphaTs(0.0, 0.5, 0.85, 0.15),
          evalOuterCliffAlphaTs(0.0, 0.8, 0.25, 0.15),
          computeTwoLayerStretchAlpha(0.15, 0.15, stretchedCliffUvSlope, 0.0, 0.01),
        ).toFixed(4),
      )
    : 1.0;
  // Moderate-overhang facades & steep elevated spires MUST remain opaque on Layer 1, while
  // steep-cliff Ring-2 background-plane bokeh fringes covered by Layer 0 inpainting MUST discard.
  const moderateOverhangPreserved =
    evalOuterCliffAlphaTs(0.0, 0.0, 0.35, 0.31, 0.35, 0.06, 0.75) >= 0.99 &&
    evalOuterCliffAlphaTs(0.0, 0.0, 0.35, 0.05, 0.35, 0.3, 1.0) >= 0.99 &&
    evalFgMemberAlphaTs(0.35, 0.31, 0.35, 0.08, 0.096) >= 0.99;
  const bgHaloGhostLeakAlpha = Number(
    Math.max(
      evalOuterCliffAlphaTs(0.0, 0.0, 0.15, 0.15, 0.15, 0.7, 0.96),
      evalOuterCliffAlphaTs(0.0, 0.0, 0.22, 0.15, 0.15, 0.7, 0.96),
    ).toFixed(4),
  );
  // Isolated 1px foreground confetti speckle surrounded by background sub-samples must vanish.
  const confettiIslandAlpha = Number(
    computeRgssSilhouetteCoverage(
      0.85,
      0.85,
      [0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15],
      2.0,
      0.7,
      0.65,
    ).toFixed(4),
  );

  // Sample a steep 0.85 -> 0.15 person outline (spanning 1.5 display pixels) across 1px steps
  // and verify sub-pixel coverage produces a silky 2px+ anti-aliased ramp.
  const depthAt = (x: number): number => {
    const t = Math.max(0, Math.min(1, (x - 1.0) / 1.5));
    return 0.85 * (1 - t) + 0.15 * t;
  };
  const alphas: number[] = [];
  for (let x = 0; x <= 5; x++) {
    const dC = depthAt(x);
    const subs: [number, number, number, number] = [
      depthAt(x + 0.3),
      depthAt(x - 0.3),
      depthAt(x + 0.78),
      depthAt(x - 0.78),
    ];
    const localFw = Math.abs(depthAt(x + 0.5) - depthAt(x - 0.5));
    alphas.push(computeRgssSilhouetteCoverage(0.85, dC, subs, 1.5, 0.6, localFw));
  }
  let maxSinglePixelAlphaStep = 0;
  let intermediateAaSamples = 0;
  for (let i = 0; i < alphas.length; i++) {
    if (alphas[i] > 0.1 && alphas[i] < 0.9) {
      intermediateAaSamples++;
    }
    if (i > 0) {
      maxSinglePixelAlphaStep = Math.max(maxSinglePixelAlphaStep, Math.abs(alphas[i] - alphas[i - 1]));
    }
  }
  maxSinglePixelAlphaStep = Number(maxSinglePixelAlphaStep.toFixed(3));

  // 2-Pass BG_INPAINT_FRAG disocclusion quality audit on a realistic 96x54 foreground-over-midground
  // scene (red-orange jacket d=0.85 over mid-depth teal wall d=0.38 with far white window d=0.08):
  // catches both Pass-1 propagation blockage and mid-depth background rejection!
  const iw = 96;
  const ih = 54;
  const inRgb = new Float32Array(iw * ih * 3);
  const inGR = new Float32Array(iw * ih);
  const inGB = new Float32Array(iw * ih);
  const inGA = new Float32Array(iw * ih);
  for (let y = 0; y < ih; y++) {
    for (let x = 0; x < iw; x++) {
      const idx = y * iw + x;
      const isFg = x >= 20 && x <= 62 && y >= 8 && y <= 50;
      const isWin = x >= 76;
      inGR[idx] = isFg ? 0.85 : isWin ? 0.08 : 0.38;
      inGB[idx] = x >= 46 || isWin ? 0.08 : 0.38;
      inGA[idx] = isFg ? 1.0 : 0.0;
      const c = isFg ? [235, 70, 35] : isWin ? [220, 220, 230] : [40, 150, 165];
      inRgb[idx * 3] = c[0];
      inRgb[idx * 3 + 1] = c[1];
      inRgb[idx * 3 + 2] = c[2];
    }
  }
  const inpainted = simulateBgInpaint2Pass(inRgb, inGR, inGB, inGA, iw, ih);
  let bleedPx = 0;
  let bgMaeSum = 0;
  let inpaintN = 0;
  for (let y = 16; y <= 44; y++) {
    for (let x = 20; x <= 62; x++) {
      const idx = (y * iw + x) * 4;
      const r = inpainted[idx];
      const g = inpainted[idx + 1];
      const b = inpainted[idx + 2];
      const distFg = Math.abs(r - 235) + Math.abs(g - 70) + Math.abs(b - 35);
      const distBg = Math.abs(r - 40) + Math.abs(g - 150) + Math.abs(b - 165);
      if (distFg < distBg) bleedPx++;
      bgMaeSum += distBg / 3;
      inpaintN++;
    }
  }
  const inpaintFgBleedFrac = Number((bleedPx / Math.max(1, inpaintN)).toFixed(4));
  const inpaintBgMaeU8 = Number((bgMaeSum / Math.max(1, inpaintN)).toFixed(2));

  // Multi-object background transition test (bright wall -> dark patron -> window): catches
  // concentric onion-skin stepping bands & outer silhouette seams inside disocclusion strips!
  const bw = 256;
  const bh = 32;
  const bRgb = new Float32Array(bw * bh * 3);
  const bGR = new Float32Array(bw * bh);
  const bGB = new Float32Array(bw * bh);
  const bGA = new Float32Array(bw * bh);
  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++) {
      const idx = y * bw + x;
      const isFg = x >= 106 && x < 150;
      let c: [number, number, number];
      if (isFg) {
        c = [18, 24, 42];
        bGR[idx] = 0.88;
        bGB[idx] = x > 128 ? 0.08 : 0.35;
        bGA[idx] = 1.0;
      } else if (x < 106) {
        c = x < 94 ? [60, 40, 25] : x < 101 ? [240, 210, 150] : [145, 105, 70];
        bGR[idx] = 0.35;
        bGB[idx] = 0.35;
        bGA[idx] = 0.0;
      } else {
        c = x < 157 ? [210, 195, 175] : x < 172 ? [45, 65, 95] : [235, 230, 220];
        bGR[idx] = x < 172 ? 0.38 : 0.08;
        bGB[idx] = 0.08;
        bGA[idx] = 0.0;
      }
      bRgb[idx * 3] = c[0];
      bRgb[idx * 3 + 1] = c[1];
      bRgb[idx * 3 + 2] = c[2];
    }
  }
  const bOut = simulateBgInpaint2Pass(bRgb, bGR, bGB, bGA, bw, bh);
  const midRow = 16;
  const seamL = Math.abs(bOut[(midRow * bw + 106) * 4] - bOut[(midRow * bw + 105) * 4]);
  const seamR = Math.abs(bOut[(midRow * bw + 149) * 4] - bOut[(midRow * bw + 150) * 4]);
  let maxBandStep = 0;
  for (let x = 106; x < 119; x++) {
    maxBandStep = Math.max(
      maxBandStep,
      Math.abs(bOut[(midRow * bw + x + 1) * 4] - bOut[(midRow * bw + x) * 4]),
    );
  }
  for (let x = 136; x < 149; x++) {
    maxBandStep = Math.max(
      maxBandStep,
      Math.abs(bOut[(midRow * bw + x + 1) * 4] - bOut[(midRow * bw + x) * 4]),
    );
  }
  const inpaintSeamU8 = Number(Math.max(seamL, seamR).toFixed(2));
  const inpaintOnionBandingStepU8 = Number(maxBandStep.toFixed(2));

  // 3-plane nested occlusion audit (Near A d=0.92 over Mid B d=0.55 over Far C d=0.08):
  // Tests whether A's disocclusion zone over B cleanly sources B's interior pixels even
  // though B itself has fgMask=1.0 because B overhangs C, without leaking A or C.
  const nRgb = new Float32Array(iw * ih * 3);
  const nGR = new Float32Array(iw * ih);
  const nGB = new Float32Array(iw * ih);
  const nGA = new Float32Array(iw * ih);
  const nGG = new Float32Array(iw * ih);
  for (let y = 0; y < ih; y++) {
    for (let x = 0; x < iw; x++) {
      const idx = y * iw + x;
      const inBandY = y >= 8 && y <= 50;
      const isA = inBandY && x >= 52 && x <= 74;
      const isB = inBandY && x >= 20 && x <= 51;
      let c: [number, number, number] = [40, 90, 210];
      let gr = 0.08;
      let gb = 0.08;
      let ga = 0.0;
      let gg = 0.0;
      if (isA) {
        c = [230, 65, 45];
        gr = 0.92;
        gb = x <= 60 ? 0.55 : 0.08;
        ga = 1.0;
        gg = x <= 53 ? 0.37 : x >= 73 ? 0.84 : 0.0;
      } else if (isB) {
        c = [40, 175, 95];
        gr = 0.55;
        gb = 0.08;
        ga = 1.0;
        gg = x <= 21 ? 0.47 : x >= 50 ? 0.37 : 0.0;
      }
      nGR[idx] = gr;
      nGB[idx] = gb;
      nGA[idx] = ga;
      nGG[idx] = gg;
      nRgb[idx * 3] = c[0];
      nRgb[idx * 3 + 1] = c[1];
      nRgb[idx * 3 + 2] = c[2];
    }
  }
  const nOut = simulateBgInpaint2Pass(nRgb, nGR, nGB, nGA, iw, ih, nGG);
  let nestedMaeSum = 0;
  let nestedBleed = 0;
  let nestedCnt = 0;
  for (let y = 16; y <= 42; y++) {
    for (let x = 52; x <= 58; x++) {
      const idx = (y * iw + x) * 4;
      const r = nOut[idx];
      const g = nOut[idx + 1];
      const b = nOut[idx + 2];
      const dMid = Math.abs(r - 40) + Math.abs(g - 175) + Math.abs(b - 95);
      const dFg = Math.abs(r - 230) + Math.abs(g - 65) + Math.abs(b - 45);
      nestedMaeSum += dMid / 3;
      if (dFg < dMid) nestedBleed++;
      nestedCnt++;
    }
  }
  const nested3PlaneMidFillMaeU8 = Number((nestedMaeSum / Math.max(1, nestedCnt)).toFixed(2));
  const nested3PlaneFgBleedFrac = Number((nestedBleed / Math.max(1, nestedCnt)).toFixed(4));
  const nested3PlaneMidCliffAlpha = Number(
    Math.max(
      evalFgMemberAlphaTs(0.08, 0.08, 0.55, 0.47, 0.12),
      evalFgMemberAlphaTs(0.55, 0.08, 0.92, 0.37, 0.12),
    ).toFixed(4),
  );

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (smoothFaceAlpha < 0.99) {
    issues.push(`Smooth interior face alpha (${smoothFaceAlpha}) dropped below 0.99`);
  }
  if (cliffStretchAlpha > 0.02) {
    issues.push(`Stretched cliff triangle alpha (${cliffStretchAlpha}) leaked > 0.02`);
  }
  if (fgOverMidgroundAlpha > 0.02) {
    issues.push(`Foreground-over-midground overhang alpha (${fgOverMidgroundAlpha}) leaked > 0.02`);
  }
  if (plungeStretchAlpha > 0.02) {
    issues.push(`Downward-plunge stretched cliff alpha (${plungeStretchAlpha}) leaked > 0.02`);
  }
  if (outerCliffTriangleAlpha > 0.01) {
    issues.push(`Outer stretched cliff tip alpha (${outerCliffTriangleAlpha}) leaked > 0.01`);
  }
  if (!moderateOverhangPreserved) {
    issues.push('Layer 1 discarded moderate-overhang foreground edge (d=0.35, bg=0.31)');
  }
  if (bgHaloGhostLeakAlpha > 0.01) {
    issues.push(`Layer 1 Ring-2 bokeh halo ghost pixel (${bgHaloGhostLeakAlpha}) leaked > 0.01`);
  }
  if (confettiIslandAlpha > 0.05) {
    issues.push(`Isolated 1px confetti island alpha (${confettiIslandAlpha}) survived > 0.05`);
  }
  if (maxSinglePixelAlphaStep > 0.62) {
    issues.push(`Steep outline collapsed into hard 1px step (maxStep=${maxSinglePixelAlphaStep} > 0.62)`);
  }
  if (intermediateAaSamples < 2) {
    issues.push(`Too few intermediate sub-pixel AA samples across cliff (${intermediateAaSamples} < 2)`);
  }
  if (inpaintFgBleedFrac > 0.01) {
    issues.push(`BG disocclusion inpainting leaked foreground color (${inpaintFgBleedFrac} > 0.01)`);
  }
  if (inpaintBgMaeU8 > 5.0) {
    issues.push(`BG disocclusion inpainting mid-depth accuracy error (${inpaintBgMaeU8} u8 > 5.0)`);
  }
  if (inpaintSeamU8 > 4.0) {
    issues.push(`BG disocclusion boundary seam jump too large (${inpaintSeamU8} u8 > 4.0)`);
  }
  if (inpaintOnionBandingStepU8 > 4.0) {
    issues.push(`BG disocclusion concentric onion-skin banding step (${inpaintOnionBandingStepU8} u8 > 4.0)`);
  }
  if (nested3PlaneMidFillMaeU8 > 8.0) {
    issues.push(`3-plane nested disocclusion failed over midground (${nested3PlaneMidFillMaeU8} u8 > 8.0)`);
  }
  if (nested3PlaneFgBleedFrac > 0.01) {
    issues.push(`3-plane nested disocclusion leaked occluder color (${nested3PlaneFgBleedFrac} > 0.01)`);
  }
  if (nested3PlaneMidCliffAlpha > 0.01) {
    issues.push(`3-plane nested midground-cliff alpha leaked (${nested3PlaneMidCliffAlpha} > 0.01)`);
  }

  let score = 100;
  if (smoothFaceAlpha < 0.99) score -= 25;
  if (cliffStretchAlpha > 0.02) score -= 20;
  if (fgOverMidgroundAlpha > 0.02) score -= 25;
  if (plungeStretchAlpha > 0.02) score -= 20;
  if (outerCliffTriangleAlpha > 0.01) score -= 30;
  if (!moderateOverhangPreserved) score -= 25;
  if (bgHaloGhostLeakAlpha > 0.01) score -= 25;
  score -= Math.min(25, Math.max(0, confettiIslandAlpha - 0.02) * 120);
  score -= Math.min(25, Math.max(0, maxSinglePixelAlphaStep - 0.55) * 90);
  if (intermediateAaSamples < 2) score -= 25;
  score -= Math.min(25, inpaintFgBleedFrac * 200);
  score -= Math.min(25, Math.max(0, inpaintBgMaeU8 - 5.0) * 1.5);
  score -= Math.min(20, Math.max(0, inpaintSeamU8 - 4.0) * 1.5);
  score -= Math.min(20, Math.max(0, inpaintOnionBandingStepU8 - 4.0) * 1.5);
  score -= Math.min(25, Math.max(0, nested3PlaneMidFillMaeU8 - 8.0) * 0.8);
  score -= Math.min(20, nested3PlaneFgBleedFrac * 200);
  if (nested3PlaneMidCliffAlpha > 0.01) score -= 20;

  const headroomScore = clampScore(
    headroomRamp(maxSinglePixelAlphaStep, 0.65, 0.35) * 0.2 +
      headroomRamp(intermediateAaSamples, 1, 4) * 0.15 +
      headroomRamp(inpaintBgMaeU8, 12.0, 0.0) * 0.2 +
      headroomRamp(Math.max(inpaintSeamU8, inpaintOnionBandingStepU8), 16.0, 0.0) * 0.1 +
      headroomRamp(nested3PlaneMidFillMaeU8, 25.0, 0.0) * 0.15 +
      (smoothFaceAlpha >= 0.99 &&
      cliffStretchAlpha <= 0.01 &&
      fgOverMidgroundAlpha <= 0.01 &&
      plungeStretchAlpha <= 0.01 &&
      outerCliffTriangleAlpha <= 0.01 &&
      moderateOverhangPreserved &&
      bgHaloGhostLeakAlpha <= 0.01 &&
      inpaintFgBleedFrac <= 0.005 &&
      nested3PlaneFgBleedFrac <= 0.005 &&
      nested3PlaneMidCliffAlpha <= 0.01
        ? 20
        : 0),
  );

  return {
    name: 'Silhouette Sub-Pixel Anti-Aliasing & Disocclusion',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      smoothFaceAlpha,
      cliffStretchAlpha,
      fgOverMidgroundAlpha,
      plungeStretchAlpha,
      outerCliffTriangleAlpha,
      moderateOverhangPreserved,
      bgHaloGhostLeakAlpha,
      confettiIslandAlpha,
      maxSinglePixelAlphaStep,
      intermediateAaSamples,
      inpaintFgBleedFrac,
      inpaintBgMaeU8,
      inpaintSeamU8,
      inpaintOnionBandingStepU8,
      nested3PlaneMidFillMaeU8,
      nested3PlaneFgBleedFrac,
      nested3PlaneMidCliffAlpha,
    },
    issues,
  };
}

function rgbPsnr(a: Uint8Array, b: Uint8Array): number {
  let mse = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    mse += d * d;
  }
  const avg = mse / Math.max(1, a.length);
  return avg <= 1e-6 ? 60 : 10 * Math.log10((255 * 255) / avg);
}

function areaDownsampleRgb(
  src: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Uint8Array {
  const out = new Uint8Array(dstW * dstH * 3);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy0 = Math.floor(y * scaleY);
    const sy1 = Math.min(srcH, Math.max(sy0 + 1, Math.ceil((y + 1) * scaleY)));
    for (let x = 0; x < dstW; x++) {
      const sx0 = Math.floor(x * scaleX);
      const sx1 = Math.min(srcW, Math.max(sx0 + 1, Math.ceil((x + 1) * scaleX)));
      let r = 0;
      let g = 0;
      let b = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        for (let sx = sx0; sx < sx1; sx++) {
          const idx = (sy * srcW + sx) * 3;
          r += src[idx];
          g += src[idx + 1];
          b += src[idx + 2];
          cnt++;
        }
      }
      const di = (y * dstW + x) * 3;
      out[di] = Math.round(r / cnt);
      out[di + 1] = Math.round(g / cnt);
      out[di + 2] = Math.round(b / cnt);
    }
  }
  return out;
}

export function evaluateVideoUpscalingQuality(): EvalCategories['videoUpscalingQuality'] {
  // Synthesize a 1080p-equivalent ground-truth reference patch (192x108) containing
  // diagonal silhouettes, architectural stripes, smooth gradients, and bright highlights.
  const gt1080W = 192;
  const gt1080H = 108;
  const gt1080 = new Uint8Array(gt1080W * gt1080H * 3);
  for (let y = 0; y < gt1080H; y++) {
    for (let x = 0; x < gt1080W; x++) {
      const ny = y / gt1080H;
      let r = 34 + ny * 90;
      let g = 48 + ny * 72;
      let b = 72 + (1 - ny) * 110;
      // Soft anti-aliased diagonal foreground silhouette
      const diag = x - (38 + y * 0.52);
      const diagMask = Math.max(0, Math.min(1, diag / 2.2)) * Math.max(0, Math.min(1, (64 - diag) / 2.2));
      if (diagMask > 0 && y > 12 && y < 98) {
        const faceR = 186 + Math.sin(x * 0.35 + y * 0.2) * 24;
        const faceG = 140 + Math.cos(x * 0.28 - y * 0.32) * 20;
        const faceB = 116 + Math.sin(x * 0.42 + y * 0.42) * 18;
        r = r * (1 - diagMask) + faceR * diagMask;
        g = g * (1 - diagMask) + faceG * diagMask;
        b = b * (1 - diagMask) + faceB * diagMask;
      }
      // Realistic architectural stone flutes & foliage texture on right half
      if (x >= 112 && x < 180 && y >= 14 && y < 96) {
        const flute = 0.5 + 0.5 * Math.sin((x - 112) * 0.52);
        const detail = 0.5 + 0.5 * Math.sin(x * 0.65 + y * 0.55) * Math.cos(y * 0.48);
        r = 74 + flute * 112 + detail * 28;
        g = 82 + flute * 104 + detail * 26;
        b = 94 + flute * 96 + detail * 22;
      }
      // Specular highlight circle near top-left to test highlight anti-clipping
      if (Math.hypot(x - 28, y - 24) < 9) {
        r = 250;
        g = 248;
        b = 244;
      }
      const i = (y * gt1080W + x) * 3;
      gt1080[i] = Math.max(0, Math.min(255, Math.round(r)));
      gt1080[i + 1] = Math.max(0, Math.min(255, Math.round(g)));
      gt1080[i + 2] = Math.max(0, Math.min(255, Math.round(b)));
    }
  }

  // Exact 480p -> 720p (1.5x) and 480p -> 1080p (2.25x) scale ratios
  const src480W = 85;
  const src480H = 48;
  const gt720W = 128;
  const gt720H = 72;
  const gt720 = areaDownsampleRgb(gt1080, gt1080W, gt1080H, gt720W, gt720H);
  const src480 = areaDownsampleRgb(gt1080, gt1080W, gt1080H, src480W, src480H);

  // Compare live 2-pass WebGL2 Catmull-Rom + RCAS upscaler against SR-off bilinear baseline.
  const base720 = applyGpuEasuRcasFilter(src480, src480W, src480H, gt720W, gt720H, 0);
  const sr720 = applyGpuFsr2PassFilter(src480, src480W, src480H, gt720W, gt720H, 0.5);
  const base1080 = applyGpuEasuRcasFilter(src480, src480W, src480H, gt1080W, gt1080H, 0);
  const sr1080 = applyGpuFsr2PassFilter(src480, src480W, src480H, gt1080W, gt1080H, 0.5);

  const psnr720DeltaDb = Number((rgbPsnr(sr720, gt720) - rgbPsnr(base720, gt720)).toFixed(3));
  const psnr1080DeltaDb = Number((rgbPsnr(sr1080, gt1080) - rgbPsnr(base1080, gt1080)).toFixed(3));

  const lumaOf = (buf: Uint8Array, w: number, x: number, y: number): number => {
    const i = (y * w + x) * 3;
    return buf[i] * 0.299 + buf[i + 1] * 0.587 + buf[i + 2] * 0.114;
  };
  let gradBaseSum = 0;
  let gradSrSum = 0;
  let overshootCount = 0;
  let lumBaseSum = 0;
  let lumSrSum = 0;
  let pxCount = 0;
  for (let y = 2; y < gt1080H - 2; y++) {
    for (let x = 2; x < gt1080W - 2; x++) {
      const gxB =
        -lumaOf(base1080, gt1080W, x - 1, y - 1) +
        lumaOf(base1080, gt1080W, x + 1, y - 1) -
        2 * lumaOf(base1080, gt1080W, x - 1, y) +
        2 * lumaOf(base1080, gt1080W, x + 1, y) -
        lumaOf(base1080, gt1080W, x - 1, y + 1) +
        lumaOf(base1080, gt1080W, x + 1, y + 1);
      const gyB =
        -lumaOf(base1080, gt1080W, x - 1, y - 1) -
        2 * lumaOf(base1080, gt1080W, x, y - 1) -
        lumaOf(base1080, gt1080W, x + 1, y - 1) +
        lumaOf(base1080, gt1080W, x - 1, y + 1) +
        2 * lumaOf(base1080, gt1080W, x, y + 1) +
        lumaOf(base1080, gt1080W, x + 1, y + 1);
      const gxS =
        -lumaOf(sr1080, gt1080W, x - 1, y - 1) +
        lumaOf(sr1080, gt1080W, x + 1, y - 1) -
        2 * lumaOf(sr1080, gt1080W, x - 1, y) +
        2 * lumaOf(sr1080, gt1080W, x + 1, y) -
        lumaOf(sr1080, gt1080W, x - 1, y + 1) +
        lumaOf(sr1080, gt1080W, x + 1, y + 1);
      const gyS =
        -lumaOf(sr1080, gt1080W, x - 1, y - 1) -
        2 * lumaOf(sr1080, gt1080W, x, y - 1) -
        lumaOf(sr1080, gt1080W, x + 1, y - 1) +
        lumaOf(sr1080, gt1080W, x - 1, y + 1) +
        2 * lumaOf(sr1080, gt1080W, x, y + 1) +
        lumaOf(sr1080, gt1080W, x + 1, y + 1);
      gradBaseSum += Math.hypot(gxB, gyB);
      gradSrSum += Math.hypot(gxS, gyS);

      let minL = 255;
      let maxL = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const l = lumaOf(base1080, gt1080W, x + dx, y + dy);
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
        }
      }
      const lS = lumaOf(sr1080, gt1080W, x, y);
      const lB = lumaOf(base1080, gt1080W, x, y);
      if (lS < minL - 6 || lS > maxL + 6) {
        overshootCount++;
      }
      lumBaseSum += lB;
      lumSrSum += lS;
      pxCount++;
    }
  }

  const acuityGain1080 = Number((gradSrSum / Math.max(1e-3, gradBaseSum)).toFixed(4));
  const ringingOvershootFrac = Number((overshootCount / Math.max(1, pxCount)).toFixed(5));
  const colorBiasU8 = Number((Math.abs(lumSrSum - lumBaseSum) / Math.max(1, pxCount)).toFixed(3));

  // Optical VR upscaling resolution metrics:
  // 1) MTF contrast preservation & effective PPD recovery on the vertical architectural grating
  //    (x in [114..176], y in [20..90]) comparing SR vs bilinear baseline & native 1080p ground truth.
  const measureGratingMtf = (buf: Uint8Array): number => {
    let modSum = 0;
    let rows = 0;
    for (let y = 20; y < 90; y += 2) {
      let rowMin = 255;
      let rowMax = 0;
      for (let x = 114; x < 176; x++) {
        const l = lumaOf(buf, gt1080W, x, y);
        if (l < rowMin) rowMin = l;
        if (l > rowMax) rowMax = l;
      }
      modSum += (rowMax - rowMin) / Math.max(1, rowMax + rowMin);
      rows++;
    }
    return modSum / Math.max(1, rows);
  };
  const mtfGt = measureGratingMtf(gt1080);
  const mtfBase = measureGratingMtf(base1080);
  const mtfSr = measureGratingMtf(sr1080);
  const mtfGain1080 = Number((mtfSr / Math.max(1e-4, mtfBase)).toFixed(4));
  const effectivePpdRatio = Number(Math.min(1, mtfSr / Math.max(1e-4, mtfGt)).toFixed(4));

  // 2) Sub-pixel phase-shift temporal shimmer: shift the 1080p reference by 1 display px
  //    (~0.44 source pixels at 480p, simulating HMD head micro-motion), re-downsample and
  //    upscale, then measure aligned luma oscillation ratio vs bilinear baseline.
  const gt1080Shift = new Uint8Array(gt1080.length);
  for (let y = 0; y < gt1080H; y++) {
    for (let x = 0; x < gt1080W; x++) {
      const sx = Math.min(gt1080W - 1, x + 1);
      const srcIdx = (y * gt1080W + sx) * 3;
      const dstIdx = (y * gt1080W + x) * 3;
      gt1080Shift[dstIdx] = gt1080[srcIdx];
      gt1080Shift[dstIdx + 1] = gt1080[srcIdx + 1];
      gt1080Shift[dstIdx + 2] = gt1080[srcIdx + 2];
    }
  }
  const src480Shift = areaDownsampleRgb(gt1080Shift, gt1080W, gt1080H, src480W, src480H);
  const base1080Shift = applyGpuEasuRcasFilter(src480Shift, src480W, src480H, gt1080W, gt1080H, 0);
  const sr1080Shift = applyGpuFsr2PassFilter(src480Shift, src480W, src480H, gt1080W, gt1080H, 0.5);
  let shimmerBaseSum = 0;
  let shimmerSrSum = 0;
  let shimmerN = 0;
  for (let y = 4; y < gt1080H - 4; y++) {
    for (let x = 4; x < gt1080W - 5; x++) {
      shimmerBaseSum += Math.abs(lumaOf(base1080, gt1080W, x + 1, y) - lumaOf(base1080Shift, gt1080W, x, y));
      shimmerSrSum += Math.abs(lumaOf(sr1080, gt1080W, x + 1, y) - lumaOf(sr1080Shift, gt1080W, x, y));
      shimmerN++;
    }
  }
  const temporalShimmerRatio = Number(
    (shimmerSrSum / Math.max(1e-3, shimmerBaseSum + shimmerN * 1e-4)).toFixed(4),
  );

  // 3) SGSR-inspired low-end single-pass spatial upscaling check (zero intermediate FBO write/read):
  //    verifies mobile/low-end GPUs still get crisp acuity gain & zero ringing without Pass-1 FBO cost.
  const lowEnd1080 = applyLowEndSinglePassSgsrFilter(src480, src480W, src480H, gt1080W, gt1080H, 0.48);
  const lowEndSinglePassPsnrDeltaDb = Number(
    (rgbPsnr(lowEnd1080, gt1080) - rgbPsnr(base1080, gt1080)).toFixed(3),
  );
  let lowGradSum = 0;
  let lowOvershoot = 0;
  for (let y = 2; y < gt1080H - 2; y++) {
    for (let x = 2; x < gt1080W - 2; x++) {
      const gxL =
        -lumaOf(lowEnd1080, gt1080W, x - 1, y - 1) +
        lumaOf(lowEnd1080, gt1080W, x + 1, y - 1) -
        2 * lumaOf(lowEnd1080, gt1080W, x - 1, y) +
        2 * lumaOf(lowEnd1080, gt1080W, x + 1, y) -
        lumaOf(lowEnd1080, gt1080W, x - 1, y + 1) +
        lumaOf(lowEnd1080, gt1080W, x + 1, y + 1);
      const gyL =
        -lumaOf(lowEnd1080, gt1080W, x - 1, y - 1) -
        2 * lumaOf(lowEnd1080, gt1080W, x, y - 1) -
        lumaOf(lowEnd1080, gt1080W, x + 1, y - 1) +
        lumaOf(lowEnd1080, gt1080W, x - 1, y + 1) +
        2 * lumaOf(lowEnd1080, gt1080W, x, y + 1) +
        lumaOf(lowEnd1080, gt1080W, x + 1, y + 1);
      lowGradSum += Math.hypot(gxL, gyL);
      let minL = 255;
      let maxL = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const l = lumaOf(base1080, gt1080W, x + dx, y + dy);
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
        }
      }
      const lL = lumaOf(lowEnd1080, gt1080W, x, y);
      if (lL < minL - 6 || lL > maxL + 6) {
        lowOvershoot++;
      }
    }
  }
  const lowEndSinglePassAcuityGain = Number((lowGradSum / Math.max(1e-3, gradBaseSum)).toFixed(4));
  const lowEndSinglePassRingingFrac = Number((lowOvershoot / Math.max(1, pxCount)).toFixed(5));

  // 4) Perceptual windowed SSIM (8x8 stride-4) delta against 1080p ground truth
  const measureRgbSsim = (bufA: Uint8Array, bufB: Uint8Array, w: number, h: number): number => {
    const win = 8;
    const step = 4;
    const winN = win * win;
    const c1 = 6.5025;
    const c2 = 58.5225;
    let sum = 0;
    let cnt = 0;
    for (let by = 2; by <= h - 2 - win; by += step) {
      for (let bx = 2; bx <= w - 2 - win; bx += step) {
        let sA = 0;
        let sB = 0;
        let sAA = 0;
        let sBB = 0;
        let sAB = 0;
        for (let dy = 0; dy < win; dy++) {
          for (let dx = 0; dx < win; dx++) {
            const la = lumaOf(bufA, w, bx + dx, by + dy);
            const lb = lumaOf(bufB, w, bx + dx, by + dy);
            sA += la;
            sB += lb;
            sAA += la * la;
            sBB += lb * lb;
            sAB += la * lb;
          }
        }
        const mA = sA / winN;
        const mB = sB / winN;
        const vA = Math.max(0, sAA / winN - mA * mA);
        const vB = Math.max(0, sBB / winN - mB * mB);
        const cv = sAB / winN - mA * mB;
        sum += ((2 * mA * mB + c1) * (2 * cv + c2)) / ((mA * mA + mB * mB + c1) * (vA + vB + c2));
        cnt++;
      }
    }
    return cnt > 0 ? sum / cnt : 1;
  };
  const ssim1080Delta = Number(
    (
      measureRgbSsim(sr1080, gt1080, gt1080W, gt1080H) - measureRgbSsim(base1080, gt1080, gt1080W, gt1080H)
    ).toFixed(5),
  );

  // 5) Diagonal silhouette staircasing & edge fidelity PSNR delta along y*0.52 contours
  let diagMseBase = 0;
  let diagMseSr = 0;
  let diagChCount = 0;
  for (let y = 14; y < 96; y++) {
    for (let x = 2; x < gt1080W - 2; x++) {
      const d = x - (38 + y * 0.52);
      if (Math.abs(d) <= 6 || Math.abs(d - 64) <= 6) {
        const i = (y * gt1080W + x) * 3;
        for (let ch = 0; ch < 3; ch++) {
          const eB = base1080[i + ch] - gt1080[i + ch];
          const eS = sr1080[i + ch] - gt1080[i + ch];
          diagMseBase += eB * eB;
          diagMseSr += eS * eS;
          diagChCount++;
        }
      }
    }
  }
  const mseToPsnr = (mseSum: number, n: number): number => {
    const mse = mseSum / Math.max(1, n);
    return mse <= 1e-6 ? 60 : 10 * Math.log10((255 * 255) / mse);
  };
  const diagEdgePsnrDeltaDb = Number(
    (mseToPsnr(diagMseSr, diagChCount) - mseToPsnr(diagMseBase, diagChCount)).toFixed(3),
  );

  // 6) Compressed/noisy 480p -> 1080p robustness (4x4 AC quantization + deterministic H.264 mosquito noise)
  const src480Compressed = new Uint8Array(src480.length);
  const bxCount = Math.ceil(src480W / 4);
  const byCount = Math.ceil(src480H / 4);
  const blockMean = new Float32Array(bxCount * byCount * 3);
  const blockCnt = new Uint16Array(bxCount * byCount);
  for (let y = 0; y < src480H; y++) {
    for (let x = 0; x < src480W; x++) {
      const bIdx = (y >> 2) * bxCount + (x >> 2);
      const si = (y * src480W + x) * 3;
      blockMean[bIdx * 3] += src480[si];
      blockMean[bIdx * 3 + 1] += src480[si + 1];
      blockMean[bIdx * 3 + 2] += src480[si + 2];
      blockCnt[bIdx]++;
    }
  }
  const qStep = 8;
  for (let y = 0; y < src480H; y++) {
    for (let x = 0; x < src480W; x++) {
      const bIdx = (y >> 2) * bxCount + (x >> 2);
      const cnt = Math.max(1, blockCnt[bIdx]);
      const si = (y * src480W + x) * 3;
      const hash = ((x * 73856093) ^ (y * 19349663) ^ 0x5bd1e995) >>> 0;
      const lumaNoise = (((hash & 0xff) / 255) * 2 - 1) * 3.5;
      for (let ch = 0; ch < 3; ch++) {
        const dc = blockMean[bIdx * 3 + ch] / cnt;
        const ac = src480[si + ch] - dc;
        const qAc = Math.round(ac / qStep) * qStep;
        const val = dc + qAc * 0.9 + lumaNoise;
        src480Compressed[si + ch] = Math.max(0, Math.min(255, Math.round(val)));
      }
    }
  }
  const base1080Comp = applyGpuEasuRcasFilter(src480Compressed, src480W, src480H, gt1080W, gt1080H, 0);
  const sr1080Comp = applyGpuFsr2PassFilter(src480Compressed, src480W, src480H, gt1080W, gt1080H, 0.5);
  const compressedPsnr1080DeltaDb = Number(
    (rgbPsnr(sr1080Comp, gt1080) - rgbPsnr(base1080Comp, gt1080)).toFixed(3),
  );
  let flatErrBase = 0;
  let flatErrSr = 0;
  let flatN = 0;
  for (let y = 42; y < 92; y++) {
    for (let x = 6; x <= 30; x++) {
      const lGt = lumaOf(gt1080, gt1080W, x, y);
      flatErrBase += Math.abs(lumaOf(base1080Comp, gt1080W, x, y) - lGt);
      flatErrSr += Math.abs(lumaOf(sr1080Comp, gt1080W, x, y) - lGt);
      flatN++;
    }
  }
  const flatNoiseAmplRatio = Number((flatErrSr / Math.max(1e-3, flatErrBase + flatN * 1e-4)).toFixed(4));

  // 7) Verify EASU & SCREEN_FRAG GLSL shader constants match SR_UPSCALER_CONSTANTS
  const U = SR_UPSCALER_CONSTANTS;
  const srShaderParity =
    [
      U.pass1KeysAlpha.toFixed(2),
      U.pass1NoiseSpanLo.toFixed(3),
      U.pass1NoiseSpanHi.toFixed(3),
      U.pass1NoiseDevMin.toFixed(2),
      U.pass1MidDevMax.toFixed(2),
    ].every((tok) => SPATIAL_EASU_FRAG_SOURCE.includes(tok)) &&
    [
      U.rcasLobeMin.toFixed(2),
      U.rcasStrengthGain.toFixed(2),
      U.rcasNoiseSpanLo.toFixed(3),
      U.rcasNoiseSpanHi.toFixed(3),
      U.rcasNoiseDepthBypassLo.toFixed(2),
      U.rcasNoiseDepthBypassHi.toFixed(2),
      U.rcasEdgeAttenMin.toFixed(2),
      U.rcasEdgeGradHi.toFixed(2),
      U.rcasEdgeGradLo.toFixed(2),
      U.mipBiasUpscaled.toFixed(2),
      U.upscaleMipThreshold.toFixed(2),
      U.lowEndDirectMipBias.toFixed(2),
      U.fastSrStepScale.toFixed(2),
      U.fastSrLobeScale.toFixed(2),
      U.fastSrLobeMax.toFixed(2),
      U.fastSrEdgeAttenMin.toFixed(2),
      U.tanUpscaleLo.toFixed(2),
      U.tanUpscaleHi.toFixed(2),
      U.tanEdgeFloor.toFixed(2),
      U.tanEdgeCeil.toFixed(2),
      U.tanStepScale.toFixed(2),
      U.tanDirBlend.toFixed(2),
    ].every((tok) => SPATIAL_SCREEN_FRAG_SOURCE.includes(tok));

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (psnr720DeltaDb < -0.25) {
    issues.push(`480p->720p PSNR regressed by ${psnr720DeltaDb} dB (< -0.25 dB)`);
  }
  if (psnr1080DeltaDb < -0.25) {
    issues.push(`480p->1080p PSNR regressed by ${psnr1080DeltaDb} dB (< -0.25 dB)`);
  }
  if (ssim1080Delta < 0.002) {
    issues.push(`480p->1080p SSIM delta (${ssim1080Delta}) < 0.002`);
  }
  if (diagEdgePsnrDeltaDb < 0.4) {
    issues.push(`Diagonal silhouette edge PSNR delta (${diagEdgePsnrDeltaDb} dB) < 0.4 dB`);
  }
  if (compressedPsnr1080DeltaDb < 0.25) {
    issues.push(`Compressed 480p->1080p PSNR delta (${compressedPsnr1080DeltaDb} dB) < 0.25 dB`);
  }
  if (flatNoiseAmplRatio > 1.12) {
    issues.push(`Flat compressed-area noise amplification (${flatNoiseAmplRatio}x) > 1.12x`);
  }
  if (acuityGain1080 < 1.04 || acuityGain1080 > 1.55) {
    issues.push(`480p->1080p acuity gain (${acuityGain1080}x) outside [1.04, 1.55]`);
  }
  if (mtfGain1080 < 1.02) {
    issues.push(`480p->1080p optical MTF gain (${mtfGain1080}x) < 1.02x`);
  }
  if (effectivePpdRatio < 0.72) {
    issues.push(`480p->1080p effective PPD ratio (${effectivePpdRatio}) < 0.72`);
  }
  if (temporalShimmerRatio > 1.45) {
    issues.push(`480p->1080p sub-pixel temporal shimmer ratio (${temporalShimmerRatio}x) > 1.45x`);
  }
  if (ringingOvershootFrac > 0.005) {
    issues.push(`480p->1080p anti-ringing overshoot (${(ringingOvershootFrac * 100).toFixed(2)}%) > 0.5%`);
  }
  if (colorBiasU8 > 0.8) {
    issues.push(`480p->1080p luminance bias (${colorBiasU8} u8) > 0.8`);
  }
  if (lowEndSinglePassPsnrDeltaDb < 0.1 || lowEndSinglePassAcuityGain < 1.04) {
    issues.push(
      `Low-end single-pass SGSR quality too weak ` +
        `(psnrDelta=${lowEndSinglePassPsnrDeltaDb}dB, acuity=${lowEndSinglePassAcuityGain}x)`,
    );
  }
  if (lowEndSinglePassRingingFrac > 0.002) {
    issues.push(
      `Low-end single-pass SGSR ringing (${(lowEndSinglePassRingingFrac * 100).toFixed(2)}%) > 0.2%`,
    );
  }
  if (!srShaderParity) {
    issues.push('EASU/SCREEN_FRAG GLSL upscaler constants drifted from SR_UPSCALER_CONSTANTS');
  }

  let score = 100;
  if (psnr720DeltaDb < -0.1) score -= Math.min(20, (-psnr720DeltaDb - 0.1) * 40);
  if (psnr1080DeltaDb < -0.1) score -= Math.min(20, (-psnr1080DeltaDb - 0.1) * 40);
  if (ssim1080Delta < 0.002) score -= Math.min(12, (0.002 - ssim1080Delta) * 2000);
  if (diagEdgePsnrDeltaDb < 0.4) score -= Math.min(12, (0.4 - diagEdgePsnrDeltaDb) * 20);
  if (compressedPsnr1080DeltaDb < 0.25) score -= Math.min(12, (0.25 - compressedPsnr1080DeltaDb) * 25);
  if (flatNoiseAmplRatio > 1.12) score -= Math.min(15, (flatNoiseAmplRatio - 1.12) * 80);
  if (acuityGain1080 < 1.04) score -= Math.min(30, (1.04 - acuityGain1080) * 500);
  if (acuityGain1080 > 1.55) score -= Math.min(25, (acuityGain1080 - 1.55) * 80);
  if (mtfGain1080 < 1.02) score -= Math.min(15, (1.02 - mtfGain1080) * 200);
  if (effectivePpdRatio < 0.72) score -= Math.min(15, (0.72 - effectivePpdRatio) * 100);
  if (temporalShimmerRatio > 1.25) score -= Math.min(20, (temporalShimmerRatio - 1.25) * 60);
  score -= Math.min(35, ringingOvershootFrac * 5000);
  score -= Math.min(15, Math.max(0, colorBiasU8 - 0.3) * 20);
  if (lowEndSinglePassPsnrDeltaDb < 0.1) score -= 12;
  if (lowEndSinglePassAcuityGain < 1.04) score -= 10;
  score -= Math.min(15, lowEndSinglePassRingingFrac * 5000);
  if (!srShaderParity) score -= 20;

  const headroomScore = clampScore(
    headroomRamp(psnr1080DeltaDb, 0.0, 2.5) * 0.14 +
      headroomRamp(ssim1080Delta, 0.002, 0.024) * 0.12 +
      headroomRamp(compressedPsnr1080DeltaDb, 0.25, 1.5) * 0.14 +
      headroomRamp(diagEdgePsnrDeltaDb, 0.4, 2.5) * 0.12 +
      headroomRamp(effectivePpdRatio, 0.65, 0.98) * 0.14 +
      headroomRamp(temporalShimmerRatio, 1.45, 0.96) * 0.12 +
      headroomRamp(flatNoiseAmplRatio, 1.12, 0.92) * 0.08 +
      headroomRamp(ringingOvershootFrac, 0.005, 0.0) * 0.06 +
      headroomRamp(lowEndSinglePassPsnrDeltaDb, 0.1, 1.5) * 0.08,
  );

  return {
    name: '480p -> 720p/1080p Upscaling Quality',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      psnr720DeltaDb,
      psnr1080DeltaDb,
      ssim1080Delta,
      diagEdgePsnrDeltaDb,
      compressedPsnr1080DeltaDb,
      flatNoiseAmplRatio,
      acuityGain1080,
      mtfGain1080,
      effectivePpdRatio,
      temporalShimmerRatio,
      ringingOvershootFrac,
      colorBiasU8,
      lowEndSinglePassPsnrDeltaDb,
      lowEndSinglePassAcuityGain,
      lowEndSinglePassRingingFrac,
      srShaderParity,
    },
    issues,
  };
}

export function evaluateLowEndDevicePerformance(): EvalCategories['lowEndDevicePerformance'] {
  const highTier = computeAdaptiveRenderTier({
    platform: 'linux',
    hardwareConcurrency: 12,
    maxTextureSize: 8192,
  });
  const lowTier = computeAdaptiveRenderTier({
    platform: 'android',
    hardwareConcurrency: 4,
    maxTextureSize: 4096,
  });
  const thermalTier = computeAdaptiveRenderTier({
    platform: 'linux',
    hardwareConcurrency: 8,
    maxTextureSize: 8192,
    avgFrameMs: 14.5,
    targetFrameMs: 11.1,
  });
  const highRoof = estimateRenderTierRoofline(highTier);
  const lowRoof = estimateRenderTierRoofline(lowTier);

  const lowEndVramMb = lowRoof.offscreenVramMb;
  const lowEndTexFetchSavingsRatio = Number(
    (highRoof.estimatedTexFetchesPerFrameM / Math.max(0.1, lowRoof.estimatedTexFetchesPerFrameM)).toFixed(2),
  );
  const lowEndSinglePassSr = lowTier.srPasses === 1;
  const lowEndLayer1Passes = lowTier.layer1Passes;
  const thermalDowngradeWorks = thermalTier.tier === 'low' || thermalTier.tier === 'balanced';

  // Measure real CPU full-pipeline latency for a 252x140 live video frame:
  // extractRgbU8 -> preSharpenRgbaInPlace -> rgbaToNchwFloat32 -> normalizeDepthMap -> unpackDepth16ToFloat32
  const w = 252;
  const h = 140;
  const count = w * h;
  const rgba = new Uint8ClampedArray(count * 4);
  const rawDepth = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    rgba[i * 4] = (i * 19) & 0xff;
    rgba[i * 4 + 1] = (i * 47) & 0xff;
    rgba[i * 4 + 2] = (i * 83) & 0xff;
    rgba[i * 4 + 3] = 255;
    rawDepth[i] = 15 + (i % w > 80 && i % w < 170 ? 75 : 0) + Math.sin(i * 0.07) * 2.5;
  }
  const rgbBuf = new Uint8Array(count * 3);
  const rgbStateBuf = new Uint8Array(count * 3);
  const nchwBuf = new Float32Array(count * 3);
  const depthU8Out = new Uint8Array(count);
  const depth16Out = new Uint8Array(count * 2);
  const smoothedOut = new Float32Array(count);
  const unpackedOut = new Float32Array(count);

  let state: TemporalDepthState | null = null;
  let zeroAllocSteadyState = false;
  const runNormalizeOnly = (): void => {
    const res = normalizeDepthMap(rawDepth, w, h, state, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: rgbBuf,
      outDepthU8: depthU8Out,
      outDepth16: depth16Out,
      outSmoothed: smoothedOut,
      outRgb: rgbStateBuf,
    });
    zeroAllocSteadyState =
      res.depthU8 === depthU8Out &&
      res.depth16 === depth16Out &&
      res.nextState.smoothed === smoothedOut &&
      res.nextState.rgb === rgbStateBuf;
    state = res.nextState;
  };
  const runOnce = (): void => {
    extractRgbU8(rgba, w, h, rgbBuf);
    preSharpenRgbaInPlace(rgba, w, h, 0.25);
    rgbaToNchwFloat32(rgba, w, h, nchwBuf);
    runNormalizeOnly();
    unpackDepth16ToFloat32(depth16Out, unpackedOut);
  };
  // Fixed unoptimized textbook 252x140 reference kernel (naive Math.pow/Math.exp S-curve shaping +
  // separable 2-pass Math.exp RGB-guided bilateral filter) run interleaved on the exact same
  // CPU/cache/frequency. Comparing production normalizeDepthMap (which additionally computes
  // quantiles, scene-cut detection, RGB-adaptive EMA, and 8/16-bit quantization) against this
  // naive reference yields a hardware- and CI-load-independent speedup metric.
  const refBufA = new Float32Array(count);
  const refBufB = new Float32Array(count);
  const runNaiveRef = (): number => {
    const invD = 1 / (0.048 * 0.048);
    const invC = 1 / (26 * 26 * 3);
    for (let i = 0; i < count; i++) {
      const n = Math.max(0, Math.min(1, (rawDepth[i] - 12) / 80));
      refBufA[i] = 0.65 * n ** 0.86 + 0.35 / (1 + Math.exp(-(n - 0.5) * 3.5));
    }
    for (let y = 0; y < h; y++) {
      const row = y * w;
      refBufB[row] = refBufA[row];
      refBufB[row + w - 1] = refBufA[row + w - 1];
      for (let x = 1; x < w - 1; x++) {
        const i = row + x;
        const c = refBufA[i];
        const l = refBufA[i - 1];
        const r = refBufA[i + 1];
        const oC = i * 3;
        const drL = rgbBuf[oC - 3] - rgbBuf[oC];
        const dgL = rgbBuf[oC - 2] - rgbBuf[oC + 1];
        const dbL = rgbBuf[oC - 1] - rgbBuf[oC + 2];
        const drR = rgbBuf[oC + 3] - rgbBuf[oC];
        const dgR = rgbBuf[oC + 4] - rgbBuf[oC + 1];
        const dbR = rgbBuf[oC + 5] - rgbBuf[oC + 2];
        const wl = Math.exp(-((l - c) * (l - c)) * invD - (drL * drL + dgL * dgL + dbL * dbL) * invC);
        const wr = Math.exp(-((r - c) * (r - c)) * invD - (drR * drR + dgR * dgR + dbR * dbR) * invC);
        refBufB[i] = (c * 2 + l * wl + r * wr) / (2 + wl + wr);
      }
    }
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const i = row + x;
        const c = refBufB[i];
        const u = refBufB[i - w];
        const d = refBufB[i + w];
        const oC = i * 3;
        const oU = (i - w) * 3;
        const oD = (i + w) * 3;
        const drU = rgbBuf[oU] - rgbBuf[oC];
        const dgU = rgbBuf[oU + 1] - rgbBuf[oC + 1];
        const dbU = rgbBuf[oU + 2] - rgbBuf[oC + 2];
        const drD = rgbBuf[oD] - rgbBuf[oC];
        const dgD = rgbBuf[oD + 1] - rgbBuf[oC + 1];
        const dbD = rgbBuf[oD + 2] - rgbBuf[oC + 2];
        const wu = Math.exp(-((u - c) * (u - c)) * invD - (drU * drU + dgU * dgU + dbU * dbU) * invC);
        const wd = Math.exp(-((d - c) * (d - c)) * invD - (drD * drD + dgD * dgD + dbD * dbD) * invC);
        refBufA[i] = (c * 2 + u * wu + d * wd) / (2 + wu + wd);
      }
    }
    return refBufA[count >> 1];
  };

  // Warm up V8 TurboFan cleanly for both kernels before timing interleaved pairs.
  // Because `normalizeDepthMap` has significantly larger bytecode than the compact naive reference,
  // run at least 48 warmup calls (or 80ms) so V8's background TurboFan compiler finishes tiering
  // up both functions deterministically even on busy 2-vCPU CI runners.
  const warmupStart = performance.now();
  for (let i = 0; i < 64; i++) {
    runOnce();
    runNormalizeOnly();
    runNaiveRef();
    if (i >= 32 && performance.now() - warmupStart >= 80) {
      break;
    }
  }
  const pipeSamples: number[] = [];
  const speedupSamples: number[] = [];
  let refSink = 0;
  for (let i = 0; i < 15; i++) {
    const t0 = performance.now();
    runOnce();
    pipeSamples.push(Math.max(0.001, performance.now() - t0));
    const tNorm0 = performance.now();
    runNormalizeOnly();
    const normMs = Math.max(0.001, performance.now() - tNorm0);
    const tRef0 = performance.now();
    refSink += runNaiveRef();
    const refMs = Math.max(0.001, performance.now() - tRef0);
    speedupSamples.push(refMs / normMs);
  }
  if (refSink === Number.NEGATIVE_INFINITY) {
    throw new Error('unreachable');
  }
  pipeSamples.sort((a, b) => a - b);
  speedupSamples.sort((a, b) => a - b);
  const cpuPipelineMs252 = Number(pipeSamples[Math.floor(pipeSamples.length * 0.5)].toFixed(3));
  const cpuSpeedupVsNaiveRef = Number(speedupSamples[Math.floor(speedupSamples.length * 0.5)].toFixed(2));

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (cpuSpeedupVsNaiveRef < 1.8) {
    issues.push(
      `252x140 CPU depth pipeline speedup vs naive ref too low (${cpuSpeedupVsNaiveRef}x < 1.8x; ` +
        `${cpuPipelineMs252} ms)`,
    );
  }
  if (!zeroAllocSteadyState) {
    issues.push(
      'normalizeDepthMap allocates fresh TypedArrays every frame instead of reusing output buffers',
    );
  }
  if (lowEndVramMb > 5.0) {
    issues.push(`Low-end offscreen VRAM footprint (${lowEndVramMb} MB) exceeds 5.0 MB budget`);
  }
  if (lowEndTexFetchSavingsRatio < 2.0) {
    issues.push(`Low-end GPU texture-fetch reduction (${lowEndTexFetchSavingsRatio}x) < 2.0x`);
  }
  if (!lowEndSinglePassSr) {
    issues.push('Low-end tier still runs 2-pass SR FBO instead of single-pass mobile upscaling');
  }
  if (lowEndLayer1Passes > 1) {
    issues.push('Low-end tier still runs 2-pass Layer 1 instead of 1-pass mobile silhouette draw');
  }
  if (!thermalDowngradeWorks) {
    issues.push('Dynamic frame-time thermal downgrade failed to step down tier when exceeding budget');
  }

  let score = 100;
  if (cpuSpeedupVsNaiveRef < 2.2) {
    score -= Math.min(25, (2.2 - cpuSpeedupVsNaiveRef) * 30);
  }
  if (!zeroAllocSteadyState) score -= 18;
  score -= Math.min(20, Math.max(0, lowEndVramMb - 4.5) * 4);
  if (lowEndTexFetchSavingsRatio < 2.0) {
    score -= Math.min(20, (2.0 - lowEndTexFetchSavingsRatio) * 20);
  }
  if (!lowEndSinglePassSr) score -= 12;
  if (lowEndLayer1Passes > 1) score -= 10;
  if (!thermalDowngradeWorks) score -= 10;

  const headroomScore = clampScore(
    headroomRamp(cpuSpeedupVsNaiveRef, 1.8, 5.0) * 0.35 +
      headroomRamp(lowEndVramMb, 5.0, 1.0) * 0.25 +
      headroomRamp(lowEndTexFetchSavingsRatio, 1.8, 3.5) * 0.25 +
      (zeroAllocSteadyState && lowEndSinglePassSr && thermalDowngradeWorks ? 15 : 0),
  );

  return {
    name: 'Low-End Device & Real-Time Performance Budget',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      cpuPipelineMs252,
      cpuSpeedupVsNaiveRef,
      zeroAllocSteadyState,
      lowEndVramMb,
      lowEndTexFetchSavingsRatio,
      lowEndSinglePassSr,
      lowEndLayer1Passes,
      thermalDowngradeWorks,
    },
    issues,
  };
}

/**
 * Gate 10: End-to-End People-in-Video 3D Volume & Focus Quality.
 * Synthesizes realistic medium-shot and close-up human video depth frames (background room,
 * midground furniture, person shoulders/torso, head/cheeks, and nose/hand peak), runs them
 * through production `normalizeDepthMap` -> `projectSpatialVertex` + `tuneFromDepthHistogram`,
 * and checks that people feel genuinely sculptural and volumetric (NOT flat cardboard cutouts)
 * with `FOCUS: POP` as the default focus category.
 */
type PeopleInVideo3dResult = SpatializerEvaluationReport['categories']['peopleInVideo3dFidelity'];

export function evaluatePeopleInVideo3dFidelity(): PeopleInVideo3dResult {
  const dist = DEFAULT_SETTINGS.screenDistance;
  const preset = DEFAULT_SETTINGS.depthPreset;
  const cfg = getDepthPresetConfig(preset);
  const bounds = applyVrComfortBounds({
    depthScale: DEFAULT_SETTINGS.depthScale,
    convergence: DEFAULT_SETTINGS.convergence,
    curvature: DEFAULT_SETTINGS.curvature,
    comfortMode: DEFAULT_SETTINGS.comfortMode,
  });
  const screenSize = computeComfortableScreenSize(16 / 9, dist);
  const effectiveDepth = computeXrEffectiveDepthScale(
    bounds.depthScale,
    dist,
    preset,
    DEFAULT_SETTINGS.comfortMode,
  );
  const defaultFocusCategory = classifyFocusCategory(bounds.convergence);

  // Build realistic 112x64 medium-shot person-in-video raw depth map:
  // - Background wall/room (~55% of frame): raw 10..28
  // - Midground floor/table (~18% of frame): raw 30..48
  // - Person torso/shoulders (~16% of frame): raw 58..70 (gradient across chest/shoulders)
  // - Person head/cheeks (~8% of frame): raw 72..82 (ellipsoid head curvature)
  // - Person nose/foreground hand (~3% of frame): raw 86..96
  const w = 112;
  const h = 64;
  const rawMedium = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ny = y / (h - 1);
    for (let x = 0; x < w; x++) {
      const nx = x / (w - 1);
      // Background wall gradient + midground floor in bottom third
      let d = 12 + ny * 14 + Math.abs(nx - 0.5) * 6;
      if (ny > 0.68) {
        d = 32 + ((ny - 0.68) / 0.32) * 16;
      }
      // Person torso (x in [0.34..0.66], y in [0.42..0.95]) with cylindrical shoulder/chest curvature
      const tx = (nx - 0.5) / 0.16;
      const ty = (ny - 0.68) / 0.27;
      if (tx * tx + ty * ty * 0.55 <= 1.0 && ny >= 0.42) {
        const chestCurve = Math.sqrt(Math.max(0, 1 - tx * tx));
        d = Math.max(d, 58 + chestCurve * 12);
      }
      // Person head (centered at 0.5, 0.28) with spherical cheek->nose relief
      const hx = (nx - 0.5) / 0.095;
      const hy = (ny - 0.28) / 0.14;
      const hr2 = hx * hx + hy * hy;
      if (hr2 <= 1.0) {
        const headSphere = Math.sqrt(Math.max(0, 1 - hr2));
        d = Math.max(d, 72 + headSphere * 22);
      }
      rawMedium[y * w + x] = d;
    }
  }

  const normMed = normalizeDepthMap(rawMedium, w, h, null, 0, {
    enhanceSubjects: true,
    motionAdaptive: true,
    spatialSmooth: true,
  });

  // Also synthesize a close-up portrait (~42% near pixels) to verify auto-tuner preserves POP focus.
  const rawClose = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ny = y / (h - 1);
    for (let x = 0; x < w; x++) {
      const nx = x / (w - 1);
      let d = 10 + ny * 12;
      const dx = (nx - 0.5) / 0.32;
      const dy = (ny - 0.52) / 0.46;
      const r2 = dx * dx + dy * dy;
      if (r2 <= 1.0) {
        d = 66 + Math.sqrt(Math.max(0, 1 - r2)) * 30;
      }
      rawClose[y * w + x] = d;
    }
  }
  const normClose = normalizeDepthMap(rawClose, w, h, null, 0, {
    enhanceSubjects: true,
    motionAdaptive: true,
    spatialSmooth: true,
  });

  const projectNorm = (normVal: number, u = 0.5, v = 0.45) =>
    projectSpatialVertex({
      u,
      v,
      rawDepth: normVal,
      screenWidth: screenSize.width,
      screenHeight: screenSize.height,
      screenDistance: dist,
      depthScale: effectiveDepth,
      convergence: bounds.convergence,
      curvature: bounds.curvature,
      popOutScale: bounds.popOutScale,
      edgeFeather: bounds.edgeFeather,
      depthContrast: cfg.depthContrast,
    });
  // perceptual local disparity contrast (Didyk SIGGRAPH 2011) on curved facial/body geometry:
  // Background wall (12,18), Shoulder (40,42), Chest (56,42), Cheek (47,18), Nose (56,18)
  const sampleLocalBoost = (px: number, py: number) => {
    const c = normMed.nextState.smoothed[py * w + px];
    let wSum = 1;
    let dSum = c;
    let maxDiff = 0;
    for (const [dx, dy] of [
      [-2, 0],
      [2, 0],
      [0, -2],
      [0, 2],
      [-3, -3],
      [3, -3],
      [-3, 3],
      [3, 3],
    ]) {
      const nx = Math.max(0, Math.min(w - 1, px + dx));
      const ny = Math.max(0, Math.min(h - 1, py + dy));
      const dn = normMed.nextState.smoothed[ny * w + nx];
      const dAbs = Math.abs(dn - c);
      maxDiff = Math.max(maxDiff, dAbs);
      const wCoh = Math.exp(-dAbs * 28);
      dSum += dn * wCoh;
      wSum += wCoh;
    }
    return computePerceptualLocalDepthBoost(c, dSum / wSum, maxDiff);
  };
  const bgWallN = normMed.nextState.smoothed[18 * w + 12];
  const shoulderN = sampleLocalBoost(40, 42);
  const chestN = sampleLocalBoost(56, 42);
  const cheekN = sampleLocalBoost(47, 18);
  const noseN = sampleLocalBoost(56, 18);

  const screenZ = -dist;
  const bgWallProj = projectNorm(bgWallN, 12 / w, 18 / h);
  const shoulderProj = projectNorm(shoulderN, 40 / w, 42 / h);
  const chestProj = projectNorm(chestN, 56 / w, 42 / h);
  const cheekProj = projectNorm(cheekN, 47 / w, 18 / h);
  const noseProj = projectNorm(noseN, 56 / w, 18 / h);

  const mediumShotTorsoPopMeters = Number((chestProj.z - screenZ).toFixed(4));
  const mediumShotHeadPopMeters = Number((cheekProj.z - screenZ).toFixed(4));
  const personBodyToFaceVolumeMeters = Number((noseProj.z - shoulderProj.z).toFixed(4));
  const personCheekToNoseMeters = Number((noseProj.z - cheekProj.z).toFixed(4));
  const personIntraBodyStereoArcmin = Number(
    ((vergenceDegAtZ(noseProj.z) - vergenceDegAtZ(shoulderProj.z)) * 60).toFixed(2),
  );
  // Academic perceptual stereo benchmarks:
  // - Didyk et al. (SIGGRAPH 2011): intra-face disparity contrast in JNDs (1 JND ≈ 1.0 arcmin at 1-2 cpd)
  // - Lang et al. (2014): cardboard roundness ratio (cheek-to-nose depth vs natural 0.14m roundness)
  // - Lang et al. (SIGGRAPH 2010): figure-ground stereo segregation ahead of background wall (arcmin)
  const faceDisparityJnd = Number(
    ((vergenceDegAtZ(noseProj.z) - vergenceDegAtZ(cheekProj.z)) * 60).toFixed(2),
  );
  const personCardboardRoundnessRatio = Number((personCheekToNoseMeters / 0.14).toFixed(3));
  const figureGroundSeparationArcmin = Number(
    ((vergenceDegAtZ(chestProj.z) - vergenceDegAtZ(bgWallProj.z)) * 60).toFixed(2),
  );
  // Zero planar leak + zero silhouette cliff halo invariant for local perceptual boost:
  const planarLeak = Math.abs(computePerceptualLocalDepthBoost(0.75, 0.75, 0.02) - 0.75);
  const cliffHaloLeak = Math.abs(computePerceptualLocalDepthBoost(0.75, 0.3, 0.45) - 0.75);
  const perceptualBoostPlanarLeak = Number(Math.max(planarLeak, cliffHaloLeak).toFixed(5));

  // Measure upper-face vs lower-torso stereo disparity slope retention (catches concave saturation!):
  // Compare d(1/Z) / dRaw across face (outer cheek -> nose) vs body (shoulder -> outer cheek).
  const rawShoulder = rawMedium[42 * w + 40];
  const rawCheek = rawMedium[18 * w + 47];
  const rawNose = rawMedium[18 * w + 56];
  const lowerSlope = (-1 / cheekProj.z - -1 / shoulderProj.z) / Math.max(1e-3, rawCheek - rawShoulder);
  const upperSlope = (-1 / noseProj.z - -1 / cheekProj.z) / Math.max(1e-3, rawNose - rawCheek);
  const personUpperSlopeRetention = Number((upperSlope / Math.max(1e-5, lowerSlope)).toFixed(3));

  const tuneMed = tuneFromDepthHistogram(normMed.depthU8, w, h);
  const tuneClose = tuneFromDepthHistogram(normClose.depthU8, w, h);
  const autoTunerPreservesPopFocus =
    classifyFocusCategory(tuneMed.convergence) === 'pop' &&
    classifyFocusCategory(tuneClose.convergence) === 'pop';

  // Prop + sky subject utilization audit (64x36): catches frames where a 5% corner prop
  // (raw 94..100) and background gradient (raw 10..25) squash a 22% medium-shot person
  // (raw 58..70) into the midground band instead of letting them pop cleanly ahead of HUD.
  const pw = 64;
  const ph = 36;
  const propRaw = new Float32Array(pw * ph);
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      let val = 10 + (15 * y) / (ph - 1);
      if (x >= 22 && x <= 41 && y >= 8 && y <= 32) {
        val = x >= 28 && x <= 35 && y >= 10 && y <= 17 ? 69 : 58;
      }
      if (x < 14 && y >= 28) {
        val = 94 + 6 * ((x + (y - 28)) / 21);
      }
      propRaw[y * pw + x] = val;
    }
  }
  const normProp = normalizeDepthMap(propRaw, pw, ph, null, 0, {
    enhanceSubjects: true,
    motionAdaptive: false,
    spatialSmooth: false,
  });
  const propHeadN = normProp.nextState.smoothed[13 * pw + 31];
  const propBaseN = normProp.nextState.smoothed[28 * pw + 1];
  const propPeakN = normProp.nextState.smoothed[35 * pw + 13];
  const projPropHead = projectNorm(propHeadN, 31 / pw, 13 / ph);
  const projPropBase = projectNorm(propBaseN, 1 / pw, 28 / ph);
  const projPropPeak = projectNorm(propPeakN, 13 / pw, 35 / ph);
  const propSkyPersonPopMeters = Number((projPropHead.z - screenZ).toFixed(4));
  const propSkySubjectUtilization = Number(
    (propSkyPersonPopMeters / Math.max(0.01, mediumShotHeadPopMeters)).toFixed(3),
  );
  const propPeakAheadOfPersonMeters = Number((projPropPeak.z - projPropHead.z).toFixed(4));
  const propInternalReliefMeters = Number((projPropPeak.z - projPropBase.z).toFixed(4));

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (defaultFocusCategory !== 'pop') {
    issues.push(
      `Default focus category is '${defaultFocusCategory}' (convergence=${bounds.convergence}), ` +
        `expected 'pop' (<= 0.45) for best 3D people relief`,
    );
  }
  if (mediumShotTorsoPopMeters < 0.48) {
    issues.push(
      `Medium-shot person torso pop-out (${mediumShotTorsoPopMeters.toFixed(3)}m < 0.48m) feels plain`,
    );
  }
  if (mediumShotHeadPopMeters < 0.72) {
    issues.push(
      `Medium-shot person head pop-out (${mediumShotHeadPopMeters.toFixed(3)}m < 0.72m) is too weak`,
    );
  }
  if (personBodyToFaceVolumeMeters < 0.34) {
    issues.push(
      `Person shoulder-to-nose 3D volume (${personBodyToFaceVolumeMeters.toFixed(3)}m < 0.34m) ` +
        'looks cardboard-flat',
    );
  }
  if (personCheekToNoseMeters < 0.095 || personCheekToNoseMeters > 0.195) {
    issues.push(
      `Person cheek-to-nose sculptural relief (${personCheekToNoseMeters.toFixed(3)}m) ` +
        'outside [0.095, 0.195]m natural anatomical zone',
    );
  }
  if (personIntraBodyStereoArcmin < 14.0 || personIntraBodyStereoArcmin > 62.0) {
    issues.push(
      `Person intra-body stereo disparity (${personIntraBodyStereoArcmin} arcmin) ` +
        'outside [14.0, 62.0] arcmin volumetric zone',
    );
  }
  if (personUpperSlopeRetention < 0.7) {
    issues.push(
      `Upper face depth slope squashed vs torso (${personUpperSlopeRetention} < 0.70 — concave flattening)`,
    );
  }
  if (faceDisparityJnd < 4.5) {
    issues.push(`Face disparity contrast (${faceDisparityJnd} JNDs < 4.5 JNDs — weak facial roundness)`);
  }
  if (personCardboardRoundnessRatio < 0.68) {
    issues.push(
      `Cardboard roundness ratio (${personCardboardRoundnessRatio} < 0.68 — cutout cardboarding risk)`,
    );
  }
  if (figureGroundSeparationArcmin < 18.0) {
    issues.push(`Figure-ground stereo separation (${figureGroundSeparationArcmin} arcmin < 18.0 arcmin)`);
  }
  if (perceptualBoostPlanarLeak > 0.001) {
    issues.push(`Perceptual local boost leaked onto flat plane or cliff (${perceptualBoostPlanarLeak})`);
  }
  if (!autoTunerPreservesPopFocus) {
    issues.push(
      `Scene auto-tuner drifts out of POP focus (med=${tuneMed.convergence}, close=${tuneClose.convergence})`,
    );
  }
  if (propSkyPersonPopMeters < 0.65) {
    issues.push(`Prop+sky subject pop (${propSkyPersonPopMeters.toFixed(3)}m < 0.65m — squashed by prop)`);
  }
  if (propSkySubjectUtilization < 0.65) {
    issues.push(`Prop+sky subject depth utilization (${propSkySubjectUtilization} < 0.65)`);
  }
  if (propPeakAheadOfPersonMeters < 0.12) {
    issues.push(
      `Foreground prop depth compressed against person (${propPeakAheadOfPersonMeters.toFixed(3)}m)`,
    );
  }
  if (propInternalReliefMeters < 0.015) {
    issues.push(`Foreground prop clipped flat (${propInternalReliefMeters.toFixed(4)}m < 0.015m)`);
  }

  let score = 100;
  if (defaultFocusCategory !== 'pop') score -= 22;
  score -= Math.min(20, Math.max(0, 0.48 - mediumShotTorsoPopMeters) * 70);
  score -= Math.min(15, Math.max(0, 0.72 - mediumShotHeadPopMeters) * 50);
  score -= Math.min(20, Math.max(0, 0.34 - personBodyToFaceVolumeMeters) * 80);
  score -= Math.min(18, Math.max(0, 0.095 - personCheekToNoseMeters) * 200);
  score -= Math.min(15, Math.max(0, personCheekToNoseMeters - 0.195) * 180);
  if (personIntraBodyStereoArcmin < 14.0) {
    score -= Math.min(18, (14.0 - personIntraBodyStereoArcmin) * 3.5);
  }
  if (personUpperSlopeRetention < 0.7) {
    score -= Math.min(15, (0.7 - personUpperSlopeRetention) * 50);
  }
  if (faceDisparityJnd < 4.5) score -= Math.min(15, (4.5 - faceDisparityJnd) * 5);
  if (personCardboardRoundnessRatio < 0.68) {
    score -= Math.min(15, (0.68 - personCardboardRoundnessRatio) * 50);
  }
  if (figureGroundSeparationArcmin < 18.0) {
    score -= Math.min(12, (18.0 - figureGroundSeparationArcmin) * 2);
  }
  if (perceptualBoostPlanarLeak > 0.001) score -= 15;
  if (!autoTunerPreservesPopFocus) score -= 12;
  score -= Math.min(20, Math.max(0, 0.65 - propSkyPersonPopMeters) * 60);
  if (propPeakAheadOfPersonMeters < 0.12) score -= 15;
  if (propInternalReliefMeters < 0.015) score -= 15;

  const headroomScore = clampScore(
    headroomRamp(personCardboardRoundnessRatio, 0.6, 1.0) * 0.2 +
      headroomRamp(personUpperSlopeRetention, 0.65, 1.0) * 0.2 +
      headroomRamp(faceDisparityJnd, 4.0, 9.0) * 0.2 +
      headroomRamp(figureGroundSeparationArcmin, 16.0, 42.0) * 0.2 +
      headroomRamp(propSkySubjectUtilization, 0.55, 0.9) * 0.2,
  );

  return {
    name: 'People-in-Video 3D Volume & Focus Quality',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      defaultFocusCategory,
      mediumShotTorsoPopMeters,
      mediumShotHeadPopMeters,
      personBodyToFaceVolumeMeters,
      personCheekToNoseMeters,
      personIntraBodyStereoArcmin,
      personUpperSlopeRetention,
      faceDisparityJnd,
      personCardboardRoundnessRatio,
      figureGroundSeparationArcmin,
      perceptualBoostPlanarLeak,
      autoTunerPreservesPopFocus,
      propSkyPersonPopMeters,
      propSkySubjectUtilization,
      propPeakAheadOfPersonMeters,
      propInternalReliefMeters,
    },
    issues,
  };
}

/**
 * Gate 11: Geometric Distortion & Stereo Linearity.
 * Measures true 2D retinal & geometric surface distortions visible in monocular & stereo VR:
 * 1. Foreground disparity linearity & C1 slope continuity across convergence (`maxSlope/minSlope`).
 * 2. Binocular straight-line bending (`maxPlanarLineBendDeg`) on tilted 3D planes crossing
 *    midground (`d = 0.12 -> 0.92`) viewed from L/R eyes (`±IPD/2`).
 * 3. Monocular 2D radial magnification bloat (`maxMonoRadialShiftDeg`) off-center across depth.
 * 4. Monocular off-axis straight-line shear (`maxMonoLineShearDeg`) on sloped walls/doors.
 * 5. Monocular curved-surface anisotropic squash/stretch (`maxMonoSurfaceAnisotropy`).
 * 6. Neural depth-jitter monocular surface swimming (`maxDepthJitterSwimArcmin`).
 * 7. True 2D retinal binocular Jacobian (`minBinocularJacobianStationary`, `...HeadSway`)
 *    computed directly from projected L/R coordinates across soft 2.4%-wide transitions.
 * 8. Frame-border edge-feather crease slope, Layer 1 cliff-lift fidelity, and planar S-curve RMS.
 */
type GeometricDistortionResult = SpatializerEvaluationReport['categories']['geometricDistortionFidelity'];

export function evaluateGeometricDistortionFidelity(): GeometricDistortionResult {
  const dist = DEFAULT_SETTINGS.screenDistance;
  const preset = DEFAULT_SETTINGS.depthPreset;
  const cfg = getDepthPresetConfig(preset);
  const bounds = applyVrComfortBounds({
    depthScale: DEFAULT_SETTINGS.depthScale,
    convergence: DEFAULT_SETTINGS.convergence,
    curvature: DEFAULT_SETTINGS.curvature,
    comfortMode: DEFAULT_SETTINGS.comfortMode,
  });
  const screenSize = computeComfortableScreenSize(16 / 9, dist);
  const effectiveDepth = computeXrEffectiveDepthScale(
    bounds.depthScale,
    dist,
    preset,
    DEFAULT_SETTINGS.comfortMode,
  );

  const projectAt = (u: number, v: number, rawDepth: number) =>
    projectSpatialVertex({
      u,
      v,
      rawDepth,
      screenWidth: screenSize.width,
      screenHeight: screenSize.height,
      screenDistance: dist,
      depthScale: effectiveDepth,
      convergence: bounds.convergence,
      curvature: bounds.curvature,
      popOutScale: bounds.popOutScale,
      edgeFeather: bounds.edgeFeather,
      depthContrast: cfg.depthContrast,
    });

  // 1. Foreground disparity linearity & C1 slope continuity across convergence
  const fgStart = Math.min(0.8, bounds.convergence + 0.05);
  const fgSteps = 12;
  let minFgSlope = Infinity;
  let maxFgSlope = 0;
  for (let i = 0; i < fgSteps; i++) {
    const d0 = fgStart + (i / fgSteps) * (0.98 - fgStart);
    const d1 = fgStart + ((i + 1) / fgSteps) * (0.98 - fgStart);
    const inv0 = -1 / projectAt(0.5, 0.5, d0).z;
    const inv1 = -1 / projectAt(0.5, 0.5, d1).z;
    const slope = (inv1 - inv0) / Math.max(1e-5, d1 - d0);
    if (slope > 0) {
      minFgSlope = Math.min(minFgSlope, slope);
      maxFgSlope = Math.max(maxFgSlope, slope);
    }
  }
  const disparityNonlinearityRatio = Number(
    (minFgSlope > 1e-6 && Number.isFinite(minFgSlope) ? maxFgSlope / minFgSlope : 99).toFixed(3),
  );
  const kEps = 0.005;
  const kMid = -1 / projectAt(0.5, 0.5, bounds.convergence).z;
  const kSlopeFg = (-1 / projectAt(0.5, 0.5, bounds.convergence + kEps).z - kMid) / kEps;
  const kSlopeBg = (kMid - -1 / projectAt(0.5, 0.5, bounds.convergence - kEps).z) / kEps;
  const convergenceSlopeKinkRatio = Number(
    (kSlopeFg > 1e-6 && kSlopeBg > 1e-6 ? Math.max(kSlopeFg / kSlopeBg, kSlopeBg / kSlopeFg) : 99).toFixed(3),
  );

  // 2. Full-depth binocular straight-line bending across floors/walls crossing convergence
  const measureLineBendDeg = (pts: Array<{ x: number; y: number; z: number }>, eyeX: number) => {
    const proj2d = pts.map((p) => {
      const dz = Math.max(0.25, -p.z);
      return { ax: (p.x - eyeX) / dz, ay: p.y / dz };
    });
    const a = proj2d[0];
    const b = proj2d[proj2d.length - 1];
    const vx = b.ax - a.ax;
    const vy = b.ay - a.ay;
    const vLen = Math.max(1e-6, Math.hypot(vx, vy));
    let maxDevRad = 0;
    for (let i = 1; i < proj2d.length - 1; i++) {
      const px = proj2d[i].ax - a.ax;
      const py = proj2d[i].ay - a.ay;
      const perp = Math.abs(px * vy - py * vx) / vLen;
      maxDevRad = Math.max(maxDevRad, perp);
    }
    return (maxDevRad * 180) / Math.PI;
  };

  const horizPlanePts = [];
  const vertPlanePts = [];
  for (let i = 0; i <= 20; i++) {
    const t = i / 20;
    const u = 0.1 + t * 0.8;
    const v = 0.1 + t * 0.8;
    const dTilted = 0.12 + t * 0.8;
    horizPlanePts.push(projectAt(u, 0.35, dTilted));
    vertPlanePts.push(projectAt(0.35, v, dTilted));
  }
  const halfIpd = HUMAN_IPD_METERS * 0.5;
  const maxPlanarLineBendDeg = Number(
    Math.max(
      measureLineBendDeg(horizPlanePts, -halfIpd),
      measureLineBendDeg(horizPlanePts, halfIpd),
      measureLineBendDeg(vertPlanePts, -halfIpd),
      measureLineBendDeg(vertPlanePts, halfIpd),
    ).toFixed(4),
  );

  // 3. Monocular 2D radial shift, line shear, curved-surface anisotropy & depth-jitter swimming
  const monoAngles = (p: { x: number; y: number; z: number }) => ({
    ax: Math.atan2(p.x, Math.max(0.25, -p.z)),
    ay: Math.atan2(p.y, Math.max(0.25, -p.z)),
  });
  let maxMonoRadialShiftRad = 0;
  for (const u of [0.15, 0.25, 0.75, 0.85]) {
    for (const v of [0.2, 0.5, 0.8]) {
      const refA = monoAngles(projectAt(u, v, bounds.convergence));
      for (const d of [0.05, 0.95]) {
        const curA = monoAngles(projectAt(u, v, d));
        maxMonoRadialShiftRad = Math.max(
          maxMonoRadialShiftRad,
          Math.hypot(curA.ax - refA.ax, curA.ay - refA.ay),
        );
      }
    }
  }
  const maxMonoRadialShiftDeg = Number(((maxMonoRadialShiftRad * 180) / Math.PI).toFixed(4));

  const shearVertAx: number[] = [];
  const shearHorizAy: number[] = [];
  for (let i = 0; i <= 16; i++) {
    const t = i / 16;
    const dSlope = 0.15 + t * 0.75;
    shearVertAx.push(monoAngles(projectAt(0.2, 0.1 + t * 0.8, dSlope)).ax);
    shearHorizAy.push(monoAngles(projectAt(0.1 + t * 0.8, 0.2, dSlope)).ay);
  }
  const vertDrift = Math.max(...shearVertAx) - Math.min(...shearVertAx);
  const horizDrift = Math.max(...shearHorizAy) - Math.min(...shearHorizAy);
  const maxMonoLineShearDeg = Number(((Math.max(vertDrift, horizDrift) * 180) / Math.PI).toFixed(4));

  let maxAniso = 1.0;
  const anisoDu = 0.01;
  for (const u of [0.25, 0.75]) {
    const refDax =
      monoAngles(projectAt(u + anisoDu, 0.5, bounds.convergence)).ax -
      monoAngles(projectAt(u, 0.5, bounds.convergence)).ax;
    const p0 = monoAngles(projectAt(u, 0.5, 0.55));
    for (const slope of [-4.0, 4.0]) {
      const p1 = monoAngles(projectAt(u + anisoDu, 0.5, 0.55 + slope * anisoDu));
      const jMono = (p1.ax - p0.ax) / Math.max(1e-6, refDax);
      maxAniso = Math.max(maxAniso, jMono > 1e-4 ? Math.max(jMono, 1 / jMono) : 99);
    }
  }
  const maxMonoSurfaceAnisotropy = Number(maxAniso.toFixed(3));

  const swim0 = monoAngles(projectAt(0.2, 0.5, 0.77));
  const swim1 = monoAngles(projectAt(0.2, 0.5, 0.83));
  const maxDepthJitterSwimArcmin = Number(
    (((Math.hypot(swim1.ax - swim0.ax, swim1.ay - swim0.ay) * 180) / Math.PI) * 60).toFixed(3),
  );

  // 4. True 2D retinal binocular Jacobian stretch & fold-over check across soft 2.4% depth ramp
  const rampDu = 0.024;
  let minJStat = Infinity;
  let minJSway = Infinity;
  for (const u0 of [0.2, 0.5, 0.8]) {
    const q0 = projectAt(u0, 0.5, 0.15);
    const q1 = projectAt(u0 + rampDu, 0.5, 0.95);
    const r0 = projectAt(u0, 0.5, bounds.convergence);
    const r1 = projectAt(u0 + rampDu, 0.5, bounds.convergence);
    const dRef = r1.x / Math.max(0.25, -r1.z) - r0.x / Math.max(0.25, -r0.z);
    for (const eyeX of [-halfIpd, halfIpd]) {
      const dEye = (q1.x - eyeX) / Math.max(0.25, -q1.z) - (q0.x - eyeX) / Math.max(0.25, -q0.z);
      minJStat = Math.min(minJStat, dEye / Math.max(1e-6, dRef));
    }
    for (const eyeX of [-0.08, 0.08]) {
      const dEye = (q1.x - eyeX) / Math.max(0.25, -q1.z) - (q0.x - eyeX) / Math.max(0.25, -q0.z);
      minJSway = Math.min(minJSway, dEye / Math.max(1e-6, dRef));
    }
  }
  const minBinocularJacobianStationary = Number(minJStat.toFixed(3));
  const minBinocularJacobianHeadSway = Number(minJSway.toFixed(3));

  // 5. Visible frame-border edge-feather crease slope (|dz/dy| and |dz/dx| across visible [0.03..0.97])
  let maxBorderFoldSlope = 0;
  const probeBorderSlope = (vertical: boolean) => {
    const steps = 48;
    const spanMeters = vertical ? screenSize.height : screenSize.width;
    let prevPos = 0.03;
    let prevZ = vertical ? projectAt(0.5, prevPos, 0.92).z : projectAt(prevPos, 0.5, 0.92).z;
    for (let i = 1; i <= steps; i++) {
      const curPos = 0.03 + (i / steps) * 0.94;
      const curZ = vertical ? projectAt(0.5, curPos, 0.92).z : projectAt(curPos, 0.5, 0.92).z;
      const slope = Math.abs(curZ - prevZ) / Math.max(1e-5, (curPos - prevPos) * spanMeters);
      maxBorderFoldSlope = Math.max(maxBorderFoldSlope, slope);
      prevPos = curPos;
      prevZ = curZ;
    }
  };
  probeBorderSlope(true);
  probeBorderSlope(false);
  maxBorderFoldSlope = Number(maxBorderFoldSlope.toFixed(3));

  // 6. Layer 1 vertex cliff-lift fidelity: smooth interior foreground slope vs Ring-1 background cliff
  //    plus silhouette-border rim coplanar alignment (prevents sawtooth mesh teeth on curved sleeves).
  const smoothSlopeVert = computeLayer1VertexDepth(0.7, 0.45, 0.8, 0.6);
  const steepRimCliffVert = computeLayer1VertexDepth(0.66, 0.15, 0.86, 0.15);
  const rimAlignVert = computeLayer1VertexDepth(0.74, 0.15, 0.88, 0.15);
  const interiorSlopeFalseLiftError = Number(
    (
      Math.abs(smoothSlopeVert.rawDepth - 0.7) +
      Math.abs(steepRimCliffVert.rawDepth - 0.86) +
      (steepRimCliffVert.isRealFg ? 1 : 0) +
      Math.abs(rimAlignVert.rawDepth - 0.88)
    ).toFixed(4),
  );
  const ring1BgVert = computeLayer1VertexDepth(0.25, 0.25, 0.85, 0.25);
  const ring1BgSupportLift = Number(ring1BgVert.cliffLift.toFixed(3));

  // 7. Depth-normalization planar S-curve RMS distortion on a linear ramp (raw 10..90)
  const rw = 64;
  const rh = 32;
  const rawRamp = new Float32Array(rw * rh);
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      rawRamp[y * rw + x] = 10 + (x / (rw - 1)) * 80;
    }
  }
  const normRamp = normalizeDepthMap(rawRamp, rw, rh, null, 0, {
    enhanceSubjects: true,
    motionAdaptive: false,
    spatialSmooth: false,
  });
  let rampErrSq = 0;
  let rampCnt = 0;
  for (let x = 4; x < rw - 4; x++) {
    const expected = x / (rw - 1);
    const actual = normRamp.nextState.smoothed[16 * rw + x];
    const diff = actual - expected;
    rampErrSq += diff * diff;
    rampCnt++;
  }
  const normalizePlanarRmsError = Number(Math.sqrt(rampErrSq / Math.max(1, rampCnt)).toFixed(4));

  // 8. Full-mesh 2D triangle distortion audit (96x54 grid = 10,368 triangles over noisy person + floor)
  const meshCols = 96;
  const meshRows = 54;
  const meshDepth = new Float32Array((meshCols + 1) * (meshRows + 1));
  for (let iy = 0; iy <= meshRows; iy++) {
    const v = iy / meshRows;
    for (let ix = 0; ix <= meshCols; ix++) {
      const u = ix / meshCols;
      let d = 0.14 + v * 0.22;
      const px = (u - 0.5) / 0.19;
      const py = (v - 0.58) / 0.34;
      const r = Math.hypot(px, py);
      const mask = Math.max(0, Math.min(1, (1.12 - r) / 0.18));
      const smoothMask = mask * mask * (3 - 2 * mask);
      const bodyProfile = 0.72 + Math.max(0, 1 - r * r) * 0.2;
      const noise = Math.sin(ix * 1.9 + iy * 2.7) * Math.cos(ix * 0.7 - iy * 1.3) * 0.008;
      d = d * (1 - smoothMask) + bodyProfile * smoothMask + noise;
      meshDepth[iy * (meshCols + 1) + ix] = Math.max(0.02, Math.min(0.98, d));
    }
  }
  const meshVerts: Array<{ x: number; y: number; z: number }> = new Array((meshCols + 1) * (meshRows + 1));
  const refVerts: Array<{ ax: number; ay: number }> = new Array((meshCols + 1) * (meshRows + 1));
  for (let iy = 0; iy <= meshRows; iy++) {
    const v = iy / meshRows;
    for (let ix = 0; ix <= meshCols; ix++) {
      const u = ix / meshCols;
      const idx = iy * (meshCols + 1) + ix;
      meshVerts[idx] = projectAt(u, v, meshDepth[idx]);
      const rV = projectAt(u, v, bounds.convergence);
      refVerts[idx] = { ax: rV.x / Math.max(0.25, -rV.z), ay: rV.y / Math.max(0.25, -rV.z) };
    }
  }
  let meshInvertedTriangleCount = 0;
  const conformalRatios: number[] = [];
  // Audit stationary binocular eyes plus horizontal AND diagonal 6DoF head sway (eyeX, eyeY).
  const auditEyes: Array<[number, number]> = [
    [-halfIpd, 0],
    [halfIpd, 0],
    [-0.08, 0],
    [0.08, 0],
    [-0.08, 0.06],
    [0.08, -0.06],
  ];
  const evalTri = (i0: number, i1: number, i2: number) => {
    const r0 = refVerts[i0];
    const r1 = refVerts[i1];
    const r2 = refVerts[i2];
    const ru1 = r1.ax - r0.ax;
    const rv1 = r1.ay - r0.ay;
    const ru2 = r2.ax - r0.ax;
    const rv2 = r2.ay - r0.ay;
    const refDet = ru1 * rv2 - ru2 * rv1;
    if (Math.abs(refDet) < 1e-12) return;
    const invDet = 1 / refDet;
    const v0 = meshVerts[i0];
    const v1 = meshVerts[i1];
    const v2 = meshVerts[i2];
    for (let eIdx = 0; eIdx < auditEyes.length; eIdx++) {
      const [ex, ey] = auditEyes[eIdx];
      const p0x = (v0.x - ex) / Math.max(0.25, -v0.z);
      const p0y = (v0.y - ey) / Math.max(0.25, -v0.z);
      const p1x = (v1.x - ex) / Math.max(0.25, -v1.z);
      const p1y = (v1.y - ey) / Math.max(0.25, -v1.z);
      const p2x = (v2.x - ex) / Math.max(0.25, -v2.z);
      const p2y = (v2.y - ey) / Math.max(0.25, -v2.z);
      const du1 = p1x - p0x;
      const dv1 = p1y - p0y;
      const du2 = p2x - p0x;
      const dv2 = p2y - p0y;
      const area = du1 * dv2 - du2 * dv1;
      if (area * refDet <= 0) {
        meshInvertedTriangleCount++;
      } else if (eIdx < 2) {
        const m00 = (du1 * rv2 - du2 * rv1) * invDet;
        const m01 = (-du1 * ru2 + du2 * ru1) * invDet;
        const m10 = (dv1 * rv2 - dv2 * rv1) * invDet;
        const m11 = (-dv1 * ru2 + dv2 * ru1) * invDet;
        const frobSq = m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11;
        const detM = Math.abs(m00 * m11 - m01 * m10);
        const disc = Math.sqrt(Math.max(0, frobSq * frobSq - 4 * detM * detM));
        const ratio = (frobSq + disc) / Math.max(1e-8, 2 * detM);
        conformalRatios.push(ratio);
      }
    }
  };
  for (let iy = 0; iy < meshRows; iy++) {
    for (let ix = 0; ix < meshCols; ix++) {
      const i00 = iy * (meshCols + 1) + ix;
      const i10 = i00 + 1;
      const i01 = i00 + (meshCols + 1);
      const i11 = i01 + 1;
      const dMin = Math.min(meshDepth[i00], meshDepth[i10], meshDepth[i01], meshDepth[i11]);
      const dMax = Math.max(meshDepth[i00], meshDepth[i10], meshDepth[i01], meshDepth[i11]);
      if (dMax - dMin > 0.1) continue;
      evalTri(i00, i10, i11);
      evalTri(i00, i11, i01);
    }
  }
  conformalRatios.sort((a, b) => a - b);
  const p99Idx = Math.min(conformalRatios.length - 1, Math.floor(conformalRatios.length * 0.99));
  const meshP99ConformalDistortion = Number((conformalRatios[p99Idx] ?? 1).toFixed(3));

  // 9. Preset x Distance Safety Matrix (all 5 presets x 1.8m/2.7m/4.0m distances)
  let presetMatrixMinJStat = Infinity;
  let presetMatrixMinJSway = Infinity;
  let presetMatrixMaxVergenceDeg = 0;
  for (const presetId of DEPTH_PRESET_ORDER) {
    const pCfg = getDepthPresetConfig(presetId);
    const pBounds = applyVrComfortBounds({
      depthScale: pCfg.depthScale,
      convergence: pCfg.convergence,
      curvature: pCfg.curvature,
      comfortMode: pCfg.comfortMode,
    });
    for (const dMeters of [1.8, 2.7, 4.0]) {
      const pSize = computeComfortableScreenSize(16 / 9, dMeters);
      const pEff = computeXrEffectiveDepthScale(pBounds.depthScale, dMeters, presetId, pCfg.comfortMode);
      const pProj = (u: number, v: number, rawD: number) =>
        projectSpatialVertex({
          u,
          v,
          rawDepth: rawD,
          screenWidth: pSize.width,
          screenHeight: pSize.height,
          screenDistance: dMeters,
          depthScale: pEff,
          convergence: pBounds.convergence,
          curvature: pBounds.curvature,
          popOutScale: pBounds.popOutScale,
          edgeFeather: pBounds.edgeFeather,
          depthContrast: pCfg.comfortMode ? Math.min(pCfg.depthContrast, 1.1) : pCfg.depthContrast,
        });
      if (dMeters === 2.7) {
        presetMatrixMaxVergenceDeg = Math.max(
          presetMatrixMaxVergenceDeg,
          vergenceDegAtZ(pProj(0.5, 0.5, 0.95).z),
        );
      }
      for (const u0 of [0.2, 0.5, 0.8]) {
        const q0 = pProj(u0, 0.5, 0.15);
        const q1 = pProj(u0 + rampDu, 0.5, 0.95);
        const r0 = pProj(u0, 0.5, pBounds.convergence);
        const r1 = pProj(u0 + rampDu, 0.5, pBounds.convergence);
        const dRef = r1.x / Math.max(0.25, -r1.z) - r0.x / Math.max(0.25, -r0.z);
        for (const eyeX of [-halfIpd, halfIpd]) {
          const dEye = (q1.x - eyeX) / Math.max(0.25, -q1.z) - (q0.x - eyeX) / Math.max(0.25, -q0.z);
          presetMatrixMinJStat = Math.min(presetMatrixMinJStat, dEye / Math.max(1e-6, dRef));
        }
        for (const eyeX of [-0.08, 0.08]) {
          const dEye = (q1.x - eyeX) / Math.max(0.25, -q1.z) - (q0.x - eyeX) / Math.max(0.25, -q0.z);
          presetMatrixMinJSway = Math.min(presetMatrixMinJSway, dEye / Math.max(1e-6, dRef));
        }
      }
    }
  }
  presetMatrixMinJStat = Number(presetMatrixMinJStat.toFixed(3));
  presetMatrixMinJSway = Number(presetMatrixMinJSway.toFixed(3));
  presetMatrixMaxVergenceDeg = Number(presetMatrixMaxVergenceDeg.toFixed(3));

  // 10. Full TS -> GLSL constant parity verification across all geometry, inpaint, and flow shaders
  const P = SPATIAL_PROJECTION_CONSTANTS;
  const S = SILHOUETTE_FRAG_CONSTANTS;
  const BI = BG_INPAINT_CONSTANTS;
  const OF = OPTICAL_FLOW_CONSTANTS;
  const VT = VIDEO_TRANSITION_CONFIG;
  const shaderConstantParity =
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.maxDepthContrast.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.curveMaxBendMeters.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.eyeDropMeters.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.edgeFeatherGuard.toFixed(3)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.maxPopDiopters.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.comfortMaxPopDiopters.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.linearGain.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.comfortBgGain.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.maxRecessDiopters.toFixed(3)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.comfortMaxRecessDiopters.toFixed(3)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.minInvZFrac.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(P.minDepthMeters.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(S.vertexCliffMaxRealFg.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(S.vertexBgLiftCliffMin.toFixed(2)) &&
    SPATIAL_SCREEN_VERT_SOURCE.includes(S.vertexRimSpanMin.toFixed(2)) &&
    SPATIAL_SCREEN_FRAG_SOURCE.includes(S.deepDropMin.toFixed(2)) &&
    SPATIAL_SCREEN_FRAG_SOURCE.includes(S.deepDropMax.toFixed(2)) &&
    SPATIAL_SCREEN_FRAG_SOURCE.includes(S.plungeMin.toFixed(2)) &&
    SPATIAL_SCREEN_FRAG_SOURCE.includes(S.flatSupportMin.toFixed(2)) &&
    SPATIAL_SCREEN_FRAG_SOURCE.includes(S.flatSupportMax.toFixed(3)) &&
    SPATIAL_SCREEN_FRAG_SOURCE.includes(S.bgHaloCliffMin.toFixed(2)) &&
    SPATIAL_SCREEN_FRAG_SOURCE.includes(S.bgHaloMaskMin.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.pass0StepScale.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.pass1StepScale.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.softBgDepthFalloff.toFixed(1)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.fillWeightMax.toFixed(4)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.passConfMax.toFixed(4)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.pass1DiffMinAlpha.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorMaxCliff.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorCleanCliff.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorBehindMin.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorBehindMax.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorBgDiffMax.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorBgDiffMin.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorSelfOverhangMin.toFixed(2)) &&
    SPATIAL_BG_INPAINT_FRAG_SOURCE.includes(BI.midDonorSelfOverhangMax.toFixed(2)) &&
    SPATIAL_COARSE_FLOW_FRAG_SOURCE.includes(OF.sadStaticDeadzone.toFixed(3)) &&
    SPATIAL_COARSE_FLOW_FRAG_SOURCE.includes(OF.texVarMin.toFixed(2)) &&
    SPATIAL_JBU_GUIDED_FRAG_SOURCE.includes(OF.consensusNbrWMin.toFixed(2)) &&
    SPATIAL_JBU_GUIDED_FRAG_SOURCE.includes(OF.consensusDisagreeLo.toFixed(2)) &&
    SPATIAL_JBU_GUIDED_FRAG_SOURCE.includes(VT.crossfadeJumpSnapLo.toFixed(2)) &&
    SPATIAL_JBU_GUIDED_FRAG_SOURCE.includes(VT.crossfadeFlowSnapHi.toFixed(3)) &&
    !SPATIAL_JBU_GUIDED_FRAG_SOURCE.includes('texture(uPrevDepthTex, advUv)');

  // 11. Optical-flow consensus outlier & coherence guards (prevents rogue block & cross-cut tears)
  const testMaxFlowUv: [number, number] = [OF.maxFlowTexels / 128, OF.maxFlowTexels / 72];
  const isolatedOutlierMag = Math.hypot(
    ...evalOpticalFlowConsensusTs(
      [1.0, 0.5, 0.9],
      [
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
      ],
      testMaxFlowUv,
    ),
  );
  const chaoticDisagreeMag = Math.hypot(
    ...evalOpticalFlowConsensusTs(
      [0.95, 0.5, 0.85],
      [
        [0.15, 0.5, 0.7],
        [0.15, 0.5, 0.7],
        [0.5, 0.5, 0],
        [0.5, 0.5, 0],
      ],
      testMaxFlowUv,
    ),
  );
  const coherentSubjectMag = Math.hypot(
    ...evalOpticalFlowConsensusTs(
      [0.9, 0.5, 0.8],
      [
        [0.9, 0.5, 0.75],
        [0.9, 0.5, 0.75],
        [0.9, 0.5, 0.75],
        [0.5, 0.5, 0],
      ],
      testMaxFlowUv,
    ),
  );
  const flowConsensusOk =
    isolatedOutlierMag === 0 &&
    chaoticDisagreeMag <= testMaxFlowUv[0] * 0.05 &&
    coherentSubjectMag >= testMaxFlowUv[0] * 0.7;

  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }
  if (disparityNonlinearityRatio > 1.18) {
    issues.push(
      `Foreground disparity nonlinearity ratio (${disparityNonlinearityRatio} > 1.18 — ballooning/warping)`,
    );
  }
  if (convergenceSlopeKinkRatio > 1.05) {
    issues.push(`Convergence slope kink ratio (${convergenceSlopeKinkRatio} > 1.05 — midground crease)`);
  }
  if (maxPlanarLineBendDeg > 0.08) {
    issues.push(
      `Straight-line binocular bend (${maxPlanarLineBendDeg} deg > 0.08 deg — curved walls/horizons)`,
    );
  }
  if (maxMonoRadialShiftDeg > 0.05) {
    issues.push(
      `Monocular radial magnification shift (${maxMonoRadialShiftDeg} deg > 0.05 deg — surface bloat)`,
    );
  }
  if (maxMonoLineShearDeg > 0.05) {
    issues.push(`Monocular off-axis line shear (${maxMonoLineShearDeg} deg > 0.05 deg — warped walls)`);
  }
  if (maxMonoSurfaceAnisotropy > 1.03) {
    issues.push(`Monocular curved-surface anisotropy (${maxMonoSurfaceAnisotropy} > 1.03 — squash/stretch)`);
  }
  if (maxDepthJitterSwimArcmin > 0.5) {
    issues.push(
      `Depth-jitter surface swim (${maxDepthJitterSwimArcmin} arcmin > 0.5 arcmin — liquid warping)`,
    );
  }
  if (minBinocularJacobianStationary < 0.65) {
    issues.push(
      `Stationary binocular Jacobian (${minBinocularJacobianStationary} < 0.65 — excess eye squash)`,
    );
  }
  if (minBinocularJacobianHeadSway < 0.18) {
    issues.push(
      `Head-sway binocular Jacobian (${minBinocularJacobianHeadSway} < 0.18 — rubber-sheet fold-over risk)`,
    );
  }
  if (meshInvertedTriangleCount > 0) {
    issues.push(`${meshInvertedTriangleCount} inverted/back-facing 2D mesh triangles detected`);
  }
  if (meshP99ConformalDistortion > 1.45) {
    issues.push(`Full-mesh p99 conformal aspect distortion (${meshP99ConformalDistortion} > 1.45)`);
  }
  if (presetMatrixMinJStat < 0.5) {
    issues.push(`Preset x distance stationary Jacobian (${presetMatrixMinJStat} < 0.50)`);
  }
  if (presetMatrixMinJSway < 0.0) {
    issues.push(`Preset x distance head-sway Jacobian (${presetMatrixMinJSway} < 0.00 — fold-over)`);
  }
  if (presetMatrixMaxVergenceDeg > 3.0) {
    issues.push(`Extreme preset near vergence (${presetMatrixMaxVergenceDeg} deg > 3.00 deg at 2.7m)`);
  }
  if (!shaderConstantParity) {
    issues.push('SCREEN_VERT GLSL projection constants drifted from SPATIAL_PROJECTION_CONSTANTS');
  }
  if (!flowConsensusOk) {
    issues.push('Optical-flow consensus failed outlier/incoherence rejection or coherent motion');
  }
  if (maxBorderFoldSlope > 4.2) {
    issues.push(
      `Visible border edge-feather crease slope (${maxBorderFoldSlope} m/m > 4.2 — frame-edge funnel bend)`,
    );
  }
  if (interiorSlopeFalseLiftError > 0.002) {
    issues.push(
      `Layer 1 interior slope falsely cliff-lifted by ${interiorSlopeFalseLiftError} (surface terracing)`,
    );
  }
  if (ring1BgSupportLift < 0.95) {
    issues.push(`Ring-1 background silhouette support lift (${ring1BgSupportLift} < 0.95)`);
  }
  if (normalizePlanarRmsError > 0.025) {
    issues.push(
      `Depth normalization planar S-curve RMS error (${normalizePlanarRmsError} > 0.025 — bowed planes)`,
    );
  }

  let score = 100;
  score -= Math.min(22, Math.max(0, disparityNonlinearityRatio - 1.18) * 55);
  score -= Math.min(15, Math.max(0, convergenceSlopeKinkRatio - 1.05) * 40);
  score -= Math.min(18, Math.max(0, maxPlanarLineBendDeg - 0.08) * 75);
  score -= Math.min(25, Math.max(0, maxMonoRadialShiftDeg - 0.05) * 10);
  score -= Math.min(20, Math.max(0, maxMonoLineShearDeg - 0.05) * 10);
  score -= Math.min(20, Math.max(0, maxMonoSurfaceAnisotropy - 1.03) * 40);
  score -= Math.min(20, Math.max(0, maxDepthJitterSwimArcmin - 0.5) * 2);
  score -= Math.min(18, Math.max(0, 0.65 - minBinocularJacobianStationary) * 110);
  score -= Math.min(18, Math.max(0, 0.18 - minBinocularJacobianHeadSway) * 55);
  if (meshInvertedTriangleCount > 0) score -= Math.min(35, meshInvertedTriangleCount * 5);
  score -= Math.min(20, Math.max(0, meshP99ConformalDistortion - 1.45) * 45);
  score -= Math.min(18, Math.max(0, 0.5 - presetMatrixMinJStat) * 80);
  score -= Math.min(20, Math.max(0, -presetMatrixMinJSway) * 90);
  score -= Math.min(15, Math.max(0, presetMatrixMaxVergenceDeg - 3.0) * 35);
  if (!shaderConstantParity) score -= 25;
  if (!flowConsensusOk) score -= 20;
  score -= Math.min(18, Math.max(0, maxBorderFoldSlope - 4.2) * 3.5);
  if (interiorSlopeFalseLiftError > 0.002) {
    score -= Math.min(18, interiorSlopeFalseLiftError * 300);
  }
  if (ring1BgSupportLift < 0.95) score -= 12;
  score -= Math.min(15, Math.max(0, normalizePlanarRmsError - 0.025) * 400);
  score -= Math.min(15, Math.max(0, localDetailNoiseAmpRatio - 1.15) * 30);

  const headroomScore = clampScore(
    headroomRamp(minBinocularJacobianHeadSway, 0.35, 0.85) * 0.18 +
      headroomRamp(presetMatrixMinJSway, 0.1, 0.6) * 0.18 +
      headroomRamp(meshP99ConformalDistortion, 1.5, 1.0) * 0.18 +
      headroomRamp(maxPlanarLineBendDeg, 0.08, 0.0) * 0.14 +
      headroomRamp(normalizePlanarRmsError, 0.025, 0.0) * 0.08 +
      headroomRamp(localDetailNoiseAmpRatio, 1.65, 1.0) * 0.1 +
      (meshInvertedTriangleCount === 0 &&
      shaderConstantParity &&
      maxMonoRadialShiftDeg <= 0.001 &&
      convergenceSlopeKinkRatio <= 1.005
        ? 14
        : 0),
  );

  return {
    name: 'Geometric Distortion & Stereo Linearity',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      disparityNonlinearityRatio,
      convergenceSlopeKinkRatio,
      maxPlanarLineBendDeg,
      maxMonoRadialShiftDeg,
      maxMonoLineShearDeg,
      maxMonoSurfaceAnisotropy,
      maxDepthJitterSwimArcmin,
      minBinocularJacobianStationary,
      minBinocularJacobianHeadSway,
      meshInvertedTriangleCount,
      meshP99ConformalDistortion,
      presetMatrixMinJStat,
      presetMatrixMinJSway,
      presetMatrixMaxVergenceDeg,
      shaderConstantParity,
      maxBorderFoldSlope,
      interiorSlopeFalseLiftError,
      ring1BgSupportLift,
      normalizePlanarRmsError,
      localDetailNoiseAmpRatio,
    },
    issues,
  };
}

/**
 * Gate 12: Survey-Grounded Boundary Recall, Linear-to-Disparity Rank Fidelity,
 * Perceptual Gradient/Slew Limits & Wild-Media Failure Mode Guards.
 */
type WildMediaResult = SpatializerEvaluationReport['categories']['productionWildMediaAndBoundaryFidelity'];

export function evaluateProductionWildMediaAndBoundaryFidelity(): WildMediaResult {
  const boostedRipple = computePerceptualLocalDepthBoost(0.72 + 0.008, 0.72, 0.015);
  const localDetailNoiseAmpRatio = Number(((boostedRipple - 0.72) / 0.008).toFixed(3));

  const issues: string[] = [];
  if (localDetailNoiseAmpRatio > 1.15) {
    issues.push(`Didyk local boost amplified ViT micro-noise (${localDetailNoiseAmpRatio} > 1.15)`);
  }

  // 1. Depth Pro Boundary F1 on RGB-guided JBU upsampling vs shifted blurry low-res depth
  const jw = 64;
  const jh = 48;
  const jRgb = new Uint8Array(jw * jh * 3);
  const jRaw = new Float32Array(jw * jh);
  const rx0 = 18;
  const rx1 = 45;
  const ry0 = 8;
  const ry1 = 40;
  jRgb.fill(0);
  const loW = jw >> 1;
  const loH = jh >> 1;
  const loDepth = new Float32Array(loW * loH);
  for (let y = 0; y < jh; y++) {
    for (let x = 0; x < jw; x++) {
      const i = y * jw + x;
      const inside = x >= rx0 && x <= rx1 && y >= ry0 && y <= ry1;
      jRgb[i * 3] = inside ? 210 : 35;
      jRgb[i * 3 + 1] = inside ? 165 : 60;
      jRgb[i * 3 + 2] = inside ? 130 : 95;
    }
  }
  // Simulate 2x lower-resolution neural depth averaged over 2x2 patches, then bilinearly upsampled
  for (let ly = 0; ly < loH; ly++) {
    for (let lx = 0; lx < loW; lx++) {
      let acc = 0;
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const hx = lx * 2 + dx;
          const hy = ly * 2 + dy;
          const inside = hx >= rx0 && hx <= rx1 && hy >= ry0 && hy <= ry1;
          acc += inside ? 0.85 : 0.15;
        }
      }
      loDepth[ly * loW + lx] = acc * 0.25;
    }
  }
  for (let y = 0; y < jh; y++) {
    const sy = Math.max(0, Math.min(loH - 1, (y + 0.5) * 0.5 - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(loH - 1, y0 + 1);
    const ty = sy - y0;
    for (let x = 0; x < jw; x++) {
      const sx = Math.max(0, Math.min(loW - 1, (x + 0.5) * 0.5 - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(loW - 1, x0 + 1);
      const tx = sx - x0;
      const d00 = loDepth[y0 * loW + x0];
      const d10 = loDepth[y0 * loW + x1];
      const d01 = loDepth[y1 * loW + x0];
      const d11 = loDepth[y1 * loW + x1];
      jRaw[y * jw + x] = (d00 * (1 - tx) + d10 * tx) * (1 - ty) + (d01 * (1 - tx) + d11 * tx) * ty;
    }
  }
  const jGuided = simulateJbuGuidedDepth(jRaw, jRgb, jw, jh, 1 / loW, 1 / loH);
  const trueEdge: Array<[number, number]> = [];
  const predEdge: Array<[number, number]> = [];
  for (let y = 2; y < jh - 2; y++) {
    for (let x = 2; x < jw - 2; x++) {
      const onRectPerimeter =
        ((x === rx0 || x === rx1) && y >= ry0 && y <= ry1) ||
        ((y === ry0 || y === ry1) && x >= rx0 && x <= rx1);
      if (onRectPerimeter) trueEdge.push([x, y]);
      const idx = y * jw + x;
      const gx = Math.abs(jGuided[idx + 1] - jGuided[idx - 1]);
      const gy = Math.abs(jGuided[idx + jw] - jGuided[idx - jw]);
      if (gx > 0.22 || gy > 0.22) predEdge.push([x, y]);
    }
  }
  const nearAny = (pt: [number, number], list: Array<[number, number]>) =>
    list.some(([ox, oy]) => Math.abs(pt[0] - ox) <= 1 && Math.abs(pt[1] - oy) <= 1);
  const tpRecall = trueEdge.filter((p) => nearAny(p, predEdge)).length;
  const tpPrec = predEdge.filter((p) => nearAny(p, trueEdge)).length;
  const recall = tpRecall / Math.max(1, trueEdge.length);
  const prec = tpPrec / Math.max(1, predEdge.length);
  const jbuBoundaryF1 = Number(((2 * prec * recall) / Math.max(1e-6, prec + recall)).toFixed(4));

  // 2. JBU Same-Color Guard retention across dark-on-dark step boundary
  const scRgb = new Uint8Array(jw * jh * 3);
  const scRaw = new Float32Array(jw * jh);
  for (let y = 0; y < jh; y++) {
    for (let x = 0; x < jw; x++) {
      const i = y * jw + x;
      const fg = x < 32;
      scRgb[i * 3] = fg ? 36 : 38;
      scRgb[i * 3 + 1] = fg ? 38 : 40;
      scRgb[i * 3 + 2] = fg ? 42 : 44;
      scRaw[i] = fg ? 0.85 : 0.15;
    }
  }
  const scGuided = simulateJbuGuidedDepth(scRaw, scRgb, jw, jh, 1 / 32, 1 / 24);
  const midRow = 24 * jw;
  const jbuSameColorEdgeRetention = Number(
    ((scGuided[midRow + 31] - scGuided[midRow + 32]) / 0.7).toFixed(4),
  );

  const jbuShaderParity = [
    JBU_GUIDED_CONSTANTS.r1Mul.toFixed(2),
    JBU_GUIDED_CONSTANTS.r2Mul.toFixed(2),
    JBU_GUIDED_CONSTANTS.centerW.toFixed(2),
    JBU_GUIDED_CONSTANTS.diagW.toFixed(2),
    JBU_GUIDED_CONSTANTS.colorSigma.toFixed(1),
    JBU_GUIDED_CONSTANTS.sameColorFloorHi.toFixed(2),
    JBU_GUIDED_CONSTANTS.depthSigma.toFixed(1),
    JBU_GUIDED_CONSTANTS.detailNoiseTau.toFixed(3),
    JBU_GUIDED_CONSTANTS.detailGain.toFixed(2),
    JBU_GUIDED_CONSTANTS.detailMin.toFixed(3),
    JBU_GUIDED_CONSTANTS.detailMax.toFixed(3),
  ].every((tok) => SPATIAL_JBU_GUIDED_FRAG_SOURCE.includes(tok));

  // 3. Linear ray depth Z -> optical disparity (1/Z) Spearman rank & delta < 1.25
  const lw = 32;
  const lh = 24;
  const lCount = lw * lh;
  const zGrid = new Float32Array(lCount);
  const trueInvZ = new Float32Array(lCount);
  for (let i = 0; i < lCount; i++) {
    const z = 1.5 + (i / (lCount - 1)) * 33.5;
    zGrid[i] = z;
    trueInvZ[i] = 1 / z;
  }
  const predDisp = convertLinearDepthToDisparity(zGrid, lCount);
  const normLin = normalizeDepthMap(predDisp, lw, lh, null, 0, { enhanceSubjects: false });
  const predLin = unpackDepth16ToFloat32(normLin.depth16);
  let sumX = 0;
  let sumY = 0;
  let sumXX = 0;
  let sumXY = 0;
  for (let i = 0; i < lCount; i++) {
    sumX += predLin[i];
    sumY += trueInvZ[i];
    sumXX += predLin[i] * predLin[i];
    sumXY += predLin[i] * trueInvZ[i];
  }
  const denAff = lCount * sumXX - sumX * sumX;
  const sAff = Math.abs(denAff) > 1e-8 ? (lCount * sumXY - sumX * sumY) / denAff : 1;
  const bAff = (sumY - sAff * sumX) / lCount;
  let d125 = 0;
  for (let i = 0; i < lCount; i++) {
    const predZInv = Math.max(1e-4, sAff * predLin[i] + bAff);
    const ratio = Math.max(predZInv / trueInvZ[i], trueInvZ[i] / predZInv);
    if (ratio < 1.25) d125++;
  }
  const linearDepthDelta125 = Number((d125 / lCount).toFixed(4));
  const rankSamples = 24;
  const spIdx = Array.from({ length: rankSamples }, (_, k) =>
    Math.floor((k * (lCount - 1)) / (rankSamples - 1)),
  );
  const rankOf = (vals: number[]) => {
    const sorted = [...vals].sort((a, b) => a - b);
    return vals.map((v) => sorted.indexOf(v) + 1);
  };
  const rTrue = rankOf(spIdx.map((idx) => trueInvZ[idx]));
  const rPred = rankOf(spIdx.map((idx) => predLin[idx]));
  let diffSq = 0;
  for (let k = 0; k < rankSamples; k++) {
    const d = rTrue[k] - rPred[k];
    diffSq += d * d;
  }
  const linearDepthSpearmanRho = Number(
    (1 - (6 * diffSq) / (rankSamples * (rankSamples * rankSamples - 1))).toFixed(4),
  );

  // 4. Burt & Julesz smooth disparity gradient limit (< 1.0) & sustained vergence slew rate
  const dist = DEFAULT_SETTINGS.screenDistance;
  const cfg = getDepthPresetConfig(DEFAULT_SETTINGS.depthPreset);
  const bounds = applyVrComfortBounds({
    depthScale: DEFAULT_SETTINGS.depthScale,
    convergence: DEFAULT_SETTINGS.convergence,
    curvature: DEFAULT_SETTINGS.curvature,
    comfortMode: DEFAULT_SETTINGS.comfortMode,
  });
  const scr = computeComfortableScreenSize(16 / 9, dist);
  const effDepth = computeXrEffectiveDepthScale(bounds.depthScale, dist, DEFAULT_SETTINGS.depthPreset, false);
  const projectPoint = (u: number, d: number) =>
    projectSpatialVertex({
      u,
      v: 0.5,
      rawDepth: d,
      screenWidth: scr.width,
      screenHeight: scr.height,
      screenDistance: dist,
      depthScale: effDepth,
      convergence: bounds.convergence,
      curvature: bounds.curvature,
      popOutScale: bounds.popOutScale,
      edgeFeather: bounds.edgeFeather,
      depthContrast: cfg.depthContrast,
    });
  let maxSmoothDisparityGradient = 0;
  let prevDispPx = 0;
  let prevMidXPx = 0;
  const screenPxW = 1920;
  const halfIpd = HUMAN_IPD_METERS * 0.5;
  for (let k = 0; k <= 30; k++) {
    const t = k / 30;
    const u = 0.35 + t * 0.3;
    const d = 0.55 + 0.33 * Math.sin(Math.PI * t);
    const p = projectPoint(u, d);
    const dz = Math.max(0.25, -p.z);
    const xL = (p.x + halfIpd) / dz;
    const xR = (p.x - halfIpd) / dz;
    const midPx = ((p.x / dz) * 0.5 + 0.5) * screenPxW;
    const dispPx = (xL - xR) * (screenPxW * 0.5);
    if (k > 0) {
      const grad = Math.abs(dispPx - prevDispPx) / Math.max(1e-3, Math.abs(midPx - prevMidXPx));
      if (grad > maxSmoothDisparityGradient) maxSmoothDisparityGradient = grad;
    }
    prevDispPx = dispPx;
    prevMidXPx = midPx;
  }
  maxSmoothDisparityGradient = Number(maxSmoothDisparityGradient.toFixed(4));

  let maxSustainedVergenceSlewDegPerSec = 0;
  let prevV = vergenceDegAtZ(projectPoint(0.5, 0.45).z);
  const slewSteps = 60;
  for (let k = 1; k <= slewSteps; k++) {
    const ease = evaluateDepthTransitionEase(k / slewSteps);
    const vNow = vergenceDegAtZ(projectPoint(0.5, 0.45 + 0.4 * ease).z);
    maxSustainedVergenceSlewDegPerSec = Math.max(
      maxSustainedVergenceSlewDegPerSec,
      Math.abs(vNow - prevV) * slewSteps,
    );
    prevV = vNow;
  }
  maxSustainedVergenceSlewDegPerSec = Number(maxSustainedVergenceSlewDegPerSec.toFixed(3));

  // 5. Wild-media letterbox, pillarbox, black-fade, and lower-third subtitle guards
  const mw = 96;
  const mh = 54;
  const lbRgb = new Uint8Array(mw * mh * 3);
  const lbActiveDepth = new Float32Array(mw * 38);
  for (let y = 0; y < mh; y++) {
    const inBar = y < 8 || y >= 46;
    for (let x = 0; x < mw; x++) {
      const i = y * mw + x;
      if (!inBar) {
        lbRgb[i * 3] = 120 + ((x * 2) % 60);
        lbRgb[i * 3 + 1] = 140 + ((y * 3) % 50);
        lbRgb[i * 3 + 2] = 150;
        const ay = y - 8;
        lbActiveDepth[ay * mw + x] = ay >= 20 && x >= 32 && x <= 64 ? 0.85 : 0.25;
      }
    }
  }
  const lbBounds = detectLetterboxBounds(lbRgb, mw, mh);
  const letterboxDetectOk = lbBounds.hasBars && lbBounds.top === 8 && lbBounds.bottom === 46;
  const croppedRgb = cropRgbU8(lbRgb, mw, lbBounds.left, lbBounds.top, mw, 38);
  const fullLbRaw = scatterActiveFloat32ToFrame(lbActiveDepth, mw, 38, lbBounds, mw, mh);
  const normLb = normalizeDepthMap(fullLbRaw, mw, mh, null, 0, {
    enhanceSubjects: true,
    rgb: lbRgb,
    activeBounds: lbBounds,
  });
  const lbOut = unpackDepth16ToFloat32(normLb.depth16);
  let letterboxBorderStepMax = 0;
  for (let x = 0; x < mw; x++) {
    letterboxBorderStepMax = Math.max(
      letterboxBorderStepMax,
      Math.abs(lbOut[7 * mw + x] - lbOut[8 * mw + x]),
    );
  }
  letterboxBorderStepMax = Number(letterboxBorderStepMax.toFixed(4));
  void croppedRgb;

  const pbRgb = new Uint8Array(mw * mh * 3);
  for (let y = 0; y < mh; y++) {
    for (let x = 0; x < mw; x++) {
      if (x >= 14 && x < 82) {
        const o = (y * mw + x) * 3;
        pbRgb[o] = 130 + (x % 40);
        pbRgb[o + 1] = 145;
        pbRgb[o + 2] = 160;
      }
    }
  }
  const pbBounds = detectLetterboxBounds(pbRgb, mw, mh);
  const pillarboxDetectOk = pbBounds.hasBars && pbBounds.left === 14 && pbBounds.right === 82;

  const darkRgb = new Uint8Array(mw * mh * 3).fill(3);
  const darkBounds = detectLetterboxBounds(darkRgb, mw, mh);
  const blackFadeRejectedOk = !darkBounds.hasBars;
  const darkRaw = new Float32Array(mw * mh).fill(0.42);
  const normDark = normalizeDepthMap(darkRaw, mw, mh, null, 0, { rgb: darkRgb });
  const darkOut = unpackDepth16ToFloat32(normDark.depth16);
  let dSum = 0;
  let dSq = 0;
  for (let i = 0; i < darkOut.length; i++) {
    dSum += darkOut[i];
    dSq += darkOut[i] * darkOut[i];
  }
  const dMean = dSum / darkOut.length;
  const blackFadeStd = Number(Math.sqrt(Math.max(0, dSq / darkOut.length - dMean * dMean)).toFixed(4));

  // Lower-third outlined subtitles spanning fg (left) and bg (right)
  const sw = 128;
  const sh = 72;
  const subRgb = new Uint8Array(sw * sh * 3);
  const subRaw = new Float32Array(sw * sh);
  const whitePx: number[] = [];
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const i = y * sw + x;
      const inLower = y >= 53 && y <= 65 && x >= 32 && x <= 96;
      const isText = y >= 56 && y <= 60 && x >= 36 && x <= 92 && x % 4 === 0;
      if (isText) {
        subRgb[i * 3] = 245;
        subRgb[i * 3 + 1] = 245;
        subRgb[i * 3 + 2] = 245;
        whitePx.push(i);
      } else if (inLower) {
        subRgb[i * 3] = 12;
        subRgb[i * 3 + 1] = 12;
        subRgb[i * 3 + 2] = 15;
      } else {
        subRgb[i * 3] = x < 64 ? 190 : 50;
        subRgb[i * 3 + 1] = 100;
        subRgb[i * 3 + 2] = x < 64 ? 80 : 170;
      }
      subRaw[i] = x < 64 ? 0.85 : 0.15;
    }
  }
  const normSub = normalizeDepthMap(subRaw, sw, sh, null, 0, {
    enhanceSubjects: true,
    motionAdaptive: true,
    rgb: subRgb,
  });
  const subOut = unpackDepth16ToFloat32(normSub.depth16);
  const subVals = whitePx.map((i) => subOut[i]);
  const subMean = subVals.reduce((a, b) => a + b, 0) / Math.max(1, subVals.length);
  const subtitleIntraBoxStd = Number(
    Math.sqrt(subVals.reduce((a, v) => a + (v - subMean) ** 2, 0) / Math.max(1, subVals.length)).toFixed(4),
  );

  // 6. Disocclusion wake fast-release vs static background lock & cut discrimination
  const makeWakeFrame = (sx0: number, sx1: number) => {
    const rgb = new Uint8Array(jw * jh * 3);
    const raw = new Float32Array(jw * jh);
    for (let y = 0; y < jh; y++) {
      for (let x = 0; x < jw; x++) {
        const i = y * jw + x;
        const onSubj = x >= sx0 && x <= sx1 && y >= 10 && y <= 38;
        if (onSubj) {
          rgb[i * 3] = 110;
          rgb[i * 3 + 1] = 125;
          rgb[i * 3 + 2] = 130;
          raw[i] = 0.88;
        } else {
          const tex = ((x + y) & 1) * 20;
          rgb[i * 3] = 45 + tex;
          rgb[i * 3 + 1] = 75 + tex;
          rgb[i * 3 + 2] = 105 + tex;
          raw[i] = 0.2;
        }
      }
    }
    return { rgb, raw };
  };
  const f0 = makeWakeFrame(14, 24);
  const n0 = normalizeDepthMap(f0.raw, jw, jh, null, 0.24, {
    enhanceSubjects: true,
    motionAdaptive: true,
    rgb: f0.rgb,
  });
  const d0 = unpackDepth16ToFloat32(n0.depth16);
  const f1 = makeWakeFrame(26, 36);
  const n1 = normalizeDepthMap(f1.raw, jw, jh, n0.nextState, 0.24, {
    enhanceSubjects: true,
    motionAdaptive: true,
    rgb: f1.rgb,
  });
  const d1 = unpackDepth16ToFloat32(n1.depth16);
  let wakeSum = 0;
  let wakeN = 0;
  for (let y = 14; y <= 34; y++) {
    for (let x = 15; x <= 23; x++) {
      wakeSum += Math.max(0, d1[y * jw + x] - d0[4 * jw + 4]);
      wakeN++;
    }
  }
  const wakeReleaseResidual = Number((wakeSum / Math.max(1, wakeN)).toFixed(4));
  let bgDrift = 0;
  let bgN = 0;
  for (let y = 2; y <= 10; y++) {
    for (let x = 2; x <= 8; x++) {
      bgDrift += Math.abs(d1[y * jw + x] - d0[y * jw + x]);
      bgN++;
    }
  }
  const staticBgLockDrift = Number((bgDrift / Math.max(1, bgN)).toFixed(4));
  const fastMotionFalseCut = n1.sceneCut;

  const cutRgb = new Uint8Array(jw * jh * 3);
  const cutRaw = new Float32Array(jw * jh);
  for (let i = 0; i < jw * jh; i++) {
    cutRgb[i * 3] = 205;
    cutRgb[i * 3 + 1] = 120;
    cutRgb[i * 3 + 2] = 45;
    cutRaw[i] = i % jw < 32 ? 0.15 : 0.85;
  }
  const n2 = normalizeDepthMap(cutRaw, jw, jh, n1.nextState, 0.24, {
    enhanceSubjects: true,
    motionAdaptive: true,
    rgb: cutRgb,
  });
  const realCutDetected = n2.sceneCut && computeAdaptiveVideoTransitionMs(40, n2.sceneCut) <= 30;

  // 7. Adversarial noisy monocular depth stress audit (DA-V2 Q4 jitter + low-res bleed)
  const nw = 96;
  const nh = 54;
  const nLoW = nw >> 1;
  const nLoH = nh >> 1;
  const nRgb = new Uint8Array(nw * nh * 3);
  const nRgbF = new Float32Array(nw * nh * 3);
  const nBgRef = new Float32Array(nw * nh * 3);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const i = y * nw + x;
      const tex = ((x * 3 + y * 5) & 7) * 3;
      const bgR = 45 + tex;
      const bgG = 85 + tex;
      const bgB = 155 + tex;
      nBgRef[i * 3] = bgR;
      nBgRef[i * 3 + 1] = bgG;
      nBgRef[i * 3 + 2] = bgB;
      const onSubjRgb = x >= 40 && x <= 56 && y >= 12 && y <= 42;
      const r = onSubjRgb ? 195 : bgR;
      const g = onSubjRgb ? 130 : bgG;
      const b = onSubjRgb ? 95 : bgB;
      nRgb[i * 3] = r;
      nRgb[i * 3 + 1] = g;
      nRgb[i * 3 + 2] = b;
      nRgbF[i * 3] = r;
      nRgbF[i * 3 + 1] = g;
      nRgbF[i * 3 + 2] = b;
    }
  }
  let noisyState: TemporalDepthState | null = null;
  let prevRaw: Float32Array | null = null;
  let prevNorm: Float32Array | null = null;
  let lastNorm: Float32Array = new Float32Array(nw * nh);
  let rawMadSum = 0;
  let normMadSum = 0;
  let madCount = 0;
  const nLoD = new Float32Array(nLoW * nLoH);
  for (let f = 0; f < 6; f++) {
    for (let ly = 0; ly < nLoH; ly++) {
      for (let lx = 0; lx < nLoW; lx++) {
        let acc = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const hx = lx * 2 + dx;
            const hy = ly * 2 + dy;
            // 1px horizontal bleed on half-res grid + pseudo-random depth noise
            const inBleed = hx >= 39 && hx <= 57 && hy >= 12 && hy <= 42;
            const jitter = Math.sin(hx * 12.9898 + hy * 78.233 + f * 37.719) * 0.04;
            acc += Math.max(0.02, Math.min(0.98, (inBleed ? 0.85 : 0.2) + jitter));
          }
        }
        nLoD[ly * nLoW + lx] = acc * 0.25;
      }
    }
    const nRaw = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) {
      const sy = Math.max(0, Math.min(nLoH - 1, (y + 0.5) * 0.5 - 0.5));
      const y0 = Math.floor(sy);
      const y1 = Math.min(nLoH - 1, y0 + 1);
      const ty = sy - y0;
      for (let x = 0; x < nw; x++) {
        const sx = Math.max(0, Math.min(nLoW - 1, (x + 0.5) * 0.5 - 0.5));
        const x0 = Math.floor(sx);
        const x1 = Math.min(nLoW - 1, x0 + 1);
        const tx = sx - x0;
        const d00 = nLoD[y0 * nLoW + x0];
        const d10 = nLoD[y0 * nLoW + x1];
        const d01 = nLoD[y1 * nLoW + x0];
        const d11 = nLoD[y1 * nLoW + x1];
        nRaw[y * nw + x] = (d00 * (1 - tx) + d10 * tx) * (1 - ty) + (d01 * (1 - tx) + d11 * tx) * ty;
      }
    }
    const res = normalizeDepthMap(nRaw, nw, nh, noisyState, 0.24, {
      enhanceSubjects: true,
      motionAdaptive: true,
      spatialSmooth: true,
      rgb: nRgb,
    });
    const curNorm = unpackDepth16ToFloat32(res.depth16);
    if (f >= 2 && prevRaw && prevNorm) {
      for (let y = 4; y < nh - 4; y++) {
        for (let x = 4; x < nw - 4; x++) {
          if (x >= 32 && x <= 64) continue;
          const idx = y * nw + x;
          rawMadSum += Math.abs(nRaw[idx] - prevRaw[idx]);
          normMadSum += Math.abs(curNorm[idx] - prevNorm[idx]);
          madCount++;
        }
      }
    }
    prevRaw = nRaw;
    prevNorm = curNorm;
    lastNorm = curNorm;
    noisyState = res.nextState;
  }
  const noisyDepthFlickerAmplRatio = Number(
    (normMadSum / Math.max(1e-6, rawMadSum) + (madCount > 0 ? 0 : 1)).toFixed(4),
  );

  const noisyGuided = simulateJbuGuidedDepth(lastNorm, nRgb, nw, nh, 1 / nLoW, 1 / nLoH);
  const nTrueEdge: Array<[number, number]> = [];
  const nPredEdge: Array<[number, number]> = [];
  for (let y = 3; y < nh - 3; y++) {
    for (let x = 3; x < nw - 3; x++) {
      const onTrueRect =
        ((x === 40 || x === 56) && y >= 12 && y <= 42) || ((y === 12 || y === 42) && x >= 40 && x <= 56);
      if (onTrueRect) nTrueEdge.push([x, y]);
      const idx = y * nw + x;
      const gx = Math.abs(noisyGuided[idx + 1] - noisyGuided[idx - 1]);
      const gy = Math.abs(noisyGuided[idx + nw] - noisyGuided[idx - nw]);
      if (gx > 0.2 || gy > 0.2) nPredEdge.push([x, y]);
    }
  }
  const nTpR = nTrueEdge.filter((p) => nearAny(p, nPredEdge)).length;
  const nTpP = nPredEdge.filter((p) => nearAny(p, nTrueEdge)).length;
  const nRec = nTpR / Math.max(1, nTrueEdge.length);
  const nPre = nTpP / Math.max(1, nPredEdge.length);
  const noisyJbuBoundaryF1 = Number(((2 * nPre * nRec) / Math.max(1e-6, nPre + nRec)).toFixed(4));

  const nGB = new Float32Array(nw * nh);
  const nGG = new Float32Array(nw * nh);
  const nGA = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const i = y * nw + x;
      let minBg = noisyGuided[i];
      for (let dy = -3; dy <= 3; dy++) {
        const sy = Math.max(0, Math.min(nh - 1, y + dy));
        for (let dx = -10; dx <= 10; dx++) {
          const sx = Math.max(0, Math.min(nw - 1, x + dx));
          minBg = Math.min(minBg, noisyGuided[sy * nw + sx]);
        }
      }
      nGB[i] = minBg;
      let maxOuter = noisyGuided[i];
      for (const ox of [-3, 3]) {
        maxOuter = Math.max(maxOuter, noisyGuided[y * nw + Math.max(0, Math.min(nw - 1, x + ox))]);
      }
      for (const oy of [-3, 3]) {
        maxOuter = Math.max(maxOuter, noisyGuided[Math.max(0, Math.min(nh - 1, y + oy)) * nw + x]);
      }
      const dL = noisyGuided[y * nw + Math.max(0, x - 1)];
      const dR = noisyGuided[y * nw + Math.min(nw - 1, x + 1)];
      const dU = noisyGuided[Math.max(0, y - 1) * nw + x];
      const dD = noisyGuided[Math.min(nh - 1, y + 1) * nw + x];
      nGG[i] = Math.max(
        Math.abs(noisyGuided[i] - dL),
        Math.abs(noisyGuided[i] - dR),
        Math.abs(noisyGuided[i] - dU),
        Math.abs(noisyGuided[i] - dD),
      );
      const tEff = Math.max(0, Math.min(1, (noisyGuided[i] - minBg - 0.12) / 0.12));
      const tRim = Math.max(0, Math.min(1, (maxOuter - noisyGuided[i] - 0.1) / 0.14));
      nGA[i] = Math.max(tEff * tEff * (3 - 2 * tEff), tRim * tRim * (3 - 2 * tRim) * 0.96);
    }
  }
  const nInpainted = simulateBgInpaint2Pass(nRgbF, noisyGuided, nGB, nGA, nw, nh, nGG);
  let nBleedMae = 0;
  let nBleedCnt = 0;
  for (let y = 16; y <= 38; y++) {
    for (let x = 43; x <= 53; x++) {
      const i4 = (y * nw + x) * 4;
      const i3 = (y * nw + x) * 3;
      nBleedMae +=
        (Math.abs(nInpainted[i4] - nBgRef[i3]) +
          Math.abs(nInpainted[i4 + 1] - nBgRef[i3 + 1]) +
          Math.abs(nInpainted[i4 + 2] - nBgRef[i3 + 2])) /
        3;
      nBleedCnt++;
    }
  }
  const noisyInpaintBleedMaeU8 = Number((nBleedMae / Math.max(1, nBleedCnt)).toFixed(2));

  if (jbuBoundaryF1 < 0.85) issues.push(`JBU boundary F1 too low (${jbuBoundaryF1} < 0.85)`);
  if (jbuSameColorEdgeRetention < 0.85) {
    issues.push(`JBU same-color edge retention too low (${jbuSameColorEdgeRetention} < 0.85)`);
  }
  if (!jbuShaderParity) issues.push('JBU shader constants drifted from simulateJbuGuidedDepth');
  if (linearDepthSpearmanRho < 0.99 || linearDepthDelta125 < 0.95) {
    issues.push(
      `Linear depth conversion degraded (rho=${linearDepthSpearmanRho}, d1.25=${linearDepthDelta125})`,
    );
  }
  if (maxSmoothDisparityGradient > 0.45) {
    issues.push(`Smooth disparity gradient ${maxSmoothDisparityGradient} exceeded 0.45 (< 1.0 limit)`);
  }
  if (maxSustainedVergenceSlewDegPerSec > 3.0) {
    issues.push(`Vergence slew ${maxSustainedVergenceSlewDegPerSec} deg/s exceeded 3.0 deg/s`);
  }
  if (!letterboxDetectOk || !pillarboxDetectOk || !blackFadeRejectedOk || letterboxBorderStepMax > 0.02) {
    issues.push('Letterbox / pillarbox / black-fade boundary guard failed');
  }
  if (blackFadeStd > 0.01) issues.push(`Black-fade frame non-flat std=${blackFadeStd}`);
  if (subtitleIntraBoxStd > 0.02)
    issues.push(`Subtitle depth failed rigid plane lock (std=${subtitleIntraBoxStd})`);
  if (wakeReleaseResidual > 0.12) issues.push(`Wake release left residual ghost (${wakeReleaseResidual})`);
  if (staticBgLockDrift > 0.015) issues.push(`Static background lock drifted (${staticBgLockDrift})`);
  if (fastMotionFalseCut || !realCutDetected) {
    issues.push(`Cut discrimination failed (falseCut=${fastMotionFalseCut}, realCut=${realCutDetected})`);
  }
  if (noisyDepthFlickerAmplRatio > 0.85) {
    issues.push(`Noisy depth temporal flicker ratio (${noisyDepthFlickerAmplRatio}) > 0.85`);
  }
  if (noisyJbuBoundaryF1 < 0.72) {
    issues.push(`Noisy misaligned JBU boundary F1 (${noisyJbuBoundaryF1}) < 0.72`);
  }
  if (noisyInpaintBleedMaeU8 > 18.0) {
    issues.push(`Noisy inpaint background MAE (${noisyInpaintBleedMaeU8}) > 18.0 u8`);
  }

  let score = 100;
  score -= Math.min(20, Math.max(0, 0.85 - jbuBoundaryF1) * 100);
  score -= Math.min(20, Math.max(0, 0.85 - jbuSameColorEdgeRetention) * 100);
  if (!jbuShaderParity) score -= 20;
  score -= Math.min(15, Math.max(0, 0.99 - linearDepthSpearmanRho) * 400);
  score -= Math.min(15, Math.max(0, maxSmoothDisparityGradient - 0.45) * 40);
  score -= Math.min(15, Math.max(0, maxSustainedVergenceSlewDegPerSec - 3.0) * 10);
  if (!letterboxDetectOk || !pillarboxDetectOk || !blackFadeRejectedOk) score -= 20;
  score -= Math.min(15, Math.max(0, letterboxBorderStepMax - 0.02) * 200);
  score -= Math.min(15, Math.max(0, subtitleIntraBoxStd - 0.02) * 200);
  score -= Math.min(15, Math.max(0, wakeReleaseResidual - 0.12) * 100);
  if (fastMotionFalseCut || !realCutDetected) score -= 20;
  score -= Math.min(15, Math.max(0, noisyDepthFlickerAmplRatio - 0.85) * 40);
  score -= Math.min(15, Math.max(0, 0.72 - noisyJbuBoundaryF1) * 100);
  score -= Math.min(15, Math.max(0, noisyInpaintBleedMaeU8 - 18.0) * 2);

  const headroomScore = clampScore(
    headroomRamp(jbuBoundaryF1, 0.75, 1.0) * 0.18 +
      headroomRamp(jbuSameColorEdgeRetention, 0.7, 0.96) * 0.14 +
      headroomRamp(maxSmoothDisparityGradient, 0.45, 0.05) * 0.14 +
      headroomRamp(wakeReleaseResidual, 0.15, 0.0) * 0.12 +
      headroomRamp(subtitleIntraBoxStd, 0.03, 0.0) * 0.08 +
      headroomRamp(letterboxBorderStepMax, 0.03, 0.0) * 0.08 +
      headroomRamp(noisyDepthFlickerAmplRatio, 0.9, 0.0) * 0.08 +
      headroomRamp(noisyJbuBoundaryF1, 0.55, 1.0) * 0.1 +
      headroomRamp(noisyInpaintBleedMaeU8, 35.0, 0.0) * 0.08,
  );

  return {
    name: 'Wild Media, Boundary Recall & Perceptual Rate Guards',
    score: clampScore(score),
    headroomScore,
    passed: issues.length === 0,
    metrics: {
      jbuBoundaryF1,
      jbuSameColorEdgeRetention,
      jbuShaderParity,
      linearDepthSpearmanRho,
      linearDepthDelta125,
      maxSmoothDisparityGradient,
      maxSustainedVergenceSlewDegPerSec,
      letterboxDetectOk,
      pillarboxDetectOk,
      blackFadeRejectedOk,
      letterboxBorderStepMax,
      blackFadeStd,
      subtitleIntraBoxStd,
      wakeReleaseResidual,
      staticBgLockDrift,
      fastMotionFalseCut,
      realCutDetected,
      noisyDepthFlickerAmplRatio,
      noisyJbuBoundaryF1,
      noisyInpaintBleedMaeU8,
    },
    issues,
  };
}

export function evaluateSpatializerObjective(): SpatializerEvaluationReport {
  const stereoPopAndDepth = evaluateStereoPopAndDepth();
  const antiWavingAndTemporalStability = evaluateAntiWavingAndTemporalStability();
  const antiFlickerSmoothness = evaluateAntiFlickerSmoothness();
  const hudLegibilityAndLayout = evaluateHudLegibilityAndLayout();
  const spatialAudioFidelity = evaluateSpatialAudioFidelity();
  const xrMaxResolutionUtilization = evaluateXrMaxResolutionUtilization();
  const silhouetteAntiAliasing = evaluateSilhouetteAntiAliasing();
  const videoUpscalingQuality = evaluateVideoUpscalingQuality();
  const lowEndDevicePerformance = evaluateLowEndDevicePerformance();
  const peopleInVideo3dFidelity = evaluatePeopleInVideo3dFidelity();
  const geometricDistortionFidelity = evaluateGeometricDistortionFidelity();
  const productionWildMediaAndBoundaryFidelity = evaluateProductionWildMediaAndBoundaryFidelity();

  const weighted =
    stereoPopAndDepth.score * 0.11 +
    peopleInVideo3dFidelity.score * 0.11 +
    geometricDistortionFidelity.score * 0.16 +
    silhouetteAntiAliasing.score * 0.09 +
    antiWavingAndTemporalStability.score * 0.14 +
    antiFlickerSmoothness.score * 0.05 +
    hudLegibilityAndLayout.score * 0.03 +
    spatialAudioFidelity.score * 0.02 +
    xrMaxResolutionUtilization.score * 0.02 +
    videoUpscalingQuality.score * 0.08 +
    lowEndDevicePerformance.score * 0.08 +
    productionWildMediaAndBoundaryFidelity.score * 0.11;
  const overallScore = clampScore(weighted);
  const weightedHeadroom =
    stereoPopAndDepth.headroomScore * 0.11 +
    peopleInVideo3dFidelity.headroomScore * 0.11 +
    geometricDistortionFidelity.headroomScore * 0.16 +
    silhouetteAntiAliasing.headroomScore * 0.09 +
    antiWavingAndTemporalStability.headroomScore * 0.14 +
    antiFlickerSmoothness.headroomScore * 0.05 +
    hudLegibilityAndLayout.headroomScore * 0.03 +
    spatialAudioFidelity.headroomScore * 0.02 +
    xrMaxResolutionUtilization.headroomScore * 0.02 +
    videoUpscalingQuality.headroomScore * 0.08 +
    lowEndDevicePerformance.headroomScore * 0.08 +
    productionWildMediaAndBoundaryFidelity.headroomScore * 0.11;
  const overallHeadroomScore = clampScore(weightedHeadroom);
  const allPassed =
    stereoPopAndDepth.passed &&
    peopleInVideo3dFidelity.passed &&
    geometricDistortionFidelity.passed &&
    silhouetteAntiAliasing.passed &&
    antiWavingAndTemporalStability.passed &&
    antiFlickerSmoothness.passed &&
    hudLegibilityAndLayout.passed &&
    spatialAudioFidelity.passed &&
    xrMaxResolutionUtilization.passed &&
    videoUpscalingQuality.passed &&
    lowEndDevicePerformance.passed &&
    productionWildMediaAndBoundaryFidelity.passed;

  const coreVisualHeadrooms = [
    stereoPopAndDepth.headroomScore,
    peopleInVideo3dFidelity.headroomScore,
    geometricDistortionFidelity.headroomScore,
    silhouetteAntiAliasing.headroomScore,
    antiWavingAndTemporalStability.headroomScore,
    productionWildMediaAndBoundaryFidelity.headroomScore,
  ].sort((a, b) => a - b);
  const worst3VisualMean = (coreVisualHeadrooms[0] + coreVisualHeadrooms[1] + coreVisualHeadrooms[2]) / 3;
  const strictVrScore = clampScore(0.65 * overallHeadroomScore + 0.35 * worst3VisualMean);
  const strictGrade = classifyStrictVrGrade(strictVrScore);
  const bottlenecks = [
    { category: stereoPopAndDepth.name, score: stereoPopAndDepth.headroomScore },
    { category: peopleInVideo3dFidelity.name, score: peopleInVideo3dFidelity.headroomScore },
    { category: geometricDistortionFidelity.name, score: geometricDistortionFidelity.headroomScore },
    { category: silhouetteAntiAliasing.name, score: silhouetteAntiAliasing.headroomScore },
    { category: antiWavingAndTemporalStability.name, score: antiWavingAndTemporalStability.headroomScore },
    { category: antiFlickerSmoothness.name, score: antiFlickerSmoothness.headroomScore },
    { category: hudLegibilityAndLayout.name, score: hudLegibilityAndLayout.headroomScore },
    { category: spatialAudioFidelity.name, score: spatialAudioFidelity.headroomScore },
    { category: xrMaxResolutionUtilization.name, score: xrMaxResolutionUtilization.headroomScore },
    { category: videoUpscalingQuality.name, score: videoUpscalingQuality.headroomScore },
    { category: lowEndDevicePerformance.name, score: lowEndDevicePerformance.headroomScore },
    {
      category: productionWildMediaAndBoundaryFidelity.name,
      score: productionWildMediaAndBoundaryFidelity.headroomScore,
    },
  ]
    .sort((a, b) => a.score - b.score)
    .slice(0, 3);
  const evalConfidencePct = 38;
  const confidenceGaps = [
    'Live ONNX DA-V2 Q4 inference accuracy & temporal failure modes',
    'Live WebGL2 GPU shader rasterization & multi-pass blending',
    'Diverse real video motion, cuts & multi-subject occlusions',
    'Physical HMD optics, thermal pacing & human psychophysics',
  ];

  const grade: SpatializerEvaluationReport['grade'] =
    overallScore >= 97
      ? 'A+'
      : overallScore >= 90
        ? 'A'
        : overallScore >= 80
          ? 'B'
          : overallScore >= 70
            ? 'C'
            : 'F';

  return {
    overallScore,
    overallHeadroomScore,
    strictVrScore,
    strictGrade,
    evalConfidencePct,
    confidenceGaps,
    bottlenecks,
    grade,
    passed: allPassed,
    categories: {
      stereoPopAndDepth,
      peopleInVideo3dFidelity,
      geometricDistortionFidelity,
      silhouetteAntiAliasing,
      antiWavingAndTemporalStability,
      antiFlickerSmoothness,
      hudLegibilityAndLayout,
      spatialAudioFidelity,
      xrMaxResolutionUtilization,
      videoUpscalingQuality,
      lowEndDevicePerformance,
      productionWildMediaAndBoundaryFidelity,
    },
  };
}

export function formatEvaluationSummary(report: SpatializerEvaluationReport): string {
  const lines = [
    `=== Strict VR Eval: ${report.strictVrScore}/100 (Grade ${report.strictGrade}) | ` +
      `Gate Compliance: ${report.overallScore}/100 (${report.passed ? 'PASS' : 'FAIL'}) | ` +
      `Eval Confidence: ${report.evalConfidencePct}% (Synthetic Only) ===`,
    `    Bottlenecks: ${report.bottlenecks.map((b) => `${b.category}=${b.score}`).join(' | ')}`,
  ];
  for (const cat of Object.values(report.categories)) {
    lines.push(
      `  [${cat.passed ? 'PASS' : 'FAIL'}] ${cat.name}: ` +
        `Gate ${cat.score}/100 | Headroom ${cat.headroomScore}/100 | ${JSON.stringify(cat.metrics)}`,
    );
    for (const issue of cat.issues) {
      lines.push(`         ! ${issue}`);
    }
  }
  return lines.join('\n');
}
