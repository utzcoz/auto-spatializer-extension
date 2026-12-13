# Automatic 2D-to-3D Depth Spatialization: An Industry and Research Survey

**Abstract** — Automatic 2D-to-3D depth spatialization converts standard monocular images and video streams into stereoscopic or six-degree-of-freedom (6DoF) spatial views without multiview capture rigs or explicit artist rotoscoping. Driven by affine-invariant foundation depth models, temporal video stabilization, perceptual disparity retargeting, layered view synthesis, and real-time inpainting, automated pipelines now operate across theatrical conversion suites, broadcast infrastructure, cloud video services, standalone head-mounted displays (HMDs), and client-side browser runtimes. This survey synthesizes the algorithmic foundations, system architectures, perceptual comfort bounds, production failure modes, and evaluation methodologies shaping modern 2D-to-3D spatialization.

**Index Terms** — 2D-to-3D conversion, monocular depth estimation, depth-image-based rendering, layered depth images, multiplane images, disocclusion inpainting, stereoscopic comfort, vergence-accommodation conflict, real-time XR rendering.

*Repository note: for the concrete browser/WebXR implementation in this repository, see [ARCHITECTURE.md](../ARCHITECTURE.md), and for its companion super-resolution survey, see [video-upscaling-overview.md](video-upscaling-overview.md).*

---

## Table of Contents

1. [Introduction & Formal Problem Formulation](#1-introduction--formal-problem-formulation)
2. [Industry Deployment Archetypes & System Taxonomy](#2-industry-deployment-archetypes--system-taxonomy)
3. [Monocular Depth Estimation](#3-monocular-depth-estimation)
4. [Video Depth & Temporal Consistency](#4-video-depth--temporal-consistency)
5. [Edge-Aware Depth Refinement & Upsampling](#5-edge-aware-depth-refinement--upsampling)
6. [Stereoscopic Vision, Perception & Visual Comfort](#6-stereoscopic-vision-perception--visual-comfort)
7. [Disparity Mapping & Depth Retargeting](#7-disparity-mapping--depth-retargeting)
8. [Scene Representations & View Synthesis](#8-scene-representations--view-synthesis)
9. [Disocclusion Inpainting](#9-disocclusion-inpainting)
10. [Real-Time XR Display, Anti-Aliasing & Spatial Upscaling](#10-real-time-xr-display-anti-aliasing--spatial-upscaling)
11. [Production Failure Modes & Edge-Case Engineering](#11-production-failure-modes--edge-case-engineering)
12. [Benchmarks, Datasets & Evaluation Methodology](#12-benchmarks-datasets--evaluation-methodology)
13. [Open Challenges & Future Directions](#13-open-challenges--future-directions)
14. [References](#14-references)

---

## 1. Introduction & Formal Problem Formulation

### 1.1 Problem Statement

Given an uncalibrated monocular image or video sequence $\mathcal{I} = \{I_t(x,y)\}_{t=1}^T$ defined over spatial domain $\Omega \subset \mathbb{R}^2$ and a target binocular or head-tracked view specification $\mathcal{P}_t = (P_{L,t}, P_{R,t}, K_{\text{out}})$, automatic 2D-to-3D spatialization seeks a synthesis operator $\Phi$ producing left and right views:

$$
(\hat{I}_{L,t}, \hat{I}_{R,t}) = \Phi\big(I_{\le t}, \mathcal{P}_t \mid \theta_{\text{comfort}}, \mathcal{B}_{\text{latency}}\big)
$$

subject to five coupled objectives:

1. **Geometric plausibility:** Relative depth ordering and surface curvature must match monocular pictorial cues (occlusion, perspective convergence, shading, atmospheric perspective, and familiar size).
2. **Disocclusion completeness:** Regions hidden from the monocular reference camera that become visible at $(P_{L,t}, P_{R,t})$ must be hallucinated or interpolated without foreground color bleeding or blurry seams.
3. **Temporal coherence:** Adjacent frames must avoid global scale-shift pumping, high-frequency per-pixel shimmer, trailing wakes behind moving objects, and cross-cut ghosting.
4. **Stereoscopic visual comfort:** On-screen horizontal disparity and its time derivatives must remain within binocular fusion and vergence–accommodation comfort bounds $\theta_{\text{comfort}}$, with zero unintended vertical disparity.
5. **Compute and latency compliance:** Live systems must sustain real-time cadence within budget $\mathcal{B}_{\text{latency}}$ (for example, $\le 11.1\text{ ms}$ GPU display render time for $90\text{ Hz}$ HMDs).

```mermaid
flowchart LR
  I["Monocular Input Frames I_t(x,y)"] --> D["Depth Estimation: D_t"]
  D --> R["Edge-Aware Refinement: JBU / Guided Filter"]
  R --> ST["Temporal Stabilization: Flow + Alignment + Cut Reset"]
  ST --> M["Perceptual Disparity Retargeting"]
  M --> REP["Scene Representation: DIBR / Layers / Mesh / MPI / 3DGS"]
  REP --> INP["Disocclusion Inpainting"]
  INP --> XRR["Off-Axis Projection + Silhouette AA + Spatial Upscaling"]
  XRR --> OUT["Stereo / 6DoF Views I_L, I_R"]
  OUT -. "Comfort & Latency Feedback" .-> M
```

### 1.2 Historical Evolution

Two decades of academic research and commercial tooling separate early heuristic depth-propagation methods from modern neural foundation pipelines.

```mermaid
flowchart TD
  subgraph Era1["Era 1: Geometry and Heuristics (1998-2012)"]
    E1["Layered Depth Images (1998)"] --> E2["DIBR for 3D-TV (2004)"]
    E2 --> E3["Automatic Photo Pop-up (2005)"]
    E3 --> E4["Make3D Markov Random Field (2009)"]
    E4 --> E5["Non-Parametric Depth Transfer (2012)"]
  end
  subgraph Era2["Era 2: Task-Specific Supervised CNNs (2014-2019)"]
    S1["Eigen Multi-Scale CNN (2014)"] --> S2["Deep3D Direct Stereo CNN (2016)"]
    S2 --> S3["Self-Supervised Monodepth (2017-2019)"]
    S3 --> S4["Stereo Magnification MPI (2018)"]
  end
  subgraph Era3["Era 3: Zero-Shot Foundation Models (2020-2023)"]
    Z1["MiDaS Affine-Invariant Loss (2020)"] --> Z2["Context-Aware 3D LDI Photo (2020)"]
    Z2 --> Z3["DPT Vision Transformer (2021)"]
    Z3 --> Z4["Metric3D / ZoeDepth (2023)"]
  end
  subgraph Era4["Era 4: Synthetic-Distilled & Generative Pipelines (2024+)"]
    G1["Depth Anything V1/V2 (2024)"] --> G2["Marigold & Depth Pro (2024-2025)"]
    G2 --> G3["DepthCrafter & Video Depth Anything (2025)"]
    G3 --> G4["Generative Diffusion Stereo Conversion (2024+)"]
  end
  Era1 --> Era2 --> Era3 --> Era4
```

A defining lesson across these four eras is that **monocular depth error alone poorly predicts perceived 3D quality**. A numerically accurate inverse-depth map still fails perceptual evaluation if depth discontinuities suffer from background halos, if foreground people flatten due to narrow local contrast ("cardboard effect"), or if unstable global scaling pumps background walls back and forth across frames.

---

## 2. Industry Deployment Archetypes & System Taxonomy

Commercial spatializers operate under sharply different accuracy, power, and interactivity envelopes. An algorithm optimal for offline cinema remastering is typically infeasible inside a mobile WebGPU worker or an HMD compositor.

```mermaid
flowchart TD
  SYS["Production 2D-to-3D Industry Systems"] --> OFF["Offline / High-Compute"]
  SYS --> LIVE["Real-Time / Interactive"]
  OFF --> VFX["Theatrical VFX Stereo Conversion"]
  OFF --> CLD["Cloud Generative Video Conversion"]
  LIVE --> BRC["Broadcast 3D-TV & Sports Appliances"]
  LIVE --> HMD["Standalone HMD Runtime Spatialization"]
  LIVE --> WEB["Browser / Edge Client-Side WebXR"]
```

### 2.1 Comparative Industry System Matrix

| Dimension | Theatrical VFX Conversion | Broadcast / Live Sports | Cloud Generative Video | Standalone HMD Runtime | Browser / Client-Side WebXR |
|---|---|---|---|---|---|
| **Primary Goal** | Artistic frame-accurate cinema stereo | Live zero-setup stereo TV / sports | High-realism on-demand spatial video | Seamless OS-level 6DoF media viewing | Zero-upload privacy-preserving web 3D |
| **Inference Latency Budget** | Hours to days per feature reel | 16–50 ms end-to-end hardware | 0.5–10 s per frame (GPU cluster) | 15–45 ms asynchronous + 90 Hz reprojection | 25–120 ms inference + 90 Hz WebGL2 draw |
| **Depth Estimator** | Artist keyframes + rotoscoped layers + NNs | FPGA / tensor ASIC disparity + optical flow | Video diffusion / multi-frame transformers | Quantized ViT / compact multi-scale CNN | INT4/FP16 ONNX ViT (WebGPU / WASM SIMD) |
| **View Representation** | Multi-layer alpha plates + 3D proxy meshes | DIBR + bilateral hole filling | Forward-warp + video diffusion outpainting | Dynamic LDI / multi-layer mesh + timewarp | Two-layer GPU mesh + guided 16-bit depth |
| **Inpainting Method** | Compositor paint, clean plates, PatchMatch | Edge-directed / anisotropic background fill | Temporal video diffusion inpainting | Multi-pass shader ray march / light neural fill | Premultiplied 2-pass ray march + diffusion |
| **Dominant Bottleneck** | Labor cost, sub-pixel hair & translucency | Broadcast frame-lock & logo/ticker handling | Temporal coherence & cloud GPU cost | Thermal throttling & memory bandwidth | Host CORS / DRM media access & CPU/GPU budgets |

---

## 3. Monocular Depth Estimation

### 3.1 Depth Output Spaces and Training Objectives

Monocular networks predict depth in distinct coordinate parameterizations:

| Representation | Mathematical Relation to Distance $Z$ | Camera Intrinsics Needed? | Suitability for View Synthesis |
|---|---|---|---|
| **Metric depth** | Direct $d = Z$ (meters) | Implicitly learned or conditioned on $f$ | Preserves true scale and parallax; can fail under focal-length shift |
| **Affine-invariant depth** | $Z \approx s \cdot d + t$ ($s > 0$) | No | Good up to projective ambiguity; requires linear-to-disparity clamping near 0 |
| **Affine-invariant disparity** | $d \approx s \cdot Z^{-1} + t$ | No | Numerically ideal for stereo: distant sky clusters cleanly near 0 |
| **Ordinal / relative depth** | $\text{sign}(Z_i - Z_j)$ only | No | Preserves occlusion ordering; causes severe shape flattening ("cardboard") |
| **Canonical 3D point map** | $\mathbf{X}(x,y) = (X, Y, Z) \in \mathbb{R}^3$ | Estimated jointly with FoV | Enables direct 3D mesh / Gaussian unprojection with minimal shear |

### 3.2 Foundational and Modern Model Families

#### Eigen et al. (2014): Multi-Scale CNN and Scale-Invariant Log Loss

Eigen et al. established deep monocular depth estimation using a coarse global network concatenated with a fine local refinement network, trained with a scale-invariant logarithmic loss ($d_i = \log y_i - \log y_i^*$):

$$
L_{\text{SI}}(y, y^*) = \frac{1}{n}\sum_{i=1}^n d_i^2 - \frac{\lambda}{n^2}\left(\sum_{i=1}^n d_i\right)^2
$$

```mermaid
flowchart LR
  IMG["Input RGB Image"] --> CN["Coarse Network: Convs + FC (Global Layout)"]
  IMG --> FN1["Fine Network: Early Local Convs"]
  CN --> CAT["Upsample & Concatenate Feature Maps"]
  FN1 --> CAT
  CAT --> FN2["Fine Refinement Convolutions"]
  FN2 --> PRED["Predicted Log-Depth Map"]
  PRED --> SIL["Scale-Invariant Loss L_SI"]
```

When $\lambda = 1$, global exposure or scene scale multipliers induce zero penalty, foreshadowing modern affine-invariant training.

#### Monodepth & Monodepth2 (2017–2019): Self-Supervision via View Synthesis

Rather than requiring laser depth ground truth, Monodepth predicts stereo disparity maps from calibrated stereo pairs and minimizes photometric reconstruction error alongside left–right disparity consistency and edge-aware smoothness. Monodepth2 extends self-supervision to monocular video by taking the per-pixel minimum reprojection loss across adjacent frames (eliminating occlusion penalties), auto-masking stationary pixels that violate camera-motion assumptions, and sampling at full input resolution to avoid texture-copy artifacts.

```mermaid
flowchart LR
  IL["Left Image I_L"] --> NET["Shared Depth Encoder-Decoder"]
  NET --> DL["Disparity D_L"]
  NET --> DR["Disparity D_R"]
  IR["Right Image I_R"] --> WARP["Differentiable Bilinear Warp (I_R by D_L)"]
  DL --> WARP
  WARP --> RECON["Reconstructed Left I_L_hat"]
  RECON --> PHOTO["Photometric Loss: SSIM + L1 vs I_L"]
  DL --> LR["Left-Right Consistency Loss"]
  DR --> LR
  DL --> SMOOTH["Edge-Aware Disparity Smoothness"]
```

#### MiDaS (2020): Affine-Invariant Multi-Dataset Mixing

Monocular depth generalized dramatically once MiDaS harmonized incompatible datasets—3D movies (uncalibrated stereo disparity), Structure-from-Motion (up-to-scale 3D points), and RGB-D sensors (metric meters)—by solving closed-form per-image least-squares scale and shift alignment $(s, t) = \arg\min \sum_i (s \cdot d_i + t - d_i^*)^2$ inside a trimmed scale-and-shift-invariant loss ($L_{\text{SSI}}$) plus a multi-scale gradient-matching loss ($L_{\text{grad}}$).

```mermaid
flowchart TD
  D1["3D Movies: Uncalibrated Disparity"] --> MIX["Pareto Multi-Dataset Sampling"]
  D2["SfM Point Clouds: Up-to-Scale Depth"] --> MIX
  D3["LiDAR & RGB-D: Metric Depth"] --> MIX
  MIX --> BB["Shared Encoder-Decoder"]
  BB --> DP["Predicted Disparity d"]
  DP --> ALIGN["Closed-Form Per-Image Affine Alignment (s, t)"]
  GT["Target Depth d*"] --> ALIGN
  ALIGN --> LSSI["Scale-and-Shift-Invariant Residual Loss"]
  ALIGN --> LGRAD["Multi-Scale Spatial Gradient Loss"]
```

#### DPT (2021): Dense Prediction Transformers

Convolutional encoders suffer from shrinking effective receptive fields across downsampling stages. Dense Prediction Transformers replace CNN encoders with Vision Transformer (ViT) patch embeddings ($14\times 14$ or $16\times 16$ patches), preserving full-image global context at every layer via multi-head self-attention before reassembling intermediate token grids into dense multi-scale feature pyramids.

```mermaid
flowchart LR
  X["Input Image"] --> P["Patch Embed + Pos Encoding"]
  P --> T1["ViT Blocks 1-3"] --> T2["ViT Blocks 4-6"] --> T3["ViT Blocks 7-9"] --> T4["ViT Blocks 10-12"]
  T1 --> R1["Reassemble 1/4"]
  T2 --> R2["Reassemble 1/8"]
  T3 --> R3["Reassemble 1/16"]
  T4 --> R4["Reassemble 1/32"]
  R4 --> FU4["RefineNet Fusion"] --> FU3["RefineNet Fusion"] --> FU2["RefineNet Fusion"] --> FU1["RefineNet Fusion"]
  FU1 --> HEAD["Dense Disparity / Depth Head"]
```

#### Depth Anything V1 & V2 (2024): Data-Engine & Synthetic Distillation

Depth Anything V1 scaled affine-invariant ViT training to 62M unlabeled images through automatic teacher pseudo-labeling, strong spatial/color perturbations (including CutMix), and semantic feature alignment against frozen DINOv2 representations. Depth Anything V2 diagnosed that real-world sensor datasets contain systematic errors on thin hair, transparent glass, and foliage; training the giant teacher exclusively on precise photorealistic synthetic renders before distilling compact students on pseudo-labeled real images yielded dramatically cleaner occlusion boundaries.

```mermaid
flowchart LR
  SYN["Synthetic Renders (Exact Edges, Hair, Glass)"] --> TEA["High-Capacity Synthetic Teacher"]
  TEA --> PSEUDO["Pseudo-Label 62M Real Images"]
  UNL["Real Unlabeled Corpus"] --> PSEUDO
  PSEUDO --> STU["Compact ViT Student (Small / Base / Large)"]
  UNL --> AUG["Strong Augmentations + DINOv2 Feature Loss"]
  AUG --> STU
  STU --> OUT["Sharp Zero-Shot Affine Disparity"]
```

#### Generative & Sharp-Metric Models (2024–2025): Marigold, Depth Pro & MoGe-2

Recent foundation models explore two complementary directions:
- **Diffusion priors (Marigold, 2024):** Repurposes latent text-to-image diffusion backbones fine-tuned on clean synthetic depth, trading multi-step denoising latency for rich structural priors on complex scenes.
- **Sharp metric ViTs (Depth Pro, 2025):** Combines multi-scale patch crops inside an efficient ViT architecture with focal-length estimation and boundary-recall losses to produce crisp hair-level metric depth in sub-second GPU runs.
- **Geometry-aware 3D point maps (MoGe-2, 2025):** Predicts affine-invariant 3D surface coordinates $(X, Y, Z)$ and confidence/sky masks directly with explicit focal-length disentanglement, minimizing radial perspective distortion during 6DoF mesh unprojection.

### 3.3 Comparative Model Matrix

| Model Family | Backbone | Supervision Strategy | Output Space | Boundary Fidelity | Typical Latency Tier |
|---|---|---|---|---|---|
| **Eigen et al. (2014)** | Multi-scale CNN | Supervised RGB-D | Log metric depth | Coarse / blurry | Fast (legacy baseline) |
| **Monodepth2 (2019)** | ResNet U-Net | Self-supervised video/stereo | Relative disparity | Moderate | Very fast |
| **MiDaS v3 / DPT (2021)** | ViT / Hybrid | Mixed heterogeneous affine | Affine disparity | Good | Moderate |
| **Depth Anything V2 Small** | DINOv2 ViT-S | Synthetic teacher -> real student | Affine disparity | High | Real-time (WebGPU / mobile) |
| **MoGe-2 ViT-S** | ViT + Point Head | Multi-domain 3D point maps | Linear ray $Z$ + mask | High | Real-time to interactive |
| **Depth Pro (2025)** | Multi-scale ViT | Synthetic + boundary F1 + FoV | Metric depth | Very high (hair/thin ribs) | Interactive (~100–300 ms GPU) |
| **Marigold (2024)** | Latent Diffusion | Synthetic latent denoising | Affine depth | High (stochastic variance) | Offline (~1–5 s GPU) |

---

## 4. Video Depth & Temporal Consistency

Running per-frame monocular estimators independently on video produces severe binocular artifacts because affine scale $(s_t)$ and shift $(t_t)$ are unconstrained across frames.

### 4.1 Taxonomy of Temporal Failure Modes

1. **Global Scale/Shift Pumping ("Breathing"):** As a person steps closer or raises a hand, the top depth quantile shifts upward, compressing stationary background walls toward the camera.
2. **High-Frequency Frame Shimmer:** Per-patch ViT noise causes static wall pixels to fluctuate by $\pm 1\text{–}3\text{ px}$ of disparity between frames, far above human stereopsis detection thresholds.
3. **Motion Wake Ghosting:** Strong temporal exponential moving averages (EMA) leave a phantom depth trail in pixels just uncovered behind a moving silhouette, bulging the background behind the moving subject.
4. **Hard-Cut & Dissolve Stale Bleed:** Naive temporal filtering smears Scene A's depth map into Scene B across an editorial cut or cross-dissolve.

### 4.2 Temporal Stabilization Algorithms

#### Optical-Flow Warping & Motion-Adaptive EMA (Real-Time Streaming)

Streaming systems maintain continuity between asynchronous AI inference frames (often running at $15\text{–}30\text{ Hz}$) and high-rate display refresh ($90\text{–}120\text{ Hz}$) using dense optical flow and selective temporal locking:

1. **Static-Pixel Affine Alignment:** Over image pixels whose full 3-channel RGB difference stays near zero ($\max(|\Delta R|,|\Delta G|,|\Delta B|) < \tau_{\text{static}}$), solve a closed-form 1D linear regression $(s, b)$ aligning the raw depth frame to the running background anchor so approaching subjects cannot pump stationary geometry.
2. **RGB-Confirmed Scene-Cut Reset:** Confirm hard cuts only when both frame-wide visual RGB statistics (`meanDiff`, `changedFrac`) and normalized depth divergence exceed thresholds, preventing a large entering subject on a static tripod shot from triggering a sudden global slam.
3. **Asymmetric Disocclusion Release + Motion-Adaptive EMA:** Lock RGB-static background pixels tightly (tiny $\alpha_{\text{static}} \approx 0.02$), smooth moderate jitter gently, and snap $\alpha \to 1.0$ immediately when RGB motion coincides with a sharp downward depth drop (disocclusion wake).
4. **90 Hz Flow Reprojection:** Between depth inferences, forward/backward block or pyramidal optical flow (e.g., GPU block-matching consensus flow or RAFT-style recurrent flow) advects the latest depth texture to track sub-frame subject motion seamlessly.

```mermaid
flowchart TD
  CUR["Current RGB Frame + Raw Depth"] --> CUT{"Visual RGB + Depth Confirm Cut?"}
  CUT -- "Yes" --> RST["Hard State Reset (EMA alpha = 1.0)"]
  CUT -- "No" --> AFF["1D Affine Scale-Shift Fit on Static RGB Pixels"]
  AFF --> PAN["Global Camera Pan Shift Check (SAD Grid)"]
  PAN --> GATE{"Per-Pixel Motion & Disocclusion Gate"}
  GATE -- "RGB Static, Small Delta" --> LOCK["Tight Temporal Lock (alpha ~ 0.02)"]
  GATE -- "RGB Changed or Sharp Depth Drop" --> SNAP["Fast Wake Release (alpha = 1.0)"]
  GATE -- "Intermediate Motion" --> BLEND["Smooth Adaptive Blend"]
  LOCK --> FLOW["Sub-Frame Optical Flow Warp at Display Rate"]
  SNAP --> FLOW
  BLEND --> FLOW
  RST --> FLOW
```

#### Test-Time & Bidirectional Optimization vs. Streaming Video Transformers

For offline or high-compute pipelines, three research paradigms address temporal consistency:

- **Consistent Video Depth (CVD, 2020; Robust CVD, 2021):** Optimizes per-frame depth scale/weights and network parameters at test time so flow-tracked 3D correspondences project consistently across frames while handling dynamic moving foreground objects.
- **DepthCrafter (CVPR 2025):** Generates long temporally consistent depth sequences using a video diffusion model with overlapping sliding-window denoising and latent alignment, achieving very low flicker on long cinema shots at offline cost.
- **Video Depth Anything (CVPR 2025):** Replaces diffusion overhead with lightweight spatiotemporal attention heads integrated into a feed-forward ViT decoder and overlapping temporal windows, plus static/dynamic scale-shift alignment metrics.

```mermaid
flowchart LR
  subgraph CVD["Test-Time Optimization (CVD / RCVD)"]
    CF["Frames + Dense Flow"] --> OP["Optimize Network / Scale Weights per Shot"]
  end
  subgraph DC["Sliding-Window Video Diffusion (DepthCrafter)"]
    DF["Overlapping Frame Clips"] --> TD["Temporal UNet Denoising + Latent Overlap"]
  end
  subgraph VDA["Streaming Spatiotemporal ViT (Video Depth Anything)"]
    VF["Clip Buffer"] --> SA["Spatial Encoder + Lightweight Temporal Head"] --> AL["Affine Overlap Stitching"]
  end
```

---

## 5. Edge-Aware Depth Refinement & Upsampling

Because neural depth inference commonly runs at reduced resolution ($252\text{–}518\text{ px}$ long edge) for real-time speed, naive bilinear upsampling blurs silhouette cliffs across several display pixels—creating warped "rubber bands" where background sky is pulled halfway out to a foreground shoulder.

```mermaid
flowchart LR
  LRD["Low-Res Neural Depth"] --> JBU["RGB-Guided Joint Bilateral Upsampling"]
  HRRGB["Full-Res Video RGB Guide"] --> JBU
  JBU --> GD["Edge-Snapped Guided Depth"]
  GD --> NB["Horizontal-Biased Multi-Ring Envelope Search"]
  NB --> BG["Background Surface Depth Layer B"]
  GD --> CLIFF["Local Cliff Gradient & Overhang Mask"]
  NB --> CLIFF
```

1. **Bilateral Filter (Tomasi & Manduchi, 1998):** Combines spatial Gaussian weights $G_{\sigma_s}(\|p-q\|)$ with range weights $G_{\sigma_r}(|D_p - D_q|)$ so smooth surfaces denoise while steep discontinuities remain sharp.
2. **Joint Bilateral Upsampling (Kopf et al., 2007):** Evaluates range similarity on the **high-resolution color image** $I$ rather than the blurry low-res depth grid:
   $$
   \tilde{D}_p = \frac{1}{W_p}\sum_{q \in \mathcal{N}(p)} D_{\downarrow}(q)\,G_{\sigma_s}(\|p-q\|)\,G_{\sigma_r}(\|I_p - I_q\|)\,G_{\sigma_d}(|D_{\downarrow}(q) - D_{\downarrow}(p)|)
   $$
   Adding a depth-range term $G_{\sigma_d}$ ("same-color guard") prevents dark coats against dark doorways or bright shirts against bright walls from bleeding across true silhouette boundaries when RGB contrast is low.
3. **Guided Image Filtering (He et al., 2010) & Fast Bilateral Solver:** Replace slow nonlinear kernels with $O(N)$ local linear models or sparse bilateral-space optimization where structure preservation is needed at high resolution.
4. **Foreground Overhang & Background Envelope Extraction:** Searching minimum depths across horizontal-biased neighborhoods (scaled by expected binocular disparity and head-orbit baseline) yields a clean background-surface map behind foreground edges alongside a soft overhang mask driving layered synthesis and disocclusion inpainting.

---

## 6. Stereoscopic Vision, Perception & Visual Comfort

A physically plausible depth map still induces headaches, diplopia, or flattened "paper-cutout" perception unless scaled carefully to human binocular physiology.

```mermaid
flowchart TD
  SCENE["Scene Parallax & Display Optics"] --> HOR["Horopter & Panum's Fusional Area"]
  SCENE --> VAC["Vergence-Accommodation Conflict (VAC)"]
  SCENE --> DIST["Geometric Distortions"]
  HOR --> CON["Convergence Plane Placement: Crossed vs Uncrossed Disparity"]
  VAC --> ZOC["Shibata Zone of Comfort (+/- 0.2 to 0.3 D)"]
  DIST --> WIN["Stereo Window Violation (Screen Border Clipping)"]
  DIST --> VDISP["Vertical Disparity & Keystone Error"]
  DIST --> PATT["Cardboard Effect & Puppet-Theater Scaling"]
  CON --> SAFE["Comfortable Binocular Fusion"]
  ZOC --> SAFE
  WIN -. "Mitigate via Edge Cushion" .-> SAFE
  VDISP -. "Eliminate via Off-Axis Frustum" .-> SAFE
  PATT -. "Fix via Nonlinear Disparity & JND" .-> SAFE
```

### 6.1 Core Perceptual Phenomena

- **Vergence–Accommodation Conflict (VAC):** On fixed-focus displays and current consumer HMDs, the eyes' crystalline lenses remain focused at the physical or virtual screen focal plane ($Z_{\text{focal}}$, e.g. $1.3\text{–}2.7\text{ m}$), whereas eye muscles converge on the simulated 3D depth ($Z_{\text{vergence}}$). When $|1/Z_{\text{vergence}} - 1/Z_{\text{focal}}|$ exceeds **Percival's / Shibata's Zone of Comfort** ($\approx 0.2\text{–}0.3\text{ diopters}$ for sustained viewing, peaking slightly tighter for crossed/pop-out vs. uncrossed/recessed disparities depending on screen distance), viewers experience visual fatigue and blurred fusion.
- **Panum's Fusional Area & Disparity Gradient Limit:** Binocular vision fuses horizontal disparities without diplopia only within angular limits (~$1^\circ\text{–}1.5^\circ$ total screen disparity budget; disparity gradients $|\Delta d / \Delta x| < 1$).
- **Off-Axis Frustum vs. Toe-In Keystone Distortion:** Converging ("toe-in") virtual left/right cameras introduces opposite-sign **vertical disparity** in screen corners, causing vertical rivalry and eye strain. **Parallel off-axis asymmetric frustum projection** keeps camera image planes strictly coplanar with the virtual screen, ensuring **$0\text{ px}$ vertical disparity everywhere**.
- **Stereo Window Violations:** An object given crossed (pop-out) disparity that touches the hard left or right edge of the display frame is occluded by the frame edge in one eye while visible in front of the screen—creating an impossible depth contradiction. Subtle perimeter feathering or edge-pop attenuation toward the convergence plane avoids window conflicts.
- **Puppet-Theater and Cardboard Effects:** Excessive interaxial baseline shrinks large scenes into miniature toys (puppet-theater), whereas insufficient disparity within a single object's depth range flattens rounded faces and torsos into planar slices ("cardboard effect", quantified by **roundness ratio** = depth extent / object width; Yamanoue et al., 2006).

### 6.2 Quantitative Comfort Guidelines

| Perceptual Parameter | Comfortable Operating Target | Failure / Fatigue Symptom |
|---|---|---|
| **Vergence–Accommodation Difference** | $\le 0.25\text{–}0.30\text{ D}$ (strictly $< 0.20\text{ D}$ in comfort presets) | Ocular fatigue, accommodation spasm, headache |
| **Total Binocular Vergence Span** | $\le 1.0^\circ\text{–}1.2^\circ$ angular disparity | Diplopia (double vision) on rapid depth cuts |
| **Vertical Disparity (p95 across screen)** | $\approx 0.0\text{ px}$ (strictly $\le 0.5\text{–}1.0\text{ px}$) | Immediate vertical eye strain & nausea |
| **Foreground Pop Consistency** | Positive crossed disparity over background without depth-rank inversions | Inverted figure–ground perception |
| **Local Shape Roundness** | Smooth monotonic nose/cheek/shoulder relief, non-zero intra-object depth delta | Flat "cardboard cutout" people |

---

## 7. Disparity Mapping & Depth Retargeting

Raw depth maps $D \in [0, 1]$ rarely map linearly onto display disparity. Perceptual disparity mapping bridges monocular depth estimates and human binocular sensitivity.

```mermaid
flowchart LR
  DIN["Normalized Depth D in [0,1]"] --> CURVE["Histogram-Adaptive Nonlinear Contrast Curve (Lang 2010)"]
  CURVE --> CONV["Convergence Offset: d_signed = D_shaped - c_zero"]
  CONV --> JND["Cliff-Safe Local Perceptual Relief (Didyk 2011 / Cornsweet)"]
  JND --> TANH["Symmetric Diopter-Bounded Soft Clamp (tanh)"]
  TANH --> EDGE["Optional Perimeter Comfort Feather"]
  EDGE --> INVZ["Ray-Aligned Inverse-Depth Unprojection 1/Z"]
```

1. **Nonlinear Disparity Mapping (Lang et al., SIGGRAPH 2010):** Applies scene-adaptive smooth transfer curves (such as histogram-aware S-curves parameterized by interquartile range) to allocate wider disparity budgets to dense midrange action while compressing redundant sky and extreme foreground tails smoothly.
2. **Dynamic Camera / Convergence Control (OSCAM, Oskam et al., SIGGRAPH Asia 2011):** Adjusts zero-parallax convergence plane $c_{\text{zero}}$ and depth scale continuously to prevent window violations and avoid sudden depth jumps across shots.
3. **Perceptual Disparity & Cornsweet Enhancement (Didyk et al., SIGGRAPH 2011 / HVEI 2012):** Human stereo sensitivity follows a bandpass contrast sensitivity function: exaggerating gentle high-pass surface curvature on faces, shoulders, and hands within silhouette-safe limits increases perceived 3D roundness dramatically without pushing global vergence outside the comfort zone.
4. **Diopter-Bounded Projective Inverse-Depth Displacement:** Mapping shaped disparity smoothly via $\Delta(Z^{-1}) = M_{\max} \tanh(\dots)$ bounds vergence demand asymptotically in optical diopters, while displacing mesh vertices strictly along perspective rays from the nominal center eye preserves natural perspective without radial shear.

---

## 8. Scene Representations & View Synthesis

Once comfort-bounded depth is computed, systems choose a geometric or volumetric representation to synthesize novel viewpoints.

```mermaid
flowchart TD
  REP["View Synthesis Representations"] --> DIBR["1. Classic Single-Layer DIBR"]
  REP --> MESH["2. Displaced Triangle Mesh / 2-Layer Mesh"]
  REP --> LDI["3. Layered Depth Images (LDI)"]
  REP --> MPI["4. Multiplane Images (MPI)"]
  REP --> PTS["5. Point Clouds / NeRF / 3D-4DGS"]
  REP --> E2E["6. Direct Stereo / Diffusion Warping"]
```

### 8.1 Algorithmic Approaches

1. **Single-Layer DIBR (Fehn, 2004; Zhang & Tam, 2005):** Smooths depth horizontally around steep jumps or warps pixels along epipolar lines, filling exposed disocclusions afterwards. Low memory, but single-layer meshes stretch into blurred "rubber walls" across foreground silhouettes.
2. **Two-Layer Soft-Matted Sheet + Background Mesh (Zitnick et al., SIGGRAPH 2004):** Separates crisp foreground silhouettes onto an elevated layer rendered over a continuous inpainted background layer. Eliminates rubber-wall stretching completely at very high frame rates. Advanced real-time implementations add **1-ring topological cliff vertex lifting**, **foreground rim alignment**, **stretched-triangle discard**, and a two-pass opaque-core + depth-read-only AA fringe pass.
3. **Layered Depth Images (Shade et al., 1998; Shih et al., 2020):** Stores multiple depth-color samples per pixel behind foreground occluders, allowing wide 6DoF head parallax when built offline.
4. **Multiplane Images (Zhou et al., 2018; Mildenhall et al., 2019; Tucker & Snavely, 2020; Han et al., 2022):** Represents a frustum as $N$ semi-transparent RGBA fronto-parallel planes ($N \approx 8\text{–}64$) composited back-to-front via hardware alpha blending, excelling at hair, glass, and motion blur.
5. **Differentiable Point Splats, NeRF & 3D/4D Gaussian Splatting (SynSin 2020; Kerbl et al., 2023):** Project 3D anisotropic Gaussians or points directly with view-dependent spherical harmonics; active research targets real-time monocular reconstruction.
6. **Direct End-to-End Stereo & Diffusion Video (Deep3D 2016; StereoCrafter 2024):** Either predicts soft disparity-level selection weights over shifted input views directly (Deep3D) or warps forward with occlusion masks and inpaints missing side views using temporal video diffusion (StereoCrafter).

```mermaid
flowchart LR
  subgraph TwoLayer["Two-Layer Real-Time Mesh Architecture"]
    BG["Layer 0: Watertight Inpainted Background Sheet"] --> ZB["Composite Back-to-Front in WebGL2 / OpenXR"]
    FG1["Layer 1a: Opaque Foreground Core (Depth Write ON)"] --> ZB
    FG2["Layer 1b: Anti-Aliased Silhouette Fringe (Depth Write OFF)"] --> ZB
  end
  subgraph MPIGraph["Multiplane Image (MPI) Architecture"]
    P1["Front Plane N (RGBA)"] --> COMP["Over-Compositing Back-to-Front"]
    P2["Mid Plane k (RGBA)"] --> COMP
    P3["Far Plane 1 (RGBA)"] --> COMP
  end
```

### 8.2 Representation Trade-Off Matrix

| Representation | 6DoF Orbit Tolerance | Thin Hair / Alpha Edges | Disocclusion Handling | GPU VRAM / Pass Cost | 90 Hz Mobile XR Viability |
|---|---|---|---|---|---|
| **Single-Layer Warp / Mesh** | Very narrow (~1–3 cm) | Rubber-wall tearing | Requires depth pre-blurring | Very low (1 pass) | High (poor silhouette quality) |
| **Two-Layer Mesh + Inpaint** | Moderate (±15–35 cm) | High (RGSS + depth-safe fringe) | Clean Layer 0 inpaint plate | Low (~2–6 MB, 3 passes) | **Optimal real-time balance** |
| **Offline LDI Mesh (3–4 layers)** | Wide (±30–50 cm) | High (edge-split mesh) | Pre-baked hidden layers | Medium-high (complex topology) | Moderate for static photos; hard at 90 Hz video |
| **Multiplane Image (32 planes)** | Moderate (±20–30 cm) | Excellent (soft alpha) | Implicit hidden planes | High (32× texture fill rate) | Difficult on standalone tile-based GPUs |
| **3D Gaussian Splatting** | Wide (view-dependent) | Excellent | Trained / generative 3D fill | High sort + overdraw cost | Emerging via feed-forward monocular 3DGS |
| **Video Diffusion Stereo** | Fixed stereo pair only | Excellent | Hallucinated via video diffusion | Very high (offline / cloud) | Non-real-time |

---

## 9. Disocclusion Inpainting

When virtual eyes or an HMD translate laterally, background previously occluded by a foreground subject becomes visible. Filling from the foreground color creates distracting bright or dark smears locked onto the edge of the foreground.

```mermaid
flowchart TD
  H["Disocclusion Zone Masked by Overhang"] --> DIR["Enforce Background-Side Donor Constraint"]
  DIR --> REAL["Real-Time Streaming Path"]
  DIR --> OFF["High-Compute / Offline Path"]
  REAL --> RM["Pass 0: Premultiplied First-Hit Background Ray March"]
  RM --> DIF["Pass 1: Confidence-Weighted Multi-Tap Diffusion + Deep Fill"]
  OFF --> EX["PatchMatch / Isophote Exemplar Fill"]
  OFF --> LAMA["LaMa Fourier Convolution Network / 3D LDI Context Inpaint"]
  OFF --> VDIFF["Temporally Consistent Video Diffusion (RePaint / StereoCrafter)"]
```

- **Premultiplied Push-Pull & Ray-March Diffusion:** Classic Lumigraph push-pull pyramids (Gortler et al., 1996) store $(\alpha \cdot \text{RGB}, \alpha)$ premultiplied alpha so bilinear hardware filtering never leaks zero-confidence foreground pixels into filled holes. Modern shader pipelines achieve high quality in two passes: Pass 0 marches background-biased rays outward until hitting valid background behind the foreground depth, and Pass 1 performs confidence-gated 9-tap diffusion plus deep interior propagation without concentric onion-skin banding.
- **Exemplar & PatchMatch (Criminisi 2004; Barnes 2009):** Propagates structured textures (brickwork, railings) along linear isophotes, avoiding smooth-gradient blur on moderate baselines.
- **Deep Context-Aware & Fourier Inpainting (Shih 2020; LaMa 2022):** Fast Fourier Convolutions give global image receptive fields in a single forward pass to synthesize periodic architecture; Shih et al. jointly synthesize hidden color, edges, and depth into clean LDI back-layers.
- **Generative Diffusion Inpainting (Lugmayr et al., 2022):** Yields photorealistic completions for large disocclusions, though temporal consistency across video requires cross-frame attention or sliding latent overlap.

---

## 10. Real-Time XR Display, Anti-Aliasing & Spatial Upscaling

Final perceived clarity in XR depends heavily on late-stage display projection, silhouette rasterization, and spatial reconstruction.

```mermaid
flowchart LR
  SRC["Sub-HD Video (< 1080p)"] --> CR["5-Tap Catmull-Rom + Local Anti-Ringing"]
  CR --> HD["1080p / Native FBO"]
  HD --> MESH["Dual-Layer Stereo / WebXR Rasterization"]
  SRC_HD["Native >= 1080p Media (Bypass UP)"] --> MESH
  MESH --> AA["Sub-Pixel Silhouette Anti-Aliasing (Double-RGSS + Depth-Safe Fringe)"]
  AA --> RCAS["Edge-Directed + Contrast-Adaptive Sharpening (RCAS)"]
  RCAS --> TW["OpenXR Off-Axis Composite & Late Timewarp"]
```

1. **Off-Axis Projection, 6DoF & Asynchronous Timewarp:** Reprojecting rendered eye buffers to the latest inertial HMD pose immediately prior to scan-out (van Waveren, 2016) reduces motion-to-photon latency. Notably, skipping auto-mipmapping (or sampling LOD 0) on WebXR eye passes avoids stale mip chains from previous video frames causing diagonal tearing on dynamic tile-based mobile GPUs.
2. **Silhouette Anti-Aliasing:** Steep depth cliffs render at high contrast and move with sub-pixel head jitter. **Rotated-Grid Supersampling (RGSS)** achieves smoother near-horizontal and near-vertical gradients than regular grids for the same sample budget. Rendering a solid depth-writing foreground core followed by a depth-read-only blended fringe avoids semi-transparent Z-buffer sorting holes.
3. **Live Spatial Upscaling & Contrast-Adaptive Sharpening:** Sub-HD streams (360p/480p/540p) exhibit low angular **Pixels Per Degree (PPD)** inside wide-FOV HMDs. Two-pass **Catmull-Rom bicubic reconstruction** (Keys, 1981) followed by **edge-directed directional smoothing and Robust Contrast-Adaptive Sharpening (FSR 1.0 EASU/RCAS)** increases **Modulation Transfer Function (MTF)** acuity while strict 5-tap local min/max envelope clamping guarantees zero white/black ringing halos and zero temporal noise shimmer. High-resolution inputs ($\ge 1080\text{p}$) bypass Pass-1 upscaling completely to save bandwidth and preserve native detail.

---

## 11. Production Failure Modes & Edge-Case Engineering

Deploying spatializers on unconstrained wild media exposes failure modes rarely seen on clean academic benchmarks.

```mermaid
flowchart TD
  IN["Incoming Wild Video Frame"] --> LB{"Letterbox / Pillarbox Borders Present?"}
  LB -- "Yes" --> CROP["Crop Active Region Before Depth Inference & Normalization"]
  LB -- "No" --> SUB{"Centered High-Contrast Subtitles?"}
  CROP --> SUB
  SUB -- "Yes" --> FLATTEN["Lock Subtitle Box onto Rigid Near Plane"]
  SUB -- "No" --> DARK{"Near-Black Fade Frame?"}
  FLATTEN --> DARK
  DARK -- "Yes" --> CON["Pin Flat Convergence Screen Plane (0.5)"]
  DARK -- "No" --> NOISE{"Low-Light Sensor Noise / Blur?"}
  NOISE -- "Yes" --> GATE["Conservative Noise-Gated Sharpening & Asymmetric Disocclusion Release"]
```

| Production Pattern | Observed Depth / Stereo Failure | Engineering Mitigation |
|---|---|---|
| **Letterbox / Pillarbox Bars (2.39:1 / 4:3)** | ViT assigns near depth (~0.95) to pure-black borders, cutting black tear lines across treetops and hijacking upper normalization quantiles | Detect dark contiguous framing borders (rejecting pure-black fade frames); crop active image prior to depth inference; normalize strictly within active bounds; maintain continuous edge boundaries during JBU/filtering and pin borders safely |
| **Burnt-In Subtitles & UI Tickers** | Text spanning foreground and background receives differing depths per word, bending letters across stereo planes or pushing text behind bodies | Detect centered high-contrast outlined text rows in the lower active region and lock the text band onto one temporally damped foreground convergence plane |
| **Motion Blur & Fast Subject Crossing** | Trailing high-alpha EMA ghosts lag behind dark coats/hair moving over dark backgrounds ("wake ghosting") | Combine short-exposure visual RGB deltas with asymmetric downward-depth snapping ($\alpha \to 1$ when foreground vacates a pixel) |
| **Hard Cuts, Cross-Dissolves & Fades to Black** | Residual ghost scenes linger across black transitions or slam slowly after a cut | Bypass letterbox detection on full-black fades, gate hard cuts on combined RGB and depth divergence, and monitor post-transition settle error |
| **Low-Light Sensor Noise & Flat Animation** | Sharpening and per-frame ViT noise amplify grain in static walls or featureless cartoon skies | Lock temporal EMA tightly on low-motion static RGB pixels and clamp sharpening strictly to the local multi-tap luminance envelope |
| **Specular Glass, Mirrors & Bokeh** | Monocular models confuse virtual mirror reflections or blurry bokeh backgrounds for near/far surfaces | Smooth bokeh boundaries via outer depth-neighborhood dilation on Layer 0 and dampen local relief across flat specular zones |

---

## 12. Benchmarks, Datasets & Evaluation Methodology

Rigorous validation combines standardized monocular/video benchmarks with perceptual stereo and live end-to-end rendering checks.

### 12.1 Standard Datasets

| Dataset | Modality & Scene Type | Key Strength for Spatializer Testing |
|---|---|---|
| **NYU Depth v2** | Indoor RGB-D (Kinect) | Classic indoor scale and surface continuity baseline |
| **KITTI Eigen Split** | Outdoor driving LiDAR + stereo | Sparse metric far-range generalization |
| **MPI Sintel** | Synthetic animated films | Crisp optical flow + exact occlusion masks + motion blur |
| **Bonn RGB-D Dynamic** | Dynamic indoor people & objects | Crucial for evaluating moving-person temporal stability |
| **ScanNet / ETH3D / Middlebury** | High-res indoor & stereo benchmarks | Fine architectural edges & disparity precision |
| **DA-2K (Depth Anything V2)** | Sparse human-verified pair rankings | Sharp relative ordering across thin, reflective, and complex real photos |

### 12.2 Five-Pillar End-to-End Evaluation Framework

Production spatializers benefit from automated end-to-end verification in a real rendering engine (including hardware-accelerated/headless GPU contexts) across five quantitative pillars:

1. **Depth Accuracy & Geometry:** AbsRel, $\delta < 1.25$, affine-aligned RMSE, and Boundary F1 (Depth Pro) at true occlusion contours.
2. **View Synthesis & Upscaling Fidelity:** PSNR, SSIM, LPIPS, optical MTF gain, effective PPD ratio, ringing overshoot fraction, and sub-pixel silhouette aliasing smoothness.
3. **Temporal Stability:** Flow-warped temporal error (Lai et al., 2018), temporal gradient error, background quantile pumping drift, static-background flicker amplification ($\Delta_{\text{rendered}} / \Delta_{\text{source}}$), and disocclusion wake residual disparity.
4. **Stereoscopic Comfort & Rig Geometry:** Vertical disparity (p95 $|\Delta y|$), vergence span (degrees), accommodation–vergence diopter delta, binocular rivalry MAE, and convergence stability.
5. **Perceived Shape & Multi-Pattern Stress Testing:** Foreground-vs-background disparity pop, depth-ordering accuracy on crossing subjects and foreground occluders, roundness ratio on portraits, and specialized gates across 10 real-world video patterns (camera pan, dolly-in, crossing subjects, talking head, motion blur, dissolve/fade, 2.39:1 letterbox + subtitles, vertical low-light noise, flat-shaded cartoon, and large occluder wipes).

---

## 13. Open Challenges & Future Directions

1. **Sub-15 ms Streaming Causal Video Depth Transformers:** Moving from per-frame ViTs + heuristic temporal smoothing toward native causal video-state models (recurrent KV-cache temporal tokens) small enough to run at 60–90 Hz on mobile and desktop WebGPU.
2. **Few-Step Distilled Generative Inpainting:** Shrinking diffusion-quality disocclusion synthesis from multi-second cloud clusters to 1–4 step consistent flow/consistency models running directly on device.
3. **Feed-Forward Single-Image 3D/4D Gaussian Splatting:** Enabling instant wide-baseline 6DoF head translation with accurate view-dependent highlights, glass, and dynamic motion.
4. **Eye-Tracked & Varifocal Disparity Retargeting:** Dynamically shifting the zero-parallax convergence plane to the viewer's real-time gaze point while coordinating with varifocal or light-field optics to eliminate VAC altogether.
5. **End-to-End Spatial Video Delivery Standards:** Tight integration of real-time neural depth/residual metadata streams alongside MV-HEVC and MPEG Immersive Video codecs.

---

## 14. References

**Stereoscopic Perception & Comfort**
- Woods, Docherty, Koch. *Image Distortions in Stereoscopic Video Systems.* SPIE 1993.
- Kooi, Toet. *Visual Comfort of Binocular and 3D Displays.* Displays, 2004.
- Yamanoue, Okui, Okano. *Geometrical Analysis of Puppet-Theater and Cardboard Effects in Stereoscopic HDTV Images.* IEEE TCSVT, 2006.
- Hoffman, Girshick, Akeley, Banks. *Vergence–Accommodation Conflicts Hinder Visual Performance and Cause Visual Fatigue.* Journal of Vision, 2008.
- Held, Banks. *Misperceptions in Stereoscopic Displays: A Vision Science Perspective.* APGV 2008.
- Lambooij, IJsselsteijn, Fortuin, Heynderickx. *Visual Discomfort and Visual Fatigue of Stereoscopic Displays: A Review.* JIST, 2009.
- Mendiburu. *3D Movie Making: Stereoscopic Digital Cinema from Script to Screen.* Focal Press, 2009.
- Shibata, Kim, Hoffman, Banks. *The Zone of Comfort: Predicting Visual Discomfort with Stereo Displays.* Journal of Vision, 2011.

**Disparity Mapping & Depth Retargeting**
- Lang, Hornung, Wang, Poulakos, Smolic, Gross. *Nonlinear Disparity Mapping for Stereoscopic 3D.* SIGGRAPH 2010.
- Oskam, Hornung, Bowles, Mitchell, Gross. *OSCAM: Optimized Stereoscopic Camera Control for Interactive 3D.* SIGGRAPH Asia 2011.
- Didyk, Ritschel, Eisemann, Myszkowski, Seidel. *A Perceptual Model for Disparity.* SIGGRAPH 2011.
- Didyk, Ritschel, Eisemann, Myszkowski, Seidel. *Apparent Stereo: The Cornsweet Illusion Can Enhance Perceived Depth.* SPIE HVEI 2012.

**Classical 2D-to-3D Conversion & DIBR**
- Shade, Gortler, He, Szeliski. *Layered Depth Images.* SIGGRAPH 1998.
- Fehn. *Depth-Image-Based Rendering (DIBR), Compression and Transmission for a New Approach on 3D-TV.* SPIE 2004.
- Zitnick, Kang, Uyttendaele, Winder, Szeliski. *High-Quality Video View Interpolation Using a Layered Representation.* SIGGRAPH 2004.
- Zhang, Tam. *Stereoscopic Image Generation Based on Depth Images for 3D TV.* IEEE Trans. Broadcasting, 2005.
- Hoiem, Efros, Hebert. *Automatic Photo Pop-up.* SIGGRAPH 2005.
- Saxena, Sun, Ng. *Make3D: Learning 3D Scene Structure from a Single Still Image.* IEEE TPAMI 2009.
- Karsch, Liu, Kang. *Depth Transfer: Depth Extraction from Video Using Non-Parametric Sampling.* ECCV 2012 / TPAMI 2014.
- Konrad, Wang, Ishwar, Wu, Mukherjee. *Learning-Based, Automatic 2D-to-3D Image and Video Conversion.* IEEE TIP 2013.

**Monocular Depth Estimation**
- Eigen, Puhrsch, Fergus. *Depth Map Prediction from a Single Image Using a Multi-Scale Deep Network.* NeurIPS 2014.
- Xie, Girshick, Farhadi. *Deep3D: Fully Automatic 2D-to-3D Video Conversion with Deep CNNs.* ECCV 2016.
- Godard, Mac Aodha, Brostow. *Unsupervised Monocular Depth Estimation with Left-Right Consistency.* CVPR 2017.
- Li, Snavely. *MegaDepth: Learning Single-View Depth Prediction from Internet Photos.* CVPR 2018.
- Godard, Mac Aodha, Firman, Brostow. *Digging into Self-Supervised Monocular Depth Estimation (Monodepth2).* ICCV 2019.
- Ranftl, Lasinger, Hafner, Schindler, Koltun. *Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer (MiDaS).* IEEE TPAMI 2020.
- Ranftl, Bochkovskiy, Koltun. *Vision Transformers for Dense Prediction (DPT).* ICCV 2021.
- Bhat, Alhashim, Wonka. *AdaBins: Depth Estimation Using Adaptive Bins.* CVPR 2021.
- Miangoleh, Dille, Mai, Paris, Akyüz. *Boosting Monocular Depth Estimation Models to High-Resolution via Content-Adaptive Multi-Resolution Merging.* CVPR 2021.
- Bhat, Birkl, Wofk, Wonka, Müller. *ZoeDepth: Zero-Shot Transfer by Combining Relative and Metric Depth.* 2023.
- Yin et al. *Metric3D: Towards Zero-Shot Metric 3D Prediction from a Single Image.* ICCV 2023.
- Yang, Kang, Huang, Xu, Feng, Zhao. *Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data.* CVPR 2024.
- Yang et al. *Depth Anything V2.* NeurIPS 2024.
- Ke, Obukhov, Huang, Metzger, Daudt, Schindler. *Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation (Marigold).* CVPR 2024.
- Piccinelli et al. *UniDepth: Universal Monocular Metric Depth Estimation.* CVPR 2024.
- Bochkovskii et al. *Depth Pro: Sharp Monocular Metric Depth in Less Than a Second.* ICLR 2025.
- Wang et al. *MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details.* 2025.

**Video Depth & Temporal Consistency**
- Lai, Huang, Wang, Shechtman, Yumer, Yang. *Learning Blind Video Temporal Consistency.* ECCV 2018.
- Teed, Deng. *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow.* ECCV 2020.
- Luo, Huang, Szeliski, Matzen, Kopf. *Consistent Video Depth Estimation.* SIGGRAPH 2020.
- Kopf, Rong, Huang. *Robust Consistent Video Depth Estimation.* CVPR 2021.
- Hu et al. *DepthCrafter: Generating Consistent Long Depth Sequences for Open-World Videos.* CVPR 2025.
- Chen et al. *Video Depth Anything: Consistent Depth Estimation for Super-Long Videos.* CVPR 2025.

**Edge-Aware Filtering**
- Tomasi, Manduchi. *Bilateral Filtering for Gray and Color Images.* ICCV 1998.
- Kopf, Cohen, Lischinski, Uyttendaele. *Joint Bilateral Upsampling.* SIGGRAPH 2007.
- He, Sun, Tang. *Guided Image Filtering.* ECCV 2010.
- Barron, Poole. *The Fast Bilateral Solver.* ECCV 2016.

**View Synthesis & Disocclusion Inpainting**
- Gortler, Grzeszczuk, Szeliski, Cohen. *The Lumigraph.* SIGGRAPH 1996.
- Criminisi, Pérez, Toyama. *Region Filling and Object Removal by Exemplar-Based Image Inpainting.* IEEE TIP 2004.
- Barnes, Shechtman, Finkelstein, Goldman. *PatchMatch.* SIGGRAPH 2009.
- Zhou, Tucker, Flynn, Fyffe, Snavely. *Stereo Magnification: Learning View Synthesis Using Multiplane Images.* SIGGRAPH 2018.
- Mildenhall et al. *Local Light Field Fusion.* SIGGRAPH 2019.
- Niklaus, Mai, Yang, Liu. *3D Ken Burns Effect from a Single Image.* SIGGRAPH Asia 2019.
- Shih, Su, Kopf, Huang. *3D Photography Using Context-Aware Layered Depth Inpainting.* CVPR 2020.
- Kopf et al. *One Shot 3D Photography.* SIGGRAPH 2020.
- Tucker, Snavely. *Single-View View Synthesis with Multiplane Images.* CVPR 2020.
- Wiles, Gkioxari, Szeliski, Johnson. *SynSin: End-to-End View Synthesis from a Single Image.* CVPR 2020.
- Mildenhall et al. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis.* ECCV 2020.
- Li, Feng, Zhou, Wang. *MINE: Towards Continuous Depth MPI with NeRF for Novel View Synthesis.* ICCV 2021.
- Han, Wang, Yang. *Single-View View Synthesis in the Wild with Learned Adaptive Multiplane Images (AdaMPI).* SIGGRAPH 2022.
- Suvorov et al. *Resolution-Robust Large Mask Inpainting with Fourier Convolutions (LaMa).* WACV 2022.
- Lugmayr et al. *RePaint: Inpainting Using Denoising Diffusion Probabilistic Models.* CVPR 2022.
- Kerbl, Kopanas, Leimkühler, Drettakis. *3D Gaussian Splatting for Real-Time Radiance Field Rendering.* SIGGRAPH 2023.
- Zhao et al. *StereoCrafter: Diffusion-Based Generation of Long and High-Fidelity Stereoscopic 3D from Monocular Videos.* 2024.

**XR Display, Anti-Aliasing & Image Quality**
- Catmull, Rom. *A Class of Local Interpolating Splines.* 1974.
- Keys. *Cubic Convolution Interpolation for Digital Image Processing.* IEEE TASSP 1981.
- Wang, Bovik, Sheikh, Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM).* IEEE TIP 2004.
- Guenter, Finch, Drucker, Tan, Snyder. *Foveated 3D Graphics.* SIGGRAPH Asia 2012.
- Patney et al. *Towards Foveated Rendering for Gaze-Tracked Virtual Reality.* SIGGRAPH Asia 2016.
- van Waveren. *The Asynchronous Time Warp for Virtual Reality on Consumer Hardware.* VRST 2016.
- Zhang, Isola, Efros, Shechtman, Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018.
- Unterthiner et al. *Towards Accurate Generative Models of Video: A New Metric & Challenges (FVD).* 2018.
- AMD. *FidelityFX Super Resolution 1.0 (EASU + RCAS).* 2021.
