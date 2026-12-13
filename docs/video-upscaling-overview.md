# Real-Time & Generative Image and Video Upscaling (2021–2026): An Industry and Research Survey

**Abstract** — Modern image and video upscaling reconstructs high-resolution, optically crisp visual streams from bandwidth-constrained, compressed, or sub-native inputs across two contrasting deployment regimes: strict real-time display graphics (cloud streaming, client-side browsers, standalone head-mounted displays, and games at 60–120 Hz) and offline or cloud generative restoration. Over the five years from 2021 to 2026, the field progressed through four major inflection points: zero-ringing analytical edge-adaptive shaders (FSR 1.0, SGSR), blind second-order degradation modeling with GAN and pre-cleaning networks (BSRGAN, Real-ESRGAN, RealBasicVSR), linear-complexity window transformers and state-space models (SwinIR, HAT, MambaIRv2) alongside flow-guided recurrent VSR (BasicVSR++), and real-time neural temporal graphics (DLSS 4 Transformer, FSR 4, SGSR v2) plus one-step distilled diffusion restoration (SinSR, OSEDiff, SeedVR2). This survey synthesizes the mathematical formulations, architecture families, hardware bandwidth bottlenecks, perception–distortion trade-offs, production failure modes, and evaluation benchmarks shaping modern upscaling systems.

**Index Terms** — Super-resolution, video upscaling, Keys bicubic interpolation, edge-adaptive spatial upsampling, contrast-adaptive sharpening, temporal anti-aliasing upscaling, blind degradation modeling, shifted-window transformers, state-space models, one-step diffusion restoration, image and video quality assessment.

*Repository note: for the concrete WebGL2 2-pass and single-pass SR implementation in this repository, see [ARCHITECTURE.md](../ARCHITECTURE.md), and for its companion 2D-to-3D survey, see [depth-spatialization-overview.md](depth-spatialization-overview.md).*

---

## Table of Contents

1. [Introduction & Formal Problem Formulation](#1-introduction--formal-problem-formulation)
2. [Industry Deployment Archetypes & System Taxonomy](#2-industry-deployment-archetypes--system-taxonomy)
3. [Analytical & Edge-Adaptive Spatial Upscaling Shaders](#3-analytical--edge-adaptive-spatial-upscaling-shaders)
4. [Real-Time Temporal Upscaling & Neural Graphics Pipelines (2021–2025)](#4-real-time-temporal-upscaling--neural-graphics-pipelines-20212025)
5. [Blind Degradation Modeling & GAN Restoration (2021–2023)](#5-blind-degradation-modeling--gan-restoration-20212023)
6. [Efficient CNNs, Window Transformers & State-Space Models (2021–2025)](#6-efficient-cnns-window-transformers--state-space-models-20212025)
7. [Multi-Frame Video Super-Resolution Architectures (2021–2025)](#7-multi-frame-video-super-resolution-architectures-20212025)
8. [Diffusion & One-Step Generative Super-Resolution (2023–2026)](#8-diffusion--one-step-generative-super-resolution-20232026)
9. [Hardware-Aware Edge, Mobile, Browser & XR Deployment](#9-hardware-aware-edge-mobile-browser--xr-deployment)
10. [Production Failure Modes & Artifact Engineering](#10-production-failure-modes--artifact-engineering)
11. [Evaluation Methodology, Metrics & Benchmarks (2021–2026)](#11-evaluation-methodology-metrics--benchmarks-20212026)
12. [Open Challenges & Future Directions (2026+)](#12-open-challenges--future-directions-2026)
13. [References](#13-references)

---

## 1. Introduction & Formal Problem Formulation

### 1.1 Forward Degradation vs. Real-Time Inverse Recovery

Classical single-image and video super-resolution (SR) models the observed low-resolution stream $\{y_t\}_{t=1}^T$ from an unknown sharp high-resolution sequence $\{x_t\}_{t=1}^T$ via an affine spatial-temporal degradation chain:

$$
y_t = \mathcal{C}_{\text{codec}}\!\left(\left[(k_t * x_t)\downarrow_s + n_t\right]_{q}\right)
$$

where $k_t$ denotes camera motion blur, defocus, or optical PSF, $\downarrow_s$ denotes sub-sampling by scale factor $s$ (e.g., $480\text{p} \to 1080\text{p}$ yields $s = 2.25$), $n_t$ represents sensor read/shot noise, and $\mathcal{C}_{\text{codec}}$ encapsulates chroma sub-sampling (YUV 4:2:0), block DCT quantization ($4\times 4$ / $8\times 8$ / $16\times 16$), deblocking filters, and inter-frame macroblock motion residuals from H.264/AVC, HEVC, VP9, or AV1.

Because upscaling is severely ill-posed—multiple high-frequency textures map to identical low-resolution blocks—the practical operator $\Psi_s$ solves a constrained optimization problem balancing distortion fidelity, perceptual realism, temporal stability, and compute latency:

$$
\hat{x}_t = \Psi_s\big(y_{t-\tau:t+\kappa} \mid \mathcal{G}_t,\, \mathcal{B}_{\text{latency}},\, \mathcal{R}_{\text{halo}}\big)
$$

where $\mathcal{G}_t$ denotes optional auxiliary graphics buffers (motion vectors, depth, jitter offsets in game engines; absent in blind decoded streaming video), $\mathcal{B}_{\text{latency}}$ is the per-frame compute and memory-bandwidth budget (for example, $\le 0.5$–$2.0\text{ ms}$ on standalone mobile HMDs), and $\mathcal{R}_{\text{halo}}$ bounds local overshoot ringing and noise amplification.

### 1.2 The Perception–Distortion–Stability Trilemma

Blau and Michaeli proved that any deterministic estimator optimizing pixel-wise distortion ($\ell_2$ MSE / PSNR) converges toward a blurry conditional expectation over plausible textures, creating a fundamental Pareto boundary between **distortion** ($\Delta(x, \hat{x})$) and **perceptual quality** ($d(p_X, p_{\hat{X}})$). For video and immersive XR displays, **temporal stability** adds a third competing axis: hallucinatory per-frame texture synthesis can raise single-frame perceptual scores while introducing intolerable high-frequency flicker or crawling under sub-pixel head or camera motion.

```mermaid
flowchart LR
  D["Distortion Fidelity (PSNR / SSIM)"] <--> P["Perceptual Acuity (LPIPS / Texture MTF)"]
  P <--> S["Temporal & Stereo Stability (Sub-Pixel Shimmer / Binocular Match)"]
  S <--> D
  C["Compute & Memory Roofline (ms / MB / Fetches per Frame)"] --> D
  C --> P
  C --> S
```

### 1.3 Five-Year Research Trajectory (2021–2026)

```mermaid
flowchart TD
  subgraph Y21["2021: Shaders, Blind Degradations & Transformers"]
    A1["AMD FSR 1.0 EASU + RCAS (2021)"] --> A2["BSRGAN & Real-ESRGAN (ICCV 2021)"]
    A2 --> A3["SwinIR & BasicVSR (2021)"]
  end
  subgraph Y22["2022–2023: Flow Grid VSR & Temporal Engine SR"]
    B1["BasicVSR++ & RealBasicVSR (CVPR 2022)"] --> B2["FSR 2 / XeSS / MetalFX (2022)"]
    B2 --> B3["Swin2SR & HAT (2022–2023)"]
    B3 --> B4["SGSR v1 Single-Pass Mobile SR (2023)"]
  end
  subgraph Y24["2024: Efficient Attention, SSMs & Diffusion"]
    C1["SPAN & MambaIR (2024)"] --> C2["SUPIR / SeeSR / DiffBIR (2024)"]
    C2 --> C3["SinSR & OSEDiff One-Step (2024)"]
    C3 --> C4["SGSR v2 Mobile TAAU (2024)"]
  end
  subgraph Y25["2025–2026: Transformer Graphics & 1-Step Video Diffusion"]
    D1["DLSS 4 Transformer SR (2025)"] --> D2["AMD FSR 4 Neural SR (2025)"]
    D2 --> D3["MambaIRv2 & SeedVR (CVPR 2025)"]
    D3 --> D4["SeedVR2 One-Step Adversarial Video (ICLR 2026)"]
  end
  Y21 --> Y22 --> Y24 --> Y25
```

---

## 2. Industry Deployment Archetypes & System Taxonomy

Production upscalers vary by four orders of magnitude in compute budget and differ sharply on whether engine metadata (motion vectors, depth buffers, sub-pixel jitter) is available.

```mermaid
flowchart TD
  SYS["Production Upscaling Systems"] --> EXP["Explicit Geometry (Game / XR Engines)"]
  SYS --> BLIND["Blind Video / Image (Decode-Only Streams)"]
  EXP --> TEMPG["Neural Temporal TAAU (DLSS 4, FSR 4, XeSS 2, SGSR v2)"]
  BLIND --> SHAD["Real-Time Shaders (WebGL2/WebGPU, HMD Media)"]
  BLIND --> EDGE["Compact NNs (Swin2SR, SPAN on NPU/WebGPU)"]
  BLIND --> CLOUD["Cloud Offline / Generative VSR (BasicVSR++, SeedVR2)"]
```

### 2.1 Comparative Industry Deployment Matrix

| Dimension | Client Streaming / Browser WebXR | Standalone Mobile & HMD Media | Real-Time 3D Engine Upscaling | On-Device NPU Neural VSR | Cloud Generative Restoration |
|---|---|---|---|---|---|
| **Typical Inputs** | Blind 360p–1080p YUV/RGB frames | Blind 480p–1080p video decoded frames | Sub-native G-buffer + depth + motion vectors | Blind decoded keyframe/window | Archived low-res/degraded footage |
| **Scale Target** | 1.3×–2.25× (to 1080p / panel PPD) | 1.5×–3.0× (to 2K/4K per eye) | 1.5×–2.0× per axis (Quality to Ultra Perf.) | 2×–4× streaming enhancement | 2×–4× remastering |
| **Per-Frame Budget** | 0.2–1.2 ms GPU fragment passes | 0.3–1.8 ms (strict thermal TDP) | 0.6–2.5 ms Tensor/Shader | 8–30 ms async GPU/NPU | 0.2–4.0 s per frame (H100/A100) |
| **Dominant Algorithm** | Keys/Catmull-Rom + noise-gated RCAS | SGSR v1 spatial / SGSR v2 temporal | Transformer / CNN TAAU (DLSS 4, FSR 4) | Efficient CNN/ViT (`SPAN`, `Swin2SR`) | Diffusion + flow/3D attn (`SeedVR2`) |
| **Core Failure Risk** | Mosquito noise bloat, minification aliasing | Tile memory thrash, thermal downclock | Ghosting on disocclusions, specular shimmer | Inter-frame texture swimming | Identity drift, hallucinated UI/text |

---

## 3. Analytical & Edge-Adaptive Spatial Upscaling Shaders

When decoding third-party streaming video inside browsers, media players, or standalone HMDs, true engine motion vectors and jittered multi-sample histories do not exist. Analytical shaders therefore remain foundational because they deliver deterministic latency ($\le 0.5\text{ ms}$), bounded color extrema, and predictable memory footprints.

### 3.1 Parametric Cubic Kernels: Catmull-Rom and Keys Bicubic

Keys cubic convolution defines a 1D four-tap piecewise polynomial family parameterized by negative lobe coefficient $\alpha$:

$$
W_{\text{Keys}}(d; \alpha) =
\begin{cases}
(2 - \alpha)|d|^3 - (3 - \alpha)|d|^2 + 1, & 0 \le |d| < 1 \\
\alpha\big(-|d|^3 + 5|d|^2 - 8|d| + 4\big), & 1 \le |d| < 2 \\
0, & |d| \ge 2
\end{cases}
$$

Standard Catmull-Rom selects $\alpha = 0.5$, yielding $C^1$ continuity with third-order Taylor accuracy for smooth signals. Tightening $\alpha \in [0.55, 0.65]$ increases high-frequency Modulation Transfer Function (MTF) contrast gain across blurred macroblocks with zero extra arithmetic or texture fetches when decomposed into **5 hardware-accelerated bilinear taps** (merging the inner positive $2\times 2$ weights $w_1 + w_2$ along cardinal axes).

### 3.2 AMD FSR 1.0 (EASU + RCAS) and Mobile Single-Pass SGSR

**AMD FidelityFX Super Resolution 1.0 (2021)** established a two-pass purely spatial standard:

1. **Pass 1 — EASU (Edge-Adaptive Spatial Upsampling):** Evaluates 12 neighboring texels around the target sub-pixel, estimates local edge tangent direction and isotropy ratio from finite-difference luminance gradients, and warps an elliptical polynomial Lanczos-2 footprint along the edge tangent to attenuate diagonal staircasing. Outputs are clipped strictly to the inner $2\times 2$ texel `[min4, max4]` box to prevent halo ringing.
2. **Pass 2 — RCAS (Robust Contrast-Adaptive Sharpening):** Applies a 5-tap cardinal cross with negative lobe weight $w_{\text{rcas}} \le 0$ solved closed-form so no RGB channel clips outside $[0, 1]$:

$$
w_{\text{base}} = \text{clamp}\!\left(\max\!\left(-\frac{L_{\min}}{\max(4 L_{\max}, \epsilon)},\; \frac{1 - L_{\max}}{\min(4 L_{\min} - 4, -\epsilon)}\right),\; w_{\text{cap}},\, 0\right)
$$

Notice the critical numerical invariant $\min(4 L_{\min} - 4, -\epsilon)$: without clamping the denominator away from $0$, specular white plateaus ($L_{\min} = 1.0$) trigger `0/0` `NaN` pixel sparkles on strict SPIR-V/Vulkan drivers.

**Qualcomm Snapdragon Game Super Resolution v1 (SGSR v1, 2023)** adapts edge-directed upscaling for mobile tile-based GPUs (Adreno, Mali, Apple TBDR) by running in a **single pass** (avoiding offscreen FBO DRAM writes/reads), operating solely on the green channel ($G$) for edge direction estimation, and capping texture fetches to a lightweight 5–9 tap footprint.

### 3.3 Cross-Span Noise Gating & Anti-Ringing Envelopes for Compressed Video

Standard FSR 1.0 EASU + RCAS assumes noise-free rendered CG frames. On H.264/HEVC CRF-26 streaming video, unconstrained negative-lobe RCAS saturates $w_{\text{base}} = w_{\text{cap}}$ inside smooth sky and wall macroblocks where $L_{\max} - L_{\min} \approx 0.01\text{–}0.04$, amplifying mosquito noise by $> 50\%$ ($\approx 1.6\times$ flat-area MAE).

Effective production video shaders couple three safeguards:

1. **5-tap bilinear cross-span noise gate (Pass 1):** Compare the value span across the bilinearly filtered 5-tap cross (`s0..s4`, which attenuates independent high-frequency noise by $\approx 2\times$) against thresholds $[\tau_{\text{lo}}, \tau_{\text{hi}}]$. Below $\tau_{\text{lo}}$, reconstruction deviation smoothly blends back to bilinear ($0\%$ noise amplification).
2. **Span-adaptive cliff tapering (Pass 1):** Scale the maximum deviation from the inner $2\times 2$ bilinear anchor aggressively on medium textures/edges ($\approx 0.18\text{–}0.35\times\text{span}$) and taper downward on extreme black-to-white cliffs ($\approx 0.05\text{–}0.10\times\text{span}$), guaranteeing $0.000\%$ overshoot halos.
3. **Noise-gated 5-tap RCAS & local envelope clamp (Pass 2):** Gate RCAS by $\text{smoothstep}(\sigma_{\text{lo}}, \sigma_{\text{hi}}, L_{\max} - L_{\min})$, attenuate across depth cliffs on stereo meshes, and clamp output inside the local 5-tap `[minNbr, maxNbr]` envelope.

```mermaid
flowchart LR
  IN["Sub-HD Decoded Frame (YUV/RGB)"] --> P1["Pass 1: 5-Tap Keys Bicubic (Shared FBO, Once/Frame)"]
  IN --> E2["Inner 2x2 Anchor + 5-Tap Cross Noise Gate"]
  E2 --> CLAMP1["Span-Adaptive Cliff-Tapered Envelope Clamp"]
  P1 --> CLAMP1
  CLAMP1 --> FBO["Upscaled Intermediate Texture (1080p / Viewport Cap)"]
  FBO --> P2["Pass 2: Noise-Gated 5-Tap RCAS + Local Min/Max Clamp"]
  IN -. "Low-End Single-Pass Bypass" .-> SGSR["1-Pass Green-Luma Edge Filter (0 FBO VRAM)"]
  P2 --> DISP["Display / Stereo Eye Output"]
  SGSR --> DISP
```

---

## 4. Real-Time Temporal Upscaling & Neural Graphics Pipelines (2021–2025)

In interactive 3D engines and XR runtimes that expose sub-pixel jittered projections, motion vectors $\mathbf{v}_t$, and linear depth $Z_t$, temporal accumulation turns spatial upscaling from an ill-posed single-frame problem into amortized multi-frame reconstruction.

### 4.1 Classical Temporal Accumulation & Rejection (TAAU / FSR 2–3)

**TAAU (Unreal Engine)**, **AMD FSR 2 / FSR 3 (2022–2024)**, and **Apple MetalFX Temporal (2022)** warp the prior high-resolution history buffer $\hat{H}_{t-1}$ via backward motion vectors $\mathbf{v}_t$, lock confidence onto sub-pixel jitter samples over a sequence of frames ($N \approx 8\text{–}16$), and detect disocclusions using neighborhood color variance clipping (rectified $3\times 3$ variance box $\mu \pm \gamma\sigma$) plus depth-discontinuity masks:

$$
\hat{x}_t = (1 - \alpha_t)\,\text{clip}\!\left(\hat{H}_{t-1}(p - \mathbf{v}_t),\; \mu_t - \gamma\sigma_t,\; \mu_t + \gamma\sigma_t\right) + \alpha_t\, \text{Lanczos}(\tilde{y}_t)
$$

### 4.2 Mobile Temporal Upscaling: Qualcomm SGSR v2 (2024)

**Snapdragon Game Super Resolution 2 (SGSR v2, 2024)** replaces v1's purely spatial heuristic with a compact mobile **TAAU** pipeline engineered for tile GPUs and XR headsets. A compute/fragment conversion pass computes depth-dilated velocity and motion masks, feeding a temporal Lanczos accumulation pass with optional light sharpening—enabling $540\text{p} \to 1080\text{p}$ or $1080\text{p} \to 4\text{K}$ reconstruction on mobile SoCs without heavy matrix cores.

### 4.3 Neural Temporal Graphics: XeSS, DLSS 2–4 & FSR 4 (2022–2025)

Learned temporal upscalers replace brittle manual neighborhood clamping heuristics with neural weights trained on offline 64-SPP path-traced references:

- **Intel XeSS 1.x / 2 (2022–2024):** Multi-scale U-Net with XMX DP4a/FP16 hardware paths predicting per-pixel history blend factors and kernel weights directly from jittered color, motion vectors, and depth.
- **NVIDIA DLSS 2–3.5 $\to$ DLSS 4 (2025):** DLSS 2–3.5 used recurrent autoencoders with optical-flow stabilization; **DLSS 4 (2025)** migrated Super Resolution and Ray Reconstruction from CNNs to a **Vision Transformer architecture** (~$2\times$ parameters, ~$4\times$ compute via FP8/Tensor Cores). Global self-attention tracks long-range temporal consistency, substantially reducing disocclusion ghosting and thin-wire shimmering during rapid camera motion.
- **AMD FSR 4 (2025):** Shifted AMD's pipeline from analytical heuristics (FSR 2/3) to an FP8/INT8 machine-learning neural model running on RDNA 4 AI accelerators, closing temporal stability gaps on foliage and fine specular geometry.

| Feature | Analytic Spatial (FSR 1 / Keys+RCAS) | Mobile Temporal (SGSR v2) | CNN Temporal (DLSS 3.5 / XeSS 2) | Transformer Engine SR (DLSS 4 / FSR 4) |
|---|---|---|---|---|
| **Requires Motion/Depth Vectors** | No (works on any decoded video) | Yes (engine G-buffer) | Yes (engine G-buffer) | Yes (engine G-buffer) |
| **Temporal Shimmer Suppression** | Cross-span noise gate + RCAS clip | History Lanczos + depth rejection | Learned disocclusion weights | Spatiotemporal self-attention |
| **Thin Foliage / Sub-Pixel Detail** | Bounded by single-frame Nyquist | Multi-frame jitter accumulation | Strong, minor fast-pan trail | Near-native reconstruction |
| **Hardware Requirement** | Any WebGL2 / ES 3.0 GPU | Mobile Adreno / Mali GPU | FP16 / DP4a / Tensor | Dedicated FP8/AI Tensor Core |

---

## 5. Blind Degradation Modeling & GAN Restoration (2021–2023)

Classical bicubic SR models ($y = x \downarrow_{\text{bicubic}}$) fail catastrophically on real internet video because real streams undergo cascading blur, resize, noise, and lossy compression artifacts.

### 5.1 Random Shuffling & Second-Order Degradation Models

- **BSRGAN (Zhang et al., ICCV 2021):** Demonstrated that randomly permuting the execution order of blur kernels (isotropic/anisotropic Gaussian), downsampling operators (nearest, bilinear, bicubic, area), additive/Poisson noise, and JPEG compression generalizes far better than fixed-order synthetic pipelines.
- **Real-ESRGAN (Wang et al., ICCVW 2021):** Introduced a **high-order (second-order) degradation model** running two randomized cycles of blur–resize–noise–JPEG compression (including 2D sinc filters to mimic ringing/overshoot artifacts present in real sharpeners and codecs), paired with a U-Net discriminator with spectral normalization to stabilize GAN training without inventing spurious checkerboard noise.

```mermaid
flowchart LR
  HR["Clean HR Frame x"] --> C1["Cycle 1: Blur (Iso/Aniso) -> Resize -> Noise -> JPEG"]
  C1 --> C2["Cycle 2: Blur -> Resize -> Noise -> JPEG + Sinc Ringing Filter"]
  C2 --> LR["Synthetic Real-World LR Training Pair y"]
  LR --> GEN["Restoration Generator (RRDB / SwinIR / VSR)"]
  GEN --> PRED["Predicted HR Frame x_hat"]
  PRED --> LOSS["L1 + VGG Perceptual + U-Net Spectral-Norm GAN Loss"]
```

### 5.2 Real-World Video Pre-Cleaning: RealBasicVSR (2022)

**RealBasicVSR (Chan et al., CVPR 2022)** showed that feeding noisy/compressed video straight into bidirectional recurrent propagation amplifies compression artifacts across every subsequent frame. It inserts an image-level **pre-cleaning module** trained with an auxiliary cleaning loss before recurrent alignment, scrubbing blocking and mosquito noise *prior* to temporal propagation—precisely echoing the signal-processing principle behind pre-pass noise gating in real-time shaders.

---

## 6. Efficient CNNs, Window Transformers & State-Space Models (2021–2025)

Deep backbones for blind SR evolved across three distinct inductive biases between 2021 and 2025:

### 6.1 Shifted-Window Transformers: SwinIR, Swin2SR, HAT (2021–2023)

- **SwinIR (Liang et al., ICCVW 2021):** Adapted hierarchical Shifted-Window Transformers (Swin) to low-level restoration, achieving quadratic savings over global ViT self-attention while outperforming deeper CNNs like RCAN and RRDBNet with fewer parameters.
- **Swin2SR (Conde et al., ECCVW 2022):** Upgraded attention to SwinV2 scaled cosine attention and log-spaced continuous relative position bias, enabling resolution transfer across inference scales and robustness under compressed real inputs.
- **HAT — Hybrid Attention Transformer (Chen et al., CVPR 2023):** Combined channel attention with window self-attention plus Overlapping Cross-Attention (OCA), unlocking more contextual pixels during texture reconstruction and establishing new PSNR benchmarks on Urban100 and Manga109.

### 6.2 Efficient Mobile & Real-Time Neural SR: SPAN (2024)

**SPAN — Swift Parameter-Free Attention Network (Wan et al., CVPRW / NTIRE 2024)** won the NTIRE Efficient Super-Resolution track by replacing expensive softmax spatial/channel attention layers with **symmetric parameter-free activation attention** built on 3×3 convolutions, symmetric activation bounds, and residual identity shortcuts—reaching sub-10ms 720p inference on desktop GPUs and lightweight INT8 deployment.

### 6.3 Linear-Complexity Visual State-Space Models: MambaIR & MambaIRv2 (2024–2025)

Window transformers struggle when structural dependencies exceed the local window ($8\times 8$ or $16\times 16$), yet global quadratic attention $O(N^2)$ is prohibitive for $1080\text{p}$/4K images.

- **MambaIR (Guo et al., ECCV 2024):** Brought Selective State Space Models (Mamba) into restoration with local pixel-forgetting mitigation and channel attention, scaling linearly $O(N)$ with resolution while maintaining global image receptive fields.
- **MambaIRv2 (Guo et al., CVPR 2025):** Overcame Mamba's causal unidirectional flattening limits via **Attentive State Space Equations**, enabling non-causal attentive state querying across spatially distant tokens while preserving linear computational scaling.

| Architecture Family | Representative Models (Year) | Spatial Complexity | Receptive Field | Strengths & Limitations |
|---|---|---|---|---|
| **CNN / Efficient CNN** | RRDBNet (2018), **SPAN** (2024) | $O(N)$ | Local ($3\times 3$ stack) | Fastest inference & NPU/ONNX friendliness; weaker global texture coherence |
| **Window Transformer** | **SwinIR** (2021), **Swin2SR** (2022), **HAT** (2023) | $O(N \cdot M^2)$ | Shifted windows + OCA | Strong repeating architectural detail; higher memory traffic for attention maps |
| **Visual State-Space (SSM)** | **MambaIR** (2024), **MambaIRv2** (2025) | $O(N)$ | Image-wide linear scan | Global context at linear cost; specialized CUDA scan kernels limit WebGPU portability |

```mermaid
flowchart LR
  FEAT["Shallow Feature Extraction (3x3 Conv)"] --> RES["Deep Body: Window Self-Attention (Swin/HAT) OR Attentive SSM Scan (MambaIRv2) OR Parameter-Free Conv (SPAN)"]
  RES --> ADD["Long Skip Connection (+)"]
  FEAT --> ADD
  ADD --> UP["PixelShuffle Sub-Pixel Upsampler"]
  UP --> OUT["Reconstructed HR Image"]
```

---

## 7. Multi-Frame Video Super-Resolution Architectures (2021–2025)

Exploiting sub-pixel temporal parallax across neighboring video frames allows VSR networks to resolve details below the single-frame Nyquist limit.

### 7.1 Bidirectional Flow-Guided Recurrent VSR: BasicVSR & BasicVSR++

- **BasicVSR (Chan et al., CVPR 2021):** Showed that cleanly pairing four standard components—**bidirectional propagation**, **optical-flow feature alignment** (SPyNet), **residual aggregation**, and **PixelShuffle upsampling**—surpassed complex sliding-window deformable networks at much lower cost.
- **BasicVSR++ (Chan et al., CVPR 2022):** Added **second-order grid propagation** (coupling adjacent and two-step hidden states across forward/backward sweeps) and **flow-guided deformable alignment**, where optical flow initializes the coarse offset for Deformable Convolution v2 (DCNv2) to handle sub-pixel parallax and occlusion robustly.

```mermaid
flowchart LR
  Y["Video Frames y_{t-1}, y_t, y_{t+1}"] --> CLEAN["Pre-Cleaning Module (RealBasicVSR)"]
  CLEAN --> FLOW["Optical Flow Estimation"]
  FLOW --> DEF["Flow-Guided Deformable Alignment (DCNv2)"]
  DEF --> FWD["Forward Propagation (Order 1 + Order 2)"]
  DEF --> BWD["Backward Propagation (Order 1 + Order 2)"]
  FWD --> FUSE["Cross-Direction Feature Fusion"]
  BWD --> FUSE
  FUSE --> PIX["PixelShuffle Reconstruction -> x_hat_t"]
```

### 7.2 Video Restoration Transformers: VRT & RVRT (2022–2024)

**VRT (Liang et al., IEEE TIP 2024)** and **RVRT — Recurrent Video Restoration Transformer (Liang et al., NeurIPS 2022)** process multi-frame clips jointly via mutual self-attention across temporally aligned windows and clip-level recurrent tokens. While bidirectional architectures dominate offline quality metrics (REDS, Vimeo-90K), real-time players require strictly **causal** ($\kappa = 0$) or tiny lookahead windows ($\kappa \le 2$) to avoid buffering stalls and seek latency.

---

## 8. Diffusion & One-Step Generative Super-Resolution (2023–2026)

From 2023 onward, pre-trained Latent Diffusion Models (LDMs) and Diffusion Transformers (DiT) reshaped severe $4\times$–$8\times$ blind restoration by supplying rich natural-image and video priors capable of hallucinating plausible hair, fabric weave, brickwork, and foliage even from severely bit-starved footage.

### 8.1 Multi-Step Prior-Guided Diffusion Restoration (2023–2024)

- **StableSR (Wang et al., IJCV 2024):** Frozen Stable Diffusion backbone steered via a lightweight time-aware encoder and controllable feature wrapping balancing fidelity vs. generative detail.
- **DiffBIR (Lin et al., ECCV 2024):** Decoupled restoration into Stage 1 blind degradation removal (SwinIR) followed by Stage 2 IRControlNet latent diffusion detail synthesis.
- **SeeSR (Wu et al., CVPR 2024) & SUPIR (Yu et al., CVPR 2024):** Injected semantic visual-language prompts (RAM/LLaVA captions + degradation-robust visual encoders) so diffusion models recognize object identity before hallucinating high-frequency micro-textures, scaling **SUPIR** to SDXL-class model capacity.
- **Upscale-A-Video (Zhou et al., CVPR 2024):** Extended LDM upscaling into video via temporal 3D convolutions/attention layers and flow-guided recurrent latent propagation for multi-frame texture coherence.

### 8.2 One-Step Distilled & Adversarial Diffusion (2024–2026)

Running 20–50 DDIM denoising steps makes classical LDM upscalers unusable for interactive workloads. Three breakthroughs collapsed multi-step sampling down to **a single forward inference pass**:

- **SinSR (Wang et al., CVPR 2024):** Distilled deterministic diffusion paths via consistency-preserving single-step mapping between the LR-conditioned trajectory and HR latents.
- **OSEDiff (Wu et al., NeurIPS 2024):** Fed the low-resolution image *directly* as the diffusion starting latent (eliminating random Gaussian noise variance) and distilled a pre-trained SD prior into a **1-step network** regularized by variational score distillation (VSD), delivering ~20×–50× speedup while avoiding seed-to-seed drift.
- **SeedVR (Wang et al., CVPR 2025 Highlight) & SeedVR2 (Wang et al., ICLR 2026):** **SeedVR** introduced a shifted-window Diffusion Transformer (DiT) handling arbitrary resolutions and video lengths. **SeedVR2 (ICLR 2026)** distilled that generative video restoration transformer down to **one-step adversarial post-training** (progressive VR adversarial distillation + adaptive window attention), bringing generative video super-resolution within an order of magnitude of deterministic VSR speeds.

```mermaid
flowchart LR
  LR["Low-Res Degraded Video y"] --> ENC["VAE Encoder (OSEDiff / SeedVR2 Direct Latent)"]
  TEXT["Optional Semantic Tag / Prompt"] --> STEP1["One-Step Distilled DiT / UNet Forward Pass"]
  ENC --> STEP1
  STEP1 --> DEC["VAE Decoder"]
  DEC --> HR["Restored High-Res Output x_hat"]
  STEP1 -. "Trained with VSD + Adversarial Post-Training" .-> TEACHER["Frozen Multi-Step Diffusion / Video Teacher"]
```

| Generative Paradigm | Models (Year) | Sampling Steps | Typical Latency (1080p GPU) | Trade-Off Profile |
|---|---|---|---|---|
| **Multi-Step LDM** | StableSR, DiffBIR, SeeSR, SUPIR (2024) | 20–50 steps | 2–15 s / frame | Maximum detail on heavy 4×–8× damage; too slow for live playback |
| **One-Step Image Diffusion** | SinSR (2024), **OSEDiff** (NeurIPS 2024) | 1 step | ~80–250 ms / image | Near multi-step realism at ~30× lower cost; still risks temporal flicker on video |
| **One-Step Video DiT** | **SeedVR** (2025) $\to$ **SeedVR2** (ICLR 2026) | 1 step (SeedVR2) | Fast batch GPU | Shifted-window 3D spacetime priors preserve video texture continuity |

---

## 9. Hardware-Aware Edge, Mobile, Browser & XR Deployment

Deploying upscaling inside real-time 90 Hz HMDs, mobile SoCs, or sandboxed browser tabs (`WebGL2` / `WebGPU`) shifts the bottleneck from FLOPs to **DRAM bandwidth, intermediate render targets, and mipmap behavior**:

1. **DRAM Bandwidth Roofline on Tile-Based GPUs:** Mobile and standalone HMD GPUs (Adreno, Mali, Apple) render into small on-chip tile SRAM. Writing and re-reading an intermediate $1920\times 1080$ `RGBA8` FBO (~8.3 MB) consumes scarce memory bandwidth. Matching the Pass-1 FBO to the display tier (`balanced`/`high` two-pass when GPU budget allows vs. zero-FBO single-pass SGSR on constrained devices) reduces offscreen VRAM and per-frame texture fetches dramatically while keeping the dual-eye render loop within 11.1 ms (90 Hz) or 8.3 ms (120 Hz).
2. **Mipmap vs. Minification Aliasing Trap:** Upscaling a `480p` source into a `1080p` FBO and then rendering that FBO onto a smaller viewport window or SBS eye (`< 85%` width) causes severe single-pixel shimmering unless hardware trilinear mipmaps (`LINEAR_MIPMAP_LINEAR` + anisotropic filtering) are generated when minifying. Conversely, in native WebXR eyes ($\ge 1440\text{–}2160\text{ px}$ per eye), the texture is *never* minified below 1080p—skipping `gl.generateMipmap()` avoids expensive 11-level Vulkan/ANGLE pipeline flushes per frame.
3. **Skip-When-Native Optimization:** Running bicubic/RCAS FBO passes on media that is already $\ge 1080\text{p}$ (`1440p` / `4K`) wastes bandwidth and can soften razor-sharp native pixels; bypassing Pass 1 cleanly preserves 4K fidelity at `0 ms` overhead while letting Pass 2 run mild anti-shimmer sharpening scaled to display PPD.
4. **Precision & Dispatch in Browser Runtimes:** Neural SR models (e.g., `Swin2SR`, `SPAN`) require FP16/INT8 WebGPU/ONNX Execution Providers for live playback and are best restricted to optional desktop/still modes, leaving live 30–60 fps streaming video on 1–2 pass WebGL2/WebGPU shaders.
5. **Stereo & XR Comfort Constraints:** In binocular HMDs, per-pixel sharpening must operate identically on Left and Right views without view-dependent ringing asymmetries (which trigger binocular rivalry). Along steep foreground-to-background silhouette gradients, attenuating sharpening (`rcasEdgeAttenMin`) prevents glowing white/black outline halos from cutting across disoccluded regions.

---

## 10. Production Failure Modes & Artifact Engineering

| Failure Mode | Visual Symptom in Display | Root Signal-Processing Cause | Engineering Mitigation |
|---|---|---|---|
| **Mosquito & Block Noise Amplification** | Fizzing static halo specks inside blue skies, smooth walls, skin | Unconstrained negative-lobe RCAS saturates at max gain where $L_{\max} - L_{\min}$ is codec noise ($0.01\text{–}0.04$) | 5-tap bilinear cross-span noise gate in Pass 1 + luma-span smoothstep gate in Pass 2 RCAS |
| **Gibbs & White/Black Ringing Halos** | Bright outlines on hair, subtitles, high-contrast rooftops | Linear cubic/Lanczos negative lobes exceed source neighborhood; high white highlight clips divide near zero | Inner $2\times 2$ `[min4, max4]` clamp + cliff-tapered `maxDev` + closed-form highlight rolloff + local 5-tap clamp |
| **Minification Aliasing on Desktop / SBS** | Crawling sparkle shimmer on high-frequency bricks or foliage | `1080p` upscaled FBO sampled at `< 85%` width with `GL_LINEAR` (no mipmaps) | Enable `LINEAR_MIPMAP_LINEAR` + `8x` anisotropy only when `renderViewW < targetW * 0.85` |
| **Sub-Pixel Phase Shimmer** | Stationary lines shimmer subtly during slow HMD head micro-motion | Non-shift-invariant nonlinear steepening/clamping shifts sub-pixel zero crossings between phases | Favor smooth Keys cubic (`alpha = 0.55–0.62`) + continuous smoothstep gates; benchmark phase-shifted delta |
| **Diagonal Staircasing & Contour Aliasing** | Jagged pixels along sloped roofs, limbs, and camera cables | Separable isotropic interpolation ignores edge orientation | High-order symmetric taps, controlled cubic sharpness, and clean display anti-aliasing |
| **Text / Subtitle & Facial Hallucination** | Warped foreign glyphs or synthetic pores/wrinkles in GAN/Diffusion SR | Generative prior overrides faint real-world typography/features | Conservative semantic conditioning, fidelity-weight blending (`DiffBIR`), or disable GAN/diffusion on text/UI overlays |
| **Temporal Ghosting & Flicker** | Trails behind moving hands or popping leaf textures in VSR/TAAU | Corrupted history warping under disocclusion or stochastic diffusion noise | Covariance clipping, pre-cleaning before recurrence (`RealBasicVSR`), 1-step deterministic paths (`OSEDiff`) |

---

## 11. Evaluation Methodology, Metrics & Benchmarks (2021–2026)

Evaluating upscaling objectively requires spanning pixel accuracy, perceptual fidelity, real compression robustness, XR optical acuity, and temporal stability simultaneously.

### 11.1 Full-Reference & Streaming Quality Metrics

- **PSNR & Windowed SSIM / MS-SSIM:** Standard $\ell_2$ distortion and luminance/contrast/structure correlation ($8\times 8$ or $11\times 11$ Gaussian/box windows). Note that clean-synthetic MSE alone over-rewards mild smoothing and under-penalizes flat-area compression noise amplification.
- **VMAF (Netflix):** SVM-fused multi-scale quality index combining VIF (Visual Information Fidelity), DLM (Detail Loss Metric), and mean inter-frame temporal difference—the broadcast/streaming standard for bitrate-ladder decisions.
- **LPIPS & DISTS:** Learned VGG/AlexNet deep-feature cosine/texture distances capturing perceptual sharpness better than PSNR while penalizing unnatural GAN artifacts.

### 11.2 No-Reference Perceptual IQA & VQA (2021–2024)

When ground-truth HD footage is unavailable (in-the-wild restoration benchmarks like VideoLQ), no-reference estimators predict human Mean Opinion Scores (MOS):

- **MUSIQ (Ke et al., ICCV 2021):** Multi-scale Vision Transformer preserving native aspect ratios and hash-based spatial embeddings.
- **MANIQA (Yang et al., CVPRW 2022):** Multi-dimension attention (transposed channel + swin spatial) that led NTIRE perceptual restoration IQA tracks.
- **CLIPIQA (Wang et al., AAAI 2023) & TOPIQ (Chen et al., IEEE TIP 2024):** Vision-language and top-down semantic-to-local distortion transformers sensitive to blur, noise, and blocking.
- **Q-Align (Wu et al., ICML 2024):** Multimodal LLM discrete text-level scoring achieving state-of-the-art human MOS correlation across both IQA and Video Quality Assessment (VQA).

### 11.3 Optical, XR Display & Artifact-Safety Metrics

A rigorous real-time XR upscaling evaluation framework tracks five complementary optical checks alongside PSNR/SSIM deltas:

1. **Grating MTF & Effective PPD Ratio:** Ratio of high-frequency contrast modulation `(rowMax - rowMin)/(rowMax + rowMin)` recovered vs. ground truth (`effectivePpdRatio`) and vs. bilinear baseline (`mtfGain`), measuring true spatial frequency restoration.
2. **Compressed Flat-Area Noise Amplification (`flatNoiseAmplRatio`):** Downsample + apply 4×4 DCT quantization and deterministic noise (`CRF-26`-equivalent), then verify upscaler MAE on smooth gradients does not amplify noise over bilinear ($\le 1.05\times$).
3. **Sub-Pixel Phase Shimmer (`temporalShimmerRatio`):** Shift the HD ground truth by 1 display pixel ($\approx 0.44$ source texels at $480\text{p} \to 1080\text{p}$), re-downsample, upscale both, and measure aligned oscillation delta vs. bilinear baseline.
4. **Anti-Ringing Overshoot & Color Bias:** Fraction of pixels exceeding the local $3\times 3$ reference envelope by $> 6/255$ (`ringingOvershootFrac < 0.001`) plus absolute luminance bias (`colorBiasU8 < 0.8`).
5. **Real-Media Live Ground-Truth Alignment:** Render a real H.264-compressed `480p` capture live through the full WebGL2 display pipeline with SR `off` vs. `gpu`, align screen rectangles, and score PSNR delta, SSIM delta, and native-HD Sobel gradient correlation (`hdEdgeCorrDelta`).

### 11.4 Standard Datasets

| Dataset | Domain | Characteristics & Primary Usage |
|---|---|---|
| **DIV2K / Flickr2K** | Clean High-Res Images | 800/2650 2K images; standard bicubic benchmark training/validation |
| **Urban100 & Manga109** | Aliased / Sharp Structures | Dense repeating architectural lines & sharp illustration edges; tests ringing & MTF |
| **RealSR / DRealSR** | Paired Camera Degradation | Physically captured telephoto (HR) + wide-angle (LR) DSLR pairs |
| **REDS** | Dynamic Handheld Video | 240+ fps motion scenes (120 fps/720p); standard VSR benchmark (`BasicVSR++`, `RVRT`) |
| **Vimeo-90K / YouHQ** | Clean & 4K High-Quality Clips | 7-frame tuples (`Vimeo-90K`) and diverse clean 4K clips (`YouHQ` for `Upscale-A-Video` / `SeedVR`) |
| **VideoLQ** | Real In-the-Wild Video | Unpaired degraded web videos for no-reference VQA (`MUSIQ`, `Dover`, `Q-Align`) |

---

## 12. Open Challenges & Future Directions (2026+)

1. **Sub-10ms Causal Generative Video SR:** Bridging the latency gap between deterministic 1–2 pass shaders ($< 0.5\text{ ms}$) and 1-step distilled Video DiTs (`SeedVR2` / `OSEDiff`) under strict causal ($\kappa = 0$) streaming constraints on consumer GPUs and NPUs.
2. **Codec-In-the-Loop Neural Post-Processing:** Conditioning GPU upscalers directly on decoded bitstream metadata (QP quantization maps, macroblock partition sizes, decoded motion vectors) via WebCodecs or hardware decoders to decouple true film texture from compression artifacts cleanly.
3. **Binocular & Foveated Stereo Consistency in HMDs:** Coupling gaze-tracked variable-rate shading with view-consistent stereo super-resolution so sharp textures near the fovea fuse stably across both eyes without halo rivalry on foreground/background depth cliffs.
4. **Semantic Preservation of Text, Subtitles & UI Elements:** Preventing generative and sharp spatial upscalers from distorting small embedded captions, ticker text, and translucent HUD overlays while aggressively restoring photographic scenery in the same frame.

---

## 13. References

**Foundational Kernels & Trade-Off Theory**
- Keys. *Cubic Convolution Interpolation for Digital Image Processing.* IEEE TASSP, 1981.
- Blau, Michaeli. *The Perception–Distortion Tradeoff.* CVPR 2018.

**Analytical & Real-Time Engine Upscalers**
- AMD. *FidelityFX Super Resolution 1.0 (EASU + RCAS).* 2021.
- AMD. *FidelityFX Super Resolution 2 / 3 (FSR 2/3).* 2022–2024.
- Apple. *MetalFX Spatial and Temporal Upscaling.* 2022.
- Intel. *XeSS (Xe Super Sampling) 1 / 2.* 2022–2024.
- Qualcomm. *Snapdragon Game Super Resolution (SGSR v1).* 2023.
- Qualcomm. *Snapdragon Game Super Resolution 2 (SGSR v2 Temporal).* 2024.
- NVIDIA. *DLSS 4 Transformer Super Resolution & Multi Frame Generation.* 2025.
- AMD. *FidelityFX Super Resolution 4 (FSR 4).* 2025.

**Blind Degradation Modeling & GAN Restoration**
- Zhang, Liang, Van Gool, Timofte. *Designing a Practical Degradation Model for Deep Blind Image Super-Resolution (BSRGAN).* ICCV 2021.
- Wang, Xie, Dong, Shan. *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data.* ICCVW 2021.
- Chan, Zhou, Xu, Loy. *Investigating Tradeoffs in Real-World Video Super-Resolution (RealBasicVSR).* CVPR 2022.

**Transformers, Efficient CNNs & Visual State-Space Models**
- Liang, Cao, Sun, Zhang, Van Gool, Timofte. *SwinIR: Image Restoration Using Swin Transformer.* ICCVW 2021.
- Conde, Choi, Burchi, Timofte. *Swin2SR: SwinV2 Transformer for Compressed Image Super-Resolution and Restoration.* ECCVW 2022.
- Chen, Wang, Zhou, Dong. *Activating More Pixels in Image Super-Resolution Transformer (HAT).* CVPR 2023.
- Wan et al. *Swift Parameter-Free Attention Network for Efficient Super-Resolution (SPAN).* CVPRW (NTIRE) 2024.
- Guo et al. *MambaIR: A Simple Baseline for Image Restoration with State-Space Model.* ECCV 2024.
- Guo et al. *MambaIRv2: Attentive State Space Restoration.* CVPR 2025.

**Multi-Frame Video Super-Resolution**
- Chan, Wang, Yu, Dong, Loy. *BasicVSR: The Search for Essential Components in Video Super-Resolution and Beyond.* CVPR 2021.
- Chan, Zhou, Xu, Loy. *BasicVSR++: Improving Video Super-Resolution with Enhanced Propagation and Alignment.* CVPR 2022.
- Liang, Fan, Xiang, Ranjan, Ilg, Green, Cao, Zhang, Timofte, Van Gool. *Recurrent Video Restoration Transformer (RVRT).* NeurIPS 2022.
- Liang, Cao, Fan, Zhang, Ranjan, Li, Timofte, Van Gool. *VRT: A Video Restoration Transformer.* IEEE TIP 2024.

**Diffusion & One-Step Generative Restoration**
- Wang et al. *Exploiting Diffusion Prior for Real-World Image Super-Resolution (StableSR).* IJCV 2024.
- Lin et al. *DiffBIR: Towards Blind Image Restoration with Generative Diffusion Prior.* ECCV 2024.
- Wu et al. *SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution.* CVPR 2024.
- Yu et al. *Scaling Up to Excellence: Practicing Model Scaling for Photo-Realistic Image Restoration In the Wild (SUPIR).* CVPR 2024.
- Wang et al. *SinSR: Diffusion-Based Image Super-Resolution in a Single Step.* CVPR 2024.
- Zhou et al. *Upscale-A-Video: Temporal-Consistent Diffusion Model for Real-World Video Super-Resolution.* CVPR 2024.
- Wu, Sun, Ma, Zhang. *One-Step Effective Diffusion Network for Real-World Image Super-Resolution (OSEDiff).* NeurIPS 2024.
- Wang et al. *SeedVR: Seeding Infinity in Diffusion Transformer Towards Generic Video Restoration.* CVPR 2025 (Highlight).
- Wang et al. *SeedVR2: One-Step Video Restoration via Diffusion Adversarial Post-Training.* ICLR 2026.

**Quality Metrics & Perceptual Benchmarks**
- Wang, Bovik, Sheikh, Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM).* IEEE TIP 2004.
- Zhang, Isola, Efros, Shechtman, Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018.
- Ding, Ma, Wang, Simoncelli. *Image Quality Assessment: Unifying Structure and Texture Similarity (DISTS).* IEEE TPAMI 2020.
- Ke, Wang, Wang, Milanfar, Yang. *MUSIQ: Multi-Scale Image Quality Transformer.* ICCV 2021.
- Yang et al. *MANIQA: Multi-Dimension Attention Network for No-Reference Image Quality Assessment.* CVPRW 2022.
- Wang, Chan, Loy. *Exploring CLIP for Assessing the Look and Feel of Images (CLIPIQA).* AAAI 2023.
- Chen et al. *TOPIQ: A Top-Down Approach From Semantics to Distortions for Image Quality Assessment.* IEEE TIP 2024.
- Wu et al. *Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels.* ICML 2024.
