<p align="center">
  <img src="assets/lockup/nijin-lockup-transparent.svg" alt="NijiN" width="420">
</p>

# NijiN.LiteBurstSuite (`nijinLBS`)

**[English](#nijinliteburstsuite-nijinlbs) · [简体中文](#nijinliteburstsuite-nijinlbs-简体中文)**

**Download / 下载：[`NijiN.LiteBurstSuite v3.0.0-preview3` (macOS · Windows · Linux)](https://github.com/A2Sumie/NijiN.LiteBurstSuite/releases/tag/v3.0.0-preview3)**

**Multi-Frame RAW Imaging Suite** (`Metal` · `Vulkan` · `ARM64 NEON` · `x86_64 AVX2`)

> **Current Release: `v3.0.0-preview3` — Unified Engine Selection (`HQ` / `Standard` / `Fast Preview`), Dedicated Fujifilm X-Trans `6×6` Pipeline, Optical `1.5× (3:2)` Super-Resolution & Native-Pixel Digital Teleconverter (`--tele` / `--auto-frame` / `--probe-af`), Built-in `nijinWVDC v0.4.0` (Sony A7R VI 66.8 MP ARW6 & Faster TicoRAW), Laptop-Friendly `< 9 GiB` Streaming, and `C²` Chroma & Grating-QA Hardening**

`NijiN.LiteBurstSuite` (**`nijinLBS`**) is a pure-physics multi-frame RAW imaging suite providing **`1×` True-Sampled RGB enhancement, `1.5× (3:2)` optical super-resolution, `2×` RAW/RGB super-resolution, native-pixel digital teleconverter (`1.5×`/`2×`), temporal synthesis, 27 physical field maps, `8×` linear RAW optics metrology, multi-regime physical refocusing, handheld optical operators, scientific observers, and paired training dataset generation**. Native desktop studios are built with `AppKit` (macOS) and `Win32 GDI+` (Windows), featuring a 3-column × 3-workspace layout (`1 Develop & Time`, `2 Optics & Bokeh`, `3 Metrology & Lab`) with Engine selection, `1.5×` & Teleconverter/Auto-Framing Sheet, one-click Fast Preview, live delivery file plan, external `.lng` live language switching (`en-US` / `zh-CN`), one-click session diagnostic log export, and `--no-tool-exif` privacy control. Built-in first-party **`nijinWVDC v0.4.0`** + **`LibRaw 0.23-HE*`** natively supports Bayer, Fujifilm `6×6` X-Trans, Nikon `.NEV` video RAW containers (`#frame=K`), `.jxs`, Nikon Z8/Z9 HE/HE\*, Sony A7R VI (`ILCE-7RM6`) 66.8 MP 4-tile ARW6, and `.DXO` SuperRAW.

> **Design Guarantees — Purely Mathematical · Strictly Deterministic · Zero Learned Priors · Zero Hallucination**
> - **Purely Mathematical**: 100% explicit optical sampling geometry and Poisson-Gaussian photon statistics — zero neural networks, zero black-box weights, zero external model files.
> - **Strictly Deterministic**: Bit-for-bit reproducible output for fixed inputs, parameters, and compute backend (CPU row reductions are thread-count and schedule invariant, Vulkan compute repeats bit-identically across runs, and 16-bit TPDF dither uses stateless pixel-coordinate `SplitMix64` hashing rather than random seeds; cross-backend differences between CPU SIMD, Metal, and Vulkan reflect IEEE-754 FMA/SFU rounding only, median **`130–135 dB`**).
> - **Zero Learned / External Priors**: Zero training datasets, zero learned image distributions, and zero patch dictionaries; uses only first-principles sensor physics ($\text{Var}(I)=\sigma_0^2+gI$, CFA/OLPF diffraction geometry) and local analytical signal regularizers.
> - **Zero Hallucination**: Every reconstructed pixel traces directly to captured photons across the burst; physically unobserved subpixel phases or parallax are explicitly flagged via `_field_phase` and observability gates rather than synthesized.

<p align="center">
  <img src="assets/ui_macos.png" width="49%" alt="macOS Native AppKit Studio (en-US)" />
  <img src="assets/ui_macos_zh.png" width="49%" alt="macOS Native AppKit Studio (zh-CN)" />
</p>

## What's New in `v3.0.0-preview3`

- **Unified Engine Selection (`--engine auto|hq|standard|fast-preview`)**:
  - **`HQ` (default for Bayer `photo` bursts, `N ≥ 3`, `1×`/`1.5×`/`2×`)**: High-accuracy cross-shutter multi-frame reconstruction delivering **`+5.07 to +7.47 dB`** median gain over single-frame RAW across two independent 21-scene optical ground-truth suites, with laptop-friendly `--mem-budget-gb 4` stripe streaming keeping peak RAM at **`8.54–8.95 GiB`** (`-63%..-65%` vs full resident) on 45.4 MP 8-frame bursts.
  - **Dedicated Fujifilm X-Trans `6×6` Pipeline**: Cleanly separated `6×6` preprocessing, phase/chroma refinement, and compute kernels across `CPU`, `Metal`, and `Vulkan` — zero Bayer heuristic cross-talk and full `1×`/`1.5×`/`2×` support on X-H2 (40 MP) and X-H2S (26 MP).
  - **Built-in & Standalone `bayer1x` Fast Preview (`--engine fast-preview`)**: Sub-second `1×` burst fusion (**`0.64 s`** NEF / **`0.37 s`** DNG on Apple M1 Max; **`0.74 s`** on Windows/Linux CPU) and **`3.66 s` `2×` / `4.00 s` `1.5×`** in **`< 0.44 GiB` RAM**; also available as a standalone zero-dependency CLI & embeddable C++20 static library under [`bayer1x/`](bayer1x/README.md).
- **Optical `1.5× (3:2)` Super-Resolution & Native-Pixel Digital Teleconverter (`--tele 1.5x|2x`)**:
  - Fused 20-tap symmetric Kaiser-Sinc `4:3` anti-aliasing (`-0.053 dB` passband droop at `1×` Nyquist, **`-50.0 / -68.4 dB`** stopband attenuation) with `1.5×` RGB and 3-channel `1.5×` Linear DNG export (`--rgb-scale 1.5x`, `--raw-scale 1.5x`).
  - Native-pixel digital teleconverter (`--tele 1.5x|2x`, `--tele-center <nx,ny>`): reconstructs only the cropped ROI at `1.5×`/`2×` back to exact native sensor resolution (`W1 × H1`) and records EXIF `DigitalZoomRatio`.
  - Zero-RAW-decode multi-vendor EXIF 2D AF-point & DoF inspection (`--probe-af`) plus lightweight zero-weight auto-framing (`--auto-frame off|af|auto`, using macOS `Vision.framework` on macOS, zero-weight optical+AF fallback everywhere, or an optional sidecar plugin via `--auto-frame-plugin`, previewable with `--probe-autoframe`).
- **Built-in `nijinWVDC v0.4.0`**:
  - **`1.43–1.49×`** faster bit-exact Nikon HE/HE\* TicoRAW decoding, ROI slice-window skip decoding (**`-52.9%` / `-74.0%`** decoded pixels on `1.5×` / `2×` tele), full **Sony A7R VI (`ILCE-7RM6`, 66.8 MP 12-bit 4-tile ARW6)** support, and 32-bit EXIF 2.3 `ISO > 65535` (`72000`/`80000`/`102400`) roundtrip.
- **Refreshed Native macOS AppKit & Windows Win32 GUIs**:
  - Engine selector (`Auto / HQ / Standard / Fast Preview`), `1.5×` scale & Teleconverter / Auto-Framing Sheet, one-click Fast Preview launch without mutating persistent preferences, live delivery file plan preview, and full `en-US` / `zh-CN` `.lng` live language switching.
- **Quality & Artifact Hardening**:
  - $C^2$ bilateral Cubic B-spline `1×→2×` chroma upsampling across CPU, Metal, and Vulkan (`51` embedded SPIR-V kernels), $C^1$ raised-cosine feathered `256×256` chroma tiles eliminating high-ISO tile-boundary noise artifacts, parallel `N ≥ 5` `2×` passband lock (**`~70×`** stage speedup, thread-count invariant), and an automated periodic grating-artifact QA gate (`make test-grating-qa`).

## Suite Workspaces

| Zone / Workspace | Key Capabilities |
|---|---|
| **Left Queue, Intake & Frame Dock** | EXIF cadence burst clustering, `Intake...` tuner (decoder route, `.NEV` frame slice, burst gap, min rel sharpness, max shift, lucky imaging, max cluster frames), per-frame AF score & pose lock |
| **1 Develop & Time** | Unified Engine (`Auto / HQ / Standard / Fast Preview`), `Photo / Astro / Sci / Archive` presets, `1× / 1.5× / 2× / Both` scale & **Teleconverter / Auto-Framing Sheet** (`--tele`, `--auto-frame`), one-click **Fast Preview**, `.nlens` v1 optical profiles, `Pose Freeze / Clean Plate / Virtual ND / Strobe / Focus Stack`, photon-conserving flux sharpening (`--m5b-mode`), and `--mem-budget-gb` stripe streaming |
| **2 Optics & Bokeh** | Linear optical glass diffusion (`HDF / Black Mist / Ultra Contrast / Halation`, neutral/warm), continuous spectral CA, bokeh shaping (`de-nisen / swirl / aspect / onion`), 2.5D HTML viewer & positive STF physical refocusing |
| **3 Metrology & Lab** | Subpixel trajectory, $4\times 4$ Brillouin Schur completeness ($\Phi_L$) & Split-Half `FRC` suitability scorecard (`[Metrics]`), `8×` linear RAW stellar ePSF / slanted-edge MTF50 radar, `.lcp` / passport PNG / telemetry JSON, 27 selectable `--fields`, `O1–O10` scientific observers & passband-locked `org.nijin.paired_raw.v3` dataset tiles |
| **Right Gate, `NOPB/1` & Delivery Dock** | Live SR suitability (`STRONG_2X / MARGINAL_2X / RECOMMEND_1X`), live delivery file plan preview, group-isolated `.nib` sidecar docking, `SOF3` DNG / `1.5×` Linear DNG & **17 streaming RGB formats** (`TIFF Deflate/HQ/LZW/8/Raw`, `PSD/PSB`, `JPEG XL`, `JPEG 2000`, `PNG 16/8`, `JPEG 4:4:4`, `WebP`, `EXR`, `JPEG XS`) |

## Visual Showcase & Benchmarks (`v3.0.0-preview3`)

All real-photo crops below are pixel-locked directly from camera RAW outputs (`1×` crops are nearest-neighbor magnified to match native `2×` / `1.5×` scale with zero synthetic sharpening).

### 1. Real-Photo ROI Showcase Plates

**Plate 1 — Multi-Scale Burst Super-Resolution (`Single-Frame 1×` / `HQ 1×` / `HQ 1.5×` / `HQ 2×`)**
<p align="center">
  <img src="assets/showcase/showcase_1_multiscale_hq_roi.jpg" width="100%" alt="Multi-Scale Burst Super-Resolution Real-Photo ROIs: Single-Frame 1x vs HQ 1x, HQ 1.5x, and HQ 2x" />
</p>

**Plate 2 — High-ISO Photon-Fusion Denoising & Dedicated Fujifilm X-Trans `6×6` (`ISO 2500 – ISO 51200`)**
<p align="center">
  <img src="assets/showcase/showcase_2_high_iso_and_xtrans_roi.jpg" width="100%" alt="High-ISO Photon-Fusion Denoising and Dedicated Fujifilm X-Trans 6x6 Real-Photo ROIs (ISO 2500 to ISO 51200)" />
</p>

**Plate 3 — Fast Preview vs HQ Engine Trade-Off & Sony A7R VI (`ILCE-7RM6`, 66.8 MP) 4-Tile ARW6 Unpacking**
<p align="center">
  <img src="assets/showcase/showcase_3_fastpreview_and_arw6_roi.jpg" width="100%" alt="Fast Preview vs HQ Engine Real-Photo ROIs and Sony A7R VI 66.8 MP 4-Tile ARW6 Seamless Unpacking" />
</p>

**Plate 4 — Native-Pixel `1.5×` Digital Teleconverter (`--tele 1.5x`) vs Single-Frame Digital Crop**
<p align="center">
  <img src="assets/showcase/showcase_4_tele_15x_roi.jpg" width="100%" alt="Native-Pixel 1.5x Digital Teleconverter Real-Photo ROI Comparisons vs Single-Frame Digital Crop" />
</p>

**Plate 5 — `1.5×` & `2×` Optical Detail Recovery: Micro-Printed Script & Dense Architectural Facades**
<p align="center">
  <img src="assets/showcase/showcase_5_detail_recovery_15x_2x_roi.jpg" width="100%" alt="1.5x and 2x Optical Detail Recovery Real-Photo ROIs: Micro-Printed Text and Architectural Facades" />
</p>

**Plate 6 — Dedicated X-Trans `6×6` (Fuji X-H2 / X-H2S) & Micro-Texture `1.5×` / `2×` Detail Recovery**
<p align="center">
  <img src="assets/showcase/showcase_6_micro_texture_and_xtrans_15x_2x_roi.jpg" width="100%" alt="Dedicated X-Trans 6x6 (Fuji X-H2 40 MP and X-H2S ISO 12800) and Micro-Texture 1.5x/2x Detail Recovery ROIs" />
</p>

### 2. Measured Quality Benchmarks

<p align="center">
  <img src="assets/showcase/chart_1_quality.png" width="100%" alt="Quality Chart: Multi-Scale PSNR Gains Across Two Independent 21-Scene Optical-GT Sets and 1.5x 20-Tap Kaiser-Sinc Anti-Aliasing Response" />
</p>

### 3. Performance, GPU Acceleration & Peak Memory

<p align="center">
  <img src="assets/showcase/chart_2_performance.png" width="100%" alt="Performance and Memory Chart: Apple M1 Max Metal, Windows 11 RTX 4080 SUPER Vulkan vs CPU, and Low-Memory Streaming Peak RAM" />
</p>

### 4. Multi-Platform Verification & Benchmark Summary

| Category | Platform / Corpus | Verified Measurement |
|---|---|---|
| **Multi-Frame Optical-GT Quality** | Two independent 21-scene static optical-GT burst sets (`42` bursts total) vs Single-Frame RAW (`0 dB`) | `Fast Preview 1×`: **`+1.81 / +2.32 dB`**, `2×`: **`+1.85 / +1.08 dB`**, `1.5×`: **`+2.28 / +1.42 dB`**, **`HQ 1×`: `+5.07 / +7.47 dB`** |
| **Physical Oracle, Field & Grating QA** | `162`-case physical suite, `7`-scene real-camera field suite, `make test-grating-qa` + 29-case multi-vendor sweep | **`162 / 162 PASS`** (`1×: 144/144`, `2×: 18/18`); **`7 / 7 PASS`** field suite; **`14 / 14` (100%)** grating recall, **`0%`** false positives, **`0`** pipeline grating defects across Nikon / Sony / Fuji / DxO |
| **`1.5× (3:2)` Anti-Aliasing Response** | 20-tap symmetric Kaiser-Sinc (`β = 6.0`, `f_c = 0.67` cy/`1×`-px) | **`-0.053 dB`** passband droop at `1×` Nyquist (`0.50`); **`-49.99 dB`** at `0.85` and **`-68.40 dB`** at `0.92` |
| **macOS Apple M1 Max (`Metal` + `NEON`)** | Nikon Z8 `45.4 MP × 8` `.NEF` burst (`45.4 MP / 102 MP / 182 MP`) | `Fast Preview`: **`0.64 s`** `1×` (`DNG 0.37 s`, `0.36–0.43 GiB` RAM), **`3.66 s`** `2×`, **`4.00 s`** `1.5×`; `HQ 1×`: **`45.5 s`** (standard) / **`75.4 s`** (dense); `--mem-budget-gb 4` streaming peak RAM **`8.54–8.95 GiB`** (`-63%..-65%`) |
| **Windows 11 (`5800X3D` + `RTX 4080 SUPER` `Vulkan`)** | `51` embedded SPIR-V compute kernels; Z8 `45.4 MP` `.NEF` bursts (`3f` / `5f`) | `Fast Preview 1×`: **`0.74 s`** (100% SHA-256 bit-identical Windows == Linux); `--tele 1.5x`: `45.0 s` CPU → **`12.4 s`** Vulkan (**`3.6×`**); `--tele 2x`: `28.6 s` CPU → **`8.1 s`** Vulkan (**`3.5×`**); 100% bitwise repeat determinism across `57 / 57` Vulkan runs |
| **Cross-Platform Parity (`macOS` / `Windows` / `Linux`)** | macOS M1 Max (`Metal`/`CPU`) vs Windows 11 (`Vulkan`/`CPU`) vs WSL2 Ubuntu Linux (`CPU`) | `win-vulkan` vs `mac-metal` median **`130.2–133.1 dB`**; `win-cpu` vs `mac-cpu` median **`132.8–134.7 dB`**; `linux-cpu` vs `mac-cpu` median **`131.4–134.5 dB`** |
| **Built-in `nijinWVDC v0.4.0`** | Nikon Z8 HE/HE\* `.NEF`, `.NEV` 14-bit, Sony A7R VI (`ILCE-7RM6`, 66.8 MP 4-tile ARW6), EXIF `ISO > 65535` | **`1.43–1.49×`** faster bit-exact TicoRAW decode; ROI slice-window skip **`-52.9% / -74.0%`** pixels (`1.5× / 2×` tele); A7R VI cross-platform parity **`135–140 dB`**; `ISO 72000–102400` exact 32-bit roundtrip |
| **Lossless & Visually-Lossless Storage** | Z8 `45.4 MP -> 182 MP` `2×` masters (`17` streaming RGB formats) | `SOF3` 16-bit Lossless DNG **`0.39×`** (`dng-hq` **`0.09×`**); `Predictor=2` 16-bit Lossless TIFF **`0.39×`** (`tiff-hq` **`0.19×`** raw / **`0.48×`** lossless) |

See [Validation Record](docs/VALIDATION.md) for the full multi-platform verification ledger, [Implementation Mapping](docs/IMPLEMENTATION.md) for source entry points and test targets, and [Specification Index](docs/README.md) for architecture volumes.

> **Documentation Index**: [**`ALGORITHM.md` (Core Physics & Physical Field Maps)**](ALGORITHM.md) ｜ [**`CLI.md` (CLI Options & Convergence Reference)**](CLI.md) ｜ [**`bayer1x/README.md` (Standalone Fast Preview Engine)**](bayer1x/README.md) ｜ [**`NOTICE.md` (Third-Party Attributions)**](NOTICE.md)

---

## Super-Resolution Foundation

- **Zero-Dependency Cross-Platform GPU + SIMD Acceleration (`--backend auto|gpu|metal|vulkan|cpu`)**
  - **macOS (`Metal`)**: Native `Metal.framework` unified zero-copy compute (`MTLResourceStorageModeShared`).
  - **Windows / Linux (`Vulkan`)**: Embeds **51 precompiled Vulkan 1.0 `SPIR-V`** compute shaders (including dedicated Bayer and Fujifilm X-Trans `6×6` kernels and $C^2$ bilateral Cubic B-spline `1×→2×` chroma upsampling) using the GPU driver's native `vulkan-1.dll` / `libvulkan.so.1` (NVIDIA / AMD / Intel, zero external SDKs). Desktop discrete GPUs outrank integrated GPUs automatically; mobile APUs and pre-Xe2 Intel iGPUs default to optimized CPU execution unless GPU is explicitly selected.
  - **CPU fallback (`ARM64 NEON` / `x86_64 AVX2`)**: Cache-topology-aware streaming (`heraw_cpu_cache.hpp`), AC/DC battery detection (disabling SMT by default on battery), and cross-backend 16-bit parity exceeding **`130 dB`** median.
- **Lossless-First Encoding & Visually-Lossless Lossy Modes (Full EXIF/GPS Retention)**
  - **`2×` / `1.5×` / `1×` Linear DNG 1.4**: Defaults to **`DNG 16-bit Lossless`** (`SOF3` 2D predictor, `0.39×`), plus `dng-linear` (3-channel camera-linear `1×`/`1.5×`/`2×` DNG), visually-lossless `dng-hq` (`0.09×`), 16-bit half-float HDR `dng-fp16` (`0.29×`), and uncompressed `dng-raw` (`1.00×`).
  - **`2×` / `1.5×` / `1×` Rendered RGB (`sRGB` / embedded ICC v2.4 `Adobe RGB`, 17 Formats)**: Defaults to **`16-bit Lossless TIFF`** (`Predictor=2` word-differenced parallel `Deflate`, `0.39×`), plus visually-lossless **`tiff-hq`** (`~0.48×` lossless TIFF), `tiff-lzw`, `tiff-8`, `tiff-raw`, 16-bit **`psd`** (auto-upgrading `> 30,000 px` or `> 2 GB` to **`.psb`**), 16-bit **JPEG XL** (`jxl` / `jxl-lossless`), 16-bit tiled **JPEG 2000** (`jp2` / `jp2-lossless`), `png`, `png-8`, `jpg` (`4:4:4`), `webp` (`VP8L`), Multi-Part `exr`, and 14-bit **JPEG XS** (`jxs` / `jxs-lossless`, with `--decode-jxs`).
  - **Metadata Privacy (`--no-tool-exif [on|off]`)**: Off by default. When enabled, exported DNG, TIFF, PNG (`eXIf`), and JPEG XS (`Exif`) omit `Tag 11 ProcessingSoftware` and all tool branding while keeping source camera firmware `Tag 305` and full `ExifIFD` / `GPSInfo` / ICC metadata.
- **Four Scene Presets (`Photo` / `Sci` / `Arc` / `Astro`)**
  - **`Photo`**: Multi-frame HQ reconstruction, photon-conserving flux sharpening, adaptive auto-exposure, hue-preserving highlight rolloff, and flat-region edge polish.
  - **`Sci`**: Strictly radiometrically linear truth (PSF deconvolution, auto-exposure, highlight rolloff, and edge polish disabled; conservative spatial denoise and strict deghosting).
  - **`Arc`**: Neutral archive master without PSF sharpening or edge polish.
  - **`Astro`**: Built for **untracked handheld astrophotography / nightscapes** — cross-CFA anti-star-eater gate, stellar & nebula color preservation, dual-domain celestial 6-term quadratic + horizon flow alignment, `ISO 64–102400` hot-pixel-immune black-frame filtering, halo-bounded stellar RL, and shadow-anchored `asinh` stretch.
- **Inline Diagnostics & AF Subject Triage**
  - Computes scene diagnosis, `2×2` quadrant coverage, sharpest crown anchor candidate, EXIF 2D AF-point location, and per-frame AF/drift telemetry inside the GUI immediately after drop-in (plus interactive terminal `--wizard` and zero-RAW-decode `--probe-af` / `--probe-autoframe`).

---

## Core 6-Stage Physical Pipeline

`nijinLBS` relies strictly on **optical sampling geometry and Poisson-Gaussian photon statistics** with zero generative hallucination (complete equations in [**`ALGORITHM.md`**](ALGORITHM.md)):

1. **Stage 0 — 5D Scene Diagnosis & Hot-Pixel-Immune Burst Clustering**: Millisecond EXIF header scan, truncated/double-green `1/4`-scale matched filtering for `ISO 64–102400` dark-frame rejection and star detection, EXIF 2D AF/auto-framing geometry, and crown frame selection.
2. **Stage 1 — Dark-Frame-Free `G1/G2` Bias Calibration & Cross-CFA Anti-Star-Eater Gate**: Symmetrically cancels `G1/G2` electronic offset using patch medians without separate dark frames; separates single-diode hot pixels from true optical point sources using orthogonal opposite-color neighbor leakage and 6-tap Lagrange peak protection.
3. **Stage 2 — Blind Poisson-Gaussian Noise Calibration**: Regresses readout variance $\sigma_0^2$ and shot gain $g$ across log-luminance bins and refines via temporal frame differences (immune to lossy compressed RAW spatial smoothing).
4. **Stage 3 — Pyramid Subpixel Flow, Astro Dual-Domain Alignment & Anti-Hollow Deghosting**: Coarse-to-fine ZNCC parabolic optical flow (or 6-term stellar quadratic + horizon alignment in `Astro`), sensor-coordinate `C13` residual cleanup, dual-scale Poisson-Gaussian Z-score rejection + morphological closing, and 3-gate rigid micro-patch SR recovery.
5. **Stage 4 — Dedicated Bayer `2×2` & X-Trans `6×6` Multi-Frame Fusion & `±4 EV` AEB GLS**: Cleanly separates Bayer HQ / Standard pipelines from Fujifilm X-Trans `6×6` (`HalfCellGreenKappa` sub-cell green centroids & dedicated `6×6` kernels), aggregates subpixel green geometry with structure-tensor / curvature modulation, solves native-grid opponent chroma with $C^1$ feathered `256×256` tiles, and switches `±4 EV` AEB sequences to native-variance GLS (`1×`, `1.5×`, or `2×`).
6. **Stage 5 & Stage 6 — NLT-VST, `64×64` COLA FFT 4-Octave SURE, $C^2$ Bilateral Cubic B-Spline Chroma, `1.5×` Kaiser-Sinc Decimation & Lossless Encoding**: Normalizes Poisson-Gaussian + wavelet quantization variance with 4-point Gauss-Legendre NLT-VST, denoises via `64×64` COLA 2D FFT 4-Octave SURE, applies Morozov-gated `M5-A` Schur GLS + photon-conserving flux sharpening (`--m5b-mode`), upsamples `1×→2×` chroma with $C^2$ bilateral Cubic B-spline kernels across CPU/Metal/Vulkan, optionally decimates `2×→1.5×` via fused 20-tap Kaiser-Sinc, and streams out `SOF3` DNG / `Predictor=2` Deflate TIFF / 17 RGB formats.

---

## 16-bit Physical Field Maps

Enabling GUI **Phys Fields** (`--out-field <prefix>` / `--emit-field`) exports pixel-registered 16-bit lossless maps (`[0, 65535]`). The default carrier (`--field-mode split`) writes independent 16-bit single-channel grayscale PNGs directly usable as Layer Masks or ML training weights:

| Default Gray PNG | Physical Quantity | Scale (`0 Black -> 65535 White`) | Primary Workflow Usage |
| :--- | :--- | :--- | :--- |
| **`*_field_motion.png`** *(or `_field_sky.png` in Astro)* | Anti-hollow moving object / sky matte | Standard: moving regions white, static black; `Astro`: sky white, ground black | Direct Photoshop / Affinity layer mask for isolated sky/subject edits |
| **`*_field_phase.png`** | `2×2` subpixel SR confidence | Higher value = fuller 4-quadrant phase sampling & valid frame stack | Per-pixel confidence weights in `Sci` model training (`L1`/MSE mask) |
| **`*_field_focus.png`** | 2nd-order Laplacian optical focus field | High-SNR in-focus structure white, defocus bokeh `0` | Invert for pure optical bokeh masking or corner field-curvature inspection |

Extended fields (27 total via `--fields`, including `depth`, `depth_confidence`, `dff_depth`, `defocus`, `specular`, `sigma`, `coherence`, `velocity`, `flicker`, `turbulence`, `O1..O5` intrinsics, `normal_x`, `normal_y`, `occlusion`) export at native `0.5×` (`--field-scale native`, default) or resampled `1x|2x`, across `--field-format auto|png|tiff|jxl|exr|webp|nib`, `--field-precision auto|u8|u16|f16|f32|log16|oct32`, and `--field-compression lossless|vis-lossless` (see [`CLI.md`](CLI.md), [`ALGORITHM.md`](ALGORITHM.md), and [`docs/NLENS_SPEC_AND_LLM_PROMPT.md`](docs/NLENS_SPEC_AND_LLM_PROMPT.md)).

---

## Quick Start

### 1. Prebuilt Packages ([Releases](https://github.com/A2Sumie/NijiN.LiteBurstSuite/releases))

- **macOS (Apple Silicon `arm64`, `.dmg`)**:
  1. Open the `.dmg` and drag **`NijiN.LiteBurstSuite.app`** into **`Applications`** (bundles both AppKit GUI and `nijinLBS` CLI).
  2. **First-launch Gatekeeper clearance (unsigned ad-hoc bundle)**: Run once in Terminal if macOS reports an unverified developer:
     ```bash
     xattr -rd com.apple.quarantine /Applications/NijiN.LiteBurstSuite.app
     ```
     *(Or approve via **System Settings → Privacy & Security → Open Anyway**.)*
  3. CLI path inside bundle: `/Applications/NijiN.LiteBurstSuite.app/Contents/MacOS/nijinLBS --help`.
- **Windows (`x64`, `.zip`)**: Extract the release archive and launch **`nijinLBS_gui.exe`** or run **`nijinLBS.exe`** from terminal.
- **Linux (`x64`, `.tar.gz`)**: Extract `nijinLBS-v*-Linux-x64.tar.gz` and run `./nijinLBS` from terminal (Vulkan compute + AVX2, `glibc 2.25+` with static `libstdc++`).

### 2. Common CLI Examples

```bash
# 1) Default HQ 1× / 1.5× / 2× burst reconstruction (laptop-friendly 4 GiB stripe streaming)
./nijinLBS --engine auto --mem-budget-gb 4 --rgb-scale 1x --out-rgb-1x out_1x.tif burst/*.NEF
./nijinLBS --engine auto --mem-budget-gb 4 --rgb-scale 1.5x --raw-scale 1.5x --out-rgb out_15x.tif --out-raw out_15x.dng burst/*.NEF
./nijinLBS --engine auto --mem-budget-gb 4 --out-raw out_2x.dng --out-rgb out_2x.tif burst/*.NEF

# 2) Sub-second Fast Preview (1× / 1.5× / 2×, <0.44 GiB RAM)
./nijinLBS --engine fast-preview --rgb-scale 1x --out-rgb-1x preview_1x.tif burst/*.NEF
./nijinLBS --engine fast-preview --rgb-scale 1.5x --out-rgb preview_15x.tif burst/*.NEF

# 3) Native-pixel 1.5× Digital Teleconverter with zero-weight auto-framing (+ EXIF DigitalZoomRatio)
./nijinLBS --tele 1.5x --auto-frame auto --out-rgb tele_15x.tif burst/*.NEF
./nijinLBS --probe-af burst/DSC_0001.NEF              # Zero-RAW-decode 2D AF-point & DoF JSON
./nijinLBS --probe-autoframe burst/DSC_0001.NEF       # Zero-RAW-decode preview + AF + subject framing JSON

# 4) Dedicated Fujifilm X-Trans 6×6 burst -> 3-channel LinearRaw DNG + 16-bit TIFF
./nijinLBS --raw-format dng-linear --rgb-scale 2x --out-raw fuji_2x.dng --out-rgb fuji_2x.tif fuji_burst/*.RAF

# 5) Untracked handheld nightscape: 5D wizard + split 16-bit field maps (_sky / _phase / _focus.png)
./nijinLBS --wizard --out-raw astro_2x.dng --out-rgb astro_2x.tif --out-field astro_field night_burst/*.NEF

# 6) Recursive card scan, hero-pick harvesting (`.dop`/`.xmp`), or Nikon .NEV RAW video bursts
./nijinLBS --scan-dir /Volumes/CAMERA_CARD/DCIM --recursive --from-picks auto --emit-rgb --rgb-format tiff-hq --out-dir ./picks_out
./nijinLBS --decoder wvdc --nev-frames 0-7 --out-dir ./nev_out --emit-rgb clip.NEV

# 7) Standalone ultra-fast bayer1x CLI (zero external dependencies; see bayer1x/README.md)
make -C bayer1x && ./bayer1x/build/bayer-z8-direct --nef --scale 1.5x -j 8 -o fused_15x.tif burst/*.NEF
```

See [**`CLI.md`**](CLI.md) for all options and [**`ALGORITHM.md`**](ALGORITHM.md) for equations and PyTorch training examples.

---

## Building from Source

Requires a **C++20** compiler (AppleClang 21+, GCC 15+, or MinGW-w64 GCC 16+).

```bash
# Recompile 51 Vulkan SPIR-V shaders (requires glslc when modifying shaders/build_shaders.py)
python3 shaders/build_shaders.py

# Build macOS native Metal CLI + AppKit GUI
make nijinLBS nijinLBS_gui LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft

# Run automated periodic grating-artifact QA self-test
make test-grating-qa

# Package macOS .app and .dmg
make dmg LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft

# Cross-compile Linux x64 static CLI (requires x86_64-unknown-linux-gnu-g++ and Linux static libs)
make nijinLBS_linux LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft
make linux-tar

# Cross-compile Windows x64 static CLI + Modern GDI+ Win32 GUI (requires mingw-w64)
make nijinLBS.exe nijinLBS_gui.exe LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft
make windows-zip
```

License: First-party source code is licensed under [**Apache License 2.0 (`Apache-2.0`)**](LICENSE); bundled third-party notices appear in [**`NOTICE.md`**](NOTICE.md).

## Author & Support

- **Author**: A2Sumie · X [`@kA2Sumie`](https://x.com/kA2Sumie)
- **Support this project**: Please follow [`@sally_amaki`](https://x.com/sally_amaki) · [`@sallyamakiofficial`](https://www.youtube.com/@sallyamakiofficial) · [`@227SMEJ`](https://x.com/227SMEJ) and [★ Star on GitHub](https://github.com/A2Sumie/NijiN.LiteBurstSuite) — *Your goodwill is the greatest support.*

## Special Acknowledgments

Software engineering and implementation for this project were led by **Google Gemini 4 (Carbon/Orchestrator Carbon)**.

The **NijiN** project also benefited from:
- **Xiaomi MiMo-2.6-Pro**
- **MoonShot Kimi-3/Kimi-3.1-Pro**
- **OpenAI GPT-6 Astra/6.1 Sol**
- **Z.ai GLM-5.3-Flash**
- **DeepSeek V4 Pro-0813**
- **Sakana.ai Fugu/Fugu-Ultra 1.0**

---

# NijiN.LiteBurstSuite (`nijinLBS`) 简体中文

**Multi-Frame RAW Imaging Suite**（`Metal` · `Vulkan` · `ARM64 NEON` · `x86_64 AVX2`）

> **当前版本：`v3.0.0-preview3` — 统一引擎选择（`HQ` / `Standard` / `Fast Preview`）、独立富士 X-Trans `6×6` 管线、光学 `1.5× (3:2)` 超分与原生像素数码增距（`--tele` / `--auto-frame` / `--probe-af`）、内置 `nijinWVDC v0.4.0`（支持 Sony A7R VI 66.8 MP ARW6 与高速 TicoRAW）、笔记本友好 `< 9 GiB` 流式内存，以及 `C²` 色度上采样与光栅 QA 门禁**

`NijiN.LiteBurstSuite`（简称 **`nijinLBS`**）是一款纯物理数学建模的多帧 RAW 影像套件，提供 **原生 `1×` 16-bit 真采样 RGB 强化、`1.5× (3:2)` 光学抗混叠超分、`2×` RAW/RGB 超分、原生像素数码增距（`1.5×`/`2×`）、时间重编程、27 项物理场、线性 RAW `8×` 光学诊断、多物理域重对焦、手持光学算子、`O1–O10` 科学观测与配对训练数据集生成**。原生桌面工作台采用 macOS `AppKit` 与 Windows `Win32 GDI+` 构建，提供三栏 × 三工作区布局（`1 显影与时空` / `2 光学与散景` / `3 计量与科学场`），支持引擎选择、`1.5×` 比例与数码增距/自动构图面板、一键极速预览、实时交付文件清单预览、外置 `.lng` 实时双语切换（`zh-CN` / `en-US`）、会话日志一键导出与 `--no-tool-exif` 隐私开关。内置第一方 **`nijinWVDC v0.4.0`** + **`LibRaw 0.23-HE*`**，原生支持 Bayer、富士 `6×6` X-Trans、Nikon `.NEV` 视频 RAW 容器（`#frame=K`）、`.jxs`、Nikon Z8/Z9 HE/HE\*、Sony A7R VI（`ILCE-7RM6`）66.8 MP 4 瓦片 ARW6 与 `.DXO` SuperRAW。

> **核心设计准则 —— 纯数学建模 · 严格确定性 · 无训练/外部先验 · 零生成式幻觉**
> - **纯数学建模**：100% 基于显式光学采样几何与泊松-高斯光子统计求解——零神经网络、零黑盒权重、零外部模型文件。
> - **严格确定性**：同一输入、参数与计算后端下输出**逐比特严格可复现**（CPU 并行归约与线程数和调度顺序无关，Vulkan 多次重复执行逐比特完全一致，16-bit TPDF 抖动采用无状态像素坐标 `SplitMix64` 哈希；跨 CPU SIMD / Metal / Vulkan 仅存在 IEEE-754 FMA/SFU 舍入级差异，中位一致性 **`130–135 dB`**）。
> - **无训练/外部先验**：零训练数据集、零学习图像分布、零外部字典；仅使用传感器第一性物理定律（$\text{Var}(I)=\sigma_0^2+gI$、CFA/OLPF 衍射几何）与局部解析信号正则项。
> - **零生成式幻觉**：每一处恢复的纹理均直接源于连拍帧捕获的真实光子；物理不可观测的亚像素相位或视差通过 `_field_phase` 与门控如实标记，绝不凭空合成细节。

<p align="center">
  <img src="assets/ui_macos_zh.png" width="49%" alt="macOS 原生工作台 (简体中文)" />
  <img src="assets/ui_macos.png" width="49%" alt="macOS 原生工作台 (English)" />
</p>

## `v3.0.0-preview3` 核心新特性

- **统一引擎选择（`--engine auto|hq|standard|fast-preview`）**：
  - **`HQ` 高画质引擎（Bayer `photo` 连拍默认，`N ≥ 3`，支持 `1×`/`1.5×`/`2×`）**：跨快门高精度多帧重建，在两组独立 21 场景静态光学真值集上相对单帧 RAW 取得 **`+5.07 至 +7.47 dB`** 中位画质增益；配合 `--mem-budget-gb 4` 低内存流式条带，45.4 MP 8 帧连拍峰值内存压至 **`8.54–8.95 GiB`**（相比全驻留下降 `63%–65%`），16 GiB 便携本流畅运行。
  - **独立富士 X-Trans `6×6` 管线**：在 `CPU`、`Metal` 与 `Vulkan` 上彻底解耦 `6×6` 预处理、相位/色度精修与专用计算核，彻底消除拜耳启发式干扰，完整支持富士 X-H2（40 MP）、X-H2S（26 MP）的 `1×`/`1.5×`/`2×` 重建。
  - **内置与独立 `bayer1x` 极速预览（`--engine fast-preview`）**：Apple M1 Max 上 45.4 MP 8 帧 NEF 仅需 **`0.64 s`**（DNG **`0.37 s`**，Windows/Linux CPU **`0.74 s`**），`2×` 仅 **`3.66 s`**、`1.5×` 仅 **`4.00 s`**，峰值内存 **`< 0.44 GiB`**；同时作为零外部依赖独立 CLI 与可嵌入 C++20 静态库提供于 [`bayer1x/`](bayer1x/README.md)。
- **光学 `1.5× (3:2)` 超分与原生像素数码增距（`--tele 1.5x|2x`）**：
  - 融合 20 抽头对称 Kaiser-Sinc `4:3` 抗混叠降采样（`1×` 奈奎斯特处仅 **`-0.053 dB`** 衰减，阻带深压 **`-50.0 / -68.4 dB`**），支持 `1.5×` RGB 与三通道 `1.5×` 线性 DNG 导出（`--rgb-scale 1.5x`、`--raw-scale 1.5x`）。
  - 原生像素数码增距（`--tele 1.5x|2x`、`--tele-center <nx,ny>`）：仅对裁切视野做 `1.5×`/`2×` 超分还原至传感器原生像素分辨率（`W1 × H1`），并写入标准 EXIF `DigitalZoomRatio`。
  - 零 RAW 解码跨厂商 EXIF 二维对焦点与景深探测（`--probe-af`），以及零模型体积自动构图（`--auto-frame off|af|auto`，macOS 调用系统 `Vision.framework`，跨平台自带零权重光学+AF 回退，并支持通过 `--auto-frame-plugin` 加载可选侧挂插件，可用 `--probe-autoframe` 预览）。
- **内置 `nijinWVDC v0.4.0`**：
  - Nikon HE/HE\* TicoRAW 逐比特无损解码提速 **`1.43–1.49×`**；数码增距 ROI 切片窗口跳过解码（`1.5×`/`2×` 增距减少 **`52.9% / 74.0%`** 解码像素）；完整支持 **Sony A7R VI（`ILCE-7RM6`，66.8 MP 12-bit 4 瓦片 ARW6）**；支持 EXIF 2.3 32-bit 超高感 `ISO > 65535`（`72000`/`80000`/`102400`）读写闭环。
- **焕新原生 macOS AppKit 与 Windows Win32 工作台**：
  - 新增引擎选择器（`自动 / 高画质 HQ / 标准 / 极速预览`）、`1.5×` 比例与数码增距/自动构图面板、不改写持久偏好的一键极速预览、实时交付文件清单预览及完整中英文 `.lng` 热切换。
- **画质与伪影全面加固**：
  - CPU / Metal / Vulkan 三端统一升级为 $C^2$ 双边三次 B 样条 `1×→2×` 色度上采样（内嵌 `51` 个 SPIR-V 计算内核）；$C^1$ 升余弦羽化 `256×256` 色度瓦片根除高感暗部接缝块噪；多线程并行 `N ≥ 5` `2×` 通带锁定（单阶段提速 **`~70×`** 且线程数无关）；新增自动化周期光栅伪影检测门禁（`make test-grating-qa`）。

## Suite 工作台分区

| 区域 / 工作区 | 常用操作与参数覆盖 |
|---|---|
| **左栏：队列、分簇调参与检视** | EXIF 节奏分簇、**`分簇调参...`**（解码路由、`.NEV` 帧段、最大间隔秒、中位锐度门限、最大位移、幸运选帧、簇上限）、逐帧 AF 锐度与锁定锚帧 |
| **1 显影与时空** | 统一引擎选择（`自动 / 高画质 / 标准 / 极速预览`）、`照片 / 星空 / 科学 / 归档` 预设、`1× / 1.5× / 2× / 双出` 与**数码增距/自动构图面板**（`--tele`、`--auto-frame`）、一键**极速预览**、开放 `.nlens` v1 镜头档、`姿态定格 / 去人空镜 / 虚拟慢门 / 频闪轨迹 / 焦点堆叠`、光子守恒通量锐化（`--m5b-mode`）与 `--mem-budget-gb` 流式条带预算 |
| **2 光学与散景** | 线性玻璃柔焦（`HDF / Black Mist / Ultra Contrast / 光晕` 与中性/暖玻璃）、连续光谱色差、散景整形（旋焦/去二线/拉伸/净洋葱圈）、2.5D 视差网页与正性 STF 物理重对焦 |
| **3 计量与科学场** | 亚像素轨迹、$4\times 4$ 布里渊 Schur 完备度（$\Phi_L$）与分半 `FRC` 评分卡（`[Metrics]`）、线性 RAW `8×` 光学体检雷达、`.lcp`/图卡/遥测导出、27 项物理场切换、`O1–O10` 科学观测与基带锁定 `org.nijin.paired_raw.v3` 训练切片工厂 |
| **右栏：门禁、`.nib` 侧挂与交付** | 实时超分适格性（`STRONG_2X / MARGINAL_2X / RECOMMEND_1X`）、实时交付文件清单预览、组级隔离 `.nib` 外部包挂载与导出、`SOF3` DNG / `1.5×` Linear DNG 及 **17 种流式 RGB 格式**（`TIFF Deflate/HQ/LZW/8/Raw`、`PSD/PSB`、`JPEG XL`、`JPEG 2000`、`PNG 16/8`、`JPEG 4:4:4`、`WebP`、`EXR`、`JPEG XS`） |

## 实拍画质展板与实测指标 (`v3.0.0-preview3`)

以下实拍裁切均直接取自相机 RAW 输出像素锁定对照（`1×` 裁切仅作最近邻整数放大，与 `1.5×`/`2×` 原生像素等尺比对，零额外后期锐化）。

### 1. 实拍 ROI 展板（6 组全实拍对照）

**展板 1 — 多尺度连拍超分实拍 ROI（`单帧 1×` / `HQ 1×` / `HQ 1.5×` / `HQ 2×`）**
<p align="center">
  <img src="assets/showcase/showcase_1_multiscale_hq_roi.jpg" width="100%" alt="多尺度连拍超分实拍 ROI：单帧 1x / HQ 1x / HQ 1.5x / HQ 2x" />
</p>

**展板 2 — 高感光子融合降噪与独立富士 X-Trans `6×6` 实拍 ROI（`ISO 2500 – ISO 51200`）**
<p align="center">
  <img src="assets/showcase/showcase_2_high_iso_and_xtrans_roi.jpg" width="100%" alt="高感降噪与独立 X-Trans 6x6 实拍 ROI（ISO 2500 – ISO 51200）" />
</p>

**展板 3 — 极速预览（Fast Preview）对照 HQ 引擎，及 Sony A7R VI（66.8 MP）4 瓦片 ARW6 无缝解包**
<p align="center">
  <img src="assets/showcase/showcase_3_fastpreview_and_arw6_roi.jpg" width="100%" alt="Fast Preview 极速预览对照 HQ 引擎，以及 Sony A7R VI (66.8 MP) 4 瓦片无缝解包" />
</p>

**展板 4 — 原生像素 `1.5×` 数码增距（`--tele 1.5x`）实拍 ROI 对照单帧数码裁切**
<p align="center">
  <img src="assets/showcase/showcase_4_tele_15x_roi.jpg" width="100%" alt="原生像素 1.5x 数码增距实拍 ROI 对照单帧数码裁切" />
</p>

**展板 5 — `1.5×` 与 `2×` 光学细节还原：极细印刷字与密排建筑幕墙**
<p align="center">
  <img src="assets/showcase/showcase_5_detail_recovery_15x_2x_roi.jpg" width="100%" alt="1.5x 与 2x 光学细节还原实拍 ROI：极细印刷字与密排建筑幕墙" />
</p>

**展板 6 — 独立 X-Trans `6×6`（富士 X-H2 / X-H2S）与精密微纹理 `1.5×` / `2×` 细节还原**
<p align="center">
  <img src="assets/showcase/showcase_6_micro_texture_and_xtrans_15x_2x_roi.jpg" width="100%" alt="X-Trans 6x6 与精密微纹理 1.5x / 2x 细节还原实拍 ROI" />
</p>

### 2. 定量画质基准

<p align="center">
  <img src="assets/showcase/chart_1_quality.png" width="100%" alt="画质定量基准：两组独立 21 场景光学真值多尺度 PSNR 增益与 1.5x 20-tap Kaiser-Sinc 抗混叠频响" />
</p>

### 3. 多平台速度、GPU 加速与峰值内存

<p align="center">
  <img src="assets/showcase/chart_2_performance.png" width="100%" alt="性能与内存基准：Apple M1 Max Metal、Windows 11 RTX 4080 SUPER Vulkan 对比 CPU，以及低内存流式峰值占用" />
</p>

### 4. 三平台实测验证与性能汇总

| 验证与基准类别 | 测试平台与真实样本 | 实测客观指标 |
|---|---|---|
| **多帧光学真值画质增益** | 两组独立 21 场景静态光学真值连拍集（共 `42` 组），对比单帧 RAW（`0 dB`） | `Fast Preview 1×`：**`+1.81 / +2.32 dB`**，`2×`：**`+1.85 / +1.08 dB`**，`1.5×`：**`+2.28 / +1.42 dB`**，**`HQ 1×`：`+5.07 / +7.47 dB`** |
| **物理基准、实拍套件与光栅 QA** | `162` 项物理真值集、`7` 组实机套件、`make test-grating-qa` 与 29 项跨厂商扫描 | **`162 / 162 PASS`**（`1×: 144/144`、`2×: 18/18`）；实机套件 **`7 / 7 PASS`**；光栅 QA 正例召回 **`14 / 14`（100%）**、误报 **`0%`**、跨 Nikon / Sony / Fuji / DxO 实拍管线 **`0`** 例光栅伪影 |
| **`1.5× (3:2)` 光学抗混叠频响** | 20 抽头对称 Kaiser-Sinc（`β = 6.0`，`f_c = 0.67` cy/`1×`-px） | `1×` 奈奎斯特（`0.50`）衰减仅 **`-0.053 dB`**；阻带 `0.85` 处 **`-49.99 dB`**、`0.92` 处 **`-68.40 dB`** |
| **macOS Apple M1 Max（`Metal` + `NEON`）** | Nikon Z8 `45.4 MP × 8` 帧 `.NEF` 连拍（`45.4 / 102 / 182 MP`） | `Fast Preview`：**`0.64 s`** `1×`（DNG `0.37 s`，`0.36–0.43 GiB` 内存）、**`3.66 s`** `2×`、**`4.00 s`** `1.5×`；`HQ 1×`：**`45.5 s`**（标准）/ **`75.4 s`**（密集）；`--mem-budget-gb 4` 流式峰值内存 **`8.54–8.95 GiB`**（下降 `63%–65%`） |
| **Windows 11（`5800X3D` + `RTX 4080 SUPER` `Vulkan`）** | 内嵌 `51` 个 SPIR-V 计算内核；Z8 `45.4 MP` `.NEF` 连拍（`3` 帧 / `5` 帧） | `Fast Preview 1×`：**`0.74 s`**（Windows 与 Linux 输出 100% SHA-256 逐比特一致）；`--tele 1.5x`：`45.0 s` CPU → **`12.4 s`** Vulkan（**`3.6×`**）；`--tele 2x`：`28.6 s` CPU → **`8.1 s`** Vulkan（**`3.5×`**）；`57 / 57` 次 Vulkan 重复执行 100% 逐比特确定性 |
| **跨平台一致性（`macOS` / `Windows` / `Linux`）** | macOS M1 Max（`Metal`/`CPU`）vs Windows 11（`Vulkan`/`CPU`）vs WSL2 Ubuntu Linux（`CPU`） | `win-vulkan` vs `mac-metal` 中位 **`130.2–133.1 dB`**；`win-cpu` vs `mac-cpu` 中位 **`132.8–134.7 dB`**；`linux-cpu` vs `mac-cpu` 中位 **`131.4–134.5 dB`** |
| **内置 `nijinWVDC v0.4.0`** | Nikon Z8 HE/HE\* `.NEF`、`.NEV` 14-bit、Sony A7R VI（`ILCE-7RM6` 66.8 MP 4 瓦片 ARW6）、EXIF `ISO > 65535` | TicoRAW 逐比特无损解码提速 **`1.43–1.49×`**；增距 ROI 切片窗口跳过 **`52.9% / 74.0%`** 解码像素；A7R VI 跨平台一致 **`135–140 dB`**；`ISO 72000–102400` 32-bit 精确往返 |
| **无损与视觉无损压缩体积** | Z8 `45.4 MP -> 182 MP` `2×` 母版（`17` 种流式 RGB 格式） | `SOF3` 16-bit 无损 DNG **`0.39×`**（`dng-hq` **`0.09×`**）；`Predictor=2` 16-bit 无损 TIFF **`0.39×`**（`tiff-hq` 相对未压缩 **`0.19×`** / 相对无损 **`0.48×`**） |

完整三平台验收记录见 [验收记录](docs/VALIDATION.md)，实现入口见 [Suite 实现说明](docs/IMPLEMENTATION.md)，完整设计分册见 [规格索引](docs/README.md)。

> **完整文档导航**：[**`ALGORITHM.md`（核心算法与物理场图技术文档）**](ALGORITHM.md) ｜ [**`CLI.md`（命令行全参数与收敛参考）**](CLI.md) ｜ [**`bayer1x/README.md`（独立极速预览引擎）**](bayer1x/README.md) ｜ [**`NOTICE.md`（第三方组件声明）**](NOTICE.md)

---

## 超分基础

- **零依赖跨平台 GPU + SIMD 加速（`--backend auto|gpu|metal|vulkan|cpu`）**
  - **macOS (`Metal`)**：原生调用 `Metal.framework` 统一内存零拷贝计算；
  - **Windows / Linux (`Vulkan`)**：内嵌 **51 个预编译 Vulkan 1.0 `SPIR-V`** 计算着色器（含独立 Bayer 与富士 X-Trans `6×6` 内核以及 $C^2$ 双边三次 B 样条 `1×→2×` 色度上采样），运行时动态加载显卡驱动自带 `vulkan-1.dll` / `libvulkan.so.1`（NVIDIA / AMD / Intel 通用，零外部 SDK）。桌面独显优先排序高于核显，APU 与 Xe2 以下核显默认走纯 CPU；
  - **CPU 后端（`ARM64 NEON` / `x86_64 AVX2`）**：运行时缓存拓扑与 AC/DC 电池供电感知（电池默认关超线程），跨端输出 16-bit 中位一致性超 **`130 dB`**。
- **默认采用最高效 16-bit 数学无损压缩（并支持高级有损压缩与完整 EXIF/GPS 继承）**
  - **`2×` / `1.5×` / `1×` 线性 DNG 1.4**：默认 **`DNG 16-bit 无损`**（`SOF3` 2D 同相位预测，`0.39×`），可选三通道线性 `dng-linear`（支持 `1×`/`1.5×`/`2×`）、高级有损 `dng-hq`（`0.09×`）、16-bit 半精度浮点 HDR `dng-fp16`（`0.29×`）与未压缩 `dng-raw`（`1.00×`）；
  - **`2×` / `1.5×` / `1×` 渲染 RGB（`sRGB` / 内嵌 ICC v2.4 `Adobe RGB`，共 17 种格式）**：默认 **`16-bit 无损 TIFF`**（`Predictor=2` 并行 `Deflate`，`0.39×`），可选视觉无损 **`tiff-hq`**（约无损 TIFF 体积的 `0.48×`）、`tiff-lzw`、`tiff-8`、`tiff-raw`、16-bit **`psd`**（自动升级 **`.psb`**）、16-bit **JPEG XL**（`jxl` / `jxl-lossless`）、16-bit 分块 **JPEG 2000**（`jp2` / `jp2-lossless`）、`png`、`png-8`、`jpg`（`4:4:4`）、`webp`（`VP8L`）、Multi-Part `exr` 与 14-bit **JPEG XS**（`jxs` / `jxs-lossless`，附 `--decode-jxs`）；
  - **EXIF 印记控制（`--no-tool-exif`）**：默认关闭；开启后导出 DNG / TIFF / PNG / JPEG XS 不写入 `Tag 11` 与任何工具名称，原样保留原机固件 `Tag 305` 及完整拍摄/GPS/ICC 信息。
- **四档场景预设（`Photo 照片` / `Sci 科学` / `Arc 归档` / `Astro 星空`）**
  - **`Photo`**：高画质多帧重建、光子守恒通量锐化、自适应影调、保色相高光滚降与平坦区边缘抛光；
  - **`Sci`**：严格辐射度线性真值输出（关闭 PSF 反卷积、自动曝光、高光滚降与边缘抛光），适合科研测量与深度学习监督训练；
  - **`Arc`**：中性温和降噪与长期数字底片母版留存；
  - **`Astro`**：专为**免赤道仪手持打星 / 手持星野**设计——跨通道拜耳邻域“防吞星”门控、恒星黑体与星云色彩保护、星点质心 6 项二阶多项式 + 天际线天地双域独立对齐、`ISO 64–102400` 盖镜头黑场自动跳过，以及无黑环星形 RL 与夜空黑位锁定 `asinh` 拉伸。
- **内联场景推荐与 AF 单帧检视**
  - 导入后即时显示场景诊断、相位覆盖、皇冠帧、EXIF 二维对焦点与推荐配置；CLI 同时提供交互式 `--wizard` 与零解码 `--probe-af` / `--probe-autoframe`。

---

## 核心算法六步管线概览

`nijinLBS` 完全基于**光学采样几何与光子泊松-高斯统计建模**（零生成式脑补），通过六阶段管线将手持连拍亚像素微位移解混叠至 `1×` / `1.5×` / `2×` 网格（完整数学推导详见 [**`ALGORITHM.md`**](ALGORITHM.md)）：

1. **Stage 0 — 五维场景诊断与抗热噪分簇**：毫秒级读取 EXIF 时序分簇与二维对焦点信息；在 `1/4` 尺度提取双绿次大值 `gq_2nd`，免疫高感热噪实现跨 `ISO 64–102400` 黑场过滤与星点计数，选举无首帧快门震动的皇冠最锐参考帧。
2. **Stage 1 — 免黑图 `G1/G2` 盲暗电平与跨通道“防吞星”门控**：利用同光谱响应双绿分块中位数盲消通道偏置；结合正交异色四邻域泄漏与六抽头 Lagrange 光学峰保护，精准区分单像素热噪与真实光学星点/微纹理。
3. **Stage 2 — 盲泊松-高斯噪声自标定**：分亮度分位拟合读出噪声 $\sigma_0^2$ 与散粒噪声增益 $g$，结合跨帧时域差分二次校准，免疫有损压缩 RAW 机内空间平滑干扰。
4. **Stage 3 — 金字塔亚像素配准、天地双域对齐与防镂空去鬼影**：由粗到精 ZNCC 抛物面亚像素光流（`Astro` 启用星点 6 项二阶多项式 + 天际线双域对齐）、传感器坐标 `C13` 硅片本底清除、双尺度去鬼影 + 形态学闭包及三门控刚体微块捞取。
5. **Stage 4 — 独立 Bayer `2×2` / X-Trans `6×6` 多帧融合与 `±4 EV` AEB GLS**：将 Bayer 高画质/标准管线与富士 X-Trans `6×6`（`HalfCellGreenKappa` 亚单元绿质心与独立 `6×6` 内核）完全解耦，以结构张量/曲率调制聚合亚像素绿色几何，经 $C^1$ 羽化 `256×256` 瓦片求解原生网格色度，并在 `±4 EV` AEB 序列中无缝切换原生方差 GLS 融合。
6. **Stage 5 & 6 — NLT-VST、`64×64` COLA FFT 四倍频程 SURE、$C^2$ 双边三次 B 样条色度、`1.5×` Kaiser-Sinc 降采样与无损编码**：通过 4 点 Gauss-Legendre NLT-VST 归一化异方差噪声，执行 `64×64` COLA 2D FFT 四倍频程 SURE、Morozov 门控 `M5-A` Schur GLS 与光子守恒通量锐化（`--m5b-mode`），三端统一以 $C^2$ 双边三次 B 样条完成 `1×→2×` 色度上采样，按需经融合 20 抽头 Kaiser-Sinc 生成 `1.5×` 输出，最终流式写出无损 `SOF3` DNG、`Predictor=2` 无损 TIFF 等 17 种格式。

---

## 16-bit 物理场图指南

勾选 GUI **「物理场图」**（或 CLI 加 `--out-field <prefix>` / `--emit-field`）后，默认**分离导出三张与主图逐像素对齐的 16-bit 单通道无损灰度 PNG**（`0 = 纯黑`，`65535 = 纯白`），也可通过 `--field-mode` 一键切换为 **合并 RGB** 或 **主 TIFF 命名附加通道 (`tiff-alpha`)**：

| 默认灰度场图文件 | 承载物理量 | 灰度含义（`0 黑 -> 65535 白`） | 典型工程与后期用途 |
| :--- | :--- | :--- | :--- |
| **`*_field_motion.png`**<br>*(星野为 **`*_field_sky.png`**)* | **防镂空运动掩膜场**<br>*(星野模式为**天空/地景蒙版**)* | 常规模式：越白代表局部移动物体，纯黑代表静态背景；<br>`Astro` 星野模式：越白代表星空天球域，纯黑代表地面山脊前景。 | 直接拖入 PS / Affinity 作为**调整图层黑白蒙版**，零手绘分区调色。 |
| **`*_field_phase.png`** | **`2×2` 亚像素超分置信度** | 越白代表手持微抖动踩满 `2×2` 四相位象限且有效帧数充足。 | 在 `Sci 科学` 模式训练超分/去噪模型时直接作为单通道 `uint16` 像素级 Loss 权重。 |
| **`*_field_focus.png`** | **二阶拉普拉斯光学对焦场** | 越白代表处于镜头合焦面且具真实高频结构；`0` 代表焦外散景或纯色区。 | 反相即得**纯焦外散景蒙版**，或直观检视镜头场曲与跑焦落点。 |

- **扩展物理场（27 项）**：支持 `--fields` 选出全部 27 项物理与观测场，默认按原生网格 `--field-scale native`（`0.5×`）流式导出（亦可选 `1x|2x`），覆盖 `--field-format auto|png|tiff|jxl|exr|webp|nib`、`--field-precision auto|u8|u16|f16|f32|log16|oct32` 与 `--field-compression lossless|vis-lossless`。详见 [**`ALGORITHM.md`**](ALGORITHM.md)、[**`CLI.md`**](CLI.md) 与 [**`docs/NLENS_SPEC_AND_LLM_PROMPT.md`**](docs/NLENS_SPEC_AND_LLM_PROMPT.md)。

---

## 快速上手

### 1. 开箱即用（Releases 预编译包）
前往 [**Releases**](https://github.com/A2Sumie/NijiN.LiteBurstSuite/releases) 下载对应平台安装包：

- **macOS (Apple Silicon `arm64` — `.dmg` 镜像安装包)**：
  1. 打开 `.dmg`，将 **`NijiN.LiteBurstSuite.app`** 拖入 **`Applications`（应用程序）**（内置 GUI 与 CLI，支持拖入 RAW 文件/目录）；
  2. **macOS 首次打开“解冻”（解除 Gatekeeper 隔离属性）**：由于应用采用本地 Ad-hoc 签名，若首次启动提示“无法验证开发者”，在「终端 (Terminal)」执行：
     ```bash
     xattr -rd com.apple.quarantine /Applications/NijiN.LiteBurstSuite.app
     ```
     *（或在 **「系统设置 → 隐私与安全性」** 底部点击 **「仍要打开 (Open Anyway)」**。）*
  3. 终端调用：`/Applications/NijiN.LiteBurstSuite.app/Contents/MacOS/nijinLBS --help`。
- **Windows (`x64`)**：解压 `.zip` 安装包，双击 **`nijinLBS_gui.exe`**，或终端调用 `nijinLBS.exe`。
- **Linux (`x64`)**：解压 `nijinLBS-v*-Linux-x64.tar.gz`，在终端直接运行 `./nijinLBS`（Vulkan 计算 + AVX2，`glibc 2.25+` 与静态 `libstdc++`）。
- **偏好自动记忆**：双端 GUI 自动记忆上次选择的引擎、格式、尺度、语言、EXIF 印记开关与微调参数，下次启动自动恢复。

### 2. 常用命令行示例
```bash
# 1) 默认高画质 HQ 连拍重建（1× / 1.5× / 2×，4 GiB 笔记本友好流式条带）
./nijinLBS --engine auto --mem-budget-gb 4 --rgb-scale 1x --out-rgb-1x out_1x.tif burst/*.NEF
./nijinLBS --engine auto --mem-budget-gb 4 --rgb-scale 1.5x --raw-scale 1.5x --out-rgb out_15x.tif --out-raw out_15x.dng burst/*.NEF
./nijinLBS --engine auto --mem-budget-gb 4 --out-raw out_2x.dng --out-rgb out_2x.tif burst/*.NEF

# 2) 亚秒级极速预览 Fast Preview（1× / 1.5× / 2×，峰值内存 < 0.44 GiB）
./nijinLBS --engine fast-preview --rgb-scale 1x --out-rgb-1x preview_1x.tif burst/*.NEF
./nijinLBS --engine fast-preview --rgb-scale 1.5x --out-rgb preview_15x.tif burst/*.NEF

# 3) 原生像素 1.5× 数码增距 + 零权重自动构图（写入 EXIF DigitalZoomRatio）
./nijinLBS --tele 1.5x --auto-frame auto --out-rgb tele_15x.tif burst/*.NEF
./nijinLBS --probe-af burst/DSC_0001.NEF              # 零 RAW 解码二维对焦点与景深 JSON
./nijinLBS --probe-autoframe burst/DSC_0001.NEF       # 零 RAW 解码预览 + AF + 自动构图 JSON

# 4) 独立富士 X-Trans 6×6 连拍 -> 三通道线性 DNG + 16-bit TIFF
./nijinLBS --raw-format dng-linear --rgb-scale 2x --out-raw fuji_2x.dng --out-rgb fuji_2x.tif fuji_burst/*.RAF

# 5) 免脚架手持打星 / 星野：五维向导 + 三张独立 16-bit 灰度物理场图 (_sky / _phase / _focus.png)
./nijinLBS --wizard --out-raw astro_2x.dng --out-rgb astro_2x.tif --out-field astro_field night_burst/*.NEF

# 6) 整卡扫描、多卡选片侧车聚合（.dop / .xmp）或 Nikon .NEV 视频 RAW
./nijinLBS --scan-dir /Volumes/CAMERA_CARD/DCIM --recursive --from-picks auto --emit-rgb --rgb-format tiff-hq --out-dir ./picks_out
./nijinLBS --decoder wvdc --nev-frames 0-7 --out-dir ./nev_out --emit-rgb clip.NEV

# 7) 独立超快 bayer1x 命令行工具（零外部依赖，详见 bayer1x/README.md）
make -C bayer1x && ./bayer1x/build/bayer-z8-direct --nef --scale 1.5x -j 8 -o fused_15x.tif burst/*.NEF
```

完整参数表与收敛曲线详见 [**`CLI.md`**](CLI.md)，完整数学模型与场图 PyTorch/PS 示例详见 [**`ALGORITHM.md`**](ALGORITHM.md)。

---

## 从源码构建

需要支持 **C++20** 的编译器（AppleClang 21+、GCC 15+ 或 MinGW-w64 GCC 16+）。

```bash
# 重新编译 51 个 Vulkan SPIR-V 计算着色器（仅修改 shaders/build_shaders.py 时需要，需 glslc）
python3 shaders/build_shaders.py

# 构建 macOS 原生 Metal CLI + Cocoa GUI（传入静态 LibRaw、SVT-JPEG-XS 与 nijinWVDC 目录）
make nijinLBS nijinLBS_gui LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft

# 运行自动化周期光栅伪影 QA 自检门禁
make test-grating-qa

# 打包 macOS 原生 NijiN.LiteBurstSuite.app 与 .dmg 安装镜像
make dmg LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft

# 交叉编译 Linux x64 静态 CLI 并打包（需 x86_64-unknown-linux-gnu-g++ 与 Linux 静态依赖库）
make nijinLBS_linux LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft
make linux-tar

# 交叉编译 Windows x64 静态 CLI + 现代 GDI+ Win32 GUI 并打包（需 mingw-w64）
make nijinLBS.exe nijinLBS_gui.exe LIBRAW_DIR=/path/to/libraw-heraw SVT_DIR=/path/to/svt-jpeg-xs WVDC_DIR=/path/to/nraw-bayer-draft
make windows-zip
```

开源许可：本项目自有源码采用 [**Apache License 2.0 (`Apache-2.0`)**](LICENSE) 授权（允许自由商用与修改，须保留原作者署名、`LICENSE`、`NOTICE.md` 及修改说明）；预编译二进制涉及的第三方组件声明见 [**`NOTICE.md`**](NOTICE.md)。

## 作者与支持

- **作者**：A2Sumie · B站 [`@共星`](https://space.bilibili.com/3546931909364051) · [`@格子A2Si_苏和郡`](https://space.bilibili.com/2127237409) · 推特 [`@kA2Sumie`](https://x.com/kA2Sumie) · 小红书 kA2Sumie
- **支持本项目**：可以关注 [`@227_Official`](https://space.bilibili.com/3546378326248411) 并 [Star 本项目](https://github.com/A2Sumie/NijiN.LiteBurstSuite) —— *您的一点心意就是最好的支持。*

## 特别鸣谢

该项目的编程由 **Google Gemini 4（Carbon/Orchestrator Carbon）** 主持进行。

**NijiN** 项目同样受益于：
- **Xiaomi MiMo-2.6-Pro**
- **MoonShot Kimi-3/Kimi-3.1-Pro**
- **OpenAI GPT-6 Astra/6.1 Sol**
- **Z.ai GLM-5.3-Flash**
- **DeepSeek V4 Pro-0813**
- **Sakana.ai Fugu/Fugu-Ultra 1.0**
