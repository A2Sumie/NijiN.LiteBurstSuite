# bayer1x — Ultra-Fast 1× Bayer Burst Fusion (`bayer1x-fast` / `z8-stack`)

Standalone, low-RSS 1× camera-linear Bayer burst fusion targeting both low-resource ARM64 hardware (dual Cortex-A53, 256 MiB RAM) and multi-core workstations (Apple Silicon / x86-64).

## Architecture

- **Input**: Equal-exposure uncompressed Bayer DNGs (`bayer1x-fast`) or Nikon HE/HE* TicoRAW NEFs directly without intermediate DNGs (`bayer-z8-direct` / `z8-stack`).
- **Output**: Anchor-grid camera-linear RGB16 TIFF (`0..65535`, preserving `Orientation`; WB/CCM/gamma left to downstream).
- **Pipeline**:
  1. Sparse 12-patch (`80×80`) half-res luma registration (truncated SAD + 5-iter IRLS snapped to 1/16 px).
  2. Native-row stripe-streamed bilinear same-CFA-phase warp with cell-shared 4-phase noise-normalized reliability gating and 16-bit integer weight accumulation (`CalibrationBank`, `Accumulator`).
  3. Directional green + diagonal colour-difference demosaic (`rgb.cpp`, with ARM64 NEON fast path in `colour.hpp`).
  4. Persistent per-frame TicoRAW slice indexing with 48 MiB shared boundary/ADC carry budget (`indexed_pull.hpp`, `src/wvdc/`).

## Build Targets

```sh
make              # Native host build (build/{bayer1x-fast,bayer-z8-direct,z8-unpack,z8-stack,z8-stack-staged})
make a53          # Static Linux/AArch64 Cortex-A53 cross-build (build/a53/*)
make sanitize     # Host ASan + UBSan build (build/san/*)
```

## Usage

```sh
# Direct Nikon HE/HE* NEF burst -> camera-linear RGB16 TIFF
./build/z8-stack /path/to/fused.tif /path/to/burst/*.NEF

# Pre-decoded uncompressed Bayer DNG burst
./build/bayer1x-fast -j 2 -o /path/to/fused.tif /path/to/burst/*.dng

# Low-RSS staged NEF path (unpack to scratch dir, then fuse)
Z8_WORKDIR=/tmp ./build/z8-stack-staged /path/to/fused.tif /path/to/burst/*.NEF
```
