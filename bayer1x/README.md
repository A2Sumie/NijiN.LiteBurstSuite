# bayer1x — Standalone Ultra-Fast 1× Bayer Burst Fusion Engine

Self-contained, zero-external-dependency C++20 1× camera-linear Bayer burst fusion engine targeting both low-resource embedded ARM64 hardware (dual Cortex-A53, 256 MiB RAM) and multi-core workstations (Apple Silicon ARM64 & x86-64 AVX2).

## Capabilities

- **Inputs**: Equal-exposure uncompressed Bayer DNGs (`bayer1x-fast`, `libbayer1x.a`) or Nikon HE/HE* TicoRAW NEFs decoded directly without intermediate DNGs (`bayer-z8-direct`, `z8-stack`, `libbayer1x-nef.a`). Mixed-exposure bursts are explicitly rejected.
- **Output**: Anchor-grid uncompressed camera-linear RGB16 TIFF (`0..65535`, preserving `Orientation`; WB/CCM/gamma left to downstream).
- **Pipeline**:
  1. Sparse 12-patch (`80×80`) half-res luma registration (truncated SAD + 5-iter IRLS snapped to 1/16 px; cross-frame batched on NEF at `-j >= 4`).
  2. Native-row stripe-streamed bilinear same-CFA-phase warp with cell-shared 4-phase noise-normalized reliability gating (`CalibrationBank`, `Accumulator`, register-resident NEON `neon.hpp`).
  3. L2-slab-fused `Accumulator::finish_cells()` + directional green / diagonal colour-difference demosaic (`rgb.cpp`, NEON `colour.hpp` with `FloorLut`, `vext` shift reuse, and single-division algebraic `mix4`).
  4. Persistent per-frame TicoRAW slice indexing with 48 MiB shared boundary/ADC carry budget (`indexed_pull.hpp`, `src/wvdc/`), register-resident 64-bit `FastMsbReader`, cross-frame `(frame, slice)` work-stealing batch decode at `-j >= 4` (keeping single-frame low-RSS streaming at `-j <= 2`), and runtime-dispatched x86-64 AVX2 / ARM64 NEON vertical IDWT+RCT+NLT.

## Build Targets

```sh
make              # Native host CLI binaries (build/{bayer1x-fast,bayer-z8-direct,z8-unpack,z8-stack,z8-stack-staged})
make lib          # Static embeddable C++ libraries (build/libbayer1x.a, build/libbayer1x-nef.a)
make a53          # Static Linux/AArch64 Cortex-A53 cross-build (build/a53/*, aarch64-linux-gnu-g++)
make sanitize     # Host ASan + UBSan build (build/san/*)
```

### Precision Modes

- **Default (`STRICT_EXACT=0`, Tier B effectively lossless)**: Algebraic 1-division `mix4` + `-ffp-contract=fast` (`PSNR >= 143 dB` vs frozen `bayer1x-v1` on 45 MP Z8 8/16-fr, `<= 1` internal `Q=30000` code delta on `<0.0004%` of pixels, `0.0000 dB` median blind/confirm delta, 100% thread-count-invariant across `-j 1..64`, bit-exact parity between host ARM64 and static Cortex-A53).
- **Strict Bit-Exact (`make STRICT_EXACT=1`)**: Tier A strictly 0-bit-diff against frozen R5 / `bayer1x-v1` (`-ffp-contract=off -DBAYER1X_STRICT_EXACT`).

## CLI Usage

```sh
# Direct Nikon HE/HE* NEF burst -> camera-linear RGB16 TIFF
./build/bayer-z8-direct --nef -j 8 -o /path/to/fused.tif /path/to/burst/*.NEF

# Convenience wrapper (auto-uses bayer-z8-direct; defaults to -j 2 or Z8_THREADS)
Z8_THREADS=8 ./build/z8-stack /path/to/fused.tif /path/to/burst/*.NEF

# Pre-decoded uncompressed Bayer DNG burst
./build/bayer1x-fast -j 8 -o /path/to/fused.tif /path/to/burst/*.dng

# Low-RSS staged NEF path (unpack to scratch dir, then fuse)
Z8_WORKDIR=/tmp ./build/z8-stack-staged /path/to/fused.tif /path/to/burst/*.NEF
```

## Embeddable C++ API

Include [`include/bayer1x.hpp`](include/bayer1x.hpp) and link `build/libbayer1x.a` (DNG-only) or `build/libbayer1x-nef.a` (DNG + Nikon HE/HE* NEF):

```cpp
#include "bayer1x.hpp"

bayer1x::Options opts;
opts.threads = 8;
opts.force_nef = true;  // optional; .NEF/.nef auto-detected when linked with libbayer1x-nef.a
opts.quiet = true;
bayer1x::Result r = bayer1x::fuse_burst("fused.tif", {"F0.NEF", "F1.NEF", "F2.NEF", "F3.NEF"}, opts);
```

Compile example:
```sh
c++ -O3 -std=c++20 -pthread -Iinclude app.cpp build/libbayer1x-nef.a -o app
```
