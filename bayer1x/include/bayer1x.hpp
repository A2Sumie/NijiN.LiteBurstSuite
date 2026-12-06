#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace bayer1x {

struct Options {
    int threads = 1;         // CPU worker threads (1..64). 1..2 keeps A53x2 low-RAM path.
    bool force_nef = false;  // Force Nikon HE/HE* NEF parser regardless of file extension (requires BAYER1X_WITH_NEF).
    bool quiet = false;      // Suppress JSONL diagnostics on stderr.
};

struct FrameShift {
    float dx = 0.f;
    float dy = 0.f;
    double mean_weight = 0.0;
};

struct Result {
    int frames = 0;
    int width = 0;
    int height = 0;
    int orientation = 1;
    int bands = 0;
    int threads = 1;
    uint64_t read_bytes = 0;
    uint64_t write_bytes = 0;
    double read_ms = 0.0;
    double write_ms = 0.0;
    double compute_ms = 0.0;
    double registration_ms = 0.0;
    double fusion_ms = 0.0;
    double demosaic_ms = 0.0;
    double wall_ms = 0.0;
    long peak_rss_kib = 0;
    std::vector<FrameShift> shifts;  // Index 0 is anchor (0, 0, 0); 1..N-1 are donors.
};

// Fuse same-exposure Bayer DNGs (or Nikon HE/HE* NEFs when built with BAYER1X_WITH_NEF)
// at native 1x resolution into an uncompressed uint16 camera-linear RGB TIFF at `output_tiff`.
// First input is the geometric/photometric anchor. Throws std::runtime_error on invalid input/IO error.
Result fuse_burst(const std::string &output_tiff,
                  const std::vector<std::string> &input_paths,
                  const Options &opts = {});

}  // namespace bayer1x
