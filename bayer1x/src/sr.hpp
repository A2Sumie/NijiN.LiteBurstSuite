#pragma once
#include "bayer1x.hpp"
#include "edge.hpp"
#include <vector>

namespace edge {
// Execute standalone multi-frame 1.5x or 2x super-resolution burst pipeline.
// Never called for Scale::X1 (which stays 100% bit-identical on the original 1x path).
bayer1x::Result run_sr_pipeline(const char *dst, const std::vector<const char *> &paths,
                                int threads, bool force_nef, bool quiet, bayer1x::Scale scale);
}  // namespace edge
