#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace direct_io {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}

// One aggregate per invocation. Only the calling thread updates it, after workers have joined.
struct Counts {
    uint64_t maps=0, scans=0, headers=0, reads=0, bytes=0, calls=0, slices=0, repeat=0, hits=0;
    uint64_t rows=0, halo=0, patches=0, live=0, peak=0;
    double scan_ms=0, io_ms=0, entropy_ms=0, inverse_ms=0;
    void resize_carry(size_t old_bytes,size_t new_bytes) {
        live=live-old_bytes+new_bytes; peak=std::max(live,peak);
    }
    void emit() const {
        if(!calls)return;
        std::fprintf(stderr,
            "{\"direct_io\":1,\"file_maps\":%llu,\"index_scans\":%llu,\"precinct_headers\":%llu,"
            "\"window_reads\":%llu,\"window_bytes\":%llu,\"decode_calls\":%llu,"
            "\"entropy_slices\":%llu,\"repeat_frame_slices\":%llu,\"reused_slices\":%llu,"
            "\"inverse_rows\":%llu,\"reused_adc_rows\":%llu,\"patch_hits\":%llu,\"max_live_carry_bytes\":%llu,"
            "\"index_ms\":%.3f,\"pread_ms\":%.3f,\"entropy_ms\":%.3f,\"inverse_ms\":%.3f}\n",
            (unsigned long long)maps,(unsigned long long)scans,(unsigned long long)headers,
            (unsigned long long)reads,(unsigned long long)bytes,(unsigned long long)calls,
            (unsigned long long)slices,(unsigned long long)repeat,(unsigned long long)hits,
            (unsigned long long)rows,(unsigned long long)halo,(unsigned long long)patches,(unsigned long long)peak,
            scan_ms,io_ms,entropy_ms,inverse_ms);
    }
};
inline thread_local Counts stats;
inline void decoded(std::vector<uint8_t>& seen,int slice) {
    ++stats.slices; stats.repeat+=seen[slice]!=0; seen[slice]=1;
}
} // namespace direct_io
