// heraw_fast_preview.hpp -- Unidirectional adapter from nijinLBS (--engine fast-preview)
// to the standalone bayer1x multi-frame 1x/1.5x/2x Bayer burst fusion engine.
// bayer1x/ stays 100% self-contained with zero reverse dependency on heraw-sr2x.
#pragma once

#include "bayer1x.hpp"
#include "heraw_fs_utf8.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace heraw_fast_preview {

inline bool is_bayer1x_supported_path(const std::string& path) {
    if (path.find("#frame=") != std::string::npos) return false;
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = path.substr(dot);
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return (ext == ".dng" || ext == ".nef");
}

inline bayer1x::Scale scale_mode_to_bayer1x(int rgb_scale_mode) noexcept {
    if (rgb_scale_mode == 1) return bayer1x::Scale::X1;
    if (rgb_scale_mode == 15) return bayer1x::Scale::X1_5;
    return bayer1x::Scale::X2;
}

inline bool run_bayer1x_fuse(
    const std::string& output_tiff,
    const std::vector<std::string>& input_paths,
    int rgb_scale_mode,
    int threads,
    bool quiet,
    bayer1x::Result& out_res,
    std::string& err_out
) {
    try {
        bayer1x::Options opts;
        opts.threads = std::clamp(threads, 1, 64);
        opts.force_nef = false;
        opts.quiet = quiet;
        opts.scale = scale_mode_to_bayer1x(rgb_scale_mode);
        out_res = bayer1x::fuse_burst(output_tiff, input_paths, opts);
        return true;
    } catch (const std::exception& e) {
        err_out = e.what();
        return false;
    } catch (...) {
        err_out = "unknown bayer1x error";
        return false;
    }
}

// Parse the classic little-endian uncompressed 16-bit 3-channel RGB TIFF emitted by bayer1x::fuse_burst.
inline bool read_bayer1x_linear_tiff_u16(
    const std::string& path,
    int& out_w,
    int& out_h,
    std::vector<uint16_t>& out_rgb,
    std::string& err_out
) {
#ifdef _WIN32
    FILE* f = _wfopen(heraw_fs::from_utf8(path).c_str(), L"rb");
#else
    FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) {
        err_out = "cannot open bayer1x temp TIFF";
        return false;
    }
    auto close_fail = [&](const char* msg) {
        std::fclose(f);
        err_out = msg;
        return false;
    };
    uint8_t hdr[8] = {};
    if (std::fread(hdr, 1, 8, f) != 8 || hdr[0] != 'I' || hdr[1] != 'I' || hdr[2] != 42 || hdr[3] != 0) {
        return close_fail("invalid classic LE TIFF header");
    }
    auto rd16 = [](const uint8_t* p) -> uint16_t {
        return static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
    };
    auto rd32 = [](const uint8_t* p) -> uint32_t {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    };
    const uint32_t ifd_off = rd32(hdr + 4);
#ifdef _WIN32
    if (_fseeki64(f, static_cast<int64_t>(ifd_off), SEEK_SET) != 0) {
#else
    if (fseeko(f, static_cast<off_t>(ifd_off), SEEK_SET) != 0) {
#endif
        return close_fail("TIFF IFD seek failed");
    }
    uint8_t cnt_buf[2] = {};
    if (std::fread(cnt_buf, 1, 2, f) != 2) return close_fail("short IFD count");
    const uint16_t n_ent = rd16(cnt_buf);
    if (n_ent == 0 || n_ent > 128) return close_fail("unexpected IFD entry count");
    std::vector<uint8_t> entries(size_t(n_ent) * 12u);
    if (std::fread(entries.data(), 1, entries.size(), f) != entries.size()) {
        return close_fail("short IFD entries");
    }
    uint32_t w = 0, h = 0, strip_off = 0, strip_bytes = 0, spp = 0, comp = 1;
    for (uint16_t i = 0; i < n_ent; ++i) {
        const uint8_t* e = entries.data() + size_t(i) * 12u;
        const uint16_t tag = rd16(e);
        const uint16_t typ = rd16(e + 2);
        const uint32_t cnt = rd32(e + 4);
        const uint32_t val = (typ == 3 && cnt == 1) ? uint32_t(rd16(e + 8)) : rd32(e + 8);
        if (tag == 256) w = val;
        else if (tag == 257) h = val;
        else if (tag == 259) comp = val;
        else if (tag == 273) strip_off = val;
        else if (tag == 277) spp = val;
        else if (tag == 279) strip_bytes = val;
    }
    if (w == 0 || h == 0 || spp != 3 || comp != 1 || strip_off == 0) {
        return close_fail("unexpected bayer1x TIFF layout");
    }
    const uint64_t expected_bytes = uint64_t(w) * uint64_t(h) * 3ULL * 2ULL;
    if (strip_bytes < expected_bytes || expected_bytes > (uint64_t(1) << 33)) {
        return close_fail("bayer1x TIFF strip size mismatch");
    }
#ifdef _WIN32
    if (_fseeki64(f, static_cast<int64_t>(strip_off), SEEK_SET) != 0) {
#else
    if (fseeko(f, static_cast<off_t>(strip_off), SEEK_SET) != 0) {
#endif
        return close_fail("bayer1x TIFF strip seek failed");
    }
    out_w = static_cast<int>(w);
    out_h = static_cast<int>(h);
    out_rgb.resize(static_cast<size_t>(uint64_t(w) * uint64_t(h) * 3ULL));
    if (std::fread(out_rgb.data(), 2, out_rgb.size(), f) != out_rgb.size()) {
        out_rgb.clear();
        return close_fail("short bayer1x TIFF pixel read");
    }
    std::fclose(f);
    return true;
}

} // namespace heraw_fast_preview
