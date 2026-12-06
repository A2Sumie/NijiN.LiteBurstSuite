// heraw_exif_io.hpp -- Non-destructive EXIF/GPS preservation, sRGB / Adobe RGB (1998) ICC,
// DNG 1.4 Lossless (SOF3) & Visually-Lossless (14->16b LUT SOF3 / FP16 Deflate), PNG16, JXS14, TIFF16.
// Pure 7-bit ASCII C++20 header.
#pragma once

#include "heraw_version.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#include "heraw_cpu_cache.hpp"
#include "heraw_focus_meta.hpp"
#include "heraw_wvdc_router.hpp"

#include <zlib.h>
#include "../svt-jpeg-xs/Source/API/SvtJpegxs.h"
#include "../svt-jpeg-xs/Source/API/SvtJpegxsEnc.h"
#include "../svt-jpeg-xs/Source/API/SvtJpegxsDec.h"

namespace heraw_io {

enum class ColorSpaceMode {
    SRGB,      // Default: IEC 61966-2-1 sRGB
    ADOBE_RGB  // ISO 12640-2 Adobe RGB (1998) with embedded ICC v2.4 profile
};

enum class RgbFormat {
    TIFF_DEFLATE, // Default: 16-bit Lossless Compressed TIFF (Deflate + Predictor=2 + ICC + Exif/GPS)
    TIFF_LZW,     // 16-bit Lossless LZW TIFF (Compression=5 + Predictor=2 + ICC + Exif/GPS)
    TIFF_HQ,      // 16-bit Visually-Lossless TIFF (Noise-calibrated dyadic + error-tube + Predictor=2 + Deflate)
    TIFF_8,       // 8-bit Lossless Deflate TIFF (Endpoint-safe TPDF dither + Predictor=2 + ICC + Exif/GPS)
    TIFF_RAW,     // 16-bit Uncompressed TIFF (+ ICC + Exif/GPS)
    PSD,          // 16-bit Streaming Adobe PSD / auto-PSB (>30k px or >1.9 GB) + ICC + Exif
    PNG16,        // 16-bit Lossless PNG + sRGB/iCCP + eXIf
    PNG8,         // 8-bit Lossless PNG (Endpoint-safe TPDF dither) + sRGB/iCCP + eXIf
    JPG_444,      // 8-bit Chroma-4:4:4 Q95 JPEG (Endpoint-safe TPDF dither) + ICC APP2 + Exif APP1
    JXL_VIS,      // 16-bit JPEG XL Visually-Lossless (VarDCT d=0.5 + ICC + uncompressed Exif box)
    JXL_LOSSLESS, // 16-bit JPEG XL Mathematically-Lossless (Modular d=0 + ICC + uncompressed Exif box)
    JP2_VIS,      // 16-bit Tiled (1024x1024) JPEG 2000 9/7 Visually-Lossless (.jp2 + colr + UUID Exif)
    JP2_LOSSLESS, // 16-bit Tiled (1024x1024) JPEG 2000 5/3 Mathematically-Lossless (.jp2 + colr + UUID Exif)
    WEBP,         // Lossless VP8L WebP + RIFF ICCP + EXIF chunks
    JXS_VIS,      // 14-bit JPEG XS Visually Lossless (ISO/IEC 21122-3 .jxs + colr + Exif)
    JXS_LOSSLESS, // 14-bit JPEG XS Mathematically Lossless (.jxs + colr + Exif)
    EXR           // Multi-Part Tiled OpenEXR 2.0 (camera-linear signed HALF/FLOAT + ZIP)
};

enum class RawDngMode {
    DNG_LOSSLESS, // Default: DNG 1.4 Compression=7 Tiled 16-bit Lossless JPEG (SOF3) 2x2 RGGB
    DNG_LINEAR,   // 3-channel camera-linear RGB (Photometric=34892), 16-bit lossless JPEG SOF3
    DNG_HQ,       // Visually-Lossless DNG 1.4: 14-bit Perceptual LUT (Tag 50712 -> 16-bit) + SOF3
    DNG_FP16,     // HDR Visually-Lossless DNG 1.4: 16-bit IEEE Half-Float + Predictor=34894 + Deflate
    DNG_RAW       // Uncompressed 16-bit DNG 1.4 (Compression=1)
};

enum class FieldExportMode {
    SPLIT_GRAY,   // Default standalone: separate 16-bit Grayscale PNGs
    TIFF_ALPHA,   // Legacy API name: named auxiliary fields, ExtraSamples=0 (not opacity)
    PACKED_RGB,   // Single 16-bit 3-channel RGB PNG (R=Motion/Sky, G=PhaseSR, B=Focus)
    ONLY_MOTION,  // Single 16-bit Grayscale PNG (Motion matte or Astro Sky/Horizon mask)
    ONLY_PHASE,   // Single 16-bit Grayscale PNG (2x2 Subpixel Phase SR confidence)
    ONLY_FOCUS    // Single 16-bit Grayscale PNG (2nd-order Laplacian Optical Focus field)
};

struct NamedAlphaPlane {
    std::string name;
    const uint16_t* data = nullptr;
    // Optional lazy field sampling; parallel strips require a read-only callback.
    // data takes precedence. Coordinates are in the exported image orientation.
    std::function<uint16_t(int y, int x)> sample = {};
};

struct RawTagItem {
    uint16_t tag = 0;
    uint16_t type = 0;
    uint32_t count = 0;
    std::vector<uint8_t> data; // normalized to little-endian ('II')
};

struct ExifBundle {
    std::vector<RawTagItem> ifd0_keep;
    std::vector<RawTagItem> exif_keep;
    std::vector<RawTagItem> gps_keep;
    std::string orig_software;
    std::string make;
    std::string model;
    int subsec_ms = 0;
    float iso = 0.0f;
    double fp_x_res = 0.0;
    double fp_y_res = 0.0;
    int fp_res_unit = 0;
    float focal_35mm = 0.0f;
    int orientation = 0;
    uint32_t raw_w = 0;
    uint32_t raw_h = 0;
    uint32_t exif_image_w = 0;
    uint32_t exif_image_h = 0;
    std::string body_serial;
    heraw_focus::FocusTelemetry focus_meta;
};

static inline uint32_t resolve_exif_iso_u32(
    uint32_t iso_34855,
    uint32_t sens_34864,
    uint32_t sos_34865,
    uint32_t rei_34866,
    uint32_t iso_34867
) noexcept {
    if (iso_34855 > 0u && iso_34855 < 65535u) {
        return iso_34855;
    }
    switch (sens_34864) {
        case 1u:
            if (sos_34865 > 0u) return sos_34865;
            break;
        case 2u:
            if (rei_34866 > 0u) return rei_34866;
            break;
        case 3u:
            if (iso_34867 > 0u) return iso_34867;
            break;
        case 4u:
            if (rei_34866 > 0u) return rei_34866;
            if (sos_34865 > 0u) return sos_34865;
            break;
        case 5u:
            if (iso_34867 > 0u) return iso_34867;
            if (sos_34865 > 0u) return sos_34865;
            break;
        case 6u:
            if (rei_34866 > 0u) return rei_34866;
            if (iso_34867 > 0u) return iso_34867;
            break;
        case 7u:
            if (rei_34866 > 0u) return rei_34866;
            if (iso_34867 > 0u) return iso_34867;
            if (sos_34865 > 0u) return sos_34865;
            break;
        default:
            break;
    }
    if (rei_34866 > 0u) return rei_34866;
    if (iso_34867 > 0u) return iso_34867;
    if (sos_34865 > 0u) return sos_34865;
    return iso_34855;
}

struct MakerNoteLocation {
    uint64_t tiff_base = 0;
    uint64_t tiff_end = 0;
    bool tiff_be = false;
    uint64_t mn_file_off = 0;
    uint32_t mn_size = 0;
    bool has_mn = false;
    uint64_t cmt3_base = 0;
    uint64_t cmt3_end = 0;
    bool has_cmt3 = false;
};

static inline uint32_t tiff_type_unit_bytes(uint16_t t) {
    switch (t) {
        case 1: case 2: case 6: case 7: return 1;
        case 3: case 8: return 2;
        case 4: case 9: case 11: return 4;
        case 5: case 10: case 12: return 8;
        default: return 0;
    }
}

static inline uint16_t rd_u16(const uint8_t* p, bool be) {
    return be ? (uint16_t)((uint16_t(p[0]) << 8) | p[1])
              : (uint16_t)((uint16_t(p[1]) << 8) | p[0]);
}

static inline uint32_t rd_u32(const uint8_t* p, bool be) {
    return be ? ((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3])
              : ((uint32_t(p[3]) << 24) | (uint32_t(p[2]) << 16) | (uint32_t(p[1]) << 8) | p[0]);
}

static inline void wr_le16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void wr_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void wr_be16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)((v >> 8) & 0xFFu);
    p[1] = (uint8_t)(v & 0xFFu);
}

static inline void wr_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

// Compile-time standard ICC v2.4 Matrix-TRC profile for Adobe RGB (1998) (D50 PCS Bradford-adapted)
consteval std::array<uint8_t, 480> make_adobergb_icc_profile() noexcept {
    std::array<uint8_t, 480> icc{};
    size_t pos = 0;
    auto set_be16 = [](uint8_t* p, uint16_t v) {
        p[0] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        p[1] = static_cast<uint8_t>(v & 0xFFu);
    };
    auto set_be32 = [](uint8_t* p, uint32_t v) {
        p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        p[3] = static_cast<uint8_t>(v & 0xFFu);
    };
    auto set_tag4 = [&](size_t off, const char s[4]) {
        for (size_t i = 0; i < 4; ++i) icc[off + i] = static_cast<uint8_t>(s[i]);
    };
    auto push_be16 = [&](uint16_t v) { set_be16(icc.data() + pos, v); pos += 2; };
    auto push_be32 = [&](uint32_t v) { set_be32(icc.data() + pos, v); pos += 4; };
    auto push_tag4 = [&](const char s[4]) { set_tag4(pos, s); pos += 4; };
    auto pad4 = [&]() { while (pos & 3u) icc[pos++] = 0; };

    constexpr uint32_t n_tags = 9;
    set_be32(icc.data() + 8, 0x02400000u);
    set_tag4(12, "mntr");
    set_tag4(16, "RGB ");
    set_tag4(20, "XYZ ");
    set_be16(icc.data() + 24, 2026);
    set_be16(icc.data() + 26, 1);
    set_be16(icc.data() + 28, 1);
    set_tag4(36, "acsp");
    set_be32(icc.data() + 68, 0x0000F6D6u);
    set_be32(icc.data() + 72, 0x00010000u);
    set_be32(icc.data() + 76, 0x0000D32Du);
    set_be32(icc.data() + 128, n_tags);
    pos = 128u + 4u + n_tags * 12u; // 240 bytes header + directory

    int t_idx = 0;
    auto add_entry = [&](const char sig[4], uint32_t off, uint32_t sz) {
        const size_t e = 132u + static_cast<size_t>(t_idx++) * 12u;
        set_tag4(e, sig);
        set_be32(icc.data() + e + 4u, off);
        set_be32(icc.data() + e + 8u, sz);
    };

    // 'desc' tag (120 bytes aligned)
    const uint32_t off_desc = static_cast<uint32_t>(pos);
    constexpr char desc_str[] = "Adobe RGB (1998)";
    push_tag4("desc");
    push_be32(0);
    push_be32(static_cast<uint32_t>(sizeof(desc_str)));
    for (char c : desc_str) icc[pos++] = static_cast<uint8_t>(c);
    pos += 89;
    pad4();
    const uint32_t sz_desc = static_cast<uint32_t>(pos) - off_desc;

    // 'cprt' tag (24 bytes aligned)
    const uint32_t off_cprt = static_cast<uint32_t>(pos);
    constexpr char cprt_str[] = "Public Domain";
    push_tag4("text");
    push_be32(0);
    for (char c : cprt_str) icc[pos++] = static_cast<uint8_t>(c);
    pad4();
    const uint32_t sz_cprt = static_cast<uint32_t>(pos) - off_cprt;

    auto push_xyz = [&](int32_t x, int32_t y, int32_t z) -> uint32_t {
        pad4();
        const uint32_t off = static_cast<uint32_t>(pos);
        push_tag4("XYZ ");
        push_be32(0);
        push_be32(static_cast<uint32_t>(x));
        push_be32(static_cast<uint32_t>(y));
        push_be32(static_cast<uint32_t>(z));
        return off;
    };
    const uint32_t off_wtpt = push_xyz(0x0000F6D6, 0x00010000, 0x0000D32D);
    const uint32_t off_rxyz = push_xyz(0x00009C18, 0x00004FA5, 0x000004FC);
    const uint32_t off_gxyz = push_xyz(0x0000348D, 0x0000A02C, 0x00000F95);
    const uint32_t off_bxyz = push_xyz(0x00002631, 0x0000102F, 0x0000BE9C);

    pad4();
    const uint32_t off_trc = static_cast<uint32_t>(pos);
    push_tag4("curv");
    push_be32(0);
    push_be32(1);
    push_be16(0x0233);
    pad4();

    add_entry("desc", off_desc, sz_desc);
    add_entry("cprt", off_cprt, sz_cprt);
    add_entry("wtpt", off_wtpt, 20u);
    add_entry("rXYZ", off_rxyz, 20u);
    add_entry("gXYZ", off_gxyz, 20u);
    add_entry("bXYZ", off_bxyz, 20u);
    add_entry("rTRC", off_trc,  14u);
    add_entry("gTRC", off_trc,  14u);
    add_entry("bTRC", off_trc,  14u);

    set_be32(icc.data(), static_cast<uint32_t>(pos));
    return icc;
}

inline constexpr std::array<uint8_t, 480> kAdobeRgbIccProfile = make_adobergb_icc_profile();

static inline void normalize_tag_to_le(uint16_t typ, uint32_t cnt, uint8_t* buf, bool src_be) {
    if (!src_be) return;
    if (typ == 3 || typ == 8) {
        for (uint32_t i = 0; i < cnt; ++i) std::swap(buf[2 * i], buf[2 * i + 1]);
    } else if (typ == 4 || typ == 9 || typ == 11) {
        for (uint32_t i = 0; i < cnt; ++i) {
            std::swap(buf[4 * i + 0], buf[4 * i + 3]);
            std::swap(buf[4 * i + 1], buf[4 * i + 2]);
        }
    } else if (typ == 5 || typ == 10) {
        for (uint32_t i = 0; i < cnt * 2; ++i) {
            std::swap(buf[4 * i + 0], buf[4 * i + 3]);
            std::swap(buf[4 * i + 1], buf[4 * i + 2]);
        }
    } else if (typ == 12) {
        for (uint32_t i = 0; i < cnt; ++i) {
            for (int k = 0; k < 4; ++k) std::swap(buf[8 * i + k], buf[8 * i + 7 - k]);
        }
    }
}

static FILE* fopen_utf8_rb_io(const std::string& path) {
#ifdef _WIN32
    int n = MultiByteToWideChar(CP_UTF8, 0, path.data(), (int)path.size(), nullptr, 0);
    if (n <= 0) return nullptr;
    std::wstring wp(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.data(), (int)path.size(), &wp[0], n);
    return _wfopen(wp.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

static bool seek_file_io(FILE* fp, uint64_t offset) {
    if (offset > INT64_MAX) return false;
#ifdef _WIN32
    return _fseeki64(fp, (int64_t)offset, SEEK_SET) == 0;
#else
    return fseeko(fp, (off_t)offset, SEEK_SET) == 0;
#endif
}

static bool read_at_io(FILE* fp, uint64_t end, uint64_t offset, void* data, size_t size) {
    return offset <= end && size <= end - offset && seek_file_io(fp, offset) &&
           std::fread(data, 1, size, fp) == size;
}

static bool read_ifd_table(
    FILE* fp, uint64_t file_len, uint32_t ifd_off, bool be,
    std::vector<RawTagItem>& out_items, uint32_t& out_exif_off, uint32_t& out_gps_off,
    uint64_t base_offset = 0, MakerNoteLocation* out_mn = nullptr
) {
    out_exif_off = 0;
    out_gps_off = 0;
    if (base_offset > file_len || ifd_off < 8 ||
        uint64_t(ifd_off) + 2 > file_len - base_offset) return false;
    const uint64_t dir_start = base_offset + ifd_off;
    uint8_t nbuf[2];
    if (!read_at_io(fp, file_len, dir_start, nbuf, 2)) return false;
    uint16_t n_ent = rd_u16(nbuf, be);
    if (n_ent > 512 || 6 + uint64_t(n_ent) * 12 > file_len - dir_start) return false;

    std::vector<uint8_t> raw_dir((size_t)n_ent * 12);
    if (std::fread(raw_dir.data(), 1, raw_dir.size(), fp) != raw_dir.size()) return false;

    for (uint16_t i = 0; i < n_ent; ++i) {
        const uint8_t* e = raw_dir.data() + (size_t)i * 12;
        uint16_t tag = rd_u16(e + 0, be);
        uint16_t typ = rd_u16(e + 2, be);
        uint32_t cnt = rd_u32(e + 4, be);
        if (tag == 34665 && (typ == 4 || typ == 13) && cnt == 1) {
            out_exif_off = rd_u32(e + 8, be);
            continue;
        }
        if (tag == 34853 && (typ == 4 || typ == 13) && cnt == 1) {
            out_gps_off = rd_u32(e + 8, be);
            continue;
        }
        if (tag == 37500) {
            uint32_t mn_unit = tiff_type_unit_bytes(typ);
            uint64_t mn_len = (uint64_t)mn_unit * (uint64_t)cnt;
            if (out_mn && mn_len > 4u) {
                uint32_t val_off = rd_u32(e + 8, be);
                if ((uint64_t)val_off < file_len - base_offset) {
                    out_mn->tiff_base = base_offset;
                    out_mn->tiff_end = file_len;
                    out_mn->tiff_be = be;
                    out_mn->mn_file_off = base_offset + val_off;
                    out_mn->mn_size = (uint32_t)std::min<uint64_t>(mn_len, 0xFFFFFFFFULL);
                    out_mn->has_mn = true;
                }
            }
            continue;
        }
        uint32_t unit = tiff_type_unit_bytes(typ);
        if (unit == 0 || cnt > 65536u) continue;
        uint64_t byte_len = (uint64_t)unit * (uint64_t)cnt;
        if (byte_len == 0 || byte_len > 262144ULL) continue;

        RawTagItem item;
        item.tag = tag;
        item.type = typ;
        item.count = cnt;
        item.data.resize((size_t)byte_len);
        if (byte_len <= 4) {
            std::memcpy(item.data.data(), e + 8, (size_t)byte_len);
        } else {
            uint32_t val_off = rd_u32(e + 8, be);
            if (uint64_t(val_off) + byte_len > file_len - base_offset) continue;
            if (!read_at_io(fp, file_len, base_offset + val_off, item.data.data(), (size_t)byte_len)) continue;
        }
        normalize_tag_to_le(typ, cnt, item.data.data(), be);
        out_items.push_back(std::move(item));
    }
    return true;
}

// end is the containing APP1/box boundary, so relative TIFF pointers stay local.
// root_kind selects IFD0, ExifIFD or GPSIFD for CR3 CMT1/CMT2/CMT4 respectively.
static bool read_tiff_metadata_io(
    FILE* fp, uint64_t base, uint64_t end,
    std::vector<RawTagItem>& ifd0, std::vector<RawTagItem>& exif,
    std::vector<RawTagItem>& gps, int root_kind = 0,
    MakerNoteLocation* out_mn = nullptr
) {
    uint8_t hdr[8];
    if (!read_at_io(fp, end, base, hdr, sizeof(hdr))) return false;
    const bool be = hdr[0] == 'M' && hdr[1] == 'M';
    if (!be && !(hdr[0] == 'I' && hdr[1] == 'I')) return false;
    if (rd_u16(hdr + 2, be) != 42) return false;
    uint32_t exif_off = 0, gps_off = 0, unused1 = 0, unused2 = 0;
    auto& root = root_kind == 1 ? exif : root_kind == 2 ? gps : ifd0;
    if (!read_ifd_table(fp, end, rd_u32(hdr + 4, be), be, root, exif_off, gps_off, base,
                        root_kind == 1 ? out_mn : nullptr)) return false;
    if (root_kind == 0) {
        if (exif_off) read_ifd_table(fp, end, exif_off, be, exif, unused1, unused2, base, out_mn);
        if (gps_off) read_ifd_table(fp, end, gps_off, be, gps, unused1, unused2, base, nullptr);
    }
    return true;
}

static bool read_jpeg_exif_io(
    FILE* fp, uint64_t begin, uint64_t end,
    std::vector<RawTagItem>& ifd0, std::vector<RawTagItem>& exif, std::vector<RawTagItem>& gps,
    MakerNoteLocation* out_mn = nullptr
) {
    uint8_t bytes[6];
    if (!read_at_io(fp, end, begin, bytes, 2) || bytes[0] != 0xff || bytes[1] != 0xd8) return false;
    uint64_t pos = begin + 2;
    for (int segments = 0; segments < 4096 && pos < end; ++segments) {
        if (!read_at_io(fp, end, pos++, bytes, 1) || bytes[0] != 0xff) return false;
        do {
            if (!read_at_io(fp, end, pos++, bytes, 1)) return false;
        } while (bytes[0] == 0xff);
        const uint8_t marker = bytes[0];
        if (marker == 0xda || marker == 0xd9 || marker == 0 || marker == 0xd8) return false;
        if (marker == 1 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (!read_at_io(fp, end, pos, bytes, 2)) return false;
        const uint16_t length = rd_u16(bytes, true);
        if (length < 2 || length > end - pos) return false;
        if (marker == 0xe1 && length >= 16 &&
            read_at_io(fp, pos + length, pos + 2, bytes, 6) && !std::memcmp(bytes, "Exif\0\0", 6)) {
            return read_tiff_metadata_io(fp, pos + 8, pos + length, ifd0, exif, gps, 0, out_mn);
        }
        pos += length;
    }
    return false;
}

// CR3 metadata path from LibRaw cr3_parser.cpp: moov / Canon UUID / CMT[1234].
// Walk just these containers, skip image payloads, bound every 32/64-bit box.
static bool read_cr3_metadata_io(
    FILE* fp, uint64_t begin, uint64_t end, int level, unsigned& budget,
    std::vector<RawTagItem>& ifd0, std::vector<RawTagItem>& exif, std::vector<RawTagItem>& gps,
    MakerNoteLocation* out_mn = nullptr
) {
    static const uint8_t canon_uuid[16] = {
        0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0,
        0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a, 0x48
    };
    if (level > 2 || begin > end) return false;
    for (uint64_t pos = begin; pos < end;) {
        if (!budget) return false;
        --budget;
        uint8_t hdr[16];
        if (!read_at_io(fp, end, pos, hdr, 8)) return false;
        uint64_t length = rd_u32(hdr, true);
        uint64_t header = 8;
        if (length == 1) {
            if (!read_at_io(fp, end, pos + 8, hdr + 8, 8)) return false;
            length = (uint64_t(rd_u32(hdr + 8, true)) << 32) | rd_u32(hdr + 12, true);
            header = 16;
        } else if (length == 0) {
            length = end - pos;
        }
        if (length < header || length > end - pos) return false;
        const uint64_t payload = pos + header, box_end = pos + length;
        if (level == 0 && !std::memcmp(hdr + 4, "moov", 4)) {
            if (!read_cr3_metadata_io(fp, payload, box_end, 1, budget, ifd0, exif, gps, out_mn)) return false;
        } else if (level == 1 && !std::memcmp(hdr + 4, "uuid", 4)) {
            uint8_t uuid[16];
            if (!read_at_io(fp, box_end, payload, uuid, sizeof(uuid))) return false;
            if (!std::memcmp(uuid, canon_uuid, sizeof(uuid)) &&
                !read_cr3_metadata_io(fp, payload + 16, box_end, 2, budget, ifd0, exif, gps, out_mn)) return false;
        } else if (level == 2 && !std::memcmp(hdr + 4, "CMT", 3)) {
            if (hdr[7] == '3' && out_mn) {
                out_mn->cmt3_base = payload;
                out_mn->cmt3_end = box_end;
                out_mn->has_cmt3 = true;
            }
            const int kind = hdr[7] == '1' ? 0 : hdr[7] == '2' ? 1 : hdr[7] == '4' ? 2 : -1;
            if (kind >= 0 && !read_tiff_metadata_io(fp, payload, box_end, ifd0, exif, gps, kind, out_mn)) return false;
        }
        pos = box_end;
    }
    return true;
}

static inline RawTagItem make_ascii_tag(uint16_t tag, const std::string& s) {
    RawTagItem it;
    it.tag = tag;
    it.type = 2;
    it.count = (uint32_t)s.size() + 1u;
    it.data.assign(s.begin(), s.end());
    it.data.push_back(0);
    return it;
}

static inline RawTagItem make_u16_tag(uint16_t tag, uint16_t v) {
    RawTagItem it{tag, 3, 1, std::vector<uint8_t>(2)};
    wr_le16(it.data.data(), v);
    return it;
}

static inline RawTagItem make_u32_tag(uint16_t tag, uint32_t v) {
    RawTagItem it{tag, 4, 1, std::vector<uint8_t>(4)};
    wr_le32(it.data.data(), v);
    return it;
}

static inline RawTagItem make_rational_tag(uint16_t tag, uint32_t num, uint32_t den) {
    RawTagItem it{tag, 5, 1, std::vector<uint8_t>(8)};
    wr_le32(it.data.data(), num);
    wr_le32(it.data.data() + 4, den == 0u ? 1u : den);
    return it;
}

static void upsert_tag(std::vector<RawTagItem>& vec, RawTagItem item) {
    for (auto& existing : vec) {
        if (existing.tag == item.tag) {
            existing = std::move(item);
            return;
        }
    }
    vec.push_back(std::move(item));
}

static ExifBundle extract_source_exif(const std::string& raw_path) {
    ExifBundle out;
    std::string phys_path;
    uint32_t fidx = 0u;
    heraw_wvdc::split_virtual_raw_path(raw_path, phys_path, fidx);
    FILE* fp = fopen_utf8_rb_io(phys_path);
    if (!fp) return out;
#ifdef _WIN32
    const int seek_rc = _fseeki64(fp, 0, SEEK_END);
    const int64_t flen_l = _ftelli64(fp);
#else
    const int seek_rc = fseeko(fp, 0, SEEK_END);
    const int64_t flen_l = ftello(fp);
#endif
    if (seek_rc != 0) { std::fclose(fp); return out; }
    if (flen_l < 16) { std::fclose(fp); return out; }
    uint64_t flen = (uint64_t)flen_l;
    uint8_t hdr[16];
    if (!read_at_io(fp, flen, 0, hdr, sizeof(hdr))) { std::fclose(fp); return out; }
    std::vector<RawTagItem> raw_ifd0, raw_exif, raw_gps;
    MakerNoteLocation mn_loc;
    bool parsed = false;
    if (!std::memcmp(hdr, "FUJIFILMCCD-RAW", 14)) {
        // RAFHeader 0x54/0x58 are big-endian preview JPEG offset/length.
        uint8_t location[8];
        if (read_at_io(fp, flen, 84, location, 8)) {
            const uint64_t start = rd_u32(location, true), length = rd_u32(location + 4, true);
            if (start >= 92 && start <= flen && length <= flen - start)
                parsed = read_jpeg_exif_io(fp, start, start + length, raw_ifd0, raw_exif, raw_gps, &mn_loc);
        }
    } else if (!std::memcmp(hdr + 4, "ftyp", 4)) {
        unsigned budget = 4096;
        parsed = read_cr3_metadata_io(fp, 0, flen, 0, budget, raw_ifd0, raw_exif, raw_gps, &mn_loc);
#ifdef HERAW_HAS_WVDC
        if (!parsed || (raw_ifd0.empty() && raw_exif.empty())) {
            std::string werr;
            auto r = heraw_wvdc::MediaReaderCache::open_cached(phys_path, werr);
            nijinwvdc::NevFrameMeta meta;
            if (r && fidx < r->frame_count() && r->read_frame_packet(fidx, meta, nullptr, werr)) {
                const auto& clip = r->clip_info();
                const auto cf = r->codec_family();
                std::string make = !clip.make.empty() ? clip.make
                                 : (cf == nijinwvdc::CodecFamily::Arw6 ? "SONY" : "NIKON CORPORATION");
                std::string model = !clip.model.empty() ? clip.model
                                  : (cf == nijinwvdc::CodecFamily::Arw6 ? "ARW6" : "N-RAW");
                out.ifd0_keep.push_back(make_ascii_tag(271, make));
                out.ifd0_keep.push_back(make_ascii_tag(272, model));
                if (!clip.firmware_version.empty()) {
                    out.orig_software = clip.firmware_version;
                    out.ifd0_keep.push_back(make_ascii_tag(305, clip.firmware_version));
                }

                nijinwvdc::VideoFrameTiming timing;
                std::string terr;
                double pts_s = 0.0;
                if (r->get_frame_timing(fidx, timing, terr)) {
                    pts_s = timing.pts_seconds;
                }
                int ms = 0;
                int64_t sec = heraw_wvdc::parse_exif_datetime_utc(clip.datetime, pts_s, ms);
                out.subsec_ms = ms;
                if (!clip.datetime.empty()) {
                    std::time_t tt = static_cast<std::time_t>(sec);
                    std::tm tmv{};
#ifdef _WIN32
                    gmtime_s(&tmv, &tt);
#else
                    gmtime_r(&tt, &tmv);
#endif
                    char dtbuf[80];
                    std::snprintf(
                        dtbuf, sizeof(dtbuf), "%04d:%02d:%02d %02d:%02d:%02d",
                        tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                        tmv.tm_hour, tmv.tm_min, tmv.tm_sec);
                    out.ifd0_keep.push_back(make_ascii_tag(306, dtbuf));
                    out.exif_keep.push_back(make_ascii_tag(36867, dtbuf));
                    out.exif_keep.push_back(make_ascii_tag(36868, dtbuf));
                    char ssbuf[16];
                    std::snprintf(ssbuf, sizeof(ssbuf), "%03d", ms);
                    out.exif_keep.push_back(make_ascii_tag(37521, ssbuf));
                }
                if (meta.exposure_time_s > 0.0f) {
                    if (meta.exposure_time_s < 0.5f) {
                        uint32_t den = std::max<uint32_t>(
                            1u, static_cast<uint32_t>(std::lround(1.0 / meta.exposure_time_s)));
                        out.exif_keep.push_back(make_rational_tag(33434, 1u, den));
                    } else {
                        uint32_t num = std::max<uint32_t>(
                            1u, static_cast<uint32_t>(std::lround(meta.exposure_time_s * 100.0)));
                        out.exif_keep.push_back(make_rational_tag(33434, num, 100u));
                    }
                }
                if (meta.fnumber > 0.0f) {
                    uint32_t num = std::max<uint32_t>(
                        1u, static_cast<uint32_t>(std::lround(meta.fnumber * 100.0)));
                    out.exif_keep.push_back(make_rational_tag(33437, num, 100u));
                }
                if (meta.iso > 0u) {
                    out.iso = static_cast<float>(meta.iso);
                    out.exif_keep.push_back(make_u16_tag(
                        34855, static_cast<uint16_t>(std::min<uint32_t>(meta.iso, 65535u))));
                    if (meta.iso >= 65535u) {
                        out.exif_keep.push_back(make_u16_tag(34864, 2u));
                        out.exif_keep.push_back(make_u32_tag(34866, meta.iso));
                    }
                }
                if (meta.focal_length_mm > 0.0f) {
                    uint32_t num = std::max<uint32_t>(
                        1u, static_cast<uint32_t>(std::lround(meta.focal_length_mm * 10.0)));
                    out.exif_keep.push_back(make_rational_tag(37386, num, 10u));
                }
                if (!clip.lens_model.empty()) {
                    out.exif_keep.push_back(make_ascii_tag(42036, clip.lens_model));
                }
                out.focus_meta.focal_nom_mm = meta.focal_length_mm;
                out.focus_meta.focal_opt_mm = meta.focal_length_opt_mm;
                out.focus_meta.raw_position = meta.focus_position;
                out.focus_meta.lens_position_abs = meta.lens_position_abs;
                out.focus_meta.has_lens_position_abs = meta.has_lens_position_abs;
                if (meta.has_lens_position_abs) {
                    out.focus_meta.focus_step_closer = std::max(1.0f, 100000.0f + static_cast<float>(meta.lens_position_abs));
                } else if (meta.focus_position > 0u) {
                    out.focus_meta.focus_step_closer = static_cast<float>(256u - std::min<uint16_t>(255u, meta.focus_position));
                }
                if (meta.focus_is_infinity) {
                    heraw_focus::set_focus_infinity(out.focus_meta, heraw_focus::FocusSource::WvdcContainer);
                } else if (meta.focus_distance_m > 0.0f) {
                    if (meta.focus_distance_low_m > 0.0f && meta.focus_distance_high_m > meta.focus_distance_low_m) {
                        heraw_focus::set_focus_bounds(
                            out.focus_meta, heraw_focus::FocusSource::WvdcContainer,
                            meta.focus_distance_low_m, meta.focus_distance_high_m, false);
                        out.focus_meta.distance_m = meta.focus_distance_m;
                        out.focus_meta.diopter_m1 = 1.0f / meta.focus_distance_m;
                    } else {
                        heraw_focus::set_focus_distance_rel(
                            out.focus_meta, heraw_focus::FocusSource::WvdcContainer, meta.focus_distance_m, 0.15);
                    }
                }
                const int rw = (meta.has_crop && meta.crop[2] >= 64u) ? static_cast<int>(meta.crop[2]) : static_cast<int>(meta.width);
                const int rh = (meta.has_crop && meta.crop[3] >= 64u) ? static_cast<int>(meta.crop[3]) : static_cast<int>(meta.height);
                heraw_focus::finalize_optical_dof(out.focus_meta, meta.focal_length_mm, meta.fnumber, rw, rh, 0.0, 0, 0.0f, model);
                if (out.focus_meta.valid) {
                    if (out.focus_meta.is_infinity || out.focus_meta.distance_m >= 999999.0f) {
                        out.exif_keep.push_back(make_rational_tag(37382, 0xFFFFFFFFu, 1u));
                    } else {
                        const uint32_t dnum = static_cast<uint32_t>(std::max<long long>(1LL, std::llround(static_cast<double>(out.focus_meta.distance_m) * 1000.0)));
                        out.exif_keep.push_back(make_rational_tag(37382, dnum, 1000u));
                    }
                }
                std::fclose(fp);
                return out;
            }
        }
#endif
    } else if (hdr[0] == 0xff && hdr[1] == 0xd8) {
        parsed = read_jpeg_exif_io(fp, 0, flen, raw_ifd0, raw_exif, raw_gps, &mn_loc);
    } else {
        parsed = read_tiff_metadata_io(fp, 0, flen, raw_ifd0, raw_exif, raw_gps, 0, &mn_loc);
    }
    if (!parsed) { std::fclose(fp); return out; }

    auto read_ascii_tag = [](const RawTagItem& it) -> std::string {
        if (it.type != 2 || it.data.empty()) return std::string();
        const auto end_it = std::find(it.data.begin(), it.data.end(), uint8_t(0));
        std::string s(it.data.begin(), end_it);
        while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
        return s;
    };
    auto read_u32_tag = [](const RawTagItem& it) -> int {
        if (it.type == 3 && it.data.size() >= 2) return (int)rd_u16(it.data.data(), false);
        if (it.type == 4 && it.data.size() >= 4) return (int)rd_u32(it.data.data(), false);
        return 0;
    };
    auto read_rat_tag = [](const RawTagItem& it, uint32_t& out_num, uint32_t& out_den) -> bool {
        if (it.type == 5 && it.data.size() >= 8) {
            out_num = rd_u32(it.data.data(), false);
            out_den = rd_u32(it.data.data() + 4, false);
            return out_den > 0u;
        }
        return false;
    };

    std::string src_make, src_model, body_serial;
    int raw_w_1x = 0, raw_h_1x = 0, fp_res_unit = 0, src_orient = 0;
    uint32_t exif_img_w = 0u, exif_img_h = 0u;
    std::vector<uint16_t> tag_37396_vals;
    float src_focal_mm = 0.0f, src_fnumber = 0.0f, src_focal_35mm = 0.0f;
    double fp_x_res = 0.0, fp_y_res = 0.0;
    bool has_tag_37382 = false, has_tag_37386 = false;
    uint32_t tag_37382_num = 0, tag_37382_den = 1;
    uint32_t iso_34855 = 0u, sens_34864 = 0u, sos_34865 = 0u, rei_34866 = 0u, iso_34867 = 0u;
    auto read_u32_iso = [&](const RawTagItem& it) -> uint32_t {
        if (it.type == 3 && it.data.size() >= 2) return rd_u16(it.data.data(), false);
        if (it.type == 4 && it.data.size() >= 4) return rd_u32(it.data.data(), false);
        return 0u;
    };

    auto sanitize_serial = [](std::string s) -> std::string {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n' || s[b] == '\0')) ++b;
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n' || s[e - 1] == '\0')) --e;
        s = s.substr(b, e - b);
        bool has_alnum_nonzero = false;
        for (char c : s) {
            if (c != '0' && c != '-' && c != ' ' && c != '_') { has_alnum_nonzero = true; break; }
        }
        return has_alnum_nonzero ? s : std::string();
    };
    auto read_serial_tag = [&](const RawTagItem& it) -> std::string {
        if ((it.type == 2 || it.type == 1 || it.type == 7) && !it.data.empty()) {
            const auto end_it = std::find(it.data.begin(), it.data.end(), uint8_t(0));
            return sanitize_serial(std::string(it.data.begin(), end_it));
        }
        if ((it.type == 3 || it.type == 4) && !it.data.empty()) {
            uint32_t v = (it.type == 3 && it.data.size() >= 2) ? rd_u16(it.data.data(), false)
                       : (it.type == 4 && it.data.size() >= 4) ? rd_u32(it.data.data(), false) : 0u;
            return v > 0u ? std::to_string(v) : std::string();
        }
        return std::string();
    };

    for (const auto& it : raw_ifd0) {
        uint32_t rn = 0, rd = 1;
        if (it.tag == 271) src_make = read_ascii_tag(it);
        else if (it.tag == 272) src_model = read_ascii_tag(it);
        else if (it.tag == 274 && src_orient == 0) src_orient = read_u32_tag(it);
        else if (it.tag == 256 && raw_w_1x == 0) raw_w_1x = read_u32_tag(it);
        else if (it.tag == 257 && raw_h_1x == 0) raw_h_1x = read_u32_tag(it);
        else if ((it.tag == 50735 || it.tag == 42033) && body_serial.empty()) {
            body_serial = read_serial_tag(it);
        } else if (it.tag == 41486 && fp_x_res <= 0.0 && read_rat_tag(it, rn, rd) && rn > 0u) {
            fp_x_res = static_cast<double>(rn) / static_cast<double>(rd);
        } else if (it.tag == 41487 && fp_y_res <= 0.0 && read_rat_tag(it, rn, rd) && rn > 0u) {
            fp_y_res = static_cast<double>(rn) / static_cast<double>(rd);
        } else if (it.tag == 41488 && fp_res_unit == 0) {
            fp_res_unit = read_u32_tag(it);
        } else if (it.tag == 41989 && src_focal_35mm <= 0.0f) {
            src_focal_35mm = static_cast<float>(read_u32_tag(it));
        } else if (it.tag == 34855 && iso_34855 == 0u) {
            iso_34855 = read_u32_iso(it);
        } else if (it.tag == 34864 && sens_34864 == 0u) {
            sens_34864 = read_u32_iso(it);
        } else if (it.tag == 34865 && sos_34865 == 0u) {
            sos_34865 = read_u32_iso(it);
        } else if (it.tag == 34866 && rei_34866 == 0u) {
            rei_34866 = read_u32_iso(it);
        } else if (it.tag == 34867 && iso_34867 == 0u) {
            iso_34867 = read_u32_iso(it);
        }
    }
    for (const auto& it : raw_exif) {
        uint32_t rn = 0, rd = 1;
        if (it.tag == 40962) {
            const uint32_t v = static_cast<uint32_t>(std::max(0, read_u32_tag(it)));
            if (v > 0u) exif_img_w = v;
            if (raw_w_1x == 0 && v > 0u) raw_w_1x = static_cast<int>(v);
        } else if (it.tag == 40963) {
            const uint32_t v = static_cast<uint32_t>(std::max(0, read_u32_tag(it)));
            if (v > 0u) exif_img_h = v;
            if (raw_h_1x == 0 && v > 0u) raw_h_1x = static_cast<int>(v);
        } else if (it.tag == 37396 && it.type == 3 && it.data.size() >= 4u) {
            const size_t n16 = std::min<size_t>(4u, it.data.size() / 2u);
            tag_37396_vals.resize(n16);
            for (size_t k = 0; k < n16; ++k) {
                tag_37396_vals[k] = rd_u16(it.data.data() + k * 2u, false);
            }
        }
        else if (it.tag == 34855) iso_34855 = read_u32_iso(it);
        else if (it.tag == 34864) sens_34864 = read_u32_iso(it);
        else if (it.tag == 34865) sos_34865 = read_u32_iso(it);
        else if (it.tag == 34866) rei_34866 = read_u32_iso(it);
        else if (it.tag == 34867) iso_34867 = read_u32_iso(it);
        else if (it.tag == 37386 && read_rat_tag(it, rn, rd)) {
            has_tag_37386 = (rn > 0u);
            if (rn > 0u) src_focal_mm = static_cast<float>(rn) / static_cast<float>(rd);
        } else if (it.tag == 33437 && read_rat_tag(it, rn, rd)) {
            if (rn > 0u) src_fnumber = static_cast<float>(rn) / static_cast<float>(rd);
        } else if (it.tag == 41989) {
            src_focal_35mm = static_cast<float>(read_u32_tag(it));
        } else if (it.tag == 41486 && read_rat_tag(it, rn, rd) && rn > 0u) {
            fp_x_res = static_cast<double>(rn) / static_cast<double>(rd); // 1x before *2u scaling
        } else if (it.tag == 41487 && read_rat_tag(it, rn, rd) && rn > 0u) {
            fp_y_res = static_cast<double>(rn) / static_cast<double>(rd);
        } else if (it.tag == 41488) {
            fp_res_unit = read_u32_tag(it);
        } else if (it.tag == 42033 || it.tag == 50735) {
            std::string sn = read_serial_tag(it);
            if (!sn.empty()) body_serial = std::move(sn);
        } else if (it.tag == 37382 && read_rat_tag(it, rn, rd)) {
            has_tag_37382 = true;
            tag_37382_num = rn;
            tag_37382_den = rd;
        }
    }
    const uint32_t resolved_iso = resolve_exif_iso_u32(iso_34855, sens_34864, sos_34865, rei_34866, iso_34867);
    if (resolved_iso > 0u) {
        out.iso = static_cast<float>(resolved_iso);
    }
    out.fp_x_res = fp_x_res;
    out.fp_y_res = fp_y_res;
    out.fp_res_unit = fp_res_unit;
    out.focal_35mm = src_focal_35mm;
    out.orientation = (src_orient >= 1 && src_orient <= 8) ? src_orient : 0;
    out.make = src_make;
    out.model = src_model;
    out.raw_w = static_cast<uint32_t>(std::max(0, raw_w_1x));
    out.raw_h = static_cast<uint32_t>(std::max(0, raw_h_1x));
    out.exif_image_w = exif_img_w;
    out.exif_image_h = exif_img_h;
    out.body_serial = body_serial;

    {
        auto read_fp = [&](uint64_t off, void* dst, size_t sz) -> bool {
            return read_at_io(fp, flen, off, dst, sz);
        };
        if (mn_loc.has_cmt3) {
            heraw_focus::parse_canon_makernote(
                read_fp, mn_loc.cmt3_base, false, mn_loc.cmt3_base, true, src_make, out.focus_meta);
        }
        if (mn_loc.has_mn && (!out.focus_meta.valid || !out.focus_meta.af_2d.valid)) {
            heraw_focus::parse_sony_makernote(
                read_fp, mn_loc.tiff_base, mn_loc.tiff_be, mn_loc.mn_file_off,
                src_make, src_model, src_focal_mm, out.focus_meta);
            if (!out.focus_meta.valid || !out.focus_meta.af_2d.valid) {
                heraw_focus::parse_nikon_makernote(
                    read_fp, mn_loc.tiff_base, mn_loc.tiff_be, mn_loc.mn_file_off,
                    src_make, src_model, body_serial, out.focus_meta);
            }
            if (!out.focus_meta.valid || !out.focus_meta.af_2d.valid) {
                heraw_focus::parse_canon_makernote(
                    read_fp, mn_loc.tiff_base, mn_loc.tiff_be, mn_loc.mn_file_off,
                    false, src_make, out.focus_meta);
            }
            if (!out.focus_meta.af_2d.valid) {
                heraw_focus::parse_fuji_makernote(
                    read_fp, mn_loc.mn_file_off, src_make,
                    exif_img_w, exif_img_h,
                    static_cast<uint32_t>(std::max(0, raw_w_1x)),
                    static_cast<uint32_t>(std::max(0, raw_h_1x)),
                    out.focus_meta);
            }
        }
        if (!out.focus_meta.af_2d.valid && tag_37396_vals.size() >= 2u) {
            heraw_focus::apply_exif_subject_area(
                out.focus_meta, tag_37396_vals.data(), tag_37396_vals.size(),
                exif_img_w, exif_img_h,
                static_cast<uint32_t>(std::max(0, raw_w_1x)),
                static_cast<uint32_t>(std::max(0, raw_h_1x)));
        }
        if (!out.focus_meta.valid && has_tag_37382) {
            heraw_focus::apply_exif_subject_distance(out.focus_meta, tag_37382_num, tag_37382_den);
        }
        heraw_focus::finalize_optical_dof(
            out.focus_meta, src_focal_mm, src_fnumber, raw_w_1x, raw_h_1x,
            fp_x_res, fp_res_unit, src_focal_35mm, src_model);
    }
    std::fclose(fp);

    for (auto& it : raw_ifd0) {
        if (it.tag == 305 && it.type == 2 && !it.data.empty()) {
            const auto end = std::find(it.data.begin(), it.data.end(), uint8_t(0));
            out.orig_software.assign(it.data.begin(), end);
            while (!out.orig_software.empty() && (out.orig_software.back() == '\0' || out.orig_software.back() == ' ')) {
                out.orig_software.pop_back();
            }
            continue;
        }
        switch (it.tag) {
            case 270: case 271: case 272: case 282: case 283:
            case 296: case 306: case 315: case 33432: case 50735:
                out.ifd0_keep.push_back(std::move(it));
                break;
            case 34855: case 34864: case 34865: case 34866: case 34867:
            case 41486: case 41487: case 41488:
                upsert_tag(out.exif_keep, std::move(it));
                break;
            default:
                break;
        }
    }

    for (auto& it : raw_exif) {
        if (it.tag == 37521 && it.type == 2 && !it.data.empty()) {
            const char* s = reinterpret_cast<const char*>(it.data.data());
            int v = 0, digits = 0;
            for (size_t k = 0; k < it.data.size() && digits < 3 && s[k] >= '0' && s[k] <= '9'; ++k, ++digits)
                v = v * 10 + (s[k] - '0');
            while (digits > 0 && digits < 3) { v *= 10; ++digits; }
            out.subsec_ms = v;
        }
        if (it.tag == 37500 || it.tag == 40965 || it.tag == 41730 || it.tag == 41492) continue;
        upsert_tag(out.exif_keep, std::move(it));
    }

    if (!has_tag_37386 && out.focus_meta.focal_nom_mm > 0.5f) {
        const uint32_t fnum = static_cast<uint32_t>(std::max<long long>(1LL, std::llround(static_cast<double>(out.focus_meta.focal_nom_mm) * 10.0)));
        upsert_tag(out.exif_keep, make_rational_tag(37386, fnum, 10u));
    }
    if (!has_tag_37382 && out.focus_meta.valid) {
        if (out.focus_meta.is_infinity || out.focus_meta.distance_m >= 999999.0f) {
            upsert_tag(out.exif_keep, make_rational_tag(37382, 0xFFFFFFFFu, 1u));
        } else if (out.focus_meta.distance_m > 0.0f) {
            const uint32_t dnum = static_cast<uint32_t>(std::max<long long>(1LL, std::llround(static_cast<double>(out.focus_meta.distance_m) * 1000.0)));
            upsert_tag(out.exif_keep, make_rational_tag(37382, dnum, 1000u));
        }
    }

    out.gps_keep = std::move(raw_gps);
    return out;
}

static inline void read_raw_quick_exif(
    const std::string& raw_path, int& out_subsec_ms, float& out_focus_m,
    std::string* out_serial = nullptr, float* out_iso = nullptr
) {
#ifdef HERAW_HAS_WVDC
    if (heraw_wvdc::is_nev_path(raw_path)) {
        heraw_wvdc::WvdcHeaderProbe wp;
        if (heraw_wvdc::probe_header_via_wvdc(raw_path, wp)) {
            out_subsec_ms = wp.subsec_ms;
            out_focus_m = wp.focus_is_infinity ? 1000000.0f : wp.focus_distance_m;
            if (out_serial) out_serial->clear();
            if (out_iso) *out_iso = wp.iso;
            return;
        }
    }
#endif
    const auto ex = extract_source_exif(raw_path);
    out_subsec_ms = ex.subsec_ms;
    out_focus_m = ex.focus_meta.valid ? (ex.focus_meta.is_infinity ? 1000000.0f : ex.focus_meta.distance_m) : 0.0f;
    if (out_serial) *out_serial = ex.body_serial;
    if (out_iso) *out_iso = ex.iso;
}

static inline int read_raw_subsec_ms(const std::string& raw_path) {
    int ms = 0;
    float fm = 0.0f;
    read_raw_quick_exif(raw_path, ms, fm);
    return ms;
}

static inline void swap_exif_focal_plane_xy(ExifBundle& ex) {
    RawTagItem *fx = nullptr, *fy = nullptr;
    for (auto& it : ex.exif_keep) {
        if (it.tag == 41486) fx = &it;
        else if (it.tag == 41487) fy = &it;
    }
    if (fx && fy) {
        std::swap(fx->type, fy->type);
        std::swap(fx->count, fy->count);
        std::swap(fx->data, fy->data);
    } else if (fx) {
        fx->tag = 41487;
    } else if (fy) {
        fy->tag = 41486;
    }
}

static inline ExifBundle scaled_exif_for_pitch(
    const ExifBundle& base, uint32_t scale_num, uint32_t scale_den = 1u
) {
    ExifBundle out = base;
    if ((scale_num == scale_den) || scale_num == 0u || scale_den == 0u) return out;
    const double scale_ratio = static_cast<double>(scale_num) / static_cast<double>(scale_den);
    if (out.fp_x_res > 0.0) out.fp_x_res *= scale_ratio;
    if (out.fp_y_res > 0.0) out.fp_y_res *= scale_ratio;
    auto gcd64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        while (b != 0u) {
            const uint64_t t = a % b;
            a = b;
            b = t;
        }
        return a > 0u ? a : 1u;
    };
    for (auto& it : out.exif_keep) {
        if ((it.tag == 41486 || it.tag == 41487) && it.type == 5 && it.data.size() >= 8) {
            const uint64_t num0 = rd_u32(it.data.data(), false);
            const uint64_t den0 = rd_u32(it.data.data() + 4, false);
            if (num0 == 0u || den0 == 0u) continue;
            uint64_t n = num0 * static_cast<uint64_t>(scale_num);
            uint64_t d = den0 * static_cast<uint64_t>(scale_den);
            const uint64_t g = gcd64(n, d);
            n /= g;
            d /= g;
            while ((n > 0xFFFFFFFFULL || d > 0xFFFFFFFFULL) && n > 1u && d > 1u) {
                n = (n + 1u) >> 1;
                d = std::max<uint64_t>(1u, (d + 1u) >> 1);
            }
            if (n <= 0xFFFFFFFFULL && d >= 1u && d <= 0xFFFFFFFFULL) {
                wr_le32(it.data.data(), static_cast<uint32_t>(n));
                wr_le32(it.data.data() + 4, static_cast<uint32_t>(d));
            }
        }
    }
    return out;
}

// Stamp EXIF Tag 41988 (0xA404) DigitalZoomRatio as an exact TIFF RATIONAL (e.g. 3/2 or 2/1).
static inline void set_digital_zoom_ratio(ExifBundle& ex, uint32_t num, uint32_t den) {
    if (num == 0u || den == 0u) return;
    upsert_tag(ex.exif_keep, make_rational_tag(41988u, num, den));
}

static uint32_t append_serialized_ifd(std::vector<uint8_t>& blob, std::vector<RawTagItem> items) {
    std::sort(items.begin(), items.end(), [](const RawTagItem& a, const RawTagItem& b) { return a.tag < b.tag; });
    items.erase(std::unique(items.begin(), items.end(), [](const RawTagItem& a, const RawTagItem& b) { return a.tag == b.tag; }), items.end());
    // Zero is an invalid TIFF IFD offset and signals malformed/oversized metadata.
    if (blob.size() < 8 || items.size() > UINT16_MAX) return 0;
    uint64_t end = uint64_t(blob.size()) + (blob.size() & 1u) + 6 + items.size() * 12ULL;
    for (const auto& it : items) {
        const uint32_t unit = tiff_type_unit_bytes(it.type);
        if (!unit || !it.count || uint64_t(unit) * it.count != it.data.size()) return 0;
        if (it.data.size() > 4) end += (end & 1u) + it.data.size();
        if (end > UINT32_MAX) return 0;
    }
    if (end > UINT32_MAX) return 0;
    if (blob.size() & 1u) blob.push_back(0);

    uint32_t ifd_off = (uint32_t)blob.size();
    uint16_t n = (uint16_t)items.size();
    uint32_t dir_bytes = 2u + (uint32_t)n * 12u + 4u;
    blob.resize(ifd_off + dir_bytes, 0);
    wr_le16(blob.data() + ifd_off, n);

    for (uint16_t i = 0; i < n; ++i) {
        const auto& it = items[i];
        uint8_t entry[12] = {0};
        wr_le16(entry + 0, it.tag);
        wr_le16(entry + 2, it.type);
        wr_le32(entry + 4, it.count);
        if (it.data.size() <= 4) {
            if (!it.data.empty()) std::memcpy(entry + 8, it.data.data(), it.data.size());
        } else {
            if (blob.size() & 1u) blob.push_back(0);
            uint32_t voff = (uint32_t)blob.size();
            wr_le32(entry + 8, voff);
            blob.insert(blob.end(), it.data.begin(), it.data.end());
        }
        std::memcpy(blob.data() + ifd_off + 2u + (size_t)i * 12u, entry, 12);
    }
    wr_le32(blob.data() + ifd_off + 2u + (size_t)n * 12u, 0u);
    return ifd_off;
}

static std::string format_software_tag(const ExifBundle& ex, const std::string& sw_stamp) {
    if (ex.orig_software.empty()) return sw_stamp;
    return ex.orig_software + " | " + sw_stamp;
}

static void upsert_software_tags(
    std::vector<RawTagItem>& ifd0, const ExifBundle& src_ex, const std::string& sw_stamp
) {
    if (!sw_stamp.empty()) {
        upsert_tag(ifd0, make_ascii_tag(11, sw_stamp));
        upsert_tag(ifd0, make_ascii_tag(305, format_software_tag(src_ex, sw_stamp)));
    } else if (!src_ex.orig_software.empty()) {
        upsert_tag(ifd0, make_ascii_tag(305, src_ex.orig_software));
    }
}

static std::vector<uint8_t> build_standalone_exif_blob(
    const ExifBundle& src_ex, int out_W, int out_H, uint16_t orientation, ColorSpaceMode cs, const std::string& sw_stamp
) {
    std::vector<RawTagItem> ifd0 = src_ex.ifd0_keep;
    upsert_tag(ifd0, make_u16_tag(274, orientation));
    upsert_software_tags(ifd0, src_ex, sw_stamp);

    std::vector<RawTagItem> exif_tags = src_ex.exif_keep;
    // EXIF ColorSpace: 1 = sRGB, 65535 = Uncalibrated/AdobeRGB (paired with embedded ICC profile)
    upsert_tag(exif_tags, make_u16_tag(40961, (cs == ColorSpaceMode::SRGB) ? 1u : 65535u));
    upsert_tag(exif_tags, make_u32_tag(40962, (uint32_t)out_W));
    upsert_tag(exif_tags, make_u32_tag(40963, (uint32_t)out_H));

    bool has_gps = !src_ex.gps_keep.empty();
    upsert_tag(ifd0, make_u32_tag(34665, 0));
    if (has_gps) upsert_tag(ifd0, make_u32_tag(34853, 0));

    std::vector<uint8_t> blob = {'I', 'I', 42, 0, 8, 0, 0, 0};
    uint32_t ifd0_off = append_serialized_ifd(blob, ifd0);
    uint32_t exif_sub_off = append_serialized_ifd(blob, exif_tags);
    uint32_t gps_sub_off = has_gps ? append_serialized_ifd(blob, src_ex.gps_keep) : 0;
    if (!ifd0_off || !exif_sub_off || (has_gps && !gps_sub_off)) return {};

    uint16_t n0 = rd_u16(blob.data() + ifd0_off, false);
    for (uint16_t i = 0; i < n0; ++i) {
        uint8_t* ep = blob.data() + ifd0_off + 2u + (size_t)i * 12u;
        uint16_t tg = rd_u16(ep, false);
        if (tg == 34665) wr_le32(ep + 8, exif_sub_off);
        else if (tg == 34853 && has_gps) wr_le32(ep + 8, gps_sub_off);
    }
    return blob;
}

// Include buffered writes and close errors in the atomic-export result.
static bool finish_output(FILE* fp, bool ok, const std::string& tmp_path,
                          const std::string& path, void (*rm_file)(const std::string&),
                          bool (*replace_file)(const std::string&, const std::string&)) {
    if (std::ferror(fp)) ok = false;
    if (std::fclose(fp) != 0) ok = false;
    if (ok && replace_file(tmp_path, path)) return true;
    rm_file(tmp_path);
    return false;
}

// ---------------------------------------------------------------------------
// 1. Parallel 16-bit Lossless PNG Writer (+ sRGB or Adobe RGB iCCP/cHRM/gAMA + eXIf)
// ---------------------------------------------------------------------------
static void write_png_chunk(FILE* fp, const char type[4], std::span<const uint8_t> payload = {}) {
    const uint32_t len = static_cast<uint32_t>(payload.size());
    uint8_t len_be[4];
    wr_be32(len_be, len);
    std::fwrite(len_be, 1, 4, fp);
    std::fwrite(type, 1, 4, fp);
    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, reinterpret_cast<const Bytef*>(type), 4);
    if (len > 0 && payload.data()) {
        std::fwrite(payload.data(), 1, len, fp);
        crc = crc32(crc, payload.data(), len);
    }
    uint8_t crc_be[4];
    wr_be32(crc_be, (uint32_t)crc);
    std::fwrite(crc_be, 1, 4, fp);
}

template <typename ParFn>
static bool write_png16_rgb(
    const std::string& path, const uint16_t* rgb_u16, int H, int W,
    ColorSpaceMode cs_mode, const ExifBundle& src_ex, const std::string& sw_stamp, int n_threads,
    ParFn&& par_rows, FILE* (*open_wb)(const std::string&),
    void (*rm_file)(const std::string&), bool (*replace_file)(const std::string&, const std::string&),
    bool is_linear_data = false
) {
    const int bpp_bytes = 6;
    const int rows_per_strip = 64;
    const int n_strips = (H + rows_per_strip - 1) / rows_per_strip;
    const size_t row_raw_bytes = 1 + (size_t)W * bpp_bytes;

    std::vector<std::vector<uint8_t>> comp_strips(n_strips);
    std::vector<uLong> strip_adlers(n_strips, 1L);
    std::vector<z_off_t> strip_raw_lens(n_strips, 0);
    std::atomic<bool> enc_ok{true};

    par_rows(n_strips, n_threads, [&](int s0, int s1, int) {
        std::vector<uint8_t> raw_buf((size_t)rows_per_strip * row_raw_bytes);
        std::vector<uint8_t> cur_be((size_t)W * bpp_bytes);
        for (int s = s0; s < s1; ++s) {
            if (!enc_ok.load(std::memory_order_relaxed)) return;
            int r_beg = s * rows_per_strip;
            int r_end = std::min(H, r_beg + rows_per_strip);
            int sh = r_end - r_beg;
            size_t total_in = (size_t)sh * row_raw_bytes;

            for (int r = r_beg; r < r_end; ++r) {
                const uint16_t* src = rgb_u16 + (size_t)r * W * 3;
                for (int c = 0; c < W * 3; ++c) {
                    uint16_t v = src[c];
                    cur_be[2 * c + 0] = (uint8_t)(v >> 8);
                    cur_be[2 * c + 1] = (uint8_t)(v & 0xFFu);
                }
                uint8_t* dst = raw_buf.data() + (size_t)(r - r_beg) * row_raw_bytes;
                dst[0] = 1; // Sub predictor (bpp = 6)
                for (int i = 0; i < 6; ++i) dst[1 + i] = cur_be[i];
                const size_t nbytes = (size_t)W * 6;
                for (size_t i = 6; i < nbytes; ++i) dst[1 + i] = (uint8_t)(cur_be[i] - cur_be[i - 6]);
            }

            strip_adlers[s] = adler32(1L, raw_buf.data(), (uInt)total_in);
            strip_raw_lens[s] = (z_off_t)total_in;

            z_stream zs{};
            if (deflateInit2(&zs, 5, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
                enc_ok.store(false); return;
            }
            size_t max_out = deflateBound(&zs, (uLong)total_in) + 64;
            comp_strips[s].resize(max_out);
            zs.next_in = raw_buf.data();
            zs.avail_in = (uInt)total_in;
            zs.next_out = comp_strips[s].data();
            zs.avail_out = (uInt)max_out;
            int flush_mode = (s == n_strips - 1) ? Z_FINISH : Z_SYNC_FLUSH;
            int zrc = deflate(&zs, flush_mode);
            if ((flush_mode == Z_FINISH && zrc != Z_STREAM_END) || (flush_mode != Z_FINISH && zrc != Z_OK)) {
                deflateEnd(&zs); enc_ok.store(false); return;
            }
            comp_strips[s].resize(zs.total_out);
            deflateEnd(&zs);
        }
    }, 1);

    if (!enc_ok.load()) return false;

    std::string tmp_path = path + ".tmp";
    FILE* fp = open_wb(tmp_path);
    if (!fp) return false;

    static const uint8_t png_sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::fwrite(png_sig, 1, 8, fp);

    uint8_t ihdr[13] = {0};
    wr_be32(ihdr + 0, (uint32_t)W);
    wr_be32(ihdr + 4, (uint32_t)H);
    ihdr[8] = 16;
    ihdr[9] = 2; // RGB
    write_png_chunk(fp, "IHDR", ihdr);

    if (is_linear_data) {
        uint8_t gama_be[4];
        wr_be32(gama_be, 100000u); // gamma = 1.0 linear field map
        write_png_chunk(fp, "gAMA", gama_be);
    } else if (cs_mode == ColorSpaceMode::SRGB) {
        const uint8_t srgb_intent = 0;
        write_png_chunk(fp, "sRGB", {&srgb_intent, 1});
    } else {
        // Embed compressed iCCP chunk + gAMA + cHRM for Adobe RGB (1998)
        uLong zlen = compressBound((uLong)kAdobeRgbIccProfile.size());
        std::vector<uint8_t> zicc(zlen);
        if (compress2(zicc.data(), &zlen, kAdobeRgbIccProfile.data(), (uLong)kAdobeRgbIccProfile.size(), 6) == Z_OK) {
            const char* pname = "Adobe RGB (1998)";
            size_t nlen = std::strlen(pname);
            std::vector<uint8_t> iccp_pay;
            iccp_pay.insert(iccp_pay.end(), pname, pname + nlen + 1); // name + NUL
            iccp_pay.push_back(0); // compression method 0 = deflate
            iccp_pay.insert(iccp_pay.end(), zicc.begin(), zicc.begin() + zlen);
            write_png_chunk(fp, "iCCP", iccp_pay);
        }
        uint8_t gama_be[4];
        wr_be32(gama_be, 45471u); // 1 / 2.19921875 * 100000 = 45471
        write_png_chunk(fp, "gAMA", gama_be);
        uint8_t chrm[32];
        // D65 (31270, 32900), R (64000, 33000), G (21000, 71000), B (15000, 6000)
        const uint32_t vals[8] = {31270, 32900, 64000, 33000, 21000, 71000, 15000, 6000};
        for (int i = 0; i < 8; ++i) wr_be32(chrm + 4 * i, vals[i]);
        write_png_chunk(fp, "cHRM", chrm);
    }

    std::vector<uint8_t> exif_blob = build_standalone_exif_blob(
        src_ex, W, H, 1, is_linear_data ? ColorSpaceMode::ADOBE_RGB : cs_mode, sw_stamp);
    if (!exif_blob.empty()) write_png_chunk(fp, "eXIf", exif_blob);

    uint8_t zhdr[2] = {0x78, 0x5E};
    write_png_chunk(fp, "IDAT", zhdr);

    uLong comb_adler = 1L;
    for (int s = 0; s < n_strips; ++s) {
        comb_adler = (s == 0) ? strip_adlers[0] : adler32_combine(comb_adler, strip_adlers[s], strip_raw_lens[s]);
        if (!comp_strips[s].empty()) write_png_chunk(fp, "IDAT", comp_strips[s]);
    }
    uint8_t ztrl[4];
    wr_be32(ztrl, (uint32_t)comb_adler);
    write_png_chunk(fp, "IDAT", ztrl);
    write_png_chunk(fp, "IEND");

    return finish_output(fp, !exif_blob.empty(), tmp_path, path, rm_file, replace_file);
}

template <typename ParFn>
static bool write_png16_gray(
    const std::string& path, const uint16_t* gray_u16, int H, int W,
    const ExifBundle& src_ex, const std::string& sw_stamp, int n_threads,
    ParFn&& par_rows, FILE* (*open_wb)(const std::string&),
    void (*rm_file)(const std::string&), bool (*replace_file)(const std::string&, const std::string&),
    bool is_linear_data = true, ColorSpaceMode cs_mode = ColorSpaceMode::SRGB
) {
    const int bpp_bytes = 2;
    const int rows_per_strip = 64;
    const int n_strips = (H + rows_per_strip - 1) / rows_per_strip;
    const size_t row_raw_bytes = 1 + (size_t)W * bpp_bytes;

    std::vector<std::vector<uint8_t>> comp_strips(n_strips);
    std::vector<uLong> strip_adlers(n_strips, 1L);
    std::vector<z_off_t> strip_raw_lens(n_strips, 0);
    std::atomic<bool> enc_ok{true};

    par_rows(n_strips, n_threads, [&](int s0, int s1, int) {
        std::vector<uint8_t> raw_buf((size_t)rows_per_strip * row_raw_bytes);
        std::vector<uint8_t> cur_be((size_t)W * bpp_bytes);
        for (int s = s0; s < s1; ++s) {
            if (!enc_ok.load(std::memory_order_relaxed)) return;
            int r_beg = s * rows_per_strip;
            int r_end = std::min(H, r_beg + rows_per_strip);
            int sh = r_end - r_beg;
            size_t total_in = (size_t)sh * row_raw_bytes;

            for (int r = r_beg; r < r_end; ++r) {
                const uint16_t* src = gray_u16 + (size_t)r * W;
                for (int c = 0; c < W; ++c) {
                    uint16_t v = src[c];
                    cur_be[2 * c + 0] = (uint8_t)(v >> 8);
                    cur_be[2 * c + 1] = (uint8_t)(v & 0xFFu);
                }
                uint8_t* dst = raw_buf.data() + (size_t)(r - r_beg) * row_raw_bytes;
                dst[0] = 1; // Sub predictor (bpp = 2)
                dst[1] = cur_be[0];
                dst[2] = cur_be[1];
                const size_t nbytes = (size_t)W * 2;
                for (size_t i = 2; i < nbytes; ++i) dst[1 + i] = (uint8_t)(cur_be[i] - cur_be[i - 2]);
            }

            strip_adlers[s] = adler32(1L, raw_buf.data(), (uInt)total_in);
            strip_raw_lens[s] = (z_off_t)total_in;

            z_stream zs{};
            if (deflateInit2(&zs, 5, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
                enc_ok.store(false); return;
            }
            size_t max_out = deflateBound(&zs, (uLong)total_in) + 64;
            comp_strips[s].resize(max_out);
            zs.next_in = raw_buf.data();
            zs.avail_in = (uInt)total_in;
            zs.next_out = comp_strips[s].data();
            zs.avail_out = (uInt)max_out;
            int flush_mode = (s == n_strips - 1) ? Z_FINISH : Z_SYNC_FLUSH;
            int zrc = deflate(&zs, flush_mode);
            if ((flush_mode == Z_FINISH && zrc != Z_STREAM_END) || (flush_mode != Z_FINISH && zrc != Z_OK)) {
                deflateEnd(&zs); enc_ok.store(false); return;
            }
            comp_strips[s].resize(zs.total_out);
            deflateEnd(&zs);
        }
    }, 1);

    if (!enc_ok.load()) return false;

    std::string tmp_path = path + ".tmp";
    FILE* fp = open_wb(tmp_path);
    if (!fp) return false;

    static const uint8_t png_sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::fwrite(png_sig, 1, 8, fp);

    uint8_t ihdr[13] = {0};
    wr_be32(ihdr + 0, (uint32_t)W);
    wr_be32(ihdr + 4, (uint32_t)H);
    ihdr[8] = 16;
    ihdr[9] = 0; // 16-bit single-channel Grayscale
    write_png_chunk(fp, "IHDR", ihdr);

    if (is_linear_data) {
        uint8_t gama_be[4];
        wr_be32(gama_be, 100000u); // gamma = 1.0 linear scalar field
        write_png_chunk(fp, "gAMA", gama_be);
    } else if (cs_mode == ColorSpaceMode::SRGB) {
        uint8_t srgb_intent = 0;
        write_png_chunk(fp, "sRGB", {&srgb_intent, 1});
    } else {
        uint8_t gama_be[4];
        wr_be32(gama_be, 45471u); // 1 / 2.19921875 * 100000
        write_png_chunk(fp, "gAMA", gama_be);
    }

    std::vector<uint8_t> exif_blob = build_standalone_exif_blob(
        src_ex, W, H, 1, is_linear_data ? ColorSpaceMode::ADOBE_RGB : cs_mode, sw_stamp);
    if (!exif_blob.empty()) write_png_chunk(fp, "eXIf", exif_blob);

    uint8_t zhdr[2] = {0x78, 0x5E};
    write_png_chunk(fp, "IDAT", zhdr);

    uLong comb_adler = 1L;
    for (int s = 0; s < n_strips; ++s) {
        comb_adler = (s == 0) ? strip_adlers[0] : adler32_combine(comb_adler, strip_adlers[s], strip_raw_lens[s]);
        if (!comp_strips[s].empty()) write_png_chunk(fp, "IDAT", comp_strips[s]);
    }
    uint8_t ztrl[4];
    wr_be32(ztrl, (uint32_t)comb_adler);
    write_png_chunk(fp, "IDAT", ztrl);
    write_png_chunk(fp, "IEND");

    return finish_output(fp, !exif_blob.empty(), tmp_path, path, rm_file, replace_file);
}

// ---------------------------------------------------------------------------
// 2. 14-bit JPEG XS Visually-Lossless & Lossless Writer (.jxs + colr ICC + Exif box)
// ---------------------------------------------------------------------------
static void silent_svt_log_cb(void*, SvtLogLevel, const char*, const char*, va_list) {}

static void init_svt_silent_once() {
    static std::once_flag once;
    std::call_once(once, []() { svt_jpeg_xs_set_log_callback(silent_svt_log_cb, nullptr); });
}

template <typename ParFn>
static bool write_jxs_rgb(
    const std::string& path, const uint16_t* rgb_u16, int H, int W,
    bool lossless, float bpp, ColorSpaceMode cs_mode,
    const ExifBundle& src_ex, const std::string& sw_stamp, int n_threads,
    ParFn&& par_rows, FILE* (*open_wb)(const std::string&),
    void (*rm_file)(const std::string&), bool (*replace_file)(const std::string&, const std::string&)
) {
    if (W < 8 || H < 8 || W > 65535 || H > 65535) return false;
    const size_t npx = (size_t)W * (size_t)H;
    if (npx > (UINT32_MAX / sizeof(uint16_t))) return false;
    init_svt_silent_once();

    // Strictly 14-bit precision (maximum supported by ISO/IEC 21122 SVT-JPEG-XS)
    const int depth = 14;
    std::unique_ptr<uint16_t[]> pR(new uint16_t[npx]);
    std::unique_ptr<uint16_t[]> pG(new uint16_t[npx]);
    std::unique_ptr<uint16_t[]> pB(new uint16_t[npx]);

    par_rows(H, n_threads, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* src = rgb_u16 + (size_t)r * W * 3;
            uint16_t* dr = pR.get() + (size_t)r * W;
            uint16_t* dg = pG.get() + (size_t)r * W;
            uint16_t* db = pB.get() + (size_t)r * W;
            for (int c = 0; c < W; ++c) {
                uint32_t vr = ((uint32_t)src[3 * c + 0] + 2u) >> 2;
                uint32_t vg = ((uint32_t)src[3 * c + 1] + 2u) >> 2;
                uint32_t vb = ((uint32_t)src[3 * c + 2] + 2u) >> 2;
                dr[c] = (uint16_t)(vr > 16383u ? 16383u : vr);
                dg[c] = (uint16_t)(vg > 16383u ? 16383u : vg);
                db[c] = (uint16_t)(vb > 16383u ? 16383u : vb);
            }
        }
    }, 64);

    svt_jpeg_xs_encoder_api_t enc{};
    if (svt_jpeg_xs_encoder_load_default_parameters(SVT_JPEGXS_API_VER_MAJOR, SVT_JPEGXS_API_VER_MINOR, &enc) != SvtJxsErrorNone) {
        return false;
    }
    enc.source_width = (uint32_t)W;
    enc.source_height = (uint32_t)H;
    enc.input_bit_depth = (uint8_t)depth;
    enc.colour_format = COLOUR_FORMAT_PLANAR_RGB;
    enc.cpu_profile = 0;
    enc.verbose = VERBOSE_ERRORS;
    enc.threads_num = (uint32_t)std::max(1, std::min(n_threads, 16));

    if (lossless) {
        enc.enable_color_transform = 0;
        enc.lossless_enable = 1;
        enc.coding_raw_disable = 1;
    } else {
        enc.enable_color_transform = 1; // Reversible RCT Cpih=1
        float clamped_bpp = std::max(3.0f, std::min(28.0f, bpp));
        enc.bpp_numerator = (uint32_t)std::max(300L, std::lrintf(clamped_bpp * 100.0f));
        enc.bpp_denominator = 100;
    }

    svt_jpeg_xs_image_config_t img_cfg{};
    uint32_t bytes_per_frame = 0;
    if (svt_jpeg_xs_encoder_get_image_config(SVT_JPEGXS_API_VER_MAJOR, SVT_JPEGXS_API_VER_MINOR, &enc, &img_cfg, &bytes_per_frame) != SvtJxsErrorNone) {
        return false;
    }
    if (svt_jpeg_xs_encoder_init(SVT_JPEGXS_API_VER_MAJOR, SVT_JPEGXS_API_VER_MINOR, &enc) != SvtJxsErrorNone) {
        return false;
    }

    std::vector<uint8_t> bs_buf(std::max<size_t>(bytes_per_frame, 65536u));
    svt_jpeg_xs_frame_t fin{};
    fin.image.data_yuv[0] = pR.get();
    fin.image.data_yuv[1] = pG.get();
    fin.image.data_yuv[2] = pB.get();
    for (int i = 0; i < 3; ++i) {
        fin.image.stride[i] = (uint32_t)W;
        fin.image.alloc_size[i] = (uint32_t)(npx * sizeof(uint16_t));
    }
    fin.bitstream.buffer = bs_buf.data();
    fin.bitstream.allocation_size = (uint32_t)bs_buf.size();

    SvtJxsErrorType_t err = svt_jpeg_xs_encoder_send_picture(&enc, &fin, 1);
    svt_jpeg_xs_frame_t fout{};
    if (err == SvtJxsErrorNone) err = svt_jpeg_xs_encoder_get_packet(&enc, &fout, 1);
    svt_jpeg_xs_encoder_close(&enc);
    if (err != SvtJxsErrorNone || fout.bitstream.used_size == 0) return false;

    bool raw_codestream = false;
    if (path.size() >= 4) {
        std::string ext = path.substr(path.size() - 4);
        for (char& ch : ext) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (ext == ".jxc") raw_codestream = true;
    }

    std::string tmp_path = path + ".tmp";
    FILE* fp = open_wb(tmp_path);
    if (!fp) return false;

    if (!raw_codestream) {
        const uint8_t jxs_sig[12] = {0x00, 0x00, 0x00, 0x0C, 'J', 'X', 'S', ' ', 0x0D, 0x0A, 0x87, 0x0A};
        const uint8_t ftyp_box[20] = {
            0x00, 0x00, 0x00, 0x14, 'f', 't', 'y', 'p',
            'j', 'x', 's', ' ', 0x00, 0x00, 0x00, 0x00, 'j', 'x', 's', ' '
        };
        std::fwrite(jxs_sig, 1, sizeof(jxs_sig), fp);
        std::fwrite(ftyp_box, 1, sizeof(ftyp_box), fp);

        if (cs_mode == ColorSpaceMode::ADOBE_RGB) {
            uint8_t chdr[12];
            wr_be32(chdr + 0, (uint32_t)(12u + kAdobeRgbIccProfile.size()));
            std::memcpy(chdr + 4, "colr", 4);
            std::memcpy(chdr + 8, "prof", 4);
            std::fwrite(chdr, 1, 12, fp);
            std::fwrite(kAdobeRgbIccProfile.data(), 1, kAdobeRgbIccProfile.size(), fp);
        }

        std::vector<uint8_t> exif_blob = build_standalone_exif_blob(src_ex, W, H, 1, cs_mode, sw_stamp);
        if (!exif_blob.empty()) {
            uint8_t ex_hdr[12] = {0};
            wr_be32(ex_hdr + 0, (uint32_t)(12u + exif_blob.size()));
            std::memcpy(ex_hdr + 4, "Exif", 4);
            wr_be32(ex_hdr + 8, 0u);
            std::fwrite(ex_hdr, 1, 12, fp);
            std::fwrite(exif_blob.data(), 1, exif_blob.size(), fp);
        }

        uint64_t cs_box_len = 8ULL + (uint64_t)fout.bitstream.used_size;
        uint8_t cs_hdr[8];
        wr_be32(cs_hdr + 0, (uint32_t)cs_box_len);
        std::memcpy(cs_hdr + 4, "jp2c", 4);
        std::fwrite(cs_hdr, 1, 8, fp);
    }

    size_t nw = std::fwrite(fout.bitstream.buffer, 1, fout.bitstream.used_size, fp);
    return finish_output(fp, nw == fout.bitstream.used_size, tmp_path, path, rm_file, replace_file);
}

static inline bool decode_jxs_file_to_rgb16(
    const std::string& jxs_path, std::vector<uint16_t>& out_rgb16, int& out_H, int& out_W,
    ColorSpaceMode& out_cs, int n_threads
) {
    init_svt_silent_once();
    out_cs = ColorSpaceMode::SRGB;
    FILE* fp = fopen_utf8_rb_io(jxs_path);
    if (!fp) return false;
#ifdef _WIN32
    if (_fseeki64(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
    int64_t flen = _ftelli64(fp);
    if (flen < 16 || (uint64_t)flen > SIZE_MAX) { std::fclose(fp); return false; }
    _fseeki64(fp, 0, SEEK_SET);
#else
    if (fseeko(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
    int64_t flen = (int64_t)ftello(fp);
    if (flen < 16 || (uint64_t)flen > SIZE_MAX) { std::fclose(fp); return false; }
    fseeko(fp, 0, SEEK_SET);
#endif
    std::vector<uint8_t> file_bytes((size_t)flen);
    if (std::fread(file_bytes.data(), 1, file_bytes.size(), fp) != file_bytes.size()) {
        std::fclose(fp); return false;
    }
    std::fclose(fp);

    const uint8_t* cs_ptr = nullptr;
    size_t cs_len = 0;

    if (file_bytes.size() >= 12 && std::memcmp(file_bytes.data() + 4, "JXS ", 4) == 0) {
        size_t pos = 0;
        while (pos + 8 <= file_bytes.size()) {
            uint64_t bsz = rd_u32(file_bytes.data() + pos, true);
            const uint8_t* btyp = file_bytes.data() + pos + 4;
            size_t hdr_len = 8;
            if (bsz == 1 && pos + 16 <= file_bytes.size()) {
                bsz = ((uint64_t)rd_u32(file_bytes.data() + pos + 8, true) << 32) |
                      (uint64_t)rd_u32(file_bytes.data() + pos + 12, true);
                hdr_len = 16;
            } else if (bsz == 0) {
                bsz = file_bytes.size() - pos;
            }
            if (bsz < hdr_len || pos + bsz > file_bytes.size()) break;
            if (std::memcmp(btyp, "colr", 4) == 0 && bsz > hdr_len + 4 &&
                std::memcmp(file_bytes.data() + pos + hdr_len, "prof", 4) == 0) {
                out_cs = ColorSpaceMode::ADOBE_RGB;
            } else if (std::memcmp(btyp, "jp2c", 4) == 0) {
                cs_ptr = file_bytes.data() + pos + hdr_len;
                cs_len = (size_t)(bsz - hdr_len);
                break;
            }
            pos += (size_t)bsz;
        }
    }
    if (!cs_ptr) {
        for (size_t i = 0; i + 4 <= file_bytes.size(); ++i) {
            if (file_bytes[i] == 0xFF && file_bytes[i + 1] == 0x10 &&
                file_bytes[i + 2] == 0xFF && file_bytes[i + 3] == 0x50) {
                cs_ptr = file_bytes.data() + i;
                cs_len = file_bytes.size() - i;
                break;
            }
        }
    }
    if (!cs_ptr || cs_len < 8) return false;

    svt_jpeg_xs_decoder_api_t dec{};
    dec.use_cpu_flags = CPU_FLAGS_ALL;
    dec.verbose = VERBOSE_ERRORS;
    dec.threads_num = (uint32_t)std::max(1, std::min(n_threads, 16));
    dec.packetization_mode = 0;
    dec.proxy_mode = proxy_mode_full;

    svt_jpeg_xs_image_config_t cfg{};
    if (svt_jpeg_xs_decoder_init(SVT_JPEGXS_API_VER_MAJOR, SVT_JPEGXS_API_VER_MINOR, &dec, cs_ptr, cs_len, &cfg) != SvtJxsErrorNone) {
        return false;
    }
    if (cfg.components_num < 3 || cfg.width == 0 || cfg.height == 0) {
        svt_jpeg_xs_decoder_close(&dec); return false;
    }

    out_W = (int)cfg.width;
    out_H = (int)cfg.height;
    const size_t npx = (size_t)out_W * (size_t)out_H;
    std::vector<uint16_t> p0(npx), p1(npx), p2(npx);

    svt_jpeg_xs_frame_t din{};
    din.bitstream.buffer = const_cast<uint8_t*>(cs_ptr);
    din.bitstream.allocation_size = (uint32_t)cs_len;
    din.bitstream.used_size = (uint32_t)cs_len;
    din.image.data_yuv[0] = p0.data();
    din.image.data_yuv[1] = p1.data();
    din.image.data_yuv[2] = p2.data();
    for (int i = 0; i < 3; ++i) {
        din.image.stride[i] = (uint32_t)out_W;
        din.image.alloc_size[i] = (uint32_t)(npx * sizeof(uint16_t));
    }

    SvtJxsErrorType_t err = svt_jpeg_xs_decoder_send_frame(&dec, &din, 1);
    svt_jpeg_xs_frame_t dout{};
    if (err == SvtJxsErrorNone) err = svt_jpeg_xs_decoder_get_frame(&dec, &dout, 1);
    svt_jpeg_xs_decoder_close(&dec);
    if (err != SvtJxsErrorNone) return false;

    uint32_t max_in = (1u << cfg.bit_depth) - 1u;
    out_rgb16.resize(npx * 3);
    for (size_t i = 0; i < npx; ++i) {
        out_rgb16[3 * i + 0] = (uint16_t)((std::min<uint32_t>(p0[i], max_in) * 65535u + (max_in / 2u)) / max_in);
        out_rgb16[3 * i + 1] = (uint16_t)((std::min<uint32_t>(p1[i], max_in) * 65535u + (max_in / 2u)) / max_in);
        out_rgb16[3 * i + 2] = (uint16_t)((std::min<uint32_t>(p2[i], max_in) * 65535u + (max_in / 2u)) / max_in);
    }
    return true;
}

// Build Adobe Photoshop Image Resource Block (Tag 34377) naming ExtraSamples Alpha Channels (0x03EE Pascal + 0x0415 Unicode)
static inline std::vector<uint8_t> build_photoshop_alpha_names_8bim(const std::vector<NamedAlphaPlane>& extras) {
    std::vector<uint8_t> irb;
    if (extras.empty()) return irb;

    auto append_8bim = [&](uint16_t res_id, std::span<const uint8_t> pay) {
        irb.push_back('8'); irb.push_back('B'); irb.push_back('I'); irb.push_back('M');
        irb.push_back((uint8_t)(res_id >> 8)); irb.push_back((uint8_t)(res_id & 0xFFu));
        irb.push_back(0); irb.push_back(0);
        uint32_t sz = (uint32_t)pay.size();
        irb.push_back((uint8_t)(sz >> 24)); irb.push_back((uint8_t)((sz >> 16) & 0xFFu));
        irb.push_back((uint8_t)((sz >> 8) & 0xFFu)); irb.push_back((uint8_t)(sz & 0xFFu));
        irb.insert(irb.end(), pay.begin(), pay.end());
        if (sz & 1u) irb.push_back(0);
    };

    std::vector<uint8_t> p_pay;
    for (const auto& ex : extras) {
        size_t ln = std::min<size_t>(255, ex.name.size());
        p_pay.push_back((uint8_t)ln);
        for (size_t i = 0; i < ln; ++i) p_pay.push_back((uint8_t)ex.name[i]);
    }
    append_8bim(0x03EE, p_pay);

    std::vector<uint8_t> u_pay;
    for (const auto& ex : extras) {
        std::u16string utf16;
        for (size_t i = 0; i < ex.name.size();) {
            uint32_t cp = (uint8_t)ex.name[i++];
            int tails = 0;
            uint32_t minimum = 0;
            if (cp >= 0xc2 && cp <= 0xdf) { cp &= 0x1f; tails = 1; minimum = 0x80; }
            else if (cp >= 0xe0 && cp <= 0xef) { cp &= 0x0f; tails = 2; minimum = 0x800; }
            else if (cp >= 0xf0 && cp <= 0xf4) { cp &= 0x07; tails = 3; minimum = 0x10000; }
            else if (cp >= 0x80) return {};
            if (ex.name.size() - i < (size_t)tails) return {};
            for (int t = 0; t < tails; ++t) {
                const uint8_t b = (uint8_t)ex.name[i++];
                if ((b & 0xc0) != 0x80) return {};
                cp = (cp << 6) | (b & 0x3f);
            }
            if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return {};
            if (cp > 0xffff) {
                cp -= 0x10000;
                utf16.push_back((char16_t)(0xd800 + (cp >> 10)));
                utf16.push_back((char16_t)(0xdc00 + (cp & 0x3ff)));
            } else {
                utf16.push_back((char16_t)cp);
            }
        }
        if (utf16.size() > (UINT32_MAX - 4ULL) / 2) return {};
        uint32_t ln = (uint32_t)utf16.size();
        u_pay.push_back((uint8_t)(ln >> 24)); u_pay.push_back((uint8_t)((ln >> 16) & 0xFFu));
        u_pay.push_back((uint8_t)((ln >> 8) & 0xFFu)); u_pay.push_back((uint8_t)(ln & 0xFFu));
        for (char16_t ch : utf16) { u_pay.push_back((uint8_t)(ch >> 8)); u_pay.push_back((uint8_t)ch); }
    }
    append_8bim(0x0415, u_pay);
    return irb;
}

// ---------------------------------------------------------------------------
// 3. 16-bit Lossless Deflate & Raw TIFF Writer (+ Named Auxiliary Channels + ICC + Exif/GPS)
// ---------------------------------------------------------------------------
#if HERAW_AVX512_ENABLED
__attribute__((target("avx512f,avx512bw,avx512vl")))
static inline int tiff_pred2_rgb16_avx512(const uint16_t* src_rgb, uint16_t* dst, int c_start, int n_s) {
    int c = c_start;
    for (; c + 32 <= n_s; c += 32) {
        const __m512i cur = _mm512_loadu_si512(src_rgb + c);
        const __m512i prv = _mm512_loadu_si512(src_rgb + c - 3);
        _mm512_storeu_si512(dst + c, _mm512_sub_epi16(cur, prv));
    }
    return c;
}

__attribute__((target("avx512f,avx512bw,avx512cd,avx512vl")))
static inline int sof3_row_diffs_cats_avx512(
    const uint16_t* __restrict jrow_cur, const uint16_t* __restrict jrow_prev,
    int16_t* __restrict drow, uint8_t* __restrict crow, uint64_t freq[18],
    int idx_start, int stride_s, int comp, int bits_P
) {
    const __m512i c32 = _mm512_set1_epi32(32);
    int idx = idx_start;
    if (jrow_prev == nullptr) {
        for (; idx + 16 <= stride_s; idx += 16) {
            const __m512i cur = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(jrow_cur + idx)));
            const __m512i prv = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(jrow_cur + idx - comp)));
            __m512i d32 = _mm512_sub_epi32(cur, prv);
            if (bits_P == 16) d32 = _mm512_srai_epi32(_mm512_slli_epi32(d32, 16), 16);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(drow + idx), _mm512_cvtepi32_epi16(d32));
            const __m512i cat32 = _mm512_sub_epi32(c32, _mm512_lzcnt_epi32(_mm512_abs_epi32(d32)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(crow + idx), _mm512_cvtepi32_epi8(cat32));
            for (int k = 0; k < 16; ++k) ++freq[crow[idx + k]];
        }
    } else {
        for (; idx + 16 <= stride_s; idx += 16) {
            const __m512i cur = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(jrow_cur + idx)));
            const __m512i lft = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(jrow_cur + idx - comp)));
            const __m512i upv = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(jrow_prev + idx)));
            const __m512i prd = _mm512_srli_epi32(_mm512_add_epi32(lft, upv), 1);
            __m512i d32 = _mm512_sub_epi32(cur, prd);
            if (bits_P == 16) d32 = _mm512_srai_epi32(_mm512_slli_epi32(d32, 16), 16);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(drow + idx), _mm512_cvtepi32_epi16(d32));
            const __m512i cat32 = _mm512_sub_epi32(c32, _mm512_lzcnt_epi32(_mm512_abs_epi32(d32)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(crow + idx), _mm512_cvtepi32_epi8(cat32));
            for (int k = 0; k < 16; ++k) ++freq[crow[idx + k]];
        }
    }
    return idx;
}
#endif
template <typename ParFn>
static bool write_tiff16_rgb_with_alphas(
    const std::string& path, const uint16_t* rgb_u16,
    const std::vector<NamedAlphaPlane>& extra_planes,
    int H, int W, bool compress_deflate, ColorSpaceMode cs_mode,
    const ExifBundle& src_ex, const std::string& sw_stamp, int n_threads,
    ParFn&& par_rows, FILE* (*open_wb)(const std::string&),
    void (*rm_file)(const std::string&), bool (*replace_file)(const std::string&, const std::string&),
    bool hq_visual_lossy = false, double sig_eff_sq = 0.0, double g_eff = 0.0,
    const std::function<void(int, int, uint16_t*)>& row_gen = nullptr
) {
    if (hq_visual_lossy) compress_deflate = true;
    const bool use_row_gen = compress_deflate && bool(row_gen);
    if ((!rgb_u16 && !use_row_gen) || H <= 0 || W <= 0 || extra_planes.size() > UINT16_MAX - 3u ||
        !open_wb || !rm_file || !replace_file) return false;
    const int n_extra = (int)extra_planes.size();
    const int spp = 3 + n_extra;
    const uint64_t row_bytes = uint64_t(W) * spp * 2;
    if (W > INT_MAX / spp || row_bytes > UINT32_MAX / 32ULL ||
        uint64_t(H) > SIZE_MAX / row_bytes) return false;
    const uint64_t strip_bytes = row_bytes * std::min(H, 32);
    // compressBound's expansion must also fit zlib's 32-bit uLong on Windows.
    if (compress_deflate && strip_bytes + (strip_bytes >> 12) + (strip_bytes >> 14) +
        (strip_bytes >> 25) + 13 > UINT32_MAX) return false;
    if (!compress_deflate && row_bytes * H > UINT32_MAX - 8ULL) return false;
    const int rows_per_strip = compress_deflate ? 32 : H;
    const int n_strips = 1 + (H - 1) / rows_per_strip;

    std::vector<uint16_t> q_g, q_rb, tube_g, tube_rb;
    if (hq_visual_lossy) {
        q_g.resize(65536); q_rb.resize(65536);
        tube_g.resize(65536); tube_rb.resize(65536);
        const double s2_use = (sig_eff_sq > 1e-12) ? sig_eff_sq : 2.5e-7;
        const double ge_use = (g_eff > 1e-9) ? g_eff : 4.5e-5;
        const bool is_adobe = (cs_mode == ColorSpaceMode::ADOBE_RGB);
        q_g[0] = q_rb[0] = 0; tube_g[0] = tube_rb[0] = 0;
        q_g[65535] = q_rb[65535] = 65535; tube_g[65535] = tube_rb[65535] = 0;
        for (int i = 1; i < 65535; ++i) {
            const double s = double(i) / 65535.0;
            double u = 0.0, ds_du = 1.0;
            if (is_adobe) {
                u = std::pow(s, 563.0 / 256.0);
                ds_du = (256.0 / 563.0) * std::pow(std::max(1e-7, u), -307.0 / 563.0);
            } else if (s <= 0.04045) {
                u = s / 12.92;
                ds_du = 12.92;
            } else {
                u = std::pow((s + 0.055) / 1.055, 2.4);
                ds_du = (1.055 / 2.4) * std::pow(std::max(1e-7, u), -1.4 / 2.4);
            }
            const double sig_code = 65535.0 * ds_du * std::sqrt(s2_use + ge_use * u);
            const double sh_t = std::max(0.0, std::min(1.0, (s - 0.025) / 0.055));
            const int max_g = 16 + int(48.0 * sh_t); // 12-bit deep-shadow protection (<=16), up to 64 in mid/high
            const double tgt = std::max(16.0, std::min(double(max_g), 1.15 * sig_code));
            const int st_g = static_cast<int>(std::bit_floor(
                static_cast<uint32_t>(std::clamp(int(tgt), 16, 64))));
            const int max_rb = (s < 0.04) ? 32 : 128;
            const int st_rb = std::min(max_rb, st_g << 1);
            auto q_step = [](int v, int st) -> uint16_t {
                const int q = (v + (st >> 1)) & ~(st - 1);
                return (uint16_t)std::max(0, std::min(65535, q));
            };
            q_g[i] = q_step(i, st_g);
            q_rb[i] = q_step(i, st_rb);
            tube_g[i] = (uint16_t)(st_g - (st_g >> 3));
            tube_rb[i] = (uint16_t)(st_rb - (st_rb >> 3));
        }
    }

    struct CompStrip {
        std::unique_ptr<uint8_t[]> data;
        size_t size = 0;
    };
    struct StripWorkerCtx {
        z_stream zs{};
        bool zs_ready = false;
        bool zs_ok = false;
        std::atomic<bool> in_use{false};
        std::vector<uint16_t> row_inter;
        std::vector<uint16_t> pred_buf;
        std::vector<uint16_t> gen_buf;
        void ensure_z(int level) {
            if (!zs_ready) {
                zs_ready = true;
                zs_ok = (deflateInit(&zs, level) == Z_OK);
            } else if (zs_ok) {
                zs_ok = (deflateReset(&zs) == Z_OK);
            }
        }
        ~StripWorkerCtx() {
            if (zs_ready) deflateEnd(&zs);
        }
    };
    std::vector<CompStrip> comp_strips;
    if (compress_deflate) {
        comp_strips.resize(n_strips);
        std::atomic<bool> ok{true};
        const int strip_chunk = 1;
        const int z_level = hq_visual_lossy ? 4 : 1;
        const size_t n_slots = std::max<size_t>(4, std::max<size_t>((size_t)n_threads + 4, 64));
        std::vector<std::unique_ptr<StripWorkerCtx>> ctxs(n_slots);
        for (size_t i = 0; i < n_slots; ++i) ctxs[i] = std::make_unique<StripWorkerCtx>();
        par_rows(n_strips, n_threads, [&](int s0, int s1, int tid) {
            size_t slot = size_t(tid >= 0 ? tid : 0) % n_slots;
            for (size_t k = 0;; ++k) {
                if (!ctxs[slot]->in_use.exchange(true, std::memory_order_acquire)) break;
                slot = (slot + 1) % n_slots;
                if (k >= n_slots) std::this_thread::yield();
            }
            struct SlotGuard {
                std::atomic<bool>& f;
                ~SlotGuard() { f.store(false, std::memory_order_release); }
            } slot_guard{ctxs[slot]->in_use};
            StripWorkerCtx& ctx = *ctxs[slot];
            if (n_extra > 0 && ctx.row_inter.size() < (size_t)W * spp) ctx.row_inter.resize((size_t)W * spp);
            if (ctx.pred_buf.size() < (size_t)rows_per_strip * W * spp) ctx.pred_buf.resize((size_t)rows_per_strip * W * spp);
            if (use_row_gen && ctx.gen_buf.size() < (size_t)rows_per_strip * W * 3) ctx.gen_buf.resize((size_t)rows_per_strip * W * 3);
            for (int s = s0; s < s1; ++s) {
                if (!ok.load(std::memory_order_relaxed)) return;
                int r_beg = s * rows_per_strip;
                int r_end = r_beg + std::min(H - r_beg, rows_per_strip);
                int sh = r_end - r_beg;
                if (use_row_gen) row_gen(r_beg, r_end, ctx.gen_buf.data());
                const uint16_t* strip_src_base = use_row_gen ? ctx.gen_buf.data() : (rgb_u16 + (size_t)r_beg * W * 3);
                for (int r = r_beg; r < r_end; ++r) {
                    const uint16_t* src_rgb = strip_src_base + (size_t)(r - r_beg) * W * 3;
                    uint16_t* dst = ctx.pred_buf.data() + (size_t)(r - r_beg) * W * spp;
                    if (hq_visual_lossy && n_extra == 0) {
                        uint16_t prev[3] = {q_rb[src_rgb[0]], q_g[src_rgb[1]], q_rb[src_rgb[2]]};
                        dst[0] = prev[0]; dst[1] = prev[1]; dst[2] = prev[2];
                        const uint16_t* __restrict qg = q_g.data();
                        const uint16_t* __restrict qrb = q_rb.data();
                        const uint16_t* __restrict tg = tube_g.data();
                        const uint16_t* __restrict trb = tube_rb.data();
                        for (int x = 1; x < W; ++x) {
                            const uint16_t vr = src_rgb[x * 3 + 0];
                            const uint16_t vg = src_rgb[x * 3 + 1];
                            const uint16_t vb = src_rgb[x * 3 + 2];
                            if (std::abs(int(vr) - int(prev[0])) <= int(trb[vr])) dst[x * 3 + 0] = 0u;
                            else { const uint16_t q = qrb[vr]; dst[x * 3 + 0] = (uint16_t)(q - prev[0]); prev[0] = q; }
                            if (std::abs(int(vg) - int(prev[1])) <= int(tg[vg])) dst[x * 3 + 1] = 0u;
                            else { const uint16_t q = qg[vg]; dst[x * 3 + 1] = (uint16_t)(q - prev[1]); prev[1] = q; }
                            if (std::abs(int(vb) - int(prev[2])) <= int(trb[vb])) dst[x * 3 + 2] = 0u;
                            else { const uint16_t q = qrb[vb]; dst[x * 3 + 2] = (uint16_t)(q - prev[2]); prev[2] = q; }
                        }
                    } else if (n_extra == 0) {
                        dst[0] = src_rgb[0]; dst[1] = src_rgb[1]; dst[2] = src_rgb[2];
                        int c = 3;
                        const int n_s = W * 3;
#if defined(__AVX2__)
#if HERAW_AVX512_ENABLED
                        if (heraw_cache::use_avx512() && c + 32 <= n_s) {
                            c = tiff_pred2_rgb16_avx512(src_rgb, dst, c, n_s);
                        }
#endif
                        for (; c + 16 <= n_s; c += 16) {
                            const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_rgb + c));
                            const __m256i prv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_rgb + c - 3));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), _mm256_sub_epi16(cur, prv));
                        }
#elif defined(__aarch64__)
                        for (; c + 8 <= n_s; c += 8) {
                            vst1q_u16(dst + c, vsubq_u16(vld1q_u16(src_rgb + c), vld1q_u16(src_rgb + c - 3)));
                        }
#endif
                        for (; c < n_s; ++c) dst[c] = (uint16_t)(src_rgb[c] - src_rgb[c - 3]);
                    } else {
                        uint16_t prev[3] = {0, 0, 0};
                        for (int x = 0; x < W; ++x) {
                            if (hq_visual_lossy) {
                                const uint16_t vr = src_rgb[x * 3 + 0], vg = src_rgb[x * 3 + 1], vb = src_rgb[x * 3 + 2];
                                if (x == 0) {
                                    prev[0] = q_rb[vr]; prev[1] = q_g[vg]; prev[2] = q_rb[vb];
                                } else {
                                    if (std::abs(int(vr) - int(prev[0])) > int(tube_rb[vr])) prev[0] = q_rb[vr];
                                    if (std::abs(int(vg) - int(prev[1])) > int(tube_g[vg]))  prev[1] = q_g[vg];
                                    if (std::abs(int(vb) - int(prev[2])) > int(tube_rb[vb])) prev[2] = q_rb[vb];
                                }
                                ctx.row_inter[(size_t)x * spp + 0] = prev[0];
                                ctx.row_inter[(size_t)x * spp + 1] = prev[1];
                                ctx.row_inter[(size_t)x * spp + 2] = prev[2];
                            } else {
                                ctx.row_inter[(size_t)x * spp + 0] = src_rgb[x * 3 + 0];
                                ctx.row_inter[(size_t)x * spp + 1] = src_rgb[x * 3 + 1];
                                ctx.row_inter[(size_t)x * spp + 2] = src_rgb[x * 3 + 2];
                            }
                            size_t px = (size_t)r * W + x;
                            for (int k = 0; k < n_extra; ++k) {
                                const auto& plane = extra_planes[k];
                                ctx.row_inter[(size_t)x * spp + 3 + k] = plane.data ? plane.data[px]
                                    : (plane.sample ? plane.sample(r, x) : 0u);
                            }
                        }
                        for (int c = 0; c < spp; ++c) dst[c] = ctx.row_inter[c];
                        for (int c = spp; c < W * spp; ++c) dst[c] = (uint16_t)(ctx.row_inter[c] - ctx.row_inter[c - spp]);
                    }
                }
                uLong src_bytes = (uLong)((size_t)sh * W * spp * 2);
                uLong dst_bound = compressBound(src_bytes);
                comp_strips[s].data.reset(new uint8_t[dst_bound]);
                ctx.ensure_z(z_level);
                if (!ctx.zs_ok) { ok.store(false); return; }
                ctx.zs.next_in = reinterpret_cast<Bytef*>(ctx.pred_buf.data());
                ctx.zs.avail_in = (uInt)src_bytes;
                ctx.zs.next_out = reinterpret_cast<Bytef*>(comp_strips[s].data.get());
                ctx.zs.avail_out = (uInt)dst_bound;
                if (deflate(&ctx.zs, Z_FINISH) != Z_STREAM_END) {
                    ok.store(false); return;
                }
                comp_strips[s].size = size_t(ctx.zs.total_out);
            }
        }, strip_chunk);
        if (!ok.load()) return false;
    }

    std::vector<RawTagItem> ifd0 = src_ex.ifd0_keep;
    upsert_tag(ifd0, make_u32_tag(256, (uint32_t)W));
    upsert_tag(ifd0, make_u32_tag(257, (uint32_t)H));
    {
        RawTagItem bps{258, 3, (uint32_t)spp, std::vector<uint8_t>((size_t)spp * 2)};
        for (int c = 0; c < spp; ++c) wr_le16(bps.data.data() + c * 2, 16);
        upsert_tag(ifd0, std::move(bps));
    }
    upsert_tag(ifd0, make_u16_tag(259, compress_deflate ? 8u : 1u));
    upsert_tag(ifd0, make_u16_tag(262, 2u));
    upsert_tag(ifd0, make_u16_tag(274, 1u));
    upsert_tag(ifd0, make_u16_tag(277, (uint16_t)spp));
    upsert_tag(ifd0, make_u32_tag(278, (uint32_t)rows_per_strip));
    upsert_tag(ifd0, make_u16_tag(284, 1u));
    if (compress_deflate) upsert_tag(ifd0, make_u16_tag(317, 2u));
    if (n_extra > 0) {
        RawTagItem es{338, 3, (uint32_t)n_extra, std::vector<uint8_t>((size_t)n_extra * 2, 0)};
        for (int k = 0; k < n_extra; ++k) wr_le16(es.data.data() + k * 2, 0u);
        upsert_tag(ifd0, std::move(es));
        std::vector<uint8_t> ps_irb = build_photoshop_alpha_names_8bim(extra_planes);
        if (ps_irb.empty()) return false;
        upsert_tag(ifd0, RawTagItem{34377, 1, (uint32_t)ps_irb.size(), std::move(ps_irb)});
    }
    upsert_software_tags(ifd0, src_ex, sw_stamp);

    if (cs_mode == ColorSpaceMode::ADOBE_RGB) {
        upsert_tag(ifd0, RawTagItem{34675, 7, (uint32_t)kAdobeRgbIccProfile.size(),
            std::vector<uint8_t>(kAdobeRgbIccProfile.begin(), kAdobeRgbIccProfile.end())});
    }

    upsert_tag(ifd0, RawTagItem{273, 4, (uint32_t)n_strips, std::vector<uint8_t>((size_t)n_strips * 4, 0)});
    upsert_tag(ifd0, RawTagItem{279, 4, (uint32_t)n_strips, std::vector<uint8_t>((size_t)n_strips * 4, 0)});

    std::vector<RawTagItem> exif_tags = src_ex.exif_keep;
    upsert_tag(exif_tags, make_u16_tag(40961, (cs_mode == ColorSpaceMode::SRGB) ? 1u : 65535u));
    upsert_tag(exif_tags, make_u32_tag(40962, (uint32_t)W));
    upsert_tag(exif_tags, make_u32_tag(40963, (uint32_t)H));
    bool has_gps = !src_ex.gps_keep.empty();
    upsert_tag(ifd0, make_u32_tag(34665, 0));
    if (has_gps) upsert_tag(ifd0, make_u32_tag(34853, 0));

    std::vector<uint8_t> meta = {'I', 'I', 42, 0, 8, 0, 0, 0};
    uint32_t ifd0_off = append_serialized_ifd(meta, ifd0);
    uint32_t exif_sub_off = append_serialized_ifd(meta, exif_tags);
    uint32_t gps_sub_off = has_gps ? append_serialized_ifd(meta, src_ex.gps_keep) : 0;
    if (!ifd0_off || !exif_sub_off || (has_gps && !gps_sub_off) ||
        meta.size() > UINT32_MAX - 15ULL) return false;
    while (meta.size() & 15u) meta.push_back(0);
    uint32_t data_base = (uint32_t)meta.size();

    std::vector<uint32_t> offs(n_strips), cnts(n_strips);
    uint64_t cur_off = data_base;
    for (int s = 0; s < n_strips; ++s) {
        uint64_t sz = compress_deflate
            ? uint64_t(comp_strips[s].size)
            : uint64_t(std::min(H - s * rows_per_strip, rows_per_strip)) * row_bytes;
        if (sz > UINT32_MAX || cur_off + sz > UINT32_MAX) return false;
        offs[s] = (uint32_t)cur_off;
        cnts[s] = (uint32_t)sz;
        cur_off += sz;
    }

    uint16_t n0 = rd_u16(meta.data() + ifd0_off, false);
    for (uint16_t i = 0; i < n0; ++i) {
        uint8_t* ep = meta.data() + ifd0_off + 2u + (size_t)i * 12u;
        uint16_t tg = rd_u16(ep, false);
        if (tg == 34665) wr_le32(ep + 8, exif_sub_off);
        else if (tg == 34853 && has_gps) wr_le32(ep + 8, gps_sub_off);
        else if (tg == 273) {
            if (n_strips == 1) wr_le32(ep + 8, offs[0]);
            else {
                uint32_t tbl_off = rd_u32(ep + 8, false);
                for (int s = 0; s < n_strips; ++s) wr_le32(meta.data() + tbl_off + 4 * s, offs[s]);
            }
        } else if (tg == 279) {
            if (n_strips == 1) wr_le32(ep + 8, cnts[0]);
            else {
                uint32_t tbl_off = rd_u32(ep + 8, false);
                for (int s = 0; s < n_strips; ++s) wr_le32(meta.data() + tbl_off + 4 * s, cnts[s]);
            }
        }
    }

    std::string tmp_path = path + ".tmp";
    FILE* fp = open_wb(tmp_path);
    if (!fp) return false;
    bool write_ok = true;
#if !defined(_WIN32)
    if (compress_deflate && cur_off >= (64ULL << 20)) {
        const int fd = ::fileno(fp);
        auto pwrite_all = [&](const uint8_t* ptr, size_t len, uint64_t off) -> bool {
            size_t done = 0;
            while (done < len) {
                const ssize_t w = ::pwrite(fd, ptr + done, len - done, static_cast<off_t>(off + done));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (w == 0) return false;
                done += size_t(w);
            }
            return true;
        };
        if (fd < 0 || std::fflush(fp) != 0 || !pwrite_all(meta.data(), meta.size(), 0ULL)) {
            write_ok = false;
        } else {
            const int pw_nt = std::max(1, std::min(n_threads, 4));
            if (pw_nt <= 1) {
                for (int s = 0; s < n_strips; ++s) {
                    if (!pwrite_all(comp_strips[s].data.get(), comp_strips[s].size, offs[s])) {
                        write_ok = false; break;
                    }
                }
            } else {
                std::atomic<bool> pw_ok{true};
                par_rows(n_strips, pw_nt, [&](int s0, int s1, int) {
                    for (int s = s0; s < s1; ++s) {
                        if (!pw_ok.load(std::memory_order_relaxed)) return;
                        if (!pwrite_all(comp_strips[s].data.get(), comp_strips[s].size, offs[s])) {
                            pw_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }, 1);
                if (!pw_ok.load()) write_ok = false;
            }
        }
        return finish_output(fp, write_ok, tmp_path, path, rm_file, replace_file);
    }
#endif
    std::setvbuf(fp, nullptr, _IOFBF, 4 * 1024 * 1024);
    write_ok = std::fwrite(meta.data(), 1, meta.size(), fp) == meta.size();
    if (compress_deflate) {
        for (int s = 0; s < n_strips; ++s) {
            if (std::fwrite(comp_strips[s].data.get(), 1, comp_strips[s].size, fp) != comp_strips[s].size) {
                write_ok = false; break;
            }
        }
    } else if (n_extra == 0) {
        size_t nel = (size_t)H * (size_t)W * 3ULL;
        if (std::fwrite(rgb_u16, sizeof(uint16_t), nel, fp) != nel) write_ok = false;
    } else {
        std::vector<uint16_t> row_inter((size_t)W * spp);
        for (int r = 0; r < H; ++r) {
            const uint16_t* src_rgb = rgb_u16 + (size_t)r * W * 3;
            for (int x = 0; x < W; ++x) {
                row_inter[(size_t)x * spp + 0] = src_rgb[x * 3 + 0];
                row_inter[(size_t)x * spp + 1] = src_rgb[x * 3 + 1];
                row_inter[(size_t)x * spp + 2] = src_rgb[x * 3 + 2];
                size_t px = (size_t)r * W + x;
                for (int k = 0; k < n_extra; ++k) {
                    const auto& plane = extra_planes[k];
                    row_inter[(size_t)x * spp + 3 + k] = plane.data ? plane.data[px]
                        : (plane.sample ? plane.sample(r, x) : 0u);
                }
            }
            if (std::fwrite(row_inter.data(), sizeof(uint16_t), (size_t)W * spp, fp) != (size_t)W * spp) { write_ok = false; break; }
        }
    }
    return finish_output(fp, write_ok, tmp_path, path, rm_file, replace_file);
}

template <typename ParFn>
static bool write_tiff16_rgb_ex(
    const std::string& path, const uint16_t* rgb_u16, int H, int W,
    bool compress_deflate, ColorSpaceMode cs_mode,
    const ExifBundle& src_ex, const std::string& sw_stamp, int n_threads,
    ParFn&& par_rows, FILE* (*open_wb)(const std::string&),
    void (*rm_file)(const std::string&), bool (*replace_file)(const std::string&, const std::string&),
    bool hq_visual_lossy = false, double sig_eff_sq = 0.0, double g_eff = 0.0
) {
    std::vector<NamedAlphaPlane> none;
    return write_tiff16_rgb_with_alphas(path, rgb_u16, none, H, W, compress_deflate, cs_mode,
                                        src_ex, sw_stamp, n_threads, std::forward<ParFn>(par_rows),
                                        open_wb, rm_file, replace_file, hq_visual_lossy, sig_eff_sq, g_eff);
}

// ---------------------------------------------------------------------------
// 4. Official DNG 1.4 RGGB Writer:
//    - DNG_LOSSLESS: Tiled 256x256 ISO/IEC 10918-1 Lossless JPEG (Compression=7 SOF3 16-bit)
//    - DNG_LINEAR  : Camera-linear RGB16, tiled 3-component lossless JPEG SOF3
//    - DNG_HQ      : Visually-Lossless 14-bit Perceptual Companded LUT (Tag 50712 -> 16-bit) + SOF3
//    - DNG_FP16    : HDR Visually-Lossless 16-bit IEEE Half-Float + Predictor=34894 + Deflate
//    - DNG_RAW     : Uncompressed 16-bit strips (Compression=1)
// ---------------------------------------------------------------------------
static inline uint16_t f32_to_f16_signed_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    if (!std::isfinite(f)) return std::isnan(f) ? (uint16_t)(sign | 0x7E00u) : (uint16_t)(sign | 0x7C00u);
    const float af = std::fabs(f);
    if (af >= 65504.0f) return (uint16_t)(sign | 0x7BFFu);
    const uint32_t au = u & 0x7FFFFFFFu;
    int exp = (int)((au >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = au & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
        return (uint16_t)(sign | half_m);
    }
    uint32_t round_m = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (round_m >= 0x800000u) {
        round_m = 0;
        ++exp;
        if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | (exp << 10) | (round_m >> 13));
}

static inline uint16_t f32_to_f16_bits(float f) noexcept {
    if (!std::isfinite(f)) return std::isnan(f) ? 0x7E00u : (f > 0.0f ? 0x7BFFu : 0u);
    if (f <= 0.0f) return 0u;
    return f32_to_f16_signed_bits(f);
}

// Interleaved ISO/IEC 10918-1 SOF3, PSV=7, shared canonical DC Huffman table.
// JPEG width is pixels per component; stride is width * Components samples.
template<int Components>
static void encode_ljpeg_sof3_tile(
    const uint16_t* tile_u16, int jh_high, int jw, int bits_P, std::vector<uint8_t>& out_jpeg
) {
    static_assert(Components == 2 || Components == 3, "SOF3 CFA/RGB component count");
    const int stride_s = jw * Components;
    const int n_syms = bits_P + 1;  // 0..P

    const size_t total_samples = (size_t)jh_high * stride_s;
    static thread_local std::vector<int16_t> diffs;
    static thread_local std::vector<uint8_t> cats;
    static thread_local std::vector<uint8_t> scan_buf;
    diffs.resize(total_samples);
    cats.resize(total_samples);
    uint64_t freq[18] = {0};
    int32_t vpred[Components];
    for (int c = 0; c < Components; ++c) vpred[c] = 1 << (bits_P - 1);

    auto diff_cat = [](int32_t d) noexcept -> uint8_t {
        const uint32_t m = static_cast<uint32_t>(d >> 31);
        const uint32_t a = (static_cast<uint32_t>(d) ^ m) - m;
        return static_cast<uint8_t>(std::bit_width(a));
    };

    for (int jr = 0; jr < jh_high; ++jr) {
        const uint16_t* __restrict jrow_cur  = tile_u16 + (size_t)jr * stride_s;
        int16_t* __restrict drow = diffs.data() + (size_t)jr * stride_s;
        uint8_t* __restrict crow = cats.data() + (size_t)jr * stride_s;

        if (jw > 0) {
            for (int c = 0; c < Components; ++c) {
                int32_t val = (int32_t)jrow_cur[c];
                int32_t d = val - vpred[c];
                vpred[c] = val;
                if (bits_P == 16) d = (int32_t)(int16_t)(uint16_t)d;
                uint8_t cat = diff_cat(d);
                drow[c] = (int16_t)d;
                crow[c] = cat;
                ++freq[cat];
            }
        }
        if (jr == 0) {
            int idx = Components;
#if HERAW_AVX512_ENABLED
            if (heraw_cache::use_avx512() && idx + 16 <= stride_s) {
                idx = sof3_row_diffs_cats_avx512(jrow_cur, nullptr, drow, crow, freq, idx, stride_s, Components, bits_P);
            }
#endif
            for (; idx < stride_s; ++idx) {
                int32_t d = (int32_t)jrow_cur[idx] - (int32_t)jrow_cur[idx - Components];
                if (bits_P == 16) d = (int32_t)(int16_t)(uint16_t)d;
                uint8_t cat = diff_cat(d);
                drow[idx] = (int16_t)d;
                crow[idx] = cat;
                ++freq[cat];
            }
        } else {
            const uint16_t* __restrict jrow_prev = jrow_cur - stride_s;
            int idx = Components;
#if HERAW_AVX512_ENABLED
            if (heraw_cache::use_avx512() && idx + 16 <= stride_s) {
                idx = sof3_row_diffs_cats_avx512(jrow_cur, jrow_prev, drow, crow, freq, idx, stride_s, Components, bits_P);
            }
#endif
            for (; idx < stride_s; ++idx) {
                int32_t pred = ((int32_t)jrow_cur[idx - Components] + (int32_t)jrow_prev[idx]) >> 1;
                int32_t d = (int32_t)jrow_cur[idx] - pred;
                if (bits_P == 16) d = (int32_t)(int16_t)(uint16_t)d;
                uint8_t cat = diff_cat(d);
                drow[idx] = (int16_t)d;
                crow[idx] = cat;
                ++freq[cat];
            }
        }
    }

    // Build length-limited (<= 15 bits, Kraft sum <= 32767 so all-1s code is never assigned) Huffman table
    int code_len[18] = {0};
    {
        struct HNode { uint64_t w; int sym; int l; int r; };
        std::vector<HNode> nodes;
        auto cmp = [&](int a, int b) { return nodes[a].w > nodes[b].w; };
        std::priority_queue<int, std::vector<int>, decltype(cmp)> pq(cmp);
        for (int s = 0; s < n_syms; ++s) {
            if (freq[s] > 0) {
                int id = (int)nodes.size();
                nodes.push_back({freq[s], s, -1, -1});
                pq.push(id);
            }
        }
        // Dummy zero-weight leaf reserves the all-1s branch!
        {
            int id = (int)nodes.size();
            nodes.push_back({0, -2, -1, -1});
            pq.push(id);
        }
        while (pq.size() > 1) {
            int a = pq.top(); pq.pop();
            int b = pq.top(); pq.pop();
            int p = (int)nodes.size();
            nodes.push_back({nodes[a].w + nodes[b].w, -1, a, b});
            pq.push(p);
        }
        int root = pq.top();
        auto walk = [&](auto& self, int u, int depth) -> void {
            if (nodes[u].l < 0 && nodes[u].r < 0) {
                if (nodes[u].sym >= 0) code_len[nodes[u].sym] = std::max(1, std::min(15, depth));
                return;
            }
            if (nodes[u].l >= 0) self(self, nodes[u].l, depth + 1);
            if (nodes[u].r >= 0) self(self, nodes[u].r, depth + 1);
        };
        walk(walk, root, 0);

        // Enforce strict Kraft sum <= 32767 at max length 15
        auto kraft15 = [&]() {
            uint32_t k = 0;
            for (int s = 0; s < n_syms; ++s) if (code_len[s] > 0) k += (1u << (15 - code_len[s]));
            return k;
        };
        while (kraft15() > 32767u) {
            int pick = -1;
            for (int s = 0; s < n_syms; ++s) {
                if (code_len[s] > 0 && code_len[s] < 15) {
                    if (pick < 0 || code_len[s] > code_len[pick] ||
                        (code_len[s] == code_len[pick] && freq[s] < freq[pick])) {
                        pick = s;
                    }
                }
            }
            if (pick < 0) break;
            ++code_len[pick];
        }
    }

    uint8_t bits_cnt[17] = {0};
    std::vector<uint8_t> huffval;
    uint16_t huff_code[18] = {0};
    for (int len = 1; len <= 15; ++len) {
        for (int s = 0; s < n_syms; ++s) {
            if (code_len[s] == len) {
                ++bits_cnt[len];
                huffval.push_back((uint8_t)s);
            }
        }
    }
    {
        uint16_t code = 0;
        size_t idx = 0;
        for (int len = 1; len <= 15; ++len) {
            for (int k = 0; k < bits_cnt[len]; ++k) {
                int sym = huffval[idx++];
                huff_code[sym] = code++;
            }
            code <<= 1;
        }
    }

    scan_buf.resize(total_samples * 8 + 128);
    uint8_t* __restrict out_p = scan_buf.data();
    auto put_u8 = [&](uint8_t b) { *out_p++ = b; };
    auto put_be16 = [&](uint16_t v) { *out_p++ = (uint8_t)(v >> 8); *out_p++ = (uint8_t)(v & 0xFFu); };

    // SOI
    put_u8(0xFF); put_u8(0xD8);
    // DHT (Table class 0, ID 0 shared by all components)
    put_u8(0xFF); put_u8(0xC4);
    put_be16((uint16_t)(2 + 1 + 16 + huffval.size()));
    put_u8(0x00);
    for (int i = 1; i <= 16; ++i) put_u8(bits_cnt[i]);
    for (uint8_t v : huffval) put_u8(v);

    // SOF3 (Lossless Huffman, H=1 V=1 for every component)
    put_u8(0xFF); put_u8(0xC3);
    put_be16(2 + 6 + Components * 3);
    put_u8((uint8_t)bits_P);
    put_be16((uint16_t)jh_high);
    put_be16((uint16_t)jw);
    put_u8(Components);
    for (int c = 0; c < Components; ++c) {
        put_u8((uint8_t)(c + 1)); put_u8(0x11); put_u8(0);
    }

    // SOS (all components using table 0, PSV=7, Se=0, AhAl=0)
    put_u8(0xFF); put_u8(0xDA);
    put_be16(2 + 1 + Components * 2 + 3);
    put_u8(Components);
    for (int c = 0; c < Components; ++c) {
        put_u8((uint8_t)(c + 1)); put_u8(0x00);
    }
    put_u8(7); // 2D Predictor 7 ((Ra + Rb) >> 1)
    put_u8(0);
    put_u8(0);

    // Entropy-coded scan with 0xFF -> 0xFF 0x00 byte stuffing
    uint64_t bit_buf = 0;
    int bit_cnt = 0;
    auto flush_bytes = [&]() {
        while (bit_cnt >= 8) {
            bit_cnt -= 8;
            uint8_t b = (uint8_t)((bit_buf >> bit_cnt) & 0xFFu);
            *out_p++ = b;
            if (b == 0xFFu) *out_p++ = 0x00u;
        }
    };

    const int16_t* __restrict dp = diffs.data();
    const uint8_t* __restrict cp = cats.data();
    for (size_t i = 0; i < total_samples; ++i) {
        int32_t d = dp[i];
        int s = cp[i];
        int cl = code_len[s];
        bit_buf = (bit_buf << cl) | huff_code[s];
        bit_cnt += cl;
        if (s > 0 && s < 16) {
            uint32_t mask = (1u << s) - 1u;
            uint32_t amp = (d > 0) ? (uint32_t)d : ((uint32_t)(d + (int32_t)mask));
            bit_buf = (bit_buf << s) | (amp & mask);
            bit_cnt += s;
        }
        if (bit_cnt >= 32) flush_bytes();
    }
    flush_bytes();
    if (bit_cnt > 0) {
        uint8_t pad = (uint8_t)(((bit_buf << (8 - bit_cnt)) | ((1u << (8 - bit_cnt)) - 1u)) & 0xFFu);
        *out_p++ = pad;
        if (pad == 0xFFu) *out_p++ = 0x00u;
    }

    // EOI
    put_u8(0xFF); put_u8(0xD9);
    out_jpeg.assign(scan_buf.data(), out_p);
}

// Preserve the CFA API and packing: two Bayer rows per two-component JPEG row.
// PSV=7's row-above sample then has the same Bayer phase as the current sample.
static void encode_ljpeg_sof3_tile_2c(
    const uint16_t* tile_u16, int tile_H, int tile_W, int bits_P, std::vector<uint8_t>& out_jpeg
) {
    encode_ljpeg_sof3_tile<2>(tile_u16, tile_H / 2, tile_W, bits_P, out_jpeg);
}

template <typename ParFn>
static bool write_dng14_rggb_ex(
    const std::string& path, const uint16_t* bayer_u16, const float* rgb_2x_lin, int H, int W,
    RawDngMode mode, double sig_eff_sq, double g_eff,
    const std::string& make, const std::string& model,
    const float wb[3], const double cam_xyz[3][3], int flip, double baseline_ev,
    const ExifBundle& src_ex, const std::string& sw_stamp, int n_threads,
    uint16_t (*flip_to_orient)(int), ParFn&& par_rows,
    FILE* (*open_wb)(const std::string&),
    void (*rm_file)(const std::string&), bool (*replace_file)(const std::string&, const std::string&),
    uint16_t black_level_u16 = 0
) {
    const bool is_lin3 = (mode == RawDngMode::DNG_LINEAR);
    if (H <= 0 || W <= 0 || !wb || !cam_xyz || !flip_to_orient ||
        !open_wb || !rm_file || !replace_file) return false;
    switch (mode) {
        case RawDngMode::DNG_LINEAR: if (!rgb_2x_lin) return false; break;
        case RawDngMode::DNG_FP16: if (!rgb_2x_lin && !bayer_u16) return false; break;
        case RawDngMode::DNG_LOSSLESS:
        case RawDngMode::DNG_HQ:
        case RawDngMode::DNG_RAW: if (!bayer_u16) return false; break;
        default: return false;
    }
    const uint64_t pixels = uint64_t(H) * W;
    if (pixels > SIZE_MAX / (3 * sizeof(float)) ||
        (mode == RawDngMode::DNG_RAW && pixels > (UINT32_MAX - 8ULL) / 2)) return false;
    if (!std::isfinite(baseline_ev) || std::fabs(baseline_ev) > INT32_MAX / 1000.0 ||
        !std::isfinite(sig_eff_sq) || sig_eff_sq < 0 ||
        !std::isfinite(g_eff) || g_eff < 0) return false;
    for (int r = 0; r < 3; ++r) {
        if (!std::isfinite(wb[r]) || wb[r] <= 0) return false;
        for (int c = 0; c < 3; ++c)
            if (!std::isfinite(cam_xyz[r][c]) || std::fabs(cam_xyz[r][c]) > INT32_MAX / 10000.0)
                return false;
    }
    const double det = cam_xyz[0][0] * (cam_xyz[1][1] * cam_xyz[2][2] - cam_xyz[1][2] * cam_xyz[2][1])
                     - cam_xyz[0][1] * (cam_xyz[1][0] * cam_xyz[2][2] - cam_xyz[1][2] * cam_xyz[2][0])
                     + cam_xyz[0][2] * (cam_xyz[1][0] * cam_xyz[2][1] - cam_xyz[1][1] * cam_xyz[2][0]);
    if (std::fabs(det) < 1e-12) return false;
    std::vector<RawTagItem> ifd0 = src_ex.ifd0_keep;
    upsert_tag(ifd0, make_u32_tag(254, 0u));
    upsert_tag(ifd0, make_u32_tag(256, (uint32_t)W));
    upsert_tag(ifd0, make_u32_tag(257, (uint32_t)H));
    if (is_lin3) {
        RawTagItem bps{258, 3, 3, std::vector<uint8_t>(6)};
        wr_le16(bps.data.data() + 0, 16); wr_le16(bps.data.data() + 2, 16); wr_le16(bps.data.data() + 4, 16);
        upsert_tag(ifd0, std::move(bps));
        upsert_tag(ifd0, make_u16_tag(262, 34892u)); // Camera-linear RGB, before WB and color conversion.
    } else {
        upsert_tag(ifd0, make_u16_tag(258, 16u));
        upsert_tag(ifd0, make_u16_tag(262, 32803u)); // CFA
    }
    upsert_tag(ifd0, make_ascii_tag(271, make));
    upsert_tag(ifd0, make_ascii_tag(272, model));
    upsert_tag(ifd0, make_u16_tag(274, flip_to_orient(flip)));
    upsert_tag(ifd0, make_u16_tag(277, is_lin3 ? 3u : 1u));
    upsert_tag(ifd0, make_u16_tag(284, 1u));
    const std::string eff_sw_stamp = (mode == RawDngMode::DNG_FP16 && sw_stamp.empty())
        ? std::string("NijiN.LiteBurstSuite " NIJIN_VERSION)
        : sw_stamp;
    upsert_software_tags(ifd0, src_ex, eff_sw_stamp);

    if (!is_lin3) {
        { RawTagItem t{33421, 3, 2, std::vector<uint8_t>(4)}; wr_le16(t.data.data(), 2); wr_le16(t.data.data()+2, 2); upsert_tag(ifd0, t); }
        { RawTagItem t{33422, 1, 4, {0, 1, 1, 2}}; upsert_tag(ifd0, t); }
    }
    { RawTagItem t{50706, 1, 4, {1, 4, 0, 0}}; upsert_tag(ifd0, t); }
    { RawTagItem t{50707, 1, 4, {1, 4, 0, 0}}; upsert_tag(ifd0, t); }
    upsert_tag(ifd0, make_ascii_tag(50708, make + " " + model));
    if (!is_lin3) {
        { RawTagItem t{50710, 1, 3, {0, 1, 2}}; upsert_tag(ifd0, t); }
        upsert_tag(ifd0, make_u16_tag(50711, 1u));
        { RawTagItem t{50713, 3, 2, std::vector<uint8_t>(4)}; wr_le16(t.data.data(), 2); wr_le16(t.data.data()+2, 2); upsert_tag(ifd0, t); }
        RawTagItem bl{50714, 5, 4, std::vector<uint8_t>(32, 0)};
        for (int i = 0; i < 4; ++i) {
            wr_le32(bl.data.data() + i * 8, (uint32_t)black_level_u16);
            wr_le32(bl.data.data() + i * 8 + 4, 1u);
        }
        upsert_tag(ifd0, bl);
        upsert_tag(ifd0, make_u32_tag(50717, (mode == RawDngMode::DNG_FP16) ? 1u : 65535u));
    } else {
        { RawTagItem t{50713, 3, 2, std::vector<uint8_t>(4)}; wr_le16(t.data.data(), 1); wr_le16(t.data.data()+2, 1); upsert_tag(ifd0, t); }
        RawTagItem bl{50714, 5, 3, std::vector<uint8_t>(24, 0)};
        for (int i = 0; i < 3; ++i) {
            wr_le32(bl.data.data() + i * 8, (uint32_t)black_level_u16);
            wr_le32(bl.data.data() + i * 8 + 4, 1u);
        }
        upsert_tag(ifd0, bl);
        RawTagItem wl{50717, 4, 3, std::vector<uint8_t>(12, 0)};
        for (int i = 0; i < 3; ++i) wr_le32(wl.data.data() + i * 4, 65535u);
        upsert_tag(ifd0, wl);
    }
    {
        RawTagItem c_orig{50719, 4, 2, std::vector<uint8_t>(8, 0)};
        wr_le32(c_orig.data.data() + 0, 0u);
        wr_le32(c_orig.data.data() + 4, 0u);
        upsert_tag(ifd0, std::move(c_orig));

        RawTagItem c_size{50720, 4, 2, std::vector<uint8_t>(8, 0)};
        wr_le32(c_size.data.data() + 0, (uint32_t)W);
        wr_le32(c_size.data.data() + 4, (uint32_t)H);
        upsert_tag(ifd0, std::move(c_size));

        RawTagItem act_area{50829, 4, 4, std::vector<uint8_t>(16, 0)};
        wr_le32(act_area.data.data() + 0, 0u);
        wr_le32(act_area.data.data() + 4, 0u);
        wr_le32(act_area.data.data() + 8, (uint32_t)H);
        wr_le32(act_area.data.data() + 12, (uint32_t)W);
        upsert_tag(ifd0, std::move(act_area));
    }
    {
        // LibRaw cam_xyz is XYZ -> camera (D65), exactly DNG ColorMatrix1.
        // Store it directly: WB is represented only by AsShotNeutral.
        RawTagItem cm{50721, 10, 9, std::vector<uint8_t>(72, 0)};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                int32_t num = (int32_t)std::llround(cam_xyz[r][c] * 10000.0);
                int32_t den = 10000;
                int idx = r * 3 + c;
                wr_le32(cm.data.data() + idx * 8 + 0, (uint32_t)num);
                wr_le32(cm.data.data() + idx * 8 + 4, (uint32_t)den);
            }
        }
        upsert_tag(ifd0, cm);
    }
    {
        RawTagItem asn{50728, 5, 3, std::vector<uint8_t>(24, 0)};
        const double min_wb = std::min({double(wb[0]), double(wb[1]), double(wb[2])});
        for (int c = 0; c < 3; ++c) {
            const double n_neutral = min_wb / wb[c];
            const uint32_t num = (uint32_t)std::llround(n_neutral * 100000000.0);
            if (!num) return false;
            wr_le32(asn.data.data() + c * 8 + 0, num);
            wr_le32(asn.data.data() + c * 8 + 4, 100000000u);
        }
        upsert_tag(ifd0, asn);
    }
    {
        RawTagItem bev{50730, 10, 1, std::vector<uint8_t>(8, 0)};
        int32_t num = (int32_t)std::llround(baseline_ev * 1000.0);
        int32_t den = 1000;
        wr_le32(bev.data.data() + 0, (uint32_t)num);
        wr_le32(bev.data.data() + 4, (uint32_t)den);
        upsert_tag(ifd0, bev);
    }
    upsert_tag(ifd0, make_u16_tag(50778, 21u));
    // DNG NoiseProfile (0xc761): Var(x) = S*x + O, x=(sample-black)/(white-black).
    // g_eff is the normalized slope, sig_eff_sq the normalized variance (not sigma
    // or ADU^2). One shared function is legal for all three camera color planes.
    if (sig_eff_sq > 0.0 || g_eff > 0.0) {
        RawTagItem np{51041, 12, 2, std::vector<uint8_t>(16, 0)};
        const double vals[2] = {g_eff, sig_eff_sq};
        for (int i = 0; i < 2; ++i) {
            const uint64_t bits = std::bit_cast<uint64_t>(vals[i]);
            wr_le32(np.data.data() + i * 8, (uint32_t)bits);
            wr_le32(np.data.data() + i * 8 + 4, (uint32_t)(bits >> 32));
        }
        upsert_tag(ifd0, std::move(np));
    }

    std::vector<std::vector<uint8_t>> tile_blobs;
    bool use_tiles = (mode != RawDngMode::DNG_RAW);
    int TW = (!use_tiles || W > 256) ? 256 : std::max(16, ((W / 2) & ~1));
    while (use_tiles && !is_lin3 && W == 4 * TW && TW >= 32) TW /= 2;
    int TH = (!use_tiles || H > 256) ? 256 : std::max(8, ((H / 2) & ~1));
    if (is_lin3) { TW = (TW + 15) & ~15; TH = (TH + 15) & ~15; }
    const int ntx = use_tiles ? (1 + (W - 1) / TW) : 1;
    const int nty = use_tiles ? (1 + (H - 1) / TH) : 1;
    if (uint64_t(ntx) * nty > INT_MAX / 4) return false;
    const int n_chunks = use_tiles ? (ntx * nty) : 1;

    if (mode == RawDngMode::DNG_LOSSLESS || mode == RawDngMode::DNG_HQ) {
        upsert_tag(ifd0, make_u16_tag(259, 7u)); // Compression = 7 (ISO 10918-1 Lossless JPEG SOF3)
        upsert_tag(ifd0, make_u32_tag(322, (uint32_t)TW));
        upsert_tag(ifd0, make_u32_tag(323, (uint32_t)TH));

        // For DNG_HQ: build physics-calibrated Poisson-Gaussian noise-floor perceptual LUT (Tag 50712 -> 0..65535 16-bit)!
        // Steps by 0.85 * sigma_resid(u) so quantization error (<0.25*sigma) is buried below real sensor noise
        // while collapsing random thermal/shot-noise LSB entropy!
        std::vector<uint16_t> enc_lut;
        if (mode == RawDngMode::DNG_HQ) {
            // Keep deep-shadow toe fine around black_level_u16 (E12: preserves signed zero-mean shadow noise
            // when black_level_u16 == 2048!) while scaling highlights with sub-shot-noise sqrt(u) into 14 bits.
            const double s2_base = std::max(4e-8, std::min(2.5e-7, 0.06 * sig_eff_sq));
            const double g_base  = std::max(1.5e-5, 0.11 * g_eff);
            const double ped_f   = static_cast<double>(black_level_u16);
            const double span_f  = std::max(1.0, 65535.0 - ped_f);
            std::vector<uint16_t> dec_lut;
            dec_lut.reserve(4096);
            dec_lut.push_back(0);
            if (black_level_u16 > 0) {
                const double sig_neg = std::sqrt(s2_base);
                const double step_neg = std::max(1.0 / 16383.0, std::min(0.004, 0.55 * sig_neg));
                const double neg_span_norm = ped_f / span_f;
                double v_cur = -neg_span_norm + step_neg;
                while (v_cur < 0.0 && (int)dec_lut.size() < 4096) {
                    uint16_t lin16 = (uint16_t)std::max(1L, std::min<long>((long)black_level_u16 - 1L,
                        std::lround(ped_f + v_cur * span_f)));
                    if (lin16 > dec_lut.back()) dec_lut.push_back(lin16);
                    v_cur += step_neg;
                }
                if (dec_lut.back() < black_level_u16) dec_lut.push_back(black_level_u16);
            }
            double u_cur = 0.0;
            while (u_cur < 1.0 && (int)dec_lut.size() < 16383) {
                double sig_u = std::sqrt(s2_base + g_base * u_cur);
                double step = std::max(1.0 / 16383.0, std::min(0.008, 0.55 * sig_u));
                u_cur += step;
                if (u_cur >= 1.0) break;
                uint16_t lin16 = (uint16_t)std::max(1L, std::min(65534L, std::lround(ped_f + u_cur * span_f)));
                if (lin16 > dec_lut.back()) dec_lut.push_back(lin16);
            }
            dec_lut.push_back(65535u);

            const int n_q = (int)dec_lut.size();
            RawTagItem lin_tbl{50712, 3, (uint32_t)n_q, std::vector<uint8_t>((size_t)n_q * 2)};
            for (int q = 0; q < n_q; ++q) {
                wr_le16(lin_tbl.data.data() + 2 * q, dec_lut[q]);
            }
            upsert_tag(ifd0, std::move(lin_tbl));

            enc_lut.resize(65536);
            int q_cur = 0;
            for (int v = 0; v <= 65535; ++v) {
                while (q_cur + 1 < n_q &&
                       std::abs((int)dec_lut[q_cur + 1] - v) <= std::abs((int)dec_lut[q_cur] - v)) {
                    ++q_cur;
                }
                enc_lut[v] = (uint16_t)q_cur;
            }
        }

        tile_blobs.resize(n_chunks);
        const int bits_P = (mode == RawDngMode::DNG_HQ) ? 14 : 16;
        par_rows(n_chunks, n_threads, [&](int t0, int t1, int) {
            std::vector<uint16_t> tbuf((size_t)TH * TW);
            for (int ti = t0; ti < t1; ++ti) {
                int ty = (ti / ntx) * TH;
                int tx = (ti % ntx) * TW;
                if (mode == RawDngMode::DNG_LOSSLESS && ty + TH <= H && tx + TW <= W) {
                    for (int r = 0; r < TH; ++r) {
                        std::memcpy(tbuf.data() + (size_t)r * TW,
                                    bayer_u16 + (size_t)(ty + r) * W + tx,
                                    (size_t)TW * sizeof(uint16_t));
                    }
                } else {
                    for (int r = 0; r < TH; ++r) {
                        int sr = ty + r;
                        if (sr >= H) sr = std::max(0, H - 1 - ((H - 1 - (sr & 1)) & 1));
                        const uint16_t* srow = bayer_u16 + (size_t)sr * W;
                        uint16_t* drow = tbuf.data() + (size_t)r * TW;
                        for (int c = 0; c < TW; ++c) {
                            int sc = tx + c;
                            if (sc >= W) sc = std::max(0, W - 1 - ((W - 1 - (sc & 1)) & 1));
                            uint16_t v = srow[sc];
                            drow[c] = (mode == RawDngMode::DNG_HQ) ? enc_lut[v] : v;
                        }
                    }
                }
                encode_ljpeg_sof3_tile_2c(tbuf.data(), TH, TW, bits_P, tile_blobs[ti]);
            }
        }, 1);

        upsert_tag(ifd0, RawTagItem{324, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
        upsert_tag(ifd0, RawTagItem{325, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
    } else if (mode == RawDngMode::DNG_FP16) {
        // Official DNG 1.4 16-bit IEEE Half-Float CFA + Predictor=34894 (FloatingPointX2) + Deflate
        upsert_tag(ifd0, make_u16_tag(259, 8u));     // Deflate
        upsert_tag(ifd0, make_u16_tag(317, 34894u)); // FloatingPointX2 (stride-2 same-CFA-phase delta)
        upsert_tag(ifd0, make_u16_tag(339, 3u));     // SampleFormat = 3 (IEEE Floating Point)
        upsert_tag(ifd0, make_u32_tag(322, (uint32_t)TW));
        upsert_tag(ifd0, make_u32_tag(323, (uint32_t)TH));

        tile_blobs.resize(n_chunks);
        std::atomic<bool> ok{true};
        par_rows(n_chunks, n_threads, [&](int t0, int t1, int) {
            std::vector<uint8_t> raw_tile((size_t)TH * TW * 2);
            std::vector<uint8_t> delta_row(TW * 2);
            for (int ti = t0; ti < t1; ++ti) {
                if (!ok.load(std::memory_order_relaxed)) return;
                int ty = (ti / ntx) * TH;
                int tx = (ti % ntx) * TW;
                for (int r = 0; r < TH; ++r) {
                    int sr = ty + r;
                    uint8_t* msb_plane = delta_row.data();          // input1 in Little-Endian DecodeFPDelta!
                    uint8_t* lsb_plane = delta_row.data() + TW;     // input0 in Little-Endian DecodeFPDelta!
                    for (int c = 0; c < TW; ++c) {
                        int sc = tx + c;
                        uint16_t h16 = 0;
                        if (sr < H && sc < W) {
                            if (rgb_2x_lin) {
                                int ch = ((sr & 1) == 0 && (sc & 1) == 0) ? 0 : (((sr & 1) == 1 && (sc & 1) == 1) ? 2 : 1);
                                h16 = f32_to_f16_signed_bits(rgb_2x_lin[((size_t)sr * W + sc) * 3 + ch]);
                            } else {
                                h16 = f32_to_f16_signed_bits((float)bayer_u16[(size_t)sr * W + sc] / 65535.0f);
                            }
                        }
                        msb_plane[c] = (uint8_t)(h16 >> 8);
                        lsb_plane[c] = (uint8_t)(h16 & 0xFFu);
                    }
                    // Inverse of DecodeDeltaBytes(delta_row, TW, channels=2): stride-2 byte delta!
                    uint8_t* out_r = raw_tile.data() + (size_t)r * TW * 2;
                    out_r[0] = delta_row[0];
                    out_r[1] = delta_row[1];
                    for (int i = 2; i < TW * 2; ++i) {
                        out_r[i] = (uint8_t)(delta_row[i] - delta_row[i - 2]);
                    }
                }
                uLong src_b = (uLong)raw_tile.size();
                uLong dst_b = compressBound(src_b);
                tile_blobs[ti].resize(dst_b);
                if (compress2(tile_blobs[ti].data(), &dst_b, raw_tile.data(), src_b, 5) != Z_OK) {
                    ok.store(false); return;
                }
                tile_blobs[ti].resize(dst_b);
            }
        }, 1);
        if (!ok.load()) return false;

        upsert_tag(ifd0, RawTagItem{324, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
        upsert_tag(ifd0, RawTagItem{325, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
    } else if (mode == RawDngMode::DNG_LINEAR) {
        // Three full camera channels per pixel, before WB/color conversion.
        upsert_tag(ifd0, make_u16_tag(259, 7u)); // Lossless JPEG SOF3
        upsert_tag(ifd0, make_u32_tag(322, (uint32_t)TW));
        upsert_tag(ifd0, make_u32_tag(323, (uint32_t)TH));

        tile_blobs.resize(n_chunks);
        std::atomic<bool> ok{true};
        par_rows(n_chunks, n_threads, [&](int t0, int t1, int) {
            std::vector<uint16_t> tile_rgb((size_t)TH * TW * 3);
            for (int ti = t0; ti < t1; ++ti) {
                if (!ok.load(std::memory_order_relaxed)) return;
                int ty = (ti / ntx) * TH;
                int tx = (ti % ntx) * TW;
                for (int r = 0; r < TH; ++r) {
                    int sr = std::min(H - 1, ty + r);
                    uint16_t* drow = tile_rgb.data() + (size_t)r * TW * 3;
                    for (int c = 0; c < TW; ++c) {
                        int sc = std::min(W - 1, tx + c);
                        const float* p = rgb_2x_lin + ((size_t)sr * W + sc) * 3;
                        const float dng_ped = (float)black_level_u16;
                        const float dng_span = 65535.0f - dng_ped;
                        for (int k = 0; k < 3; ++k) {
                            if (!std::isfinite(p[k])) { ok.store(false); return; }
                            int iv = (int)std::lrintf(std::max(0.0f, std::min(65535.0f, dng_ped + p[k] * dng_span)));
                            drow[c * 3 + k] = (uint16_t)std::max(0, std::min(65535, iv));
                        }
                    }
                }
                encode_ljpeg_sof3_tile<3>(tile_rgb.data(), TH, TW, 16, tile_blobs[ti]);
            }
        }, 1);
        if (!ok.load()) return false;

        upsert_tag(ifd0, RawTagItem{324, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
        upsert_tag(ifd0, RawTagItem{325, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
    } else {
        // Uncompressed DNG 1.4
        upsert_tag(ifd0, make_u16_tag(259, 1u));
        upsert_tag(ifd0, make_u32_tag(273, 0u));
        upsert_tag(ifd0, make_u32_tag(278, (uint32_t)H));
        upsert_tag(ifd0, make_u32_tag(279, (uint32_t)((uint64_t)H * W * 2ULL)));
    }

    std::vector<RawTagItem> exif_tags = src_ex.exif_keep;
    upsert_tag(exif_tags, make_u16_tag(40961, 65535u)); // Camera space, not rendered sRGB.
    upsert_tag(exif_tags, make_u32_tag(40962, (uint32_t)W));
    upsert_tag(exif_tags, make_u32_tag(40963, (uint32_t)H));
    bool has_gps = !src_ex.gps_keep.empty();
    upsert_tag(ifd0, make_u32_tag(34665, 0));
    if (has_gps) upsert_tag(ifd0, make_u32_tag(34853, 0));

    std::vector<uint8_t> meta = {'I', 'I', 42, 0, 8, 0, 0, 0};
    uint32_t ifd0_off = append_serialized_ifd(meta, ifd0);
    uint32_t exif_sub_off = append_serialized_ifd(meta, exif_tags);
    uint32_t gps_sub_off = has_gps ? append_serialized_ifd(meta, src_ex.gps_keep) : 0;
    if (!ifd0_off || !exif_sub_off || (has_gps && !gps_sub_off) ||
        meta.size() > UINT32_MAX - 15ULL) return false;
    while (meta.size() & 15u) meta.push_back(0);
    uint32_t data_base = (uint32_t)meta.size();

    std::vector<uint32_t> offs(n_chunks), cnts(n_chunks);
    uint64_t cur_off = data_base;
    for (int i = 0; i < n_chunks; ++i) {
        uint64_t sz = use_tiles ? uint64_t(tile_blobs[i].size()) : pixels * 2;
        if (sz > UINT32_MAX || cur_off + sz > UINT32_MAX) return false;
        offs[i] = (uint32_t)cur_off;
        cnts[i] = (uint32_t)sz;
        cur_off += sz;
    }

    uint16_t n0 = rd_u16(meta.data() + ifd0_off, false);
    uint16_t off_tag = use_tiles ? 324u : 273u;
    uint16_t cnt_tag = use_tiles ? 325u : 279u;
    for (uint16_t i = 0; i < n0; ++i) {
        uint8_t* ep = meta.data() + ifd0_off + 2u + (size_t)i * 12u;
        uint16_t tg = rd_u16(ep, false);
        if (tg == 34665) wr_le32(ep + 8, exif_sub_off);
        else if (tg == 34853 && has_gps) wr_le32(ep + 8, gps_sub_off);
        else if (tg == off_tag) {
            if (n_chunks == 1) wr_le32(ep + 8, offs[0]);
            else {
                uint32_t tbl_off = rd_u32(ep + 8, false);
                for (int k = 0; k < n_chunks; ++k) wr_le32(meta.data() + tbl_off + 4 * k, offs[k]);
            }
        } else if (tg == cnt_tag) {
            if (n_chunks == 1) wr_le32(ep + 8, cnts[0]);
            else {
                uint32_t tbl_off = rd_u32(ep + 8, false);
                for (int k = 0; k < n_chunks; ++k) wr_le32(meta.data() + tbl_off + 4 * k, cnts[k]);
            }
        }
    }

    std::string tmp_path = path + ".tmp";
    FILE* fp = open_wb(tmp_path);
    if (!fp) return false;
    std::setvbuf(fp, nullptr, _IOFBF, 4 * 1024 * 1024);
    bool write_ok = std::fwrite(meta.data(), 1, meta.size(), fp) == meta.size();
    if (use_tiles) {
        for (int i = 0; i < n_chunks; ++i) {
            if (std::fwrite(tile_blobs[i].data(), 1, tile_blobs[i].size(), fp) != tile_blobs[i].size()) {
                write_ok = false; break;
            }
        }
    } else {
        size_t nel = (size_t)H * (size_t)W;
        if (std::fwrite(bayer_u16, sizeof(uint16_t), nel, fp) != nel) write_ok = false;
    }
    return finish_output(fp, write_ok, tmp_path, path, rm_file, replace_file);
}

// ============================================================================
// Rev.3.3 §1.3B: Addressable TIFF/DNG Strip & Tile Band Reader + Header-First Direct Writers
// ============================================================================
static inline bool decode_ljpeg_sof3_tile_u16(
    const uint8_t* data, size_t len, int exp_samples, std::vector<uint16_t>& out_u16
) {
    if (!data || len < 16 || exp_samples <= 0) return false;
    if (data[0] != 0xFFu || data[1] != 0xD8u) return false;

    struct HuffDec {
        bool valid = false;
        int32_t maxcode[17]{};
        int32_t valptr[17]{};
        uint8_t huffval[256]{};
        int16_t fast_sym[512]{};
        uint8_t fast_len[512]{};
    };
    HuffDec htabs[4]{};

    auto rd_be16 = [](const uint8_t* p) noexcept -> uint16_t {
        return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
    };

    int bits_P = 0, jh = 0, jw = 0, Nf = 0;
    uint8_t comp_ids[4]{};
    uint8_t comp_td[4]{};
    int Ss = 1, Al = 0;
    int restart_interval = 0;
    size_t scan_pos = 0;
    bool got_sof3 = false, got_sos = false;

    size_t pos = 2;
    while (pos < len) {
        if (data[pos] != 0xFFu) { ++pos; continue; }
        while (pos < len && data[pos] == 0xFFu) ++pos;
        if (pos >= len) return false;
        const uint8_t mk = data[pos++];
        if (mk == 0xD9u) break;
        if (mk == 0x00u || mk == 0x01u || (mk >= 0xD0u && mk <= 0xD8u)) continue;
        if (pos + 2 > len) return false;
        const uint16_t seg_len = rd_be16(data + pos);
        if (seg_len < 2 || pos + seg_len > len) return false;
        const uint8_t* sp = data + pos + 2;
        const size_t slen = static_cast<size_t>(seg_len) - 2u;
        pos += seg_len;

        if (mk == 0xC4u) {
            size_t hp = 0;
            while (hp < slen) {
                if (hp + 17 > slen) return false;
                const uint8_t tc_th = sp[hp++];
                if ((tc_th >> 4) != 0u) return false;
                const int th = tc_th & 0x0Fu;
                if (th < 0 || th >= 4) return false;
                uint8_t bits[17]{};
                int total = 0;
                for (int l = 1; l <= 16; ++l) {
                    bits[l] = sp[hp++];
                    total += bits[l];
                }
                if (total < 0 || total > 256 || hp + static_cast<size_t>(total) > slen) return false;
                HuffDec& ht = htabs[th];
                ht = HuffDec{};
                for (int i = 0; i < 512; ++i) { ht.fast_sym[i] = -1; ht.fast_len[i] = 0; }
                for (int i = 0; i < total; ++i) ht.huffval[i] = sp[hp++];

                int code = 0, k = 0;
                for (int l = 1; l <= 16; ++l) {
                    if (bits[l] == 0) {
                        ht.maxcode[l] = -1;
                    } else {
                        ht.valptr[l] = k - code;
                        for (int j = 0; j < bits[l]; ++j) {
                            const uint8_t sym = ht.huffval[k++];
                            if (l <= 9) {
                                const int pad = 9 - l;
                                const int base = code << pad;
                                for (int f = 0; f < (1 << pad); ++f) {
                                    ht.fast_sym[base + f] = static_cast<int16_t>(sym);
                                    ht.fast_len[base + f] = static_cast<uint8_t>(l);
                                }
                            }
                            ++code;
                        }
                        ht.maxcode[l] = code - 1;
                    }
                    code <<= 1;
                }
                ht.valid = true;
            }
        } else if (mk == 0xC3u) {
            if (slen < 6) return false;
            bits_P = sp[0];
            jh = rd_be16(sp + 1);
            jw = rd_be16(sp + 3);
            Nf = sp[5];
            if (bits_P < 2 || bits_P > 16 || jh <= 0 || jw <= 0 || Nf < 1 || Nf > 4) return false;
            if (slen < static_cast<size_t>(6 + 3 * Nf)) return false;
            for (int c = 0; c < Nf; ++c) {
                comp_ids[c] = sp[6 + 3 * c];
                const uint8_t hv = sp[6 + 3 * c + 1];
                if (hv != 0x11u) return false; // Require H=1, V=1 lossless CFA component grid
            }
            got_sof3 = true;
        } else if (mk == 0xDDu) {
            if (slen < 2) return false;
            restart_interval = rd_be16(sp);
        } else if (mk == 0xDAu) {
            if (!got_sof3 || slen < 4) return false;
            const int Ns = sp[0];
            if (Ns != Nf || slen < static_cast<size_t>(1 + 2 * Ns + 3)) return false;
            for (int c = 0; c < Ns; ++c) {
                const uint8_t cid = sp[1 + 2 * c];
                const uint8_t td = sp[1 + 2 * c + 1] >> 4;
                if (td >= 4u) return false;
                int match = -1;
                for (int k = 0; k < Nf; ++k) if (comp_ids[k] == cid) { match = k; break; }
                if (match < 0) match = c;
                comp_td[match] = td;
            }
            Ss = sp[1 + 2 * Ns];
            Al = sp[3 + 2 * Ns] & 0x0Fu;
            if (Ss < 1 || Ss > 7 || bits_P - Al < 1) return false;
            scan_pos = pos;
            got_sos = true;
            break;
        }
    }

    if (!got_sof3 || !got_sos) return false;
    if (static_cast<int64_t>(jh) * static_cast<int64_t>(jw) * static_cast<int64_t>(Nf) != static_cast<int64_t>(exp_samples)) {
        return false;
    }
    for (int c = 0; c < Nf; ++c) {
        if (!htabs[comp_td[c]].valid) return false;
    }

    out_u16.resize(static_cast<size_t>(exp_samples));
    uint64_t bit_buf = 0;
    int bit_cnt = 0;
    size_t bp = scan_pos;
    bool hit_marker = false;

    auto fill_bits = [&](int need) noexcept {
        while (bit_cnt < need) {
            if (hit_marker || bp >= len) {
                bit_buf = (bit_buf << 8) | 0xFFu;
                bit_cnt += 8;
                continue;
            }
            const uint8_t b = data[bp++];
            if (b == 0xFFu) {
                if (bp < len && data[bp] == 0x00u) {
                    ++bp;
                    bit_buf = (bit_buf << 8) | 0xFFu;
                    bit_cnt += 8;
                } else {
                    --bp;
                    hit_marker = true;
                }
            } else {
                bit_buf = (bit_buf << 8) | b;
                bit_cnt += 8;
            }
        }
    };

    auto decode_diff = [&](const HuffDec& ht, int32_t& out_d) noexcept -> bool {
        fill_bits(16);
        const int peek9 = static_cast<int>((bit_buf >> (bit_cnt - 9)) & 0x1FFu);
        int sym = ht.fast_sym[peek9];
        int clen = ht.fast_len[peek9];
        if (sym < 0) {
            const int peek16 = static_cast<int>((bit_buf >> (bit_cnt - 16)) & 0xFFFFu);
            clen = 10;
            while (clen <= 16) {
                const int code = peek16 >> (16 - clen);
                if (code <= ht.maxcode[clen]) {
                    const int idx = code + ht.valptr[clen];
                    if (idx < 0 || idx >= 256) return false;
                    sym = ht.huffval[idx];
                    break;
                }
                ++clen;
            }
            if (clen > 16) return false;
        }
        bit_cnt -= clen;
        if (sym == 0) {
            out_d = 0;
            return true;
        }
        if (sym == 16) {
            out_d = 32768;
            return true;
        }
        if (sym < 0 || sym > 15) return false;
        fill_bits(sym);
        const uint32_t v = static_cast<uint32_t>((bit_buf >> (bit_cnt - sym)) & ((1ULL << sym) - 1ULL));
        bit_cnt -= sym;
        if ((v & (1u << (sym - 1))) == 0u) {
            out_d = static_cast<int32_t>(v) - static_cast<int32_t>((1u << sym) - 1u);
        } else {
            out_d = static_cast<int32_t>(v);
        }
        return true;
    };

    const int stride_s = jw * Nf;
    const int32_t init_pred = 1 << (bits_P - Al - 1);
    int mcu_since_rst = 0;
    int rst_row0 = 0;
    uint16_t* const dst = out_u16.data();

    for (int jr = 0; jr < jh; ++jr) {
        for (int jc = 0; jc < jw; ++jc) {
            if (restart_interval > 0 && mcu_since_rst == restart_interval) {
                bit_buf = 0;
                bit_cnt = 0;
                hit_marker = false;
                while (bp < len && data[bp] != 0xFFu) ++bp;
                while (bp < len && data[bp] == 0xFFu) ++bp;
                if (bp < len && data[bp] >= 0xD0u && data[bp] <= 0xD7u) ++bp;
                mcu_since_rst = 0;
                rst_row0 = jr;
            }
            const int base = jr * stride_s + jc * Nf;
            for (int c = 0; c < Nf; ++c) {
                int32_t diff = 0;
                if (!decode_diff(htabs[comp_td[c]], diff)) return false;
                const int idx = base + c;
                int32_t pred = init_pred;
                const bool first_row = (jr == rst_row0);
                if (first_row && jc == 0) {
                    pred = init_pred;
                } else if (first_row) {
                    pred = dst[idx - Nf] >> Al;
                } else if (jc == 0) {
                    pred = dst[idx - stride_s] >> Al;
                } else {
                    const int32_t Ra = dst[idx - Nf] >> Al;
                    const int32_t Rb = dst[idx - stride_s] >> Al;
                    const int32_t Rc = dst[idx - stride_s - Nf] >> Al;
                    switch (Ss) {
                        case 1: pred = Ra; break;
                        case 2: pred = Rb; break;
                        case 3: pred = Rc; break;
                        case 4: pred = Ra + Rb - Rc; break;
                        case 5: pred = Ra + ((Rb - Rc) >> 1); break;
                        case 6: pred = Rb + ((Ra - Rc) >> 1); break;
                        case 7: default: pred = (Ra + Rb) >> 1; break;
                    }
                }
                const uint16_t s_val = static_cast<uint16_t>((pred + diff) & 0xFFFFu);
                dst[idx] = static_cast<uint16_t>(s_val << Al);
            }
            ++mcu_since_rst;
        }
    }
    return true;
}

class TiffStripBandReader {
public:
    bool valid = false;
    bool big_endian = false;
    bool is_tiled = false;
    int raw_w = 0;
    int raw_h = 0;
    int rows_per_strip = 0;
    int tile_w = 0;
    int tile_h = 0;
    int tiles_across = 0;
    int sample_format = 1;
    int bits_per_sample = 16;
    float fp_white_level = 1.0f;
    bool has_fp_black = false;
    int fp_black_rows = 1;
    int fp_black_cols = 1;
    float fp_black_vals[36]{};
    int fp_active_top = 0;
    int fp_active_left = 0;
    int fp_active_bottom = 0;
    int fp_active_right = 0;
    bool has_active_area = false;
    bool has_default_crop = false;
    bool has_black_delta_hv = false;
    bool is_dng = false;
    bool has_nijin_extended_provenance = false;
    float ifd_shutter_s = 0.0f;
    float ifd_aperture = 0.0f;
    float ifd_iso = 0.0f;
    uint16_t compression = 1;
    uint16_t predictor = 1;
    std::string path;
    std::vector<uint64_t> strip_offsets;
    std::vector<uint64_t> strip_counts;
    std::vector<uint16_t> lin_lut;

    static inline float decode_ieee_f16_bits(uint16_t h) noexcept {
        const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x03FFu;
        uint32_t bits = 0;
        if (e == 0u) {
            if (m == 0u) {
                bits = s;
            } else {
                e = 1u;
                while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
                m &= 0x03FFu;
                bits = s | ((e + 112u) << 23) | (m << 13);
            }
        } else if (e == 31u) {
            bits = s | 0x7F800000u | (m << 13);
        } else {
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
        return std::bit_cast<float>(bits);
    }

    static inline uint16_t encode_ieee_f16_bits(float val) noexcept {
        if (!std::isfinite(val)) return 0u;
        const uint32_t b = std::bit_cast<uint32_t>(val);
        const uint16_t sign = static_cast<uint16_t>((b >> 16) & 0x8000u);
        const int exp32 = static_cast<int>((b >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = b & 0x7FFFFFu;
        if (exp32 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        if (exp32 <= 0) {
            if (exp32 < -10) return sign;
            mant |= 0x800000u;
            const int sh = 14 - exp32;
            const uint32_t half_m = (mant + (1u << (sh - 1))) >> sh;
            return static_cast<uint16_t>(sign | half_m);
        }
        const uint32_t round_m = mant + 0x00001000u;
        if (round_m & 0x00800000u) {
            if (exp32 + 1 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp32 + 1) << 10));
        }
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp32) << 10) | static_cast<uint16_t>(round_m >> 13));
    }

    float sample_fp_black(int r_abs, int c_abs) const noexcept {
        if (!has_fp_black) return 0.0f;
        const int r_act = r_abs - fp_active_top;
        const int c_act = c_abs - fp_active_left;
        const int rr = ((r_act % fp_black_rows) + fp_black_rows) % fp_black_rows;
        const int cc = ((c_act % fp_black_cols) + fp_black_cols) % fp_black_cols;
        return fp_black_vals[rr * fp_black_cols + cc];
    }

    bool open_probe(const std::string& file_path) {
        valid = false;
        is_tiled = false;
        sample_format = 1;
        bits_per_sample = 16;
        fp_white_level = 1.0f;
        has_fp_black = false;
        fp_black_rows = 1;
        fp_black_cols = 1;
        fp_active_top = 0;
        fp_active_left = 0;
        fp_active_bottom = 0;
        fp_active_right = 0;
        has_active_area = false;
        has_default_crop = false;
        has_black_delta_hv = false;
        is_dng = false;
        has_nijin_extended_provenance = false;
        ifd_shutter_s = 0.0f;
        ifd_aperture = 0.0f;
        ifd_iso = 0.0f;
        std::memset(fp_black_vals, 0, sizeof(fp_black_vals));
        path = file_path;
        strip_offsets.clear();
        strip_counts.clear();
        lin_lut.clear();
        FILE* fp = heraw_wvdc::open_rb_utf8(file_path);
        if (!fp) return false;
        struct FCloseGuard { FILE* f; ~FCloseGuard() { if (f) std::fclose(f); } } fg{fp};
        if (std::fseek(fp, 0, SEEK_END) != 0) return false;
        const long flen = std::ftell(fp);
        if (flen < 16) return false;
        const uint64_t file_sz = static_cast<uint64_t>(flen);
        std::rewind(fp);
        uint8_t hdr[8]{};
        if (std::fread(hdr, 1, 8, fp) != 8) return false;
        if (hdr[0] == 'I' && hdr[1] == 'I') big_endian = false;
        else if (hdr[0] == 'M' && hdr[1] == 'M') big_endian = true;
        else return false;
        if (rd_u16(hdr + 2, big_endian) != 42u) return false;
        const uint32_t ifd0 = rd_u32(hdr + 4, big_endian);
        if (ifd0 < 8u || ifd0 + 2u > file_sz) return false;

        std::vector<uint32_t> cand_ifds = {ifd0};
        uint32_t probe_iso_34855 = 0u, probe_sens_34864 = 0u, probe_sos_34865 = 0u, probe_rei_34866 = 0u, probe_iso_34867 = 0u;
        auto read_u32_vec = [&](uint16_t tp, uint32_t cnt, const uint8_t val_bytes[4], std::vector<uint64_t>& out) -> bool {
            out.clear();
            if (cnt == 0 || cnt > 65536u) return false;
            const size_t elem_sz = (tp == 3u) ? 2u : ((tp == 4u) ? 4u : 0u);
            if (elem_sz == 0u) return false;
            const uint64_t tot = static_cast<uint64_t>(cnt) * elem_sz;
            std::vector<uint8_t> buf(static_cast<size_t>(tot));
            if (tot <= 4u) {
                std::memcpy(buf.data(), val_bytes, static_cast<size_t>(tot));
            } else {
                const uint32_t off = rd_u32(val_bytes, big_endian);
                if (static_cast<uint64_t>(off) + tot > file_sz) return false;
                const long save = std::ftell(fp);
                if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
                if (std::fread(buf.data(), 1, static_cast<size_t>(tot), fp) != static_cast<size_t>(tot)) return false;
                std::fseek(fp, save, SEEK_SET);
            }
            out.resize(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                out[i] = (tp == 3u)
                    ? static_cast<uint64_t>(rd_u16(buf.data() + 2u * i, big_endian))
                    : static_cast<uint64_t>(rd_u32(buf.data() + 4u * i, big_endian));
            }
            return true;
        };

        int best_area = 0;
        bool ifd0_nijin_sw = false;
        bool ifd0_dng = false;
        for (size_t qi = 0; qi < cand_ifds.size() && qi < 16u; ++qi) {
            const uint32_t off = cand_ifds[qi];
            if (off < 8u || static_cast<uint64_t>(off) + 2u > file_sz) continue;
            if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) continue;
            uint8_t nb[2]{};
            if (std::fread(nb, 1, 2, fp) != 2) continue;
            const uint16_t nent = rd_u16(nb, big_endian);
            if (nent == 0 || nent > 512u || static_cast<uint64_t>(off) + 2u + 12ULL * nent > file_sz) continue;
            std::vector<uint8_t> ents(static_cast<size_t>(nent) * 12u);
            if (std::fread(ents.data(), 1, ents.size(), fp) != ents.size()) continue;

            int w = 0, h = 0, rps = 0, spp = 1, bps = 0, sfmt = 1, tw = 0, th = 0;
            float wl_val = 0.0f;
            bool got_bl = false, got_bl_dim = false;
            int bl_r = 1, bl_c = 1;
            bool got_act = false, got_def_crop = false, got_bl_delta = false, ifd_dng = false, ifd_nijin_sw = false;
            int act_t = 0, act_l = 0, act_b = 0, act_r = 0;
            std::vector<float> bl_vec;
            uint16_t comp = 1, pred = 1;
            bool has_tiles = false;
            std::vector<uint64_t> soffs, scnts, toffs, tcnts, subifds, ltbl64;
            auto read_float_vec = [&](uint16_t tp, uint32_t cnt, const uint8_t val_bytes[4], std::vector<float>& out) -> bool {
                out.clear();
                if (cnt == 0 || cnt > 64u) return false;
                size_t esz = 0;
                if (tp == 3u || tp == 8u) esz = 2u;
                else if (tp == 4u || tp == 9u || tp == 11u) esz = 4u;
                else if (tp == 5u || tp == 10u || tp == 12u) esz = 8u;
                else return false;
                const uint64_t tot = static_cast<uint64_t>(cnt) * esz;
                std::vector<uint8_t> buf(static_cast<size_t>(tot));
                if (tot <= 4u) {
                    std::memcpy(buf.data(), val_bytes, static_cast<size_t>(tot));
                } else {
                    const uint32_t voff = rd_u32(val_bytes, big_endian);
                    if (static_cast<uint64_t>(voff) + tot > file_sz) return false;
                    const long save = std::ftell(fp);
                    if (std::fseek(fp, static_cast<long>(voff), SEEK_SET) != 0) return false;
                    if (std::fread(buf.data(), 1, static_cast<size_t>(tot), fp) != static_cast<size_t>(tot)) return false;
                    std::fseek(fp, save, SEEK_SET);
                }
                out.resize(cnt, 0.0f);
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint8_t* p = buf.data() + static_cast<size_t>(k) * esz;
                    double dv = 0.0;
                    if (tp == 3u) dv = static_cast<double>(rd_u16(p, big_endian));
                    else if (tp == 8u) dv = static_cast<double>(static_cast<int16_t>(rd_u16(p, big_endian)));
                    else if (tp == 4u) dv = static_cast<double>(rd_u32(p, big_endian));
                    else if (tp == 9u) dv = static_cast<double>(static_cast<int32_t>(rd_u32(p, big_endian)));
                    else if (tp == 5u) {
                        const uint32_t num = rd_u32(p, big_endian), den = rd_u32(p + 4, big_endian);
                        dv = (den > 0u) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
                    } else if (tp == 10u) {
                        const int32_t num = static_cast<int32_t>(rd_u32(p, big_endian));
                        const int32_t den = static_cast<int32_t>(rd_u32(p + 4, big_endian));
                        dv = (den != 0) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
                    } else if (tp == 11u) {
                        const uint32_t fb = rd_u32(p, big_endian);
                        dv = static_cast<double>(std::bit_cast<float>(fb));
                    } else if (tp == 12u) {
                        const uint64_t hi = rd_u32(p, big_endian), lo = rd_u32(p + 4, big_endian);
                        const uint64_t db = big_endian ? ((hi << 32) | lo) : ((lo << 32) | hi);
                        dv = std::bit_cast<double>(db);
                    }
                    out[k] = std::isfinite(dv) ? static_cast<float>(dv) : 0.0f;
                }
                return true;
            };
            for (uint16_t i = 0; i < nent; ++i) {
                const uint8_t* ep = ents.data() + static_cast<size_t>(i) * 12u;
                const uint16_t tag = rd_u16(ep, big_endian);
                const uint16_t tp  = rd_u16(ep + 2, big_endian);
                const uint32_t cnt = rd_u32(ep + 4, big_endian);
                auto scalar_v = [&]() -> uint32_t {
                    if (tp == 3u) return rd_u16(ep + 8, big_endian);
                    if (tp == 4u) return rd_u32(ep + 8, big_endian);
                    return 0u;
                };
                if (tag == 256u) w = static_cast<int>(scalar_v());
                else if (tag == 257u) h = static_cast<int>(scalar_v());
                else if (tag == 258u) {
                    std::vector<uint64_t> bv;
                    if (read_u32_vec(tp, cnt, ep + 8, bv) && !bv.empty()) bps = static_cast<int>(bv[0]);
                } else if (tag == 259u) comp = static_cast<uint16_t>(scalar_v());
                else if (tag == 273u) read_u32_vec(tp, cnt, ep + 8, soffs);
                else if (tag == 277u) spp = static_cast<int>(scalar_v());
                else if (tag == 278u) rps = static_cast<int>(scalar_v());
                else if (tag == 279u) read_u32_vec(tp, cnt, ep + 8, scnts);
                else if (tag == 305u && tp == 2u && cnt > 0u && cnt <= 4096u) {
                    std::string sw_s(static_cast<size_t>(cnt), '\0');
                    bool sw_ok = false;
                    if (cnt <= 4u) {
                        std::memcpy(sw_s.data(), ep + 8, static_cast<size_t>(cnt));
                        sw_ok = true;
                    } else {
                        const uint32_t soff = rd_u32(ep + 8, big_endian);
                        if (static_cast<uint64_t>(soff) + cnt <= file_sz) {
                            const long save = std::ftell(fp);
                            if (std::fseek(fp, static_cast<long>(soff), SEEK_SET) == 0 &&
                                std::fread(sw_s.data(), 1, static_cast<size_t>(cnt), fp) == static_cast<size_t>(cnt)) {
                                sw_ok = true;
                            }
                            std::fseek(fp, save, SEEK_SET);
                        }
                    }
                    if (sw_ok && sw_s.find("NijiN.LiteBurstSuite") != std::string::npos) {
                        ifd_nijin_sw = true;
                        if (qi == 0u) ifd0_nijin_sw = true;
                    }
                }
                else if (tag == 317u) pred = static_cast<uint16_t>(scalar_v());
                else if (tag == 322u) { tw = static_cast<int>(scalar_v()); has_tiles = true; }
                else if (tag == 323u) { th = static_cast<int>(scalar_v()); has_tiles = true; }
                else if (tag == 324u) { read_u32_vec(tp, cnt, ep + 8, toffs); has_tiles = true; }
                else if (tag == 325u) { read_u32_vec(tp, cnt, ep + 8, tcnts); has_tiles = true; }
                else if (tag == 330u) {
                    if (read_u32_vec(tp, cnt, ep + 8, subifds)) {
                        for (uint64_t sv : subifds) if (sv >= 8u && sv < file_sz) cand_ifds.push_back(static_cast<uint32_t>(sv));
                    }
                } else if (tag == 339u) sfmt = static_cast<int>(scalar_v());
                else if (tag == 33434u && cnt >= 1u) {
                    std::vector<float> fv;
                    if (read_float_vec(tp, cnt, ep + 8, fv) && !fv.empty() && fv[0] > 0.0f && ifd_shutter_s <= 0.0f) ifd_shutter_s = fv[0];
                } else if (tag == 33437u && cnt >= 1u) {
                    std::vector<float> fv;
                    if (read_float_vec(tp, cnt, ep + 8, fv) && !fv.empty() && fv[0] > 0.0f && ifd_aperture <= 0.0f) ifd_aperture = fv[0];
                } else if (tag == 34665u && cnt == 1u) {
                    std::vector<uint64_t> ev;
                    if (read_u32_vec(tp, cnt, ep + 8, ev) && !ev.empty() && ev[0] >= 8u && ev[0] < file_sz) {
                        cand_ifds.push_back(static_cast<uint32_t>(ev[0]));
                    }
                } else if (tag == 34855u && cnt >= 1u) {
                    std::vector<uint64_t> iv;
                    if (read_u32_vec(tp, cnt, ep + 8, iv) && !iv.empty() && iv[0] > 0u) {
                        probe_iso_34855 = static_cast<uint32_t>(std::min<uint64_t>(iv[0], 0xFFFFFFFFULL));
                    } else {
                        std::vector<float> fv;
                        if (read_float_vec(tp, cnt, ep + 8, fv) && !fv.empty() && fv[0] > 0.0f) {
                            probe_iso_34855 = static_cast<uint32_t>(std::lround(fv[0]));
                        }
                    }
                } else if (tag == 34864u && cnt >= 1u) {
                    const uint32_t sv = scalar_v();
                    if (sv > 0u) probe_sens_34864 = sv;
                } else if ((tag == 34865u || tag == 34866u || tag == 34867u) && cnt >= 1u) {
                    std::vector<uint64_t> iv;
                    uint32_t uv = 0u;
                    if (read_u32_vec(tp, cnt, ep + 8, iv) && !iv.empty() && iv[0] > 0u) {
                        uv = static_cast<uint32_t>(std::min<uint64_t>(iv[0], 0xFFFFFFFFULL));
                    }
                    if (uv > 0u) {
                        if (tag == 34865u) probe_sos_34865 = uv;
                        else if (tag == 34866u) probe_rei_34866 = uv;
                        else probe_iso_34867 = uv;
                    }
                }
                else if (tag == 50706u) {
                    ifd_dng = true;
                    if (qi == 0u) ifd0_dng = true;
                } else if (tag == 50712u) read_u32_vec(tp, cnt, ep + 8, ltbl64);
                else if (tag == 50713u && cnt == 2u) {
                    std::vector<uint64_t> dv;
                    if (read_u32_vec(tp, cnt, ep + 8, dv) && dv.size() == 2u && dv[0] >= 1u && dv[0] <= 6u && dv[1] >= 1u && dv[1] <= 6u) {
                        bl_r = static_cast<int>(dv[0]);
                        bl_c = static_cast<int>(dv[1]);
                        got_bl_dim = true;
                    }
                } else if (tag == 50714u && cnt >= 1u) {
                    if (read_float_vec(tp, cnt, ep + 8, bl_vec) && !bl_vec.empty()) got_bl = true;
                } else if (tag == 50715u || tag == 50716u) {
                    got_bl_delta = true;
                } else if (tag == 50717u && cnt >= 1u) {
                    std::vector<float> wfv;
                    if (read_float_vec(tp, cnt, ep + 8, wfv) && !wfv.empty() && wfv[0] > 0.0f) wl_val = wfv[0];
                } else if (tag == 50719u || tag == 50720u) {
                    got_def_crop = true;
                } else if (tag == 50829u && cnt == 4u) {
                    std::vector<uint64_t> av;
                    if (read_u32_vec(tp, cnt, ep + 8, av) && av.size() == 4u) {
                        act_t = static_cast<int>(av[0]);
                        act_l = static_cast<int>(av[1]);
                        act_b = static_cast<int>(av[2]);
                        act_r = static_cast<int>(av[3]);
                        got_act = true;
                    } else {
                        std::vector<float> afv;
                        if (read_float_vec(tp, cnt, ep + 8, afv) && afv.size() == 4u) {
                            act_t = static_cast<int>(std::lround(afv[0]));
                            act_l = static_cast<int>(std::lround(afv[1]));
                            act_b = static_cast<int>(std::lround(afv[2]));
                            act_r = static_cast<int>(std::lround(afv[3]));
                            got_act = true;
                        }
                    }
                }
            }
            if (rps <= 0) rps = h;
            const bool comp_u16_ok = (sfmt == 1) && (
                                 (comp == 7u && bps >= 8 && bps <= 16 && pred == 1u) ||
                                 (comp == 8u && bps == 16 && (pred == 1u || pred == 2u)) ||
                                 (comp == 1u && bps >= 10 && bps <= 16 && (pred == 1u || pred == 2u)));
            const bool comp_f16_ok = (sfmt == 3 && (bps == 16 || bps == 32) && (comp == 1u || comp == 8u) &&
                                 (pred == 1u || pred == 3u || pred == 34894u));
            const size_t disk_bps_bytes = (sfmt == 3 && bps == 32) ? 4u : 2u;
            auto commit_fp_meta = [&]() {
                bits_per_sample = bps;
                sample_format = sfmt;
                fp_white_level = (wl_val > 0.0f) ? wl_val : 1.0f;
                if (got_act && 0 <= act_t && act_t < act_b && act_b <= h &&
                    0 <= act_l && act_l < act_r && act_r <= w) {
                    fp_active_top = act_t;
                    fp_active_left = act_l;
                    fp_active_bottom = act_b;
                    fp_active_right = act_r;
                    has_active_area = true;
                } else {
                    fp_active_top = 0;
                    fp_active_left = 0;
                    fp_active_bottom = h;
                    fp_active_right = w;
                    has_active_area = false;
                }
                has_default_crop = got_def_crop;
                has_black_delta_hv = got_bl_delta;
                is_dng = (ifd0_dng || ifd_dng);
                has_nijin_extended_provenance = (ifd0_nijin_sw || ifd_nijin_sw);
                has_fp_black = got_bl;
                if (got_bl) {
                    if (!got_bl_dim) {
                        if (bl_vec.size() == 4u) { bl_r = 2; bl_c = 2; }
                        else if (bl_vec.size() == 36u) { bl_r = 6; bl_c = 6; }
                        else { bl_r = 1; bl_c = 1; }
                    }
                    fp_black_rows = std::clamp(bl_r, 1, 6);
                    fp_black_cols = std::clamp(bl_c, 1, 6);
                    const size_t n_rep = static_cast<size_t>(fp_black_rows * fp_black_cols);
                    for (size_t k = 0; k < n_rep; ++k) {
                        fp_black_vals[k] = (k < bl_vec.size()) ? bl_vec[k] : bl_vec[0];
                    }
                }
            };
            if (w >= 64 && h >= 64 && spp == 1 && (comp_u16_ok || comp_f16_ok) && w * h > best_area) {
                if (!has_tiles && !soffs.empty() && soffs.size() == scnts.size()) {
                    const int n_exp = (h + rps - 1) / rps;
                    const uint64_t min_c0 = (comp == 1u)
                        ? static_cast<uint64_t>(std::min(h, rps)) * static_cast<uint64_t>(w) * disk_bps_bytes
                        : 1ULL;
                    if (static_cast<int>(soffs.size()) == n_exp && scnts[0] >= min_c0) {
                        best_area = w * h;
                        is_tiled = false;
                        raw_w = w; raw_h = h;
                        rows_per_strip = rps;
                        tile_w = 0; tile_h = 0; tiles_across = 0;
                        commit_fp_meta();
                        compression = comp; predictor = pred;
                        strip_offsets = std::move(soffs);
                        strip_counts = std::move(scnts);
                        lin_lut.resize(ltbl64.size());
                        for (size_t i = 0; i < ltbl64.size(); ++i) lin_lut[i] = static_cast<uint16_t>(std::min<uint64_t>(65535u, ltbl64[i]));
                        valid = true;
                    }
                } else if (has_tiles && tw >= 16 && th >= 8 && !toffs.empty() && toffs.size() == tcnts.size()) {
                    const int ntx = (w + tw - 1) / tw;
                    const int nty = (h + th - 1) / th;
                    const uint64_t min_t0 = (comp == 1u)
                        ? static_cast<uint64_t>(th) * static_cast<uint64_t>(tw) * disk_bps_bytes
                        : 1ULL;
                    if (static_cast<int>(toffs.size()) == ntx * nty && tcnts[0] >= min_t0) {
                        best_area = w * h;
                        is_tiled = true;
                        raw_w = w; raw_h = h;
                        rows_per_strip = th;
                        tile_w = tw; tile_h = th; tiles_across = ntx;
                        commit_fp_meta();
                        compression = comp; predictor = pred;
                        strip_offsets = std::move(toffs);
                        strip_counts = std::move(tcnts);
                        lin_lut.resize(ltbl64.size());
                        for (size_t i = 0; i < ltbl64.size(); ++i) lin_lut[i] = static_cast<uint16_t>(std::min<uint64_t>(65535u, ltbl64[i]));
                        valid = true;
                    }
                }
            }
        }
        const uint32_t resolved_probe_iso = resolve_exif_iso_u32(
            probe_iso_34855, probe_sens_34864, probe_sos_34865, probe_rei_34866, probe_iso_34867);
        if (resolved_probe_iso > 0u) {
            ifd_iso = static_cast<float>(resolved_probe_iso);
        }
        return valid;
    }

    bool scan_active_area_max_f32(float& maximum, uint64_t& io_bytes_read) const {
        maximum = -std::numeric_limits<float>::infinity();
        return sample_format == 3 &&
            read_band_impl(fp_active_left, fp_active_top, 0, fp_active_bottom - fp_active_top,
                           fp_active_right - fp_active_left, nullptr, io_bytes_read, &maximum);
    }

    bool read_band(
        int active_left, int active_top, int sy0, int sub_H1, int W1,
        uint16_t* dst_u16, uint64_t& io_bytes_read
    ) const {
        return read_band_impl(active_left, active_top, sy0, sub_H1, W1, dst_u16, io_bytes_read, nullptr);
    }

private:
    bool read_band_impl(
        int active_left, int active_top, int sy0, int sub_H1, int W1,
        uint16_t* dst_u16, uint64_t& io_bytes_read, float* maximum
    ) const {
        if (!valid || (!dst_u16 && !maximum) || sub_H1 <= 0 || W1 <= 0) return false;
        const int r_beg = active_top + sy0;
        const int r_end = r_beg + sub_H1;
        const int c_beg = active_left;
        const int c_end = c_beg + W1;
        if (c_beg < 0 || r_beg < 0 || c_end > raw_w || r_end > raw_h) return false;
        FILE* fp = heraw_wvdc::open_rb_utf8(path);
        if (!fp) return false;
        struct FCloseGuard { FILE* f; ~FCloseGuard() { if (f) std::fclose(f); } } fg{fp};

        std::vector<uint8_t> cbuf;
        std::vector<uint16_t> sbuf;
        auto decode_chunk = [&](uint64_t off, uint64_t cnt, int ch_h, int ch_w, int y, int x) -> bool {
            if (cnt == 0 || cnt > (256ULL << 20)) return false;
            const int n_samp = ch_h * ch_w;
            const size_t raw_bytes = static_cast<size_t>(n_samp) * sizeof(uint16_t);
            if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
            if (compression == 7u) {
                cbuf.resize(static_cast<size_t>(cnt));
                if (std::fread(cbuf.data(), 1, static_cast<size_t>(cnt), fp) != static_cast<size_t>(cnt)) return false;
                io_bytes_read += cnt;
                if (!decode_ljpeg_sof3_tile_u16(cbuf.data(), cbuf.size(), n_samp, sbuf)) return false;
                // Unswizzle 2x2 Bayer quad-interleaved SOF3 tiles (e.g. Sony Lossless ARW 4.0: jh = ch_h/2, jw = ch_w/2, Nf = 4)
                for (size_t mp = 2; mp + 9 < cbuf.size(); ) {
                    while (mp < cbuf.size() && cbuf[mp] != 0xFFu) ++mp;
                    while (mp < cbuf.size() && cbuf[mp] == 0xFFu) ++mp;
                    if (mp >= cbuf.size()) break;
                    const uint8_t mk = cbuf[mp++];
                    if (mk == 0xDAu || mk == 0xD9u) break;
                    if (mk == 0xD8u || (mk >= 0xD0u && mk <= 0xD7u)) continue;
                    if (mp + 2 > cbuf.size()) break;
                    const size_t slen = (static_cast<size_t>(cbuf[mp]) << 8) | cbuf[mp + 1];
                    if (slen < 2 || mp + slen > cbuf.size()) break;
                    if (mk == 0xC3u && slen >= 8) {
                        const int jh = (static_cast<int>(cbuf[mp + 3]) << 8) | cbuf[mp + 4];
                        const int jw = (static_cast<int>(cbuf[mp + 5]) << 8) | cbuf[mp + 6];
                        const int nf = cbuf[mp + 7];
                        if (nf == 4 && jh * 2 == ch_h && jw * 2 == ch_w) {
                            std::vector<uint16_t> unswiz(static_cast<size_t>(n_samp));
                            for (int jr = 0; jr < jh; ++jr) {
                                const uint16_t* sr = sbuf.data() + static_cast<size_t>(jr) * static_cast<size_t>(jw * 4);
                                uint16_t* d0 = unswiz.data() + static_cast<size_t>(2 * jr) * static_cast<size_t>(ch_w);
                                uint16_t* d1 = d0 + ch_w;
                                for (int jc = 0; jc < jw; ++jc) {
                                    d0[2 * jc]     = sr[4 * jc];
                                    d0[2 * jc + 1] = sr[4 * jc + 1];
                                    d1[2 * jc]     = sr[4 * jc + 2];
                                    d1[2 * jc + 1] = sr[4 * jc + 3];
                                }
                            }
                            sbuf.swap(unswiz);
                        }
                        break;
                    }
                    mp += slen;
                }
            } else if (compression == 1u || compression == 8u) {
                const size_t elem_bytes = (sample_format == 3 && bits_per_sample == 32) ? 4u : 2u;
                const size_t disk_bytes = static_cast<size_t>(n_samp) * elem_bytes;
                std::vector<uint8_t> f32_raw;
                if (elem_bytes == 4u) {
                    f32_raw.resize(disk_bytes);
                    if (compression == 1u) {
                        if (cnt < disk_bytes) return false;
                        if (std::fread(f32_raw.data(), 1, disk_bytes, fp) != disk_bytes) return false;
                        io_bytes_read += disk_bytes;
                    } else {
                        cbuf.resize(static_cast<size_t>(cnt));
                        if (std::fread(cbuf.data(), 1, static_cast<size_t>(cnt), fp) != static_cast<size_t>(cnt)) return false;
                        io_bytes_read += cnt;
                        uLongf dst_len = static_cast<uLongf>(disk_bytes);
                        if (uncompress(reinterpret_cast<Bytef*>(f32_raw.data()), &dst_len, cbuf.data(), static_cast<uLong>(cnt)) != Z_OK ||
                            dst_len != disk_bytes) {
                            return false;
                        }
                    }
                    if (!maximum) sbuf.resize(static_cast<size_t>(n_samp));
                    const int r0 = maximum ? std::max(0, r_beg - y) : 0;
                    const int r1 = maximum ? std::min(ch_h, r_end - y) : ch_h;
                    const int c0 = maximum ? std::max(0, c_beg - x) : 0;
                    const int c1 = maximum ? std::min(ch_w, c_end - x) : ch_w;
                    auto emit = [&](int r, int c, uint32_t bits) {
                        const float v = std::bit_cast<float>(bits);
                        if (maximum) {
                            if (std::isfinite(v)) *maximum = std::max(*maximum, v);
                        } else {
                            sbuf[static_cast<size_t>(r) * ch_w + c] = encode_ieee_f16_bits(v);
                        }
                    };
                    if (predictor == 3u || predictor == 34894u) {
                        const int delta_stride = (predictor == 34894u) ? 4 : 1;
                        std::vector<uint8_t> rbytes(static_cast<size_t>(ch_w) * 4u);
                        for (int r = r0; r < r1; ++r) {
                            std::memcpy(rbytes.data(), f32_raw.data() + static_cast<size_t>(r) * static_cast<size_t>(ch_w) * 4u, rbytes.size());
                            for (int i = delta_stride; i < ch_w * 4; ++i) {
                                rbytes[static_cast<size_t>(i)] = static_cast<uint8_t>(
                                    rbytes[static_cast<size_t>(i)] + rbytes[static_cast<size_t>(i - delta_stride)]);
                            }
                            for (int c = c0; c < c1; ++c) {
                                const uint32_t fb =
                                    (static_cast<uint32_t>(rbytes[static_cast<size_t>(c)]) << 24) |
                                    (static_cast<uint32_t>(rbytes[static_cast<size_t>(ch_w + c)]) << 16) |
                                    (static_cast<uint32_t>(rbytes[static_cast<size_t>(2 * ch_w + c)]) << 8) |
                                    static_cast<uint32_t>(rbytes[static_cast<size_t>(3 * ch_w + c)]);
                                emit(r, c, fb);
                            }
                        }
                    } else {
                        for (int r = r0; r < r1; ++r) {
                            for (int c = c0; c < c1; ++c) {
                                emit(r, c, rd_u32(f32_raw.data() + (static_cast<size_t>(r) * ch_w + c) * 4u, big_endian));
                            }
                        }
                    }
                    if (maximum) return true;
                } else {
                    if (compression == 1u) {
                        if (cnt < raw_bytes) return false;
                        sbuf.resize(static_cast<size_t>(n_samp));
                        if (std::fread(sbuf.data(), 1, raw_bytes, fp) != raw_bytes) return false;
                        io_bytes_read += raw_bytes;
                    } else {
                        cbuf.resize(static_cast<size_t>(cnt));
                        if (std::fread(cbuf.data(), 1, static_cast<size_t>(cnt), fp) != static_cast<size_t>(cnt)) return false;
                        io_bytes_read += cnt;
                        sbuf.resize(static_cast<size_t>(n_samp));
                        uLongf dst_len = static_cast<uLongf>(raw_bytes);
                        if (uncompress(reinterpret_cast<Bytef*>(sbuf.data()), &dst_len, cbuf.data(), static_cast<uLong>(cnt)) != Z_OK ||
                            dst_len != raw_bytes) {
                            return false;
                        }
                    }
                    if (sample_format == 3) {
                        // Preserve exact signed/HDR IEEE binary16 words losslessly in uint16_t carrier!
                        if (predictor == 3u || predictor == 34894u) {
                            const int delta_stride = (predictor == 34894u) ? 2 : 1;
                            std::vector<uint8_t> rbytes(static_cast<size_t>(ch_w) * 2u);
                            uint8_t* raw_b = reinterpret_cast<uint8_t*>(sbuf.data());
                            for (int r = 0; r < ch_h; ++r) {
                                std::memcpy(rbytes.data(), raw_b + static_cast<size_t>(r) * static_cast<size_t>(ch_w) * 2u, rbytes.size());
                                for (int i = delta_stride; i < ch_w * 2; ++i) {
                                    rbytes[static_cast<size_t>(i)] = static_cast<uint8_t>(
                                        rbytes[static_cast<size_t>(i)] + rbytes[static_cast<size_t>(i - delta_stride)]);
                                }
                                uint16_t* drow = sbuf.data() + static_cast<size_t>(r) * ch_w;
                                for (int c = 0; c < ch_w; ++c) {
                                    const uint16_t h16 = (static_cast<uint16_t>(rbytes[static_cast<size_t>(c)]) << 8) |
                                                         static_cast<uint16_t>(rbytes[static_cast<size_t>(ch_w + c)]);
                                    drow[c] = h16;
                                }
                            }
                        } else {
                            if (big_endian) {
                                uint8_t* bp = reinterpret_cast<uint8_t*>(sbuf.data());
                                for (size_t i = 0; i < raw_bytes; i += 2) std::swap(bp[i], bp[i + 1]);
                            }
                        }
                        if (maximum) {
                            for (int r = std::max(0, r_beg - y); r < std::min(ch_h, r_end - y); ++r) {
                                for (int c = std::max(0, c_beg - x); c < std::min(ch_w, c_end - x); ++c) {
                                    const float v = decode_ieee_f16_bits(sbuf[static_cast<size_t>(r) * ch_w + c]);
                                    if (std::isfinite(v)) *maximum = std::max(*maximum, v);
                                }
                            }
                            return true;
                        }
                        for (uint16_t& v : sbuf) {
                            if ((v & 0x7C00u) == 0x7C00u) v = 0u;
                        }
                    } else {
                        if (big_endian) {
                            uint8_t* bp = reinterpret_cast<uint8_t*>(sbuf.data());
                            for (size_t i = 0; i < raw_bytes; i += 2) std::swap(bp[i], bp[i + 1]);
                        }
                        if (predictor == 2u) {
                            for (int r = 0; r < ch_h; ++r) {
                                uint16_t* row = sbuf.data() + static_cast<size_t>(r) * ch_w;
                                for (int c = 1; c < ch_w; ++c) row[c] = static_cast<uint16_t>(row[c] + row[c - 1]);
                            }
                        }
                    }
                }
            } else {
                return false;
            }
            if (!lin_lut.empty()) {
                const size_t lut_max = lin_lut.size() - 1u;
                for (uint16_t& v : sbuf) v = lin_lut[std::min<size_t>(v, lut_max)];
            }
            return true;
        };

        if (is_tiled) {
            const int ty_first = r_beg / tile_h;
            const int ty_last  = (r_end - 1) / tile_h;
            const int tx_first = c_beg / tile_w;
            const int tx_last  = (c_end - 1) / tile_w;
            for (int ty = ty_first; ty <= ty_last; ++ty) {
                const int tr0 = ty * tile_h;
                const int ov_r0 = std::max(r_beg, tr0);
                const int ov_r1 = std::min(r_end, tr0 + tile_h);
                for (int tx = tx_first; tx <= tx_last; ++tx) {
                    const int ti = ty * tiles_across + tx;
                    if (ti < 0 || static_cast<size_t>(ti) >= strip_offsets.size()) return false;
                    const int tc0 = tx * tile_w;
                    if (!decode_chunk(strip_offsets[static_cast<size_t>(ti)], strip_counts[static_cast<size_t>(ti)],
                                      tile_h, tile_w, tr0, tc0)) {
                        return false;
                    }
                    if (maximum) continue;
                    const int ov_c0 = std::max(c_beg, tc0);
                    const int ov_c1 = std::min(c_end, tc0 + tile_w);
                    const size_t cp_w = static_cast<size_t>(ov_c1 - ov_c0);
                    for (int r = ov_r0; r < ov_r1; ++r) {
                        std::memcpy(
                            dst_u16 + static_cast<size_t>(r - r_beg) * static_cast<size_t>(W1) + static_cast<size_t>(ov_c0 - c_beg),
                            sbuf.data() + static_cast<size_t>(r - tr0) * static_cast<size_t>(tile_w) + static_cast<size_t>(ov_c0 - tc0),
                            cp_w * sizeof(uint16_t));
                    }
                }
            }
            return true;
        }

        const int s_first = r_beg / rows_per_strip;
        const int s_last  = (r_end - 1) / rows_per_strip;
        for (int s = s_first; s <= s_last; ++s) {
            if (s < 0 || static_cast<size_t>(s) >= strip_offsets.size()) return false;
            const int sr0 = s * rows_per_strip;
            const int sh  = std::min(raw_h - sr0, rows_per_strip);
            const uint64_t off = strip_offsets[static_cast<size_t>(s)];
            const uint64_t cnt = strip_counts[static_cast<size_t>(s)];

            if (compression == 1u && sample_format == 1 && !big_endian && predictor == 1u && lin_lut.empty() &&
                cnt >= static_cast<uint64_t>(sh) * static_cast<uint64_t>(raw_w) * sizeof(uint16_t)) {
                const int ov0 = std::max(r_beg, sr0);
                const int ov1 = std::min(r_end, sr0 + sh);
                for (int r = ov0; r < ov1; ++r) {
                    const uint64_t roff = off + (static_cast<uint64_t>(r - sr0) * static_cast<uint64_t>(raw_w) +
                                                 static_cast<uint64_t>(active_left)) * sizeof(uint16_t);
                    if (std::fseek(fp, static_cast<long>(roff), SEEK_SET) != 0) return false;
                    const size_t rb = static_cast<size_t>(W1) * sizeof(uint16_t);
                    if (std::fread(dst_u16 + static_cast<size_t>(r - r_beg) * W1, 1, rb, fp) != rb) return false;
                    io_bytes_read += rb;
                }
                continue;
            }

            if (!decode_chunk(off, cnt, sh, raw_w, sr0, 0)) return false;
            if (maximum) continue;
            const int ov0 = std::max(r_beg, sr0);
            const int ov1 = std::min(r_end, sr0 + sh);
            for (int r = ov0; r < ov1; ++r) {
                std::memcpy(
                    dst_u16 + static_cast<size_t>(r - r_beg) * static_cast<size_t>(W1),
                    sbuf.data() + static_cast<size_t>(r - sr0) * static_cast<size_t>(raw_w) + static_cast<size_t>(active_left),
                    static_cast<size_t>(W1) * sizeof(uint16_t));
            }
        }
        return true;
    }
};

class IncrementalTiff16Writer {
public:
    std::string final_path;
    std::string tmp_path;
    FILE* fp = nullptr;
    void (*rm_file)(const std::string&) = nullptr;
    bool (*replace_file)(const std::string&, const std::string&) = nullptr;
    int H = 0, W = 0, spp = 3;
    int rows_per_strip = 32;
    int n_strips = 0;
    int cur_row = 0;
    int cur_strip = 0;
    bool compress_deflate = true;
    bool hq_visual_lossy = false;
    bool write_ok = false;
    uint32_t ifd0_off = 0;
    uint32_t exif_sub_off = 0;
    uint32_t gps_sub_off = 0;
    bool has_gps = false;
    uint64_t cur_off = 0;
    std::vector<uint8_t> meta;
    std::vector<uint32_t> offs, cnts;
    std::vector<uint16_t> q_g, q_rb, tube_g, tube_rb;
    std::vector<uint16_t> pending_rows;
    int pending_count = 0;

    ~IncrementalTiff16Writer() {
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
            if (rm_file && !tmp_path.empty()) rm_file(tmp_path);
        }
    }

    bool open(
        const std::string& path, int h_in, int w_in,
        bool deflate_in, ColorSpaceMode cs_mode,
        const ExifBundle& src_ex, const std::string& sw_stamp,
        FILE* (*open_wb)(const std::string&),
        void (*rm_fn)(const std::string&),
        bool (*rep_fn)(const std::string&, const std::string&),
        bool hq_lossy = false, double sig_eff_sq = 0.0, double g_eff = 0.0
    ) {
        final_path = path;
        tmp_path = path + ".tmp";
        rm_file = rm_fn;
        replace_file = rep_fn;
        H = h_in; W = w_in; spp = 3;
        hq_visual_lossy = hq_lossy;
        compress_deflate = hq_lossy ? true : deflate_in;
        if (H <= 0 || W <= 0 || !open_wb || !rm_file || !replace_file) return false;
        const uint64_t row_bytes = uint64_t(W) * 6ULL;
        rows_per_strip = compress_deflate ? 32 : std::min(H, 256);
        n_strips = 1 + (H - 1) / rows_per_strip;
        if (!compress_deflate && row_bytes * uint64_t(H) > UINT32_MAX - 65536ULL) return false;

        if (hq_visual_lossy) {
            q_g.resize(65536); q_rb.resize(65536);
            tube_g.resize(65536); tube_rb.resize(65536);
            const double s2_use = (sig_eff_sq > 1e-12) ? sig_eff_sq : 2.5e-7;
            const double ge_use = (g_eff > 1e-9) ? g_eff : 4.5e-5;
            const bool is_adobe = (cs_mode == ColorSpaceMode::ADOBE_RGB);
            q_g[0] = q_rb[0] = 0; tube_g[0] = tube_rb[0] = 0;
            q_g[65535] = q_rb[65535] = 65535; tube_g[65535] = tube_rb[65535] = 0;
            for (int i = 1; i < 65535; ++i) {
                const double s = double(i) / 65535.0;
                double u = 0.0, ds_du = 1.0;
                if (is_adobe) {
                    u = std::pow(s, 563.0 / 256.0);
                    ds_du = (256.0 / 563.0) * std::pow(std::max(1e-7, u), -307.0 / 563.0);
                } else if (s <= 0.04045) {
                    u = s / 12.92;
                    ds_du = 12.92;
                } else {
                    u = std::pow((s + 0.055) / 1.055, 2.4);
                    ds_du = (1.055 / 2.4) * std::pow(std::max(1e-7, u), -1.4 / 2.4);
                }
                const double sig_code = 65535.0 * ds_du * std::sqrt(s2_use + ge_use * u);
                const double sh_t = std::max(0.0, std::min(1.0, (s - 0.025) / 0.055));
                const int max_g = 16 + int(48.0 * sh_t);
                const double tgt = std::max(16.0, std::min(double(max_g), 1.15 * sig_code));
                const int st_g = static_cast<int>(std::bit_floor(static_cast<uint32_t>(std::clamp(int(tgt), 16, 64))));
                const int max_rb = (s < 0.04) ? 32 : 128;
                const int st_rb = std::min(max_rb, st_g << 1);
                auto q_step = [](int v, int st) -> uint16_t {
                    const int q = (v + (st >> 1)) & ~(st - 1);
                    return (uint16_t)std::max(0, std::min(65535, q));
                };
                q_g[i] = q_step(i, st_g);
                q_rb[i] = q_step(i, st_rb);
                tube_g[i] = (uint16_t)(st_g - (st_g >> 3));
                tube_rb[i] = (uint16_t)(st_rb - (st_rb >> 3));
            }
        }

        std::vector<RawTagItem> ifd0 = src_ex.ifd0_keep;
        upsert_tag(ifd0, make_u32_tag(256, (uint32_t)W));
        upsert_tag(ifd0, make_u32_tag(257, (uint32_t)H));
        {
            RawTagItem bps{258, 3, 3u, std::vector<uint8_t>(6)};
            for (int c = 0; c < 3; ++c) wr_le16(bps.data.data() + c * 2, 16);
            upsert_tag(ifd0, std::move(bps));
        }
        upsert_tag(ifd0, make_u16_tag(259, compress_deflate ? 8u : 1u));
        upsert_tag(ifd0, make_u16_tag(262, 2u));
        upsert_tag(ifd0, make_u16_tag(274, 1u));
        upsert_tag(ifd0, make_u16_tag(277, 3u));
        upsert_tag(ifd0, make_u32_tag(278, (uint32_t)rows_per_strip));
        upsert_tag(ifd0, make_u16_tag(284, 1u));
        if (compress_deflate) upsert_tag(ifd0, make_u16_tag(317, 2u));
        upsert_software_tags(ifd0, src_ex, sw_stamp);
        if (cs_mode == ColorSpaceMode::ADOBE_RGB) {
            upsert_tag(ifd0, RawTagItem{34675, 7, (uint32_t)kAdobeRgbIccProfile.size(),
                std::vector<uint8_t>(kAdobeRgbIccProfile.begin(), kAdobeRgbIccProfile.end())});
        }
        upsert_tag(ifd0, RawTagItem{273, 4, (uint32_t)n_strips, std::vector<uint8_t>((size_t)n_strips * 4, 0)});
        upsert_tag(ifd0, RawTagItem{279, 4, (uint32_t)n_strips, std::vector<uint8_t>((size_t)n_strips * 4, 0)});

        std::vector<RawTagItem> exif_tags = src_ex.exif_keep;
        upsert_tag(exif_tags, make_u16_tag(40961, (cs_mode == ColorSpaceMode::SRGB) ? 1u : 65535u));
        upsert_tag(exif_tags, make_u32_tag(40962, (uint32_t)W));
        upsert_tag(exif_tags, make_u32_tag(40963, (uint32_t)H));
        has_gps = !src_ex.gps_keep.empty();
        upsert_tag(ifd0, make_u32_tag(34665, 0));
        if (has_gps) upsert_tag(ifd0, make_u32_tag(34853, 0));

        meta = {'I', 'I', 42, 0, 8, 0, 0, 0};
        ifd0_off = append_serialized_ifd(meta, ifd0);
        exif_sub_off = append_serialized_ifd(meta, exif_tags);
        gps_sub_off = has_gps ? append_serialized_ifd(meta, src_ex.gps_keep) : 0;
        if (!ifd0_off || !exif_sub_off || (has_gps && !gps_sub_off) || meta.size() > UINT32_MAX - 15ULL) return false;
        while (meta.size() & 15u) meta.push_back(0);
        cur_off = meta.size();
        offs.assign((size_t)n_strips, 0u);
        cnts.assign((size_t)n_strips, 0u);

        fp = open_wb(tmp_path);
        if (!fp) return false;
        std::setvbuf(fp, nullptr, _IOFBF, 4 * 1024 * 1024);
        write_ok = (std::fwrite(meta.data(), 1, meta.size(), fp) == meta.size());
        cur_row = 0;
        cur_strip = 0;
        pending_count = 0;
        pending_rows.clear();
        return write_ok;
    }

    template <typename ParFn>
    bool flush_complete_strips(const uint16_t* src_rows, int n_rows, int n_threads, ParFn&& par_rows) {
        if (!fp || !write_ok || n_rows <= 0) return write_ok;
        const int batch_strips = (n_rows + rows_per_strip - 1) / rows_per_strip;
        if (!compress_deflate) {
            for (int bs = 0; bs < batch_strips; ++bs) {
                const int r0 = bs * rows_per_strip;
                const int sh = std::min(n_rows - r0, rows_per_strip);
                const uint64_t sz = uint64_t(sh) * uint64_t(W) * 6ULL;
                if (cur_strip >= n_strips || sz > UINT32_MAX || cur_off + sz > UINT32_MAX) { write_ok = false; return false; }
                if (std::fwrite(src_rows + size_t(r0) * W * 3, 1, size_t(sz), fp) != size_t(sz)) { write_ok = false; return false; }
                offs[(size_t)cur_strip] = (uint32_t)cur_off;
                cnts[(size_t)cur_strip] = (uint32_t)sz;
                cur_off += sz;
                ++cur_strip;
            }
            cur_row += n_rows;
            return true;
        }

        struct CStrip { std::vector<uint8_t> data; };
        std::vector<CStrip> cstrips((size_t)batch_strips);
        std::atomic<bool> ok{true};
        const int z_level = hq_visual_lossy ? 4 : 1;
        par_rows(batch_strips, std::max(1, n_threads), [&](int s0, int s1, int) {
            std::vector<uint16_t> pred_buf((size_t)rows_per_strip * (size_t)W * 3u);
            z_stream zs{};
            if (deflateInit(&zs, z_level) != Z_OK) { ok.store(false); return; }
            struct ZEnd { z_stream& z; ~ZEnd() { deflateEnd(&z); } } z_end{zs};
            for (int bs = s0; bs < s1; ++bs) {
                if (!ok.load(std::memory_order_relaxed)) return;
                const int r0 = bs * rows_per_strip;
                const int sh = std::min(n_rows - r0, rows_per_strip);
                for (int r = 0; r < sh; ++r) {
                    const uint16_t* src_rgb = src_rows + (size_t)(r0 + r) * (size_t)W * 3u;
                    uint16_t* dst = pred_buf.data() + (size_t)r * (size_t)W * 3u;
                    if (hq_visual_lossy) {
                        uint16_t prev[3] = {q_rb[src_rgb[0]], q_g[src_rgb[1]], q_rb[src_rgb[2]]};
                        dst[0] = prev[0]; dst[1] = prev[1]; dst[2] = prev[2];
                        for (int x = 1; x < W; ++x) {
                            const uint16_t vr = src_rgb[x * 3 + 0], vg = src_rgb[x * 3 + 1], vb = src_rgb[x * 3 + 2];
                            if (std::abs(int(vr) - int(prev[0])) <= int(tube_rb[vr])) dst[x * 3 + 0] = 0u;
                            else { const uint16_t q = q_rb[vr]; dst[x * 3 + 0] = (uint16_t)(q - prev[0]); prev[0] = q; }
                            if (std::abs(int(vg) - int(prev[1])) <= int(tube_g[vg])) dst[x * 3 + 1] = 0u;
                            else { const uint16_t q = q_g[vg]; dst[x * 3 + 1] = (uint16_t)(q - prev[1]); prev[1] = q; }
                            if (std::abs(int(vb) - int(prev[2])) <= int(tube_rb[vb])) dst[x * 3 + 2] = 0u;
                            else { const uint16_t q = q_rb[vb]; dst[x * 3 + 2] = (uint16_t)(q - prev[2]); prev[2] = q; }
                        }
                    } else {
                        dst[0] = src_rgb[0]; dst[1] = src_rgb[1]; dst[2] = src_rgb[2];
                        const int n_s = W * 3;
                        for (int c = 3; c < n_s; ++c) dst[c] = (uint16_t)(src_rgb[c] - src_rgb[c - 3]);
                    }
                }
                const uLong src_b = (uLong)((size_t)sh * (size_t)W * 6u);
                const uLong dst_b = compressBound(src_b);
                cstrips[(size_t)bs].data.resize((size_t)dst_b);
                if (deflateReset(&zs) != Z_OK) { ok.store(false); return; }
                zs.next_in = reinterpret_cast<Bytef*>(pred_buf.data());
                zs.avail_in = (uInt)src_b;
                zs.next_out = reinterpret_cast<Bytef*>(cstrips[(size_t)bs].data.data());
                zs.avail_out = (uInt)dst_b;
                if (deflate(&zs, Z_FINISH) != Z_STREAM_END) { ok.store(false); return; }
                cstrips[(size_t)bs].data.resize((size_t)zs.total_out);
            }
        }, 1);
        if (!ok.load()) { write_ok = false; return false; }

        for (int bs = 0; bs < batch_strips; ++bs) {
            const uint64_t sz = cstrips[(size_t)bs].data.size();
            if (cur_strip >= n_strips || sz > UINT32_MAX || cur_off + sz > UINT32_MAX) { write_ok = false; return false; }
            if (std::fwrite(cstrips[(size_t)bs].data.data(), 1, (size_t)sz, fp) != (size_t)sz) { write_ok = false; return false; }
            offs[(size_t)cur_strip] = (uint32_t)cur_off;
            cnts[(size_t)cur_strip] = (uint32_t)sz;
            cur_off += sz;
            ++cur_strip;
        }
        cur_row += n_rows;
        return true;
    }

    template <typename ParFn>
    bool append_rows(const uint16_t* rgb_rows, int n_rows, int n_threads, ParFn&& par_rows) {
        if (!fp || !write_ok || n_rows <= 0) return write_ok;
        int off_r = 0;
        if (pending_count > 0) {
            const int need = rows_per_strip - pending_count;
            const int take = std::min(need, n_rows);
            pending_rows.resize((size_t)rows_per_strip * (size_t)W * 3u);
            std::memcpy(pending_rows.data() + (size_t)pending_count * W * 3u, rgb_rows, (size_t)take * W * 3u * sizeof(uint16_t));
            pending_count += take;
            off_r += take;
            if (pending_count == rows_per_strip) {
                if (!flush_complete_strips(pending_rows.data(), rows_per_strip, n_threads, par_rows)) return false;
                pending_count = 0;
            }
        }
        const int rem = n_rows - off_r;
        const int full_rows = (rem / rows_per_strip) * rows_per_strip;
        if (full_rows > 0) {
            if (!flush_complete_strips(rgb_rows + (size_t)off_r * W * 3u, full_rows, n_threads, par_rows)) return false;
            off_r += full_rows;
        }
        const int tail = n_rows - off_r;
        if (tail > 0) {
            pending_rows.resize((size_t)rows_per_strip * (size_t)W * 3u);
            std::memcpy(pending_rows.data(), rgb_rows + (size_t)off_r * W * 3u, (size_t)tail * W * 3u * sizeof(uint16_t));
            pending_count = tail;
        }
        return write_ok;
    }

    template <typename ParFn>
    bool finish(int n_threads, ParFn&& par_rows) {
        if (!fp) return false;
        if (write_ok && pending_count > 0) {
            flush_complete_strips(pending_rows.data(), pending_count, n_threads, par_rows);
            pending_count = 0;
        }
        if (write_ok && (cur_row != H || cur_strip != n_strips)) write_ok = false;
        if (write_ok) {
            const uint16_t n0 = rd_u16(meta.data() + ifd0_off, false);
            for (uint16_t i = 0; i < n0; ++i) {
                uint8_t* ep = meta.data() + ifd0_off + 2u + (size_t)i * 12u;
                const uint16_t tg = rd_u16(ep, false);
                if (tg == 34665) wr_le32(ep + 8, exif_sub_off);
                else if (tg == 34853 && has_gps) wr_le32(ep + 8, gps_sub_off);
                else if (tg == 273) {
                    if (n_strips == 1) wr_le32(ep + 8, offs[0]);
                    else {
                        const uint32_t tbl_off = rd_u32(ep + 8, false);
                        for (int s = 0; s < n_strips; ++s) wr_le32(meta.data() + tbl_off + 4 * s, offs[(size_t)s]);
                    }
                } else if (tg == 279) {
                    if (n_strips == 1) wr_le32(ep + 8, cnts[0]);
                    else {
                        const uint32_t tbl_off = rd_u32(ep + 8, false);
                        for (int s = 0; s < n_strips; ++s) wr_le32(meta.data() + tbl_off + 4 * s, cnts[(size_t)s]);
                    }
                }
            }
            if (std::fflush(fp) != 0 || std::fseek(fp, 0, SEEK_SET) != 0 ||
                std::fwrite(meta.data(), 1, meta.size(), fp) != meta.size()) {
                write_ok = false;
            }
        }
        FILE* f_close = fp;
        fp = nullptr;
        pending_rows.clear();
        pending_rows.shrink_to_fit();
        return finish_output(f_close, write_ok, tmp_path, final_path, rm_file, replace_file);
    }
};

class IncrementalTiledDng14Writer {
public:
    std::string final_path;
    std::string tmp_path;
    FILE* fp = nullptr;
    void (*rm_file)(const std::string&) = nullptr;
    bool (*replace_file)(const std::string&, const std::string&) = nullptr;
    int H = 0, W = 0;
    RawDngMode mode = RawDngMode::DNG_LOSSLESS;
    uint16_t black_level_u16 = 2048;
    bool is_lin3 = false;
    bool use_tiles = true;
    int TW = 256, TH = 256;
    int ntx = 1, nty = 1, n_chunks = 1;
    int cur_row = 0, cur_chunk = 0;
    bool write_ok = false;
    uint32_t ifd0_off = 0, exif_sub_off = 0, gps_sub_off = 0;
    bool has_gps = false;
    uint64_t cur_off = 0;
    std::vector<uint8_t> meta;
    std::vector<uint32_t> offs, cnts;
    std::vector<uint16_t> enc_lut;
    std::vector<float> pending_rgb;
    int pending_rows = 0;

    ~IncrementalTiledDng14Writer() {
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
            if (rm_file && !tmp_path.empty()) rm_file(tmp_path);
        }
    }

    bool open(
        const std::string& path, int h_in, int w_in, RawDngMode mode_in,
        double sig_eff_sq, double g_eff,
        const std::string& make, const std::string& model,
        const float wb[3], const double cam_xyz[3][3], int flip, double baseline_ev,
        const ExifBundle& src_ex, const std::string& sw_stamp,
        uint16_t (*flip_to_orient)(int),
        FILE* (*open_wb)(const std::string&),
        void (*rm_fn)(const std::string&),
        bool (*rep_fn)(const std::string&, const std::string&),
        uint16_t black_u16 = 2048
    ) {
        final_path = path;
        tmp_path = path + ".tmp";
        rm_file = rm_fn;
        replace_file = rep_fn;
        H = h_in; W = w_in;
        mode = mode_in;
        black_level_u16 = black_u16;
        is_lin3 = (mode == RawDngMode::DNG_LINEAR);
        if (H <= 0 || W <= 0 || !wb || !cam_xyz || !flip_to_orient || !open_wb || !rm_file || !replace_file) return false;
        const uint64_t pixels = uint64_t(H) * uint64_t(W);
        if (mode == RawDngMode::DNG_RAW && pixels > (UINT32_MAX - 65536ULL) / 2ULL) return false;

        std::vector<RawTagItem> ifd0 = src_ex.ifd0_keep;
        upsert_tag(ifd0, make_u32_tag(254, 0u));
        upsert_tag(ifd0, make_u32_tag(256, (uint32_t)W));
        upsert_tag(ifd0, make_u32_tag(257, (uint32_t)H));
        if (is_lin3) {
            RawTagItem bps{258, 3, 3, std::vector<uint8_t>(6)};
            wr_le16(bps.data.data() + 0, 16); wr_le16(bps.data.data() + 2, 16); wr_le16(bps.data.data() + 4, 16);
            upsert_tag(ifd0, std::move(bps));
            upsert_tag(ifd0, make_u16_tag(262, 34892u));
        } else {
            upsert_tag(ifd0, make_u16_tag(258, 16u));
            upsert_tag(ifd0, make_u16_tag(262, 32803u));
        }
        upsert_tag(ifd0, make_ascii_tag(271, make));
        upsert_tag(ifd0, make_ascii_tag(272, model));
        upsert_tag(ifd0, make_u16_tag(274, flip_to_orient(flip)));
        upsert_tag(ifd0, make_u16_tag(277, is_lin3 ? 3u : 1u));
        upsert_tag(ifd0, make_u16_tag(284, 1u));
        const std::string eff_sw_stamp = (mode == RawDngMode::DNG_FP16 && sw_stamp.empty())
            ? std::string("NijiN.LiteBurstSuite " NIJIN_VERSION)
            : sw_stamp;
        upsert_software_tags(ifd0, src_ex, eff_sw_stamp);

        if (!is_lin3) {
            { RawTagItem t{33421, 3, 2, std::vector<uint8_t>(4)}; wr_le16(t.data.data(), 2); wr_le16(t.data.data() + 2, 2); upsert_tag(ifd0, t); }
            { RawTagItem t{33422, 1, 4, {0, 1, 1, 2}}; upsert_tag(ifd0, t); }
        }
        { RawTagItem t{50706, 1, 4, {1, 4, 0, 0}}; upsert_tag(ifd0, t); }
        { RawTagItem t{50707, 1, 4, {1, 4, 0, 0}}; upsert_tag(ifd0, t); }
        upsert_tag(ifd0, make_ascii_tag(50708, make + " " + model));
        if (!is_lin3) {
            { RawTagItem t{50710, 1, 3, {0, 1, 2}}; upsert_tag(ifd0, t); }
            upsert_tag(ifd0, make_u16_tag(50711, 1u));
            { RawTagItem t{50713, 3, 2, std::vector<uint8_t>(4)}; wr_le16(t.data.data(), 2); wr_le16(t.data.data() + 2, 2); upsert_tag(ifd0, t); }
            RawTagItem bl{50714, 5, 4, std::vector<uint8_t>(32, 0)};
            for (int i = 0; i < 4; ++i) { wr_le32(bl.data.data() + i * 8, (uint32_t)black_level_u16); wr_le32(bl.data.data() + i * 8 + 4, 1u); }
            upsert_tag(ifd0, bl);
            upsert_tag(ifd0, make_u32_tag(50717, (mode == RawDngMode::DNG_FP16) ? 1u : 65535u));
        } else {
            { RawTagItem t{50713, 3, 2, std::vector<uint8_t>(4)}; wr_le16(t.data.data(), 1); wr_le16(t.data.data() + 2, 1); upsert_tag(ifd0, t); }
            RawTagItem bl{50714, 5, 3, std::vector<uint8_t>(24, 0)};
            for (int i = 0; i < 3; ++i) { wr_le32(bl.data.data() + i * 8, (uint32_t)black_level_u16); wr_le32(bl.data.data() + i * 8 + 4, 1u); }
            upsert_tag(ifd0, bl);
            RawTagItem wl{50717, 4, 3, std::vector<uint8_t>(12, 0)};
            for (int i = 0; i < 3; ++i) wr_le32(wl.data.data() + i * 4, 65535u);
            upsert_tag(ifd0, wl);
        }
        {
            RawTagItem c_orig{50719, 4, 2, std::vector<uint8_t>(8, 0)};
            upsert_tag(ifd0, std::move(c_orig));
            RawTagItem c_size{50720, 4, 2, std::vector<uint8_t>(8, 0)};
            wr_le32(c_size.data.data() + 0, (uint32_t)W); wr_le32(c_size.data.data() + 4, (uint32_t)H);
            upsert_tag(ifd0, std::move(c_size));
            RawTagItem act_area{50829, 4, 4, std::vector<uint8_t>(16, 0)};
            wr_le32(act_area.data.data() + 8, (uint32_t)H); wr_le32(act_area.data.data() + 12, (uint32_t)W);
            upsert_tag(ifd0, std::move(act_area));
        }
        {
            RawTagItem cm{50721, 10, 9, std::vector<uint8_t>(72, 0)};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    int32_t num = (int32_t)std::llround(cam_xyz[r][c] * 10000.0);
                    int idx = r * 3 + c;
                    wr_le32(cm.data.data() + idx * 8 + 0, (uint32_t)num);
                    wr_le32(cm.data.data() + idx * 8 + 4, 10000u);
                }
            }
            upsert_tag(ifd0, cm);
        }
        {
            RawTagItem asn{50728, 5, 3, std::vector<uint8_t>(24, 0)};
            const double min_wb = std::min({double(wb[0]), double(wb[1]), double(wb[2])});
            for (int c = 0; c < 3; ++c) {
                const uint32_t num = (uint32_t)std::llround((min_wb / wb[c]) * 100000000.0);
                if (!num) return false;
                wr_le32(asn.data.data() + c * 8 + 0, num);
                wr_le32(asn.data.data() + c * 8 + 4, 100000000u);
            }
            upsert_tag(ifd0, asn);
        }
        {
            RawTagItem bev{50730, 10, 1, std::vector<uint8_t>(8, 0)};
            int32_t num = (int32_t)std::llround(baseline_ev * 1000.0);
            wr_le32(bev.data.data() + 0, (uint32_t)num); wr_le32(bev.data.data() + 4, 1000u);
            upsert_tag(ifd0, bev);
        }
        upsert_tag(ifd0, make_u16_tag(50778, 21u));
        if (sig_eff_sq > 0.0 || g_eff > 0.0) {
            RawTagItem np{51041, 12, 2, std::vector<uint8_t>(16, 0)};
            const double vals[2] = {g_eff, sig_eff_sq};
            for (int i = 0; i < 2; ++i) {
                const uint64_t bits = std::bit_cast<uint64_t>(vals[i]);
                wr_le32(np.data.data() + i * 8, (uint32_t)bits);
                wr_le32(np.data.data() + i * 8 + 4, (uint32_t)(bits >> 32));
            }
            upsert_tag(ifd0, std::move(np));
        }

        use_tiles = (mode != RawDngMode::DNG_RAW);
        TW = (!use_tiles || W > 256) ? 256 : std::max(16, ((W / 2) & ~1));
        while (use_tiles && !is_lin3 && W == 4 * TW && TW >= 32) TW /= 2;
        TH = (!use_tiles || H > 256) ? 256 : std::max(8, ((H / 2) & ~1));
        if (is_lin3) { TW = (TW + 15) & ~15; TH = (TH + 15) & ~15; }
        ntx = use_tiles ? (1 + (W - 1) / TW) : 1;
        nty = use_tiles ? (1 + (H - 1) / TH) : ((H + 255) / 256);
        n_chunks = use_tiles ? (ntx * nty) : nty;
        if (!use_tiles) TH = 256;

        if (mode == RawDngMode::DNG_HQ) {
            const double s2_base = std::max(4e-8, std::min(2.5e-7, 0.06 * sig_eff_sq));
            const double g_base  = std::max(1.5e-5, 0.11 * g_eff);
            const double ped_f   = static_cast<double>(black_level_u16);
            const double span_f  = std::max(1.0, 65535.0 - ped_f);
            std::vector<uint16_t> dec_lut;
            dec_lut.reserve(4096);
            dec_lut.push_back(0);
            if (black_level_u16 > 0) {
                const double sig_neg = std::sqrt(s2_base);
                const double step_neg = std::max(1.0 / 16383.0, std::min(0.004, 0.55 * sig_neg));
                double v_cur = -(ped_f / span_f) + step_neg;
                while (v_cur < 0.0 && (int)dec_lut.size() < 4096) {
                    uint16_t lin16 = (uint16_t)std::max(1L, std::min<long>((long)black_level_u16 - 1L, std::lround(ped_f + v_cur * span_f)));
                    if (lin16 > dec_lut.back()) dec_lut.push_back(lin16);
                    v_cur += step_neg;
                }
                if (dec_lut.back() < black_level_u16) dec_lut.push_back(black_level_u16);
            }
            double u_cur = 0.0;
            while (u_cur < 1.0 && (int)dec_lut.size() < 16383) {
                double sig_u = std::sqrt(s2_base + g_base * u_cur);
                u_cur += std::max(1.0 / 16383.0, std::min(0.008, 0.55 * sig_u));
                if (u_cur >= 1.0) break;
                uint16_t lin16 = (uint16_t)std::max(1L, std::min(65534L, std::lround(ped_f + u_cur * span_f)));
                if (lin16 > dec_lut.back()) dec_lut.push_back(lin16);
            }
            dec_lut.push_back(65535u);
            const int n_q = (int)dec_lut.size();
            RawTagItem lin_tbl{50712, 3, (uint32_t)n_q, std::vector<uint8_t>((size_t)n_q * 2)};
            for (int q = 0; q < n_q; ++q) wr_le16(lin_tbl.data.data() + 2 * q, dec_lut[q]);
            upsert_tag(ifd0, std::move(lin_tbl));
            enc_lut.resize(65536);
            int q_cur = 0;
            for (int v = 0; v <= 65535; ++v) {
                while (q_cur + 1 < n_q && std::abs((int)dec_lut[q_cur + 1] - v) <= std::abs((int)dec_lut[q_cur] - v)) ++q_cur;
                enc_lut[v] = (uint16_t)q_cur;
            }
        }

        if (mode == RawDngMode::DNG_LOSSLESS || mode == RawDngMode::DNG_HQ || mode == RawDngMode::DNG_LINEAR) {
            upsert_tag(ifd0, make_u16_tag(259, 7u));
            upsert_tag(ifd0, make_u32_tag(322, (uint32_t)TW));
            upsert_tag(ifd0, make_u32_tag(323, (uint32_t)TH));
            upsert_tag(ifd0, RawTagItem{324, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
            upsert_tag(ifd0, RawTagItem{325, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
        } else if (mode == RawDngMode::DNG_FP16) {
            upsert_tag(ifd0, make_u16_tag(259, 8u));
            upsert_tag(ifd0, make_u16_tag(317, 34894u));
            upsert_tag(ifd0, make_u16_tag(339, 3u));
            upsert_tag(ifd0, make_u32_tag(322, (uint32_t)TW));
            upsert_tag(ifd0, make_u32_tag(323, (uint32_t)TH));
            upsert_tag(ifd0, RawTagItem{324, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
            upsert_tag(ifd0, RawTagItem{325, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
        } else {
            upsert_tag(ifd0, make_u16_tag(259, 1u));
            upsert_tag(ifd0, make_u32_tag(278, (uint32_t)TH));
            upsert_tag(ifd0, RawTagItem{273, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
            upsert_tag(ifd0, RawTagItem{279, 4, (uint32_t)n_chunks, std::vector<uint8_t>((size_t)n_chunks * 4, 0)});
        }

        std::vector<RawTagItem> exif_tags = src_ex.exif_keep;
        upsert_tag(exif_tags, make_u16_tag(40961, 65535u));
        upsert_tag(exif_tags, make_u32_tag(40962, (uint32_t)W));
        upsert_tag(exif_tags, make_u32_tag(40963, (uint32_t)H));
        has_gps = !src_ex.gps_keep.empty();
        upsert_tag(ifd0, make_u32_tag(34665, 0));
        if (has_gps) upsert_tag(ifd0, make_u32_tag(34853, 0));

        meta = {'I', 'I', 42, 0, 8, 0, 0, 0};
        ifd0_off = append_serialized_ifd(meta, ifd0);
        exif_sub_off = append_serialized_ifd(meta, exif_tags);
        gps_sub_off = has_gps ? append_serialized_ifd(meta, src_ex.gps_keep) : 0;
        if (!ifd0_off || !exif_sub_off || (has_gps && !gps_sub_off) || meta.size() > UINT32_MAX - 15ULL) return false;
        while (meta.size() & 15u) meta.push_back(0);
        cur_off = meta.size();
        offs.assign((size_t)n_chunks, 0u);
        cnts.assign((size_t)n_chunks, 0u);

        fp = open_wb(tmp_path);
        if (!fp) return false;
        std::setvbuf(fp, nullptr, _IOFBF, 4 * 1024 * 1024);
        write_ok = (std::fwrite(meta.data(), 1, meta.size(), fp) == meta.size());
        cur_row = 0;
        cur_chunk = 0;
        pending_rows = 0;
        pending_rgb.clear();
        return write_ok;
    }

    static inline uint16_t quant_u16_dng(float v) noexcept {
        if (!(v > 0.0f)) return 0u;
        if (v >= 65535.0f) return 65535u;
        return static_cast<uint16_t>(v + 0.5f);
    }

    static inline float dng_tpdf_dither(uint64_t seed) noexcept {
        auto mix = [](uint64_t x) noexcept {
            x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27; x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        const uint64_t h = mix(seed);
        const float u1 = float(h & 0xFFFFFFu) * (1.0f / 16777216.0f);
        const float u2 = float((h >> 24) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return u1 - u2;
    }

    template <typename ParFn>
    bool flush_tile_band(const float* band_rgb, int band_h, int n_threads, float raw_dither, ParFn&& par_rows) {
        if (!fp || !write_ok || band_h <= 0) return write_ok;
        const float ped_f = static_cast<float>(black_level_u16);
        const float span_f = 65535.0f - ped_f;
        const float eff_dith = (mode == RawDngMode::DNG_HQ) ? 0.0f : raw_dither;

        if (!use_tiles) {
            std::vector<uint16_t> sbuf((size_t)band_h * (size_t)W);
            for (int r = 0; r < band_h; ++r) {
                const int gr = cur_row + r;
                const int ch_e = (gr & 1) ? 1 : 0, ch_o = (gr & 1) ? 2 : 1;
                const float* srow = band_rgb + (size_t)r * (size_t)W * 3u;
                uint16_t* drow = sbuf.data() + (size_t)r * (size_t)W;
                for (int c = 0; c < W; ++c) {
                    const int ch = (c & 1) ? ch_o : ch_e;
                    const uint64_t idx = uint64_t(gr) * uint64_t(W) + uint64_t(c);
                    const float dn = (eff_dith == 0.0f) ? 0.0f : (eff_dith * dng_tpdf_dither(idx * 4ULL + 1ULL));
                    drow[c] = quant_u16_dng(ped_f + srow[c * 3 + ch] * span_f + dn);
                }
            }
            const uint64_t sz = uint64_t(band_h) * uint64_t(W) * 2ULL;
            if (cur_chunk >= n_chunks || sz > UINT32_MAX || cur_off + sz > UINT32_MAX) { write_ok = false; return false; }
            if (std::fwrite(sbuf.data(), 1, (size_t)sz, fp) != (size_t)sz) { write_ok = false; return false; }
            offs[(size_t)cur_chunk] = (uint32_t)cur_off;
            cnts[(size_t)cur_chunk] = (uint32_t)sz;
            cur_off += sz;
            ++cur_chunk;
            cur_row += band_h;
            return true;
        }

        std::vector<std::vector<uint8_t>> blobs((size_t)ntx);
        std::atomic<bool> ok{true};
        par_rows(ntx, std::max(1, n_threads), [&](int t0, int t1, int) {
            if (mode == RawDngMode::DNG_LOSSLESS || mode == RawDngMode::DNG_HQ) {
                const int bits_P = (mode == RawDngMode::DNG_HQ) ? 14 : 16;
                std::vector<uint16_t> tbuf((size_t)TH * (size_t)TW);
                for (int tx_i = t0; tx_i < t1; ++tx_i) {
                    const int tx = tx_i * TW;
                    for (int r = 0; r < TH; ++r) {
                        int lr = r;
                        if (cur_row + lr >= H) {
                            int sr = std::max(0, H - 1 - ((H - 1 - ((cur_row + r) & 1)) & 1));
                            lr = std::clamp(sr - cur_row, 0, std::max(0, band_h - 1));
                        }
                        const int gr = cur_row + lr;
                        const int ch_e = (gr & 1) ? 1 : 0, ch_o = (gr & 1) ? 2 : 1;
                        const float* srow = band_rgb + (size_t)lr * (size_t)W * 3u;
                        uint16_t* drow = tbuf.data() + (size_t)r * (size_t)TW;
                        for (int c = 0; c < TW; ++c) {
                            int sc = tx + c;
                            if (sc >= W) sc = std::max(0, W - 1 - ((W - 1 - (sc & 1)) & 1));
                            const int ch = (sc & 1) ? ch_o : ch_e;
                            const uint64_t idx = uint64_t(gr) * uint64_t(W) + uint64_t(sc);
                            const float dn = (eff_dith == 0.0f) ? 0.0f : (eff_dith * dng_tpdf_dither(idx * 4ULL + 1ULL));
                            const uint16_t v = quant_u16_dng(ped_f + srow[sc * 3 + ch] * span_f + dn);
                            drow[c] = (mode == RawDngMode::DNG_HQ) ? enc_lut[v] : v;
                        }
                    }
                    encode_ljpeg_sof3_tile_2c(tbuf.data(), TH, TW, bits_P, blobs[(size_t)tx_i]);
                }
            } else if (mode == RawDngMode::DNG_FP16) {
                std::vector<uint8_t> raw_tile((size_t)TH * (size_t)TW * 2u);
                std::vector<uint8_t> delta_row((size_t)TW * 2u);
                for (int tx_i = t0; tx_i < t1; ++tx_i) {
                    if (!ok.load(std::memory_order_relaxed)) return;
                    const int tx = tx_i * TW;
                    for (int r = 0; r < TH; ++r) {
                        const int sr = cur_row + r;
                        uint8_t* msb_p = delta_row.data();
                        uint8_t* lsb_p = delta_row.data() + TW;
                        for (int c = 0; c < TW; ++c) {
                            const int sc = tx + c;
                            uint16_t h16 = 0;
                            if (sr < H && sc < W && r < band_h) {
                                const int ch = ((sr & 1) == 0 && (sc & 1) == 0) ? 0 : (((sr & 1) == 1 && (sc & 1) == 1) ? 2 : 1);
                                h16 = f32_to_f16_signed_bits(band_rgb[((size_t)r * W + sc) * 3u + ch]);
                            }
                            msb_p[c] = (uint8_t)(h16 >> 8);
                            lsb_p[c] = (uint8_t)(h16 & 0xFFu);
                        }
                        uint8_t* out_r = raw_tile.data() + (size_t)r * TW * 2u;
                        out_r[0] = delta_row[0];
                        out_r[1] = delta_row[1];
                        for (int i = 2; i < TW * 2; ++i) out_r[i] = (uint8_t)(delta_row[i] - delta_row[i - 2]);
                    }
                    uLong src_b = (uLong)raw_tile.size();
                    uLong dst_b = compressBound(src_b);
                    blobs[(size_t)tx_i].resize((size_t)dst_b);
                    if (compress2(blobs[(size_t)tx_i].data(), &dst_b, raw_tile.data(), src_b, 5) != Z_OK) {
                        ok.store(false); return;
                    }
                    blobs[(size_t)tx_i].resize((size_t)dst_b);
                }
            } else if (mode == RawDngMode::DNG_LINEAR) {
                std::vector<uint16_t> tile_rgb((size_t)TH * (size_t)TW * 3u);
                for (int tx_i = t0; tx_i < t1; ++tx_i) {
                    if (!ok.load(std::memory_order_relaxed)) return;
                    const int tx = tx_i * TW;
                    for (int r = 0; r < TH; ++r) {
                        const int lr = std::min(std::max(0, band_h - 1), r);
                        uint16_t* drow = tile_rgb.data() + (size_t)r * TW * 3u;
                        for (int c = 0; c < TW; ++c) {
                            const int sc = std::min(W - 1, tx + c);
                            const float* p = band_rgb + ((size_t)lr * W + sc) * 3u;
                            for (int k = 0; k < 3; ++k) {
                                if (!std::isfinite(p[k])) { ok.store(false); return; }
                                const int iv = (int)std::lrintf(std::max(0.0f, std::min(65535.0f, ped_f + p[k] * span_f)));
                                drow[c * 3 + k] = (uint16_t)std::max(0, std::min(65535, iv));
                            }
                        }
                    }
                    encode_ljpeg_sof3_tile<3>(tile_rgb.data(), TH, TW, 16, blobs[(size_t)tx_i]);
                }
            }
        }, 1);
        if (!ok.load()) { write_ok = false; return false; }

        for (int tx_i = 0; tx_i < ntx; ++tx_i) {
            const uint64_t sz = blobs[(size_t)tx_i].size();
            if (cur_chunk >= n_chunks || sz > UINT32_MAX || cur_off + sz > UINT32_MAX) { write_ok = false; return false; }
            if (std::fwrite(blobs[(size_t)tx_i].data(), 1, (size_t)sz, fp) != (size_t)sz) { write_ok = false; return false; }
            offs[(size_t)cur_chunk] = (uint32_t)cur_off;
            cnts[(size_t)cur_chunk] = (uint32_t)sz;
            cur_off += sz;
            ++cur_chunk;
        }
        cur_row += band_h;
        return true;
    }

    template <typename ParFn>
    bool append_rgb_rows(const float* rgb_rows, int n_rows, int n_threads, float raw_dither, ParFn&& par_rows) {
        if (!fp || !write_ok || n_rows <= 0) return write_ok;
        int off_r = 0;
        if (pending_rows > 0) {
            const int need = TH - pending_rows;
            const int take = std::min(need, n_rows);
            pending_rgb.resize((size_t)TH * (size_t)W * 3u);
            std::memcpy(pending_rgb.data() + (size_t)pending_rows * W * 3u, rgb_rows, (size_t)take * W * 3u * sizeof(float));
            pending_rows += take;
            off_r += take;
            if (pending_rows == TH) {
                if (!flush_tile_band(pending_rgb.data(), TH, n_threads, raw_dither, par_rows)) return false;
                pending_rows = 0;
            }
        }
        while (n_rows - off_r >= TH) {
            if (!flush_tile_band(rgb_rows + (size_t)off_r * W * 3u, TH, n_threads, raw_dither, par_rows)) return false;
            off_r += TH;
        }
        const int tail = n_rows - off_r;
        if (tail > 0) {
            pending_rgb.resize((size_t)TH * (size_t)W * 3u);
            std::memcpy(pending_rgb.data(), rgb_rows + (size_t)off_r * W * 3u, (size_t)tail * W * 3u * sizeof(float));
            pending_rows = tail;
        }
        return write_ok;
    }

    template <typename ParFn>
    bool finish(int n_threads, float raw_dither, ParFn&& par_rows) {
        if (!fp) return false;
        if (write_ok && pending_rows > 0) {
            flush_tile_band(pending_rgb.data(), pending_rows, n_threads, raw_dither, par_rows);
            pending_rows = 0;
        }
        if (write_ok && (cur_row != H || cur_chunk != n_chunks)) write_ok = false;
        if (write_ok) {
            const uint16_t n0 = rd_u16(meta.data() + ifd0_off, false);
            const uint16_t off_tag = use_tiles ? 324u : 273u;
            const uint16_t cnt_tag = use_tiles ? 325u : 279u;
            for (uint16_t i = 0; i < n0; ++i) {
                uint8_t* ep = meta.data() + ifd0_off + 2u + (size_t)i * 12u;
                const uint16_t tg = rd_u16(ep, false);
                if (tg == 34665) wr_le32(ep + 8, exif_sub_off);
                else if (tg == 34853 && has_gps) wr_le32(ep + 8, gps_sub_off);
                else if (tg == off_tag) {
                    if (n_chunks == 1) wr_le32(ep + 8, offs[0]);
                    else {
                        const uint32_t tbl_off = rd_u32(ep + 8, false);
                        for (int k = 0; k < n_chunks; ++k) wr_le32(meta.data() + tbl_off + 4 * k, offs[(size_t)k]);
                    }
                } else if (tg == cnt_tag) {
                    if (n_chunks == 1) wr_le32(ep + 8, cnts[0]);
                    else {
                        const uint32_t tbl_off = rd_u32(ep + 8, false);
                        for (int k = 0; k < n_chunks; ++k) wr_le32(meta.data() + tbl_off + 4 * k, cnts[(size_t)k]);
                    }
                }
            }
            if (std::fflush(fp) != 0 || std::fseek(fp, 0, SEEK_SET) != 0 ||
                std::fwrite(meta.data(), 1, meta.size(), fp) != meta.size()) {
                write_ok = false;
            }
        }
        FILE* f_close = fp;
        fp = nullptr;
        pending_rgb.clear();
        pending_rgb.shrink_to_fit();
        return finish_output(f_close, write_ok, tmp_path, final_path, rm_file, replace_file);
    }
};

} // namespace heraw_io
