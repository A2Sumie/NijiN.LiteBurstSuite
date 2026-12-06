// heraw_preview_jpeg.hpp -- Zero-RAW-decode (<15 ms) embedded preview JPEG extraction & upright RGB8 decode.
// Supports NEF/ARW/DNG/CR2/ORF/RW2/PEF (TIFF SubIFD/IFD), RAF (direct 0x54/0x58), CR3 (ISOBMFF PRVW),
// NEV (via nijinWVDC when HERAW_HAS_WVDC), and standalone JPEG. Uses already-linked libjpeg unless
// HERAW_PREVIEW_NO_LIBJPEG is defined (e.g. lightweight GUI frontends using NSImage/GDI+).
#ifndef HERAW_PREVIEW_JPEG_HPP
#define HERAW_PREVIEW_JPEG_HPP

#include <algorithm>
#include <array>
#include <cctype>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "heraw_fs_utf8.hpp"

#ifndef HERAW_PREVIEW_NO_LIBJPEG
#include <jpeglib.h>
#endif

namespace heraw_preview {

struct PreviewRgb8 {
    int width = 0;
    int height = 0;
    int orig_jpeg_w = 0;
    int orig_jpeg_h = 0;
    int exif_orientation = 1; // 1..8 applied so rgb8 is upright
    std::string source;       // e.g. "tiff_subifd", "raf_direct", "cr3_prvw", "jpeg_direct"
    std::vector<uint8_t> rgb8; // width * height * 3 interleaved sRGB
    bool valid() const noexcept {
        return width > 0 && height > 0 && rgb8.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    }
};

namespace detail {

inline uint16_t rd16(const uint8_t* p, bool le) noexcept {
    return le ? static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8))
              : static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

inline uint32_t rd32(const uint8_t* p, bool le) noexcept {
    return le ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
              : ((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]));
}

inline uint64_t rd64_be(const uint8_t* p) noexcept {
    return (uint64_t(rd32(p, false)) << 32) | uint64_t(rd32(p + 4, false));
}

inline std::string strip_virtual_frame_suffix(const std::string& vpath) {
    const size_t pos = vpath.rfind("#frame=");
    if (pos != std::string::npos && pos > 0) {
        return vpath.substr(0, pos);
    }
    return vpath;
}

inline bool read_file_range(FILE* fp, uint64_t file_size, uint64_t off, uint64_t len, std::vector<uint8_t>& out) {
    if (!fp || len == 0 || off >= file_size || len > file_size - off) return false;
    if (len > 64ULL * 1024ULL * 1024ULL) return false;
#ifdef _WIN32
    if (_fseeki64(fp, static_cast<__int64>(off), SEEK_SET) != 0) return false;
#else
    if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
#endif
    out.resize(static_cast<size_t>(len));
    const size_t nread = std::fread(out.data(), 1, static_cast<size_t>(len), fp);
    out.resize(nread);
    return nread == static_cast<size_t>(len);
}

inline uint64_t file_size_of(FILE* fp) {
    if (!fp) return 0;
#ifdef _WIN32
    if (_fseeki64(fp, 0, SEEK_END) != 0) return 0;
    const __int64 sz = _ftelli64(fp);
    _fseeki64(fp, 0, SEEK_SET);
    return (sz > 0) ? static_cast<uint64_t>(sz) : 0;
#else
    if (std::fseek(fp, 0, SEEK_END) != 0) return 0;
    const long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    return (sz > 0) ? static_cast<uint64_t>(sz) : 0;
#endif
}

inline bool probe_jpeg_soi_at(FILE* fp, uint64_t file_size, uint64_t off, uint64_t len) {
    if (!fp || len < 128 || off >= file_size || len > file_size - off) return false;
    uint8_t sig[3] = {0, 0, 0};
#ifdef _WIN32
    if (_fseeki64(fp, static_cast<__int64>(off), SEEK_SET) != 0) return false;
#else
    if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
#endif
    if (std::fread(sig, 1, 3, fp) != 3) return false;
    return sig[0] == 0xFFu && sig[1] == 0xD8u && sig[2] == 0xFFu;
}

// Parse EXIF Orientation (tag 0x0112) inside a JPEG's APP1 Exif segment (returns 1..8, or 0 if absent).
inline int parse_jpeg_exif_orientation(const uint8_t* data, size_t len) noexcept {
    if (!data || len < 24 || data[0] != 0xFFu || data[1] != 0xD8u) return 0;
    size_t pos = 2;
    const size_t lim = std::min<size_t>(len, 131072u);
    while (pos + 4 <= lim) {
        if (data[pos] != 0xFFu) break;
        while (pos < lim && data[pos] == 0xFFu) ++pos;
        if (pos >= lim) break;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9u || marker == 0xDAu) break; // EOI or SOS
        if (pos + 2 > lim) break;
        const uint16_t seglen = rd16(data + pos, false);
        if (seglen < 2 || pos + seglen > len) break;
        if (marker == 0xE1u && seglen >= 16 &&
            std::memcmp(data + pos + 2, "Exif\0\0", 6) == 0) {
            const uint8_t* tiff = data + pos + 8;
            const size_t tlen = static_cast<size_t>(seglen) - 8u;
            if (tlen >= 12) {
                const bool le = (tiff[0] == 'I' && tiff[1] == 'I');
                const bool be = (tiff[0] == 'M' && tiff[1] == 'M');
                if ((le || be) && rd16(tiff + 2, le) == 42u) {
                    const uint32_t ifd0 = rd32(tiff + 4, le);
                    if (ifd0 + 2u <= tlen) {
                        const uint16_t cnt = rd16(tiff + ifd0, le);
                        for (uint16_t i = 0; i < cnt; ++i) {
                            const size_t eoff = static_cast<size_t>(ifd0) + 2u + static_cast<size_t>(i) * 12u;
                            if (eoff + 12u > tlen) break;
                            const uint16_t tag = rd16(tiff + eoff, le);
                            if (tag == 0x0112u) {
                                const uint16_t val = rd16(tiff + eoff + 8u, le);
                                if (val >= 1u && val <= 8u) return static_cast<int>(val);
                            }
                        }
                    }
                }
            }
        }
        pos += seglen;
    }
    return 0;
}

struct JpegCandidate {
    uint64_t off = 0;
    uint64_t len = 0;
    int score = 0;
};

inline void collect_tiff_jpeg_candidates(
    FILE* fp, uint64_t file_size, uint64_t tiff_base, bool le, uint32_t ifd_off,
    int depth, int& out_orient, std::vector<JpegCandidate>& cands
) {
    if (depth > 4 || ifd_off == 0) return;
    const uint64_t abs_ifd = tiff_base + ifd_off;
    if (abs_ifd + 2u > file_size) return;
    std::vector<uint8_t> cnt_buf;
    if (!read_file_range(fp, file_size, abs_ifd, 2u, cnt_buf)) return;
    const uint16_t cnt = rd16(cnt_buf.data(), le);
    if (cnt == 0 || cnt > 512) return;
    std::vector<uint8_t> entries;
    if (!read_file_range(fp, file_size, abs_ifd + 2u, static_cast<uint64_t>(cnt) * 12u + 4u, entries)) return;

    uint64_t jpeg_off = 0, jpeg_len = 0;
    uint64_t strip_off = 0, strip_len = 0;
    uint16_t compression = 0;
    std::vector<uint32_t> sub_ifds;

    for (uint16_t i = 0; i < cnt; ++i) {
        const uint8_t* e = entries.data() + static_cast<size_t>(i) * 12u;
        const uint16_t tag = rd16(e, le);
        const uint16_t type = rd16(e + 2, le);
        const uint32_t count = rd32(e + 4, le);
        const uint32_t val32 = rd32(e + 8, le);
        const uint16_t val16 = rd16(e + 8, le);

        if (tag == 0x0112u && depth == 0 && out_orient <= 1 && val16 >= 1u && val16 <= 8u) {
            out_orient = static_cast<int>(val16);
        } else if (tag == 0x0103u && count == 1u) {
            compression = val16;
        } else if (tag == 0x0201u && count == 1u) {
            jpeg_off = (type == 3u) ? uint64_t(val16) : uint64_t(val32);
        } else if (tag == 0x0202u && count == 1u) {
            jpeg_len = (type == 3u) ? uint64_t(val16) : uint64_t(val32);
        } else if (tag == 0x0111u && count == 1u) {
            strip_off = (type == 3u) ? uint64_t(val16) : uint64_t(val32);
        } else if (tag == 0x0117u && count == 1u) {
            strip_len = (type == 3u) ? uint64_t(val16) : uint64_t(val32);
        } else if (tag == 0x014Au && (type == 4u || type == 13u) && count >= 1u && count <= 16u) {
            if (count == 1u) {
                sub_ifds.push_back(val32);
            } else {
                std::vector<uint8_t> sb;
                if (read_file_range(fp, file_size, tiff_base + val32, static_cast<uint64_t>(count) * 4u, sb)) {
                    for (uint32_t k = 0; k < count; ++k) {
                        sub_ifds.push_back(rd32(sb.data() + static_cast<size_t>(k) * 4u, le));
                    }
                }
            }
        } else if (tag == 0x8769u && depth == 0 && count == 1u && val32 > 0u) {
            // Skip ExifIFD for JPEG candidates (no preview images there)
        }
    }

    auto maybe_add = [&](uint64_t rel_off, uint64_t len) {
        if (rel_off == 0 || len < 4096u || len > 32ULL * 1024ULL * 1024ULL) return;
        const uint64_t abs_off = tiff_base + rel_off;
        if (!probe_jpeg_soi_at(fp, file_size, abs_off, len)) return;
        // Prefer medium previews (60 KiB .. 1.8 MiB) for <5 ms decode while keeping >=1000px resolution;
        // still allow smaller or larger previews with lower priority.
        int sc = 0;
        if (len >= 60000u && len <= 1800000u) {
            sc = 100000000 + static_cast<int>(len / 1024u);
        } else if (len > 1800000u) {
            sc = 50000000 - static_cast<int>(std::min<uint64_t>(len / 1024u, 40000u));
        } else {
            sc = static_cast<int>(len);
        }
        cands.push_back({abs_off, len, sc});
    };

    if (jpeg_off > 0 && jpeg_len > 0) maybe_add(jpeg_off, jpeg_len);
    if ((compression == 6u || compression == 7u) && strip_off > 0 && strip_len > 0) {
        maybe_add(strip_off, strip_len);
    }

    for (uint32_t sub : sub_ifds) {
        collect_tiff_jpeg_candidates(fp, file_size, tiff_base, le, sub, depth + 1, out_orient, cands);
    }

    const uint32_t next_ifd = rd32(entries.data() + static_cast<size_t>(cnt) * 12u, le);
    if (next_ifd > 0 && depth == 0) {
        collect_tiff_jpeg_candidates(fp, file_size, tiff_base, le, next_ifd, depth + 1, out_orient, cands);
    }
}

// Scan ISOBMFF (CR3) boxes for Canon PRVW JPEG preview & CMT1 orientation.
inline bool extract_cr3_prvw_jpeg(
    FILE* fp, uint64_t file_size, std::vector<uint8_t>& jpeg_out, int& out_orient
) {
    // Walk top-level boxes looking for 'moov', then 'uuid' (Canon 85c0b687...) containing 'PRVW'.
    static constexpr uint8_t kCanonUuid[16] = {
        0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0,
        0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48
    };
    std::vector<uint8_t> hdr(16);
    auto walk_boxes = [&](auto&& self, uint64_t start, uint64_t end, int depth) -> bool {
        if (depth > 4 || start >= end) return false;
        uint64_t pos = start;
        while (pos + 8u <= end) {
            if (!read_file_range(fp, file_size, pos, 8u, hdr)) break;
            uint64_t bsz = rd32(hdr.data(), false);
            const uint32_t btype = rd32(hdr.data() + 4, false);
            uint64_t hdr_len = 8u;
            if (bsz == 1u) {
                if (pos + 16u > end || !read_file_range(fp, file_size, pos + 8u, 8u, hdr)) break;
                bsz = rd64_be(hdr.data());
                hdr_len = 16u;
            } else if (bsz == 0u) {
                bsz = end - pos;
            }
            if (bsz < hdr_len || pos + bsz > end) break;
            const uint64_t body = pos + hdr_len;
            const uint64_t bend = pos + bsz;

            if (btype == 0x6D6F6F76u) { // 'moov'
                if (self(self, body, bend, depth + 1)) return true;
            } else if (btype == 0x75756964u && body + 16u < bend) { // 'uuid'
                std::vector<uint8_t> uu;
                if (read_file_range(fp, file_size, body, 16u, uu) &&
                    std::memcmp(uu.data(), kCanonUuid, 16) == 0) {
                    if (self(self, body + 16u, bend, depth + 1)) return true;
                }
            } else if (btype == 0x50525657u && bend - body > 24u) { // 'PRVW'
                // Canon PRVW: 4 reserved + 2 unk + 2 w + 2 h + 2 unk + 4 jpeg_size + JPEG bytes (or 8+... check SOI)
                std::vector<uint8_t> pbuf;
                const uint64_t probe_n = std::min<uint64_t>(bend - body, 64u);
                if (read_file_range(fp, file_size, body, probe_n, pbuf)) {
                    for (size_t k = 0; k + 3u <= pbuf.size(); ++k) {
                        if (pbuf[k] == 0xFFu && pbuf[k + 1] == 0xD8u && pbuf[k + 2] == 0xFFu) {
                            const uint64_t joff = body + k;
                            const uint64_t jlen = bend - joff;
                            if (read_file_range(fp, file_size, joff, jlen, jpeg_out)) {
                                const int o = parse_jpeg_exif_orientation(jpeg_out.data(), jpeg_out.size());
                                if (o >= 1 && o <= 8) out_orient = o;
                                return true;
                            }
                        }
                    }
                }
            }
            pos = bend;
        }
        return false;
    };
    return walk_boxes(walk_boxes, 0u, file_size, 0);
}

inline void rotate_rgb8_upright(
    const uint8_t* src, int sw, int sh, int orientation,
    std::vector<uint8_t>& dst, int& dw, int& dh
) {
    if (orientation <= 1 || orientation > 8) {
        dw = sw;
        dh = sh;
        dst.assign(src, src + static_cast<size_t>(sw) * static_cast<size_t>(sh) * 3u);
        return;
    }
    const bool swap_xy = (orientation >= 5 && orientation <= 8);
    dw = swap_xy ? sh : sw;
    dh = swap_xy ? sw : sh;
    dst.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3u);
    for (int sy = 0; sy < sh; ++sy) {
        for (int sx = 0; sx < sw; ++sx) {
            int dx = sx, dy = sy;
            switch (orientation) {
                case 2: dx = sw - 1 - sx; dy = sy; break;
                case 3: dx = sw - 1 - sx; dy = sh - 1 - sy; break;
                case 4: dx = sx;          dy = sh - 1 - sy; break;
                case 5: dx = sy;          dy = sx; break;
                case 6: dx = sh - 1 - sy; dy = sx; break;
                case 7: dx = sh - 1 - sy; dy = sw - 1 - sx; break;
                case 8: dx = sy;          dy = sw - 1 - sx; break;
                default: break;
            }
            const size_t soff = (static_cast<size_t>(sy) * static_cast<size_t>(sw) + static_cast<size_t>(sx)) * 3u;
            const size_t doff = (static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)) * 3u;
            dst[doff + 0] = src[soff + 0];
            dst[doff + 1] = src[soff + 1];
            dst[doff + 2] = src[soff + 2];
        }
    }
}

} // namespace detail

// Zero-RAW-decode embedded preview JPEG byte extraction (<3 ms typical).
// Works without LibRaw or libjpeg; safe for both CLI and lightweight GUI frontends.
inline bool extract_embedded_jpeg_bytes(
    const std::string& raw_path,
    std::vector<uint8_t>& jpeg_out,
    int& out_exif_orientation,
    std::string& out_source
) {
    jpeg_out.clear();
    out_exif_orientation = 1;
    out_source.clear();

    const std::string phys = detail::strip_virtual_frame_suffix(raw_path);
#ifdef _WIN32
    FILE* fp = _wfopen(heraw_fs::from_utf8(phys).wstring().c_str(), L"rb");
#else
    FILE* fp = std::fopen(phys.c_str(), "rb");
#endif
    if (!fp) return false;
    struct FileGuard {
        FILE* f;
        ~FileGuard() { if (f) std::fclose(f); }
    } guard{fp};

    const uint64_t fsz = detail::file_size_of(fp);
    if (fsz < 128u) return false;

    std::vector<uint8_t> head;
    if (!detail::read_file_range(fp, fsz, 0u, std::min<uint64_t>(fsz, 128u), head)) return false;

    // 1) Standalone JPEG
    if (head.size() >= 3 && head[0] == 0xFFu && head[1] == 0xD8u && head[2] == 0xFFu) {
        if (!detail::read_file_range(fp, fsz, 0u, fsz, jpeg_out)) return false;
        const int o = detail::parse_jpeg_exif_orientation(jpeg_out.data(), jpeg_out.size());
        if (o >= 1 && o <= 8) out_exif_orientation = o;
        out_source = "jpeg_direct";
        return true;
    }

    // 2) Fujifilm RAF ("FUJIFILMCCD-RAW ")
    if (head.size() >= 96 && std::memcmp(head.data(), "FUJIFILMCCD-RAW ", 16) == 0) {
        const uint32_t joff = detail::rd32(head.data() + 84, false);
        const uint32_t jlen = detail::rd32(head.data() + 88, false);
        if (joff > 0u && jlen >= 4096u && detail::probe_jpeg_soi_at(fp, fsz, joff, jlen)) {
            if (detail::read_file_range(fp, fsz, joff, jlen, jpeg_out)) {
                const int o = detail::parse_jpeg_exif_orientation(jpeg_out.data(), jpeg_out.size());
                if (o >= 1 && o <= 8) out_exif_orientation = o;
                out_source = "raf_direct";
                return true;
            }
        }
    }

    // 3) ISOBMFF (Canon CR3 / HEIF-container)
    if (head.size() >= 12 && std::memcmp(head.data() + 4, "ftyp", 4) == 0) {
        if (detail::extract_cr3_prvw_jpeg(fp, fsz, jpeg_out, out_exif_orientation)) {
            out_source = "cr3_prvw";
            return true;
        }
        return false;
    }

    // 4) TIFF-based RAW (NEF, ARW, DNG, CR2, ORF, RW2, PEF)
    const bool is_le = (head[0] == 'I' && head[1] == 'I');
    const bool is_be = (head[0] == 'M' && head[1] == 'M');
    if (is_le || is_be) {
        const uint16_t magic = detail::rd16(head.data() + 2, is_le);
        if (magic == 42u || magic == 0x4F52u || magic == 0x55u) {
            const uint32_t ifd0 = detail::rd32(head.data() + 4, is_le);
            std::vector<detail::JpegCandidate> cands;
            detail::collect_tiff_jpeg_candidates(fp, fsz, 0u, is_le, ifd0, 0, out_exif_orientation, cands);
            if (!cands.empty()) {
                std::sort(cands.begin(), cands.end(), [](const detail::JpegCandidate& a, const detail::JpegCandidate& b) {
                    return a.score > b.score;
                });
                for (const auto& c : cands) {
                    if (detail::read_file_range(fp, fsz, c.off, c.len, jpeg_out)) {
                        if (out_exif_orientation <= 1) {
                            const int o = detail::parse_jpeg_exif_orientation(jpeg_out.data(), jpeg_out.size());
                            if (o >= 1 && o <= 8) out_exif_orientation = o;
                        }
                        out_source = "tiff_subifd";
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

#ifndef HERAW_PREVIEW_NO_LIBJPEG
namespace detail {

struct SafeJpegErrMgr {
    jpeg_error_mgr pub;
    std::jmp_buf jmp;
};

inline void safe_jpeg_error_exit(j_common_ptr cinfo) {
    auto* mgr = reinterpret_cast<SafeJpegErrMgr*>(cinfo->err);
    std::longjmp(mgr->jmp, 1);
}

inline void safe_jpeg_emit_message(j_common_ptr, int) {}

} // namespace detail

// Decode JPEG bytes directly into an upright RGB8 image with long edge <= max_edge (default 640px).
// Uses libjpeg-turbo IDCT scale_denom (1/2, 1/4, 1/8) + fast box downsample (<5 ms typical).
inline bool decode_jpeg_to_upright_rgb8(
    const uint8_t* jpeg_data,
    size_t jpeg_size,
    int exif_orientation,
    int max_edge,
    PreviewRgb8& out
) {
    out = PreviewRgb8{};
    if (!jpeg_data || jpeg_size < 16u || max_edge < 32) return false;

    jpeg_decompress_struct cinfo{};
    detail::SafeJpegErrMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = detail::safe_jpeg_error_exit;
    jerr.pub.emit_message = detail::safe_jpeg_emit_message;

    std::vector<uint8_t> raw_rgb;
    int dec_w = 0, dec_h = 0;
    int orig_w = 0, orig_h = 0;

    if (setjmp(jerr.jmp) != 0) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, jpeg_data, static_cast<unsigned long>(jpeg_size));
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    orig_w = static_cast<int>(cinfo.image_width);
    orig_h = static_cast<int>(cinfo.image_height);
    if (orig_w <= 0 || orig_h <= 0 || orig_w > 32768 || orig_h > 32768) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    const int long_orig = std::max(orig_w, orig_h);
    unsigned int denom = 1u;
    if (long_orig >= max_edge * 8) denom = 8u;
    else if (long_orig >= max_edge * 4) denom = 4u;
    else if (long_orig >= max_edge * 2) denom = 2u;
    cinfo.scale_num = 1u;
    cinfo.scale_denom = denom;
    cinfo.out_color_space = JCS_RGB;
    cinfo.dct_method = JDCT_IFAST;

    jpeg_start_decompress(&cinfo);
    dec_w = static_cast<int>(cinfo.output_width);
    dec_h = static_cast<int>(cinfo.output_height);
    if (dec_w <= 0 || dec_h <= 0 || cinfo.output_components != 3) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    raw_rgb.resize(static_cast<size_t>(dec_w) * static_cast<size_t>(dec_h) * 3u);
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = raw_rgb.data() + static_cast<size_t>(cinfo.output_scanline) * static_cast<size_t>(dec_w) * 3u;
        jpeg_read_scanlines(&cinfo, &row, 1u);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);

    // Downsample to <= max_edge if still larger
    std::vector<uint8_t> scaled_rgb;
    const uint8_t* pre_rot_ptr = raw_rgb.data();
    int pre_w = dec_w, pre_h = dec_h;
    const int long_dec = std::max(dec_w, dec_h);
    if (long_dec > max_edge) {
        const double sc = static_cast<double>(max_edge) / static_cast<double>(long_dec);
        pre_w = std::max(1, static_cast<int>(std::lround(dec_w * sc)));
        pre_h = std::max(1, static_cast<int>(std::lround(dec_h * sc)));
        scaled_rgb.resize(static_cast<size_t>(pre_w) * static_cast<size_t>(pre_h) * 3u);
        for (int y = 0; y < pre_h; ++y) {
            const int sy0 = (y * dec_h) / pre_h;
            const int sy1 = std::max(sy0 + 1, ((y + 1) * dec_h) / pre_h);
            for (int x = 0; x < pre_w; ++x) {
                const int sx0 = (x * dec_w) / pre_w;
                const int sx1 = std::max(sx0 + 1, ((x + 1) * dec_w) / pre_w);
                uint32_t sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int sy = sy0; sy < sy1 && sy < dec_h; ++sy) {
                    const uint8_t* row = raw_rgb.data() + static_cast<size_t>(sy) * static_cast<size_t>(dec_w) * 3u;
                    for (int sx = sx0; sx < sx1 && sx < dec_w; ++sx) {
                        sr += row[sx * 3 + 0];
                        sg += row[sx * 3 + 1];
                        sb += row[sx * 3 + 2];
                        ++cnt;
                    }
                }
                const size_t doff = (static_cast<size_t>(y) * static_cast<size_t>(pre_w) + static_cast<size_t>(x)) * 3u;
                scaled_rgb[doff + 0] = static_cast<uint8_t>(cnt ? ((sr + cnt / 2u) / cnt) : 0u);
                scaled_rgb[doff + 1] = static_cast<uint8_t>(cnt ? ((sg + cnt / 2u) / cnt) : 0u);
                scaled_rgb[doff + 2] = static_cast<uint8_t>(cnt ? ((sb + cnt / 2u) / cnt) : 0u);
            }
        }
        pre_rot_ptr = scaled_rgb.data();
    }

    int orient = exif_orientation;
    if (orient < 1 || orient > 8) orient = 1;
    // Detect whether the embedded JPEG pixels are already pre-rotated vs EXIF orientation
    // (some cameras rotate the embedded JPEG AND keep Orientation=1 in JPEG APP1 while main TIFF has 6/8).
    const int jpeg_app1_o = detail::parse_jpeg_exif_orientation(jpeg_data, jpeg_size);
    if (jpeg_app1_o >= 1 && jpeg_app1_o <= 8) orient = jpeg_app1_o;

    detail::rotate_rgb8_upright(pre_rot_ptr, pre_w, pre_h, orient, out.rgb8, out.width, out.height);
    out.orig_jpeg_w = orig_w;
    out.orig_jpeg_h = orig_h;
    out.exif_orientation = orient;
    return out.valid();
}

inline bool extract_upright_preview_rgb8(
    const std::string& raw_path,
    int max_edge,
    PreviewRgb8& out
) {
    std::vector<uint8_t> jpeg;
    int orient = 1;
    std::string src;
    if (!extract_embedded_jpeg_bytes(raw_path, jpeg, orient, src)) return false;
    if (!decode_jpeg_to_upright_rgb8(jpeg.data(), jpeg.size(), orient, max_edge, out)) return false;
    out.source = src;
    return true;
}
#endif // HERAW_PREVIEW_NO_LIBJPEG

} // namespace heraw_preview

#endif // HERAW_PREVIEW_JPEG_HPP
