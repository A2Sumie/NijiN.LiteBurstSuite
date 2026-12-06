// heraw_autoframe.hpp -- Lightweight subject-aware auto-framing (0 B NN weights in core CLI).
// Tier 0 (built-in, ALL OS): EXIF 2D AF-point + Tenengrad acutance & chroma-contrast subject hull (<3 ms).
// Tier 1 (macOS): OS Vision.framework VNGenerateForegroundInstanceMaskRequest (+ saliency/face/human/animal fallback).
// Tier 2 (optional sidecar plugin): clean C ABI loaded via dlopen/LoadLibraryW (e.g. ncnn YOLO11n + U2-Net-p).
#ifndef HERAW_AUTOFRAME_HPP
#define HERAW_AUTOFRAME_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "heraw_focus_meta.hpp"
#include "heraw_fs_utf8.hpp"

#ifndef HERAW_AUTOFRAME_NO_PREVIEW
#include "heraw_preview_jpeg.hpp"
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define NIJIN_AUTOFRAME_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NijinAutoFrameInput {
    uint32_t abi_version;   // NIJIN_AUTOFRAME_ABI_VERSION
    uint32_t struct_size;   // sizeof(NijinAutoFrameInput)
    const uint8_t* rgb8;    // upright interleaved RGB8
    int32_t width;
    int32_t height;
    int32_t stride_bytes;   // >= width * 3
    float af_x;             // upright normalized [0,1]
    float af_y;             // upright normalized [0,1]
    float af_w;             // upright normalized [0,1] (0 if !has_af_box)
    float af_h;
    uint8_t has_af;         // 0 or 1
    uint8_t has_af_box;     // 0 or 1
    uint8_t reserved[2];
} NijinAutoFrameInput;

typedef struct NijinAutoFrameOutput {
    uint32_t abi_version;   // NIJIN_AUTOFRAME_ABI_VERSION
    uint32_t struct_size;   // sizeof(NijinAutoFrameOutput)
    float box_x;            // upright normalized left [0,1]
    float box_y;            // upright normalized top [0,1]
    float box_w;            // upright normalized width (0,1]
    float box_h;            // upright normalized height (0,1]
    float confidence;       // [0,1]
    int32_t valid;          // non-zero on detection
    char backend_name[64];  // null-terminated ASCII identifier
} NijinAutoFrameOutput;

typedef int (*NijinAutoFrameDetectFn)(const NijinAutoFrameInput* in, NijinAutoFrameOutput* out);

#if defined(__APPLE__)
// Implemented in heraw_autoframe_mac.mm using Apple Vision.framework (0 B weights).
int heraw_autoframe_vision_detect_rgb8(const NijinAutoFrameInput* in, NijinAutoFrameOutput* out);
#endif

#ifdef __cplusplus
}
#endif

namespace heraw_autoframe {

enum class AutoFrameMode : uint8_t {
    Off = 0,
    Af = 1,
    Auto = 2,
};

struct NormBox {
    float x = 0.0f;
    float y = 0.0f;
    float w = 1.0f;
    float h = 1.0f;
    bool valid = false;

    float cx() const noexcept { return x + 0.5f * w; }
    float cy() const noexcept { return y + 0.5f * h; }
};

struct AutoFrameResult {
    bool valid = false;
    int tier = 0;               // 0=optical/AF, 1=macOS Vision, 2=external plugin
    std::string backend;        // e.g. "apple_vision_instance_mask", "tier0_optical_af", "af_direct"
    float confidence = 0.0f;
    heraw_focus::AfPoint2D af_2d;
    heraw_focus::FocusTelemetry focus_telemetry;
    int exif_orientation = 1;
    float af_upright_x = 0.5f;
    float af_upright_y = 0.5f;
    float af_upright_w = 0.0f;
    float af_upright_h = 0.0f;
    NormBox subject_box;
    NormBox crop_box;           // final normalized upright framing window
    float tele_center_x = 0.5f; // normalized upright center for --tele-center
    float tele_center_y = 0.5f;
    int preview_w = 0;
    int preview_h = 0;
    std::string preview_source;
    double preview_ms = 0.0;
    double detect_ms = 0.0;
};

inline bool validate_output_box(const NijinAutoFrameOutput& o) noexcept {
    return o.valid != 0 &&
           std::isfinite(o.box_x) && std::isfinite(o.box_y) &&
           std::isfinite(o.box_w) && std::isfinite(o.box_h) &&
           o.box_w > 0.01f && o.box_h > 0.01f &&
           o.box_x >= -0.05f && o.box_y >= -0.05f &&
           o.box_x < 1.0f && o.box_y < 1.0f;
}

inline NormBox sanitize_norm_box(float x, float y, float w, float h) noexcept {
    NormBox b;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || !std::isfinite(h)) return b;
    const float x0 = std::clamp(x, 0.0f, 0.99f);
    const float y0 = std::clamp(y, 0.0f, 0.99f);
    const float x1 = std::clamp(x + w, x0 + 0.01f, 1.0f);
    const float y1 = std::clamp(y + h, y0 + 0.01f, 1.0f);
    b.x = x0;
    b.y = y0;
    b.w = x1 - x0;
    b.h = y1 - y0;
    b.valid = (b.w >= 0.01f && b.h >= 0.01f);
    return b;
}

// Tier 0 (built-in, ALL OS, 0 B NN weights, <3 ms):
// Combines Tenengrad edge acutance + outer-border color contrast saliency anchored around EXIF AF point.
inline bool detect_tier0_optical_af(const NijinAutoFrameInput& in, NijinAutoFrameOutput& out) {
    out = NijinAutoFrameOutput{};
    out.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
    out.struct_size = sizeof(NijinAutoFrameOutput);
    if (!in.rgb8 || in.width < 16 || in.height < 16 || in.stride_bytes < in.width * 3) return false;

    // Work on a fast <= 160px long-edge grid so Tier 0 always finishes in < 2 ms.
    const int long_e = std::max(in.width, in.height);
    const int gw = (long_e > 160) ? std::max(16, (in.width * 160 + long_e / 2) / long_e) : in.width;
    const int gh = (long_e > 160) ? std::max(16, (in.height * 160 + long_e / 2) / long_e) : in.height;

    std::vector<float> luma(static_cast<size_t>(gw) * static_cast<size_t>(gh), 0.0f);
    std::vector<float> cb(static_cast<size_t>(gw) * static_cast<size_t>(gh), 0.0f);
    std::vector<float> cr(static_cast<size_t>(gw) * static_cast<size_t>(gh), 0.0f);

    for (int gy = 0; gy < gh; ++gy) {
        const int sy = std::min(in.height - 1, (gy * in.height + gh / 2) / gh);
        const uint8_t* row = in.rgb8 + static_cast<size_t>(sy) * static_cast<size_t>(in.stride_bytes);
        for (int gx = 0; gx < gw; ++gx) {
            const int sx = std::min(in.width - 1, (gx * in.width + gw / 2) / gw);
            const float r = static_cast<float>(row[sx * 3 + 0]) * (1.0f / 255.0f);
            const float g = static_cast<float>(row[sx * 3 + 1]) * (1.0f / 255.0f);
            const float b = static_cast<float>(row[sx * 3 + 2]) * (1.0f / 255.0f);
            const size_t idx = static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx);
            const float yv = 0.299f * r + 0.587f * g + 0.114f * b;
            luma[idx] = yv;
            cb[idx] = b - yv;
            cr[idx] = r - yv;
        }
    }

    // Estimate outer border background mean (top/bottom/left/right 8% strips)
    double bg_y = 0.0, bg_cb = 0.0, bg_cr = 0.0;
    size_t bg_n = 0u;
    const int bx_m = std::max(1, gw / 12);
    const int by_m = std::max(1, gh / 12);
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            if (gy < by_m || gy >= gh - by_m || gx < bx_m || gx >= gw - bx_m) {
                const size_t idx = static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx);
                bg_y += luma[idx];
                bg_cb += cb[idx];
                bg_cr += cr[idx];
                ++bg_n;
            }
        }
    }
    if (bg_n > 0u) {
        bg_y /= static_cast<double>(bg_n);
        bg_cb /= static_cast<double>(bg_n);
        bg_cr /= static_cast<double>(bg_n);
    }

    // Compute Tenengrad edge energy + background contrast saliency
    std::vector<float> sal(static_cast<size_t>(gw) * static_cast<size_t>(gh), 0.0f);
    const float ax = in.has_af ? std::clamp(in.af_x, 0.0f, 1.0f) : 0.5f;
    const float ay = in.has_af ? std::clamp(in.af_y, 0.0f, 1.0f) : 0.5f;
    const float sig_x = in.has_af ? std::clamp(in.has_af_box ? std::max(0.18f, 1.6f * in.af_w) : 0.24f, 0.14f, 0.40f) : 0.36f;
    const float sig_y = in.has_af ? std::clamp(in.has_af_box ? std::max(0.18f, 1.6f * in.af_h) : 0.24f, 0.14f, 0.40f) : 0.36f;
    const float inv_2sx2 = 0.5f / (sig_x * sig_x);
    const float inv_2sy2 = 0.5f / (sig_y * sig_y);

    float max_s = 1e-6f;
    for (int gy = 1; gy < gh - 1; ++gy) {
        const float ny = (static_cast<float>(gy) + 0.5f) / static_cast<float>(gh);
        const float dy = ny - ay;
        for (int gx = 1; gx < gw - 1; ++gx) {
            const float nx = (static_cast<float>(gx) + 0.5f) / static_cast<float>(gw);
            const float dx = nx - ax;
            const size_t idx = static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx);
            const float g_x = -luma[idx - gw - 1] + luma[idx - gw + 1]
                              - 2.0f * luma[idx - 1] + 2.0f * luma[idx + 1]
                              - luma[idx + gw - 1] + luma[idx + gw + 1];
            const float g_y = -luma[idx - gw - 1] - 2.0f * luma[idx - gw] - luma[idx - gw + 1]
                              + luma[idx + gw - 1] + 2.0f * luma[idx + gw] + luma[idx + gw + 1];
            const float sharp = std::sqrt(g_x * g_x + g_y * g_y) * 0.25f;
            const float cdist = std::sqrt(
                (luma[idx] - static_cast<float>(bg_y)) * (luma[idx] - static_cast<float>(bg_y)) +
                2.2f * (cb[idx] - static_cast<float>(bg_cb)) * (cb[idx] - static_cast<float>(bg_cb)) +
                2.2f * (cr[idx] - static_cast<float>(bg_cr)) * (cr[idx] - static_cast<float>(bg_cr)));
            const float prior = std::exp(-(dx * dx * inv_2sx2 + dy * dy * inv_2sy2));
            const float v = (0.55f * sharp + 0.45f * cdist) * (0.20f + 0.80f * prior);
            sal[idx] = v;
            if (v > max_s) max_s = v;
        }
    }

    // 5x5 separable box smooth on saliency to form coherent subject blobs
    std::vector<float> tmp(sal.size(), 0.0f), sm(sal.size(), 0.0f);
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            float acc = 0.0f;
            for (int d = -2; d <= 2; ++d) {
                const int xx = std::clamp(gx + d, 0, gw - 1);
                acc += sal[static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(xx)];
            }
            tmp[static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx)] = acc * 0.2f;
        }
    }
    float sm_max = 1e-6f;
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            float acc = 0.0f;
            for (int d = -2; d <= 2; ++d) {
                const int yy = std::clamp(gy + d, 0, gh - 1);
                acc += tmp[static_cast<size_t>(yy) * static_cast<size_t>(gw) + static_cast<size_t>(gx)];
            }
            const float v = acc * 0.2f;
            sm[static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx)] = v;
            if (v > sm_max) sm_max = v;
        }
    }

    // Threshold around 35% of peak response and bound tight subject hull
    const float thr = 0.35f * sm_max;
    int x0 = gw, y0 = gh, x1 = -1, y1 = -1;
    int active_cnt = 0;
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            if (sm[static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx)] >= thr) {
                if (gx < x0) x0 = gx;
                if (gx > x1) x1 = gx;
                if (gy < y0) y0 = gy;
                if (gy > y1) y1 = gy;
                ++active_cnt;
            }
        }
    }

    if (active_cnt < 4 || x1 <= x0 || y1 <= y0) {
        // Uniform/featureless frame fallback: compact box centered at AF point
        const float bw = in.has_af_box ? std::clamp(in.af_w * 2.0f, 0.14f, 0.50f) : 0.25f;
        const float bh = in.has_af_box ? std::clamp(in.af_h * 2.0f, 0.14f, 0.50f) : 0.25f;
        const NormBox b = sanitize_norm_box(ax - 0.5f * bw, ay - 0.5f * bh, bw, bh);
        out.box_x = b.x; out.box_y = b.y; out.box_w = b.w; out.box_h = b.h;
        out.confidence = in.has_af ? 0.55f : 0.25f;
        out.valid = 1;
        std::snprintf(out.backend_name, sizeof(out.backend_name), "%s",
            in.has_af ? "tier0_af_fallback" : "tier0_center_fallback");
        return true;
    }

    float bx0 = static_cast<float>(x0) / static_cast<float>(gw);
    float by0 = static_cast<float>(y0) / static_cast<float>(gh);
    float bx1 = static_cast<float>(x1 + 1) / static_cast<float>(gw);
    float by1 = static_cast<float>(y1 + 1) / static_cast<float>(gh);
    // Ensure AF box is included if camera provided an explicit AF rectangle
    if (in.has_af) {
        const float half_aw = in.has_af_box ? (0.5f * in.af_w) : 0.02f;
        const float half_ah = in.has_af_box ? (0.5f * in.af_h) : 0.02f;
        bx0 = std::min(bx0, ax - half_aw);
        by0 = std::min(by0, ay - half_ah);
        bx1 = std::max(bx1, ax + half_aw);
        by1 = std::max(by1, ay + half_ah);
    }
    const NormBox b = sanitize_norm_box(bx0, by0, bx1 - bx0, by1 - by0);
    out.box_x = b.x;
    out.box_y = b.y;
    out.box_w = b.w;
    out.box_h = b.h;
    out.confidence = std::clamp(sm_max / 0.35f, 0.30f, 0.85f);
    out.valid = b.valid ? 1 : 0;
    std::snprintf(out.backend_name, sizeof(out.backend_name), "%s",
        in.has_af ? "tier0_optical_af" : "tier0_optical_saliency");
    return out.valid != 0;
}

// Tier 2 (optional external plugin via dlopen / LoadLibraryW, 0 B NN weights in core CLI).
inline bool try_detect_tier2_plugin(
    const NijinAutoFrameInput& in,
    NijinAutoFrameOutput& out,
    const std::string& explicit_plugin_path = std::string()
) {
    out = NijinAutoFrameOutput{};
    out.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
    out.struct_size = sizeof(NijinAutoFrameOutput);

    std::vector<std::string> candidates;
    if (!explicit_plugin_path.empty()) {
        candidates.push_back(explicit_plugin_path);
    }
    if (const char* env_p = std::getenv("NIJIN_AUTOFRAME_PLUGIN")) {
        if (env_p[0] != '\0') candidates.emplace_back(env_p);
    }
    if (candidates.empty()) return false;

    for (const std::string& p : candidates) {
        if (p.empty()) continue;
#if defined(_WIN32)
        const std::wstring wp = heraw_fs::from_utf8(p).wstring();
        HMODULE h = LoadLibraryW(wp.c_str());
        if (!h) continue;
        auto fn = reinterpret_cast<NijinAutoFrameDetectFn>(
            reinterpret_cast<void*>(GetProcAddress(h, "nijin_autoframe_detect_v1")));
        bool ok = false;
        if (fn) {
            NijinAutoFrameOutput tmp{};
            tmp.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
            tmp.struct_size = sizeof(NijinAutoFrameOutput);
            const int rc = fn(&in, &tmp);
            if (rc != 0 && tmp.abi_version == NIJIN_AUTOFRAME_ABI_VERSION && validate_output_box(tmp)) {
                out = tmp;
                if (out.backend_name[0] == '\0') {
                    std::snprintf(out.backend_name, sizeof(out.backend_name), "tier2_plugin");
                }
                ok = true;
            }
        }
        FreeLibrary(h);
        if (ok) return true;
#else
        void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!h) continue;
        auto fn = reinterpret_cast<NijinAutoFrameDetectFn>(dlsym(h, "nijin_autoframe_detect_v1"));
        bool ok = false;
        if (fn) {
            NijinAutoFrameOutput tmp{};
            tmp.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
            tmp.struct_size = sizeof(NijinAutoFrameOutput);
            const int rc = fn(&in, &tmp);
            if (rc != 0 && tmp.abi_version == NIJIN_AUTOFRAME_ABI_VERSION && validate_output_box(tmp)) {
                out = tmp;
                if (out.backend_name[0] == '\0') {
                    std::snprintf(out.backend_name, sizeof(out.backend_name), "tier2_plugin");
                }
                ok = true;
            }
        }
        dlclose(h);
        if (ok) return true;
#endif
    }
    return false;
}

// Compute composition-aware framing crop box (and tele_center) from subject_box + AF point.
// - tele_mode == 15 => locked 2/3 x 2/3 window; tele_mode == 20 => locked 1/2 x 1/2 window;
// - tele_mode == 0  => aspect-preserving free framing crop around subject with headroom.
inline NormBox solve_framing_crop_box(
    AutoFrameMode mode,
    int tele_mode,
    bool has_af,
    float af_upright_x,
    float af_upright_y,
    const NormBox& subj,
    float headroom_frac = 0.12f
) noexcept {
    const float hr = std::clamp(headroom_frac, 0.0f, 0.35f);
    const float ax = has_af ? std::clamp(af_upright_x, 0.0f, 1.0f) : 0.5f;
    const float ay = has_af ? std::clamp(af_upright_y, 0.0f, 1.0f) : 0.5f;

    if (tele_mode == 15 || tele_mode == 20) {
        const float win = (tele_mode == 15) ? (2.0f / 3.0f) : 0.5f;
        float cx = ax;
        float cy = ay;
        if (mode == AutoFrameMode::Auto && subj.valid) {
            // Apply subtle upward headroom bias for tall subjects so tops/heads stay framed cleanly.
            const float pad_w = subj.w * (1.0f + 2.0f * hr);
            const float pad_h = subj.h * (1.0f + 2.0f * hr);
            const float scx = subj.cx();
            const float scy = subj.cy() - 0.04f * subj.h;
            if (pad_w <= win && pad_h <= win) {
                cx = scx;
                cy = scy;
                // Keep full padded subject contained inside [cx - win/2, cx + win/2]
                const float x_lo = (subj.x + subj.w + hr * subj.w) - 0.5f * win;
                const float x_hi = (subj.x - hr * subj.w) + 0.5f * win;
                if (x_lo <= x_hi) cx = std::clamp(cx, x_lo, x_hi);
                const float y_lo = (subj.y + subj.h + hr * subj.h) - 0.5f * win;
                const float y_hi = (subj.y - hr * subj.h) + 0.5f * win;
                if (y_lo <= y_hi) cy = std::clamp(cy, y_lo, y_hi);
            } else {
                // Subject larger than tele window: anchor tightly between AF point and subject center
                cx = has_af ? (0.65f * ax + 0.35f * scx) : scx;
                cy = has_af ? (0.65f * ay + 0.35f * scy) : scy;
            }
        }
        const float x0 = std::clamp(cx - 0.5f * win, 0.0f, 1.0f - win);
        const float y0 = std::clamp(cy - 0.5f * win, 0.0f, 1.0f - win);
        return sanitize_norm_box(x0, y0, win, win);
    }

    // Free aspect-preserving framing (same aspect ratio as full frame => equal normalized w & h)
    if (mode == AutoFrameMode::Af || !subj.valid) {
        const float win = 2.0f / 3.0f;
        const float x0 = std::clamp(ax - 0.5f * win, 0.0f, 1.0f - win);
        const float y0 = std::clamp(ay - 0.5f * win, 0.0f, 1.0f - win);
        return sanitize_norm_box(x0, y0, win, win);
    }
    const float need = std::max(subj.w, subj.h) * (1.0f + 2.0f * hr);
    const float win = std::clamp(need, 0.35f, 0.90f);
    const float scx = subj.cx();
    const float scy = subj.cy() - 0.04f * subj.h;
    const float x0 = std::clamp(scx - 0.5f * win, 0.0f, 1.0f - win);
    const float y0 = std::clamp(scy - 0.5f * win, 0.0f, 1.0f - win);
    return sanitize_norm_box(x0, y0, win, win);
}

#ifndef HERAW_AUTOFRAME_NO_PREVIEW
// End-to-end zero-RAW auto-framing orchestrator (preview extract + EXIF AF + Tier 2/1/0 + composition solver).
inline AutoFrameResult run_auto_frame_on_raw(
    const std::string& raw_path,
    AutoFrameMode mode,
    const heraw_focus::AfPoint2D& af_2d = heraw_focus::AfPoint2D{},
    const heraw_focus::FocusTelemetry& focus_telemetry = heraw_focus::FocusTelemetry{},
    int tele_mode = 0,
    int preview_max_edge = 640,
    const std::string& explicit_plugin_path = std::string(),
    int known_exif_orientation = 0
) {
    AutoFrameResult res;
    res.af_2d = af_2d;
    res.focus_telemetry = focus_telemetry;

    if (mode == AutoFrameMode::Off) {
        res.valid = true;
        res.tier = 0;
        res.backend = "off";
        res.crop_box = sanitize_norm_box(0.0f, 0.0f, 1.0f, 1.0f);
        res.tele_center_x = 0.5f;
        res.tele_center_y = 0.5f;
        return res;
    }

    int orient = (known_exif_orientation >= 1 && known_exif_orientation <= 8) ? known_exif_orientation : 1;

    if (mode == AutoFrameMode::Af) {
        if (known_exif_orientation <= 0) {
            std::vector<uint8_t> jtmp;
            std::string jsrc;
            int jo = 1;
            if (heraw_preview::extract_embedded_jpeg_bytes(raw_path, jtmp, jo, jsrc) && jo >= 1 && jo <= 8) {
                orient = jo;
            }
        }
        res.exif_orientation = orient;
        if (res.af_2d.valid) {
            heraw_focus::af2d_to_upright(res.af_2d, orient, res.af_upright_x, res.af_upright_y, res.af_upright_w, res.af_upright_h);
        }
        res.valid = true;
        res.tier = 0;
        res.backend = res.af_2d.valid ? "af_direct" : "center_fallback";
        res.confidence = res.af_2d.valid ? 1.0f : 0.25f;
        if (res.af_2d.valid) {
            const float bw = res.af_2d.has_box ? std::max(0.04f, res.af_upright_w) : 0.08f;
            const float bh = res.af_2d.has_box ? std::max(0.04f, res.af_upright_h) : 0.08f;
            res.subject_box = sanitize_norm_box(res.af_upright_x - 0.5f * bw, res.af_upright_y - 0.5f * bh, bw, bh);
        }
        res.crop_box = solve_framing_crop_box(AutoFrameMode::Af, tele_mode, res.af_2d.valid, res.af_upright_x, res.af_upright_y, res.subject_box);
        res.tele_center_x = res.crop_box.cx();
        res.tele_center_y = res.crop_box.cy();
        return res;
    }

    // AutoFrameMode::Auto
    const auto t_p0 = std::chrono::steady_clock::now();
    heraw_preview::PreviewRgb8 prev;
    const bool have_prev = heraw_preview::extract_upright_preview_rgb8(raw_path, preview_max_edge, prev);
    const auto t_p1 = std::chrono::steady_clock::now();
    res.preview_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
    if (have_prev) {
        res.preview_w = prev.width;
        res.preview_h = prev.height;
        res.preview_source = prev.source;
        if (known_exif_orientation <= 0 && prev.exif_orientation >= 1 && prev.exif_orientation <= 8) {
            orient = prev.exif_orientation;
        }
    }
    res.exif_orientation = orient;
    if (res.af_2d.valid) {
        heraw_focus::af2d_to_upright(res.af_2d, orient, res.af_upright_x, res.af_upright_y, res.af_upright_w, res.af_upright_h);
    }

    const auto t_d0 = std::chrono::steady_clock::now();
    NijinAutoFrameOutput det{};
    det.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
    det.struct_size = sizeof(NijinAutoFrameOutput);
    bool detected = false;

    if (have_prev) {
        NijinAutoFrameInput inp{};
        inp.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
        inp.struct_size = sizeof(NijinAutoFrameInput);
        inp.rgb8 = prev.rgb8.data();
        inp.width = prev.width;
        inp.height = prev.height;
        inp.stride_bytes = prev.width * 3;
        inp.af_x = res.af_2d.valid ? res.af_upright_x : 0.5f;
        inp.af_y = res.af_2d.valid ? res.af_upright_y : 0.5f;
        inp.af_w = (res.af_2d.valid && res.af_2d.has_box) ? res.af_upright_w : 0.0f;
        inp.af_h = (res.af_2d.valid && res.af_2d.has_box) ? res.af_upright_h : 0.0f;
        inp.has_af = res.af_2d.valid ? 1u : 0u;
        inp.has_af_box = (res.af_2d.valid && res.af_2d.has_box) ? 1u : 0u;

        // Precedence: Tier 2 (user-installed plugin) -> Tier 1 (macOS Vision.framework) -> Tier 0 (built-in optical+AF)
        if (try_detect_tier2_plugin(inp, det, explicit_plugin_path)) {
            res.tier = 2;
            detected = true;
        }
#if defined(__APPLE__)
        if (!detected && heraw_autoframe_vision_detect_rgb8(&inp, &det) != 0 && validate_output_box(det)) {
            res.tier = 1;
            detected = true;
        }
#endif
        if (!detected && detect_tier0_optical_af(inp, det) && validate_output_box(det)) {
            res.tier = 0;
            detected = true;
        }
    }
    const auto t_d1 = std::chrono::steady_clock::now();
    res.detect_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();

    if (detected) {
        res.subject_box = sanitize_norm_box(det.box_x, det.box_y, det.box_w, det.box_h);
        res.confidence = std::clamp(det.confidence, 0.0f, 1.0f);
        res.backend = det.backend_name[0] ? std::string(det.backend_name) : std::string("unknown");
    } else {
        res.tier = 0;
        res.backend = res.af_2d.valid ? "af_no_preview_fallback" : "center_no_preview_fallback";
        res.confidence = res.af_2d.valid ? 0.50f : 0.20f;
        if (res.af_2d.valid) {
            const float bw = res.af_2d.has_box ? std::max(0.06f, res.af_upright_w) : 0.12f;
            const float bh = res.af_2d.has_box ? std::max(0.06f, res.af_upright_h) : 0.12f;
            res.subject_box = sanitize_norm_box(res.af_upright_x - 0.5f * bw, res.af_upright_y - 0.5f * bh, bw, bh);
        }
    }

    res.crop_box = solve_framing_crop_box(AutoFrameMode::Auto, tele_mode, res.af_2d.valid, res.af_upright_x, res.af_upright_y, res.subject_box);
    res.tele_center_x = res.crop_box.cx();
    res.tele_center_y = res.crop_box.cy();
    res.valid = res.crop_box.valid;
    return res;
}
#endif // HERAW_AUTOFRAME_NO_PREVIEW

} // namespace heraw_autoframe

#endif // HERAW_AUTOFRAME_HPP
