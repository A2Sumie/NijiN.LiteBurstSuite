// heraw_tele_roi.hpp -- Digital teleconverter (1.5x / 2.0x exact native W1xH1) geometry & full-frame crop priors.
// Pure C++20 header-only, deterministic, cross-platform, zero external dependencies.
#ifndef HERAW_TELE_ROI_HPP
#define HERAW_TELE_ROI_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace heraw_tele {

struct TeleCropPlan {
    bool valid = false;
    int tele_mode = 0;       // 15 (1.5x) or 20 (2.0x)
    int crop_x = 0;          // upright 1x ROI origin x
    int crop_y = 0;          // upright 1x ROI origin y
    int crop_w = 0;          // upright 1x ROI width (even)
    int crop_h = 0;          // upright 1x ROI height (even)
    int sr_out_w = 0;        // upright post-SR width before exact trim
    int sr_out_h = 0;        // upright post-SR height before exact trim
    int target_out_w = 0;    // exact native upright width (= disp_w)
    int target_out_h = 0;    // exact native upright height (= disp_h)
    int trim_x = 0;          // centered horizontal trim (0 or 1 px)
    int trim_y = 0;          // centered vertical trim (0 or 1 px)
};

// Compute exact even-sized 1x upright crop box such that 1.5x (3/2) or 2.0x SR produces >= (disp_w, disp_h)
// by at most 2 pixels per axis, then centered-trims to EXACT native (disp_w, disp_h).
inline TeleCropPlan compute_tele_crop_plan(
    int disp_w,
    int disp_h,
    int tele_mode,
    float cx_norm = 0.5f,
    float cy_norm = 0.5f) noexcept {
    TeleCropPlan p;
    if (disp_w < 64 || disp_h < 64) return p;
    if (tele_mode != 15 && tele_mode != 20) return p;

    const float cx = std::clamp(std::isfinite(cx_norm) ? cx_norm : 0.5f, 0.0f, 1.0f);
    const float cy = std::clamp(std::isfinite(cy_norm) ? cy_norm : 0.5f, 0.0f, 1.0f);

    int rw = 0, rh = 0, sw = 0, sh = 0;
    if (tele_mode == 20) {
        rw = ((disp_w / 2) + 1) & ~1;
        rh = ((disp_h / 2) + 1) & ~1;
        rw = std::clamp(rw, 16, disp_w & ~1);
        rh = std::clamp(rh, 16, disp_h & ~1);
        sw = rw * 2;
        sh = rh * 2;
    } else {
        // Need even rw such that (rw * 3) / 2 >= disp_w => rw >= ceil(2*disp_w / 3)
        rw = (((2 * disp_w + 2) / 3) + 1) & ~1;
        rh = (((2 * disp_h + 2) / 3) + 1) & ~1;
        rw = std::clamp(rw, 16, disp_w & ~1);
        rh = std::clamp(rh, 16, disp_h & ~1);
        sw = (rw * 3) / 2;
        sh = (rh * 3) / 2;
    }

    int bx = static_cast<int>(std::lround(static_cast<double>(cx) * disp_w - 0.5 * rw));
    int by = static_cast<int>(std::lround(static_cast<double>(cy) * disp_h - 0.5 * rh));
    bx = std::clamp(bx, 0, std::max(0, disp_w - rw));
    by = std::clamp(by, 0, std::max(0, disp_h - rh));
    // Prefer even upright origin when bounds permit so CFA parity stays minimal.
    if ((bx & 1) != 0 && bx > 0) --bx;
    if ((by & 1) != 0 && by > 0) --by;

    p.valid = true;
    p.tele_mode = tele_mode;
    p.crop_x = bx;
    p.crop_y = by;
    p.crop_w = rw;
    p.crop_h = rh;
    p.sr_out_w = sw;
    p.sr_out_h = sh;
    p.target_out_w = std::min(disp_w, sw);
    p.target_out_h = std::min(disp_h, sh);
    p.trim_x = std::max(0, (sw - p.target_out_w) / 2);
    p.trim_y = std::max(0, (sh - p.target_out_h) / 2);
    return p;
}

struct FullFrameCropPriors {
    bool valid = false;
    bool has_pg = false;
    double pg_sig0_sq = 0.0;
    double pg_gain = 0.0;
    bool has_stage5 = false;
    double mean_g = -1.0;
    float edge_p80 = -1.0f;
    float kr_neutral = 0.0f; // WB-multiplied neutral residual (wb_r*R - G)/G in [-0.35, 0.35]
    float kb_neutral = 0.0f; // WB-multiplied neutral residual (wb_b*B - G)/G in [-0.35, 0.35]
    float raw_rg_med = 0.0f; // diagnostic un-WB median R/G
    float raw_bg_med = 0.0f; // diagnostic un-WB median B/G
    std::vector<std::array<float, 3>> anchor_rgb_samples;
};

namespace detail {
inline float quick_pct_local(std::vector<float>& v, float q) {
    if (v.empty()) return 0.0f;
    const size_t k = static_cast<size_t>(std::clamp(q, 0.0f, 1.0f) * static_cast<float>(v.size() - 1u));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
    return v[k];
}
} // namespace detail

// CFA-aware strided full-frame prior extraction from anchor frame (Bayer any 2x2 phase or X-Trans 6x6).
// Runs in < 8 ms on 45 MP Z8; transfers full-frame photometry, Stage 5 neutral/edge stats, and blind P-G noise
// into ROI-cropped pipelines so crop-SR matches full-frame linear-domain photometry & chroma shrinkage.
template <typename RawAtFn>
inline FullFrameCropPriors extract_full_frame_priors_from_anchor(
    RawAtFn&& raw_at,
    int full_h,
    int full_w,
    bool is_xtrans,
    const uint8_t (&cfa6x6)[6][6],
    const float (&black_c)[4],
    const float (&black_6x6)[6][6],
    float white,
    float min_span,
    float wb_r = 1.0f,
    float wb_b = 1.0f) {
    FullFrameCropPriors pr;
    if (full_h < 24 || full_w < 24) return pr;

    const int r_beg = (full_h / 12) & ~1;
    const int r_end = std::max(r_beg + 1, std::min(full_h - 6, (11 * full_h) / 12));
    const int c_beg = (full_w / 12) & ~1;
    const int c_end = std::max(c_beg + 1, std::min(full_w - 6, (11 * full_w) / 12));
    const int nr = (r_end > r_beg) ? ((r_end - r_beg + 7) / 8) : 0;
    const int nc = (c_end > c_beg) ? ((c_end - c_beg + 7) / 8) : 0;
    if (nr <= 0 || nc <= 0) return pr;

    pr.anchor_rgb_samples.resize(static_cast<size_t>(nr) * static_cast<size_t>(nc));
    std::vector<float> raw_rg_vals, raw_bg_vals;
    std::vector<float> kr_vals, kb_vals;
    std::vector<float> edges;
    const size_t est_cells = static_cast<size_t>(nr) * static_cast<size_t>(nc);
    raw_rg_vals.reserve(est_cells / 2u + 64u);
    raw_bg_vals.reserve(est_cells / 2u + 64u);
    kr_vals.reserve(est_cells / 2u + 64u);
    kb_vals.reserve(est_cells / 2u + 64u);
    edges.reserve(est_cells);

    double mean_g_sum = 0.0;
    size_t mean_g_cnt = 0u;

    auto read_norm = [&](int y, int x, uint8_t& ch_out) noexcept -> float {
        const size_t off = static_cast<size_t>(y) * static_cast<size_t>(full_w) + static_cast<size_t>(x);
        if (!is_xtrans) {
            const int ym = y & 1, xm = x & 1;
            ch_out = cfa6x6[ym][xm];
            const float b = black_c[(ym << 1) | xm];
            return (raw_at(off) - b) / std::max(min_span, white - b);
        }
        const int ym = y % 6, xm = x % 6;
        ch_out = cfa6x6[ym][xm];
        const float b = black_6x6[ym][xm];
        return (raw_at(off) - b) / std::max(min_span, white - b);
    };

    for (int ir = 0; ir < nr; ++ir) {
        const int r0 = r_beg + ir * 8;
        for (int ic = 0; ic < nc; ++ic) {
            const int c0 = c_beg + ic * 8;
            double sr = 0.0, sg = 0.0, sb = 0.0;
            int cr = 0, cg = 0, cb = 0;
            const int span = is_xtrans ? 6 : 4;
            for (int dr = 0; dr < span && r0 + dr < full_h; ++dr) {
                for (int dc = 0; dc < span && c0 + dc < full_w; ++dc) {
                    uint8_t ch = 1u;
                    const float v = read_norm(r0 + dr, c0 + dc, ch);
                    if (ch == 0u) { sr += v; ++cr; }
                    else if (ch == 1u) { sg += v; ++cg; }
                    else { sb += v; ++cb; }
                }
            }
            const float mr = (cr > 0) ? static_cast<float>(sr / cr) : 0.0f;
            const float mg = (cg > 0) ? static_cast<float>(sg / cg) : 0.0f;
            const float mb = (cb > 0) ? static_cast<float>(sb / cb) : 0.0f;
            pr.anchor_rgb_samples[static_cast<size_t>(ir) * static_cast<size_t>(nc) + static_cast<size_t>(ic)] = {mr, mg, mb};
            mean_g_sum += std::max(0.0, static_cast<double>(mg));
            ++mean_g_cnt;
            if (c0 + 3 < full_w && r0 + 1 < full_h) {
                uint8_t ch_a = 0u, ch_b = 0u;
                const int gx0 = (cfa6x6[r0 % 6][c0 % 6] == 1u) ? c0 : (c0 + 1);
                const float g_a = read_norm(r0, gx0, ch_a);
                const float g_b = (gx0 + 2 < full_w) ? read_norm(r0, gx0 + 2, ch_b) : g_a;
                if (ch_a == 1u && ch_b == 1u) edges.push_back(std::fabs(g_b - g_a));
            }
            if (mg > 0.02f && mg < 0.75f && mr > 0.005f && mb > 0.005f && mr < 0.85f && mb < 0.85f) {
                raw_rg_vals.push_back(mr / mg);
                raw_bg_vals.push_back(mb / mg);
                kr_vals.push_back((wb_r * mr - mg) / mg);
                kb_vals.push_back((wb_b * mb - mg) / mg);
            }
        }
    }

    if (mean_g_cnt > 0u) {
        pr.mean_g = mean_g_sum / static_cast<double>(mean_g_cnt);
        pr.edge_p80 = edges.empty() ? 0.01f : detail::quick_pct_local(edges, 0.80f);
        if (kr_vals.size() >= 32u && kb_vals.size() >= 32u) {
            pr.raw_rg_med = detail::quick_pct_local(raw_rg_vals, 0.50f);
            pr.raw_bg_med = detail::quick_pct_local(raw_bg_vals, 0.50f);
            pr.kr_neutral = std::clamp(detail::quick_pct_local(kr_vals, 0.50f), -0.35f, 0.35f);
            pr.kb_neutral = std::clamp(detail::quick_pct_local(kb_vals, 0.50f), -0.35f, 0.35f);
            pr.has_stage5 = true;
        }
    }

    // Strided full-frame green Haar HH noise estimator across 8 luminance bins
    const int step = is_xtrans ? 6 : 2;
    const int stride_y = std::max(step * 2, (full_h / 180) & ~1);
    const int stride_x = std::max(step * 2, (full_w / 180) & ~1);
    struct HhPt { float mean; float hh; };
    std::vector<HhPt> pts;
    pts.reserve(32000u);
    for (int y = 4; y + step < full_h - 4; y += stride_y) {
        for (int x = 4; x + step < full_w - 4; x += stride_x) {
            int xx = x;
            uint8_t c0 = 0u;
            float v00 = read_norm(y, xx, c0);
            if (c0 != 1u && xx + 1 + step < full_w - 4) {
                ++xx;
                v00 = read_norm(y, xx, c0);
            }
            if (c0 != 1u) continue;
            uint8_t c01 = 0u, c10 = 0u, c11 = 0u;
            const float v01 = read_norm(y, xx + step, c01);
            const float v10 = read_norm(y + step, xx, c10);
            const float v11 = read_norm(y + step, xx + step, c11);
            if (c01 != 1u || c10 != 1u || c11 != 1u) continue;
            const float avg = 0.25f * (v00 + v01 + v10 + v11);
            if (avg > 0.85f || avg < -0.05f) continue;
            const float hh = std::fabs(0.5f * (v00 - v01 - v10 + v11));
            pts.push_back({avg, hh});
        }
    }
    if (pts.size() >= 128u) {
        std::sort(pts.begin(), pts.end(), [](const HhPt& a, const HhPt& b) { return a.mean < b.mean; });
        constexpr int kBins = 8;
        std::vector<double> bx_v, by_v;
        for (int b = 0; b < kBins; ++b) {
            const size_t i0 = (pts.size() * static_cast<size_t>(b)) / kBins;
            const size_t i1 = (pts.size() * static_cast<size_t>(b + 1)) / kBins;
            if (i1 <= i0 + 8u) continue;
            std::vector<float> hhs;
            hhs.reserve(i1 - i0);
            double msum = 0.0;
            for (size_t k = i0; k < i1; ++k) {
                hhs.push_back(pts[k].hh);
                msum += std::max(0.0f, pts[k].mean);
            }
            // Lower-quartile MAD scale (q35 / 0.4538) resists edges cleanly in strided sampling
            const float q35 = detail::quick_pct_local(hhs, 0.35f);
            const double sig = static_cast<double>(q35) / 0.453762;
            bx_v.push_back(msum / static_cast<double>(i1 - i0));
            by_v.push_back(sig * sig);
        }
        if (bx_v.size() >= 3u) {
            double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
            const double m = static_cast<double>(bx_v.size());
            for (size_t k = 0; k < bx_v.size(); ++k) {
                sx += bx_v[k]; sy += by_v[k];
                sxx += bx_v[k] * bx_v[k]; sxy += bx_v[k] * by_v[k];
            }
            const double det = m * sxx - sx * sx;
            if (det > 1e-12) {
                const double slope = (m * sxy - sx * sy) / det;
                const double icpt = (sy - slope * sx) / m;
                if (slope > 0.0 && icpt > 0.0) {
                    pr.pg_sig0_sq = std::clamp(icpt, 1e-10, 0.05);
                    pr.pg_gain = std::clamp(slope, 1e-12, 0.25);
                    pr.has_pg = true;
                } else {
                    const double y_min = *std::min_element(by_v.begin(), by_v.end());
                    pr.pg_sig0_sq = std::clamp(y_min, 1e-10, 0.05);
                    pr.pg_gain = std::clamp(std::max(0.0, slope), 1e-12, 0.25);
                    pr.has_pg = true;
                }
            }
        }
    }
    pr.valid = !pr.anchor_rgb_samples.empty();
    return pr;
}

} // namespace heraw_tele

#endif // HERAW_TELE_ROI_HPP
