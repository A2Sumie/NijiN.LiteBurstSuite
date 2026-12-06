#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "heraw_cfa_contract.hpp"
#include "heraw_motion_surface_ref.hpp"

namespace heraw_bayer_preproc {

// 4-Axis 8-Directional CFA-Aware RCD / Hamilton-Adams Green on 1x Bayer Sensor Grid (H1 x W1).
template <class ParFn>
inline void build_hamilton_adams_green_1x(
    const float* __restrict bayer0, float* __restrict g_ha_out,
    int H1, int W1, const heraw_cfa::CfaSpec& cfa, int n_threads, ParFn&& par_rows,
    const float wb_rgb[3] = nullptr
) {
    const float wb_g = (wb_rgb && wb_rgb[1] > 1e-6f) ? wb_rgb[1] : 1.0f;
    const float wb_sc[3] = {
        (wb_rgb && wb_rgb[0] > 1e-6f) ? std::clamp(wb_rgb[0] / wb_g, 0.25f, 4.0f) : 1.0f,
        1.0f,
        (wb_rgb && wb_rgb[2] > 1e-6f) ? std::clamp(wb_rgb[2] / wb_g, 0.25f, 4.0f) : 1.0f
    };
    std::vector<float> g_hv(size_t(H1) * size_t(W1), 0.0f);
    par_rows(H1, n_threads, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const int rm1 = std::clamp(r - 1, 0, H1 - 1), rp1 = std::clamp(r + 1, 0, H1 - 1);
            const int rm2 = std::clamp(r - 2, 0, H1 - 1), rp2 = std::clamp(r + 2, 0, H1 - 1);
            const uint8_t* rcfa = cfa.map[r & 1];
            for (int c = 0; c < W1; ++c) {
                const size_t idx = size_t(r) * size_t(W1) + size_t(c);
                const uint8_t col = rcfa[c & 1];
                if (col == 1u) {
                    g_hv[idx] = bayer0[idx];
                    continue;
                }
                const float wbc = wb_sc[col < 3u ? col : 1u];
                const int cm1 = std::clamp(c - 1, 0, W1 - 1), cp1 = std::clamp(c + 1, 0, W1 - 1);
                const int cm2 = std::clamp(c - 2, 0, W1 - 1), cp2 = std::clamp(c + 2, 0, W1 - 1);

                const float gL = bayer0[size_t(r) * W1 + cm1], gR = bayer0[size_t(r) * W1 + cp1];
                const float gU = bayer0[size_t(rm1) * W1 + c], gD = bayer0[size_t(rp1) * W1 + c];
                const float c0 = bayer0[idx];
                const float lapH = wbc * (2.0f * c0 - bayer0[size_t(r) * W1 + cm2] - bayer0[size_t(r) * W1 + cp2]);
                const float lapV = wbc * (2.0f * c0 - bayer0[size_t(rm2) * W1 + c] - bayer0[size_t(rp2) * W1 + c]);

                const float dH = std::fabs(gL - gR) + std::fabs(lapH);
                const float dV = std::fabs(gU - gD) + std::fabs(lapV);
                const float gH = 0.5f * (gL + gR) + 0.25f * lapH;
                const float gV = 0.5f * (gU + gD) + 0.25f * lapV;

                const float m_loc = std::max(0.0f, 0.25f * (gL + gR + gU + gD));
                const float eps_ha = 1e-5f * m_loc * m_loc + 1e-12f;
                const float wH = 1.0f / (dH * dH + eps_ha);
                const float wV = 1.0f / (dV * dV + eps_ha);
                const float g_est = (wH * gH + wV * gV) / (wH + wV);

                const float gmin = std::min(std::min(gL, gR), std::min(gU, gD));
                const float gmax = std::max(std::max(gL, gR), std::max(gU, gD));
                const float span = gmax - gmin;
                g_hv[idx] = std::clamp(g_est, gmin - 0.08f * span, gmax + 0.08f * span);
            }
        }
    });

    // Pass 2: 4-axis (H, V, D45, D135) ratio/color-difference directional refinement
    par_rows(H1, n_threads, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const int rm1 = std::clamp(r - 1, 0, H1 - 1), rp1 = std::clamp(r + 1, 0, H1 - 1);
            const int rm2 = std::clamp(r - 2, 0, H1 - 1), rp2 = std::clamp(r + 2, 0, H1 - 1);
            const uint8_t* rcfa = cfa.map[r & 1];
            for (int c = 0; c < W1; ++c) {
                const size_t idx = size_t(r) * size_t(W1) + size_t(c);
                const uint8_t col = rcfa[c & 1];
                if (col == 1u) {
                    g_ha_out[idx] = bayer0[idx];
                    continue;
                }
                const float wbc = wb_sc[col < 3u ? col : 1u];
                const int cm1 = std::clamp(c - 1, 0, W1 - 1), cp1 = std::clamp(c + 1, 0, W1 - 1);
                const int cm2 = std::clamp(c - 2, 0, W1 - 1), cp2 = std::clamp(c + 2, 0, W1 - 1);
                const float c0 = bayer0[idx];

                const float gL = bayer0[size_t(r) * W1 + cm1], gR = bayer0[size_t(r) * W1 + cp1];
                const float gU = bayer0[size_t(rm1) * W1 + c], gD = bayer0[size_t(rp1) * W1 + c];
                const float lapH = wbc * (2.0f * c0 - bayer0[size_t(r) * W1 + cm2] - bayer0[size_t(r) * W1 + cp2]);
                const float lapV = wbc * (2.0f * c0 - bayer0[size_t(rm2) * W1 + c] - bayer0[size_t(rp2) * W1 + c]);
                const float gH = 0.5f * (gL + gR) + 0.25f * lapH;
                const float gV = 0.5f * (gU + gD) + 0.25f * lapV;
                const float dH = std::fabs(gL - gR) + std::fabs(lapH);
                const float dV = std::fabs(gU - gD) + std::fabs(lapV);

                const float gNE = g_hv[size_t(rm1) * W1 + cp1], gSW = g_hv[size_t(rp1) * W1 + cm1];
                const float gNW = g_hv[size_t(rm1) * W1 + cm1], gSE = g_hv[size_t(rp1) * W1 + cp1];
                const float cNE2 = bayer0[size_t(rm2) * W1 + cp2], cSW2 = bayer0[size_t(rp2) * W1 + cm2];
                const float cNW2 = bayer0[size_t(rm2) * W1 + cm2], cSE2 = bayer0[size_t(rp2) * W1 + cp2];
                const float lap45 = wbc * (2.0f * c0 - cNE2 - cSW2);
                const float lap135 = wbc * (2.0f * c0 - cNW2 - cSE2);
                const float g45 = 0.5f * (gNE + gSW) + 0.25f * lap45;
                const float g135 = 0.5f * (gNW + gSE) + 0.25f * lap135;
                const float d45 = 1.35f * (std::fabs(gNE - gSW) + std::fabs(lap45));
                const float d135 = 1.35f * (std::fabs(gNW - gSE) + std::fabs(lap135));

                const float m_loc = std::max(0.0f, 0.25f * (gL + gR + gU + gD));
                const float eps_ha = 1e-5f * m_loc * m_loc + 1e-12f;
                const float wH = 1.0f / (dH * dH + eps_ha);
                const float wV = 1.0f / (dV * dV + eps_ha);
                const float w45 = 0.65f / (d45 * d45 + eps_ha);
                const float w135 = 0.65f / (d135 * d135 + eps_ha);
                const float g_est = (wH * gH + wV * gV + w45 * g45 + w135 * g135) / (wH + wV + w45 + w135);

                const float gmin = std::min(std::min(gL, gR), std::min(gU, gD));
                const float gmax = std::max(std::max(gL, gR), std::max(gU, gD));
                const float span = gmax - gmin;
                g_ha_out[idx] = std::clamp(g_est, gmin - 0.06f * span, gmax + 0.06f * span);
            }
        }
    });
}

// Fast 2x2 Bayer half-grid green extraction (zero modulo, pure G1+G2 average).
template <class ParFn>
inline void build_half_green_bayer(
    const float* __restrict src1x, float* __restrict dst_h,
    int H1, int W1, const heraw_cfa::CfaSpec& cfa, int n_threads, ParFn&& par_rows
) {
    const int Hh = H1 / 2;
    const int Wh = W1 / 2;
    const int g0_dx = cfa.bayer_g_col[0];
    const int g1_dx = cfa.bayer_g_col[1];
    par_rows(Hh, n_threads, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const float* row0 = src1x + size_t(2 * r) * size_t(W1);
            const float* row1 = row0 + size_t(W1);
            float* dst = dst_h + size_t(r) * size_t(Wh);
            for (int c = 0; c < Wh; ++c) {
                dst[c] = 0.5f * (row0[2 * c + g0_dx] + row1[2 * c + g1_dx]);
            }
        }
    });
}

// CFA-aware full-frame Bayer photometry sampler (safe for RGGB/BGGR/GRBG/GBRG).
template <class RawAtFn, class ParFn>
inline void sample_full_anchor_rgb_bayer(
    RawAtFn&& raw_f32_at, int full_h, int full_w,
    const heraw_cfa::CfaSpec& cfa,
    const float black_c[4], float white, float min_sp,
    int r_beg, int c_beg, int nr, int nc,
    std::vector<std::array<float, 3>>& out_samples,
    int n_threads, ParFn&& par_rows
) {
    out_samples.resize(size_t(nr) * size_t(nc));
    const float b0 = black_c[0], inv0 = 1.0f / std::max(min_sp, white - b0);
    const float b1 = black_c[1], inv1 = 1.0f / std::max(min_sp, white - b1);
    const float b2 = black_c[2], inv2 = 1.0f / std::max(min_sp, white - b2);
    const float b3 = black_c[3], inv3 = 1.0f / std::max(min_sp, white - b3);
    const uint8_t ch00 = cfa.map[0][0], ch01 = cfa.map[0][1];
    const uint8_t ch10 = cfa.map[1][0], ch11 = cfa.map[1][1];
    par_rows(nr, n_threads, [&](int ir0, int ir1, int) {
        for (int ir = ir0; ir < ir1; ++ir) {
            const int r0 = r_beg + ir * 8;
            for (int ic = 0; ic < nc; ++ic) {
                const int c0 = c_beg + ic * 8;
                double sr = 0.0, sg = 0.0, sb = 0.0;
                int cr = 0, cg = 0, cb = 0;
                auto acc = [&](uint8_t ch, double v) noexcept {
                    if (ch == 0u) { sr += v; ++cr; }
                    else if (ch == 1u) { sg += v; ++cg; }
                    else { sb += v; ++cb; }
                };
                for (int dr = 0; dr < 6 && r0 + dr + 1 < full_h; dr += 2) {
                    const size_t ro0 = size_t(r0 + dr) * size_t(full_w);
                    const size_t ro1 = ro0 + size_t(full_w);
                    for (int dc = 0; dc < 6 && c0 + dc + 1 < full_w; dc += 2) {
                        const size_t cc = size_t(c0 + dc);
                        acc(ch00, double((raw_f32_at(ro0 + cc) - b0) * inv0));
                        acc(ch01, double((raw_f32_at(ro0 + cc + 1) - b1) * inv1));
                        acc(ch10, double((raw_f32_at(ro1 + cc) - b2) * inv2));
                        acc(ch11, double((raw_f32_at(ro1 + cc + 1) - b3) * inv3));
                    }
                }
                out_samples[size_t(ir) * size_t(nc) + size_t(ic)] = {
                    cr > 0 ? static_cast<float>(sr / double(cr)) : 0.0f,
                    cg > 0 ? static_cast<float>(sg / double(cg)) : 0.0f,
                    cb > 0 ? static_cast<float>(sb / double(cb)) : 0.0f
                };
            }
        }
    });
}

// Wide-field Bayer G1/G2 even-snapped ROI crop tracker.
template <class FrameT>
inline size_t track_crop_shifts_bayer(
    const std::vector<FrameT>& frames,
    const std::vector<int>& light_indices,
    int full_h, int full_w,
    int pad_r0, int pad_c0, int pad_r1, int pad_c1,
    bool g2_only_crop,
    std::vector<uint8_t>& crop_track_ambiguous,
    std::vector<std::array<int, 2>>& crop_track_shifts_yx
) {
    constexpr int period = 2;
    constexpr int kTrackR1x = 640;
    const int pad_h = pad_r1 - pad_r0;
    const int pad_w = pad_c1 - pad_c0;
    if (light_indices.size() < 2u || pad_h < 64 || pad_w < 64 ||
        (full_h <= pad_h + 4 && full_w <= pad_w + 4)) return 0;
    const auto& u0 = frames[light_indices[0]];
    if (u0.bayer.size() < size_t(full_h) * size_t(full_w)) return 0;

    int brd_r0 = (std::max(0, pad_r0 - kTrackR1x) / period) * period;
    int brd_c0 = (std::max(0, pad_c0 - kTrackR1x) / period) * period;
    int brd_r1 = std::min(full_h, ((pad_r1 + kTrackR1x + period - 1) / period) * period);
    int brd_c1 = std::min(full_w, ((pad_c1 + kTrackR1x + period - 1) / period) * period);
    brd_r1 -= (brd_r1 - brd_r0) & 1;
    brd_c1 -= (brd_c1 - brd_c0) & 1;
    const int brd_hh = (brd_r1 - brd_r0) / 2;
    const int brd_wh = (brd_c1 - brd_c0) / 2;
    const int nom_yh = (pad_r0 - brd_r0) / 2;
    const int nom_xh = (pad_c0 - brd_c0) / 2;
    const int tpl_hh = pad_h / 2;
    const int tpl_wh = pad_w / 2;
    if (brd_hh < tpl_hh || brd_wh < tpl_wh || tpl_hh < 16 || tpl_wh < 16) return 0;

    int g1_py = 0, g1_px = 1, g2_py = 1, g2_px = 0;
    heraw_motion_surface::bayer_green_sites(u0.cfa6x6, g1_py, g1_px, g2_py, g2_px);
    auto extract_board_sub = [&](const FrameT& uf, int py, int px) {
        std::vector<float> sub(size_t(brd_hh) * size_t(brd_wh));
        const float min_sp = uf.min_span();
        const float b = uf.black_c[(py << 1) | px];
        const float inv_s = 1.0f / std::max(min_sp, uf.white - b);
        for (int rh = 0; rh < brd_hh; ++rh) {
            const size_t ro = size_t(brd_r0 + 2 * rh + py) * size_t(full_w) + size_t(brd_c0);
            float* dst = sub.data() + size_t(rh) * size_t(brd_wh);
            for (int ch = 0; ch < brd_wh; ++ch) {
                dst[ch] = (uf.raw_f32(ro + size_t(2 * ch + px)) - b) * inv_s;
            }
        }
        return sub;
    };
    const auto anc_g2 = extract_board_sub(u0, g2_py, g2_px);
    const auto anc_fwd = g2_only_crop ? std::vector<float>{} : extract_board_sub(u0, g1_py, g1_px);
    const int max_r0 = std::max(0, ((full_h - pad_h) / period) * period);
    const int max_c0 = std::max(0, ((full_w - pad_w) / period) * period);
    size_t tracked_cnt = 0;
    for (size_t i = 1; i < light_indices.size(); ++i) {
        const auto& ufi = frames[light_indices[i]];
        if (ufi.bayer.size() < size_t(full_h) * size_t(full_w)) continue;
        const auto cmp_g2 = extract_board_sub(ufi, g2_py, g2_px);
        const auto cmp_fwd = g2_only_crop ? std::vector<float>{} : extract_board_sub(ufi, g1_py, g1_px);
        const auto tr = heraw_motion_surface::track_wide_roi_sublattices(
            g2_only_crop ? anc_g2.data() : anc_fwd.data(),
            anc_g2.data(), brd_hh, brd_wh, nom_xh, nom_yh,
            g2_only_crop ? cmp_g2.data() : cmp_fwd.data(),
            cmp_g2.data(), brd_hh, brd_wh, nom_xh, nom_yh,
            tpl_hh, tpl_wh, kTrackR1x / 2);
        crop_track_ambiguous[i] = tr.periodic_ambiguous ? 1u : 0u;
        if (tr.verified && (tr.dy_even != 0 || tr.dx_even != 0)) {
            const int s_r0 = std::clamp(((pad_r0 + tr.dy_even) / period) * period, 0, max_r0);
            const int s_c0 = std::clamp(((pad_c0 + tr.dx_even) / period) * period, 0, max_c0);
            crop_track_shifts_yx[i] = {s_r0 - pad_r0, s_c0 - pad_c0};
            if (crop_track_shifts_yx[i][0] != 0 || crop_track_shifts_yx[i][1] != 0) ++tracked_cnt;
        }
    }
    return tracked_cnt;
}

} // namespace heraw_bayer_preproc
