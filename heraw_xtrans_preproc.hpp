#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "heraw_cfa_contract.hpp"
#include "heraw_motion_surface_ref.hpp"
#include "nj_1x_debayer.hpp"

namespace heraw_xtrans_preproc {

// B10e: Fujifilm MakerNote 0x1023 FocusPixel is encoded in ExifImageWidth x ExifImageHeight
// coordinates (e.g. 4416x2944 on 40MP X-H2 / 26MP X-H2S), NOT full RAW W x H.
inline void normalize_fuji_af_coords(
    int focus_px_x, int focus_px_y,
    uint32_t exif_image_w, uint32_t exif_image_h,
    int raw_w, int raw_h,
    float& out_norm_x, float& out_norm_y
) noexcept {
    if (focus_px_x == 65535 || focus_px_y == 65535 || focus_px_x < 0 || focus_px_y < 0) return;
    const int den_w = (exif_image_w > 0u && uint32_t(focus_px_x) <= exif_image_w)
        ? int(exif_image_w) : std::max(1, raw_w);
    const int den_h = (exif_image_h > 0u && uint32_t(focus_px_y) <= exif_image_h)
        ? int(exif_image_h) : std::max(1, raw_h);
    out_norm_x = float(focus_px_x) / float(std::max(1, den_w));
    out_norm_y = float(focus_px_y) / float(std::max(1, den_h));
}

// B4: X-Trans sensor noise std via 2x2 HH MAD strictly on an all-green 2x2 subblock (period 6),
// immune to cross-channel R/G/B differences that corrupt raw-mosaic lag-1 Haar estimates.
inline float estimate_green_hh_sigma(
    const float* img, int H, int W, const heraw_cfa::CfaSpec& cfa
) {
    if (!img || H < 6 || W < 6) return 1e-4f;
    const int gr0 = cfa.xtrans_gblock_r;
    const int gc0 = cfa.xtrans_gblock_c;
    std::vector<float> diffs;
    if (gr0 >= 0 && gc0 >= 0) {
        diffs.reserve(size_t(H / 6 + 1) * size_t(W / 6 + 1));
        for (int r = gr0; r + 1 < H; r += 6) {
            const float* row0 = img + size_t(r) * size_t(W);
            const float* row1 = row0 + size_t(W);
            for (int c = gc0; c + 1 < W; c += 6) {
                const float hh = 0.5f * (row0[c] - row0[c + 1] - row1[c] + row1[c + 1]);
                diffs.push_back(std::fabs(hh));
            }
        }
    } else {
        diffs.reserve(size_t(H / 6 + 1) * size_t(W / 6 + 1));
        for (int r = 0; r + 6 < H; r += 6) {
            const float* row0 = img + size_t(r) * size_t(W);
            const float* row1 = img + size_t(r + 6) * size_t(W);
            for (int c = 0; c + 6 < W; c += 6) {
                const float hh = 0.5f * (row0[c] - row0[c + 6] - row1[c] + row1[c + 6]);
                diffs.push_back(std::fabs(hh));
            }
        }
    }
    if (diffs.empty()) return 1e-4f;
    const size_t mid = diffs.size() / 2u;
    std::nth_element(diffs.begin(), diffs.begin() + ptrdiff_t(mid), diffs.end());
    return diffs[mid] / 0.67448975f;
}

// B10b: 4-Axis Directional Green on 1x X-Trans Sensor Grid (H1 x W1), shared by main & LOO paths.
template <class ParFn>
inline void build_directional_green_1x(
    const float* __restrict raw0, float* __restrict dst_g,
    int H1, int W1, const heraw_cfa::CfaSpec& cfa, int n_threads, ParFn&& par_rows
) {
    par_rows(H1, n_threads, [&](int r0, int r1, int) {
        constexpr int kDirs[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
        for (int r = r0; r < r1; ++r) {
            for (int c = 0; c < W1; ++c) {
                const int cc0 = cfa.map[r % 6][c % 6];
                const float c_val = raw0[size_t(r) * size_t(W1) + size_t(c)];
                if (cc0 == 1) {
                    dst_g[size_t(r) * size_t(W1) + size_t(c)] = c_val;
                    continue;
                }
                double sum_wg = 0.0;
                double sum_w = 0.0;
                for (int d = 0; d < 4; ++d) {
                    const int dr = kDirs[d][0];
                    const int dc = kDirs[d][1];
                    int kp = 0, km = 0, mp = 0, mm = 0;
                    float gp = 0.0f, gm = 0.0f, cp = 0.0f, cm = 0.0f;
                    for (int k = 1; k <= 3; ++k) {
                        const int rp = r + k * dr;
                        const int cp_x = c + k * dc;
                        if (unsigned(rp) < unsigned(H1) && unsigned(cp_x) < unsigned(W1)) {
                            const int col = cfa.map[rp % 6][cp_x % 6];
                            const float val = raw0[size_t(rp) * size_t(W1) + size_t(cp_x)];
                            if (col == 1 && kp == 0) { kp = k; gp = val; }
                            if (col == cc0 && mp == 0) { mp = k; cp = val; }
                        }
                        const int rm = r - k * dr;
                        const int cm_x = c - k * dc;
                        if (unsigned(rm) < unsigned(H1) && unsigned(cm_x) < unsigned(W1)) {
                            const int col = cfa.map[rm % 6][cm_x % 6];
                            const float val = raw0[size_t(rm) * size_t(W1) + size_t(cm_x)];
                            if (col == 1 && km == 0) { km = k; gm = val; }
                            if (col == cc0 && mm == 0) { mm = k; cm = val; }
                        }
                    }
                    if (kp == 0 && km == 0) continue;
                    const float g_lin = (kp > 0 && km > 0)
                        ? (float(km) * gp + float(kp) * gm) / float(kp + km)
                        : (kp > 0 ? gp : gm);
                    const float grad_g = (kp > 0 && km > 0)
                        ? std::fabs(gp - gm) * (2.0f / float(kp + km))
                        : 1.0f;
                    float lap_c = 0.0f;
                    float corr = 0.0f;
                    if (mp > 0 && mm > 0) {
                        const float c_lin = (float(mm) * cp + float(mp) * cm) / float(mp + mm);
                        lap_c = c_val - c_lin;
                        corr = 0.5f * lap_c;
                    } else if (unsigned(r + dr) < unsigned(H1) && unsigned(c + dc) < unsigned(W1) &&
                               unsigned(r - dr) < unsigned(H1) && unsigned(c - dc) < unsigned(W1)) {
                        lap_c = 0.25f * (2.0f * c_val -
                                         raw0[size_t(r + dr) * size_t(W1) + size_t(c + dc)] -
                                         raw0[size_t(r - dr) * size_t(W1) + size_t(c - dc)]);
                    }
                    const float g_d = g_lin + corr;
                    const float grad_d = grad_g + std::fabs(lap_c);
                    const float w = 1.0f / (1e-8f + grad_d * grad_d);
                    sum_wg += double(w) * double(g_d);
                    sum_w += double(w);
                }
                dst_g[size_t(r) * size_t(W1) + size_t(c)] =
                    sum_w > 0.0 ? float(sum_wg / sum_w) : c_val;
            }
        }
    });
}

// X-Trans 6x6 half-grid green extraction with HalfCellGreenKappa sub-cell centroid compensation.
template <class ParFn>
inline void build_half_green_xtrans(
    const float* __restrict src1x, float* __restrict dst_h, float* __restrict raw_h,
    int H1, int W1, const heraw_cfa::CfaSpec& cfa, int n_threads, ParFn&& par_rows
) {
    const int Hh = H1 / 2;
    const int Wh = W1 / 2;
    std::vector<float> local_raw_h;
    if (!raw_h) {
        local_raw_h.resize(size_t(Hh) * size_t(Wh));
        raw_h = local_raw_h.data();
    }
    par_rows(Hh, n_threads, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            for (int c = 0; c < Wh; ++c) {
                float sum = 0.0f;
                int count = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int y = 2 * r + dy, x = 2 * c + dx;
                        if (cfa.map[y % 6][x % 6] == 1u) {
                            sum += src1x[size_t(y) * size_t(W1) + size_t(x)];
                            ++count;
                        }
                    }
                }
                raw_h[size_t(r) * size_t(Wh) + size_t(c)] = count
                    ? (sum / float(count))
                    : heraw_cfa::CfaSpec::sample_channel_near(src1x, H1, W1, 2 * r, 2 * c, 1u, cfa.map);
            }
        }
    });
    const auto& kappa = cfa.kappa;
    par_rows(Hh, n_threads, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const int rm = std::max(0, r - 1), rp = std::min(Hh - 1, r + 1);
            for (int c = 0; c < Wh; ++c) {
                const size_t hi = size_t(r) * size_t(Wh) + size_t(c);
                const float g_val = raw_h[hi];
                const float cdy = kappa.cg_dy_ref(r, c);
                const float cdx = kappa.cg_dx_ref(r, c);
                if (cdy == 0.0f && cdx == 0.0f) {
                    dst_h[hi] = g_val;
                    continue;
                }
                float g_min = g_val, g_max = g_val;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int y = 2 * r + dy, x = 2 * c + dx;
                        const float gs = (cfa.map[y % 6][x % 6] == 1u)
                            ? src1x[size_t(y) * size_t(W1) + size_t(x)]
                            : heraw_cfa::CfaSpec::sample_channel_near(src1x, H1, W1, y, x, 1u, cfa.map);
                        g_min = std::min(g_min, gs);
                        g_max = std::max(g_max, gs);
                    }
                }
                const int cm = std::max(0, c - 1), cp = std::min(Wh - 1, c + 1);
                const float dy_span = float(2 * (rp - rm)) + (kappa.cg_dy_ref(rp, c) - kappa.cg_dy_ref(rm, c));
                const float dx_span = float(2 * (cp - cm)) + (kappa.cg_dx_ref(r, cp) - kappa.cg_dx_ref(r, cm));
                const float gy_1x = (dy_span > 0.5f) ? ((raw_h[size_t(rp) * Wh + c] - raw_h[size_t(rm) * Wh + c]) / dy_span) : 0.0f;
                const float gx_1x = (dx_span > 0.5f) ? ((raw_h[size_t(r) * Wh + cp] - raw_h[size_t(r) * Wh + cm]) / dx_span) : 0.0f;
                dst_h[hi] = std::clamp(g_val - (cdy * gy_1x + cdx * gx_1x), g_min, g_max);
            }
        }
    });
}

// X-Trans full-frame photometry sampler (6x6 supercell).
template <class RawAtFn, class ParFn>
inline void sample_full_anchor_rgb_xtrans(
    RawAtFn&& raw_f32_at, int full_h, int full_w,
    const heraw_cfa::CfaSpec& cfa,
    const float black_6x6[6][6], float white, float min_sp,
    int r_beg, int c_beg, int nr, int nc,
    std::vector<std::array<float, 3>>& out_samples,
    int n_threads, ParFn&& par_rows
) {
    out_samples.resize(size_t(nr) * size_t(nc));
    par_rows(nr, n_threads, [&](int ir0, int ir1, int) {
        for (int ir = ir0; ir < ir1; ++ir) {
            const int r0 = r_beg + ir * 8;
            for (int ic = 0; ic < nc; ++ic) {
                const int c0 = c_beg + ic * 8;
                double sr = 0.0, sg = 0.0, sb = 0.0;
                int cr = 0, cg = 0, cb = 0;
                for (int dr = 0; dr < 6 && r0 + dr < full_h; ++dr) {
                    const int ym = (r0 + dr) % 6;
                    const size_t ro = size_t(r0 + dr) * size_t(full_w);
                    for (int dc = 0; dc < 6 && c0 + dc < full_w; ++dc) {
                        const int xm = (c0 + dc) % 6;
                        const float b = black_6x6[ym][xm];
                        const float v = (raw_f32_at(ro + size_t(c0 + dc)) - b) / std::max(min_sp, white - b);
                        const uint8_t ch = cfa.map[ym][xm];
                        if (ch == 0u) { sr += double(v); ++cr; }
                        else if (ch == 1u) { sg += double(v); ++cg; }
                        else { sb += double(v); ++cb; }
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

// X-Trans 6-snapped wide-field ROI crop tracker using 2x2-cell Green overview.
// Every 2x2 cell in X-Trans contains >= 2 green photosites, so snapping tracked shifts
// to multiples of 6 preserves exact 6x6 CFA phase across companion frames.
template <class FrameT>
inline size_t track_crop_shifts_xtrans(
    const std::vector<FrameT>& frames,
    const std::vector<int>& light_indices,
    int full_h, int full_w,
    int pad_r0, int pad_c0, int pad_r1, int pad_c1,
    std::vector<uint8_t>& crop_track_ambiguous,
    std::vector<std::array<int, 2>>& crop_track_shifts_yx
) {
    constexpr int period = 6;
    constexpr int kTrackR1x = 640;
    const int pad_h = pad_r1 - pad_r0;
    const int pad_w = pad_c1 - pad_c0;
    if (light_indices.size() < 2u || pad_h < 64 || pad_w < 64 ||
        (full_h <= pad_h + 6 && full_w <= pad_w + 6)) return 0;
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

    auto extract_board_green = [&](const FrameT& uf) {
        std::vector<float> sub(size_t(brd_hh) * size_t(brd_wh), 0.0f);
        const float min_sp = uf.min_span();
        for (int rh = 0; rh < brd_hh; ++rh) {
            const int r_base = brd_r0 + 2 * rh;
            float* dst = sub.data() + size_t(rh) * size_t(brd_wh);
            for (int ch = 0; ch < brd_wh; ++ch) {
                const int c_base = brd_c0 + 2 * ch;
                float gs = 0.0f;
                int gc = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    const int rr = r_base + dy;
                    const int ym = rr % 6;
                    const size_t ro = size_t(rr) * size_t(full_w);
                    for (int dx = 0; dx < 2; ++dx) {
                        const int cc = c_base + dx;
                        const int xm = cc % 6;
                        if (uf.cfa6x6[ym][xm] == 1u) {
                            const float b = uf.black_6x6[ym][xm];
                            gs += (uf.raw_f32(ro + size_t(cc)) - b) / std::max(min_sp, uf.white - b);
                            ++gc;
                        }
                    }
                }
                dst[ch] = (gc > 0) ? (gs / float(gc)) : 0.0f;
            }
        }
        return sub;
    };

    const auto anc_g = extract_board_green(u0);
    const int max_r0 = std::max(0, ((full_h - pad_h) / period) * period);
    const int max_c0 = std::max(0, ((full_w - pad_w) / period) * period);
    size_t tracked_cnt = 0;
    for (size_t i = 1; i < light_indices.size(); ++i) {
        const auto& ufi = frames[light_indices[i]];
        if (ufi.bayer.size() < size_t(full_h) * size_t(full_w)) continue;
        const auto cmp_g = extract_board_green(ufi);
        const auto tr = heraw_motion_surface::track_wide_roi_sublattices(
            anc_g.data(), anc_g.data(), brd_hh, brd_wh, nom_xh, nom_yh,
            cmp_g.data(), cmp_g.data(), brd_hh, brd_wh, nom_xh, nom_yh,
            tpl_hh, tpl_wh, kTrackR1x / 2);
        crop_track_ambiguous[i] = tr.periodic_ambiguous ? 1u : 0u;
        if (tr.verified && (tr.dy_even != 0 || tr.dx_even != 0)) {
            const int tgt_r = std::max(0, pad_r0 + tr.dy_even);
            const int tgt_c = std::max(0, pad_c0 + tr.dx_even);
            const int s_r0 = std::clamp(((tgt_r + period / 2) / period) * period, 0, max_r0);
            const int s_c0 = std::clamp(((tgt_c + period / 2) / period) * period, 0, max_c0);
            crop_track_shifts_yx[i] = {s_r0 - pad_r0, s_c0 - pad_c0};
            if (crop_track_shifts_yx[i][0] != 0 || crop_track_shifts_yx[i][1] != 0) ++tracked_cnt;
        }
    }
    return tracked_cnt;
}

// X-Trans frame hot-pixel rejection (using 2x2 all-green HH sigma, B4) + optional dataset anchor clean.
template <class PlaneQStdFn, class ParFn>
inline size_t clean_hot_pixels_xtrans_frame(
    std::vector<float>& frame_lin,
    std::vector<float>* dataset_anchor_c13_cln,
    int H1, int W1, const heraw_cfa::CfaSpec& cfa,
    const float wb[3], bool silicon_clean, bool is_astro, bool is_anchor,
    bool has_wctx, PlaneQStdFn&& eval_plane_qstd,
    int n_threads, ParFn&& par_rows
) {
    const float x_sig = std::max(1e-4f, estimate_green_hh_sigma(frame_lin.data(), H1, W1, cfa));
    const std::vector<float> orig_xlin = frame_lin;
    const bool want_ds = (dataset_anchor_c13_cln != nullptr && is_anchor);
    if (want_ds) *dataset_anchor_c13_cln = orig_xlin;
    auto sample_xlin = [&](int yy, int xx) noexcept -> float {
        return orig_xlin[size_t(yy) * size_t(W1) + size_t(xx)];
    };
    std::atomic<size_t> hot_cnt{0};
    par_rows(std::max(0, H1 - 2), n_threads, [&](int r0, int r1, int) {
        size_t local_hot = 0;
        for (int rr = r0; rr < r1; ++rr) {
            const int r = rr + 1;
            for (int c = 1; c < W1 - 1; ++c) {
                const size_t idx = size_t(r) * size_t(W1) + size_t(c);
                const float v = orig_xlin[idx];
                const int ci = cfa.map[r % 6][c % 6];
                // Same-channel neighbors only (never cross-channel 3x3, which has 0 same-channel
                // R/B neighbors on X-Trans and destroys saturated R/B chroma):
                //   Green (ci==1): [-1,+1]^2 has exactly 4 same-channel G neighbors.
                //   Red/Blue (ci!=1): [-2,+2]^2 has exactly 5 same-channel R/B neighbors.
                const int rad = (ci == 1) ? 1 : 2;
                float same_vals[8] = {};
                int same_cnt = 0;
                float same_max = -1e30f;
                for (int dy = -rad; dy <= rad; ++dy) {
                    const int nr = r + dy;
                    if (nr < 0 || nr >= H1) continue;
                    const uint8_t* nrcfa = cfa.map[nr % 6];
                    const float* nrow = orig_xlin.data() + size_t(nr) * size_t(W1);
                    for (int dx = -rad; dx <= rad; ++dx) {
                        if (dy == 0 && dx == 0) continue;
                        const int nc = c + dx;
                        if (nc < 0 || nc >= W1) continue;
                        if (nrcfa[nc % 6] == ci && same_cnt < 8) {
                            const float nv = nrow[nc];
                            same_vals[same_cnt++] = nv;
                            same_max = std::max(same_max, nv);
                        }
                    }
                }
                if (same_cnt < 3) continue;
                for (int i = 1; i < same_cnt; ++i) {
                    const float key = same_vals[i];
                    int j = i - 1;
                    while (j >= 0 && same_vals[j] > key) {
                        same_vals[j + 1] = same_vals[j];
                        --j;
                    }
                    same_vals[j + 1] = key;
                }
                const float med_same = ((same_cnt & 1) != 0)
                    ? same_vals[same_cnt >> 1]
                    : 0.5f * (same_vals[(same_cnt >> 1) - 1] + same_vals[same_cnt >> 1]);
                const float diff = v - med_same;
                if (diff <= 0.0f) continue;
                const float eff_xsig = has_wctx
                    ? std::hypot(x_sig, eval_plane_qstd(r, std::max(0.0f, med_same), ci != 1))
                    : x_sig;
                const bool has_skirt = (diff > 9.5f * eff_xsig)
                    ? nj_1x::detail::xtrans_has_chroma_free_psf_skirt(
                          sample_xlin, r, c, H1, W1, 0, 0, cfa.map, wb, diff, eff_xsig, is_astro)
                    : true;
                if (silicon_clean && diff > 12.0f * eff_xsig &&
                    (same_max - med_same) <= (is_astro ? 0.14f : 0.22f) * diff &&
                    !has_skirt) {
                    frame_lin[idx] = med_same;
                    ++local_hot;
                }
                if (want_ds && diff > 9.5f * eff_xsig &&
                    (same_max - med_same) <= (is_astro ? 0.14f : 0.22f) * diff &&
                    !has_skirt) {
                    (*dataset_anchor_c13_cln)[idx] = med_same;
                }
            }
        }
        if (local_hot > 0 && is_anchor) hot_cnt.fetch_add(local_hot, std::memory_order_relaxed);
    });
    return hot_cnt.load(std::memory_order_relaxed);
}

} // namespace heraw_xtrans_preproc
