#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#pragma once

#include <algorithm>
#include <atomic>
#include <limits>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace heraw_geom {

template <typename T>
constexpr T clamp_val(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct SensorGeometryContract {
    int raw_active_left = 0;
    int raw_active_top = 0;
    int full_H1 = 0;
    int full_W1 = 0;
    int crop_origin_y_1x = 0;
    int crop_origin_x_1x = 0;
    int libraw_flip = 0;

    static constexpr double sample_center_1x(int crop_0_1x, int idx_s, int scale) noexcept {
        return static_cast<double>(crop_0_1x) + (static_cast<double>(idx_s) + 0.5) / static_cast<double>(scale > 0 ? scale : 1);
    }

    double center_y_1x(int y_s, int scale) const noexcept {
        return sample_center_1x(crop_origin_y_1x, y_s, scale);
    }

    double center_x_1x(int x_s, int scale) const noexcept {
        return sample_center_1x(crop_origin_x_1x, x_s, scale);
    }

    int effective_full_H1(int fallback_H1) const noexcept {
        return full_H1 > 0 ? full_H1 : fallback_H1;
    }

    int effective_full_W1(int fallback_W1) const noexcept {
        return full_W1 > 0 ? full_W1 : fallback_W1;
    }

    float local_opt_cy_1x(int fallback_H1, int slice_origin_y_1x = 0) const noexcept {
        return 0.5f * static_cast<float>(effective_full_H1(fallback_H1)) -
               static_cast<float>(crop_origin_y_1x + slice_origin_y_1x);
    }

    float local_opt_cx_1x(int fallback_W1, int slice_origin_x_1x = 0) const noexcept {
        return 0.5f * static_cast<float>(effective_full_W1(fallback_W1)) -
               static_cast<float>(crop_origin_x_1x + slice_origin_x_1x);
    }

    float inv_opt_radius_1x(int fallback_H1, int fallback_W1) const noexcept {
        const float cy = 0.5f * static_cast<float>(effective_full_H1(fallback_H1));
        const float cx = 0.5f * static_cast<float>(effective_full_W1(fallback_W1));
        return 1.0f / std::max(1.0f, std::max(cy, cx));
    }

    static constexpr uint16_t flip_to_exif_orientation(int flip) noexcept {
        switch (flip) {
            case 2: return 2;
            case 3: return 3;
            case 4: return 4;
            case 7: return 5;
            case 6: return 6;
            case 8: return 7;
            case 5: return 8;
            default: return 1;
        }
    }

    static constexpr int exif_orientation_to_flip(uint16_t orient) noexcept {
        switch (orient) {
            case 2: return 2;
            case 3: return 3;
            case 4: return 4;
            case 5: return 7;
            case 6: return 6;
            case 7: return 8;
            case 8: return 5;
            default: return 0;
        }
    }

    static constexpr bool flip_swaps_axes(int flip) noexcept {
        return flip == 5 || flip == 6 || flip == 7 || flip == 8;
    }

    static inline void shift_cfa6x6(
        const uint8_t src[6][6], int dy_1x, int dx_1x, uint8_t dst[6][6]
    ) noexcept {
        const int sy0 = ((dy_1x % 6) + 6) % 6;
        const int sx0 = ((dx_1x % 6) + 6) % 6;
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                dst[r][c] = src[(sy0 + r) % 6][(sx0 + c) % 6];
            }
        }
    }
};

struct HalfCellGreenKappa {
    uint8_t cfa[6][6] = {
        {0, 1, 0, 1, 0, 1},
        {1, 2, 1, 2, 1, 2},
        {0, 1, 0, 1, 0, 1},
        {1, 2, 1, 2, 1, 2},
        {0, 1, 0, 1, 0, 1},
        {1, 2, 1, 2, 1, 2}
    };
    int ng[3][3] = {{2, 2, 2}, {2, 2, 2}, {2, 2, 2}};
    float inv_ng[3][3] = {{0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}};
    float cg_dy[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float cg_dx[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    int total_greens_6x6 = 18;

    static inline HalfCellGreenKappa from_cfa6x6(const uint8_t cfa6x6[6][6]) noexcept {
        HalfCellGreenKappa out;
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) out.cfa[r][c] = cfa6x6[r][c];
        }
        int tot = 0;
        for (int rh = 0; rh < 3; ++rh) {
            for (int ch = 0; ch < 3; ++ch) {
                int cnt = 0;
                float sdy = 0.0f, sdx = 0.0f;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        if (cfa6x6[2 * rh + dy][2 * ch + dx] == 1u) {
                            sdy += (static_cast<float>(dy) - 0.5f);
                            sdx += (static_cast<float>(dx) - 0.5f);
                            ++cnt;
                        }
                    }
                }
                tot += cnt;
                out.ng[rh][ch] = cnt;
                // When cnt == 0, sample_cfa_channel averages up to 4 nearest axial green taps -> inv_ng = 0.25f.
                out.inv_ng[rh][ch] = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.25f;
                out.cg_dy[rh][ch] = (cnt > 0) ? (sdy / static_cast<float>(cnt)) : 0.0f;
                out.cg_dx[rh][ch] = (cnt > 0) ? (sdx / static_cast<float>(cnt)) : 0.0f;
            }
        }
        out.total_greens_6x6 = tot;
        return out;
    }

    inline float kappa_ref(int rh, int ch) const noexcept {
        return inv_ng[((rh % 3) + 3) % 3][((ch % 3) + 3) % 3];
    }

    inline float cg_dy_ref(int rh, int ch) const noexcept {
        return cg_dy[((rh % 3) + 3) % 3][((ch % 3) + 3) % 3];
    }

    inline float cg_dx_ref(int rh, int ch) const noexcept {
        return cg_dx[((rh % 3) + 3) % 3][((ch % 3) + 3) % 3];
    }

    inline float kappa_bilerp_clamped(int Hh, int Wh, float wy, float wx) const noexcept {
        const float yc = clamp_val(wy, 0.0f, static_cast<float>(std::max(0, Hh - 1)));
        const float xc = clamp_val(wx, 0.0f, static_cast<float>(std::max(0, Wh - 1)));
        const int r0 = clamp_val(static_cast<int>(std::floor(yc)), 0, std::max(0, Hh - 1));
        const int c0 = clamp_val(static_cast<int>(std::floor(xc)), 0, std::max(0, Wh - 1));
        const int r1 = std::min(std::max(0, Hh - 1), r0 + 1);
        const int c1 = std::min(std::max(0, Wh - 1), c0 + 1);
        const float v = yc - static_cast<float>(r0);
        const float u = xc - static_cast<float>(c0);
        const float b00 = (1.0f - v) * (1.0f - u);
        const float b01 = (1.0f - v) * u;
        const float b10 = v * (1.0f - u);
        const float b11 = v * u;

        // Coalesce duplicate cell coordinates on clamped borders BEFORE squaring!
        if (r0 != r1 && c0 != c1) {
            return b00 * b00 * kappa_ref(r0, c0) +
                   b01 * b01 * kappa_ref(r0, c1) +
                   b10 * b10 * kappa_ref(r1, c0) +
                   b11 * b11 * kappa_ref(r1, c1);
        }
        int coords_r[4] = {r0, r0, r1, r1};
        int coords_c[4] = {c0, c1, c0, c1};
        float bw[4] = {b00, b01, b10, b11};
        float ksum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            if (bw[i] == 0.0f) continue;
            float w_merged = bw[i];
            for (int j = i + 1; j < 4; ++j) {
                if (coords_r[j] == coords_r[i] && coords_c[j] == coords_c[i]) {
                    w_merged += bw[j];
                    bw[j] = 0.0f;
                }
            }
            ksum += w_merged * w_merged * kappa_ref(coords_r[i], coords_c[i]);
        }
        return ksum;
    }

    inline float cell_shifted_var(int Hh, int Wh, float wy, float wx, float rho_row) const noexcept {
        if (std::fabs(rho_row) <= 1e-12f) return kappa_bilerp_clamped(Hh, Wh, wy, wx);
        const int h_max = std::max(0, Hh - 1);
        const int w_max = std::max(0, Wh - 1);
        const float fy = std::floor(wy);
        const float fx = std::floor(wx);
        const int iy = static_cast<int>(fy);
        const int ix = static_cast<int>(fx);
        int ur[2] = {-1, -1}, nr_u = 0;
        int uc[2] = {-1, -1}, nc_u = 0;
        float cw[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        for (int b = 0; b < 2; ++b) {
            const int vy = clamp_val(iy + b, 0, h_max);
            const float wyb = 1.0f - std::fabs((wy - fy) - static_cast<float>(b));
            int ri = -1;
            for (int k = 0; k < nr_u; ++k) if (ur[k] == vy) { ri = k; break; }
            if (ri < 0) { ri = nr_u++; ur[ri] = vy; }
            for (int a = 0; a < 2; ++a) {
                const int vx = clamp_val(ix + a, 0, w_max);
                const float wxa = 1.0f - std::fabs((wx - fx) - static_cast<float>(a));
                int ci = -1;
                for (int k = 0; k < nc_u; ++k) if (uc[k] == vx) { ci = k; break; }
                if (ci < 0) { ci = nc_u++; uc[ci] = vx; }
                cw[ri][ci] += wyb * wxa;
            }
        }
        double sum_sq = 0.0, sum_row_sq = 0.0;
        for (int ri = 0; ri < nr_u; ++ri) {
            const int vy = ur[ri];
            const int rh_m = ((vy % 3) + 3) % 3;
            for (int j = 0; j < 2; ++j) {
                const int ty_mod = (((2 * vy + j) % 6) + 6) % 6;
                double row_acc = 0.0;
                for (int ci = 0; ci < nc_u; ++ci) {
                    const float w_cell = cw[ri][ci];
                    if (w_cell == 0.0f) continue;
                    const int vx = uc[ci];
                    const int cnt = ng[rh_m][((vx % 3) + 3) % 3];
                    if (cnt <= 0) {
                        if (j == 0) sum_sq += 0.25 * static_cast<double>(w_cell) * static_cast<double>(w_cell);
                        continue;
                    }
                    const double q_site = static_cast<double>(w_cell) / static_cast<double>(cnt);
                    for (int k = 0; k < 2; ++k) {
                        const int tx_mod = (((2 * vx + k) % 6) + 6) % 6;
                        if (cfa[ty_mod][tx_mod] == 1u) {
                            sum_sq += q_site * q_site;
                            row_acc += q_site;
                        }
                    }
                }
                sum_row_sq += row_acc * row_acc;
            }
        }
        const double r_d = static_cast<double>(rho_row);
        return static_cast<float>((1.0 - r_d) * sum_sq + r_d * sum_row_sq);
    }

    inline float diff_var_factor(int Hh, int Wh, int rh, int ch, float dy_h, float dx_h, float rho_row = 0.0f) const noexcept {
        if (std::fabs(rho_row) <= 1e-12f) {
            return std::max(1e-6f, kappa_ref(rh, ch) + kappa_bilerp_clamped(Hh, Wh, static_cast<float>(rh) + dy_h, static_cast<float>(ch) + dx_h));
        }
        return std::max(1e-6f,
            cell_shifted_var(Hh, Wh, static_cast<float>(rh), static_cast<float>(ch), rho_row) +
            cell_shifted_var(Hh, Wh, static_cast<float>(rh) + dy_h, static_cast<float>(ch) + dx_h, rho_row));
    }
};

// 8-tap half-integer symmetric truncated Lanczos-4 windowed sinc kernel for zero-phase 2x -> 1x downsampling.
// Taps j = -3..4 correspond to offsets {-3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5} around 2*x_1 + 0.5.
inline std::array<double, 8> half_phase_lanczos8_taps() noexcept {
    constexpr double kPi = 3.1415926535897932384626433832795;
    auto sinc_pi = [&](double t) noexcept -> double {
        return (std::abs(t) < 1e-15) ? 1.0 : (std::sin(kPi * t) / (kPi * t));
    };
    std::array<double, 8> h{};
    double s = 0.0;
    for (int k = 0; k < 8; ++k) {
        const double off = static_cast<double>(k - 3) - 0.5;
        h[static_cast<size_t>(k)] = sinc_pi(0.5 * off) * sinc_pi(0.125 * off);
        s += h[static_cast<size_t>(k)];
    }
    for (double& v : h) v /= s;
    return h;
}

inline std::array<double, 7> zero_phase_lanczos7_taps() noexcept {
    constexpr double kPi = 3.1415926535897932384626433832795;
    auto sinc_pi = [&](double t) noexcept -> double {
        return (std::abs(t) < 1e-15) ? 1.0 : (std::sin(kPi * t) / (kPi * t));
    };
    std::array<double, 7> h{};
    double s = 0.0;
    for (int k = 0; k < 7; ++k) {
        const double off = static_cast<double>(k - 3);
        h[static_cast<size_t>(k)] = sinc_pi(0.5 * off) * sinc_pi(0.125 * off);
        s += h[static_cast<size_t>(k)];
    }
    for (double& v : h) v /= s;
    return h;
}

// Returns up to 8 distinct 2x indices in [0, 2*N1 - 1] and weights summing to 1.0
// with exact first moment sum_k w[k] * idx[k] == (recentered ? 2*c + 0.5 : 2*c) (interior AND boundaries).
inline int lanczos8_1d_weights(int c, int N1, int idx_out[8], double w_out[8], bool recentered = true) noexcept {
    const int N2 = std::max(1, 2 * N1);
    if (N2 == 1) {
        idx_out[0] = 0;
        w_out[0] = 1.0;
        return 1;
    }
    if (recentered) {
        if (2 * c - 3 >= 0 && 2 * c + 4 < N2) {
            const auto h = half_phase_lanczos8_taps();
            for (int k = 0; k < 8; ++k) {
                idx_out[k] = 2 * c + (k - 3);
                w_out[k] = h[static_cast<size_t>(k)];
            }
            return 8;
        }
    } else {
        if (2 * c - 3 >= 0 && 2 * c + 3 < N2) {
            const auto h = zero_phase_lanczos7_taps();
            for (int k = 0; k < 7; ++k) {
                idx_out[k] = 2 * c + (k - 3);
                w_out[k] = h[static_cast<size_t>(k)];
            }
            return 7;
        }
    }
    const int m = std::min(recentered ? 8 : 7, N2);
    const int s0 = clamp_val(2 * c - 3, 0, std::max(0, N2 - m));
    const double t_star = recentered ? (2.0 * static_cast<double>(c) + 0.5) : (2.0 * static_cast<double>(c));
    constexpr double kPi = 3.1415926535897932384626433832795;
    auto sinc_pi = [&](double t) noexcept -> double {
        return (std::abs(t) < 1e-15) ? 1.0 : (std::sin(kPi * t) / (kPi * t));
    };
    double p[8]{}, d[8]{};
    double S0 = 0.0, S1 = 0.0, S2 = 0.0;
    for (int k = 0; k < m; ++k) {
        const int xk = s0 + k;
        idx_out[k] = xk;
        const double dk = static_cast<double>(xk) - t_star;
        d[k] = dk;
        const double pk = std::max(1e-3, sinc_pi(0.5 * dk) * sinc_pi(0.125 * dk) + 0.25);
        p[k] = pk;
        S0 += pk;
        S1 += pk * dk;
        S2 += pk * dk * dk;
    }
    const double det = S0 * S2 - S1 * S1;
    if (det <= 1e-24) {
        for (int k = 0; k < m; ++k) w_out[k] = p[k] / std::max(1e-24, S0);
        return m;
    }
    const double a = S2 / det;
    const double b = -S1 / det;
    for (int k = 0; k < m; ++k) {
        w_out[k] = p[k] * (a + b * d[k]);
    }
    return m;
}

inline void downsample_2x_to_1x_lanczos8(
    const float* rgb_2x, int H1, int W1, float* rgb_1x, bool recentered = true
) {
    if (!rgb_2x || !rgb_1x || H1 <= 0 || W1 <= 0) return;
    const int H2 = 2 * H1;
    const int W2 = 2 * W1;
    struct TapRow { int m = 0; int idx[8]{}; float w[8]{}; };
    std::vector<TapRow> xtaps(static_cast<size_t>(W1)), ytaps(static_cast<size_t>(H1));
    for (int c = 0; c < W1; ++c) {
        double wd[8]{};
        xtaps[static_cast<size_t>(c)].m = lanczos8_1d_weights(c, W1, xtaps[static_cast<size_t>(c)].idx, wd, recentered);
        for (int k = 0; k < xtaps[static_cast<size_t>(c)].m; ++k) {
            xtaps[static_cast<size_t>(c)].w[k] = static_cast<float>(wd[k]);
        }
    }
    for (int r = 0; r < H1; ++r) {
        double wd[8]{};
        ytaps[static_cast<size_t>(r)].m = lanczos8_1d_weights(r, H1, ytaps[static_cast<size_t>(r)].idx, wd, recentered);
        for (int k = 0; k < ytaps[static_cast<size_t>(r)].m; ++k) {
            ytaps[static_cast<size_t>(r)].w[k] = static_cast<float>(wd[k]);
        }
    }
    std::vector<float> tmp_h(static_cast<size_t>(H2) * static_cast<size_t>(W1) * 3u, 0.0f);
    for (int y = 0; y < H2; ++y) {
        const float* srow = rgb_2x + static_cast<size_t>(y) * static_cast<size_t>(W2) * 3u;
        float* drow = tmp_h.data() + static_cast<size_t>(y) * static_cast<size_t>(W1) * 3u;
        for (int c = 0; c < W1; ++c) {
            const auto& tx = xtaps[static_cast<size_t>(c)];
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int k = 0; k < tx.m; ++k) {
                const float* p = srow + static_cast<size_t>(tx.idx[k]) * 3u;
                const double wk = static_cast<double>(tx.w[k]);
                a0 += wk * static_cast<double>(p[0]);
                a1 += wk * static_cast<double>(p[1]);
                a2 += wk * static_cast<double>(p[2]);
            }
            drow[c * 3 + 0] = static_cast<float>(a0);
            drow[c * 3 + 1] = static_cast<float>(a1);
            drow[c * 3 + 2] = static_cast<float>(a2);
        }
    }
    for (int r = 0; r < H1; ++r) {
        const auto& ty = ytaps[static_cast<size_t>(r)];
        float* dst = rgb_1x + static_cast<size_t>(r) * static_cast<size_t>(W1) * 3u;
        for (int c = 0; c < W1; ++c) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int k = 0; k < ty.m; ++k) {
                const float* p = tmp_h.data() + (static_cast<size_t>(ty.idx[k]) * static_cast<size_t>(W1) + static_cast<size_t>(c)) * 3u;
                const double wk = static_cast<double>(ty.w[k]);
                a0 += wk * static_cast<double>(p[0]);
                a1 += wk * static_cast<double>(p[1]);
                a2 += wk * static_cast<double>(p[2]);
            }
            dst[c * 3 + 0] = static_cast<float>(a0);
            dst[c * 3 + 1] = static_cast<float>(a1);
            dst[c * 3 + 2] = static_cast<float>(a2);
        }
    }
}

} // namespace heraw_geom

namespace heraw_stage5b {

// Exact 64-byte Push Constant ABI (Rev.3.3 §1.2C):
struct alignas(16) PC_V3OddHuberV2 {
    int32_t H = 0;
    int32_t W = 0;
    int32_t Hh = 0;
    int32_t Wh = 0;
    int32_t lv = 0;
    int32_t apply_zero_shrink = 1;
    int32_t parity_mode = 0;
    int32_t flags = 0;
    float rank_rel = 1.0e-6f;
    float hub1 = 1.96f;
    float hub2 = 2.448f;
    float shrink_tau_z = 1.25f;
    float lum_barrier_inv2s2 = 1.0f;
    float reserved0 = 0.0f;
    float reserved1 = 0.0f;
    float reserved2 = 0.0f;
};
static_assert(sizeof(PC_V3OddHuberV2) == 64, "PC_V3OddHuberV2 ABI size must be exactly 64 bytes");

// Exact 5-tap [1,4,6,4,1]/16 interior 2D separable white-noise lowpass variance ratios ||K_l||_2^4:
inline constexpr std::array<double, 6> kLowpassVarRatio5Tap = {
    1.0,
    0.07476806640625,
    0.015245858585694805,
    0.003643266643451751,
    0.000900883420737906,
    0.000224608535068186,
};

// Layout of binding 4 float4 covariance LUT buffer (27 float4 = 108 floats):
//   floats [0..3]  : {wb_r2_eta, wb_b2_eta, var_g_rel (1.0), var_gm_rel (0.20)}
//   floats [4..7]  : {cov_g_gm_rel (0.11180340), origin_y_lv, origin_x_lv, 0.0}
//   floats [8..107]: 4 phases (py*2+px) x 25 offsets ((dy+2)*5 + (dx+2)) exact inner products <B_{lv,i}, B_{lv,j}>
inline constexpr size_t kV3CovLutFloats = 108;

inline void build_v3_pyramid_band_gram_table(int max_levels, std::vector<std::array<float, 100>>& out_bands) {
    out_bands.assign(static_cast<size_t>(max_levels + 1), std::array<float, 100>{});
    const int n_grid = 256; // >= 2^(max_levels + 3), exact interior filter support
    std::vector<int> dims(static_cast<size_t>(max_levels + 2));
    for (int k = 0; k <= max_levels + 1; ++k) dims[static_cast<size_t>(k)] = std::max(4, n_grid >> k);

    constexpr double kw[5] = {1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0};
    auto adj_down2 = [&](const std::vector<double>& dst, int hd, int wd, int h, int w) {
        std::vector<double> tmp(static_cast<size_t>(h) * wd, 0.0);
        for (int yd = 0; yd < hd; ++yd) {
            const int yc = 2 * yd;
            for (int k = -2; k <= 2; ++k) {
                const int yr = heraw_geom::clamp_val(yc + k, 0, h - 1);
                for (int xd = 0; xd < wd; ++xd) {
                    tmp[static_cast<size_t>(yr) * wd + xd] += kw[k + 2] * dst[static_cast<size_t>(yd) * wd + xd];
                }
            }
        }
        std::vector<double> src(static_cast<size_t>(h) * w, 0.0);
        for (int xd = 0; xd < wd; ++xd) {
            const int xc = 2 * xd;
            for (int k = -2; k <= 2; ++k) {
                const int xr = heraw_geom::clamp_val(xc + k, 0, w - 1);
                for (int y = 0; y < h; ++y) {
                    src[static_cast<size_t>(y) * w + xr] += kw[k + 2] * tmp[static_cast<size_t>(y) * wd + xd];
                }
            }
        }
        return src;
    };

    auto adj_up2 = [&](const std::vector<double>& dst, int hd, int wd, int hs, int ws) {
        std::vector<double> a(static_cast<size_t>(hs) * ws, 0.0);
        for (int y = 0; y < hd; ++y) {
            const double ys = 0.5 * static_cast<double>(y);
            const int r0 = static_cast<int>(ys);
            const int r1 = std::min(hs - 1, r0 + 1);
            const double fy = ys - static_cast<double>(r0);
            for (int x = 0; x < wd; ++x) {
                const double v = dst[static_cast<size_t>(y) * wd + x];
                if (v == 0.0) continue;
                const double xs = 0.5 * static_cast<double>(x);
                const int c0 = static_cast<int>(xs);
                const int c1 = std::min(ws - 1, c0 + 1);
                const double fx = xs - static_cast<double>(c0);
                a[static_cast<size_t>(r0) * ws + c0] += (1.0 - fy) * (1.0 - fx) * v;
                a[static_cast<size_t>(r0) * ws + c1] += (1.0 - fy) * fx * v;
                a[static_cast<size_t>(r1) * ws + c0] += fy * (1.0 - fx) * v;
                a[static_cast<size_t>(r1) * ws + c1] += fy * fx * v;
            }
        }
        return a;
    };

    auto impulse_filter = [&](int lv, bool is_base_lp, int y, int x) {
        const int d_lv = dims[static_cast<size_t>(lv)];
        std::vector<double> cur(static_cast<size_t>(d_lv) * d_lv, 0.0);
        cur[static_cast<size_t>(y) * d_lv + x] = 1.0;
        if (!is_base_lp) {
            const int d_nxt = dims[static_cast<size_t>(lv + 1)];
            auto u = adj_up2(cur, d_lv, d_lv, d_nxt, d_nxt);
            auto sub = adj_down2(u, d_nxt, d_nxt, d_lv, d_lv);
            for (size_t i = 0; i < cur.size(); ++i) cur[i] -= sub[i];
        }
        for (int k = lv - 1; k >= 0; --k) {
            cur = adj_down2(cur, dims[static_cast<size_t>(k + 1)], dims[static_cast<size_t>(k + 1)],
                            dims[static_cast<size_t>(k)], dims[static_cast<size_t>(k)]);
        }
        return cur;
    };

    for (int lv = 0; lv <= max_levels; ++lv) {
        const bool is_lp = (lv == max_levels);
        const int c = (dims[static_cast<size_t>(lv)] / 2) & ~1;
        std::vector<std::vector<double>> f_grid(6 * 6);
        for (int ry = -2; ry <= 3; ++ry) {
            for (int rx = -2; rx <= 3; ++rx) {
                f_grid[static_cast<size_t>((ry + 2) * 6 + (rx + 2))] = impulse_filter(lv, is_lp, c + ry, c + rx);
            }
        }
        auto& tab = out_bands[static_cast<size_t>(lv)];
        for (int py = 0; py < 2; ++py) {
            for (int px = 0; px < 2; ++px) {
                const auto& f0 = f_grid[static_cast<size_t>((py + 2) * 6 + (px + 2))];
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        const auto& f1 = f_grid[static_cast<size_t>((py + dy + 2) * 6 + (px + dx + 2))];
                        double dot = 0.0;
                        for (size_t i = 0; i < f0.size(); ++i) dot += f0[i] * f1[i];
                        tab[static_cast<size_t>((py * 2 + px) * 25 + (dy + 2) * 5 + (dx + 2))] = static_cast<float>(dot);
                    }
                }
            }
        }
    }
}

inline const std::vector<std::array<float, 100>>& cached_v3_band_gram_L3() {
    static const std::vector<std::array<float, 100>> kTab = []() {
        std::vector<std::array<float, 100>> t;
        build_v3_pyramid_band_gram_table(3, t);
        return t;
    }();
    return kTab;
}

inline void pack_v3_cov_lut_level(
    int lv, int max_levels, float wb_r, float wb_b,
    float eta_r_rel, float eta_b_rel,
    int origin_y_lv, int origin_x_lv,
    float out_lut[kV3CovLutFloats]
) {
    const auto& tabs = (max_levels == 3) ? cached_v3_band_gram_L3() : [&]() -> const std::vector<std::array<float, 100>>& {
        static thread_local std::vector<std::array<float, 100>> dyn_tab;
        static thread_local int dyn_L = -1;
        if (dyn_L != max_levels) {
            build_v3_pyramid_band_gram_table(max_levels, dyn_tab);
            dyn_L = max_levels;
        }
        return dyn_tab;
    }();
    out_lut[0] = wb_r * wb_r * eta_r_rel;
    out_lut[1] = wb_b * wb_b * eta_b_rel;
    out_lut[2] = 1.0f;                 // Var(G) relative unit
    out_lut[3] = 0.20f;                // Var(G_mean) for 3x3 [1,2,1]/4 smoothing (9/64..0.20)
    out_lut[4] = 0.1118033988749895f;  // Corr(G, G_mean)=0.25 * sqrt(1.0 * 0.20) = 0.11180340
    out_lut[5] = static_cast<float>(origin_y_lv & 1);
    out_lut[6] = static_cast<float>(origin_x_lv & 1);
    out_lut[7] = 0.0f;
    const auto& b = tabs[static_cast<size_t>(heraw_geom::clamp_val(lv, 0, max_levels))];
    for (size_t k = 0; k < 100; ++k) out_lut[8 + k] = b[k];
}

inline float round_f16_to_f32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    uint16_t h = 0;
    if (exp <= 0) {
        if (exp < -10) {
            h = static_cast<uint16_t>(sign);
        } else {
            mant |= 0x800000u;
            const int32_t shift = 14 - exp;
            const uint32_t half_bit = 1u << (shift - 1);
            const uint32_t odd_bit = (mant >> shift) & 1u;
            const uint32_t rem = mant & ((1u << shift) - 1u);
            const uint32_t hm = (mant >> shift) + ((rem > half_bit || (rem == half_bit && odd_bit)) ? 1u : 0u);
            h = static_cast<uint16_t>(sign | hm);
        }
    } else if (exp >= 31) {
        h = static_cast<uint16_t>(sign | 0x7BFFu);
    } else {
        const uint32_t odd_bit = (mant >> 13) & 1u;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t hm = (mant >> 13) + ((rem > 0x1000u || (rem == 0x1000u && odd_bit)) ? 1u : 0u);
        uint32_t he = static_cast<uint32_t>(exp);
        if (hm >= 0x400u) { hm = 0; ++he; }
        h = (he >= 31u) ? static_cast<uint16_t>(sign | 0x7BFFu)
                        : static_cast<uint16_t>(sign | (he << 10) | hm);
    }
    const uint32_t s32 = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e16 = (h >> 10) & 0x1Fu;
    const uint32_t m16 = h & 0x03FFu;
    uint32_t o32 = 0;
    if (e16 == 0) {
        if (m16 != 0) {
            uint32_t m = m16;
            int32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            o32 = s32 | (static_cast<uint32_t>(e) << 23) | (m << 13);
        } else {
            o32 = s32;
        }
    } else {
        o32 = s32 | ((e16 + 112u) << 23) | (m16 << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &o32, sizeof(out));
    return out;
}

template <typename Real>
struct V3OddHuberDiag {
    Real q_var = Real(0);
    Real d_diff_r = Real(0);
    Real d_diff_b = Real(0);
    Real spost_rr = Real(0);
    Real spost_rb = Real(0);
    Real spost_bb = Real(0);
    Real q_amp = Real(0);
    int base_bypass = 0;
};

template <typename Real>
inline void psd2x2_sqrt(Real a, Real b, Real c, Real& r00, Real& r01, Real& r11) noexcept {
    const Real a_p = std::max(Real(0), a);
    const Real c_p = std::max(Real(0), c);
    const Real det = std::max(Real(0), a_p * c_p - b * b);
    const Real s = std::sqrt(det);
    const Real tr_s = a_p + c_p + Real(2) * s;
    if (tr_s <= Real(1e-30)) {
        r00 = r01 = r11 = Real(0);
        return;
    }
    const Real inv_t = Real(1) / std::sqrt(tr_s);
    r00 = (a_p + s) * inv_t;
    r01 = b * inv_t;
    r11 = (c_p + s) * inv_t;
}

template <typename Real>
inline void psd2x2_eig_mahalanobis(
    Real s_rr, Real s_rb, Real s_bb, Real rank_rel,
    Real vx, Real vy,
    int& out_rank, Real& out_m2, Real& proj_x, Real& proj_y
) noexcept {
    const Real a = std::max(Real(0), s_rr);
    const Real c = std::max(Real(0), s_bb);
    const Real tr = a + c;
    if (tr <= Real(1e-30)) {
        out_rank = 0;
        out_m2 = Real(0);
        proj_x = proj_y = Real(0);
        return;
    }
    const Real diff = a - c;
    const Real disc = std::sqrt(diff * diff + Real(4) * s_rb * s_rb);
    const Real lam1 = Real(0.5) * (tr + disc);
    if (lam1 <= Real(1e-30)) {
        out_rank = 0;
        out_m2 = Real(0);
        proj_x = proj_y = Real(0);
        return;
    }
    const Real lam2 = std::max(Real(0), Real(0.5) * (tr - disc));
    Real u1x = Real(1), u1y = Real(0);
    if (std::abs(s_rb) > Real(1e-12) * lam1) {
        Real rx, ry;
        if (a >= c) {
            rx = Real(0.5) * (diff + disc);
            ry = s_rb;
        } else {
            rx = s_rb;
            ry = Real(0.5) * (-diff + disc);
        }
        const Real inv_n = Real(1) / std::sqrt(rx * rx + ry * ry);
        u1x = rx * inv_n;
        u1y = ry * inv_n;
    } else if (c > a) {
        u1x = Real(0);
        u1y = Real(1);
    }
    const Real u2x = -u1y;
    const Real u2y = u1x;
    const Real p1 = u1x * vx + u1y * vy;
    const Real p2 = u2x * vx + u2y * vy;
    out_rank = 1;
    out_m2 = (p1 * p1) / lam1;
    proj_x = p1 * u1x;
    proj_y = p1 * u1y;
    if (lam2 > rank_rel * lam1) {
        out_rank = 2;
        out_m2 += (p2 * p2) / lam2;
        proj_x += p2 * u2x;
        proj_y += p2 * u2y;
    }
}

// Single-pixel reference operator implementing Rev.3.3 §1.2C verbatim:
template <typename Real>
inline void eval_v3_odd_huber_v2_pixel(
    int y, int x,
    const float* in_dRB_interleaved, // [H * W * 2]
    const float* in_G,               // [H * W]
    const float* guide_half_f4,      // [Hh * Wh * 4]: {g_mean, beta_r, beta_b, var_scale}
    const float* cov_lut,            // [108]
    const PC_V3OddHuberV2& pc,
    Real& out_dr, Real& out_db,
    V3OddHuberDiag<Real>* diag = nullptr
) noexcept {
    const int H = pc.H, W = pc.W;
    const size_t ci = (static_cast<size_t>(y) * W + x);
    const Real s0_r = static_cast<Real>(in_dRB_interleaved[ci * 2 + 0]);
    const Real s0_b = static_cast<Real>(in_dRB_interleaved[ci * 2 + 1]);
    if (H < 2 || W < 2) {
        out_dr = s0_r;
        out_db = s0_b;
        if (diag) {
            diag->d_diff_r = s0_r;
            diag->d_diff_b = s0_b;
            diag->base_bypass = 1;
        }
        return;
    }

    const int lut_off = ((pc.flags & 1) != 0) ? (pc.lv * 108) : 0;
    const Real wb_r2 = static_cast<Real>(cov_lut[lut_off + 0]);
    const Real wb_b2 = static_cast<Real>(cov_lut[lut_off + 1]);
    const Real var_g = static_cast<Real>(cov_lut[lut_off + 2]);
    const Real var_gm = static_cast<Real>(cov_lut[lut_off + 3]);
    const Real cov_ggm = static_cast<Real>(cov_lut[lut_off + 4]);
    const int oy_par = static_cast<int>(cov_lut[lut_off + 5]);
    const int ox_par = static_cast<int>(cov_lut[lut_off + 6]);
    const Real step_h = Real(0.5) * static_cast<Real>(1 << pc.lv);

    auto sample_sigma_sqrt = [&](int py, int px, Real& l00, Real& l01, Real& l11) noexcept {
        const Real yh = heraw_geom::clamp_val((static_cast<Real>(py) + Real(0.5)) * step_h - Real(0.5),
                                              Real(0), static_cast<Real>(std::max(0, pc.Hh - 1)));
        const Real xh = heraw_geom::clamp_val((static_cast<Real>(px) + Real(0.5)) * step_h - Real(0.5),
                                              Real(0), static_cast<Real>(std::max(0, pc.Wh - 1)));
        const int r0 = std::min(static_cast<int>(std::floor(yh)), std::max(0, pc.Hh - 2));
        const int c0 = std::min(static_cast<int>(std::floor(xh)), std::max(0, pc.Wh - 2));
        const int r1 = std::min(std::max(0, pc.Hh - 1), r0 + 1);
        const int c1 = std::min(std::max(0, pc.Wh - 1), c0 + 1);
        const Real fy = yh - static_cast<Real>(r0);
        const Real fx = xh - static_cast<Real>(c0);
        const float* p00 = guide_half_f4 + (static_cast<size_t>(r0) * pc.Wh + c0) * 4;
        const float* p01 = guide_half_f4 + (static_cast<size_t>(r0) * pc.Wh + c1) * 4;
        const float* p10 = guide_half_f4 + (static_cast<size_t>(r1) * pc.Wh + c0) * 4;
        const float* p11 = guide_half_f4 + (static_cast<size_t>(r1) * pc.Wh + c1) * 4;
        auto bilerp = [&](int ch) noexcept -> Real {
            return (Real(1) - fy) * ((Real(1) - fx) * static_cast<Real>(p00[ch]) + fx * static_cast<Real>(p01[ch])) +
                   fy * ((Real(1) - fx) * static_cast<Real>(p10[ch]) + fx * static_cast<Real>(p11[ch]));
        };
        const Real br = heraw_geom::clamp_val(bilerp(1), Real(0), Real(1));
        const Real bb = heraw_geom::clamp_val(bilerp(2), Real(0), Real(1));
        const Real vloc = std::max(Real(0), bilerp(3));
        const Real omr = Real(1) - br;
        const Real omb = Real(1) - bb;
        const Real c_rr_g = br * br * var_g + Real(2) * br * omr * cov_ggm + omr * omr * var_gm;
        const Real c_bb_g = bb * bb * var_g + Real(2) * bb * omb * cov_ggm + omb * omb * var_gm;
        const Real c_rb_g = br * bb * var_g + (br * omb + omr * bb) * cov_ggm + omr * omb * var_gm;
        const Real s_rr = vloc * (wb_r2 + c_rr_g);
        const Real s_rb = vloc * c_rb_g;
        const Real s_bb = vloc * (wb_b2 + c_bb_g);
        psd2x2_sqrt(s_rr, s_rb, s_bb, l00, l01, l11);
    };

    auto band_gamma = [&](int yi, int xi, int yj, int xj) noexcept -> Real {
        const int ph = (((yi + oy_par) & 1) << 1) | ((xi + ox_par) & 1);
        const int dy = heraw_geom::clamp_val(yj - yi, -2, 2);
        const int dx = heraw_geom::clamp_val(xj - xi, -2, 2);
        return static_cast<Real>(cov_lut[lut_off + 8 + ph * 25 + (dy + 2) * 5 + (dx + 2)]);
    };

    auto cov_pair = [&](Real li00, Real li01, Real li11,
                        Real lj00, Real lj01, Real lj11,
                        Real gam, Real& c00, Real& c01, Real& c10, Real& c11) noexcept {
        // C_ij = gam * L_i * L_j^T (L_i, L_j symmetric!)
        c00 = gam * (li00 * lj00 + li01 * lj01);
        c01 = gam * (li00 * lj01 + li01 * lj11);
        c10 = gam * (li01 * lj00 + li11 * lj01);
        c11 = gam * (li01 * lj01 + li11 * lj11);
    };

    // Coalesce duplicate clamped neighbor addresses into unique sites (index 0 = center (y, x)):
    constexpr Real kKwRaw[9] = {
        Real(0.075), Real(0.125), Real(0.075),
        Real(0.125), Real(0.200), Real(0.125),
        Real(0.075), Real(0.125), Real(0.075),
    };
    int uy[9], ux[9];
    Real ukw[9];
    int n_sites = 1;
    uy[0] = y;
    ux[0] = x;
    ukw[0] = Real(0.200);
    for (int dy = -1; dy <= 1; ++dy) {
        const int ny = heraw_geom::clamp_val(y + dy, 0, H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            const int nx = heraw_geom::clamp_val(x + dx, 0, W - 1);
            const Real kw = kKwRaw[(dy + 1) * 3 + (dx + 1)];
            int found = -1;
            for (int k = 0; k < n_sites; ++k) {
                if (uy[k] == ny && ux[k] == nx) { found = k; break; }
            }
            if (found >= 0) {
                ukw[found] += kw;
            } else {
                uy[n_sites] = ny;
                ux[n_sites] = nx;
                ukw[n_sites] = kw;
                ++n_sites;
            }
        }
    }

    Real sr[9], sb[9], sg[9], l00[9], l01[9], l11[9];
    for (int k = 0; k < n_sites; ++k) {
        const size_t idx = static_cast<size_t>(uy[k]) * W + ux[k];
        sr[k] = static_cast<Real>(in_dRB_interleaved[idx * 2 + 0]);
        sb[k] = static_cast<Real>(in_dRB_interleaved[idx * 2 + 1]);
        sg[k] = static_cast<Real>(in_G[idx]);
        sample_sigma_sqrt(uy[k], ux[k], l00[k], l01[k], l11[k]);
    }

    Real c00_rr, c00_rb, c00_br, c00_bb;
    cov_pair(l00[0], l01[0], l11[0], l00[0], l01[0], l11[0], band_gamma(uy[0], ux[0], uy[0], ux[0]),
             c00_rr, c00_rb, c00_br, c00_bb);
    int r0_rank = 0;
    Real dummy_m2 = Real(0), dummy_px = Real(0), dummy_py = Real(0);
    const Real rank_rel = static_cast<Real>(pc.rank_rel);
    psd2x2_eig_mahalanobis(c00_rr, Real(0.5) * (c00_rb + c00_br), c00_bb, rank_rel,
                           Real(0), Real(0), r0_rank, dummy_m2, dummy_px, dummy_py);
    if (r0_rank == 0) {
        out_dr = sr[0];
        out_db = sb[0];
        if (diag) {
            diag->d_diff_r = sr[0];
            diag->d_diff_b = sb[0];
            diag->base_bypass = 1;
        }
        return;
    }

    Real q_num = Real(0), q_den = Real(0);
    int r_nb[9] = {};
    Real m2_nb[9] = {};
    for (int k = 1; k < n_sites; ++k) {
        Real cjj_rr, cjj_rb, cjj_br, cjj_bb;
        cov_pair(l00[k], l01[k], l11[k], l00[k], l01[k], l11[k], band_gamma(uy[k], ux[k], uy[k], ux[k]),
                 cjj_rr, cjj_rb, cjj_br, cjj_bb);
        Real cj0_rr, cj0_rb, cj0_br, cj0_bb;
        cov_pair(l00[k], l01[k], l11[k], l00[0], l01[0], l11[0], band_gamma(uy[k], ux[k], uy[0], ux[0]),
                 cj0_rr, cj0_rb, cj0_br, cj0_bb);
        // Note: C_0j = C_j0^T!
        const Real sd_rr = cjj_rr + c00_rr - Real(2) * cj0_rr;
        const Real sd_rb = Real(0.5) * (cjj_rb + cjj_br + c00_rb + c00_br) - (cj0_rb + cj0_br);
        const Real sd_bb = cjj_bb + c00_bb - Real(2) * cj0_bb;
        int rk = 0;
        Real m2 = Real(0), px = Real(0), py = Real(0);
        psd2x2_eig_mahalanobis(sd_rr, sd_rb, sd_bb, rank_rel, sr[k] - sr[0], sb[k] - sb[0], rk, m2, px, py);
        r_nb[k] = rk;
        m2_nb[k] = m2;
        if (rk > 0) {
            q_num += ukw[k] * (m2 / static_cast<Real>(rk));
            q_den += ukw[k];
        }
    }
    const Real q_var = (q_den > Real(0)) ? (q_num / q_den) : Real(0);
    const Real nu = Real(1) / (Real(1) + q_var * q_var);
    const Real hub1 = static_cast<Real>(pc.hub1);
    const Real hub2 = static_cast<Real>(pc.hub2);
    const Real lum_inv2s2 = static_cast<Real>(pc.lum_barrier_inv2s2);

    Real w[9];
    w[0] = ukw[0];
    Real w_sum = w[0];
    for (int k = 1; k < n_sites; ++k) {
        const Real hcut = (r_nb[k] >= 2) ? hub2 : hub1;
        const Real hub = (m2_nb[k] > Real(0)) ? std::min(Real(1), hcut / std::sqrt(m2_nb[k])) : Real(1);
        const Real dg = sg[k] - sg[0];
        const Real w_lum = std::exp(-heraw_geom::clamp_val(dg * dg * lum_inv2s2, Real(0), Real(40)));
        w[k] = ukw[k] * nu * hub * w_lum;
        w_sum += w[k];
    }

    Real a_w[9];
    const Real inv_w = Real(1) / std::max(Real(1e-20), w_sum);
    Real d_diff_r = Real(0), d_diff_b = Real(0);
    for (int k = 0; k < n_sites; ++k) {
        a_w[k] = w[k] * inv_w;
        d_diff_r += a_w[k] * sr[k];
        d_diff_b += a_w[k] * sb[k];
    }

    Real sp_rr = Real(0), sp_rb = Real(0), sp_bb = Real(0);
    for (int i = 0; i < n_sites; ++i) {
        Real cii_rr, cii_rb, cii_br, cii_bb;
        cov_pair(l00[i], l01[i], l11[i], l00[i], l01[i], l11[i], band_gamma(uy[i], ux[i], uy[i], ux[i]),
                 cii_rr, cii_rb, cii_br, cii_bb);
        const Real wi2 = a_w[i] * a_w[i];
        sp_rr += wi2 * cii_rr;
        sp_rb += wi2 * Real(0.5) * (cii_rb + cii_br);
        sp_bb += wi2 * cii_bb;
        for (int j = i + 1; j < n_sites; ++j) {
            Real cij_rr, cij_rb, cij_br, cij_bb;
            cov_pair(l00[i], l01[i], l11[i], l00[j], l01[j], l11[j], band_gamma(uy[i], ux[i], uy[j], ux[j]),
                     cij_rr, cij_rb, cij_br, cij_bb);
            const Real wij = a_w[i] * a_w[j];
            sp_rr += Real(2) * wij * cij_rr;
            sp_rb += wij * (cij_rb + cij_br);
            sp_bb += Real(2) * wij * cij_bb;
        }
    }

    int sp_rank = 0;
    Real m2_post = Real(0), proj_r = Real(0), proj_b = Real(0);
    psd2x2_eig_mahalanobis(sp_rr, sp_rb, sp_bb, rank_rel, d_diff_r, d_diff_b, sp_rank, m2_post, proj_r, proj_b);

    if (pc.apply_zero_shrink == 0 || sp_rank == 0) {
        out_dr = d_diff_r;
        out_db = d_diff_b;
        if (diag) {
            diag->q_var = q_var;
            diag->d_diff_r = d_diff_r;
            diag->d_diff_b = d_diff_b;
            diag->spost_rr = sp_rr;
            diag->spost_rb = sp_rb;
            diag->spost_bb = sp_bb;
            diag->q_amp = std::sqrt(std::max(Real(0), m2_post));
            diag->base_bypass = 1;
        }
        return;
    }

    const Real q_amp = std::sqrt(std::max(Real(0), m2_post));
    const Real tau_z = static_cast<Real>(pc.shrink_tau_z);
    const Real gain = (q_amp > Real(0)) ? std::max(Real(0), Real(1) - tau_z / q_amp) : Real(0);
    out_dr = d_diff_r - (Real(1) - gain) * proj_r;
    out_db = d_diff_b - (Real(1) - gain) * proj_b;

    if (diag) {
        diag->q_var = q_var;
        diag->d_diff_r = d_diff_r;
        diag->d_diff_b = d_diff_b;
        diag->spost_rr = sp_rr;
        diag->spost_rb = sp_rb;
        diag->spost_bb = sp_bb;
        diag->q_amp = q_amp;
        diag->base_bypass = 0;
    }
}

} // namespace heraw_stage5b

namespace heraw_m5a {

inline constexpr int kM5aTileStatsStride = 144;
inline constexpr int kM5aSubBlocks = 64;
inline constexpr int kM5aSubAccStride = 9;
inline constexpr int kM5aSubAccPerTile = kM5aSubBlocks * kM5aSubAccStride;
inline constexpr int kM5aTotalU32PerTile = kM5aTileStatsStride + kM5aSubAccPerTile;
inline constexpr float kM5aGlsGateK = 3.10f;
inline constexpr float kM5aSharedVarRatio = 0.25f;
inline constexpr float kM5aFixedScale = 65536.0f;

inline void add_i64_u32(uint32_t* slot_lo_hi, int32_t dq) noexcept {
    if (dq == 0) return;
    const uint32_t ulo = static_cast<uint32_t>(dq);
    const uint32_t uhi = (dq < 0) ? 0xFFFFFFFFu : 0u;
    const uint32_t old_lo = slot_lo_hi[0];
    slot_lo_hi[0] = old_lo + ulo;
    const uint32_t carry = (old_lo > 0xFFFFFFFFu - ulo) ? 1u : 0u;
    slot_lo_hi[1] += uhi + carry;
}

inline void add_u64_u32(uint32_t* slot_lo_hi, uint32_t dq) noexcept {
    if (dq == 0u) return;
    const uint32_t old_lo = slot_lo_hi[0];
    slot_lo_hi[0] = old_lo + dq;
    if (old_lo > 0xFFFFFFFFu - dq) slot_lo_hi[1] += 1u;
}

inline void encode_i64_q16(double val, uint32_t& out_lo, uint32_t& out_hi) noexcept {
    const double lim = 9.0e13;
    const double clamped = std::max(-lim, std::min(lim, val));
    const int64_t q = static_cast<int64_t>(std::llround(clamped * 65536.0));
    const uint64_t u = static_cast<uint64_t>(q);
    out_lo = static_cast<uint32_t>(u & 0xFFFFFFFFull);
    out_hi = static_cast<uint32_t>(u >> 32);
}

inline void encode_u64_q16(double val, uint32_t& out_lo, uint32_t& out_hi) noexcept {
    const double lim = 1.8e14;
    const double clamped = std::max(0.0, std::min(lim, val));
    const uint64_t q = static_cast<uint64_t>(std::llround(clamped * 65536.0));
    out_lo = static_cast<uint32_t>(q & 0xFFFFFFFFull);
    out_hi = static_cast<uint32_t>(q >> 32);
}

inline float decode_i64_q16_f32(uint32_t lo, uint32_t hi) noexcept {
    const int32_t shi = static_cast<int32_t>(hi);
    if (shi == 0) {
        return float(lo >> 16) + float(lo & 0xFFFFu) * (1.0f / 65536.0f);
    }
    if (shi == -1 && (lo & 0x80000000u) != 0u) {
        const uint32_t mag = (~lo) + 1u;
        return -(float(mag >> 16) + float(mag & 0xFFFFu) * (1.0f / 65536.0f));
    }
    return float(shi) * 65536.0f + float(lo >> 16) + float(lo & 0xFFFFu) * (1.0f / 65536.0f);
}

inline float decode_u64_q16_f32(uint32_t lo, uint32_t hi) noexcept {
    if (hi == 0u) {
        return float(lo >> 16) + float(lo & 0xFFFFu) * (1.0f / 65536.0f);
    }
    return float(hi) * 65536.0f + float(lo >> 16) + float(lo & 0xFFFFu) * (1.0f / 65536.0f);
}

inline double decode_i64_q16_f64(uint32_t lo, uint32_t hi) noexcept {
    const uint64_t u = (uint64_t(hi) << 32) | uint64_t(lo);
    const int64_t s = static_cast<int64_t>(u);
    return double(s) * (1.0 / 65536.0);
}

inline double decode_u64_q16_f64(uint32_t lo, uint32_t hi) noexcept {
    const uint64_t u = (uint64_t(hi) << 32) | uint64_t(lo);
    return double(u) * (1.0 / 65536.0);
}

template <typename Real>
inline void eval_woodbury_rank1_inner(
    Real s_vv, Real s_vr, Real s_uv, Real s_ur, Real s_uu, Real t_shared,
    Real& out_a, Real& out_b
) noexcept {
    if (s_uu <= Real(0)) {
        out_a = Real(0);
        out_b = Real(0);
        return;
    }
    const Real t_pos = std::max(Real(0), t_shared);
    const Real coeff = t_pos / (Real(1) + t_pos * s_uu);
    out_a = std::max(Real(0), s_vv - coeff * s_uv * s_uv);
    out_b = s_vr - coeff * s_uv * s_ur;
}

template <typename Real>
inline Real eval_gls_gate_alpha(Real b, Real a, Real k_gate = Real(3.10)) noexcept {
    if (!(a > Real(1e-12))) return Real(0);
    const Real se_b = std::sqrt(std::max(Real(0), a));
    const Real num = b - k_gate * se_b;
    if (!(num > Real(0))) return Real(0);
    return heraw_geom::clamp_val(num / a, Real(0), Real(1));
}

struct SharedErrorGlsResult {
    double a = 0.0;
    double b = 0.0;
    double se_b = 0.0;
    double z_stat = 0.0;
    double alpha = 0.0;
    uint32_t count = 0;
};

inline SharedErrorGlsResult eval_shared_error_gls_reference(
    const double* v,
    const double* r,
    const double* inv_d,
    const double* u_whitened,
    std::size_t n,
    double t_shared = 0.25,
    double k_gate = 3.10
) noexcept {
    SharedErrorGlsResult res{};
    if (!v || !r || !inv_d || n == 0) return res;
    double s_vv = 0.0, s_vr = 0.0, s_uv = 0.0, s_ur = 0.0, s_uu = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double wi = std::max(0.0, inv_d[i]);
        if (wi <= 0.0) continue;
        const double sw = std::sqrt(wi);
        const double tv = sw * v[i];
        const double tr = sw * r[i];
        const double tu = u_whitened ? u_whitened[i] : 1.0;
        s_vv += tv * tv;
        s_vr += tv * tr;
        s_uv += tu * tv;
        s_ur += tu * tr;
        s_uu += tu * tu;
        ++res.count;
    }
    eval_woodbury_rank1_inner<double>(s_vv, s_vr, s_uv, s_ur, s_uu, t_shared, res.a, res.b);
    res.se_b = std::sqrt(std::max(0.0, res.a));
    res.z_stat = (res.se_b > 0.0) ? (res.b / res.se_b) : 0.0;
    res.alpha = eval_gls_gate_alpha<double>(res.b, res.a, k_gate);
    return res;
}

} // namespace heraw_m5a

namespace heraw_m5b {

inline constexpr int kRayLen = 33;
inline constexpr int kPouFftN = 64;
inline constexpr int kPouStep = 32;
inline constexpr float kWienerMaxGain = 4.0f;

inline float eval_remaining_pix_aperture(float h_pix, float alpha_m5a) noexcept {
    const float a = heraw_geom::clamp_val(alpha_m5a, 0.0f, 1.0f);
    return (1.0f - a) * h_pix + a;
}

inline void eval_empirical_rem_transfer(
    float h_emp_re, float h_emp_im, float h_pix_raw, float alpha_m5a,
    float& out_re, float& out_im, float g_a_override = -1.0f
) noexcept {
    const float a = heraw_geom::clamp_val(alpha_m5a, 0.0f, 1.0f);
    const float g_a = (g_a_override >= 0.0f)
        ? std::min(kWienerMaxGain, g_a_override)
        : std::min(kWienerMaxGain, 1.0f / std::max(0.25f, h_pix_raw));
    const float mult = (1.0f - a) + a * g_a;
    out_re = h_emp_re * mult;
    out_im = h_emp_im * mult;
}

inline void eval_bounded_dc_wiener(
    float a_ch, float r_dsk, float h_re, float h_im,
    float lam0, float lam2, float biharm, float t_sh,
    float& out_wr, float& out_wi, float g_max = kWienerMaxGain
) noexcept {
    const float h2 = h_re * h_re + h_im * h_im;
    const float l0 = std::max(0.0f, lam0);
    const float l2 = std::max(0.0f, lam2);
    const float h2_comp = std::max(0.0f, 1.0f - h2);
    const float denom = std::max(h2 + l0 * h2_comp + l2 * std::max(0.0f, biharm), 1.0e-6f);
    const float w_raw_re = (h_re * t_sh + l0 * h2_comp) / denom;
    const float w_raw_im = (-h_im * t_sh) / denom;
    float dw_re = a_ch * (w_raw_re - 1.0f);
    float dw_im = a_ch * w_raw_im;
    const float dw_mag = std::sqrt(dw_re * dw_re + dw_im * dw_im);
    if (dw_mag > r_dsk && dw_mag > 1e-12f) {
        const float sc = r_dsk / dw_mag;
        dw_re *= sc;
        dw_im *= sc;
    }
    float wr = 1.0f + dw_re;
    float wi = dw_im;
    const float w_mag = std::sqrt(wr * wr + wi * wi);
    if (w_mag > g_max && w_mag > 1e-12f) {
        const float sc = g_max / w_mag;
        wr *= sc;
        wi *= sc;
    }
    out_wr = wr;
    out_wi = wi;
}

inline float pou_hann64(int idx) noexcept {
    if (idx < 0 || idx >= 64) return 0.0f;
    const float s = std::sin(3.14159265358979323846f * (float(idx) + 0.5f) * (1.0f / 64.0f));
    return s * s;
}

inline void isotonic_pava_f64(const double* v, int n, double* out) noexcept {
    int b_start[kRayLen]{};
    int b_len[kRayLen]{};
    double b_sum[kRayLen]{};
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        b_start[nb] = i;
        b_len[nb] = 1;
        b_sum[nb] = v[i];
        ++nb;
        while (nb >= 2 && b_sum[nb - 2] * double(b_len[nb - 1]) >= b_sum[nb - 1] * double(b_len[nb - 2])) {
            b_sum[nb - 2] += b_sum[nb - 1];
            b_len[nb - 2] += b_len[nb - 1];
            --nb;
        }
    }
    for (int b = 0; b < nb; ++b) {
        const double val = b_sum[b] / double(b_len[b]);
        for (int i = b_start[b]; i < b_start[b] + b_len[b]; ++i) out[i] = val;
    }
}

inline void isotonic_pava_f32(const float* v, int n, float* out) noexcept {
    int b_start[kRayLen]{};
    int b_len[kRayLen]{};
    float b_sum[kRayLen]{};
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        b_start[nb] = i;
        b_len[nb] = 1;
        b_sum[nb] = v[i];
        ++nb;
        while (nb >= 2 && b_sum[nb - 2] * float(b_len[nb - 1]) >= b_sum[nb - 1] * float(b_len[nb - 2])) {
            b_sum[nb - 2] += b_sum[nb - 1];
            b_len[nb - 2] += b_len[nb - 1];
            --nb;
        }
    }
    for (int b = 0; b < nb; ++b) {
        const float val = b_sum[b] / float(b_len[b]);
        for (int i = b_start[b]; i < b_start[b] + b_len[b]; ++i) out[i] = val;
    }
}

struct Rev33EdgeOptics {
    double H[kRayLen][kRayLen]{};
    double HTH[kRayLen][kRayLen]{};
    double DTD[kRayLen][kRayLen]{};
    double B_DCT4[kRayLen][4]{};
    double trace_hth = 0.0;
    double frob2_hth = 0.0;

    static Rev33EdgeOptics make_mixture(double s1 = 1.4, double s2 = 3.0, double w1 = 0.85) noexcept {
        Rev33EdgeOptics o{};
        double g1[17]{}, g2[17]{};
        double sum1 = 0.0, sum2 = 0.0;
        for (int i = 0; i < 17; ++i) {
            const double t = double(i - 8);
            g1[i] = (s1 > 1e-6) ? std::exp(-0.5 * (t / s1) * (t / s1)) : ((i == 8) ? 1.0 : 0.0);
            g2[i] = (s2 > 1e-6) ? std::exp(-0.5 * (t / s2) * (t / s2)) : ((i == 8) ? 1.0 : 0.0);
            sum1 += g1[i];
            sum2 += g2[i];
        }
        double kern[17]{};
        for (int i = 0; i < 17; ++i) {
            kern[i] = w1 * (g1[i] / sum1) + (1.0 - w1) * (g2[i] / sum2);
        }
        for (int i = 0; i < kRayLen; ++i) {
            for (int k = 0; k < 17; ++k) {
                const int j = heraw_geom::clamp_val(i + (k - 8), 0, kRayLen - 1);
                o.H[i][j] += kern[k];
            }
        }
        for (int i = 0; i < kRayLen; ++i) {
            for (int j = 0; j < kRayLen; ++j) {
                double s = 0.0;
                for (int r = 0; r < kRayLen; ++r) s += o.H[r][i] * o.H[r][j];
                o.HTH[i][j] = s;
                o.frob2_hth += s * s;
            }
            o.trace_hth += o.HTH[i][i];
        }
        for (int r = 0; r < kRayLen - 2; ++r) {
            const int idx[3] = {r, r + 1, r + 2};
            const double c[3] = {1.0, -2.0, 1.0};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    o.DTD[idx[a]][idx[b]] += c[a] * c[b];
                }
            }
        }
        const double norm = std::sqrt(2.0 / double(kRayLen));
        constexpr double kPi = 3.1415926535897932384626433832795;
        for (int i = 0; i < kRayLen; ++i) {
            for (int m = 0; m < 4; ++m) {
                o.B_DCT4[i][m] = norm * std::cos(kPi * (double(i) + 0.5) * double(m + 1) / double(kRayLen));
            }
        }
        return o;
    }
};

template <int MaxN>
inline void solve_linear_dense_f64(int n, double A[MaxN][MaxN], const double* b, double* x) noexcept {
    double M[MaxN][MaxN + 1]{};
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) M[i][j] = A[i][j];
        M[i][n] = b[i];
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < n; ++r) {
            const double v = std::abs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != col) {
            for (int c = col; c <= n; ++c) std::swap(M[col][c], M[piv][c]);
        }
        const double diag = (std::abs(M[col][col]) > 1e-30) ? M[col][col] : 1e-30;
        for (int r = col + 1; r < n; ++r) {
            const double f = M[r][col] / diag;
            if (f == 0.0) continue;
            for (int c = col; c <= n; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double s = M[r][n];
        for (int c = r + 1; c < n; ++c) s -= M[r][c] * x[c];
        const double diag = (std::abs(M[r][r]) > 1e-30) ? M[r][r] : 1e-30;
        x[r] = s / diag;
    }
}

inline double max_eig_sym_33(const double K[kRayLen][kRayLen]) noexcept {
    double v[kRayLen]{};
    for (int i = 0; i < kRayLen; ++i) {
        v[i] = 1.0 + 0.7 * ((i & 1) ? -1.0 : 1.0) + 0.25 * std::cos(0.31 * double(i));
    }
    double eig = 1.0;
    for (int it = 0; it < 64; ++it) {
        double w[kRayLen]{};
        double n2 = 0.0, rq = 0.0;
        for (int i = 0; i < kRayLen; ++i) {
            double s = 0.0;
            for (int j = 0; j < kRayLen; ++j) s += K[i][j] * v[j];
            w[i] = s;
            rq += v[i] * s;
            n2 += s * s;
        }
        if (n2 <= 1e-60) return 1.0;
        eig = rq;
        const double inv_n = 1.0 / std::sqrt(n2);
        for (int i = 0; i < kRayLen; ++i) v[i] = w[i] * inv_n;
    }
    return std::max(1e-12, eig);
}

inline double interp_monotone_33(double target, const double xp[kRayLen]) noexcept {
    if (target <= xp[0]) return -16.0;
    if (target >= xp[kRayLen - 1]) return 16.0;
    int j = 0;
    while (j + 1 < kRayLen - 1 && xp[j + 1] <= target) ++j;
    const double denom = xp[j + 1] - xp[j];
    if (denom <= 1e-30) return double(j - 16);
    return double(j - 16) + ((target - xp[j]) / denom);
}

struct Rev33EdgeResult {
    std::array<double, kRayLen> seq01_oracle{};
    std::array<double, kRayLen> seq_blind{};
    std::array<double, kRayLen> pure_adapt{};
    std::array<double, kRayLen> cont_dct4{};
    std::array<double, kRayLen> cont_full{};
    double alpha = 0.0;
    double T = 0.0;
    double E0 = 0.0;
    double SD0 = 0.0;
    bool routed_line = false;
};

inline void proj_weighted_simplex_f64(const double* u, const double* col, int n, double mass, double* out) noexcept {
    if (mass <= 0.0) {
        for (int i = 0; i < n; ++i) out[i] = 0.0;
        return;
    }
    double mu_lo = 1e300, mu_hi = -1e300;
    for (int i = 0; i < n; ++i) {
        const double ci = std::max(1e-15, col[i]);
        mu_lo = std::min(mu_lo, (u[i] - mass / ci) / ci);
        mu_hi = std::max(mu_hi, u[i] / ci);
    }
    double mu = 0.5 * (mu_lo + mu_hi);
    for (int it = 0; it < 64; ++it) {
        double f = -mass, df = 0.0;
        for (int i = 0; i < n; ++i) {
            const double ci = std::max(1e-15, col[i]);
            const double vi = u[i] - mu * ci;
            if (vi > 0.0) {
                f += ci * vi;
                df -= ci * ci;
            }
        }
        if (std::fabs(f) <= 1e-15 * std::max(1.0, mass)) break;
        if (f > 0.0) mu_lo = mu;
        else mu_hi = mu;
        double nxt = (df < -1e-30) ? (mu - f / df) : (0.5 * (mu_lo + mu_hi));
        if (!(nxt > mu_lo && nxt < mu_hi)) nxt = 0.5 * (mu_lo + mu_hi);
        mu = nxt;
    }
    for (int i = 0; i < n; ++i) {
        const double ci = std::max(1e-15, col[i]);
        out[i] = std::max(0.0, u[i] - mu * ci);
    }
}

inline void proj_weighted_simplex_f32(const float* u, const float* col, int n, float mass, float* out) noexcept {
    if (mass <= 0.0f) {
        for (int i = 0; i < n; ++i) out[i] = 0.0f;
        return;
    }
    float mu_lo = 1e30f, mu_hi = -1e30f;
    for (int i = 0; i < n; ++i) {
        const float ci = std::max(1e-6f, col[i]);
        mu_lo = std::min(mu_lo, (u[i] - mass / ci) / ci);
        mu_hi = std::max(mu_hi, u[i] / ci);
    }
    float mu = 0.5f * (mu_lo + mu_hi);
    for (int it = 0; it < 28; ++it) {
        float f = -mass, df = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float ci = std::max(1e-6f, col[i]);
            const float vi = u[i] - mu * ci;
            if (vi > 0.0f) {
                f += ci * vi;
                df -= ci * ci;
            }
        }
        if (std::fabs(f) <= 1e-6f * std::max(1.0f, mass)) break;
        if (f > 0.0f) mu_lo = mu;
        else mu_hi = mu;
        float nxt = (df < -1e-12f) ? (mu - f / df) : (0.5f * (mu_lo + mu_hi));
        if (!(nxt > mu_lo && nxt < mu_hi)) nxt = 0.5f * (mu_lo + mu_hi);
        mu = nxt;
    }
    for (int i = 0; i < n; ++i) {
        const float ci = std::max(1e-6f, col[i]);
        out[i] = std::max(0.0f, u[i] - mu * ci);
    }
}

inline Rev33EdgeResult solve_rev33_edge(
    const double* y_in, double sig, const Rev33EdgeOptics& opt, bool compute_cont_full = true
) noexcept {
    Rev33EdgeResult res{};
    if (!y_in) return res;
    const double sig_p = std::max(0.0, sig);
    double y_min = y_in[0], y_max = y_in[0], max_abs_y = std::fabs(y_in[0]);
    for (int i = 1; i < kRayLen; ++i) {
        y_min = std::min(y_min, y_in[i]);
        y_max = std::max(y_max, y_in[i]);
        max_abs_y = std::max(max_abs_y, std::fabs(y_in[i]));
    }
    const double eps_y = 64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, max_abs_y);
    if (y_max - y_min <= eps_y && sig_p == 0.0) {
        for (int i = 0; i < kRayLen; ++i) {
            res.seq01_oracle[i] = res.seq_blind[i] = res.pure_adapt[i] = res.cont_dct4[i] = res.cont_full[i] = y_in[i];
        }
        return res;
    }

    // Observation-only single-polarity line/impulse branch with C1 Hermite transition collar
    auto median4 = [](double a, double b, double c, double d) noexcept -> double {
        double v[4] = {a, b, c, d};
        std::sort(v, v + 4);
        return 0.5 * (v[1] + v[2]);
    };
    double ends8[8] = {y_in[0], y_in[1], y_in[2], y_in[3], y_in[29], y_in[30], y_in[31], y_in[32]};
    std::sort(ends8, ends8 + 8);
    const double bg_med = 0.5 * (ends8[3] + ends8[4]);
    const double med_l4 = median4(y_in[0], y_in[1], y_in[2], y_in[3]);
    const double med_r4 = median4(y_in[29], y_in[30], y_in[31], y_in[32]);
    double z_pos_max = -1e300, z_neg_min = 1e300;
    for (int i = 0; i < kRayLen; ++i) {
        const double zi = y_in[i] - bg_med;
        z_pos_max = std::max(z_pos_max, zi);
        z_neg_min = std::min(z_neg_min, zi);
    }
    const double line_sign = (z_pos_max >= -z_neg_min) ? 1.0 : -1.0;
    double z_line[kRayLen]{};
    double peak_line = 0.0, neg_line = 0.0, mass_line = 0.0;
    for (int i = 0; i < kRayLen; ++i) {
        z_line[i] = line_sign * (y_in[i] - bg_med);
        peak_line = std::max(peak_line, z_line[i]);
        neg_line = std::max(neg_line, -z_line[i]);
        mass_line += z_line[i];
    }
    const double ep_diff_med = std::fabs(med_l4 - med_r4);
    const double lim_pk = std::max(6.0 * sig_p, eps_y);
    const double lim_neg = std::max({3.0 * sig_p, 0.10 * peak_line, eps_y});
    const double lim_ep = std::max({3.0 * sig_p, 0.04 * peak_line, eps_y});
    auto sstep_f64 = [](double a, double b, double x) noexcept -> double {
        if (b <= a) return (x >= b) ? 1.0 : 0.0;
        const double t = heraw_geom::clamp_val((x - a) / (b - a), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    };
    double w_line = 0.0;
    if (mass_line > eps_y && peak_line > 0.85 * lim_pk) {
        const double g_pk = sstep_f64(0.85 * lim_pk, 1.05 * lim_pk, peak_line);
        const double g_neg = 1.0 - sstep_f64(0.95 * lim_neg, 1.25 * lim_neg, neg_line);
        const double g_ep = 1.0 - sstep_f64(0.95 * lim_ep, 1.35 * lim_ep, ep_diff_med);
        w_line = g_pk * g_neg * g_ep;
    }

    double u_line_full[kRayLen]{};
    if (w_line > 0.0) {
        const double reg_l = std::min(0.05, (sig_p / std::max(1e-15, peak_line)) * (sig_p / std::max(1e-15, peak_line)));
        double gram_l[kRayLen][kRayLen]{}, col_h[kRayLen]{}, rhs_l[kRayLen]{}, init_l[kRayLen]{};
        double init_dot = 0.0;
        for (int j = 0; j < kRayLen; ++j) {
            double cj = 0.0, rj = 0.0;
            for (int r = 0; r < kRayLen; ++r) {
                cj += opt.H[r][j];
                rj += opt.H[r][j] * z_line[r];
            }
            col_h[j] = std::max(1e-12, cj);
            rhs_l[j] = rj;
            init_l[j] = std::max(0.0, z_line[j]);
            init_dot += col_h[j] * init_l[j];
            for (int k = 0; k < kRayLen; ++k) {
                gram_l[j][k] = opt.HTH[j][k] + reg_l * opt.DTD[j][k];
            }
        }
        if (init_dot > 1e-30) {
            const double sc_init = mass_line / init_dot;
            for (int j = 0; j < kRayLen; ++j) init_l[j] *= sc_init;
        } else {
            for (int j = 0; j < kRayLen; ++j) init_l[j] = mass_line / (double(kRayLen) * col_h[j]);
        }
        const double step_l = 0.98 / std::max(1e-12, max_eig_sym_33(gram_l));
        double s_cur[kRayLen], z_cur[kRayLen], nxt[kRayLen], g_step[kRayLen];
        for (int i = 0; i < kRayLen; ++i) s_cur[i] = z_cur[i] = init_l[i];
        double t_f = 1.0;
        for (int st = 0; st < 240; ++st) {
            for (int i = 0; i < kRayLen; ++i) {
                double gz = 0.0;
                for (int j = 0; j < kRayLen; ++j) gz += gram_l[i][j] * z_cur[j];
                g_step[i] = z_cur[i] - step_l * (gz - rhs_l[i]);
            }
            proj_weighted_simplex_f64(g_step, col_h, kRayLen, mass_line, nxt);
            double restart_dot = 0.0, diff_norm2 = 0.0;
            for (int i = 0; i < kRayLen; ++i) {
                const double ds = nxt[i] - s_cur[i];
                restart_dot += (z_cur[i] - nxt[i]) * ds;
                diff_norm2 += ds * ds;
            }
            if (restart_dot > 0.0) t_f = 1.0;
            const double nt = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_f * t_f));
            const double mom = (t_f - 1.0) / nt;
            for (int i = 0; i < kRayLen; ++i) {
                z_cur[i] = nxt[i] + mom * (nxt[i] - s_cur[i]);
                s_cur[i] = nxt[i];
            }
            t_f = nt;
            if (st >= 16 && diff_norm2 <= 1e-26 * std::max(1.0, mass_line * mass_line)) break;
        }
        for (int i = 0; i < kRayLen; ++i) u_line_full[i] = bg_med + line_sign * s_cur[i];
        if (w_line >= 1.0 - 1e-12) {
            for (int i = 0; i < kRayLen; ++i) {
                res.seq01_oracle[i] = res.seq_blind[i] = res.pure_adapt[i] = res.cont_dct4[i] = res.cont_full[i] = u_line_full[i];
            }
            res.alpha = 1.0;
            res.routed_line = true;
            return res;
        }
    }

    const double lo0 = 0.25 * (y_in[0] + y_in[1] + y_in[2] + y_in[3]);
    const double hi0 = 0.25 * (y_in[29] + y_in[30] + y_in[31] + y_in[32]);
    if (hi0 < lo0) {
        double neg_y[kRayLen];
        for (int i = 0; i < kRayLen; ++i) neg_y[i] = -y_in[i];
        Rev33EdgeResult neg_r = solve_rev33_edge(neg_y, sig_p, opt, compute_cont_full);
        for (int i = 0; i < kRayLen; ++i) {
            neg_r.seq01_oracle[i] = -neg_r.seq01_oracle[i];
            neg_r.seq_blind[i] = -neg_r.seq_blind[i];
            neg_r.pure_adapt[i] = -neg_r.pure_adapt[i];
            neg_r.cont_dct4[i] = -neg_r.cont_dct4[i];
            neg_r.cont_full[i] = -neg_r.cont_full[i];
        }
        return neg_r;
    }

    const double raw_span = std::max(0.0, hi0 - lo0);
    // Robust 9-sample flat-tail plateau estimate + Empirical-Bayes inward shrinkage under noise
    double lo = lo0, hi = hi0;
    double se_l_est = 0.0, se_h_est = 0.0;
    if (sig_p > 0.0 && raw_span > 0.0) {
        const double tail_scale = std::max(2.5 * sig_p, 0.015 * raw_span);
        double sw_l = 0.0, sy_l = 0.0, sw2_l = 0.0;
        double sw_h = 0.0, sy_h = 0.0, sw2_h = 0.0;
        for (int k = 0; k < 9; ++k) {
            const double dl = (y_in[k] - med_l4) / tail_scale;
            const double wl = (k < 4) ? 1.0 : std::exp(-0.5 * dl * dl);
            sw_l += wl; sy_l += wl * y_in[k]; sw2_l += wl * wl;
            const int kh = kRayLen - 1 - k;
            const double dh = (y_in[kh] - med_r4) / tail_scale;
            const double wh = (k < 4) ? 1.0 : std::exp(-0.5 * dh * dh);
            sw_h += wh; sy_h += wh * y_in[kh]; sw2_h += wh * wh;
        }
        const double lo_est = sy_l / std::max(1e-12, sw_l);
        const double hi_est = sy_h / std::max(1e-12, sw_h);
        se_l_est = sig_p * std::sqrt(sw2_l) / std::max(1e-12, sw_l);
        se_h_est = sig_p * std::sqrt(sw2_h) / std::max(1e-12, sw_h);
        const double est_span = std::max(0.0, hi_est - lo_est);
        const double shr_l = std::min(0.22 * est_span, std::max(0.0, 2.55 * se_l_est - 0.0018 * est_span));
        const double shr_h = std::min(0.22 * est_span, std::max(0.0, 2.55 * se_h_est - 0.0018 * est_span));
        lo = lo_est + shr_l;
        hi = std::max(lo, hi_est - shr_h);
    }
    const double span = std::max(hi - lo, std::max(4.0 * sig_p, 1e-12));

    auto proj_pinned = [&](const double* v, double l_v, double h_v, double* out) {
        double mid_iso[kRayLen - 2]{};
        isotonic_pava_f64(v + 1, kRayLen - 2, mid_iso);
        out[0] = l_v;
        for (int i = 0; i < kRayLen - 2; ++i) out[i + 1] = heraw_geom::clamp_val(mid_iso[i], l_v, h_v);
        out[kRayLen - 1] = h_v;
    };

    double y_norm[kRayLen]{}, y_iso[kRayLen]{};
    for (int i = 0; i < kRayLen; ++i) y_norm[i] = (y_in[i] - lo) / span;
    proj_pinned(y_norm, 0.0, 1.0, y_iso);
    const double w_obs = interp_monotone_33(0.9, y_iso) - interp_monotone_33(0.1, y_iso);
    const double lam = 0.0025 * std::max(1.0, std::pow((sig_p / span) / 0.004, 1.35)) *
                       (1.0 + 1.8 * heraw_geom::clamp_val((w_obs - 4.5) / 3.5, 0.0, 2.0));

    double ky[kRayLen]{};
    for (int i = 0; i < kRayLen; ++i) {
        double s = 0.0;
        for (int r = 0; r < kRayLen; ++r) s += opt.H[r][i] * y_in[r];
        ky[i] = s;
    }

    auto solve_pinned = [&](double lam_v, double l_v, double h_v, double* out_u) {
        constexpr int M = kRayLen - 2;
        double A[M][M]{};
        double rhs[M]{}, sol[M]{};
        for (int i = 0; i < M; ++i) {
            const int gi = i + 1;
            const double m_i0 = opt.HTH[gi][0] + lam_v * opt.DTD[gi][0];
            const double m_i1 = opt.HTH[gi][kRayLen - 1] + lam_v * opt.DTD[gi][kRayLen - 1];
            rhs[i] = ky[gi] - m_i0 * l_v - m_i1 * h_v;
            for (int j = 0; j < M; ++j) {
                A[i][j] = opt.HTH[gi][j + 1] + lam_v * opt.DTD[gi][j + 1];
            }
        }
        solve_linear_dense_f64<M>(M, A, rhs, sol);
        out_u[0] = l_v;
        for (int i = 0; i < M; ++i) out_u[i + 1] = sol[i];
        out_u[kRayLen - 1] = h_v;
    };

    double u_pin01[kRayLen]{}, u_pin_bl[kRayLen]{};
    solve_pinned(0.0025, 0.0, 1.0, u_pin01);
    proj_pinned(u_pin01, 0.0, 1.0, res.seq01_oracle.data());
    solve_pinned(lam, lo, hi, u_pin_bl);
    proj_pinned(u_pin_bl, lo, hi, res.seq_blind.data());

    double k_mat[kRayLen][kRayLen]{};
    for (int i = 0; i < kRayLen; ++i)
        for (int j = 0; j < kRayLen; ++j)
            k_mat[i][j] = opt.HTH[i][j] + lam * opt.DTD[i][j];

    auto run_fista = [&](const double M_mat[kRayLen][kRayLen], const double* rhs_v, const double* init_v, auto&& proj_fn, double* dst) {
        const double step = 1.0 / max_eig_sym_33(M_mat);
        double s_cur[kRayLen], z_cur[kRayLen], nxt[kRayLen], grad_step[kRayLen];
        for (int i = 0; i < kRayLen; ++i) s_cur[i] = z_cur[i] = init_v[i];
        double t = 1.0;
        for (int st = 0; st < 48; ++st) {
            for (int i = 0; i < kRayLen; ++i) {
                double kz = 0.0;
                for (int j = 0; j < kRayLen; ++j) kz += M_mat[i][j] * z_cur[j];
                grad_step[i] = z_cur[i] - step * (kz - rhs_v[i]);
            }
            proj_fn(grad_step, nxt);
            const double nt = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
            const double mom = (t - 1.0) / nt;
            for (int i = 0; i < kRayLen; ++i) {
                z_cur[i] = nxt[i] + mom * (nxt[i] - s_cur[i]);
                s_cur[i] = nxt[i];
            }
            t = nt;
        }
        for (int i = 0; i < kRayLen; ++i) dst[i] = s_cur[i];
    };

    run_fista(k_mat, ky, res.seq_blind.data(),
              [&](const double* v, double* out) { proj_pinned(v, lo, hi, out); },
              res.pure_adapt.data());

    // Mask out optical PSF footprint around step transition and remove constant inward-shrinkage terrace offsets
    // so PSF width/skew mismatch or plateau shrinkage under high noise never falsely opens the unpinned skirt branch.
    const double x_mid_step = interp_monotone_33(0.5, y_iso);
    double r_raw[kRayLen]{}, r_obs[kRayLen]{}, w_terr[kRayLen]{};
    double wl_sum = 0.0, rl_sum = 0.0, wr_sum = 0.0, rr_sum = 0.0;
    for (int i = 0; i < kRayLen; ++i) {
        double d_jump = std::fabs(static_cast<double>(i) - x_mid_step);
        for (int k = 0; k < kRayLen - 1; ++k) {
            if (std::fabs(res.pure_adapt[k + 1] - res.pure_adapt[k]) > 0.025 * span) {
                d_jump = std::min(d_jump, std::fabs(static_cast<double>(i) - (static_cast<double>(k) + 0.5)));
            }
        }
        w_terr[i] = sstep_f64(4.2, 6.8, d_jump);
        double hp = 0.0;
        for (int j = 0; j < kRayLen; ++j) hp += opt.H[i][j] * res.pure_adapt[j];
        r_raw[i] = y_in[i] - hp;
        if (static_cast<double>(i) < x_mid_step) {
            wl_sum += w_terr[i]; rl_sum += w_terr[i] * r_raw[i];
        } else {
            wr_sum += w_terr[i]; rr_sum += w_terr[i] * r_raw[i];
        }
    }
    const double mean_rl = (wl_sum > 1e-9) ? (rl_sum / wl_sum) : 0.0;
    const double mean_rr = (wr_sum > 1e-9) ? (rr_sum / wr_sum) : 0.0;
    for (int i = 0; i < kRayLen; ++i) {
        const double dc_off = (static_cast<double>(i) < x_mid_step) ? mean_rl : mean_rr;
        r_obs[i] = w_terr[i] * (r_raw[i] - dc_off);
    }
    double t_val = 0.0, tr_w = 0.0, frob2_w = 0.0;
    double c_w[kRayLen][kRayLen]{};
    for (int i = 0; i < kRayLen; ++i) {
        double htr = 0.0;
        for (int r = 0; r < kRayLen; ++r) htr += opt.H[r][i] * r_obs[r];
        t_val += htr * htr;
        for (int j = 0; j < kRayLen; ++j) {
            double cij = 0.0;
            for (int r = 0; r < kRayLen; ++r) {
                const double wr2 = w_terr[r] * w_terr[r];
                cij += opt.H[r][i] * wr2 * opt.H[r][j];
            }
            c_w[i][j] = cij;
        }
        tr_w += c_w[i][i];
    }
    for (int i = 0; i < kRayLen; ++i)
        for (int j = 0; j < kRayLen; ++j)
            frob2_w += c_w[i][j] * c_w[i][j];

    const double eff_var = sig_p * sig_p + 0.35 * (se_l_est * se_l_est + se_h_est * se_h_est);
    res.T = t_val;
    res.E0 = eff_var * tr_w;
    res.SD0 = eff_var * std::sqrt(2.0 * frob2_w);
    const double z_thr = 2.6;
    res.alpha = (t_val > res.E0 + z_thr * res.SD0)
        ? heraw_geom::clamp_val((t_val - res.E0 - z_thr * res.SD0) / std::max(1e-30, t_val - res.E0), 0.0, 1.0)
        : 0.0;

    res.cont_dct4 = res.pure_adapt;
    res.cont_full = res.pure_adapt;
    if (res.alpha > 0.0) {
        const double alpha_eff = std::max(0.05, res.alpha);
        const double mu = std::max(0.08, 12.0 * lam) / alpha_eff;
        const double bg_prior_sd = 0.045 * span;
        const double mu_l2 = 1e-4 + ((double(kRayLen) * sig_p * sig_p) / std::max(1e-30, bg_prior_sd * bg_prior_sd)) / alpha_eff;
        const double mid = 0.5 * (lo + hi);
        const double low = lo - mid;
        const double high = hi - mid;
        const double w_hermite = res.alpha * res.alpha * (3.0 - 2.0 * res.alpha);
        double y_mid[kRayLen]{}, init_mid[kRayLen]{};
        for (int i = 0; i < kRayLen; ++i) {
            y_mid[i] = y_in[i] - mid;
            init_mid[i] = res.pure_adapt[i] - mid;
        }
        auto proj_free = [&](const double* v, double* out) {
            out[0] = low;
            out[kRayLen - 1] = high;
            double mid_v[kRayLen - 2]{}, mid_iso[kRayLen - 2]{};
            for (int i = 1; i < kRayLen - 1; ++i) mid_v[i - 1] = v[i];
            isotonic_pava_f64(mid_v, kRayLen - 2, mid_iso);
            for (int i = 1; i < kRayLen - 1; ++i) out[i] = heraw_geom::clamp_val(mid_iso[i - 1], low, high);
        };

        // 4-DCT Schur background branch (cont_dct4)
        {
            double z_b[kRayLen][4]{};
            for (int r = 0; r < kRayLen; ++r) {
                for (int m = 0; m < 4; ++m) {
                    double s = 0.0;
                    for (int j = 0; j < kRayLen; ++j) s += opt.H[r][j] * opt.B_DCT4[j][m];
                    z_b[r][m] = s;
                }
            }
            double G4[4][4]{};
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    double zz = 0.0, bdb = 0.0;
                    for (int r = 0; r < kRayLen; ++r) zz += z_b[r][a] * z_b[r][b];
                    for (int i = 0; i < kRayLen; ++i) {
                        double db = 0.0;
                        for (int j = 0; j < kRayLen; ++j) db += opt.DTD[i][j] * opt.B_DCT4[j][b];
                        bdb += opt.B_DCT4[i][a] * db;
                    }
                    G4[a][b] = zz + mu * bdb + ((a == b) ? mu_l2 : 0.0);
                }
            }
            double inv_b[4][kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                double rhs4[4]{z_b[r][0], z_b[r][1], z_b[r][2], z_b[r][3]};
                double sol4[4]{};
                solve_linear_dense_f64<4>(4, G4, rhs4, sol4);
                for (int m = 0; m < 4; ++m) inv_b[m][r] = sol4[m];
            }
            double m_eff[kRayLen][kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                for (int c = 0; c < kRayLen; ++c) {
                    double pr = (r == c) ? 1.0 : 0.0;
                    for (int m = 0; m < 4; ++m) pr -= z_b[r][m] * inv_b[m][c];
                    m_eff[r][c] = pr;
                }
            }
            double mh[kRayLen][kRayLen]{}, s_mat[kRayLen][kRayLen]{}, rhs_s[kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                double my = 0.0;
                for (int k = 0; k < kRayLen; ++k) my += m_eff[r][k] * y_mid[k];
                for (int j = 0; j < kRayLen; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < kRayLen; ++k) s += m_eff[r][k] * opt.H[k][j];
                    mh[r][j] = s;
                }
                for (int i = 0; i < kRayLen; ++i) rhs_s[i] += opt.H[r][i] * my;
            }
            for (int i = 0; i < kRayLen; ++i) {
                for (int j = 0; j < kRayLen; ++j) {
                    double hmh = 0.0;
                    for (int r = 0; r < kRayLen; ++r) hmh += opt.H[r][i] * mh[r][j];
                    s_mat[i][j] = hmh + lam * opt.DTD[i][j];
                }
            }
            double sm[kRayLen]{};
            run_fista(s_mat, rhs_s, init_mid, proj_free, sm);
            double res_sm[kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                double hs = 0.0;
                for (int j = 0; j < kRayLen; ++j) hs += opt.H[r][j] * sm[j];
                res_sm[r] = y_mid[r] - hs;
            }
            double theta[4]{};
            for (int m = 0; m < 4; ++m) {
                for (int r = 0; r < kRayLen; ++r) theta[m] += inv_b[m][r] * res_sm[r];
            }
            for (int i = 0; i < kRayLen; ++i) {
                double bg = 0.0;
                for (int m = 0; m < 4; ++m) bg += opt.B_DCT4[i][m] * theta[m];
                const double u_rel = mid + sm[i] + bg;
                res.cont_dct4[i] = res.pure_adapt[i] + w_hermite * (u_rel - res.pure_adapt[i]);
            }
        }

        if (compute_cont_full) {
            double G33[kRayLen][kRayLen]{};
            for (int i = 0; i < kRayLen; ++i) {
                for (int j = 0; j < kRayLen; ++j) {
                    G33[i][j] = opt.HTH[i][j] + mu * opt.DTD[i][j] + ((i == j) ? mu_l2 : 0.0);
                }
            }
            double inv_f[kRayLen][kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                double rhs33[kRayLen]{}, sol33[kRayLen]{};
                for (int i = 0; i < kRayLen; ++i) rhs33[i] = opt.H[r][i];
                solve_linear_dense_f64<kRayLen>(kRayLen, G33, rhs33, sol33);
                for (int i = 0; i < kRayLen; ++i) inv_f[i][r] = sol33[i];
            }
            double m_eff[kRayLen][kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                for (int c = 0; c < kRayLen; ++c) {
                    double pr = (r == c) ? 1.0 : 0.0;
                    for (int i = 0; i < kRayLen; ++i) pr -= opt.H[r][i] * inv_f[i][c];
                    m_eff[r][c] = pr;
                }
            }
            double mh[kRayLen][kRayLen]{}, s_mat[kRayLen][kRayLen]{}, rhs_s[kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                double my = 0.0;
                for (int k = 0; k < kRayLen; ++k) my += m_eff[r][k] * y_mid[k];
                for (int j = 0; j < kRayLen; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < kRayLen; ++k) s += m_eff[r][k] * opt.H[k][j];
                    mh[r][j] = s;
                }
                for (int i = 0; i < kRayLen; ++i) rhs_s[i] += opt.H[r][i] * my;
            }
            for (int i = 0; i < kRayLen; ++i) {
                for (int j = 0; j < kRayLen; ++j) {
                    double hmh = 0.0;
                    for (int r = 0; r < kRayLen; ++r) hmh += opt.H[r][i] * mh[r][j];
                    s_mat[i][j] = hmh + lam * opt.DTD[i][j];
                }
            }
            double sm[kRayLen]{};
            run_fista(s_mat, rhs_s, init_mid, proj_free, sm);
            double res_sm[kRayLen]{};
            for (int r = 0; r < kRayLen; ++r) {
                double hs = 0.0;
                for (int j = 0; j < kRayLen; ++j) hs += opt.H[r][j] * sm[j];
                res_sm[r] = y_mid[r] - hs;
            }
            for (int i = 0; i < kRayLen; ++i) {
                double bg = 0.0;
                for (int r = 0; r < kRayLen; ++r) bg += inv_f[i][r] * res_sm[r];
                const double u_rel = mid + sm[i] + bg;
                res.cont_full[i] = res.pure_adapt[i] + w_hermite * (u_rel - res.pure_adapt[i]);
            }
        }
    }
    return res;
}

inline float eval_stage_b2_ray_delta_f32(
    const float y_in[kRayLen], float sig_y, float psf_sigma_tile, int out_scale, float str,
    float* out_g_qual = nullptr
) noexcept {
    if (out_g_qual) *out_g_qual = 0.0f;
    const float lo0 = 0.25f * (y_in[0] + y_in[1] + y_in[2] + y_in[3]);
    const float hi0 = 0.25f * (y_in[29] + y_in[30] + y_in[31] + y_in[32]);
    const float scale_ref = std::max(1e-5f, std::max(std::fabs(lo0), std::fabs(hi0)));

    auto sstep_f32 = [](float a, float b, float x) noexcept -> float {
        if (b <= a) return (x >= b) ? 1.0f : 0.0f;
        const float t = heraw_geom::clamp_val((x - a) / (b - a), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    // Observation-only unipolar stroke/line ray branch (non-negative + flux-conserving)
    {
        float el[4] = {y_in[0], y_in[1], y_in[2], y_in[3]};
        float er[4] = {y_in[29], y_in[30], y_in[31], y_in[32]};
        float ends[8] = {el[0], el[1], el[2], el[3], er[0], er[1], er[2], er[3]};
        for (int i = 1; i < 4; ++i) {
            float vl = el[i], vr = er[i];
            int jl = i - 1, jr = i - 1;
            while (jl >= 0 && el[jl] > vl) { el[jl + 1] = el[jl]; --jl; }
            el[jl + 1] = vl;
            while (jr >= 0 && er[jr] > vr) { er[jr + 1] = er[jr]; --jr; }
            er[jr + 1] = vr;
        }
        for (int i = 1; i < 8; ++i) {
            float v = ends[i];
            int j = i - 1;
            while (j >= 0 && ends[j] > v) { ends[j + 1] = ends[j]; --j; }
            ends[j + 1] = v;
        }
        const float bg = 0.5f * (ends[3] + ends[4]);
        const float med_l = 0.5f * (el[1] + el[2]);
        const float med_r = 0.5f * (er[1] + er[2]);
        float z_pos = -1e30f, z_neg = -1e30f;
        for (int i = 9; i <= 23; ++i) {
            const float d = y_in[i] - bg;
            z_pos = std::max(z_pos, d);
            z_neg = std::max(z_neg, -d);
        }
        const float sgn_l = (z_pos >= z_neg) ? 1.0f : -1.0f;
        float z_l[kRayLen];
        float peak_l = 0.0f, neg_l = 0.0f, mass_l = 0.0f;
        int peak_idx = 16;
        for (int i = 0; i < kRayLen; ++i) {
            const float zv = sgn_l * (y_in[i] - bg);
            z_l[i] = zv;
            if (i >= 9 && i <= 23 && zv > peak_l) { peak_l = zv; peak_idx = i; }
            neg_l = std::max(neg_l, -zv);
            mass_l += zv;
        }
        const float lim_pk = std::max(6.0f * sig_y, 0.025f * scale_ref);
        const float lim_neg = std::max(3.0f * sig_y, 0.10f * peak_l);
        const float lim_ep = std::max(3.0f * sig_y, 0.05f * peak_l);
        const float g_dist = 1.0f - sstep_f32(4.5f, 6.5f, static_cast<float>(std::abs(peak_idx - 16)));
        const float g_pk = sstep_f32(0.85f * lim_pk, 1.15f * lim_pk, peak_l);
        const float g_neg = 1.0f - sstep_f32(0.90f * lim_neg, 1.25f * lim_neg, neg_l);
        const float g_ep = 1.0f - sstep_f32(0.90f * lim_ep, 1.30f * lim_ep, std::fabs(med_l - med_r));
        const float fl_l = 0.5f * (std::max(0.0f, z_l[std::max(0, peak_idx - 5)]) + std::max(0.0f, z_l[std::max(0, peak_idx - 6)]));
        const float fl_r = 0.5f * (std::max(0.0f, z_l[std::min(kRayLen - 1, peak_idx + 5)]) + std::max(0.0f, z_l[std::min(kRayLen - 1, peak_idx + 6)]));
        float ext_mx = 0.0f;
        for (int i = 0; i < kRayLen; ++i) {
            if (std::abs(i - peak_idx) >= 6) ext_mx = std::max(ext_mx, z_l[i]);
        }
        const float flank_mx = std::max(std::max(fl_l, fl_r), 0.80f * ext_mx);
        const float lim_fl = std::max(2.5f * sig_y, 0.16f * peak_l);
        const float g_flank = 1.0f - sstep_f32(0.85f * lim_fl, 1.20f * lim_fl, flank_mx);
        const float g_line = g_dist * g_pk * g_neg * g_ep * g_flank;
        if (g_line > 1e-4f && mass_l > 1e-6f) {
            float m_loc = 0.0f, m_loc_signed = 0.0f;
            const int k0 = std::max(0, peak_idx - 6), k1 = std::min(kRayLen - 1, peak_idx + 6);
            for (int i = k0; i <= k1; ++i) {
                m_loc += std::max(0.0f, z_l[i]);
                m_loc_signed += z_l[i];
            }
            const float target_mass = std::max(1e-6f, m_loc_signed);
            const float sig_tgt2 = (out_scale == 2) ? 0.25f : 0.1296f;
            const float sig_base = heraw_geom::clamp_val(
                std::sqrt(std::max(0.16f, psf_sigma_tile * psf_sigma_tile - sig_tgt2)), 0.45f, 2.20f);
            const float sig_cap = std::min(1.60f, 2.3f * psf_sigma_tile + 0.40f);
            const float sig_l = heraw_geom::clamp_val(0.37f * (m_loc / std::max(1e-6f, peak_l)), sig_base, std::max(sig_base, sig_cap));
            const float inv_2s2 = 0.5f / (sig_l * sig_l);
            float hk[9], col_h[kRayLen]{};
            float hsum = 0.0f;
            for (int d = 0; d < 9; ++d) {
                const float td = float(d - 4);
                hk[d] = std::exp(-td * td * inv_2s2);
                hsum += hk[d];
            }
            const float inv_hs = 1.0f / hsum;
            for (int d = 0; d < 9; ++d) hk[d] *= inv_hs;
            for (int r = 0; r < kRayLen; ++r) {
                for (int d = 0; d < 9; ++d) col_h[heraw_geom::clamp_val(r + d - 4, 0, kRayLen - 1)] += hk[d];
            }
            const float ns_r = sig_y / std::max(1e-6f, peak_l);
            const float lam_l = std::min(0.05f, ns_r * ns_r) + 0.0002f;
            const float step_l = 1.0f / (1.12f + 16.0f * lam_l);
            float s_l[kRayLen], z_cur[kRayLen], tmp_h[kRayLen], grad_l[kRayLen], nxt_l[kRayLen];
            float init_dot = 0.0f;
            for (int i = 0; i < kRayLen; ++i) {
                s_l[i] = (i >= k0 && i <= k1) ? std::max(0.0f, z_l[i]) : 0.0f;
                init_dot += col_h[i] * s_l[i];
            }
            const float sc_i = (init_dot > 1e-12f) ? (target_mass / init_dot) : (target_mass / float(kRayLen));
            for (int i = 0; i < kRayLen; ++i) {
                s_l[i] = (init_dot > 1e-12f) ? (s_l[i] * sc_i) : sc_i;
                z_cur[i] = s_l[i];
            }
            float t_l = 1.0f;
            for (int it = 0; it < 32; ++it) {
                for (int r = 0; r < kRayLen; ++r) {
                    float hz = 0.0f;
                    for (int d = 0; d < 9; ++d) hz += hk[d] * z_cur[heraw_geom::clamp_val(r + d - 4, 0, kRayLen - 1)];
                    tmp_h[r] = hz - z_l[r];
                    grad_l[r] = 0.0f;
                }
                for (int r = 0; r < kRayLen; ++r) {
                    const float rv = tmp_h[r];
                    for (int d = 0; d < 9; ++d) grad_l[heraw_geom::clamp_val(r + d - 4, 0, kRayLen - 1)] += hk[d] * rv;
                }
                for (int r = 0; r < kRayLen - 1; ++r) {
                    const float d1 = lam_l * (z_cur[r + 1] - z_cur[r]);
                    grad_l[r] -= d1;
                    grad_l[r + 1] += d1;
                }
                for (int i = 0; i < kRayLen; ++i) tmp_h[i] = z_cur[i] - step_l * grad_l[i];
                proj_weighted_simplex_f32(tmp_h, col_h, kRayLen, target_mass, nxt_l);
                float rdot = 0.0f;
                for (int i = 0; i < kRayLen; ++i) rdot += (z_cur[i] - nxt_l[i]) * (nxt_l[i] - s_l[i]);
                if (rdot > 0.0f) t_l = 1.0f;
                const float nt = 0.5f * (1.0f + std::sqrt(1.0f + 4.0f * t_l * t_l));
                const float mom = (t_l - 1.0f) / nt;
                for (int i = 0; i < kRayLen; ++i) {
                    z_cur[i] = nxt_l[i] + mom * (nxt_l[i] - s_l[i]);
                    s_l[i] = nxt_l[i];
                }
                t_l = nt;
            }
            const float u_line_16 = bg + sgn_l * s_l[16];
            if (out_g_qual) *out_g_qual = 2.5f * g_line;
            return 0.72f * (u_line_16 - y_in[16]);
        }
    }

    const float sign_f = (hi0 >= lo0) ? 1.0f : -1.0f;
    const float span = std::fabs(hi0 - lo0);
    const float span_thr = std::max(6.0f * sig_y, 0.08f * scale_ref);
    if (span <= span_thr) return 0.0f;

    float y[kRayLen];
    for (int i = 0; i < kRayLen; ++i) y[i] = sign_f * y_in[i];
    const float lo = sign_f * ((hi0 >= lo0) ? lo0 : hi0);
    const float hi = lo + span;
    const float t_span = heraw_geom::clamp_val((span - span_thr) / (4.0f * sig_y + 0.6f * span_thr), 0.0f, 1.0f);

    float over_sh = 0.0f;
    float f_tr = 0.0f;
    const float tr_lo0 = lo + 0.09f * span, tr_lo1 = lo + 0.15f * span;
    const float tr_hi0 = hi - 0.15f * span, tr_hi1 = hi - 0.09f * span;
    for (int i = 0; i < kRayLen; ++i) {
        over_sh = std::max(over_sh, std::max(y[i] - hi, lo - y[i]));
        f_tr += sstep_f32(tr_lo0, tr_lo1, y[i]) * (1.0f - sstep_f32(tr_hi0, tr_hi1, y[i]));
    }
    float neg_tv = 0.0f;
    for (int i = 0; i < kRayLen - 1; ++i) {
        neg_tv += std::max(0.0f, (y[i] - y[i + 1]) - 1.5f * sig_y);
    }

    const float sh_lim = 0.012f * span + 2.8f * sig_y;
    if (over_sh >= sh_lim) {
        const float sh_veto_lim = 0.025f * span + 4.0f * sig_y;
        if (over_sh >= sh_veto_lim && neg_tv < 0.25f * span && out_g_qual) {
            const float g_shv = t_span * sstep_f32(sh_veto_lim, 1.50f * sh_veto_lim, over_sh) *
                                (1.0f - sstep_f32(0.18f * span, 0.25f * span, neg_tv));
            *out_g_qual = 2.5f * g_shv;
        }
        return 0.0f;
    }

    const float tv_lim = 0.06f * span;
    if (neg_tv >= tv_lim) return 0.0f;

    const float tr_lim = (out_scale == 2)
        ? std::max(7.0f, 3.4f * psf_sigma_tile + 2.5f)
        : std::max(5.0f, 3.4f * psf_sigma_tile + 2.2f);
    if (f_tr > tr_lim) {
        if (out_g_qual) {
            *out_g_qual = 2.5f * t_span * sstep_f32(tr_lim, tr_lim + 2.5f, f_tr);
        }
        return 0.0f;
    }

    float ep_err = 0.0f;
    for (int i = 0; i < 6; ++i) {
        ep_err = std::max(ep_err, std::fabs(y[i] - lo));
        ep_err = std::max(ep_err, std::fabs(y[27 + i] - hi));
    }
    const float ep_lim = 0.025f * span + 3.0f * sig_y;
    if (ep_err >= ep_lim) return 0.0f;

    const float t_ep = heraw_geom::clamp_val((ep_lim - ep_err) / std::max(1e-6f, 0.4f * ep_lim), 0.0f, 1.0f);
    const float t_sh = heraw_geom::clamp_val((sh_lim - over_sh) / std::max(1e-6f, 0.4f * sh_lim), 0.0f, 1.0f);
    const float t_tv = heraw_geom::clamp_val((tv_lim - neg_tv) / std::max(1e-6f, 0.4f * tv_lim), 0.0f, 1.0f);
    const float g_lin = t_span * t_ep * t_sh * t_tv;
    const float g_qual = g_lin * g_lin * (3.0f - 2.0f * g_lin);
    if (g_qual <= 1e-5f) return 0.0f;

    const float sig_tgt2 = (out_scale == 2) ? 0.25f : 0.1296f;
    const float sig_eff = heraw_geom::clamp_val(
        std::sqrt(std::max(0.16f, psf_sigma_tile * psf_sigma_tile - sig_tgt2)), 0.45f, 2.20f);
    const float inv_2s2 = 0.5f / (sig_eff * sig_eff);
    float hk[9];
    float hsum = 0.0f;
    for (int d = 0; d < 9; ++d) {
        const float td = float(d - 4);
        hk[d] = std::exp(-td * td * inv_2s2);
        hsum += hk[d];
    }
    const float inv_hs = 1.0f / hsum;
    float h2_sum = 0.0f;
    for (int d = 0; d < 9; ++d) {
        hk[d] *= inv_hs;
        h2_sum += hk[d] * hk[d];
    }
    float ck2_sum = 0.0f;
    for (int b = -8; b <= 8; ++b) {
        float c_b = 0.0f;
        for (int d = 0; d < 9; ++d) {
            const int d2 = d + b;
            if (d2 >= 0 && d2 < 9) c_b += hk[d] * hk[d2];
        }
        ck2_sum += c_b * c_b;
    }

    const float ratio_ns = (sig_y / std::max(1e-6f, span)) / 0.004f;
    const float lam = 0.0025f * std::max(1.0f, std::pow(std::max(1e-6f, ratio_ns), 1.35f));
    const float step_f = 1.0f / (1.12f + 16.0f * lam);

    float s_f[kRayLen], z_f[kRayLen], tmp_h[kRayLen], grad[kRayLen], nxt[kRayLen];
    s_f[0] = z_f[0] = lo;
    s_f[kRayLen - 1] = z_f[kRayLen - 1] = hi;
    for (int i = 1; i < kRayLen - 1; ++i) {
        const float v = heraw_geom::clamp_val(y[i], lo, hi);
        s_f[i] = v;
        z_f[i] = v;
    }
    float iso_mid[kRayLen - 2];
    isotonic_pava_f32(s_f + 1, kRayLen - 2, iso_mid);
    for (int i = 0; i < kRayLen - 2; ++i) {
        const float v = heraw_geom::clamp_val(iso_mid[i], lo, hi);
        s_f[i + 1] = v;
        z_f[i + 1] = v;
    }

    float t_f = 1.0f;
    for (int it = 0; it < 16; ++it) {
        for (int r = 0; r < kRayLen; ++r) {
            float hz = 0.0f;
            for (int d = 0; d < 9; ++d) {
                hz += hk[d] * z_f[heraw_geom::clamp_val(r + d - 4, 0, kRayLen - 1)];
            }
            tmp_h[r] = hz - y[r];
            grad[r] = 0.0f;
        }
        for (int r = 0; r < kRayLen; ++r) {
            const float rv = tmp_h[r];
            for (int d = 0; d < 9; ++d) {
                grad[heraw_geom::clamp_val(r + d - 4, 0, kRayLen - 1)] += hk[d] * rv;
            }
        }
        for (int r = 0; r < kRayLen - 2; ++r) {
            const float d2 = lam * (z_f[r] - 2.0f * z_f[r + 1] + z_f[r + 2]);
            grad[r] += d2;
            grad[r + 1] -= 2.0f * d2;
            grad[r + 2] += d2;
        }
        for (int i = 1; i < kRayLen - 1; ++i) tmp_h[i - 1] = z_f[i] - step_f * grad[i];
        isotonic_pava_f32(tmp_h, kRayLen - 2, iso_mid);
        nxt[0] = lo;
        nxt[kRayLen - 1] = hi;
        for (int i = 0; i < kRayLen - 2; ++i) nxt[i + 1] = heraw_geom::clamp_val(iso_mid[i], lo, hi);
        const float nt = 0.5f * (1.0f + std::sqrt(1.0f + 4.0f * t_f * t_f));
        const float mom = (t_f - 1.0f) / nt;
        for (int i = 0; i < kRayLen; ++i) {
            z_f[i] = nxt[i] + mom * (nxt[i] - s_f[i]);
            s_f[i] = nxt[i];
        }
        t_f = nt;
    }

    for (int r = 0; r < kRayLen; ++r) {
        float hs = 0.0f;
        for (int d = 0; d < 9; ++d) hs += hk[d] * s_f[heraw_geom::clamp_val(r + d - 4, 0, kRayLen - 1)];
        tmp_h[r] = y[r] - hs;
        grad[r] = 0.0f;
    }
    for (int r = 0; r < kRayLen; ++r) {
        const float rv = tmp_h[r];
        for (int d = 0; d < 9; ++d) grad[heraw_geom::clamp_val(r + d - 4, 0, kRayLen - 1)] += hk[d] * rv;
    }
    float t_val = 0.0f;
    for (int i = 0; i < kRayLen; ++i) t_val += grad[i] * grad[i];
    const float sig_mod = 0.006f * span;
    const float var_ref = sig_y * sig_y + sig_mod * sig_mod;
    const float e0 = var_ref * (33.0f * h2_sum);
    const float sd0 = var_ref * std::sqrt(66.0f * ck2_sum);
    const float alpha_bg = (t_val > e0 + 2.6f * sd0)
        ? heraw_geom::clamp_val((t_val - e0 - 2.6f * sd0) / std::max(1e-12f, t_val - e0), 0.0f, 1.0f)
        : 0.0f;

    float bg_16 = 0.0f;
    if (alpha_bg > 0.0f) {
        const float mu_bg = std::max(0.08f, 12.0f * lam) / std::max(0.05f, alpha_bg);
        const float norm_b = 0.24618298f; // sqrt(2 / 33)
        for (int m = 1; m < 4; m += 2) {
            const float wm = 3.14159265f * float(m + 1) * (1.0f / 33.0f);
            float proj_m = 0.0f;
            for (int i = 0; i < kRayLen; ++i) {
                proj_m += norm_b * std::cos(wm * (float(i) + 0.5f)) * tmp_h[i];
            }
            const float gm = std::exp(-0.5f * sig_eff * sig_eff * wm * wm);
            const float cm = 2.0f - 2.0f * std::cos(wm);
            const float theta_m = (gm * proj_m) / (gm * gm + mu_bg * cm * cm + 1.0e-4f);
            const float b16 = norm_b * ((m == 1) ? -1.0f : 1.0f);
            bg_16 += b16 * theta_m;
        }
    }
    const float w_h = alpha_bg * alpha_bg * (3.0f - 2.0f * alpha_bg);
    const float u_center = sign_f * (s_f[16] + w_h * bg_16);
    if (out_g_qual) *out_g_qual = g_qual;
    return str * (u_center - y_in[16]);
}

} // namespace heraw_m5b

namespace heraw_direct1x {

// Rev.3.3 §2.4: Direct-Joint-1x Same-Color Risk Router (O(N) LOO & O(1)-Memory 2-Fold Cross-Risk).
enum class RiskMode : int {
    ON_LOO = 0,    // Single-pass anchor-grid sufficient-statistic LOO (resident mode)
    O1_2FOLD = 1,  // Zero-per-frame-buffer Even/Odd 2-fold cross-prediction (--direct1x-mode 2fold)
};

inline int reflect_half_sym(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

inline int reflect_101(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

inline void gaussian_filter_reflect_2d(
    const double* src, int h, int w, double sigma, double* dst
) {
    if (h <= 0 || w <= 0) return;
    if (sigma <= 1e-8) {
        if (src != dst) std::copy_n(src, static_cast<size_t>(h) * static_cast<size_t>(w), dst);
        return;
    }
    const int rad = std::max(1, static_cast<int>(4.0 * sigma + 0.5));
    std::vector<double> kw(static_cast<size_t>(2 * rad + 1));
    double ksum = 0.0;
    const double inv2s2 = 0.5 / (sigma * sigma);
    for (int d = -rad; d <= rad; ++d) {
        const double v = std::exp(-static_cast<double>(d * d) * inv2s2);
        kw[static_cast<size_t>(d + rad)] = v;
        ksum += v;
    }
    for (double& v : kw) v /= ksum;

    std::vector<double> tmp(static_cast<size_t>(h) * static_cast<size_t>(w), 0.0);
    for (int r = 0; r < h; ++r) {
        const double* srow = src + static_cast<size_t>(r) * static_cast<size_t>(w);
        double* trow = tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(w);
        for (int c = 0; c < w; ++c) {
            double acc = 0.0;
            for (int d = -rad; d <= rad; ++d) {
                acc += kw[static_cast<size_t>(d + rad)] * srow[reflect_half_sym(c + d, w)];
            }
            trow[c] = acc;
        }
    }
    for (int r = 0; r < h; ++r) {
        double* drow = dst + static_cast<size_t>(r) * static_cast<size_t>(w);
        for (int c = 0; c < w; ++c) {
            double acc = 0.0;
            for (int d = -rad; d <= rad; ++d) {
                const int rr = reflect_half_sym(r + d, h);
                acc += kw[static_cast<size_t>(d + rad)] * tmp[static_cast<size_t>(rr) * static_cast<size_t>(w) + static_cast<size_t>(c)];
            }
            drow[c] = acc;
        }
    }
}

struct Stats9 {
    double s[9]{};
    Stats9& operator+=(const Stats9& o) noexcept {
        for (int k = 0; k < 9; ++k) s[k] += o.s[k];
        return *this;
    }
    friend Stats9 operator-(const Stats9& a, const Stats9& b) noexcept {
        Stats9 r;
        for (int k = 0; k < 9; ++k) r.s[k] = a.s[k] - b.s[k];
        return r;
    }
};

inline double solve_from_stats9(const Stats9& st, double gamma) noexcept {
    const double m = st.s[0];
    if (m <= 0.0) return 0.0;
    const double invm = 1.0 / m;
    const double wx = st.s[1] * invm;
    const double wy = st.s[2] * invm;
    const double wz = st.s[3] * invm;
    const double xx = (st.s[4] - m * wx * wx) + gamma * m;
    const double yy = (st.s[5] - m * wy * wy) + gamma * m;
    const double xy = st.s[6] - m * wx * wy;
    const double xz = st.s[7] - m * wx * wz;
    const double yz = st.s[8] - m * wy * wz;
    const double det = xx * yy - xy * xy;
    if (det <= 1e-30) return wz;
    const double invd = 1.0 / det;
    const double a = (yy * xz - xy * yz) * invd;
    const double b = (xx * yz - xy * xz) * invd;
    return wz - wx * a - wy * b;
}

// Guarded exposure-equivariant green structure tensor on a spacing-2 subgrid (qh x qw).
// Explicitly enforces tr + 4*k == 0 -> e = c = 0 (Rev.3.3 §2.4).
inline void tensor_guarded_subgrid(
    const double* gstar, int qh, int qw, double sig,
    double* out_sn, double* out_st, double* out_ridge, double* out_nx, double* out_ny,
    double* out_e = nullptr,
    double pg_gain_eff = 0.0
) {
    const size_t np = static_cast<size_t>(qh) * static_cast<size_t>(qw);
    std::vector<double> g_sm(np, 0.0), gx2(np, 0.0), gy2(np, 0.0), gxy(np, 0.0);
    std::vector<double> xx(np, 0.0), yy(np, 0.0), xy(np, 0.0);
    gaussian_filter_reflect_2d(gstar, qh, qw, 0.75, g_sm.data());
    for (int r = 0; r < qh; ++r) {
        for (int c = 0; c < qw; ++c) {
            double gy = 0.0, gx = 0.0;
            if (qh >= 2) {
                if (r == 0) gy = (g_sm[static_cast<size_t>(1) * qw + c] - g_sm[c]) * 0.5;
                else if (r == qh - 1) gy = (g_sm[static_cast<size_t>(qh - 1) * qw + c] - g_sm[static_cast<size_t>(qh - 2) * qw + c]) * 0.5;
                else gy = (g_sm[static_cast<size_t>(r + 1) * qw + c] - g_sm[static_cast<size_t>(r - 1) * qw + c]) * 0.25;
            }
            if (qw >= 2) {
                if (c == 0) gx = (g_sm[static_cast<size_t>(r) * qw + 1] - g_sm[static_cast<size_t>(r) * qw]) * 0.5;
                else if (c == qw - 1) gx = (g_sm[static_cast<size_t>(r) * qw + qw - 1] - g_sm[static_cast<size_t>(r) * qw + qw - 2]) * 0.5;
                else gx = (g_sm[static_cast<size_t>(r) * qw + c + 1] - g_sm[static_cast<size_t>(r) * qw + c - 1]) * 0.25;
            }
            const size_t i = static_cast<size_t>(r) * qw + c;
            gx2[i] = gx * gx;
            gy2[i] = gy * gy;
            gxy[i] = gx * gy;
        }
    }
    gaussian_filter_reflect_2d(gx2.data(), qh, qw, 1.0, xx.data());
    gaussian_filter_reflect_2d(gy2.data(), qh, qw, 1.0, yy.data());
    gaussian_filter_reflect_2d(gxy.data(), qh, qw, 1.0, xy.data());

    const double sig2_base = sig * sig;
    for (size_t i = 0; i < np; ++i) {
        const double k = 0.25 * std::max(0.0, sig2_base + pg_gain_eff * std::max(0.0, g_sm[i]));
        const double tr = xx[i] + yy[i];
        const double delta = std::hypot(xx[i] - yy[i], 2.0 * xy[i]);
        const double theta = 0.5 * std::atan2(2.0 * xy[i], xx[i] - yy[i]);
        const double d_e = tr + 4.0 * k;
        const double d_c = tr + 2.0 * k;
        const double e = (d_e > 0.0) ? (tr / d_e) : 0.0;
        const double c = (d_c > 0.0) ? (delta / d_c) : 0.0;
        out_sn[i] = 2.30 * (1.0 - e) + (1.10 - 0.45 * c) * e;
        out_st[i] = 2.30 * (1.0 - e) + (1.40 + 0.85 * c) * e;
        out_ridge[i] = 0.35 * (1.0 - e) + 0.015 * e;
        out_nx[i] = std::cos(theta);
        out_ny[i] = std::sin(theta);
        if (out_e) out_e[i] = e;
    }
}

template <typename T>
inline double bilerp_reflect101(const T* img, int h, int w, double x, double y) noexcept {
    if (h <= 0 || w <= 0) return 0.0;
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const double tx = x - static_cast<double>(x0);
    const double ty = y - static_cast<double>(y0);
    const int rx0 = reflect_101(x0, w), rx1 = reflect_101(x0 + 1, w);
    const int ry0 = reflect_101(y0, h), ry1 = reflect_101(y0 + 1, h);
    const double v00 = static_cast<double>(img[static_cast<size_t>(ry0) * w + rx0]);
    const double v01 = static_cast<double>(img[static_cast<size_t>(ry0) * w + rx1]);
    const double v10 = static_cast<double>(img[static_cast<size_t>(ry1) * w + rx0]);
    const double v11 = static_cast<double>(img[static_cast<size_t>(ry1) * w + rx1]);
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v01) + ty * ((1.0 - tx) * v10 + tx * v11);
}

inline double bicubic_reflect101(const float* img, int h, int w, double x, double y) noexcept {
    if (h <= 0 || w <= 0) return 0.0;
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const double tx = x - static_cast<double>(x0);
    const double ty = y - static_cast<double>(y0);
    auto cub = [](double t, double w4[4]) noexcept {
        constexpr double A = -0.75; // OpenCV INTER_CUBIC Catmull-Rom a = -0.75
        w4[0] = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
        w4[1] = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
        const double t1 = 1.0 - t;
        w4[2] = ((A + 2.0) * t1 - (A + 3.0)) * t1 * t1 + 1.0;
        w4[3] = 1.0 - w4[0] - w4[1] - w4[2];
    };
    double wx[4], wy[4];
    cub(tx, wx);
    cub(ty, wy);
    double acc = 0.0;
    for (int dy = -1; dy <= 2; ++dy) {
        const int rr = reflect_101(y0 + dy, h);
        const float* row = img + static_cast<size_t>(rr) * w;
        double rsum = 0.0;
        for (int dx = -1; dx <= 2; ++dx) {
            rsum += wx[dx + 1] * static_cast<double>(row[reflect_101(x0 + dx, w)]);
        }
        acc += wy[dy + 1] * rsum;
    }
    return acc;
}

inline double bilerp_zero_border(const double* img, int h, int w, double x, double y) noexcept {
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const double tx = x - static_cast<double>(x0);
    const double ty = y - static_cast<double>(y0);
    auto rd = [&](int r, int c) noexcept -> double {
        if (r < 0 || r >= h || c < 0 || c >= w) return 0.0;
        return img[static_cast<size_t>(r) * w + c];
    };
    return (1.0 - ty) * ((1.0 - tx) * rd(y0, x0) + tx * rd(y0, x0 + 1)) +
           ty * ((1.0 - tx) * rd(y0 + 1, x0) + tx * rd(y0 + 1, x0 + 1));
}

struct SubgridPreds {
    std::vector<double> bilinear;
    std::vector<double> wide_anis_only;
    std::vector<double> mixed;
    double w_global = 0.0;
    size_t peak_frame_stat_bytes = 0; // O(N) uses M*np*sizeof(Stats9); O(1) uses exact 0 per-frame stat bytes
};

// Reconstruct a same-color Bayer subgrid [y0_1x + ph_y : y1_1x : 2, x0_1x + ph_x : x1_1x : 2]
// from M aligned training frames (each H1 x W1) with 2x3 anchor->frame affine warps `mats2x3[m][6]`.
inline SubgridPreds reconstruct_bayer_subgrid_affine(
    const std::vector<const float*>& train_raw,
    const std::vector<const float*>& train_green,
    int H1, int W1,
    const std::vector<std::array<double, 6>>& mats2x3,
    int y0_1x, int y1_1x, int x0_1x, int x1_1x,
    int ph_y, int ph_x, double sig_g,
    RiskMode mode
) {
    SubgridPreds out;
    const int M = static_cast<int>(train_raw.size());
    const int qh = (y1_1x - (y0_1x + ph_y) + 1) / 2;
    const int qw = (x1_1x - (x0_1x + ph_x) + 1) / 2;
    if (M < 2 || qh <= 4 || qw <= 4) return out;
    const size_t np = static_cast<size_t>(qh) * static_cast<size_t>(qw);
    const int cph = (H1 - ph_y + 1) / 2;
    const int cpw = (W1 - ph_x + 1) / 2;

    std::vector<std::vector<float>> cp_planes(static_cast<size_t>(M),
        std::vector<float>(static_cast<size_t>(cph) * static_cast<size_t>(cpw), 0.0f));
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < cph; ++r) {
            const float* srow = train_raw[static_cast<size_t>(m)] + static_cast<size_t>(2 * r + ph_y) * W1;
            float* drow = cp_planes[static_cast<size_t>(m)].data() + static_cast<size_t>(r) * cpw;
            for (int c = 0; c < cpw; ++c) drow[c] = srow[2 * c + ph_x];
        }
    }

    std::vector<std::array<double, 4>> inv_lin(static_cast<size_t>(M));
    std::vector<std::array<double, 6>> inv_aff(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        const auto& a = mats2x3[static_cast<size_t>(m)];
        const double det = a[0] * a[4] - a[1] * a[3];
        const double id = (std::abs(det) > 1e-18) ? (1.0 / det) : 1.0;
        inv_lin[static_cast<size_t>(m)] = {a[4] * id, -a[1] * id, -a[3] * id, a[0] * id};
        const double b0 = inv_lin[static_cast<size_t>(m)][0], b1 = inv_lin[static_cast<size_t>(m)][1];
        const double b2 = inv_lin[static_cast<size_t>(m)][2], b3 = inv_lin[static_cast<size_t>(m)][3];
        inv_aff[static_cast<size_t>(m)] = {
            b0, b1, -(b0 * a[2] + b1 * a[5]),
            b2, b3, -(b2 * a[2] + b3 * a[5])
        };
    }

    std::vector<double> gstar(np, 0.0);
    for (int qr = 0; qr < qh; ++qr) {
        const double yy = static_cast<double>(y0_1x + ph_y + 2 * qr);
        for (int qc = 0; qc < qw; ++qc) {
            const double xx = static_cast<double>(x0_1x + ph_x + 2 * qc);
            double gsum = 0.0;
            for (int m = 0; m < M; ++m) {
                const auto& a = mats2x3[static_cast<size_t>(m)];
                const double xm = a[0] * xx + a[1] * yy + a[2];
                const double ym = a[3] * xx + a[4] * yy + a[5];
                gsum += bicubic_reflect101(train_green[static_cast<size_t>(m)], H1, W1, xm, ym);
            }
            gstar[static_cast<size_t>(qr) * qw + qc] = gsum / static_cast<double>(M);
        }
    }

    std::vector<double> sn(np), st(np), ridge(np), nx(np), ny(np);
    tensor_guarded_subgrid(gstar.data(), qh, qw, sig_g, sn.data(), st.data(), ridge.data(), nx.data(), ny.data());

    std::vector<Stats9> st_all(np);
    std::vector<double> lin_sum(np, 0.0);
    // O(N) mode stores per-frame stats; O(1) mode stores ONLY 2 fold accumulators (even & odd)!
    std::vector<std::vector<Stats9>> per_w;
    std::vector<std::vector<double>> per_lin;
    std::vector<Stats9> st_fold[2];
    std::vector<double> lin_fold[2];
    int cnt_fold[2] = {0, 0};

    if (mode == RiskMode::ON_LOO) {
        per_w.assign(static_cast<size_t>(M), std::vector<Stats9>(np));
        per_lin.assign(static_cast<size_t>(M), std::vector<double>(np, 0.0));
        out.peak_frame_stat_bytes = static_cast<size_t>(M) * np * (sizeof(Stats9) + sizeof(double));
    } else {
        st_fold[0].resize(np);
        st_fold[1].resize(np);
        lin_fold[0].assign(np, 0.0);
        lin_fold[1].assign(np, 0.0);
        out.peak_frame_stat_bytes = 0; // Strictly O(1) w.r.t. frame count M!
    }

    for (int m = 0; m < M; ++m) {
        const auto& a = mats2x3[static_cast<size_t>(m)];
        const auto& b_inv = inv_lin[static_cast<size_t>(m)];
        const float* cp = cp_planes[static_cast<size_t>(m)].data();
        const int fold = m & 1;
        if (mode == RiskMode::O1_2FOLD) ++cnt_fold[fold];

        for (int qr = 0; qr < qh; ++qr) {
            const double yy = static_cast<double>(y0_1x + ph_y + 2 * qr);
            for (int qc = 0; qc < qw; ++qc) {
                const double xx = static_cast<double>(x0_1x + ph_x + 2 * qc);
                const size_t i = static_cast<size_t>(qr) * qw + qc;
                const double xm = a[0] * xx + a[1] * yy + a[2];
                const double ym = a[3] * xx + a[4] * yy + a[5];
                const double rx = (xm - static_cast<double>(ph_x)) * 0.5;
                const double ry = (ym - static_cast<double>(ph_y)) * 0.5;
                const double l_val = bilerp_reflect101(cp, cph, cpw, rx, ry);

                const int ry_f = static_cast<int>(std::floor(ry));
                const int rx_f = static_cast<int>(std::floor(rx));
                const double inv_sn2 = 1.0 / (sn[i] * sn[i]);
                const double inv_st2 = 1.0 / (st[i] * st[i]);
                const double nxi = nx[i], nyi = ny[i];
                Stats9 sm{};
                for (int dy = -1; dy <= 2; ++dy) {
                    const int iy = heraw_geom::clamp_val(ry_f + dy, 0, cph - 1);
                    const double sy_off = static_cast<double>(2 * iy + ph_y) - ym;
                    const float* cprow = cp + static_cast<size_t>(iy) * cpw;
                    for (int dx = -1; dx <= 2; ++dx) {
                        const int ix = heraw_geom::clamp_val(rx_f + dx, 0, cpw - 1);
                        const double sx_off = static_cast<double>(2 * ix + ph_x) - xm;
                        const double px = b_inv[0] * sx_off + b_inv[1] * sy_off;
                        const double py = b_inv[2] * sx_off + b_inv[3] * sy_off;
                        const double pz = static_cast<double>(cprow[ix]);
                        const double dn = nxi * px + nyi * py;
                        const double dt = -nyi * px + nxi * py;
                        const double ww = std::exp(-0.5 * (dn * dn * inv_sn2 + dt * dt * inv_st2));
                        sm.s[0] += ww;
                        sm.s[1] += ww * px;
                        sm.s[2] += ww * py;
                        sm.s[3] += ww * pz;
                        sm.s[4] += ww * px * px;
                        sm.s[5] += ww * py * py;
                        sm.s[6] += ww * px * py;
                        sm.s[7] += ww * px * pz;
                        sm.s[8] += ww * py * pz;
                    }
                }
                st_all[i] += sm;
                lin_sum[i] += l_val;
                if (mode == RiskMode::ON_LOO) {
                    per_w[static_cast<size_t>(m)][i] = sm;
                    per_lin[static_cast<size_t>(m)][i] = l_val;
                } else {
                    st_fold[fold][i] += sm;
                    lin_fold[fold][i] += l_val;
                }
            }
        }
    }

    out.bilinear.resize(np);
    out.wide_anis_only.resize(np);
    for (size_t i = 0; i < np; ++i) {
        out.bilinear[i] = lin_sum[i] / static_cast<double>(M);
        out.wide_anis_only[i] = solve_from_stats9(st_all[i], ridge[i]);
    }

    std::vector<double> fw_fold[2], fn_fold[2];
    if (mode == RiskMode::O1_2FOLD) {
        for (int f = 0; f < 2; ++f) {
            fw_fold[f].resize(np);
            fn_fold[f].resize(np);
            const double inv_cnt = 1.0 / std::max(1, cnt_fold[f]);
            for (size_t i = 0; i < np; ++i) {
                fw_fold[f][i] = solve_from_stats9(st_fold[f][i], ridge[i]);
                fn_fold[f][i] = lin_fold[f][i] * inv_cnt;
            }
        }
    }

    std::vector<double> aa(np, 0.0), bb(np, 0.0), nmap(np, 0.0);
    std::vector<double> fw_pred(np), fn_pred(np);
    std::vector<double> dl2_grid(np), dlr_grid(np), inb_grid(np);

    for (int m = 0; m < M; ++m) {
        const double* fw_src = nullptr;
        const double* fn_src = nullptr;
        if (mode == RiskMode::ON_LOO) {
            const double inv_m1 = 1.0 / static_cast<double>(M - 1);
            for (size_t i = 0; i < np; ++i) {
                fw_pred[i] = solve_from_stats9(st_all[i] - per_w[static_cast<size_t>(m)][i], ridge[i]);
                fn_pred[i] = (lin_sum[i] - per_lin[static_cast<size_t>(m)][i]) * inv_m1;
            }
            fw_src = fw_pred.data();
            fn_src = fn_pred.data();
        } else {
            const int opp = 1 - (m & 1);
            fw_src = fw_fold[opp].data();
            fn_src = fn_fold[opp].data();
        }

        const auto& ia = inv_aff[static_cast<size_t>(m)];
        const float* raw_m = train_raw[static_cast<size_t>(m)];
        for (int qr = 0; qr < qh; ++qr) {
            const int yi = y0_1x + ph_y + 2 * qr;
            const double yy = static_cast<double>(yi);
            for (int qc = 0; qc < qw; ++qc) {
                const int xi = x0_1x + ph_x + 2 * qc;
                const double xx = static_cast<double>(xi);
                const size_t i = static_cast<size_t>(qr) * qw + qc;
                const double xa = ia[0] * xx + ia[1] * yy + ia[2];
                const double ya = ia[3] * xx + ia[4] * yy + ia[5];
                const double qxa = (xa - static_cast<double>(x0_1x + ph_x)) * 0.5;
                const double qya = (ya - static_cast<double>(y0_1x + ph_y)) * 0.5;
                if (qxa >= 1.0 && qya >= 1.0 && qxa < static_cast<double>(qw - 2) && qya < static_cast<double>(qh - 2)) {
                    const double fw_n = bilerp_zero_border(fw_src, qh, qw, qxa, qya);
                    const double fn_n = bilerp_zero_border(fn_src, qh, qw, qxa, qya);
                    const double dl = fn_n - fw_n;
                    const double obs = static_cast<double>(raw_m[static_cast<size_t>(yi) * W1 + xi]);
                    dl2_grid[i] = dl * dl;
                    dlr_grid[i] = dl * (obs - fw_n);
                    inb_grid[i] = 1.0;
                } else {
                    dl2_grid[i] = 0.0;
                    dlr_grid[i] = 0.0;
                    inb_grid[i] = 0.0;
                }
            }
        }

        const auto& a = mats2x3[static_cast<size_t>(m)];
        for (int qr = 0; qr < qh; ++qr) {
            const double yy = static_cast<double>(y0_1x + ph_y + 2 * qr);
            for (int qc = 0; qc < qw; ++qc) {
                const double xx = static_cast<double>(x0_1x + ph_x + 2 * qc);
                const size_t i = static_cast<size_t>(qr) * qw + qc;
                const double xm = a[0] * xx + a[1] * yy + a[2];
                const double ym = a[3] * xx + a[4] * yy + a[5];
                const double qx = (xm - static_cast<double>(x0_1x + ph_x)) * 0.5;
                const double qy = (ym - static_cast<double>(y0_1x + ph_y)) * 0.5;
                aa[i] += bilerp_zero_border(dl2_grid.data(), qh, qw, qx, qy);
                bb[i] += bilerp_zero_border(dlr_grid.data(), qh, qw, qx, qy);
                nmap[i] += bilerp_zero_border(inb_grid.data(), qh, qw, qx, qy);
            }
        }
    }

    double sum_a = 0.0, sum_b = 0.0, sum_nm = 0.0;
    for (size_t i = 0; i < np; ++i) {
        sum_a += aa[i];
        sum_b += bb[i];
        sum_nm += nmap[i];
    }
    const double ag = (sum_a > 0.0) ? heraw_geom::clamp_val(sum_b / sum_a, 0.0, 1.0) : 0.0;
    out.w_global = ag;
    std::vector<double> a_s(np), b_s(np), nm_s(np);
    gaussian_filter_reflect_2d(aa.data(), qh, qw, 6.0, a_s.data());
    gaussian_filter_reflect_2d(bb.data(), qh, qw, 6.0, b_s.data());
    gaussian_filter_reflect_2d(nmap.data(), qh, qw, 6.0, nm_s.data());

    const double prior_scale = 0.10 * sum_a / std::max(1.0, sum_nm);
    out.mixed.resize(np);
    for (size_t i = 0; i < np; ++i) {
        const double pr = prior_scale * nm_s[i];
        const double den = a_s[i] + pr;
        const double w = heraw_geom::clamp_val((den > 0.0) ? ((b_s[i] + pr * ag) / den) : ag, 0.0, 1.0);
        out.mixed[i] = out.wide_anis_only[i] + w * (out.bilinear[i] - out.wide_anis_only[i]);
    }
    return out;
}

// Production flow-based Direct-Joint-1x same-color risk router for 1x Bayer bursts (N >= 4).
// Uses O(1)-memory Even/Odd 2-fold cross-prediction in low-mem/stripe mode and O(N) LOO in resident mode.
template<class Rows>
inline void ordered_gaussian(const double* src,int h,int w,double sigma,double* dst,Rows&& rows) {
    const int rad=std::max(1,int(4.*sigma+.5));
    std::vector<double> kw(2*rad+1);
    const double inv2s2=.5/(sigma*sigma);
    double norm=0.;
    for(int d=-rad;d<=rad;++d){kw[d+rad]=std::exp(-static_cast<double>(d*d)*inv2s2);norm+=kw[d+rad];}
    for(auto& k:kw)k/=norm;
    std::vector<double> tmp(size_t(h)*w);
    rows(h,[&](int lo,int hi,int){
        for(int y=lo;y<hi;++y){
            const double* s=src+size_t(y)*w; double* t=tmp.data()+size_t(y)*w;
            const int l=std::min(w,rad),r=std::max(l,w-rad);
            auto fringe=[&](int x){
                double a=0.;for(int d=-rad;d<=rad;++d)a+=kw[d+rad]*s[reflect_half_sym(x+d,w)];t[x]=a;
            };
            for(int x=0;x<l;++x)fringe(x);
            int i=l;
#if defined(__aarch64__)
            for(;i+8<=r;i+=8){
                float64x2_t t0{},t1{},t2{},t3{};
                for(int d=-rad;d<=rad;d++){const double k=kw[d+rad];const double* o=s+i+d;
                    t0=vfmaq_n_f64(t0,vld1q_f64(o),k);t1=vfmaq_n_f64(t1,vld1q_f64(o+2),k);
                    t2=vfmaq_n_f64(t2,vld1q_f64(o+4),k);t3=vfmaq_n_f64(t3,vld1q_f64(o+6),k);}
                vst1q_f64(t+i,t0);vst1q_f64(t+i+2,t1);vst1q_f64(t+i+4,t2);vst1q_f64(t+i+6,t3);
            }
#endif
            for(;i<r;i++){double acc=0.;for(int d=-rad;d<=rad;d++)acc+=kw[d+rad]*s[i+d];t[i]=acc;}
            for(int x=r;x<w;++x)fringe(x);
        }
    });
    rows(h,[&](int lo,int hi,int){
        for(int y=lo;y<hi;++y){
            double* t=dst+size_t(y)*w;int i=0;
#if defined(__aarch64__)
            const double* rr[81];
            if(rad<=40){for(int d=-rad;d<=rad;d++)rr[d+rad]=tmp.data()+size_t(reflect_half_sym(y+d,h))*w;
            for(;i+8<=w;i+=8){float64x2_t t0{},t1{},t2{},t3{};
                for(int k=0;k<=2*rad;k++){const double* o=rr[k]+i;const double v=kw[k];
                    t0=vfmaq_n_f64(t0,vld1q_f64(o),v);t1=vfmaq_n_f64(t1,vld1q_f64(o+2),v);
                    t2=vfmaq_n_f64(t2,vld1q_f64(o+4),v);t3=vfmaq_n_f64(t3,vld1q_f64(o+6),v);}
                vst1q_f64(t+i,t0);vst1q_f64(t+i+2,t1);vst1q_f64(t+i+4,t2);vst1q_f64(t+i+6,t3);
            }}
#endif
            for(;i<w;i++){double v=0.;for(int d=-rad;d<=rad;d++)v+=kw[d+rad]*tmp[size_t(reflect_half_sym(y+d,h))*w+i];t[i]=v;}
        }
    });
}
template<class Rows>
inline void fast_gaussian_f32(const float* src,int h,int w,double sigma,float* dst,Rows&& rows) {
    const int rad=std::max(1,int(4.*sigma+.5));
    std::vector<float> kw(size_t(rad+1));
    const double inv2s2=.5/(sigma*sigma);
    double norm=1.0;
    kw[0]=1.0f;
    for(int d=1;d<=rad;++d){const double v=std::exp(-double(d*d)*inv2s2);kw[size_t(d)]=float(v);norm+=2.0*v;}
    const float inv_n=float(1.0/norm);
    for(auto& k:kw)k*=inv_n;
    std::vector<float> tmp(size_t(h)*size_t(w));
    const float k0=kw[0];
    rows(h,[&](int lo,int hi,int){
        for(int y=lo;y<hi;++y){
            const float* __restrict s=src+size_t(y)*size_t(w);
            float* __restrict t=tmp.data()+size_t(y)*size_t(w);
            const int l=std::min(w,rad),r=std::max(l,w-rad);
            auto fringe=[&](int x){
                float a=k0*s[x];
                for(int d=1;d<=rad;++d)a=std::fma(kw[size_t(d)],s[reflect_half_sym(x-d,w)]+s[reflect_half_sym(x+d,w)],a);
                t[x]=a;
            };
            for(int x=0;x<l;++x)fringe(x);
            int i=l;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for(;i+16<=r;i+=16){
                float32x4_t t0=vmulq_n_f32(vld1q_f32(s+i),k0);
                float32x4_t t1=vmulq_n_f32(vld1q_f32(s+i+4),k0);
                float32x4_t t2=vmulq_n_f32(vld1q_f32(s+i+8),k0);
                float32x4_t t3=vmulq_n_f32(vld1q_f32(s+i+12),k0);
                for(int d=1;d<=rad;++d){
                    const float kd=kw[size_t(d)];
                    const float* sm=s+i-d; const float* sp=s+i+d;
                    t0=vfmaq_n_f32(t0,vaddq_f32(vld1q_f32(sm),vld1q_f32(sp)),kd);
                    t1=vfmaq_n_f32(t1,vaddq_f32(vld1q_f32(sm+4),vld1q_f32(sp+4)),kd);
                    t2=vfmaq_n_f32(t2,vaddq_f32(vld1q_f32(sm+8),vld1q_f32(sp+8)),kd);
                    t3=vfmaq_n_f32(t3,vaddq_f32(vld1q_f32(sm+12),vld1q_f32(sp+12)),kd);
                }
                vst1q_f32(t+i,t0);vst1q_f32(t+i+4,t1);vst1q_f32(t+i+8,t2);vst1q_f32(t+i+12,t3);
            }
#endif
            for(;i<r;++i){
                float a=k0*s[i];
                for(int d=1;d<=rad;++d)a=std::fma(kw[size_t(d)],s[i-d]+s[i+d],a);
                t[i]=a;
            }
            for(int x=r;x<w;++x)fringe(x);
        }
    });
    rows(h,[&](int lo,int hi,int){
        std::vector<const float*> rm(size_t(rad+1)),rp(size_t(rad+1));
        for(int y=lo;y<hi;++y){
            const float* __restrict rc=tmp.data()+size_t(y)*size_t(w);
            float* __restrict t=dst+size_t(y)*size_t(w);
            for(int d=1;d<=rad;++d){
                rm[size_t(d)]=tmp.data()+size_t(reflect_half_sym(y-d,h))*size_t(w);
                rp[size_t(d)]=tmp.data()+size_t(reflect_half_sym(y+d,h))*size_t(w);
            }
            int i=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for(;i+16<=w;i+=16){
                float32x4_t t0=vmulq_n_f32(vld1q_f32(rc+i),k0);
                float32x4_t t1=vmulq_n_f32(vld1q_f32(rc+i+4),k0);
                float32x4_t t2=vmulq_n_f32(vld1q_f32(rc+i+8),k0);
                float32x4_t t3=vmulq_n_f32(vld1q_f32(rc+i+12),k0);
                for(int d=1;d<=rad;++d){
                    const float kd=kw[size_t(d)];
                    const float* am=rm[size_t(d)]+i; const float* ap=rp[size_t(d)]+i;
                    t0=vfmaq_n_f32(t0,vaddq_f32(vld1q_f32(am),vld1q_f32(ap)),kd);
                    t1=vfmaq_n_f32(t1,vaddq_f32(vld1q_f32(am+4),vld1q_f32(ap+4)),kd);
                    t2=vfmaq_n_f32(t2,vaddq_f32(vld1q_f32(am+8),vld1q_f32(ap+8)),kd);
                    t3=vfmaq_n_f32(t3,vaddq_f32(vld1q_f32(am+12),vld1q_f32(ap+12)),kd);
                }
                vst1q_f32(t+i,t0);vst1q_f32(t+i+4,t1);vst1q_f32(t+i+8,t2);vst1q_f32(t+i+12,t3);
            }
#endif
            for(;i<w;++i){
                float a=k0*rc[i];
                for(int d=1;d<=rad;++d)a=std::fma(kw[size_t(d)],rm[size_t(d)][i]+rp[size_t(d)][i],a);
                t[i]=a;
            }
        }
    });
}

template<class Rows>
inline void ordered_tensor(
    const double* gstar, int qh, int qw, double sig,
    double* out_sn, double* out_st, double* out_ridge, double* out_nx, double* out_ny,
    double* out_e, double pg_gain_eff, Rows&& rows, bool gate_only=false
) {
    const size_t np = static_cast<size_t>(qh) * static_cast<size_t>(qw);
    std::vector<double> g_sm(np, 0.0), gx2(np, 0.0), gy2(np, 0.0), gxy(gate_only?0:np);
    std::vector<double> xx(np, 0.0), yy(np, 0.0), xy(gate_only?0:np);
    ordered_gaussian(gstar, qh, qw, 0.75, g_sm.data(),rows);
    rows(qh,[&](int r0,int r1,int){for (int r=r0;r<r1;++r){
        for (int c = 0; c < qw; ++c) {
            double gy = 0.0, gx = 0.0;
            if (qh >= 2) {
                if (r == 0) gy = (g_sm[static_cast<size_t>(1) * qw + c] - g_sm[c]) * 0.5;
                else if (r == qh - 1) gy = (g_sm[static_cast<size_t>(qh - 1) * qw + c] - g_sm[static_cast<size_t>(qh - 2) * qw + c]) * 0.5;
                else gy = (g_sm[static_cast<size_t>(r + 1) * qw + c] - g_sm[static_cast<size_t>(r - 1) * qw + c]) * 0.25;
            }
            if (qw >= 2) {
                if (c == 0) gx = (g_sm[static_cast<size_t>(r) * qw + 1] - g_sm[static_cast<size_t>(r) * qw]) * 0.5;
                else if (c == qw - 1) gx = (g_sm[static_cast<size_t>(r) * qw + qw - 1] - g_sm[static_cast<size_t>(r) * qw + qw - 2]) * 0.5;
                else gx = (g_sm[static_cast<size_t>(r) * qw + c + 1] - g_sm[static_cast<size_t>(r) * qw + c - 1]) * 0.25;
            }
            const size_t i = static_cast<size_t>(r) * qw + c;
            gx2[i] = gx * gx;
            gy2[i] = gy * gy;
            if(!gate_only)gxy[i] = gx * gy;
        }
    }
    });
    ordered_gaussian(gx2.data(), qh, qw, 1.0, xx.data(),rows);
    ordered_gaussian(gy2.data(), qh, qw, 1.0, yy.data(),rows);
    if(!gate_only)ordered_gaussian(gxy.data(), qh, qw, 1.0, xy.data(),rows);

    const double sig2_base = sig * sig;
    rows(qh,[&](int r0,int r1,int){for(size_t i=size_t(r0)*qw;i<size_t(r1)*qw;++i){
        const double k = 0.25 * std::max(0.0, sig2_base + pg_gain_eff * std::max(0.0, g_sm[i]));
        const double tr = xx[i] + yy[i];
        if(gate_only) {
            const double den=tr+4.0*k;out_e[i]=(den>0.)?(tr/den):0.;continue;
        }
        const double delta = std::hypot(xx[i] - yy[i], 2.0 * xy[i]);
        const double theta = 0.5 * std::atan2(2.0 * xy[i], xx[i] - yy[i]);
        const double d_e = tr + 4.0 * k;
        const double d_c = tr + 2.0 * k;
        const double e = (d_e > 0.0) ? (tr / d_e) : 0.0;
        const double c = (d_c > 0.0) ? (delta / d_c) : 0.0;
        out_sn[i] = 2.30 * (1.0 - e) + (1.10 - 0.45 * c) * e;
        out_st[i] = 2.30 * (1.0 - e) + (1.40 + 0.85 * c) * e;
        out_ridge[i] = 0.35 * (1.0 - e) + 0.015 * e;
        out_nx[i] = std::cos(theta);
        out_ny[i] = std::sin(theta);
        if (out_e) out_e[i] = e;
    }});
}


inline size_t apply_bayer_1x_flow_router(
    float* rgb_1x, int H1, int W1,
    const uint8_t cfa6x6[6][6],
    const std::vector<std::vector<float>>& frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    float sig_g, float sat_lim,
    RiskMode mode,
    double* out_mean_w = nullptr,
    int req_threads = 0,
    float pg_gain_eff = 0.0f, bool allow_certificate = false
) {
    const int N = static_cast<int>(frames.size());
    const int Hh = H1 / 2, Wh = W1 / 2;
    if (!rgb_1x || N < 4 || Hh < 8 || Wh < 8) return 0;

    int ph_r_y = -1, ph_r_x = -1, ph_b_y = -1, ph_b_x = -1;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
            if (cfa6x6[r][c] == 0u) { ph_r_y = r; ph_r_x = c; }
            if (cfa6x6[r][c] == 2u) { ph_b_y = r; ph_b_x = c; }
        }
    }
    if (ph_r_y < 0 || ph_b_y < 0) return 0;

    const int hw_t = static_cast<int>(std::max(1u, std::min(16u, hqp::Thread::hardware_concurrency())));
    const int nt = (req_threads > 0) ? std::min(16, req_threads) : hw_t;
    auto par_rows_local = [nt](int total_rows, auto&& fn) {
        if (nt <= 1 || total_rows < 32) {
            fn(0, total_rows, 0);
            return;
        }
        const int eff_t = std::min(nt, (total_rows + 15) / 16);
        std::vector<hqp::Thread> workers;
        workers.reserve(static_cast<size_t>(eff_t - 1));
        for (int t = 1; t < eff_t; ++t) {
            const int r0 = (total_rows * t) / eff_t;
            const int r1 = (total_rows * (t + 1)) / eff_t;
            workers.emplace_back([r0, r1, t, &fn]() { fn(r0, r1, t); });
        }
        fn(0, total_rows / eff_t, 0);
        for (auto& th : workers) th.join();
    };
    auto fast_exp_neg_f64 = [](double x) noexcept -> double {
        const float xf = -static_cast<float>(heraw_geom::clamp_val(x, 0.0, 40.0));
        const int k = static_cast<int>(xf * 1.4426950408889634f - 0.5f);
        const float kf = static_cast<float>(k);
        const float r = (xf - kf * 0.693145751953125f) - kf * 1.4286067653301870e-6f;
        float p = 0.00138888889f;
        p = p * r + 0.00833333333f;
        p = p * r + 0.0416666667f;
        p = p * r + 0.166666667f;
        p = p * r + 0.5f;
        p = p * r + 1.0f;
        p = p * r + 1.0f;
        const uint32_t ebits = static_cast<uint32_t>(127 + k) << 23;
        float scale = 0.0f;
        std::memcpy(&scale, &ebits, sizeof(scale));
        return static_cast<double>(p * scale);
    };

    auto sample_flow_1x = [&](int n, float y1, float x1, float& out_dy, float& out_dx, float& out_mw) noexcept {
        if (n == 0 || flows_fy[static_cast<size_t>(n)].empty()) {
            out_dy = 0.0f; out_dx = 0.0f; out_mw = 1.0f;
            return;
        }
        const float hy = heraw_geom::clamp_val(0.5f * y1, 0.0f, static_cast<float>(Hh - 1));
        const float hx = heraw_geom::clamp_val(0.5f * x1, 0.0f, static_cast<float>(Wh - 1));
        const int x0 = int(hx), y0 = int(hy);
        const float tx = hx - float(x0), ty = hy - float(y0);
        const float tx0 = 1.0f - tx, ty0 = 1.0f - ty;
        const int rx0 = reflect_101(x0, Wh), rx1 = reflect_101(x0 + 1, Wh);
        const int ry0 = reflect_101(y0, Hh), ry1 = reflect_101(y0 + 1, Hh);
        const size_t i00 = size_t(ry0) * size_t(Wh) + size_t(rx0);
        const size_t i01 = size_t(ry0) * size_t(Wh) + size_t(rx1);
        const size_t i10 = size_t(ry1) * size_t(Wh) + size_t(rx0);
        const size_t i11 = size_t(ry1) * size_t(Wh) + size_t(rx1);
        const float w00 = ty0 * tx0, w01 = ty0 * tx, w10 = ty * tx0, w11 = ty * tx;
        const float* py = flows_fy[size_t(n)].data();
        const float* px = flows_fx[size_t(n)].data();
        out_dy = 2.0f * (w00 * py[i00] + w01 * py[i01] + w10 * py[i10] + w11 * py[i11]);
        out_dx = 2.0f * (w00 * px[i00] + w01 * px[i01] + w10 * px[i10] + w11 * px[i11]);
        if (mw_half[size_t(n)].empty()) out_mw = 1.0f;
        else {
            const float* pm = mw_half[size_t(n)].data();
            out_mw = heraw_geom::clamp_val(w00 * pm[i00] + w01 * pm[i01] + w10 * pm[i10] + w11 * pm[i11], 0.0f, 1.0f);
        }
    };

    const int phases[2][3] = {{0, ph_r_y, ph_r_x}, {2, ph_b_y, ph_b_x}};
    double w_acc = 0.0;
    int w_cnt = 0;
    size_t updated_sites = 0;

    double max_flow=0.;bool finite_flow=true,omitted_global_diagnostic=false;
    if(allow_certificate) for(size_t n=1;n<frames.size();++n){
        if(n>=flows_fy.size() || flows_fy[n].empty())continue;
        if(n>=flows_fx.size()){finite_flow=false;break;}
        for(const auto* f:{&flows_fy[n],&flows_fx[n]})for(float z:*f){
            if(!std::isfinite(z))finite_flow=false;else max_flow=std::max(max_flow,std::fabs(double(z)));
        }
    }
    finite_flow=finite_flow && max_flow<=double(std::max(H1,W1)) && max_flow<(1<<24);
    for (int ci = 0; ci < 2; ++ci) {
        const int ch = phases[ci][0], phy = phases[ci][1], phx = phases[ci][2];
        const int fullh = (H1 - phy) / 2;
        const int fullw = (W1 - phx) / 2;
        if (fullh < 8 || fullw < 8) continue;
        struct Rect { int y,x,h,w; };
        constexpr int ts=64;
        const int bys=(fullh+ts-1)/ts,bxs=(fullw+ts-1)/ts;
        std::vector<Rect> boxes;
        int halo=0;
        bool sparse=false;
        if(size_t(fullh)*fullw>=65536 && allow_certificate && finite_flow) {
            // In Bayer-phase coordinates: low pass r6 + risk r40, two bilinear
            // warps, donor sampling, then tensor r4+1+r3. Clip only at sensor edges.
            halo=60+3*int(std::ceil(max_flow));
            std::vector<double> guide(size_t(fullh)*fullw),trace_gate(guide.size());
            par_rows_local(fullh,[&](int lo,int hi,int){
                for(int y=lo;y<hi;++y)for(int x=0;x<fullw;++x)
                    guide[size_t(y)*fullw+x]=rgb_1x[(size_t(2*y+phy)*W1+2*x+phx)*3+1];
            });
            ordered_tensor(guide.data(),fullh,fullw,std::max(1.e-6,double(sig_g)),
                nullptr,nullptr,nullptr,nullptr,nullptr,trace_gate.data(),std::max(0.,double(pg_gain_eff)),
                par_rows_local,true);
            size_t padded_work=0;
            for(int ty=0;ty<bys;++ty)for(int tx=0;tx<bxs;++tx){
                // Tight bounding box of all possibly writing sites in this disjoint tile.
                int y0=fullh,x0=fullw,y1=0,x1=0;
                for(int y=ty*ts;y<std::min(fullh,(ty+1)*ts);++y)for(int x=tx*ts;x<std::min(fullw,(tx+1)*ts);++x){
                    const size_t i=size_t(y)*fullw+x;
                    const double s=heraw_geom::clamp_val((trace_gate[i]-.20)/.35,0.,1.);
                    if(.65*(s*s*(3.-2.*s))<=1.e-4 ||
                       rgb_1x[(size_t(2*y+phy)*W1+2*x+phx)*3+ch]>=0.88f*sat_lim)continue;
                    y0=std::min(y0,y);x0=std::min(x0,x);y1=std::max(y1,y+1);x1=std::max(x1,x+1);
                }
                if(y1>y0){
                    boxes.push_back({y0,x0,y1-y0,x1-x0});
                    padded_work+=size_t(std::min(fullh,y1+halo)-std::max(0,y0-halo))*
                                       (std::min(fullw,x1+halo)-std::max(0,x0-halo));
                }
            }
            sparse=padded_work<size_t(fullh)*fullw/2;
        }
        if(!sparse){boxes={{0,0,fullh,fullw}};halo=0;}
        if(sparse) omitted_global_diagnostic=true;
        struct Partial { size_t changed=0; double w=0.; };
        std::vector<Partial> partial(boxes.size());
        // Adjacent output boxes may overlap each other's halo. Read the channel
        // from the same immutable Stage-5 snapshot; commits touch disjoint cores.
        std::vector<float> source_ch;
        if(sparse && !boxes.empty()){
            source_ch.resize(size_t(fullh)*fullw);
            par_rows_local(fullh,[&](int lo,int hi,int){for(int y=lo;y<hi;++y)for(int x=0;x<fullw;++x)
                source_ch[size_t(y)*fullw+x]=rgb_1x[(size_t(2*y+phy)*W1+2*x+phx)*3+ch];
            });
        }
        auto each_box=[&](int id) {
        const auto box=boxes[id]; const int oy=std::max(0,box.y-halo),ox=std::max(0,box.x-halo);
        const int qh=std::min(fullh,box.y+box.h+halo)-oy,qw=std::min(fullw,box.x+box.w+halo)-ox;
        auto rows=[&](int h,auto&& fn){if(sparse)fn(0,h,0);else par_rows_local(h,fn);};

        const size_t np = static_cast<size_t>(qh) * static_cast<size_t>(qw);

        std::vector<double> gstar(np, 0.0);
        for (int qr = 0; qr < qh; ++qr) {
            const int yi = 2 * (qr+oy) + phy;
            for (int qc = 0; qc < qw; ++qc) {
                const int xi = 2 * (qc+ox) + phx;
                gstar[static_cast<size_t>(qr) * qw + qc] = static_cast<double>(rgb_1x[(static_cast<size_t>(yi) * W1 + xi) * 3 + 1]);
            }
        }
        std::vector<double> sn(np), st(np), ridge(np), nx(np), ny(np), e_map(np);
        ordered_tensor(gstar.data(), qh, qw, std::max(1e-6, static_cast<double>(sig_g)),
                               sn.data(), st.data(), ridge.data(), nx.data(), ny.data(), e_map.data(),
                               std::max(0.0, static_cast<double>(pg_gain_eff)),rows);

        auto extract_subplane = [&](int n, std::vector<float>& dst) {
            dst.resize(np);
            rows(qh, [&](int r0, int r1, int) {
                for (int qr = r0; qr < r1; ++qr) {
                    const float* srow = frames[static_cast<size_t>(n)].data() + static_cast<size_t>(2 * (qr+oy) + phy) * W1;
                    float* drow = dst.data() + static_cast<size_t>(qr) * qw;
                    for (int qc = 0; qc < qw; ++qc) drow[qc] = srow[2 * (qc+ox) + phx];
                }
            });
        };
        std::vector<float> cp0, cp_cur;
        extract_subplane(0, cp0);

        std::vector<Stats9> st_all;
        std::vector<double> lin_sum, mw_sum(np, 0.0);
        std::vector<std::vector<Stats9>> per_w;
        std::vector<std::vector<double>> per_lin, per_mw;
        std::vector<Stats9> st_fold[2];
        std::vector<double> lin_fold[2], mw_fold[2];
        std::vector<double> f_wide(np), f_bil(np);std::vector<double> fw_fold[2],fn_fold[2];
        const bool streaming=!sparse && mode==RiskMode::ON_LOO;
        std::vector<std::vector<float>> hist_w,hist_n;
        if(streaming){
            hist_w.resize(N);hist_n.resize(N);
            for(int f=1;f<N;++f){hist_w[f].resize(np);hist_n[f].resize(np);}
            rows(qh,[&](int r0,int r1,int){
                constexpr int B=64;
                std::vector<Stats9> saved(size_t(N)*B);
                std::vector<double> lin(size_t(N)*B),mass(size_t(N)*B);
                for(int qr=r0;qr<r1;++qr)for(int off=0;off<qw;off+=B){
                    Stats9 all[B]{};double ls[B]{},ms[B]{};
                    const int len=std::min(B,qw-off);const float yy=float(2*(qr+oy)+phy);
                    std::fill(saved.begin(),saved.end(),Stats9{});std::fill(lin.begin(),lin.end(),0.);std::fill(mass.begin(),mass.end(),0.);
                    struct RowGeom {double x=INFINITY,y=INFINITY;double w[16],px[4],py[4];int ix[4],iy[4];};
                    RowGeom geom[B];
                    for(int n=1;n<N;++n){
                        const float* cp=frames[n].data();
                        int pt=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        for(;pt+4<=len;pt+=4){
                            const size_t first=size_t(qr)*qw+off+pt;
                            int ix[4],iy[4];
                            alignas(16) float xms[4],yms[4],wts[4],ivals[4],jvals[4],uxs[4],uys[4];
                            double ml[4];bool pass[4],ordered=true;int active=0;
                            for(int l=0;l<4;l++){
                                int qc=off+pt+l;float xx=float(2*(qc+ox)+phx),dy,dx,mw;sample_flow_1x(n,yy,xx,dy,dx,mw);
                                if(!std::isfinite(dy)||!std::isfinite(dx)||!std::isfinite(mw)){ordered=false;break;}
                                const float xm=xx+dx,ym=yy+dy;xms[l]=xm;yms[l]=ym;wts[l]=mw;const size_t i=first+l;
                                const double px=(double(xm)-double(phx))*.5-ox,py=(double(ym)-double(phy))*.5-oy;
                                ix[l]=int(std::floor(px));iy[l]=int(std::floor(py));
                                int x0=reflect_101(ix[l],qw),x1=reflect_101(ix[l]+1,qw),y0=reflect_101(iy[l],qh),y1=reflect_101(iy[l]+1,qh);
                                auto obs=[&](int y,int x){return double(cp[size_t(2*(y+oy)+phy)*W1+2*(x+ox)+phx]);};
                                double tx=px-ix[l],ty=py-iy[l];
                                ml[l]=(1.-ty)*((1.-tx)*obs(y0,x0)+tx*obs(y0,x1))+ty*((1.-tx)*obs(y1,x0)+tx*obs(y1,x1));
                                pass[l]=mw>=.2f&&ml[l]<double(sat_lim);active+=int(pass[l]);
                                ivals[l]=float(1./(sn[i]*sn[i]));jvals[l]=float(1./(st[i]*st[i]));uxs[l]=float(nx[i]);uys[l]=float(ny[i]);
                                if(!std::isfinite(ml[l]+ivals[l]+jvals[l]+uxs[l]+uys[l])){ordered=false;break;}
                            }
                            if(!ordered)break;
                            if(!active)continue;
                            using F=float32x4_t;
                            F sm[9]{};
                            const F nx4=vld1q_f32(uxs),ny4=vld1q_f32(uys),wm4=vld1q_f32(wts);
                            const F sn4=vld1q_f32(ivals),st4=vld1q_f32(jvals);
                            F pxv[4],pyv[4];int cols[4][4],ys[4][4];
                            for(int d=0;d<4;d++){
                                alignas(16) float pxf[4],pyf[4];
                                for(int l=0;l<4;l++){
                                    cols[d][l]=std::clamp(ix[l]+d-1,0,qw-1);ys[d][l]=std::clamp(iy[l]+d-1,0,qh-1);
                                    pxf[l]=float(2*(cols[d][l]+ox)+phx)-xms[l];
                                    pyf[l]=float(2*(ys[d][l]+oy)+phy)-yms[l];
                                }
                                pxv[d]=vld1q_f32(pxf);pyv[d]=vld1q_f32(pyf);
                            }
                            const F vzero=vdupq_n_f32(0.f),v40=vdupq_n_f32(40.f);
                            const F c0=vdupq_n_f32(0.00138888889f),c1=vdupq_n_f32(0.00833333333f),c2=vdupq_n_f32(0.0416666667f);
                            const F c3=vdupq_n_f32(0.166666667f),c4=vdupq_n_f32(0.5f),c5=vdupq_n_f32(1.0f);
                            for(int r=0;r<4;r++){
                                const F y=pyv[r];
                                const F ny_y=vmulq_f32(ny4,y),nx_y=vmulq_f32(nx4,y);
                                const float* rptrs[4]={
                                    cp+size_t(2*(ys[r][0]+oy)+phy)*W1+2*ox+phx,
                                    cp+size_t(2*(ys[r][1]+oy)+phy)*W1+2*ox+phx,
                                    cp+size_t(2*(ys[r][2]+oy)+phy)*W1+2*ox+phx,
                                    cp+size_t(2*(ys[r][3]+oy)+phy)*W1+2*ox+phx};
                                for(int c=0;c<4;c++){
                                    const F x=pxv[c];
                                    const F dn=vfmaq_f32(ny_y,nx4,x),dt=vfmsq_f32(nx_y,ny4,x);
                                    const F ev=vmaxq_f32(vzero,vminq_f32(v40,vmulq_n_f32(vfmaq_f32(vmulq_f32(vmulq_f32(dt,dt),st4),vmulq_f32(dn,dn),sn4),0.5f)));
                                    const F xf=vnegq_f32(ev);
                                    const int32x4_t ki=vcvtq_s32_f32(vfmaq_n_f32(vdupq_n_f32(-0.5f),xf,1.4426950408889634f));
                                    const F kf=vcvtq_f32_s32(ki);
                                    const F z=vfmsq_n_f32(vfmsq_n_f32(xf,kf,0.693145751953125f),kf,1.4286067653301870e-6f);
                                    F pp=vfmaq_f32(c1,c0,z);pp=vfmaq_f32(c2,pp,z);pp=vfmaq_f32(c3,pp,z);
                                    pp=vfmaq_f32(c4,pp,z);pp=vfmaq_f32(c5,pp,z);pp=vfmaq_f32(c5,pp,z);
                                    pp=vmulq_f32(pp,vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(ki,vdupq_n_s32(127))),23)));
                                    const F wt=vmulq_f32(wm4,pp);
                                    const F val={rptrs[0][2*cols[c][0]],rptrs[1][2*cols[c][1]],rptrs[2][2*cols[c][2]],rptrs[3][2*cols[c][3]]};
                                    const F wx=vmulq_f32(wt,x),wy=vmulq_f32(wt,y);
                                    sm[0]=vaddq_f32(sm[0],wt);
                                    sm[1]=vfmaq_f32(sm[1],wt,x);sm[2]=vfmaq_f32(sm[2],wt,y);sm[3]=vfmaq_f32(sm[3],wt,val);
                                    sm[4]=vfmaq_f32(sm[4],wx,x);sm[5]=vfmaq_f32(sm[5],wy,y);sm[6]=vfmaq_f32(sm[6],wx,y);
                                    sm[7]=vfmaq_f32(sm[7],wx,val);sm[8]=vfmaq_f32(sm[8],wy,val);
                                }
                            }
                            alignas(16) float sm_out[9][4];
                            for(int m=0;m<9;++m)vst1q_f32(sm_out[m],sm[m]);
                            for(int l=0;l<4;l++)if(pass[l]){Stats9 v;for(int m=0;m<9;m++)v.s[m]=double(sm_out[m][l]);int t=pt+l;
                                all[t]+=v;ls[t]+=double(wts[l])*ml[l];ms[t]+=double(wts[l]);saved[n*B+t]=v;lin[n*B+t]=double(wts[l])*ml[l];mass[n*B+t]=double(wts[l]);}
                        }
#endif
                        for(int t=pt;t<len;++t){const int qc=off+t;
                            const size_t i=size_t(qr)*qw+qc;const float xx=float(2*(qc+ox)+phx);
                        float dy = 0.0f, dx = 0.0f, mw = 1.0f;
                        sample_flow_1x(n, yy, xx, dy, dx, mw);
                        if (mw < 0.20f) continue;
                        const double xm = static_cast<double>(xx + dx);
                        const double ym = static_cast<double>(yy + dy);
                        const double rx = (xm - static_cast<double>(phx)) * 0.5-ox;
                        const double ry = (ym - static_cast<double>(phy)) * 0.5-oy;
                        const int ix0=int(std::floor(rx)),iy0=int(std::floor(ry));const double tx=rx-ix0,ty=ry-iy0;
                        const int x0=reflect_101(ix0,qw),x1=reflect_101(ix0+1,qw),y0=reflect_101(iy0,qh),y1=reflect_101(iy0+1,qh);
                        auto obs=[&](int r,int c){return double(cp[size_t(2*(r+oy)+phy)*W1+2*(c+ox)+phx]);};
                        const double l_val=(1.-ty)*((1.-tx)*obs(y0,x0)+tx*obs(y0,x1))+ty*((1.-tx)*obs(y1,x0)+tx*obs(y1,x1));
                        if (l_val >= static_cast<double>(sat_lim)) continue;

                        auto& g=geom[t];
                        if(xm!=g.x||ym!=g.y){
                            g.x=xm;g.y=ym;const int ry_f=int(std::floor(ry)),rx_f=int(std::floor(rx));
                            const double isn=1./(sn[i]*sn[i]),ist=1./(st[i]*st[i]),u=nx[i],v=ny[i];
                            for(int d=0;d<4;d++){
                                g.ix[d]=heraw_geom::clamp_val(rx_f+d-1,0,qw-1);g.iy[d]=heraw_geom::clamp_val(ry_f+d-1,0,qh-1);
                                g.px[d]=double(2*(g.ix[d]+ox)+phx)-xm;g.py[d]=double(2*(g.iy[d]+oy)+phy)-ym;}
                            for(int r=0;r<4;r++)for(int c=0;c<4;c++){
                                double px=g.px[c],py=g.py[r],dn=u*px+v*py,dt=-v*px+u*py;
                                g.w[4*r+c]=fast_exp_neg_f64(.5*(dn*dn*isn+dt*dt*ist));}
                        }
                        Stats9 sm{};
                        for(int rr=0;rr<4;rr++){
                            const double py=g.py[rr];
                            const float *sensor=cp+size_t(2*(g.iy[rr]+oy)+phy)*W1+2*ox+phx;
                            for(int cc=0;cc<4;cc++){const double ww=double(mw)*g.w[4*rr+cc],px=g.px[cc],pz=double(sensor[2*g.ix[cc]]);
                                sm.s[0]+=ww;sm.s[1]+=ww*px;sm.s[2]+=ww*py;sm.s[3]+=ww*pz;
                                sm.s[4]+=ww*px*px;sm.s[5]+=ww*py*py;sm.s[6]+=ww*px*py;
                                sm.s[7]+=ww*px*pz;sm.s[8]+=ww*py*pz;
                            }
                        }
                            all[t]+=sm;ls[t]+=double(mw)*l_val;ms[t]+=double(mw);
                            saved[n*B+t]=sm;lin[n*B+t]=double(mw)*l_val;mass[n*B+t]=double(mw);
                        }
                    }
                    for(int t=0;t<len;++t){
                        const size_t i=size_t(qr)*qw+off+t;const double av=double(cp0[i]);
                        Stats9 tot=all[t];if(av<double(sat_lim)){tot.s[0]+=1.;tot.s[3]+=av;}
                        mw_sum[i]=ms[t];f_wide[i]=solve_from_stats9(tot,ridge[i]);
                        f_bil[i]=ms[t]>1e-6?(ls[t]+(av<double(sat_lim)?av:0.))/(ms[t]+(av<double(sat_lim)?1.:0.)):av;
                        for(int n=1;n<N;n++){
                            const double fw_n=solve_from_stats9(all[t]-saved[n*B+t],ridge[i]);
                            hist_w[n][i]=float(fw_n);
                            const double rem=ms[t]-mass[n*B+t];
                            hist_n[n][i]=float(rem>1e-6?(ls[t]-lin[n*B+t])/rem:fw_n);
                        }
                    }
                }
            });
        }else{
        st_all.resize(np);lin_sum.resize(np);
        if (mode == RiskMode::ON_LOO) {
            per_w.assign(static_cast<size_t>(N), std::vector<Stats9>(np));
            per_lin.assign(static_cast<size_t>(N), std::vector<double>(np, 0.0));
            per_mw.assign(static_cast<size_t>(N), std::vector<double>(np, 0.0));
        } else {
            st_fold[0].resize(np); st_fold[1].resize(np);
            lin_fold[0].assign(np, 0.0); lin_fold[1].assign(np, 0.0);
            mw_fold[0].assign(np, 0.0); mw_fold[1].assign(np, 0.0);
        }

        for (int n = 1; n < N; ++n) {
            extract_subplane(n, cp_cur);
            const float* cp = cp_cur.data();
            const int fold = (n - 1) & 1;
            rows(qh, [&](int r0, int r1, int) {
                for (int qr = r0; qr < r1; ++qr) {
                    const float yy = static_cast<float>(2 * (qr+oy) + phy);
                    for (int qc = 0; qc < qw; ++qc) {
                        const float xx = static_cast<float>(2 * (qc+ox) + phx);
                        const size_t i = static_cast<size_t>(qr) * qw + qc;
                        float dy = 0.0f, dx = 0.0f, mw = 1.0f;
                        sample_flow_1x(n, yy, xx, dy, dx, mw);
                        if (mw < 0.20f) continue;
                        const double xm = static_cast<double>(xx + dx);
                        const double ym = static_cast<double>(yy + dy);
                        const double rx = (xm - static_cast<double>(phx)) * 0.5-ox;
                        const double ry = (ym - static_cast<double>(phy)) * 0.5-oy;
                        const double l_val = bilerp_reflect101(cp, qh, qw, rx, ry);
                        if (l_val >= static_cast<double>(sat_lim)) continue;

                        const int ry_f = static_cast<int>(std::floor(ry));
                        const int rx_f = static_cast<int>(std::floor(rx));
                        const double inv_sn2 = 1.0 / (sn[i] * sn[i]);
                        const double inv_st2 = 1.0 / (st[i] * st[i]);
                        const double nxi = nx[i], nyi = ny[i];
                        Stats9 sm{};
                        for (int dy_t = -1; dy_t <= 2; ++dy_t) {
                            const int iy = heraw_geom::clamp_val(ry_f + dy_t, 0, qh - 1);
                            const double py = static_cast<double>(2 * (iy+oy) + phy) - ym;
                            const float* cprow = cp + static_cast<size_t>(iy) * qw;
                            for (int dx_t = -1; dx_t <= 2; ++dx_t) {
                                const int ix = heraw_geom::clamp_val(rx_f + dx_t, 0, qw - 1);
                                const double px = static_cast<double>(2 * (ix+ox) + phx) - xm;
                                const double pz = static_cast<double>(cprow[ix]);
                                const double dn = nxi * px + nyi * py;
                                const double dt = -nyi * px + nxi * py;
                                const double ww = static_cast<double>(mw) * fast_exp_neg_f64(0.5 * (dn * dn * inv_sn2 + dt * dt * inv_st2));
                                sm.s[0] += ww; sm.s[1] += ww * px; sm.s[2] += ww * py; sm.s[3] += ww * pz;
                                sm.s[4] += ww * px * px; sm.s[5] += ww * py * py; sm.s[6] += ww * px * py;
                                sm.s[7] += ww * px * pz; sm.s[8] += ww * py * pz;
                            }
                        }
                        st_all[i] += sm;
                        lin_sum[i] += static_cast<double>(mw) * l_val;
                        mw_sum[i] += static_cast<double>(mw);
                        if (mode == RiskMode::ON_LOO) {
                            per_w[static_cast<size_t>(n)][i] = sm;
                            per_lin[static_cast<size_t>(n)][i] = static_cast<double>(mw) * l_val;
                            per_mw[static_cast<size_t>(n)][i] = static_cast<double>(mw);
                        } else {
                            st_fold[fold][i] += sm;
                            lin_fold[fold][i] += static_cast<double>(mw) * l_val;
                            mw_fold[fold][i] += static_cast<double>(mw);
                        }
                    }
                }
            });
        }


        rows(qh, [&](int r0, int r1, int) {
            for (size_t i = static_cast<size_t>(r0) * qw; i < static_cast<size_t>(r1) * qw; ++i) {
                const double anc_v = static_cast<double>(cp0[i]);
                Stats9 st_tot = st_all[i];
                if (anc_v < static_cast<double>(sat_lim)) {
                    st_tot.s[0] += 1.0;
                    st_tot.s[3] += anc_v;
                }
                f_wide[i] = solve_from_stats9(st_tot, ridge[i]);
                f_bil[i] = (mw_sum[i] > 1e-6)
                    ? ((lin_sum[i] + ((anc_v < static_cast<double>(sat_lim)) ? anc_v : 0.0)) /
                       (mw_sum[i] + ((anc_v < static_cast<double>(sat_lim)) ? 1.0 : 0.0)))
                    : anc_v;
            }
        });


        if (mode == RiskMode::O1_2FOLD) {
            for (int f = 0; f < 2; ++f) {
                fw_fold[f].resize(np); fn_fold[f].resize(np);
                rows(qh, [&](int r0, int r1, int) {
                    for (size_t i = static_cast<size_t>(r0) * qw; i < static_cast<size_t>(r1) * qw; ++i) {
                        fw_fold[f][i] = solve_from_stats9(st_fold[f][i], ridge[i]);
                        fn_fold[f][i] = (mw_fold[f][i] > 1e-6) ? (lin_fold[f][i] / mw_fold[f][i]) : f_wide[i];
                    }
                });
            }
        }

        }
        std::vector<float> aa(np, 0.0f), bb(np, 0.0f), nmap(np, 0.0f);
        std::vector<float> fw_pred(streaming?0:np), fn_pred(streaming?0:np);
        std::vector<float> dl2_grid(np), dlr_grid(np), inb_grid(np);
        for (int n = 1; n < N; ++n) {
            const float* fraw = frames[size_t(n)].data();
            const float* fw_src = nullptr;
            const float* fn_src = nullptr;
            if(streaming){fw_src=hist_w[n].data();fn_src=hist_n[n].data();}
            else if (mode == RiskMode::ON_LOO) {
                rows(qh, [&](int r0, int r1, int) {
                    for (size_t i = static_cast<size_t>(r0) * qw; i < static_cast<size_t>(r1) * qw; ++i) {
                        const double rem_mw = mw_sum[i] - per_mw[static_cast<size_t>(n)][i];
                        const double fw_v = solve_from_stats9(st_all[i] - per_w[static_cast<size_t>(n)][i], ridge[i]);
                        fw_pred[i] = float(fw_v);
                        fn_pred[i] = float((rem_mw > 1e-6) ? ((lin_sum[i] - per_lin[static_cast<size_t>(n)][i]) / rem_mw) : fw_v);
                    }
                });
                fw_src = fw_pred.data();
                fn_src = fn_pred.data();
            } else {
                const int opp = 1 - ((n - 1) & 1);
                rows(qh, [&](int r0, int r1, int) {
                    for (size_t i = static_cast<size_t>(r0) * qw; i < static_cast<size_t>(r1) * qw; ++i) {
                        fw_pred[i] = float(fw_fold[opp][i]);
                        fn_pred[i] = float(fn_fold[opp][i]);
                    }
                });
                fw_src = fw_pred.data();
                fn_src = fn_pred.data();
            }

            // Deterministic gather-ready risk planes per native site (qr, qc) -> zero thread race!
            rows(qh, [&](int r0, int r1, int) {
                for (int qr = r0; qr < r1; ++qr) {
                    const int yi = 2 * (qr + oy) + phy;
                    const float yy = static_cast<float>(yi);
                    const float* frow = fraw + size_t(yi) * size_t(W1) + size_t(2 * ox + phx);
                    for (int qc = 0; qc < qw; ++qc) {
                        const size_t i = static_cast<size_t>(qr) * qw + qc;
                        if (qr < 2 || qr >= qh - 2 || qc < 2 || qc >= qw - 2) {
                            dl2_grid[i] = 0.0f; dlr_grid[i] = 0.0f; inb_grid[i] = 0.0f;
                            continue;
                        }
                        const float xx = static_cast<float>(2 * (qc+ox) + phx);
                        float dy = 0.0f, dx = 0.0f, mw = 1.0f;
                        sample_flow_1x(n, yy, xx, dy, dx, mw);
                        const float qxa = float(qc) - 0.5f * dx;
                        const float qya = float(qr) - 0.5f * dy;
                        const float obs = frow[2 * qc];
                        if (mw < 0.50f || obs >= sat_lim ||
                            qxa < 1.0f || qya < 1.0f || qxa >= float(qw - 2) || qya >= float(qh - 2)) {
                            dl2_grid[i] = 0.0f; dlr_grid[i] = 0.0f; inb_grid[i] = 0.0f;
                            continue;
                        }
                        const int x0 = int(qxa), y0 = int(qya);
                        const float tx = qxa - float(x0), ty = qya - float(y0);
                        const float w00 = (1.f - ty) * (1.f - tx), w01 = (1.f - ty) * tx, w10 = ty * (1.f - tx), w11 = ty * tx;
                        const size_t p00 = size_t(y0) * size_t(qw) + size_t(x0);
                        const size_t p10 = p00 + size_t(qw);
                        const float fw_n = w00 * fw_src[p00] + w01 * fw_src[p00 + 1] + w10 * fw_src[p10] + w11 * fw_src[p10 + 1];
                        const float fn_n = w00 * fn_src[p00] + w01 * fn_src[p00 + 1] + w10 * fn_src[p10] + w11 * fn_src[p10 + 1];
                        const float dl = fn_n - fw_n;
                        dl2_grid[i] = dl * dl;
                        dlr_grid[i] = dl * (obs - fw_n);
                        inb_grid[i] = 1.0f;
                    }
                }
            });
            rows(qh, [&](int r0, int r1, int) {
                for (int qr = r0; qr < r1; ++qr) {
                    const float yy = static_cast<float>(2 * (qr+oy) + phy);
                    for (int qc = 0; qc < qw; ++qc) {
                        const size_t i = static_cast<size_t>(qr) * qw + qc;
                        const float xx = static_cast<float>(2 * (qc+ox) + phx);
                        float dy = 0.0f, dx = 0.0f, mw = 1.0f;
                        sample_flow_1x(n, yy, xx, dy, dx, mw);
                        const float qx = float(qc) + 0.5f * dx;
                        const float qy = float(qr) + 0.5f * dy;
                        const int x0 = int(std::floor(qx)), y0 = int(std::floor(qy));
                        const float tx = qx - float(x0), ty = qy - float(y0);
                        const float w00 = (1.f - ty) * (1.f - tx), w01 = (1.f - ty) * tx, w10 = ty * (1.f - tx), w11 = ty * tx;
                        if (x0 >= 0 && x0 + 1 < qw && y0 >= 0 && y0 + 1 < qh) {
                            const size_t p00 = size_t(y0) * size_t(qw) + size_t(x0);
                            const size_t p10 = p00 + size_t(qw);
                            aa[i] += w00 * dl2_grid[p00] + w01 * dl2_grid[p00 + 1] + w10 * dl2_grid[p10] + w11 * dl2_grid[p10 + 1];
                            bb[i] += w00 * dlr_grid[p00] + w01 * dlr_grid[p00 + 1] + w10 * dlr_grid[p10] + w11 * dlr_grid[p10 + 1];
                            nmap[i] += w00 * inb_grid[p00] + w01 * inb_grid[p00 + 1] + w10 * inb_grid[p10] + w11 * inb_grid[p10 + 1];
                        } else {
                            auto rd = [&](const float* g, int r, int c) noexcept -> float {
                                return (unsigned(r) < unsigned(qh) && unsigned(c) < unsigned(qw)) ? g[size_t(r) * size_t(qw) + size_t(c)] : 0.0f;
                            };
                            aa[i] += w00 * rd(dl2_grid.data(), y0, x0) + w01 * rd(dl2_grid.data(), y0, x0 + 1) + w10 * rd(dl2_grid.data(), y0 + 1, x0) + w11 * rd(dl2_grid.data(), y0 + 1, x0 + 1);
                            bb[i] += w00 * rd(dlr_grid.data(), y0, x0) + w01 * rd(dlr_grid.data(), y0, x0 + 1) + w10 * rd(dlr_grid.data(), y0 + 1, x0) + w11 * rd(dlr_grid.data(), y0 + 1, x0 + 1);
                            nmap[i] += w00 * rd(inb_grid.data(), y0, x0) + w01 * rd(inb_grid.data(), y0, x0 + 1) + w10 * rd(inb_grid.data(), y0 + 1, x0) + w11 * rd(inb_grid.data(), y0 + 1, x0 + 1);
                        }
                    }
                }
            });
        }

        std::vector<float> a_s(np), b_s(np), nm_s(np), a_m(np), b_m(np), nm_m(np);
        std::vector<float> s5_cur(np), hf_diff(np), lf_diff(np);
        fast_gaussian_f32(aa.data(), qh, qw, 6.0, a_s.data(), rows);
        fast_gaussian_f32(bb.data(), qh, qw, 6.0, b_s.data(), rows);
        fast_gaussian_f32(nmap.data(), qh, qw, 6.0, nm_s.data(), rows);
        fast_gaussian_f32(aa.data(), qh, qw, 10.0, a_m.data(), rows);
        fast_gaussian_f32(bb.data(), qh, qw, 10.0, b_m.data(), rows);
        fast_gaussian_f32(nmap.data(), qh, qw, 10.0, nm_m.data(), rows);
        const double sig2_fl = static_cast<double>(sig_g) * static_cast<double>(sig_g);
        const double gain_fl = std::max(0.0, static_cast<double>(pg_gain_eff));
        double w_loc_sum = 0.0;
        rows(qh,[&](int r0,int r1,int){for (int qr=r0;qr<r1;++qr){
            const int yi = 2 * (qr+oy) + phy;
            for (int qc = 0; qc < qw; ++qc) {
                const int xi = 2 * (qc+ox) + phx;
                const size_t i = static_cast<size_t>(qr) * qw + qc;
                const double noise_fl = 1.0 * std::max(1e-12, sig2_fl + gain_fl * std::max(0.0, gstar[i]));
                const double den_m = double(a_m[i]) + noise_fl * std::max(1.0, double(nm_m[i]));
                const double ag_loc = (den_m > 0.0) ? heraw_geom::clamp_val(double(b_m[i]) / den_m, 0.0, 1.0) : 0.0;
                const double pr = (0.10 * double(a_m[i]) / std::max(1.0, double(nm_m[i])) + noise_fl) * std::max(1.0, double(nm_s[i]));
                const double den = double(a_s[i]) + pr;
                const double w = heraw_geom::clamp_val((den > 0.0) ? ((double(b_s[i]) + pr * ag_loc) / den) : ag_loc, 0.0, 1.0);
                a_m[i]=float(w);
                const double f_mix = f_wide[i] + w * (f_bil[i] - f_wide[i]);
                s5_cur[i] = sparse ? source_ch[size_t(qr+oy)*fullw+qc+ox] : rgb_1x[(static_cast<size_t>(yi) * W1 + xi) * 3 + ch];
                hf_diff[i] = float(f_mix - double(s5_cur[i]));
            }
        }
        });for(float wi:a_m)w_loc_sum+=double(wi);
        partial[id].w = w_loc_sum / static_cast<double>(std::max<size_t>(1, np));

        // Preserve Stage 5B low-frequency chroma denoise (< 1/6 cyc/1xpx, sigma = 1.5 subgrid = 3.0 1xpx)
        // and inject only structure-gated high-frequency same-color R/B detail on well-covered multi-frame sites.
        fast_gaussian_f32(hf_diff.data(), qh, qw, 1.5, lf_diff.data(), rows);
        for (int qr = 0; qr < qh; ++qr) {
            const int yi = 2 * (qr+oy) + phy;
            for (int qc = 0; qc < qw; ++qc) {
                const int xi = 2 * (qc+ox) + phx;
                const size_t i = static_cast<size_t>(qr) * qw + qc;
                if(qr+oy<box.y || qr+oy>=box.y+box.h || qc+ox<box.x || qc+ox>=box.x+box.w)continue;
                if (mw_sum[i] < 1.5 || s5_cur[i] >= 0.88f * sat_lim) continue;
                const double cov_g = heraw_geom::clamp_val((mw_sum[i] - 1.5) / 2.0, 0.0, 1.0);
                const double str_g = heraw_geom::clamp_val((e_map[i] - 0.20) / 0.35, 0.0, 1.0);
                const double gain = 0.65 * cov_g * (str_g * str_g * (3.0 - 2.0 * str_g));
                if (gain <= 1e-4) continue;
                const double delta = gain * (double(hf_diff[i]) - double(lf_diff[i]));
                rgb_1x[(static_cast<size_t>(yi) * W1 + xi) * 3 + ch] = static_cast<float>(double(s5_cur[i]) + delta);
                ++partial[id].changed;
            }
        }
        };
        if(!sparse){each_box(0);w_acc+=partial[0].w;++w_cnt;}
        else {
            std::atomic<int> next_box{0};
            auto work=[&]{for(int i;(i=next_box.fetch_add(1,std::memory_order_relaxed))<int(boxes.size());)each_box(i);};
            std::vector<hqp::Joining> pool;
            for(int t=1;t<std::min(nt,int(boxes.size()));++t)pool.emplace_back(work);
            work();
        }
        for(auto& v:partial)updated_sites+=v.changed;
    }
    if(omitted_global_diagnostic && out_mean_w){*out_mean_w=std::numeric_limits<double>::quiet_NaN();return updated_sites;}
    if (out_mean_w) *out_mean_w = (w_cnt > 0) ? (w_acc / static_cast<double>(w_cnt)) : 0.0;
    return updated_sites;
}

} // namespace heraw_direct1x

namespace heraw_gc2s {

// Rev.3.3 §1.3A & §2.3: GC2S 6-Level (L=5) 2-Slot Face-Gated Chroma Pyramid.
inline constexpr int kGc2sLevels = 5;
inline constexpr float kLaplaceCrit005 = 4.605170185988092f;     // -ln(0.01): exact Laplace(0,1) one-sided alpha = 0.005
inline constexpr float kSingleFoldCrit005 = 5.298317366548036f;  // -ln(0.005): exact 0.5*chi2_2 one-sided alpha = 0.005
inline constexpr float kScalarProdCrit005 = 3.63522462f;         // Rank-1 K_0(t)/pi product-normal one-sided alpha = 0.005

inline uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int32_t shift = 14 - exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t odd_bit = (mant >> shift) & 1u;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t hm = (mant >> shift) + ((rem > half_bit || (rem == half_bit && odd_bit)) ? 1u : 0u);
        return static_cast<uint16_t>(sign | hm);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t odd_bit = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t hm = (mant >> 13) + ((rem > 0x1000u || (rem == 0x1000u && odd_bit)) ? 1u : 0u);
    uint32_t he = static_cast<uint32_t>(exp);
    if (hm >= 0x400u) { hm = 0; ++he; }
    return (he >= 31u) ? static_cast<uint16_t>(sign | 0x7BFFu)
                       : static_cast<uint16_t>(sign | (he << 10) | hm);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) && defined(__FLT16_MANT_DIG__)
    // Widen normal/subnormal finite binary16 exactly. Preserve the existing
    // sign and payload mapping below for the reserved pilot sentinels.
    if ((h & 0x7c00u) != 0x7c00u) {
        _Float16 value;
        std::memcpy(&value, &h, sizeof(h));
        return static_cast<float>(value);
    }
#endif
    const uint32_t s32 = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e16 = (h >> 10) & 0x1Fu;
    const uint32_t m16 = h & 0x03FFu;
    uint32_t o32 = 0;
    if (e16 == 0) {
        if (m16 != 0) {
            uint32_t m = m16;
            int32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            o32 = s32 | (static_cast<uint32_t>(e) << 23) | (m << 13);
        } else {
            o32 = s32;
        }
    } else if (e16 == 31u) {
        o32 = s32 | 0x7F800000u | (m16 << 13);
    } else {
        o32 = s32 | ((e16 + 112u) << 23) | (m16 << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &o32, sizeof(out));
    return out;
}

inline uint16_t f32_to_f16(float f) noexcept { return f32_to_f16_bits(f); }
inline float f16_to_f32(uint16_t h) noexcept { return f16_bits_to_f32(h); }

inline uint32_t pack_f16x2(float x, float y) noexcept {
    return static_cast<uint32_t>(f32_to_f16_bits(x)) | (static_cast<uint32_t>(f32_to_f16_bits(y)) << 16);
}

inline void unpack_f16x2(uint32_t u, float& x, float& y) noexcept {
    x = f16_bits_to_f32(static_cast<uint16_t>(u & 0xFFFFu));
    y = f16_bits_to_f32(static_cast<uint16_t>((u >> 16) & 0xFFFFu));
}

// Exact 16-byte dual-slot coarse cell (Rev.3.3 §1.3A):
// slot0 {fp16 dR, fp16 dB, fp16 w, fp16 g_guide} + slot1 {fp16 dR, fp16 dB, fp16 w, fp16 g_guide}.
struct alignas(16) Gc2sCell16B {
    uint32_t u[4]{}; // u[0]=half2(dR0,dB0), u[1]=half2(w0,g0), u[2]=half2(dR1,dB1), u[3]=half2(w1,g1)
};
static_assert(sizeof(Gc2sCell16B) == 16 && alignof(Gc2sCell16B) == 16, "Gc2sCell16B must be exact 16B alignas(16)");

inline void unpack_cell16(const Gc2sCell16B& c, float dr[2], float db[2], float w[2], float g[2]) noexcept {
    unpack_f16x2(c.u[0], dr[0], db[0]);
    unpack_f16x2(c.u[1], w[0], g[0]);
    unpack_f16x2(c.u[2], dr[1], db[1]);
    unpack_f16x2(c.u[3], w[1], g[1]);
}

inline Gc2sCell16B pack_cell16(const float dr[2], const float db[2], const float w[2], const float g[2]) noexcept {
    Gc2sCell16B c;
    c.u[0] = pack_f16x2(dr[0], db[0]);
    c.u[1] = pack_f16x2(w[0], g[0]);
    c.u[2] = pack_f16x2(dr[1], db[1]);
    c.u[3] = pack_f16x2(w[1], g[1]);
    return c;
}

struct Gc2sLayout {
    int lh[kGc2sLevels + 1]{};
    int lw[kGc2sLevels + 1]{};
    size_t c_off[kGc2sLevels + 1]{}; // coarse cell offset for lv = 1..5
    size_t total_coarse_cells = 0;
    size_t coarse_cells_bytes = 0;
    size_t coarse_ping_bytes = 0;
    size_t coarse_topo_bytes = 0;
    size_t fine_faces_bytes = 0;
    size_t fine_ping_bytes = 0;
    size_t total_gc2s_bytes = 0;

    static Gc2sLayout make(int H1, int W1) noexcept {
        Gc2sLayout L{};
        L.lh[0] = std::max(1, H1);
        L.lw[0] = std::max(1, W1);
        size_t cur = 0;
        for (int lv = 1; lv <= kGc2sLevels; ++lv) {
            L.lh[lv] = std::max(1, (L.lh[lv - 1] + 1) / 2);
            L.lw[lv] = std::max(1, (L.lw[lv - 1] + 1) / 2);
            L.c_off[lv] = cur;
            cur += static_cast<size_t>(L.lh[lv]) * static_cast<size_t>(L.lw[lv]);
        }
        L.total_coarse_cells = cur;
        const size_t n0 = static_cast<size_t>(L.lh[0]) * static_cast<size_t>(L.lw[0]);
        const size_t n1 = static_cast<size_t>(L.lh[1]) * static_cast<size_t>(L.lw[1]);
        L.coarse_cells_bytes = L.total_coarse_cells * sizeof(Gc2sCell16B);
        L.coarse_ping_bytes  = n1 * sizeof(Gc2sCell16B);
        L.coarse_topo_bytes  = L.total_coarse_cells * sizeof(uint32_t);
        L.fine_faces_bytes   = n0 * sizeof(uint32_t);
        L.fine_ping_bytes    = n0 * sizeof(uint32_t);
        L.total_gc2s_bytes   = L.coarse_cells_bytes + L.coarse_ping_bytes + L.coarse_topo_bytes +
                               L.fine_faces_bytes + L.fine_ping_bytes;
        return L;
    }
};

// Bilinear form a^T S^+ b in 2x2 PSD eigenbasis (with rank_rel = 1e-6).
inline float psd2x2_quad_inv(
    float s_rr, float s_rb, float s_bb, float rank_rel,
    float ax, float ay, float bx, float by
) noexcept {
    const float a = std::max(0.0f, s_rr);
    const float c = std::max(0.0f, s_bb);
    const float tr = a + c;
    if (tr <= 1e-30f) return 0.0f;
    const float diff = a - c;
    const float disc = std::sqrt(diff * diff + 4.0f * s_rb * s_rb);
    const float lam1 = 0.5f * (tr + disc);
    if (lam1 <= 1e-30f) return 0.0f;
    const float lam2 = std::max(0.0f, 0.5f * (tr - disc));
    float u1x = 1.0f, u1y = 0.0f;
    if (std::fabs(s_rb) > 1e-12f * lam1) {
        float rx = (a >= c) ? (0.5f * (diff + disc)) : s_rb;
        float ry = (a >= c) ? s_rb : (0.5f * (-diff + disc));
        const float inv_n = 1.0f / std::sqrt(rx * rx + ry * ry);
        u1x = rx * inv_n;
        u1y = ry * inv_n;
    } else if (c > a) {
        u1x = 0.0f;
        u1y = 1.0f;
    }
    const float u2x = -u1y, u2y = u1x;
    float q = ((u1x * ax + u1y * ay) * (u1x * bx + u1y * by)) / lam1;
    if (lam2 > rank_rel * lam1) {
        q += ((u2x * ax + u2y * ay) * (u2x * bx + u2y * by)) / lam2;
    }
    return q;
}

// Local 8-lane Union-Find restriction of a 2x2 child block into a 2-slot parent cell (exact Rev.3.3 §2.3).
inline void restrict_2x2_lanes(
    const float c_dr[8], const float c_db[8], const float c_w[8], const float c_g[8],
    uint32_t e01_mask, uint32_t e23_mask, uint32_t s02_mask, uint32_t s13_mask,
    Gc2sCell16B& out_parent, uint32_t& out_topo_low16,
    float out_excess_dr[8], float out_excess_db[8], int* out_excess_comps = nullptr
) noexcept {
    int dad[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    auto find_root = [&](int x) noexcept -> int {
        while (dad[x] != x) { dad[x] = dad[dad[x]]; x = dad[x]; }
        return x;
    };
    auto unite = [&](int a, int b) noexcept {
        if (c_w[a] <= 0.0f || c_w[b] <= 0.0f) return;
        const int ra = find_root(a), rb = find_root(b);
        if (ra != rb) dad[std::max(ra, rb)] = std::min(ra, rb);
    };
    auto connect_pair = [&](int q_a, int q_b, uint32_t mask4) noexcept {
        for (int sa = 0; sa < 2; ++sa) {
            for (int sb = 0; sb < 2; ++sb) {
                if ((mask4 & (1u << (sa * 2 + sb))) != 0u) {
                    unite(2 * q_a + sa, 2 * q_b + sb);
                }
            }
        }
    };
    connect_pair(0, 1, e01_mask);
    connect_pair(2, 3, e23_mask);
    connect_pair(0, 2, s02_mask);
    connect_pair(1, 3, s13_mask);

    int roots[8]{};
    float comp_w[8]{}, comp_dr[8]{}, comp_db[8]{}, comp_g[8]{};
    int lane_comp[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int n_comp = 0;
    for (int i = 0; i < 8; ++i) {
        out_excess_dr[i] = c_dr[i];
        out_excess_db[i] = c_db[i];
        if (c_w[i] <= 0.0f) continue;
        const int r = find_root(i);
        int ci = -1;
        for (int k = 0; k < n_comp; ++k) {
            if (roots[k] == r) { ci = k; break; }
        }
        if (ci < 0) {
            ci = n_comp++;
            roots[ci] = r;
        }
        lane_comp[i] = ci;
        comp_w[ci] += c_w[i];
        comp_dr[ci] += c_w[i] * c_dr[i];
        comp_db[ci] += c_w[i] * c_db[i];
        comp_g[ci] += c_w[i] * c_g[i];
    }
    for (int k = 0; k < n_comp; ++k) {
        const float iw = 1.0f / std::max(1e-20f, comp_w[k]);
        comp_dr[k] *= iw;
        comp_db[k] *= iw;
        comp_g[k] *= iw;
    }

    // Sort components by (-mass, smallest lane index roots[k])
    int order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int i = 0; i < n_comp; ++i) {
        for (int j = i + 1; j < n_comp; ++j) {
            const int ci = order[i], cj = order[j];
            if (comp_w[cj] > comp_w[ci] || (comp_w[cj] == comp_w[ci] && roots[cj] < roots[ci])) {
                order[i] = cj;
                order[j] = ci;
            }
        }
    }

    int comp_code[8]{};
    for (int rank = 0; rank < n_comp; ++rank) {
        comp_code[order[rank]] = (rank == 0) ? 1 : ((rank == 1) ? 2 : 3);
    }
    if (out_excess_comps) *out_excess_comps = std::max(0, n_comp - 2);

    float p_dr[2] = {0.0f, 0.0f}, p_db[2] = {0.0f, 0.0f}, p_w[2] = {0.0f, 0.0f}, p_g[2] = {0.0f, 0.0f};
    if (n_comp >= 1) {
        const int c0 = order[0];
        p_dr[0] = comp_dr[c0]; p_db[0] = comp_db[c0];
        p_w[0] = 0.25f * comp_w[c0]; p_g[0] = comp_g[c0];
    }
    if (n_comp >= 2) {
        const int c1 = order[1];
        p_dr[1] = comp_dr[c1]; p_db[1] = comp_db[c1];
        p_w[1] = 0.25f * comp_w[c1]; p_g[1] = comp_g[c1];
    }
    out_parent = pack_cell16(p_dr, p_db, p_w, p_g);

    uint32_t topo = 0u;
    for (int i = 0; i < 8; ++i) {
        const int ci = lane_comp[i];
        const uint32_t code = (ci >= 0) ? static_cast<uint32_t>(comp_code[ci]) : 0u;
        topo |= (code << (2 * i));
        if (code == 3u && ci >= 0) {
            out_excess_dr[i] = comp_dr[ci];
            out_excess_db[i] = comp_db[ci];
        }
    }
    out_topo_low16 = topo;
}

// Standalone 5-level GC2S face-hierarchy probe matching colour_and_gls.py (for synthetic benchmark verification).
struct ProbeStats {
    double positive_face_cut_rate = 0.0;
    int excess_components = 0;
};

inline void run_gc2s_probe_5level(
    const float* obs_drb,   // [H * W * 2]
    const float* g_luma,    // [H * W]
    const float* pilot_a,   // [H * W * 2]
    const float* pilot_b,   // [H * W * 2]
    int H, int W,
    float sg_pilot, float sg_luma,
    bool scalar_1d_mode,
    float* out_drb,         // [H * W * 2]
    ProbeStats* out_stats = nullptr
) {
    const auto lay = Gc2sLayout::make(H, W);
    const size_t n0 = static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<uint32_t> faces0(n0, 0u);
    std::vector<uint32_t> fine_pp(n0, 0u);
    std::vector<Gc2sCell16B> cells(lay.total_coarse_cells);
    std::vector<uint32_t> topo(lay.total_coarse_cells, 0u);

    const float inv_2sg2 = 1.0f / std::max(1e-20f, 2.0f * sg_pilot * sg_pilot);
    const float crit = scalar_1d_mode ? kScalarProdCrit005 : kLaplaceCrit005;
    size_t cut_cnt = 0, face_cnt = 0;

    auto eval_face = [&](size_t i0, size_t i1) noexcept -> float {
        if (std::fabs(g_luma[i0] - g_luma[i1]) >= 2.0f * sg_luma) return 0.0f;
        const float dar = pilot_a[2 * i0 + 0] - pilot_a[2 * i1 + 0];
        const float dab = pilot_a[2 * i0 + 1] - pilot_a[2 * i1 + 1];
        const float dbr = pilot_b[2 * i0 + 0] - pilot_b[2 * i1 + 0];
        const float dbb = pilot_b[2 * i0 + 1] - pilot_b[2 * i1 + 1];
        float q = 0.0f;
        if (scalar_1d_mode) {
            q = 0.5f * (dar - dab) * (dbr - dbb) * inv_2sg2;
        } else {
            q = (dar * dbr + dab * dbb) * inv_2sg2;
        }
        return (q < crit) ? 1.0f : 0.0f;
    };

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = static_cast<size_t>(y) * W + x;
            float ce = 0.0f, cs = 0.0f;
            if (x + 1 < W) { ce = eval_face(i, i + 1); ++face_cnt; if (ce == 0.0f) ++cut_cnt; }
            if (y + 1 < H) { cs = eval_face(i, i + W); ++face_cnt; if (cs == 0.0f) ++cut_cnt; }
            faces0[i] = pack_f16x2(ce, cs);
            fine_pp[i] = pack_f16x2(obs_drb[2 * i + 0], obs_drb[2 * i + 1]);
        }
    }

    int total_excess = 0;
    for (int lv = 0; lv < kGc2sLevels; ++lv) {
        const int ch = lay.lh[lv], cw = lay.lw[lv];
        const int ph = lay.lh[lv + 1], pw = lay.lw[lv + 1];
        const size_t p_off = lay.c_off[lv + 1];
        const size_t c_off = (lv > 0) ? lay.c_off[lv] : 0;

        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                float cdr[8]{}, cdb[8]{}, cw_a[8]{}, cg_a[8]{};
                uint32_t e_sub[4]{}, s_sub[4]{};
                for (int q = 0; q < 4; ++q) {
                    const int cy = 2 * py + (q >> 1), cx = 2 * px + (q & 1);
                    if (cy >= ch || cx >= cw) continue;
                    const size_t ci = static_cast<size_t>(cy) * cw + cx;
                    if (lv == 0) {
                        unpack_f16x2(fine_pp[ci], cdr[2 * q], cdb[2 * q]);
                        cw_a[2 * q] = 1.0f;
                        cg_a[2 * q] = g_luma[ci];
                        float ce = 0.0f, cs = 0.0f;
                        unpack_f16x2(faces0[ci], ce, cs);
                        e_sub[q] = (ce > 0.0f) ? 1u : 0u;
                        s_sub[q] = (cs > 0.0f) ? 1u : 0u;
                    } else {
                        float dr2[2], db2[2], w2[2], g2[2];
                        unpack_cell16(cells[c_off + ci], dr2, db2, w2, g2);
                        cdr[2 * q + 0] = dr2[0]; cdb[2 * q + 0] = db2[0]; cw_a[2 * q + 0] = w2[0]; cg_a[2 * q + 0] = g2[0];
                        cdr[2 * q + 1] = dr2[1]; cdb[2 * q + 1] = db2[1]; cw_a[2 * q + 1] = w2[1]; cg_a[2 * q + 1] = g2[1];
                        const uint32_t ct = topo[c_off + ci];
                        e_sub[q] = (ct >> 16) & 0xFu;
                        s_sub[q] = (ct >> 20) & 0xFu;
                    }
                }
                Gc2sCell16B pcell{};
                uint32_t t16 = 0u;
                float ex_dr[8]{}, ex_db[8]{};
                int exc = 0;
                restrict_2x2_lanes(cdr, cdb, cw_a, cg_a, e_sub[0], e_sub[2], s_sub[0], s_sub[1],
                                   pcell, t16, ex_dr, ex_db, &exc);
                total_excess += exc;
                cells[p_off + static_cast<size_t>(py) * pw + px] = pcell;
                topo[p_off + static_cast<size_t>(py) * pw + px] = t16;

                for (int q = 0; q < 4; ++q) {
                    const int cy = 2 * py + (q >> 1), cx = 2 * px + (q & 1);
                    if (cy >= ch || cx >= cw) continue;
                    const size_t ci = static_cast<size_t>(cy) * cw + cx;
                    if (lv == 0) {
                        if (((t16 >> (4 * q)) & 3u) == 3u) {
                            fine_pp[ci] = pack_f16x2(ex_dr[2 * q], ex_db[2 * q]);
                        }
                    } else {
                        const uint32_t k0 = (t16 >> (4 * q + 0)) & 3u;
                        const uint32_t k1 = (t16 >> (4 * q + 2)) & 3u;
                        if (k0 == 3u || k1 == 3u) {
                            float dr2[2], db2[2], w2[2], g2[2];
                            unpack_cell16(cells[c_off + ci], dr2, db2, w2, g2);
                            if (k0 == 3u) { dr2[0] = ex_dr[2 * q + 0]; db2[0] = ex_db[2 * q + 0]; }
                            if (k1 == 3u) { dr2[1] = ex_dr[2 * q + 1]; db2[1] = ex_db[2 * q + 1]; }
                            cells[c_off + ci] = pack_cell16(dr2, db2, w2, g2);
                        }
                    }
                }
            }
        }

        // Populate parent East (bits 16..19) and South (bits 20..23) open face masks
        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                const uint32_t tp = topo[p_off + static_cast<size_t>(py) * pw + px];
                uint32_t emask = 0u, smask = 0u;
                if (px + 1 < pw) {
                    const uint32_t te = topo[p_off + static_cast<size_t>(py) * pw + (px + 1)];
                    for (int row = 0; row < 2; ++row) {
                        const int cy = 2 * py + row, cx_l = 2 * px + 1, cx_r = 2 * px + 2;
                        if (cy >= ch || cx_r >= cw) continue;
                        const size_t ci_l = static_cast<size_t>(cy) * cw + cx_l;
                        uint32_t sub_e = 0u;
                        if (lv == 0) {
                            float ce = 0.0f, cs = 0.0f; unpack_f16x2(faces0[ci_l], ce, cs);
                            sub_e = (ce > 0.0f) ? 1u : 0u;
                        } else {
                            sub_e = (topo[c_off + ci_l] >> 16) & 0xFu;
                        }
                        const int q_l = row * 2 + 1, q_r = row * 2 + 0;
                        for (int sl = 0; sl < 2; ++sl) {
                            const uint32_t kl = (tp >> (2 * (2 * q_l + sl))) & 3u;
                            if (kl != 1u && kl != 2u) continue;
                            for (int sr = 0; sr < 2; ++sr) {
                                if ((sub_e & (1u << (sl * 2 + sr))) == 0u) continue;
                                const uint32_t kr = (te >> (2 * (2 * q_r + sr))) & 3u;
                                if (kr == 1u || kr == 2u) {
                                    emask |= (1u << ((kl - 1u) * 2u + (kr - 1u)));
                                }
                            }
                        }
                    }
                }
                if (py + 1 < ph) {
                    const uint32_t ts = topo[p_off + static_cast<size_t>(py + 1) * pw + px];
                    for (int col = 0; col < 2; ++col) {
                        const int cx = 2 * px + col, cy_t = 2 * py + 1, cy_b = 2 * py + 2;
                        if (cx >= cw || cy_b >= ch) continue;
                        const size_t ci_t = static_cast<size_t>(cy_t) * cw + cx;
                        uint32_t sub_s = 0u;
                        if (lv == 0) {
                            float ce = 0.0f, cs = 0.0f; unpack_f16x2(faces0[ci_t], ce, cs);
                            sub_s = (cs > 0.0f) ? 1u : 0u;
                        } else {
                            sub_s = (topo[c_off + ci_t] >> 20) & 0xFu;
                        }
                        const int q_t = 2 + col, q_b = col;
                        for (int st_i = 0; st_i < 2; ++st_i) {
                            const uint32_t kt = (tp >> (2 * (2 * q_t + st_i))) & 3u;
                            if (kt != 1u && kt != 2u) continue;
                            for (int sb_i = 0; sb_i < 2; ++sb_i) {
                                if ((sub_s & (1u << (st_i * 2 + sb_i))) == 0u) continue;
                                const uint32_t kb = (ts >> (2 * (2 * q_b + sb_i))) & 3u;
                                if (kb == 1u || kb == 2u) {
                                    smask |= (1u << ((kt - 1u) * 2u + (kb - 1u)));
                                }
                            }
                        }
                    }
                }
                topo[p_off + static_cast<size_t>(py) * pw + px] = tp | (emask << 16) | (smask << 20);
            }
        }
    }

    // Coarse-to-fine prolongation (with cross-cell open-component pooling at l=5 so straddling edges pool cleanly!)
    {
        const int ph5 = lay.lh[kGc2sLevels], pw5 = lay.lw[kGc2sLevels];
        const size_t off5 = lay.c_off[kGc2sLevels];
        const int n5 = ph5 * pw5 * 2;
        std::vector<int> dad5(static_cast<size_t>(n5));
        for (int i = 0; i < n5; ++i) dad5[static_cast<size_t>(i)] = i;
        auto root5 = [&](int x) {
            while (dad5[static_cast<size_t>(x)] != x) {
                dad5[static_cast<size_t>(x)] = dad5[static_cast<size_t>(dad5[static_cast<size_t>(x)])];
                x = dad5[static_cast<size_t>(x)];
            }
            return x;
        };
        auto unite5 = [&](int a, int b) {
            const int ra = root5(a), rb = root5(b);
            if (ra != rb) dad5[static_cast<size_t>(std::max(ra, rb))] = std::min(ra, rb);
        };
        for (int py = 0; py < ph5; ++py) {
            for (int px = 0; px < pw5; ++px) {
                const size_t i = static_cast<size_t>(py) * pw5 + px;
                const uint32_t t = topo[off5 + i];
                const uint32_t em = (t >> 16) & 0xFu, sm = (t >> 20) & 0xFu;
                if (px + 1 < pw5) {
                    for (int sa = 0; sa < 2; ++sa)
                        for (int sb = 0; sb < 2; ++sb)
                            if (em & (1u << (sa * 2 + sb))) unite5(int(2 * i + sa), int(2 * (i + 1) + sb));
                }
                if (py + 1 < ph5) {
                    for (int sa = 0; sa < 2; ++sa)
                        for (int sb = 0; sb < 2; ++sb)
                            if (sm & (1u << (sa * 2 + sb))) unite5(int(2 * i + sa), int(2 * (i + pw5) + sb));
                }
            }
        }
        std::vector<double> sw5(static_cast<size_t>(n5), 0.0), sr5(static_cast<size_t>(n5), 0.0), sb5(static_cast<size_t>(n5), 0.0);
        for (int i = 0; i < ph5 * pw5; ++i) {
            float dr[2], db[2], w[2], g[2];
            unpack_cell16(cells[off5 + static_cast<size_t>(i)], dr, db, w, g);
            for (int s = 0; s < 2; ++s) {
                if (w[s] <= 0.0f) continue;
                const int r = root5(2 * i + s);
                sw5[static_cast<size_t>(r)] += w[s];
                sr5[static_cast<size_t>(r)] += double(w[s]) * dr[s];
                sb5[static_cast<size_t>(r)] += double(w[s]) * db[s];
            }
        }
        for (int i = 0; i < ph5 * pw5; ++i) {
            float dr[2], db[2], w[2], g[2];
            unpack_cell16(cells[off5 + static_cast<size_t>(i)], dr, db, w, g);
            for (int s = 0; s < 2; ++s) {
                if (w[s] <= 0.0f) continue;
                const int r = root5(2 * i + s);
                if (sw5[static_cast<size_t>(r)] > 0.0) {
                    dr[s] = static_cast<float>(sr5[static_cast<size_t>(r)] / sw5[static_cast<size_t>(r)]);
                    db[s] = static_cast<float>(sb5[static_cast<size_t>(r)] / sw5[static_cast<size_t>(r)]);
                }
            }
            cells[off5 + static_cast<size_t>(i)] = pack_cell16(dr, db, w, g);
        }
    }

    for (int lv = kGc2sLevels; lv >= 1; --lv) {
        const int pw = lay.lw[lv];
        const int ch = lay.lh[lv - 1], cw = lay.lw[lv - 1];
        const size_t p_off = lay.c_off[lv];
        const size_t c_off = (lv >= 2) ? lay.c_off[lv - 1] : 0;
        for (int cy = 0; cy < ch; ++cy) {
            const int py = cy >> 1;
            for (int cx = 0; cx < cw; ++cx) {
                const int px = cx >> 1;
                const int q = ((cy & 1) * 2) + (cx & 1);
                const size_t pi = p_off + static_cast<size_t>(py) * pw + px;
                const uint32_t tp = topo[pi];
                float p_dr[2], p_db[2], p_w[2], p_g[2];
                unpack_cell16(cells[pi], p_dr, p_db, p_w, p_g);
                const size_t ci = static_cast<size_t>(cy) * cw + cx;
                if (lv == 1) {
                    const uint32_t code = (tp >> (4 * q)) & 3u;
                    float odr = 0.0f, odb = 0.0f;
                    if (code == 1u || code == 2u) {
                        odr = p_dr[code - 1u];
                        odb = p_db[code - 1u];
                    } else {
                        unpack_f16x2(fine_pp[ci], odr, odb);
                    }
                    out_drb[2 * ci + 0] = odr;
                    out_drb[2 * ci + 1] = odb;
                } else {
                    float cdr[2], cdb[2], cw_a[2], cg_a[2];
                    unpack_cell16(cells[c_off + ci], cdr, cdb, cw_a, cg_a);
                    for (int s = 0; s < 2; ++s) {
                        const uint32_t code = (tp >> (2 * (2 * q + s))) & 3u;
                        if (code == 1u || code == 2u) {
                            cdr[s] = p_dr[code - 1u];
                            cdb[s] = p_db[code - 1u];
                        }
                    }
                    cells[c_off + ci] = pack_cell16(cdr, cdb, cw_a, cg_a);
                }
            }
        }
    }

    if (out_stats) {
        out_stats->positive_face_cut_rate = (face_cnt > 0) ? (double(cut_cnt) / double(face_cnt)) : 0.0;
        out_stats->excess_components = total_excess;
    }
}

// Local 2-slot coarse diffusion step (1 Jacobi pass on level `lv` using `topo` East/South open masks,
// finite-support radius = 1 cell -> total L=5 2-pass receptive field <= 96 1x px < 192 halo!).
inline Gc2sCell16B eval_coarse_diffuse_cell(
    int py, int px, int ph, int pw,
    const Gc2sCell16B* src_cells,
    const uint32_t* topo_lv,
    float lum_barrier_inv2s2,
    float hub_thr
) noexcept {
    const size_t idx0 = static_cast<size_t>(py) * pw + px;
    float dr0[2], db0[2], w0[2], g0[2];
    unpack_cell16(src_cells[idx0], dr0, db0, w0, g0);
    float out_dr[2] = {dr0[0], dr0[1]}, out_db[2] = {db0[0], db0[1]};

    const uint32_t t_self = topo_lv[idx0];
    for (int s = 0; s < 2; ++s) {
        if (w0[s] <= 0.0f) continue;
        float acc_w = w0[s];
        float acc_r = w0[s] * dr0[s];
        float acc_b = w0[s] * db0[s];

        auto try_nb = [&](int ny, int nx, uint32_t mask4, bool self_is_first) noexcept {
            if (ny < 0 || ny >= ph || nx < 0 || nx >= pw) return;
            float ndr[2], ndb[2], nw[2], ng[2];
            unpack_cell16(src_cells[static_cast<size_t>(ny) * pw + nx], ndr, ndb, nw, ng);
            for (int ns = 0; ns < 2; ++ns) {
                if (nw[ns] <= 0.0f) continue;
                const uint32_t bit = self_is_first ? (1u << (s * 2 + ns)) : (1u << (ns * 2 + s));
                if ((mask4 & bit) == 0u) continue;
                const float dg = ng[ns] - g0[s];
                const float wg = std::exp(-dg * dg * lum_barrier_inv2s2);
                const float ddr = ndr[ns] - dr0[s], ddb = ndb[ns] - db0[s];
                const float dmag = std::sqrt(ddr * ddr + ddb * ddb);
                const float hub = (dmag > hub_thr && dmag > 1e-12f) ? (hub_thr / dmag) : 1.0f;
                const float wn = 0.5f * nw[ns] * wg * hub;
                acc_w += wn;
                acc_r += wn * ndr[ns];
                acc_b += wn * ndb[ns];
            }
        };

        if (px + 1 < pw) try_nb(py, px + 1, (t_self >> 16) & 0xFu, true);
        if (px - 1 >= 0) try_nb(py, px - 1, (topo_lv[idx0 - 1] >> 16) & 0xFu, false);
        if (py + 1 < ph) try_nb(py + 1, px, (t_self >> 20) & 0xFu, true);
        if (py - 1 >= 0) try_nb(py - 1, px, (topo_lv[idx0 - pw] >> 20) & 0xFu, false);

        const float inv_w = 1.0f / std::max(1e-20f, acc_w);
        out_dr[s] = acc_r * inv_w;
        out_db[s] = acc_b * inv_w;
    }
    return pack_cell16(out_dr, out_db, w0, g0);
}

// Face-consistent bilinear prolongation of parent slot `ps` at child `(cy, cx)` (`q = (cy&1)*2 + (cx&1)`).
inline void prolong_slot_bilinear_open(
    int cy, int cx, int ph, int pw, int ps,
    const Gc2sCell16B* p_cells, const uint32_t* p_topo,
    float& out_dr, float& out_db
) noexcept {
    const int py = cy >> 1, px = cx >> 1;
    const size_t pi = static_cast<size_t>(py) * pw + px;
    float p_dr[2], p_db[2], p_w[2], p_g[2];
    unpack_cell16(p_cells[pi], p_dr, p_db, p_w, p_g);
    float acc_w = 0.5625f;
    float acc_r = 0.5625f * p_dr[ps];
    float acc_b = 0.5625f * p_db[ps];

    const int sx = (cx & 1) ? 1 : -1;
    const int sy = (cy & 1) ? 1 : -1;
    auto fetch_open_h = [&](int ry, int x_from, int dir_x, int s_from, float& r_v, float& b_v, int& s_out) noexcept -> bool {
        const int x_to = x_from + dir_x;
        if (ry < 0 || ry >= ph || x_to < 0 || x_to >= pw) return false;
        const uint32_t mask4 = (dir_x > 0)
            ? ((p_topo[static_cast<size_t>(ry) * pw + x_from] >> 16) & 0xFu)
            : ((p_topo[static_cast<size_t>(ry) * pw + x_to] >> 16) & 0xFu);
        float ndr[2], ndb[2], nw[2], ng[2];
        unpack_cell16(p_cells[static_cast<size_t>(ry) * pw + x_to], ndr, ndb, nw, ng);
        float sw = 0.0f, sr = 0.0f, sb = 0.0f;
        int best_s = -1; float best_w = -1.0f;
        for (int ns = 0; ns < 2; ++ns) {
            if (nw[ns] <= 0.0f) continue;
            const uint32_t bit = (dir_x > 0) ? (1u << (s_from * 2 + ns)) : (1u << (ns * 2 + s_from));
            if ((mask4 & bit) != 0u) {
                sw += nw[ns]; sr += nw[ns] * ndr[ns]; sb += nw[ns] * ndb[ns];
                if (nw[ns] > best_w) { best_w = nw[ns]; best_s = ns; }
            }
        }
        if (sw <= 0.0f) return false;
        r_v = sr / sw; b_v = sb / sw; s_out = best_s;
        return true;
    };
    auto fetch_open_v = [&](int y_from, int cx_p, int dir_y, int s_from, float& r_v, float& b_v, int& s_out) noexcept -> bool {
        const int y_to = y_from + dir_y;
        if (cx_p < 0 || cx_p >= pw || y_to < 0 || y_to >= ph) return false;
        const uint32_t mask4 = (dir_y > 0)
            ? ((p_topo[static_cast<size_t>(y_from) * pw + cx_p] >> 20) & 0xFu)
            : ((p_topo[static_cast<size_t>(y_to) * pw + cx_p] >> 20) & 0xFu);
        float ndr[2], ndb[2], nw[2], ng[2];
        unpack_cell16(p_cells[static_cast<size_t>(y_to) * pw + cx_p], ndr, ndb, nw, ng);
        float sw = 0.0f, sr = 0.0f, sb = 0.0f;
        int best_s = -1; float best_w = -1.0f;
        for (int ns = 0; ns < 2; ++ns) {
            if (nw[ns] <= 0.0f) continue;
            const uint32_t bit = (dir_y > 0) ? (1u << (s_from * 2 + ns)) : (1u << (ns * 2 + s_from));
            if ((mask4 & bit) != 0u) {
                sw += nw[ns]; sr += nw[ns] * ndr[ns]; sb += nw[ns] * ndb[ns];
                if (nw[ns] > best_w) { best_w = nw[ns]; best_s = ns; }
            }
        }
        if (sw <= 0.0f) return false;
        r_v = sr / sw; b_v = sb / sw; s_out = best_s;
        return true;
    };

    float hr = 0.0f, hb = 0.0f, vr = 0.0f, vb = 0.0f;
    int hs = -1, vs = -1;
    const bool ok_h = fetch_open_h(py, px, sx, ps, hr, hb, hs);
    const bool ok_v = fetch_open_v(py, px, sy, ps, vr, vb, vs);
    if (ok_h) { acc_w += 0.1875f; acc_r += 0.1875f * hr; acc_b += 0.1875f * hb; }
    else      { acc_w += 0.1875f; acc_r += 0.1875f * p_dr[ps]; acc_b += 0.1875f * p_db[ps]; }
    if (ok_v) { acc_w += 0.1875f; acc_r += 0.1875f * vr; acc_b += 0.1875f * vb; }
    else      { acc_w += 0.1875f; acc_r += 0.1875f * p_dr[ps]; acc_b += 0.1875f * p_db[ps]; }

    float dr_d = 0.0f, db_d = 0.0f; int ds = -1;
    bool ok_d = false;
    if (ok_h && hs >= 0) ok_d = fetch_open_v(py, px + sx, sy, hs, dr_d, db_d, ds);
    if (!ok_d && ok_v && vs >= 0) ok_d = fetch_open_h(py + sy, px, sx, vs, dr_d, db_d, ds);
    if (ok_d) { acc_w += 0.0625f; acc_r += 0.0625f * dr_d; acc_b += 0.0625f * db_d; }
    else      { acc_w += 0.0625f; acc_r += 0.0625f * p_dr[ps]; acc_b += 0.0625f * p_db[ps]; }

    out_dr = acc_r / acc_w;
    out_db = acc_b / acc_w;
}

struct alignas(16) PC_Gc2sFineInit {
    int32_t H1 = 0, W1 = 0, Hh = 0, Wh = 0;
    float wb_r2_eta = 1.0f, wb_b2_eta = 1.0f, var_g_rel = 1.0f, var_gm_rel = 0.20f;
    float cov_g_gm_rel = 0.11180340f, sqrt_fa_fb = 0.0f, tau_luma_hard = 0.1f, lum_barrier_inv2s2 = 1.0f;
    float sdelta_scale = 1.25f, hub1 = 0.0f, hub2 = 2.448f, rank_rel = 1.0e-6f;
};
static_assert(sizeof(PC_Gc2sFineInit) == 64, "PC_Gc2sFineInit 64B ABI");

struct alignas(16) PC_Gc2sRestrict {
    int32_t lv = 0, mode = 0, ch = 0, cw = 0;
    int32_t ph = 0, pw = 0, c_off = 0, p_off = 0;
    float open_thr = 0.25f, pad0 = 0.0f, pad1 = 0.0f, pad2 = 0.0f;
};
static_assert(sizeof(PC_Gc2sRestrict) == 48, "PC_Gc2sRestrict 48B ABI");

struct alignas(16) PC_Gc2sDiffuse {
    int32_t ph = 0, pw = 0, src_off = 0, dst_off = 0;
    int32_t topo_off = 0, pad0 = 0;
    float lum_barrier_inv2s2 = 1.0f, hub_thr = 0.01f;
};
static_assert(sizeof(PC_Gc2sDiffuse) == 32, "PC_Gc2sDiffuse 32B ABI");

struct alignas(16) PC_Gc2sProlong {
    int32_t lv = 1, ch = 0, cw = 0, ph = 0;
    int32_t pw = 0, Hh = 0, Wh = 0, p_off = 0;
    int32_t topo_p_off = 0, c_off = 0, n_1x = 0;
    float heal_dg = -1.0f;
    float wb_r2_eta = 1.0f, wb_b2_eta = 1.0f, var_g_rel = 1.0f, var_gm_rel = 0.20f;
    float cov_g_gm_rel = 0.11180340f, gamma_det = 0.35f, shrink_tau = 1.65f, rank_rel = 1.0e-6f;
};
static_assert(sizeof(PC_Gc2sProlong) == 80, "PC_Gc2sProlong 80B ABI");

inline void eval_local_c00_1x(
    int y1, int x1, int Hh, int Wh, const float* guide_half_f4,
    float wb_r2_eta, float wb_b2_eta, float var_g_rel, float var_gm_rel, float cov_g_gm_rel,
    float& out_rr, float& out_rb, float& out_bb
) noexcept {
    float br = 1.0f, bb = 1.0f, vloc = 0.0f;
    if (Hh <= 1 && Wh <= 1) {
        br = guide_half_f4[1];
        bb = guide_half_f4[2];
        vloc = std::max(0.0f, guide_half_f4[3]);
    } else {
        const float yh = heraw_geom::clamp_val((static_cast<float>(y1) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(std::max(0, Hh - 1)));
        const float xh = heraw_geom::clamp_val((static_cast<float>(x1) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(std::max(0, Wh - 1)));
        const int r0 = std::min(static_cast<int>(yh), std::max(0, Hh - 2));
        const int r1 = std::min(r0 + 1, std::max(0, Hh - 1));
        const int c0 = std::min(static_cast<int>(xh), std::max(0, Wh - 2));
        const int c1 = std::min(c0 + 1, std::max(0, Wh - 1));
        const float fy = yh - static_cast<float>(r0), fx = xh - static_cast<float>(c0);
        const float* g00 = guide_half_f4 + 4 * (static_cast<size_t>(r0) * Wh + c0);
        const float* g01 = guide_half_f4 + 4 * (static_cast<size_t>(r0) * Wh + c1);
        const float* g10 = guide_half_f4 + 4 * (static_cast<size_t>(r1) * Wh + c0);
        const float* g11 = guide_half_f4 + 4 * (static_cast<size_t>(r1) * Wh + c1);
        br = (1.0f - fy) * ((1.0f - fx) * g00[1] + fx * g01[1]) + fy * ((1.0f - fx) * g10[1] + fx * g11[1]);
        bb = (1.0f - fy) * ((1.0f - fx) * g00[2] + fx * g01[2]) + fy * ((1.0f - fx) * g10[2] + fx * g11[2]);
        vloc = std::max(0.0f, (1.0f - fy) * ((1.0f - fx) * g00[3] + fx * g01[3]) + fy * ((1.0f - fx) * g10[3] + fx * g11[3]));
    }
    const float hr0 = br, hr1 = 1.0f - br;
    const float hb0 = bb, hb1 = 1.0f - bb;
    const float c_gg   = vloc * (hr0 * hb0 * var_g_rel + (hr0 * hb1 + hr1 * hb0) * cov_g_gm_rel + hr1 * hb1 * var_gm_rel);
    const float c_rr_g = vloc * (hr0 * hr0 * var_g_rel + 2.0f * hr0 * hr1 * cov_g_gm_rel + hr1 * hr1 * var_gm_rel);
    const float c_bb_g = vloc * (hb0 * hb0 * var_g_rel + 2.0f * hb0 * hb1 * cov_g_gm_rel + hb1 * hb1 * var_gm_rel);
    out_rr = vloc * wb_r2_eta + c_rr_g;
    out_rb = c_gg;
    out_bb = vloc * wb_b2_eta + c_bb_g;
}

inline uint32_t f32_as_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

inline float u32_as_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline int32_t f32_as_i32(float f) noexcept {
    int32_t i = 0;
    std::memcpy(&i, &f, sizeof(int32_t));
    return i;
}

inline float eval_fine_face_cond(
    int y0, int x0, int y1, int x1,
    const float* dR, const float* dB,
    const uint32_t* pilA, const uint32_t* pilB,
    const float* g0_1x, const float* guide_half_f4,
    const PC_Gc2sFineInit& pc
) noexcept {
    const size_t i0 = static_cast<size_t>(y0) * pc.W1 + x0;
    const size_t i1 = static_cast<size_t>(y1) * pc.W1 + x1;
    const float dg = g0_1x[i0] - g0_1x[i1];
    if (std::fabs(dg) >= pc.tau_luma_hard) return 0.0f;

    float kr = 0.0f, kb = 0.0f;
    unpack_f16x2(f32_as_u32(pc.hub1), kr, kb);

    float rr0, rb0, bb0, rr1, rb1, bb1;
    eval_local_c00_1x(y0, x0, pc.Hh, pc.Wh, guide_half_f4,
                      pc.wb_r2_eta, pc.wb_b2_eta, pc.var_g_rel, pc.var_gm_rel, pc.cov_g_gm_rel, rr0, rb0, bb0);
    eval_local_c00_1x(y1, x1, pc.Hh, pc.Wh, guide_half_f4,
                      pc.wb_r2_eta, pc.wb_b2_eta, pc.var_g_rel, pc.var_gm_rel, pc.cov_g_gm_rel, rr1, rb1, bb1);
    const float sd_rr = pc.sdelta_scale * 0.5f * (rr0 + rr1);
    const float sd_rb = pc.sdelta_scale * 0.5f * (rb0 + rb1);
    const float sd_bb = pc.sdelta_scale * 0.5f * (bb0 + bb1);
    if (sd_rr + sd_bb <= 1e-30f) {
        const float dr = (dR[i0] - dR[i1]) - kr * dg, db = (dB[i0] - dB[i1]) - kb * dg;
        return (dr * dr + db * db <= 1e-24f) ? 1.0f : 0.0f;
    }

    const float wg = std::exp(-dg * dg * pc.lum_barrier_inv2s2);
    if (pilA && pilB && pc.sqrt_fa_fb > 0.0f) {
        const uint32_t ua0 = pilA[i0], ub0 = pilB[i0], ua1 = pilA[i1], ub1 = pilB[i1];
        auto f16x2_valid = [](uint32_t u) noexcept {
            return ((u & 0x7C00u) != 0x7C00u) && (((u >> 16) & 0x7C00u) != 0x7C00u);
        };
        if (f16x2_valid(ua0) && f16x2_valid(ub0) && f16x2_valid(ua1) && f16x2_valid(ub1)) {
            float ra0, ba0, rb0_v, bb0_v, ra1, ba1, rb1_v, bb1_v;
            unpack_f16x2(ua0, ra0, ba0);
            unpack_f16x2(ub0, rb0_v, bb0_v);
            unpack_f16x2(ua1, ra1, ba1);
            unpack_f16x2(ub1, rb1_v, bb1_v);
            const float dar = (ra0 - ra1) - kr * dg, dab = (ba0 - ba1) - kb * dg;
            const float dbr = (rb0_v - rb1_v) - kr * dg, dbb = (bb0_v - bb1_v) - kb * dg;
            const float T = pc.sqrt_fa_fb * psd2x2_quad_inv(sd_rr, sd_rb, sd_bb, pc.rank_rel, dar, dab, dbr, dbb);
            if (!(T < kLaplaceCrit005)) return 0.0f;
            const float ts = heraw_geom::clamp_val((T - 1.5f) * (1.0f / (kLaplaceCrit005 - 1.5f)), 0.0f, 1.0f);
            return (1.0f - ts * ts * (3.0f - 2.0f * ts)) * wg;
        }
    }
    const float dr = (dR[i0] - dR[i1]) - kr * dg, db = (dB[i0] - dB[i1]) - kb * dg;
    const float q = 0.5f * psd2x2_quad_inv(sd_rr, sd_rb, sd_bb, pc.rank_rel, dr, db, dr, db);
    if (q >= kSingleFoldCrit005) return 0.0f;
    const float ts = heraw_geom::clamp_val((q - 1.8f) * (1.0f / (kSingleFoldCrit005 - 1.8f)), 0.0f, 1.0f);
    return (1.0f - ts * ts * (3.0f - 2.0f * ts)) * wg;
}

inline constexpr std::array<float, 6> kGc2sGammaDet = {
    0.0f,      // unused
    0.65f,     // lv = 1 -> 0 (fine 1x after 3x3 OddHuber)
    0.75f,     // lv = 2 -> 1 (2x2 child)
    0.175f,    // lv = 3 -> 2 (4x4 child)
    0.050f,    // lv = 4 -> 3 (8x8 child)
    0.0125f,   // lv = 5 -> 4 (16x16 child)
};

inline constexpr std::array<float, 6> kGc2sShrinkTau = {
    0.0f,      // unused
    3.25f,     // lv = 1 -> 0 (2-DOF Rayleigh tail for fine impulses)
    2.85f,     // lv = 2 -> 1 (2x2 child)
    2.25f,     // lv = 3 -> 2 (4x4 child)
    1.75f,     // lv = 4 -> 3 (8x8 child)
    1.75f,     // lv = 5 -> 4 (16x16 child)
};

// Estimate same-colour detail in the neighbourhood from independent photon folds.
// Using spatial contrast (not signal level) prevents DC chroma from masquerading as structure.
inline void gc2s_restore_paired(int y, int x, int h, int w,
    const uint32_t* a, const uint32_t* b, const float* green,
    float var_r, float var_b, float& red, float& blue) noexcept {
    const size_t i = size_t(y)*w+x;
    auto valid = [](uint32_t p) { return (p & 0x7c00u) != 0x7c00u && (p & 0x7c000000u) != 0x7c000000u; };
    if (!valid(a[i]) || !valid(b[i])) return;
    float ar, ab, br, bb;
    unpack_f16x2(a[i], ar, ab); unpack_f16x2(b[i], br, bb);
    const float dr=0.5f*(ar+br)-red, db=0.5f*(ab+bb)-blue;
    const float hr=0.5f*(ar-br), hb=0.5f*(ab-bb);
    const float agree[2]={std::max(0.0f,1.0f-hr*hr/(dr*dr+1e-20f)),
                          std::max(0.0f,1.0f-hb*hb/(db*db+1e-20f))};
    if (agree[0]*dr == 0.0f && agree[1]*db == 0.0f) return;
    float mass=0, mass2=0, ma[2]{}, mb[2]{}, cross[2]{}, noise[2]{}, dg2=0, dgmean=0;
    for (int dy=-4; dy<=4; dy+=2) {
        const int ry=y+dy;
        if (ry<0 || ry>=h) continue;
        for (int dx=-4; dx<=4; dx+=2) {
            const int cx=x+dx;
            if (cx<0 || cx>=w) continue;
            const size_t j=size_t(ry)*w+cx;
            if (!valid(a[j]) || !valid(b[j])) continue;
            float r0,b0,r1,b1;
            unpack_f16x2(a[j],r0,b0); unpack_f16x2(b[j],r1,b1);
            const float wt=float((3-std::abs(dy/2))*(3-std::abs(dx/2)));
            const float da[2]={r0-ar,b0-ab}, db[2]={r1-br,b1-bb};
            const float dg=green[j]-green[i];
            mass+=wt; mass2+=wt*wt; dgmean+=wt*dg; dg2+=wt*dg*dg;
            for (int c=0;c<2;++c) {
                ma[c]+=wt*da[c]; mb[c]+=wt*db[c];
                cross[c]+=wt*da[c]*db[c];
                const float hn=0.5f*((c ? ab-bb : ar-br)+da[c]-db[c]);
                noise[c]+=wt*hn*hn;
            }
        }
    }
    if (mass <= 9.0f) return; // the centre alone is not a spatial observation
    const float inv=1.0f/mass;
    const float vg=std::max(0.0f,dg2*inv-(dgmean*inv)*(dgmean*inv));
    float output[2]={red,blue};
    const float diff[2]={dr,db}, cvar[2]={var_r,var_b};
    const float cross_se=2.0f*std::sqrt(mass2)*inv;
    for (int c=0;c<2;++c) {
        const float va=ma[c]*inv, vb=mb[c]*inv;
        const float vn=std::max(noise[c]*inv, cvar[c]/mass);
        // A half difference has half the noise variance of either fold. Use
        // the cross-power standard error (n_eff = mass^2 / mass2) at zero signal.
        const float signal=std::max(0.0f,cross[c]*inv-va*vb-cross_se*vn);
        const float gain=signal/(signal+vn+vg+1e-20f);
        output[c]+=gain*agree[c]*diff[c];
    }
    red=output[0]; blue=output[1];
}

// Full 4-pass production GC2S 6-Level (L=5) Stage 5B execution (CPU reference matching Metal & Vulkan).
template <class ParRowsFn>
inline size_t run_gc2s_stage5b_cpu(
    int H1, int W1, int Hh, int Wh,
    float* dR, float* dB,
    const uint32_t* pilA, const uint32_t* pilB,
    const float* g0_1x, const float* guide_half_f4,
    const float* cov_lut_544, float edge_base, float sigma_c_base,
    ParRowsFn&& par_rows,
    float kr_neutral = 0.0f, float kb_neutral = 0.0f, bool allow_island_heal = true
) {
    const auto lay = Gc2sLayout::make(H1, W1);
    const size_t n0 = static_cast<size_t>(H1) * static_cast<size_t>(W1);
    std::vector<uint32_t> gc_fine(2 * n0, 0u); // [0..n0-1]=faces0, [n0..2*n0-1]=fine_pp
    std::vector<Gc2sCell16B> cells(lay.total_coarse_cells);
    std::vector<Gc2sCell16B> ping(static_cast<size_t>(lay.lh[1]) * static_cast<size_t>(lay.lw[1]));
    std::vector<uint32_t> topo(lay.total_coarse_cells, 0u);

    const uint32_t krb_packed = pack_f16x2(kr_neutral, kb_neutral);
    float kr_q = 0.0f, kb_q = 0.0f;
    unpack_f16x2(krb_packed, kr_q, kb_q);

    PC_Gc2sFineInit pcfi{};
    pcfi.H1 = H1; pcfi.W1 = W1; pcfi.Hh = Hh; pcfi.Wh = Wh;
    pcfi.wb_r2_eta    = cov_lut_544[436 + 0];
    pcfi.wb_b2_eta    = cov_lut_544[436 + 1];
    pcfi.var_g_rel    = cov_lut_544[436 + 2];
    pcfi.var_gm_rel   = cov_lut_544[436 + 3];
    pcfi.cov_g_gm_rel = cov_lut_544[436 + 4];
    pcfi.sqrt_fa_fb   = cov_lut_544[434];
    pcfi.tau_luma_hard = 1.65f * edge_base;
    pcfi.lum_barrier_inv2s2 = 1.0f / std::max(1e-12f, 2.0f * edge_base * edge_base);
    pcfi.sdelta_scale = 1.25f;
    pcfi.hub1 = u32_as_f32(krb_packed);
    pcfi.hub2 = 2.448f;
    pcfi.rank_rel = 1.0e-6f;

    // Pass 1: Fine 2-fold face conductance + 1-step 3x3 face-gated OddHuber cleanup
    par_rows(H1, [&](int y0, int y1, int) {
        // The nine Huber neighbours share the same oriented faces. Store
        // exact FLOAT conductance; FP16 packing is exclusively for restriction.
        std::vector<float> faces(size_t(6)*W1);
        auto row_faces=[&](int y){
            if(y<0 || y>=H1)return;
            float* e=faces.data()+size_t(y%3)*2*W1;float* south=e+W1;
            for(int x=0;x<W1;++x){
                e[x]=(x+1<W1)?eval_fine_face_cond(y,x,y,x+1,dR,dB,pilA,pilB,g0_1x,guide_half_f4,pcfi):0.f;
                south[x]=(y+1<H1)?eval_fine_face_cond(y,x,y+1,x,dR,dB,pilA,pilB,g0_1x,guide_half_f4,pcfi):0.f;
            }
        };
        row_faces(y0-1);row_faces(y0);
        for (int y = y0; y < y1; ++y) {
            row_faces(y+1);
            const float* e=faces.data()+size_t(y%3)*2*W1,*s=e+W1;
            const float* en=faces.data()+size_t((y+2)%3)*2*W1,*sn=en+W1;
            const float* es=faces.data()+size_t((y+1)%3)*2*W1;

            for (int x = 0; x < W1; ++x) {
                const size_t i = static_cast<size_t>(y) * W1 + x;
                const float ce=e[x],cs=s[x],cw_f=x?e[x-1]:0.f,cn=y?sn[x]:0.f;
                gc_fine[i] = pack_f16x2(ce, cs);

                float rr0, rb0, bb0;
                eval_local_c00_1x(y, x, Hh, Wh, guide_half_f4,
                                  pcfi.wb_r2_eta, pcfi.wb_b2_eta, pcfi.var_g_rel, pcfi.var_gm_rel, pcfi.cov_g_gm_rel,
                                  rr0, rb0, bb0);
                const float sd_rr = pcfi.sdelta_scale * rr0;
                const float sd_rb = pcfi.sdelta_scale * rb0;
                const float sd_bb = pcfi.sdelta_scale * bb0;

                const float gi = g0_1x[i];
                const float dr0_c = dR[i] - kr_q * gi;
                const float db0_c = dB[i] - kb_q * gi;
                float acc_w = 0.20f;
                float acc_r = 0.20f * dr0_c;
                float acc_b = 0.20f * db0_c;
                if (sd_rr + sd_bb > 1e-30f) {
                    auto add_nb = [&](int ny, int nx, float kw_c) noexcept {
                        if (kw_c <= 0.0f || ny < 0 || ny >= H1 || nx < 0 || nx >= W1) return;
                        const size_t ni = static_cast<size_t>(ny) * W1 + nx;
                        const float gn = g0_1x[ni];
                        const float r_n = dR[ni] - kr_q * gn, b_n = dB[ni] - kb_q * gn;
                        const float dr = r_n - dr0_c, db = b_n - db0_c;
                        const float m2 = std::max(0.0f, psd2x2_quad_inv(sd_rr, sd_rb, sd_bb, pcfi.rank_rel, dr, db, dr, db));
                        const float hub = (m2 > pcfi.hub2 * pcfi.hub2) ? (pcfi.hub2 / std::sqrt(m2)) : 1.0f;
                        const float wn = kw_c * hub;
                        acc_w += wn;
                        acc_r += wn * r_n;
                        acc_b += wn * b_n;
                    };
                    add_nb(y, x + 1, 0.125f * ce);
                    add_nb(y, x - 1, 0.125f * cw_f);
                    add_nb(y + 1, x, 0.125f * cs);
                    add_nb(y - 1, x, 0.125f * cn);
                    if (y - 1 >= 0 && x - 1 >= 0) {
                        const float c1 = std::min(cw_f, sn[x-1]);
                        const float c2 = std::min(cn,   en[x-1]);
                        add_nb(y - 1, x - 1, 0.075f * std::max(c1, c2));
                    }
                    if (y - 1 >= 0 && x + 1 < W1) {
                        const float c1 = std::min(ce, sn[x+1]);
                        const float c2 = std::min(cn, en[x]);
                        add_nb(y - 1, x + 1, 0.075f * std::max(c1, c2));
                    }
                    if (y + 1 < H1 && x - 1 >= 0) {
                        const float c1 = std::min(cw_f, s[x-1]);
                        const float c2 = std::min(cs,   es[x-1]);
                        add_nb(y + 1, x - 1, 0.075f * std::max(c1, c2));
                    }
                    if (y + 1 < H1 && x + 1 < W1) {
                        const float c1 = std::min(ce, s[x+1]);
                        const float c2 = std::min(cs, es[x]);
                        add_nb(y + 1, x + 1, 0.075f * std::max(c1, c2));
                    }
                }
                const float iw = 1.0f / std::max(1e-20f, acc_w);
                gc_fine[n0 + i] = pack_f16x2(acc_r * iw, acc_b * iw);
            }
        }
    });

    // Pass 2: Local 8-lane Union-Find restriction lv = 0..4 -> 1..5
    constexpr float kOpenThr = 0.25f;
    for (int lv = 0; lv < kGc2sLevels; ++lv) {
        const int ch = lay.lh[lv], cw = lay.lw[lv];
        const int ph = lay.lh[lv + 1], pw = lay.lw[lv + 1];
        const size_t p_off = lay.c_off[lv + 1];
        const size_t c_off = (lv > 0) ? lay.c_off[lv] : 0;

        par_rows(ph, [&](int py0, int py1, int) {
            for (int py = py0; py < py1; ++py) {
                for (int px = 0; px < pw; ++px) {
                    float cdr[8]{}, cdb[8]{}, cw_a[8]{}, cg_a[8]{};
                    uint32_t e_sub[4]{}, s_sub[4]{};
                    for (int q = 0; q < 4; ++q) {
                        const int cy = 2 * py + (q >> 1), cx = 2 * px + (q & 1);
                        if (cy >= ch || cx >= cw) continue;
                        const size_t ci = static_cast<size_t>(cy) * cw + cx;
                        if (lv == 0) {
                            unpack_f16x2(gc_fine[n0 + ci], cdr[2 * q], cdb[2 * q]);
                            cw_a[2 * q] = 1.0f;
                            cg_a[2 * q] = g0_1x[ci];
                            float ce = 0.0f, cs = 0.0f;
                            unpack_f16x2(gc_fine[ci], ce, cs);
                            e_sub[q] = (ce > kOpenThr) ? 1u : 0u;
                            s_sub[q] = (cs > kOpenThr) ? 1u : 0u;
                        } else {
                            float dr2[2], db2[2], w2[2], g2[2];
                            unpack_cell16(cells[c_off + ci], dr2, db2, w2, g2);
                            cdr[2 * q + 0] = dr2[0]; cdb[2 * q + 0] = db2[0]; cw_a[2 * q + 0] = w2[0]; cg_a[2 * q + 0] = g2[0];
                            cdr[2 * q + 1] = dr2[1]; cdb[2 * q + 1] = db2[1]; cw_a[2 * q + 1] = w2[1]; cg_a[2 * q + 1] = g2[1];
                            const uint32_t ct = topo[c_off + ci];
                            e_sub[q] = (ct >> 16) & 0xFu;
                            s_sub[q] = (ct >> 20) & 0xFu;
                        }
                    }
                    Gc2sCell16B pcell{};
                    uint32_t t16 = 0u;
                    float ex_dr[8]{}, ex_db[8]{};
                    restrict_2x2_lanes(cdr, cdb, cw_a, cg_a, e_sub[0], e_sub[2], s_sub[0], s_sub[1],
                                       pcell, t16, ex_dr, ex_db, nullptr);
                    cells[p_off + static_cast<size_t>(py) * pw + px] = pcell;
                    topo[p_off + static_cast<size_t>(py) * pw + px] = t16;

                    for (int q = 0; q < 4; ++q) {
                        const int cy = 2 * py + (q >> 1), cx = 2 * px + (q & 1);
                        if (cy >= ch || cx >= cw) continue;
                        const size_t ci = static_cast<size_t>(cy) * cw + cx;
                        if (lv == 0) {
                            if (((t16 >> (4 * q)) & 3u) == 3u) {
                                gc_fine[n0 + ci] = pack_f16x2(ex_dr[2 * q], ex_db[2 * q]);
                            }
                        } else {
                            const uint32_t k0 = (t16 >> (4 * q + 0)) & 3u;
                            const uint32_t k1 = (t16 >> (4 * q + 2)) & 3u;
                            if (k0 == 3u || k1 == 3u) {
                                float dr2[2], db2[2], w2[2], g2[2];
                                unpack_cell16(cells[c_off + ci], dr2, db2, w2, g2);
                                if (k0 == 3u) { dr2[0] = ex_dr[2 * q + 0]; db2[0] = ex_db[2 * q + 0]; }
                                if (k1 == 3u) { dr2[1] = ex_dr[2 * q + 1]; db2[1] = ex_db[2 * q + 1]; }
                                cells[c_off + ci] = pack_cell16(dr2, db2, w2, g2);
                            }
                        }
                    }
                }
            }
        });

        par_rows(ph, [&](int py0, int py1, int) {
            for (int py = py0; py < py1; ++py) {
                for (int px = 0; px < pw; ++px) {
                    const uint32_t tp = topo[p_off + static_cast<size_t>(py) * pw + px];
                    uint32_t emask = 0u, smask = 0u;
                    if (px + 1 < pw) {
                        const uint32_t te = topo[p_off + static_cast<size_t>(py) * pw + (px + 1)];
                        for (int row = 0; row < 2; ++row) {
                            const int cy = 2 * py + row, cx_l = 2 * px + 1, cx_r = 2 * px + 2;
                            if (cy >= ch || cx_r >= cw) continue;
                            const size_t ci_l = static_cast<size_t>(cy) * cw + cx_l;
                            uint32_t sub_e = 0u;
                            if (lv == 0) {
                                float ce = 0.0f, cs = 0.0f; unpack_f16x2(gc_fine[ci_l], ce, cs);
                                sub_e = (ce > kOpenThr) ? 1u : 0u;
                            } else {
                                sub_e = (topo[c_off + ci_l] >> 16) & 0xFu;
                            }
                            const int q_l = row * 2 + 1, q_r = row * 2 + 0;
                            for (int sl = 0; sl < 2; ++sl) {
                                const uint32_t kl = (tp >> (2 * (2 * q_l + sl))) & 3u;
                                if (kl != 1u && kl != 2u) continue;
                                for (int sr = 0; sr < 2; ++sr) {
                                    if ((sub_e & (1u << (sl * 2 + sr))) == 0u) continue;
                                    const uint32_t kr = (te >> (2 * (2 * q_r + sr))) & 3u;
                                    if (kr == 1u || kr == 2u) {
                                        emask |= (1u << ((kl - 1u) * 2u + (kr - 1u)));
                                    }
                                }
                            }
                        }
                    }
                    if (py + 1 < ph) {
                        const uint32_t ts = topo[p_off + static_cast<size_t>(py + 1) * pw + px];
                        for (int col = 0; col < 2; ++col) {
                            const int cx = 2 * px + col, cy_t = 2 * py + 1, cy_b = 2 * py + 2;
                            if (cx >= cw || cy_b >= ch) continue;
                            const size_t ci_t = static_cast<size_t>(cy_t) * cw + cx;
                            uint32_t sub_s = 0u;
                            if (lv == 0) {
                                float ce = 0.0f, cs = 0.0f; unpack_f16x2(gc_fine[ci_t], ce, cs);
                                sub_s = (cs > kOpenThr) ? 1u : 0u;
                            } else {
                                sub_s = (topo[c_off + ci_t] >> 20) & 0xFu;
                            }
                            const int q_t = 2 + col, q_b = col;
                            for (int st_i = 0; st_i < 2; ++st_i) {
                                const uint32_t kt = (tp >> (2 * (2 * q_t + st_i))) & 3u;
                                if (kt != 1u && kt != 2u) continue;
                                for (int sb_i = 0; sb_i < 2; ++sb_i) {
                                    if ((sub_s & (1u << (st_i * 2 + sb_i))) == 0u) continue;
                                    const uint32_t kb = (ts >> (2 * (2 * q_b + sb_i))) & 3u;
                                    if (kb == 1u || kb == 2u) {
                                        smask |= (1u << ((kt - 1u) * 2u + (kb - 1u)));
                                    }
                                }
                            }
                        }
                    }
                    topo[p_off + static_cast<size_t>(py) * pw + px] = tp | (emask << 16) | (smask << 20);
                }
            }
        });
    }

    // Pass 3 & 4: Coarse diffusion (2 Jacobi passes at lv=5, 1 Jacobi pass at lv=4..1; total radius = 189 <= 192 px!)
    // + Face-consistent bilinear prolongation with Mahalanobis intra-component detail shrinkage
    for (int lv = kGc2sLevels; lv >= 1; --lv) {
        const int ph = lay.lh[lv], pw = lay.lw[lv];
        const int ch = lay.lh[lv - 1], cw = lay.lw[lv - 1];
        const size_t p_off = lay.c_off[lv];
        const size_t c_off = (lv >= 2) ? lay.c_off[lv - 1] : 0;
        const float edge_lv = std::max(1e-6f, edge_base * std::pow(0.85f, static_cast<float>(lv)));
        const float lum_inv = 1.0f / std::max(1e-12f, 2.0f * edge_lv * edge_lv);
        const float hub_thr = 2.2f * sigma_c_base * std::sqrt(3.2f / static_cast<float>(1 << (2 * lv)));

        const Gc2sCell16B* p_src = nullptr;
        const int n_diff = (lv == kGc2sLevels) ? 2 : 1;
        if ((n_diff & 1) == 0) {
            for (int dp = 0; dp < n_diff; dp += 2) {
                par_rows(ph, [&](int py0, int py1, int) {
                    for (int py = py0; py < py1; ++py) {
                        for (int px = 0; px < pw; ++px) {
                            ping[static_cast<size_t>(py) * pw + px] =
                                eval_coarse_diffuse_cell(py, px, ph, pw, cells.data() + p_off, topo.data() + p_off, lum_inv, hub_thr);
                        }
                    }
                });
                par_rows(ph, [&](int py0, int py1, int) {
                    for (int py = py0; py < py1; ++py) {
                        for (int px = 0; px < pw; ++px) {
                            cells[p_off + static_cast<size_t>(py) * pw + px] =
                                eval_coarse_diffuse_cell(py, px, ph, pw, ping.data(), topo.data() + p_off, lum_inv, hub_thr);
                        }
                    }
                });
            }
            p_src = cells.data() + p_off;
        } else {
            par_rows(ph, [&](int py0, int py1, int) {
                for (int py = py0; py < py1; ++py) {
                    for (int px = 0; px < pw; ++px) {
                        ping[static_cast<size_t>(py) * pw + px] =
                            eval_coarse_diffuse_cell(py, px, ph, pw, cells.data() + p_off, topo.data() + p_off, lum_inv, hub_thr);
                    }
                }
            });
            p_src = ping.data();
        }

        const float gamma_det = kGc2sGammaDet[static_cast<size_t>(lv)];
        const float kShrinkTau = kGc2sShrinkTau[static_cast<size_t>(lv)];
        par_rows(ch, [&](int cy0, int cy1, int) {
            for (int cy = cy0; cy < cy1; ++cy) {
                const int py = cy >> 1;
                const int y1_rep = std::min(H1 - 1, cy << (lv - 1));
                for (int cx = 0; cx < cw; ++cx) {
                    const int px = cx >> 1;
                    const int x1_rep = std::min(W1 - 1, cx << (lv - 1));
                    const int q = ((cy & 1) * 2) + (cx & 1);
                    const size_t pi_rel = static_cast<size_t>(py) * pw + px;
                    const uint32_t tp = topo[p_off + pi_rel];
                    const size_t ci = static_cast<size_t>(cy) * cw + cx;

                    float rr0, rb0, bb0;
                    eval_local_c00_1x(y1_rep, x1_rep, Hh, Wh, guide_half_f4,
                                      pcfi.wb_r2_eta, pcfi.wb_b2_eta, pcfi.var_g_rel, pcfi.var_gm_rel, pcfi.cov_g_gm_rel,
                                      rr0, rb0, bb0);

                    if (lv == 1) {
                        float f_dr = 0.0f, f_db = 0.0f;
                        unpack_f16x2(gc_fine[n0 + ci], f_dr, f_db);
                        const uint32_t code = (tp >> (4 * q)) & 3u;
                        float odr = f_dr, odb = f_db;
                        bool use_bg_slot0 = false;
                        if (allow_island_heal && code == 2u) {
                            float p_dr[2], p_db[2], p_w[2], p_g[2];
                            unpack_cell16(p_src[pi_rel], p_dr, p_db, p_w, p_g);
                            if (p_g[1] < 0.80f && p_w[1] <= 0.50f &&
                                std::fabs(p_g[1] - p_g[0]) <= 1.65f * edge_lv) {
                                const bool open_e = (px + 1 < pw) && (((tp >> 16) & 0xCu) != 0u);
                                const bool open_w = (px > 0) && (((topo[p_off + pi_rel - 1] >> 16) & 0xAu) != 0u);
                                const bool open_s = (py + 1 < ph) && (((tp >> 20) & 0xCu) != 0u);
                                const bool open_n = (py > 0) && (((topo[p_off + pi_rel - pw] >> 20) & 0xAu) != 0u);
                                use_bg_slot0 = !(open_e || open_w || open_s || open_n);
                            }
                        }
                        if (code == 1u || code == 2u || use_bg_slot0) {
                            const int ps = use_bg_slot0 ? 0 : static_cast<int>(code - 1u);
                            const float tau_eff = use_bg_slot0 ? 6.0f : kShrinkTau;
                            float pr_dr = 0.0f, pr_db = 0.0f;
                            prolong_slot_bilinear_open(cy, cx, ph, pw, ps, p_src, topo.data() + p_off, pr_dr, pr_db);
                            const float det_r = f_dr - pr_dr, det_b = f_db - pr_db;
                            const float c_rr = gamma_det * rr0, c_rb = gamma_det * rb0, c_bb = gamma_det * bb0;
                            const float q_amp = (c_rr + c_bb > 1e-30f)
                                ? std::sqrt(std::max(0.0f, psd2x2_quad_inv(c_rr, c_rb, c_bb, pcfi.rank_rel, det_r, det_b, det_r, det_b)))
                                : 1e30f;
                            const float gain = (q_amp > tau_eff) ? (1.0f - tau_eff / q_amp) : 0.0f;
                            odr = pr_dr + gain * det_r;
                            odb = pr_db + gain * det_b;
                        }
                        const float r_dc=kr_q*g0_1x[ci], b_dc=kb_q*g0_1x[ci];
                        odr+=r_dc; odb+=b_dc;
                        if (allow_island_heal && pilA && pilB && pcfi.sqrt_fa_fb > 0.0f)
                            gc2s_restore_paired(cy,cx,H1,W1,pilA,pilB,g0_1x,rr0,bb0,odr,odb);
                        dR[ci] = odr;
                        dB[ci] = odb;
                    } else {
                        float cdr[2], cdb[2], cw_a[2], cg_a[2];
                        unpack_cell16(cells[c_off + ci], cdr, cdb, cw_a, cg_a);
                        for (int s = 0; s < 2; ++s) {
                            if (cw_a[s] <= 0.0f) continue;
                            const uint32_t code = (tp >> (2 * (2 * q + s))) & 3u;
                            bool heal_c3 = allow_island_heal && code == 3u && cg_a[s] < 0.80f;
                            if (heal_c3) {
                                float pr[2], pb[2], pwg[2], pg[2];
                                unpack_cell16(p_src[pi_rel], pr, pb, pwg, pg);
                                heal_c3 = std::fabs(cg_a[s] - pg[0]) <= 1.65f * edge_lv;
                            }
                            if (code == 1u || code == 2u || heal_c3) {
                                const int ps = heal_c3 ? 0 : static_cast<int>(code - 1u);
                                const float tau_eff = heal_c3 ? (1.35f * kShrinkTau) : kShrinkTau;
                                float pr_dr = 0.0f, pr_db = 0.0f;
                                prolong_slot_bilinear_open(cy, cx, ph, pw, ps, p_src, topo.data() + p_off, pr_dr, pr_db);
                                const float det_r = cdr[s] - pr_dr, det_b = cdb[s] - pr_db;
                                const float sc = gamma_det / std::max(0.125f, cw_a[s]);
                                const float c_rr = sc * rr0, c_rb = sc * rb0, c_bb = sc * bb0;
                                const float q_amp = (c_rr + c_bb > 1e-30f)
                                    ? std::sqrt(std::max(0.0f, psd2x2_quad_inv(c_rr, c_rb, c_bb, pcfi.rank_rel, det_r, det_b, det_r, det_b)))
                                    : 1e30f;
                                const float gain = (q_amp > tau_eff) ? (1.0f - tau_eff / q_amp) : 0.0f;
                                cdr[s] = pr_dr + gain * det_r;
                                cdb[s] = pr_db + gain * det_b;
                            }
                        }
                        cells[c_off + ci] = pack_cell16(cdr, cdb, cw_a, cg_a);
                    }
                }
            }
        });
    }

    return lay.total_gc2s_bytes;
}

} // namespace heraw_gc2s

// ============================================================================
// RAW-Domain Motion-Weight Occlusion Refinement
// ============================================================================
namespace heraw_stream_spline {

inline void refine_mw_in_raw_domain(
    const float* raw_anc, const float* raw_cur,
    int sub_H1, int sub_W1, int origin_y_1x, int origin_x_1x,
    const uint8_t cfa6x6[6][6],
    const float* fy_h, const float* fx_h, float* io_mw_h,
    float rv0, float sh0, float rvn, float shn, float sat_anc, float sat_cur, float deghost_str,
    int n_threads = 1
) noexcept {
    const int sub_Hh = sub_H1 / 2, sub_Wh = sub_W1 / 2;
    if (sub_Hh <= 2 || sub_Wh <= 2 || !raw_anc || !raw_cur || !fy_h || !fx_h || !io_mw_h) return;
    std::vector<float> gh0(static_cast<size_t>(sub_Hh) * static_cast<size_t>(sub_Wh), 0.0f);
    std::vector<float> ghn(static_cast<size_t>(sub_Hh) * static_cast<size_t>(sub_Wh), 0.0f);
    const int eff_nt = (sub_Hh >= 128 && n_threads > 1) ? std::min(n_threads, (sub_Hh + 63) / 64) : 1;
    auto run_par = [&](auto&& fn) {
        if (eff_nt <= 1) {
            fn(0, sub_Hh);
        } else {
            std::vector<hqp::Thread> pool;
            pool.reserve(static_cast<size_t>(eff_nt - 1));
            for (int t = 1; t < eff_nt; ++t) {
                const int r0 = (sub_Hh * t) / eff_nt;
                const int r1 = (sub_Hh * (t + 1)) / eff_nt;
                pool.emplace_back([r0, r1, &fn]() { fn(r0, r1); });
            }
            fn(0, sub_Hh / eff_nt);
            for (auto& th : pool) th.join();
        }
    };
    run_par([&](int r0, int r1) {
        for (int rh = r0; rh < r1; ++rh) {
            for (int ch = 0; ch < sub_Wh; ++ch) {
                float s0 = 0.0f, sn = 0.0f;
                int cnt = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    const int y = 2 * rh + dy;
                    const uint8_t* rcfa = cfa6x6[(origin_y_1x + y) % 6];
                    for (int dx = 0; dx < 2; ++dx) {
                        const int x = 2 * ch + dx;
                        if (rcfa[(origin_x_1x + x) % 6] == 1) {
                            s0 += raw_anc[static_cast<size_t>(y) * sub_W1 + x];
                            sn += raw_cur[static_cast<size_t>(y) * sub_W1 + x];
                            ++cnt;
                        }
                    }
                }
                const float inv_c = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
                const size_t hi = static_cast<size_t>(rh) * sub_Wh + ch;
                gh0[hi] = s0 * inv_c;
                ghn[hi] = sn * inv_c;
            }
        }
    });
    const float dg_mul = 1.0f / std::max(0.35f, deghost_str);
    run_par([&](int r0, int r1) {
        for (int rh = r0; rh < r1; ++rh) {
            const int rm = std::max(0, rh - 1), rp = std::min(sub_Hh - 1, rh + 1);
            for (int ch = 0; ch < sub_Wh; ++ch) {
                const int cm = std::max(0, ch - 1), cp = std::min(sub_Wh - 1, ch + 1);
                const size_t hi = static_cast<size_t>(rh) * sub_Wh + ch;
                const float yw = static_cast<float>(rh) + fy_h[hi];
                const float xw = static_cast<float>(ch) + fx_h[hi];
                if (yw < -0.5f || yw > static_cast<float>(sub_Hh - 1) + 0.5f ||
                    xw < -0.5f || xw > static_cast<float>(sub_Wh - 1) + 0.5f) {
                    io_mw_h[hi] = 0.0f;
                    continue;
                }
                const float ywc = heraw_geom::clamp_val(yw, 0.0f, static_cast<float>(sub_Hh - 1));
                const float xwc = heraw_geom::clamp_val(xw, 0.0f, static_cast<float>(sub_Wh - 1));
                const int iy0 = heraw_geom::clamp_val(static_cast<int>(std::floor(ywc)), 0, sub_Hh - 1);
                const int ix0 = heraw_geom::clamp_val(static_cast<int>(std::floor(xwc)), 0, sub_Wh - 1);
                const int iy1 = std::min(sub_Hh - 1, iy0 + 1), ix1 = std::min(sub_Wh - 1, ix0 + 1);
                const float wy = ywc - static_cast<float>(iy0), wx = xwc - static_cast<float>(ix0);
                const float gw = (1.0f - wy) * ((1.0f - wx) * ghn[static_cast<size_t>(iy0) * sub_Wh + ix0] + wx * ghn[static_cast<size_t>(iy0) * sub_Wh + ix1]) +
                                 wy * ((1.0f - wx) * ghn[static_cast<size_t>(iy1) * sub_Wh + ix0] + wx * ghn[static_cast<size_t>(iy1) * sub_Wh + ix1]);
                const float g0 = gh0[hi];
                const bool cens0 = (g0 >= 0.90f * sat_anc);
                const bool censn = (gw >= 0.90f * sat_cur);
                if (cens0 && censn) continue;
                float gmin = g0, gmax = g0;
                for (int rr : {rm, rh, rp}) {
                    for (int cc : {cm, ch, cp}) {
                        const float gv = gh0[static_cast<size_t>(rr) * sub_Wh + cc];
                        gmin = std::min(gmin, gv);
                        gmax = std::max(gmax, gv);
                    }
                }
                const float inv_dy = 1.0f / static_cast<float>(std::max(1, rp - rm));
                const float inv_dx = 1.0f / static_cast<float>(std::max(1, cp - cm));
                const float grad_h = std::hypot(
                    (gh0[static_cast<size_t>(rh) * sub_Wh + cp] - gh0[static_cast<size_t>(rh) * sub_Wh + cm]) * inv_dx,
                    (gh0[static_cast<size_t>(rp) * sub_Wh + ch] - gh0[static_cast<size_t>(rm) * sub_Wh + ch]) * inv_dy);
                const float edge_tol = std::min(0.36f * (gmax - gmin), 0.68f * grad_h);
                const float iv = std::max(0.0f, 0.5f * (std::min(g0, sat_anc) + std::min(gw, sat_cur)));
                const float sig_d = std::sqrt(std::max(1e-12f, 0.5f * ((rv0 + sh0 * iv) + (rvn + shn * iv))));
                const float thr = dg_mul * (4.2f * sig_d + edge_tol + 0.002f);
                float diff = 0.0f;
                if (cens0) {
                    diff = std::max(0.0f, g0 - gw);
                } else if (censn) {
                    diff = std::max(0.0f, gw - g0);
                } else {
                    diff = std::fabs(gw - g0);
                }
                if (diff > thr) {
                    const float gate = heraw_geom::clamp_val((2.2f * thr - diff) / std::max(1e-6f, 1.2f * thr), 0.0f, 1.0f);
                    io_mw_h[hi] = std::min(io_mw_h[hi], gate * gate * (3.0f - 2.0f * gate));
                }
            }
        }
    });
}

} // namespace heraw_stream_spline

namespace heraw_c7 {

enum class C7Provenance : uint8_t {
    EXIF_BRACKET = 0,
    NO_PIXEL_PROPOSAL = 1,
    COHERENT_GLOBAL_DOSE = 2,
    MATCHED_SAME_DOSE = 3,
    PIXEL_UNCERTAIN = 4,
};

inline const char* c7_provenance_name(C7Provenance p) noexcept {
    switch (p) {
        case C7Provenance::EXIF_BRACKET: return "EXIF_BRACKET";
        case C7Provenance::NO_PIXEL_PROPOSAL: return "NO_PIXEL_PROPOSAL";
        case C7Provenance::COHERENT_GLOBAL_DOSE: return "COHERENT_GLOBAL_DOSE";
        case C7Provenance::MATCHED_SAME_DOSE: return "MATCHED_SAME_DOSE";
        case C7Provenance::PIXEL_UNCERTAIN: return "PIXEL_UNCERTAIN";
    }
    return "PIXEL_UNCERTAIN";
}

struct C7LandmarkEvidence {
    C7Provenance provenance = C7Provenance::NO_PIXEL_PROPOSAL;
    int tiles_matched = 0;
    int tiles_agree = 0;
    int quadrants = 0;
    float landmark_ev = 0.0f;
    bool has_frame_rel_ev = false;
    std::vector<float> frame_rel_ev; // log2(I_n / I_0) when all frames are landmark-certified
};

struct PairLandmarkStats {
    int tiles = 0;
    int agree = 0;
    int quadrants = 0;
    float center_ev = 0.0f;
    bool coherent = false;
};

namespace detail {

inline float pct_inplace(std::vector<float>& v, float q) noexcept {
    if (v.empty()) return 0.0f;
    const int n = static_cast<int>(v.size());
    const int idx = heraw_geom::clamp_val(static_cast<int>(std::lrintf(q * static_cast<float>(n - 1))), 0, n - 1);
    std::nth_element(v.begin(), v.begin() + idx, v.end());
    return v[static_cast<size_t>(idx)];
}

} // namespace detail

inline void box_downsample_overview(
    const float* src, int src_h, int src_w,
    std::vector<float>& dst, int& out_h, int& out_w
) {
    if (!src || src_h <= 0 || src_w <= 0) {
        dst.clear();
        out_h = 0;
        out_w = 0;
        return;
    }
    const int s = std::max(1, (std::max(src_h, src_w) + 143) / 144);
    out_h = src_h / s;
    out_w = src_w / s;
    if (out_h <= 0 || out_w <= 0) {
        dst.clear();
        return;
    }
    dst.resize(static_cast<size_t>(out_h) * static_cast<size_t>(out_w));
    if (s == 1) {
        std::memcpy(dst.data(), src, dst.size() * sizeof(float));
        return;
    }
    const double inv_area = 1.0 / (static_cast<double>(s) * static_cast<double>(s));
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            double sum = 0.0;
            for (int j = 0; j < s; ++j) {
                const float* row = src + static_cast<size_t>(y * s + j) * static_cast<size_t>(src_w) + static_cast<size_t>(x * s);
                for (int i = 0; i < s; ++i) sum += static_cast<double>(row[i]);
            }
            dst[static_cast<size_t>(y) * static_cast<size_t>(out_w) + static_cast<size_t>(x)] = static_cast<float>(sum * inv_area);
        }
    }
}

inline PairLandmarkStats match_pair_landmarks(const float* a, const float* b, int h, int w) {
    PairLandmarkStats res;
    if (!a || !b || h < 64 || w < 64) return res;
    const int rad = std::min(18, std::min(h, w) / 5);
    constexpr int half = 6;
    constexpr int side = 2 * half + 1;
    constexpr int count = side * side;
    struct Hit {
        int y = 0;
        int x = 0;
        double score = -2.0;
        double other = -2.0;
    };
    struct Cand {
        double r = -2.0;
        int yy = 0;
        int xx = 0;
    };
    auto match = [&](const float* p_ref, const float* p_tgt, int y, int x) noexcept -> Hit {
        Hit best;
        std::array<float, count> ref{};
        double mean = 0.0;
        for (int j = -half, k = 0; j <= half; ++j) {
            const float* row = p_ref + static_cast<size_t>(y + j) * static_cast<size_t>(w) + static_cast<size_t>(x);
            for (int i = -half; i <= half; ++i) {
                const float v = row[i];
                ref[static_cast<size_t>(k++)] = v;
                mean += static_cast<double>(v);
            }
        }
        const float mean_f = static_cast<float>(mean / static_cast<double>(count));
        double norm = 0.0;
        for (float& v : ref) {
            v -= mean_f;
            norm += static_cast<double>(v) * static_cast<double>(v);
        }
        if (!(norm >= 1e-10)) return best;
        std::array<Cand, 1369> peaks{};
        int n_peaks = 0;
        const int yy0 = std::max(half, y - rad);
        const int yy1 = std::min(h - half - 1, y + rad);
        const int xx0 = std::max(half, x - rad);
        const int xx1 = std::min(w - half - 1, x + rad);
        for (int yy = yy0; yy <= yy1; ++yy) {
            for (int xx = xx0; xx <= xx1; ++xx) {
                double sum = 0.0, sq = 0.0, dot = 0.0;
                for (int j = -half, k = 0; j <= half; ++j) {
                    const float* row = p_tgt + static_cast<size_t>(yy + j) * static_cast<size_t>(w) + static_cast<size_t>(xx);
                    for (int i = -half; i <= half; ++i) {
                        const double v = static_cast<double>(row[i]);
                        sum += v;
                        sq += v * v;
                        dot += v * static_cast<double>(ref[static_cast<size_t>(k++)]);
                    }
                }
                const double denom_sq = norm * (sq - (sum * sum) / static_cast<double>(count));
                const double r = dot / std::sqrt(std::max(1e-20, denom_sq));
                if (n_peaks < static_cast<int>(peaks.size())) {
                    peaks[static_cast<size_t>(n_peaks++)] = {r, yy, xx};
                }
                if (r > best.score) {
                    best.score = r;
                    best.y = yy;
                    best.x = xx;
                }
            }
        }
        for (int pi = 0; pi < n_peaks; ++pi) {
            const auto& pk = peaks[static_cast<size_t>(pi)];
            if (std::hypot(static_cast<double>(pk.yy - best.y), static_cast<double>(pk.xx - best.x)) > 3.0) {
                best.other = std::max(best.other, pk.r);
            }
        }
        return best;
    };

    std::vector<std::pair<int, float>> votes;
    votes.reserve(16);
    std::vector<float> ev;
    ev.reserve(count);
    for (int gy = 0; gy < 4; ++gy) {
        for (int gx = 0; gx < 4; ++gx) {
            const int y = (2 * gy + 1) * h / 8;
            const int x = (2 * gx + 1) * w / 8;
            const Hit f = match(a, b, y, x);
            if (f.score < 0.85 || (f.score - f.other) < 0.035) continue;
            const Hit r = match(b, a, f.y, f.x);
            if (r.score < 0.85 || (r.score - r.other) < 0.035 ||
                std::hypot(static_cast<double>(r.y - y), static_cast<double>(r.x - x)) > 1.5) {
                continue;
            }
            ev.clear();
            for (int dy = -half; dy <= half; ++dy) {
                const float* ra = a + static_cast<size_t>(y + dy) * static_cast<size_t>(w) + static_cast<size_t>(x);
                const float* rb = b + static_cast<size_t>(f.y + dy) * static_cast<size_t>(w) + static_cast<size_t>(f.x);
                for (int dx = -half; dx <= half; ++dx) {
                    const float u = ra[dx];
                    const float v = rb[dx];
                    if (u > 0.01f && v > 0.01f && u < 0.72f && v < 0.72f && std::isfinite(u + v)) {
                        ev.push_back(std::log2(v / u));
                    }
                }
            }
            if (ev.size() < static_cast<size_t>(count / 2)) continue;
            const float mid = detail::pct_inplace(ev, 0.5f);
            for (float& e : ev) e = std::fabs(e - mid);
            if (detail::pct_inplace(ev, 0.75f) > 0.22f) continue;
            votes.emplace_back(4 * gy + gx, mid);
        }
    }

    res.tiles = static_cast<int>(votes.size());
    if (votes.empty()) return res;
    std::vector<float> vv;
    vv.reserve(votes.size());
    for (const auto& p : votes) vv.push_back(p.second);
    res.center_ev = detail::pct_inplace(vv, 0.5f);
    std::array<bool, 4> qmask{};
    int agree = 0;
    for (const auto& p : votes) {
        if (std::fabs(p.second - res.center_ev) <= 0.22f) {
            ++agree;
            const int gy = p.first / 4;
            const int gx = p.first % 4;
            qmask[static_cast<size_t>((gy / 2) * 2 + (gx / 2))] = true;
        }
    }
    res.agree = agree;
    res.quadrants = static_cast<int>(std::count(qmask.begin(), qmask.end(), true));
    res.coherent = (res.agree >= 8 && res.quadrants >= 3 && 4 * res.agree >= 3 * res.tiles);
    return res;
}

inline C7LandmarkEvidence evaluate_c7_on_overviews(
    const std::vector<std::vector<float>>& ov,
    int ov_h, int ov_w,
    const std::vector<float>& meds
) {
    C7LandmarkEvidence out;
    out.provenance = C7Provenance::PIXEL_UNCERTAIN;
    const int N = static_cast<int>(ov.size());
    if (N < 2 || ov_h < 64 || ov_w < 64) return out;
    for (int n = 0; n < N; ++n) {
        if (ov[static_cast<size_t>(n)].size() != static_cast<size_t>(ov_h) * static_cast<size_t>(ov_w)) return out;
    }

    int lo = 0, hi = N - 1;
    float m_lo = 1e30f, m_hi = -1.0f;
    for (int n = 0; n < N && n < static_cast<int>(meds.size()); ++n) {
        const float mv = meds[static_cast<size_t>(n)];
        if (mv > 0.005f) {
            if (mv < m_lo) { m_lo = mv; lo = n; }
            if (mv > m_hi) { m_hi = mv; hi = n; }
        }
    }
    if (lo == hi) {
        lo = 0;
        hi = N - 1;
    }

    struct PairEntry {
        int a = -1;
        int b = -1;
        PairLandmarkStats st;
    };
    std::vector<PairEntry> cache;
    cache.reserve(static_cast<size_t>(2 * N + 2));
    auto get_pair = [&](int a, int b) -> PairLandmarkStats {
        if (a == b) return PairLandmarkStats{16, 16, 4, 0.0f, true};
        for (const auto& e : cache) {
            if (e.a == a && e.b == b) return e.st;
            if (e.a == b && e.b == a) {
                PairLandmarkStats inv = e.st;
                inv.center_ev = -inv.center_ev;
                return inv;
            }
        }
        PairLandmarkStats st = match_pair_landmarks(
            ov[static_cast<size_t>(a)].data(), ov[static_cast<size_t>(b)].data(), ov_h, ov_w);
        cache.push_back({a, b, st});
        return st;
    };

    const PairLandmarkStats p_lohi = get_pair(lo, hi);
    out.tiles_matched = p_lohi.tiles;
    out.tiles_agree = p_lohi.agree;
    out.quadrants = p_lohi.quadrants;
    out.landmark_ev = p_lohi.center_ev;

    // Evaluate star (0, n) and chain (n-1, n) pairs
    std::vector<uint8_t> cert(static_cast<size_t>(N), 0);
    std::vector<float> rel_ev(static_cast<size_t>(N), 0.0f);
    std::vector<PairLandmarkStats> span_edges;
    span_edges.reserve(static_cast<size_t>(N));
    cert[0] = 1;

    PairLandmarkStats best_global_pair{};
    bool any_coherent_mid = false;
    const int max_graph_n = std::min(N, 32);
    for (int n = 1; n < max_graph_n; ++n) {
        const PairLandmarkStats p_star = get_pair(0, n);
        if (p_star.coherent) {
            if (std::fabs(p_star.center_ev) > 0.65f &&
                std::fabs(p_star.center_ev) > std::fabs(best_global_pair.center_ev)) {
                best_global_pair = p_star;
            } else if (std::fabs(p_star.center_ev) > 0.22f && std::fabs(p_star.center_ev) <= 0.65f) {
                any_coherent_mid = true;
            }
            cert[static_cast<size_t>(n)] = 1;
            rel_ev[static_cast<size_t>(n)] = p_star.center_ev;
            span_edges.push_back(p_star);
            continue;
        }
        const PairLandmarkStats p_chain = get_pair(n - 1, n);
        if (p_chain.coherent) {
            if (std::fabs(p_chain.center_ev) > 0.65f &&
                std::fabs(p_chain.center_ev) > std::fabs(best_global_pair.center_ev)) {
                best_global_pair = p_chain;
            } else if (std::fabs(p_chain.center_ev) > 0.22f && std::fabs(p_chain.center_ev) <= 0.65f) {
                any_coherent_mid = true;
            }
            if (cert[static_cast<size_t>(n - 1)]) {
                cert[static_cast<size_t>(n)] = 1;
                rel_ev[static_cast<size_t>(n)] = rel_ev[static_cast<size_t>(n - 1)] + p_chain.center_ev;
                span_edges.push_back(p_chain);
            }
        }
    }

    bool all_cert = (N <= max_graph_n);
    for (int n = 0; n < max_graph_n && all_cert; ++n) {
        if (!cert[static_cast<size_t>(n)]) all_cert = false;
    }
    if (all_cert) {
        out.has_frame_rel_ev = true;
        out.frame_rel_ev = rel_ev;
    }

    if (p_lohi.coherent && std::fabs(p_lohi.center_ev) > 0.65f) {
        out.provenance = C7Provenance::COHERENT_GLOBAL_DOSE;
        return out;
    }
    if (best_global_pair.coherent && std::fabs(best_global_pair.center_ev) > 0.65f) {
        out.provenance = C7Provenance::COHERENT_GLOBAL_DOSE;
        out.tiles_matched = best_global_pair.tiles;
        out.tiles_agree = best_global_pair.agree;
        out.quadrants = best_global_pair.quadrants;
        out.landmark_ev = std::fabs(best_global_pair.center_ev);
        return out;
    }
    if (all_cert && !span_edges.empty()) {
        const auto [mn_it, mx_it] = std::minmax_element(rel_ev.begin(), rel_ev.end());
        const float span_ev = *mx_it - *mn_it;
        int min_tiles = span_edges[0].tiles;
        int min_agree = span_edges[0].agree;
        int min_quads = span_edges[0].quadrants;
        bool all_steps_small = true;
        for (const auto& e : span_edges) {
            min_tiles = std::min(min_tiles, e.tiles);
            min_agree = std::min(min_agree, e.agree);
            min_quads = std::min(min_quads, e.quadrants);
            if (std::fabs(e.center_ev) > 0.22f) all_steps_small = false;
        }
        if (span_ev > 0.65f) {
            out.provenance = C7Provenance::COHERENT_GLOBAL_DOSE;
            if (!p_lohi.coherent) {
                out.tiles_matched = min_tiles;
                out.tiles_agree = min_agree;
                out.quadrants = min_quads;
                out.landmark_ev = span_ev;
            }
            return out;
        }
        if (span_ev <= 0.22f && all_steps_small && !any_coherent_mid) {
            out.provenance = C7Provenance::MATCHED_SAME_DOSE;
            if (!p_lohi.coherent) {
                out.tiles_matched = min_tiles;
                out.tiles_agree = min_agree;
                out.quadrants = min_quads;
                out.landmark_ev = rel_ev[static_cast<size_t>(hi)] - rel_ev[static_cast<size_t>(lo)];
            }
            return out;
        }
    }
    if (p_lohi.coherent && std::fabs(p_lohi.center_ev) <= 0.22f && !any_coherent_mid) {
        out.provenance = C7Provenance::MATCHED_SAME_DOSE;
        return out;
    }
    return out;
}

} // namespace heraw_c7
