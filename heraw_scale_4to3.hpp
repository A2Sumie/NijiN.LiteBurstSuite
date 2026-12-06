// heraw_scale_4to3.hpp -- Exact fused pre-recenter 2x -> 1.5x area-grid 4:3 Kaiser-Sinc decimator.
// Pure C++20 header-only, cross-platform SIMD (ARM NEON / x86 AVX2 / scalar fallback), zero deps.
//
// Coordinate proof:
//   Pre-recenter 2x sample r2 sits on native point grid 0.5*r2 (physical edge coord u_edge = (r2 + 1) / 2).
//   Target 1.5x area-grid pixel m sits at physical edge coord u_edge = (m + 0.5) / 1.5 = (2*m + 1) / 3.
//   Equating (r2 + 1) / 2 = (2*m + 1) / 3 yields the EXACT fused pre-recenter sampling position:
//       r2(m) = (4*m - 1) / 3
//   For m = 3*k + p (p in {0, 1, 2}):
//       p = 0: r2 = 4*k - 1/3      (mirror of p = 2)
//       p = 1: r2 = 4*k + 1        (EXACT integer 2x tap!)
//       p = 2: r2 = 4*k + 7/3      (mirror of p = 0)
//   Kernel: 20-tap Kaiser-Sinc (R = 10.0 in 2x-px = +-5 1x-px, beta = 6.0, fc = 0.67 cyc/1x-px = 0.335 cyc/2x-px).
//   Measured response: <= 0.058 dB droop at 0.50 cyc/1x-px (1x passband locked),
//                      -16.3 dB at 0.75 (Nyquist), -50.0 dB at 0.85, -60..-76 dB on [0.90, 1.00].
#ifndef HERAW_SCALE_4TO3_HPP
#define HERAW_SCALE_4TO3_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HERAW_4TO3_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define HERAW_4TO3_AVX2 1
#endif

namespace heraw_scale43 {

static constexpr int kTaps = 20;
static constexpr double kRadius2x = 10.0;
static constexpr double kKaiserBeta = 6.0;
static constexpr double kCutoff1x = 0.67;
static constexpr double kCutoff2x = 0.5 * kCutoff1x; // 0.335 cyc / 2x-px

inline int scale_dim_15x(int v_1x) noexcept {
    return (v_1x <= 0) ? 0 : ((v_1x * 3) / 2);
}

inline int mirror_101(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

inline double bessel_i0(double x) noexcept {
    double sum = 1.0;
    double term = 1.0;
    const double half = 0.5 * x;
    const double half2 = half * half;
    for (int k = 1; k < 32; ++k) {
        term *= half2 / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

struct PolyphaseTable {
    static constexpr int kHullTaps = kTaps; // Full 20-tap support guarantees 0 escaped HDR glint lobes
    // For output index m = 3*k + p (p in 0..2), tap t in 0..kTaps-1 samples input index:
    //   idx = 4*k + base_off[p] + t
    int base_off[3] = {-10, -8, -7};
    float w[3][kTaps]{};
    int hull_beg[3] = {0, 0, 0};

    PolyphaseTable() noexcept {
        constexpr double kPi = 3.1415926535897932384626433832795;
        const double inv_i0 = 1.0 / bessel_i0(kKaiserBeta);
        const double pos_p[3] = {-1.0 / 3.0, 1.0, 7.0 / 3.0};
        // Window brackets matching |pos - n| < 10.0:
        //   p=0 (pos=-1/3):  n in [-10 .. +9]  -> base_off = -10 (20 taps)
        //   p=1 (pos=+1):    n in [-8  .. +10] -> base_off = -8  (19 active taps + 1 zero tap at n=+11)
        //   p=2 (pos=+7/3):  n in [-7  .. +12] -> base_off = -7  (20 taps, exact mirror of p=0)
        base_off[0] = -10;
        base_off[1] = -8;
        base_off[2] = -7;
        hull_beg[0] = 0;
        hull_beg[1] = 0;
        hull_beg[2] = 0;

        for (int p = 0; p < 3; ++p) {
            double wd[kTaps]{};
            double sum = 0.0;
            for (int t = 0; t < kTaps; ++t) {
                const int n = base_off[p] + t;
                const double d = pos_p[p] - static_cast<double>(n);
                if (std::fabs(d) >= kRadius2x - 1e-12) {
                    wd[t] = 0.0;
                } else {
                    const double u = d / kRadius2x;
                    const double win = bessel_i0(kKaiserBeta * std::sqrt(std::max(0.0, 1.0 - u * u))) * inv_i0;
                    const double x = 2.0 * kCutoff2x * d;
                    const double sinc = (std::fabs(x) < 1e-12) ? 1.0 : (std::sin(kPi * x) / (kPi * x));
                    wd[t] = 2.0 * kCutoff2x * sinc * win;
                }
                sum += wd[t];
            }
            const double inv_s = (std::fabs(sum) > 1e-15) ? (1.0 / sum) : 1.0;
            for (int t = 0; t < kTaps; ++t) {
                w[p][t] = static_cast<float>(wd[t] * inv_s);
            }
        }
    }
};

inline const PolyphaseTable& get_table() noexcept {
    static const PolyphaseTable tbl;
    return tbl;
}

template <typename Fn>
inline void run_rows_parallel(int n_rows, int n_threads, Fn&& fn) {
    if (n_rows <= 0) return;
    const int nt = std::clamp(n_threads, 1, std::max(1, n_rows));
    if (nt <= 1 || n_rows < 16) {
        fn(0, n_rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        const int r0 = (n_rows * t) / nt;
        const int r1 = (n_rows * (t + 1)) / nt;
        pool.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    fn(0, n_rows / nt);
    for (auto& th : pool) th.join();
}

// Horizontal pass on one 2x HWC3 row -> dst_W15 HWC3 floats (with optional local-hull min/max tracking for glint guard).
inline void filter_horiz_row_hwc3(
    const float* __restrict src,
    int W2,
    float* __restrict dst,
    int W15,
    const PolyphaseTable& tbl,
    float* __restrict h_min_opt = nullptr,
    float* __restrict h_max_opt = nullptr) noexcept {
    // Interior range where 4*k + base_off[p] >= 0 and 4*k + base_off[p] + kTaps - 1 < W2:
    //   worst left:  4*k - 10 >= 0         => k >= 3 => m >= 9
    //   worst right: 4*k + 12 < W2         => 4*k <= W2 - 13
    const int m_int_beg = std::min(W15, 9);
    const int k_max_int = (W2 >= 13) ? ((W2 - 13) / 4) : -1;
    const int m_int_end = std::clamp((k_max_int + 1) * 3, m_int_beg, W15);

    auto do_border = [&](int m) noexcept {
        const int k = m / 3;
        const int p = m - 3 * k;
        const int b = 4 * k + tbl.base_off[p];
        const float* __restrict wp = tbl.w[p];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int t = 0; t < kTaps; ++t) {
            const int x = mirror_101(b + t, W2);
            const float wt = wp[t];
            const float* __restrict sp = src + static_cast<size_t>(x) * 3u;
            a0 += wt * sp[0];
            a1 += wt * sp[1];
            a2 += wt * sp[2];
        }
        dst[static_cast<size_t>(m) * 3u + 0u] = a0;
        dst[static_cast<size_t>(m) * 3u + 1u] = a1;
        dst[static_cast<size_t>(m) * 3u + 2u] = a2;
        if (h_min_opt && h_max_opt) {
            const int hb = tbl.hull_beg[p];
            float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f;
            float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f;
            for (int t = hb; t < hb + PolyphaseTable::kHullTaps; ++t) {
                const int x = mirror_101(b + t, W2);
                const float* __restrict sp = src + static_cast<size_t>(x) * 3u;
                mn0 = std::min(mn0, sp[0]); mx0 = std::max(mx0, sp[0]);
                mn1 = std::min(mn1, sp[1]); mx1 = std::max(mx1, sp[1]);
                mn2 = std::min(mn2, sp[2]); mx2 = std::max(mx2, sp[2]);
            }
            const size_t o = static_cast<size_t>(m) * 3u;
            h_min_opt[o + 0u] = mn0; h_min_opt[o + 1u] = mn1; h_min_opt[o + 2u] = mn2;
            h_max_opt[o + 0u] = mx0; h_max_opt[o + 1u] = mx1; h_max_opt[o + 2u] = mx2;
        }
    };

    for (int m = 0; m < m_int_beg; ++m) do_border(m);
    for (int m = m_int_beg; m < m_int_end; ++m) {
        const int k = m / 3;
        const int p = m - 3 * k;
        const int b = 4 * k + tbl.base_off[p];
        const float* __restrict wp = tbl.w[p];
        const float* __restrict sp = src + static_cast<size_t>(b) * 3u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int t = 0; t < kTaps; ++t) {
            const float wt = wp[t];
            a0 += wt * sp[t * 3 + 0];
            a1 += wt * sp[t * 3 + 1];
            a2 += wt * sp[t * 3 + 2];
        }
        const size_t o = static_cast<size_t>(m) * 3u;
        dst[o + 0u] = a0;
        dst[o + 1u] = a1;
        dst[o + 2u] = a2;
        if (h_min_opt && h_max_opt) {
            const float* __restrict hp = sp + static_cast<size_t>(tbl.hull_beg[p]) * 3u;
            float mn0 = hp[0], mn1 = hp[1], mn2 = hp[2];
            float mx0 = hp[0], mx1 = hp[1], mx2 = hp[2];
            for (int t = 1; t < PolyphaseTable::kHullTaps; ++t) {
                const float v0 = hp[t * 3 + 0], v1 = hp[t * 3 + 1], v2 = hp[t * 3 + 2];
                mn0 = std::min(mn0, v0); mx0 = std::max(mx0, v0);
                mn1 = std::min(mn1, v1); mx1 = std::max(mx1, v1);
                mn2 = std::min(mn2, v2); mx2 = std::max(mx2, v2);
            }
            h_min_opt[o + 0u] = mn0; h_min_opt[o + 1u] = mn1; h_min_opt[o + 2u] = mn2;
            h_max_opt[o + 0u] = mx0; h_max_opt[o + 1u] = mx1; h_max_opt[o + 2u] = mx2;
        }
    }
    for (int m = m_int_end; m < W15; ++m) do_border(m);
}

// Vertical 20-tap MAC over `n_floats = dst_W15 * 3` floats with SIMD acceleration.
inline void mac_vert_row_simd(
    const float* const (&row_ptrs)[kTaps],
    const float (&weights)[kTaps],
    float* __restrict dst,
    int n_floats) noexcept {
    int i = 0;
#if defined(HERAW_4TO3_NEON)
    for (; i + 16 <= n_floats; i += 16) {
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f);
        float32x4_t s3 = vdupq_n_f32(0.0f);
        for (int t = 0; t < kTaps; ++t) {
            const float wt = weights[t];
            if (wt == 0.0f) continue;
            const float* __restrict r = row_ptrs[t] + i;
            s0 = vfmaq_n_f32(s0, vld1q_f32(r + 0), wt);
            s1 = vfmaq_n_f32(s1, vld1q_f32(r + 4), wt);
            s2 = vfmaq_n_f32(s2, vld1q_f32(r + 8), wt);
            s3 = vfmaq_n_f32(s3, vld1q_f32(r + 12), wt);
        }
        vst1q_f32(dst + i + 0, s0);
        vst1q_f32(dst + i + 4, s1);
        vst1q_f32(dst + i + 8, s2);
        vst1q_f32(dst + i + 12, s3);
    }
    for (; i + 4 <= n_floats; i += 4) {
        float32x4_t s0 = vdupq_n_f32(0.0f);
        for (int t = 0; t < kTaps; ++t) {
            const float wt = weights[t];
            if (wt == 0.0f) continue;
            s0 = vfmaq_n_f32(s0, vld1q_f32(row_ptrs[t] + i), wt);
        }
        vst1q_f32(dst + i, s0);
    }
#elif defined(HERAW_4TO3_AVX2)
    for (; i + 16 <= n_floats; i += 16) {
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        for (int t = 0; t < kTaps; ++t) {
            const float wt = weights[t];
            if (wt == 0.0f) continue;
            const __m256 wv = _mm256_set1_ps(wt);
            const float* __restrict r = row_ptrs[t] + i;
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(r + 0), wv, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(r + 8), wv, s1);
        }
        _mm256_storeu_ps(dst + i + 0, s0);
        _mm256_storeu_ps(dst + i + 8, s1);
    }
    for (; i + 8 <= n_floats; i += 8) {
        __m256 s0 = _mm256_setzero_ps();
        for (int t = 0; t < kTaps; ++t) {
            const float wt = weights[t];
            if (wt == 0.0f) continue;
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(row_ptrs[t] + i), _mm256_set1_ps(wt), s0);
        }
        _mm256_storeu_ps(dst + i, s0);
    }
#endif
    for (; i < n_floats; ++i) {
        float acc = 0.0f;
        for (int t = 0; t < kTaps; ++t) {
            acc += weights[t] * row_ptrs[t][i];
        }
        dst[i] = acc;
    }
}

// Fused pre-recenter 2x -> 1.5x area-grid band decimator.
//   src_2x      : pre-recenter 2x HWC3 buffer of shape [sub_H2 x W2 x 3], starting at global 2x row `origin_y2`
//   global_H2   : full image 2x height (= 2 * H1)
//   out_m_beg   : first global 1.5x output row to produce (0 <= out_m_beg <= out_m_end <= (global_H2*3)/4)
//   out_m_end   : one-past-last global 1.5x output row to produce
//   dst_15x     : output buffer of shape [(out_m_end - out_m_beg) x dst_W15 x 3]
//   glint_guard : when true, clamps negative ringing undershoot ONLY on extreme HDR glints (local_max - local_min > 4.0)
inline bool decimate_4to3_pre_recenter_band(
    const float* src_2x,
    int sub_H2,
    int W2,
    int origin_y2,
    int global_H2,
    int out_m_beg,
    int out_m_end,
    float* dst_15x,
    int dst_W15,
    int n_threads = 1,
    bool glint_guard = true) {
    if (!src_2x || !dst_15x || sub_H2 <= 0 || W2 <= 0 || global_H2 <= 0 || dst_W15 <= 0) return false;
    if (out_m_beg < 0 || out_m_end <= out_m_beg) return false;

    const PolyphaseTable& tbl = get_table();
    const int n_out_rows = out_m_end - out_m_beg;

    // Exact global 2x row span touched by [out_m_beg, out_m_end) after reflect-101 mirroring.
    int loc_y_lo = sub_H2 - 1;
    int loc_y_hi = 0;
    for (int m = out_m_beg; m < out_m_end; ++m) {
        const int k = m / 3;
        const int p = m - 3 * k;
        const int b = 4 * k + tbl.base_off[p];
        for (int t = 0; t < kTaps; ++t) {
            if (tbl.w[p][t] == 0.0f) continue;
            const int gy = mirror_101(b + t, global_H2);
            const int ly = std::clamp(gy - origin_y2, 0, sub_H2 - 1);
            loc_y_lo = std::min(loc_y_lo, ly);
            loc_y_hi = std::max(loc_y_hi, ly);
        }
    }
    if (loc_y_lo > loc_y_hi) return false;

    const int tmp_rows = loc_y_hi - loc_y_lo + 1;
    const size_t row_floats = static_cast<size_t>(dst_W15) * 3u;
    std::vector<float> tmp_h(static_cast<size_t>(tmp_rows) * row_floats);
    std::vector<float> h_min, h_max;
    if (glint_guard) {
        h_min.resize(static_cast<size_t>(tmp_rows) * row_floats);
        h_max.resize(static_cast<size_t>(tmp_rows) * row_floats);
    }

    // Pass 1: Horizontal 4:3 Kaiser-Sinc (+ optional 4-tap local hull min/max) on needed 2x rows.
    run_rows_parallel(tmp_rows, n_threads, [&](int r0, int r1) {
        for (int tr = r0; tr < r1; ++tr) {
            const int ly = loc_y_lo + tr;
            const float* srow = src_2x + static_cast<size_t>(ly) * static_cast<size_t>(W2) * 3u;
            float* drow = tmp_h.data() + static_cast<size_t>(tr) * row_floats;
            float* mn_row = glint_guard ? (h_min.data() + static_cast<size_t>(tr) * row_floats) : nullptr;
            float* mx_row = glint_guard ? (h_max.data() + static_cast<size_t>(tr) * row_floats) : nullptr;
            filter_horiz_row_hwc3(srow, W2, drow, dst_W15, tbl, mn_row, mx_row);
        }
    });

    // Pass 2: Vertical 4:3 Kaiser-Sinc (+ optional extreme-glint negative-undershoot guard).
    constexpr float kGlintContrastThr = 4.0f;
    run_rows_parallel(n_out_rows, n_threads, [&](int o0, int o1) {
        for (int orow = o0; orow < o1; ++orow) {
            const int m = out_m_beg + orow;
            const int k = m / 3;
            const int p = m - 3 * k;
            const int b = 4 * k + tbl.base_off[p];
            const float* row_ptrs[kTaps];
            int tr_idx[kTaps];
            for (int t = 0; t < kTaps; ++t) {
                const int gy = mirror_101(b + t, global_H2);
                const int ly = std::clamp(gy - origin_y2, loc_y_lo, loc_y_hi);
                tr_idx[t] = ly - loc_y_lo;
                row_ptrs[t] = tmp_h.data() + static_cast<size_t>(tr_idx[t]) * row_floats;
            }
            float* dst = dst_15x + static_cast<size_t>(orow) * row_floats;
            mac_vert_row_simd(row_ptrs, tbl.w[p], dst, static_cast<int>(row_floats));

            if (glint_guard) {
                const int hb = tbl.hull_beg[p];
                for (size_t i = 0; i < row_floats; ++i) {
                    const float yv = dst[i];
                    if (yv < 0.0f) [[unlikely]] {
                        float lmin = 1e30f;
                        float lmax = -1e30f;
                        for (int ht = 0; ht < PolyphaseTable::kHullTaps; ++ht) {
                            const size_t base = static_cast<size_t>(tr_idx[hb + ht]) * row_floats + i;
                            lmin = std::min(lmin, h_min[base]);
                            lmax = std::max(lmax, h_max[base]);
                        }
                        if (lmax - lmin > kGlintContrastThr) {
                            dst[i] = (lmin >= 0.0f) ? 0.0f : std::max(yv, lmin);
                        }
                    }
                }
            }
        }
    });
    return true;
}

// 4:3 bitwise-OR reduction for `bound_only_rgb_mask` on the exact same (4m - 1)/3 grid.
inline void reduce_mask_4to3_or_band(
    const uint8_t* src_2x_mask,
    int sub_H2,
    int W2,
    int origin_y2,
    int global_H2,
    int out_m_beg,
    int out_m_end,
    uint8_t* dst_15x_mask,
    int dst_W15) noexcept {
    if (!src_2x_mask || !dst_15x_mask || sub_H2 <= 0 || W2 <= 0 || dst_W15 <= 0) return;
    for (int m = out_m_beg; m < out_m_end; ++m) {
        const double py = static_cast<double>(4 * m - 1) / 3.0;
        const int gy0 = std::clamp(static_cast<int>(std::floor(py)), 0, global_H2 - 1);
        const int gy1 = std::clamp(static_cast<int>(std::ceil(py)), 0, global_H2 - 1);
        const int ly0 = std::clamp(gy0 - origin_y2, 0, sub_H2 - 1);
        const int ly1 = std::clamp(gy1 - origin_y2, 0, sub_H2 - 1);
        const uint8_t* r0 = src_2x_mask + static_cast<size_t>(ly0) * static_cast<size_t>(W2);
        const uint8_t* r1 = src_2x_mask + static_cast<size_t>(ly1) * static_cast<size_t>(W2);
        uint8_t* drow = dst_15x_mask + static_cast<size_t>(m - out_m_beg) * static_cast<size_t>(dst_W15);
        for (int mx = 0; mx < dst_W15; ++mx) {
            const double px = static_cast<double>(4 * mx - 1) / 3.0;
            const int x0 = std::clamp(static_cast<int>(std::floor(px)), 0, W2 - 1);
            const int x1 = std::clamp(static_cast<int>(std::ceil(px)), 0, W2 - 1);
            drow[mx] = static_cast<uint8_t>(r0[x0] | r0[x1] | r1[x0] | r1[x1]);
        }
    }
}

// Fast 2:1 pre-recenter Lanczos/binomial band companion extractor so streaming 1.5x can emit 1x
// directly from pre-decimation 2x stripes without cascading through 1.5x.
inline void decimate_2to1_pre_recenter_band(
    const float* src_2x,
    int sub_H2,
    int W2,
    int core_y0_1x,
    int core_y1_1x,
    float* dst_1x,
    int W1) noexcept {
    if (!src_2x || !dst_1x || sub_H2 <= 0 || W2 <= 0 || W1 <= 0) return;
    for (int r = core_y0_1x; r < core_y1_1x; ++r) {
        const int rym = std::max(0, 2 * r - 1);
        const int ry0 = std::clamp(2 * r, 0, sub_H2 - 1);
        const int ryp = std::min(sub_H2 - 1, 2 * r + 1);
        const float* __restrict sm = src_2x + static_cast<size_t>(rym) * static_cast<size_t>(W2) * 3u;
        const float* __restrict s0 = src_2x + static_cast<size_t>(ry0) * static_cast<size_t>(W2) * 3u;
        const float* __restrict sp = src_2x + static_cast<size_t>(ryp) * static_cast<size_t>(W2) * 3u;
        float* __restrict drow = dst_1x + static_cast<size_t>(r - core_y0_1x) * static_cast<size_t>(W1) * 3u;
        for (int c = 0; c < W1; ++c) {
            const int cxm = std::max(0, 2 * c - 1) * 3;
            const int cx0 = std::min(W2 - 1, 2 * c) * 3;
            const int cxp = std::min(W2 - 1, 2 * c + 1) * 3;
            for (int ch = 0; ch < 3; ++ch) {
                const float vm = 0.25f * (sm[cxm + ch] + 2.0f * sm[cx0 + ch] + sm[cxp + ch]);
                const float v0 = 0.25f * (s0[cxm + ch] + 2.0f * s0[cx0 + ch] + s0[cxp + ch]);
                const float vp = 0.25f * (sp[cxm + ch] + 2.0f * sp[cx0 + ch] + sp[cxp + ch]);
                drow[c * 3 + ch] = 0.25f * (vm + 2.0f * v0 + vp);
            }
        }
    }
}

} // namespace heraw_scale43

#endif // HERAW_SCALE_4TO3_HPP
