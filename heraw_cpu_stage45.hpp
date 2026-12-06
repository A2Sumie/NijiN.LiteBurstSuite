// Include after the CPU image helpers and snr_gated_rl_deconv definition.
#pragma once

#include <array>
#include <bit>
#include <numbers>

#include "heraw_cpu_cache.hpp"

namespace heraw_cpu {

inline float weight_exp(float x) {
    const float t = -clamp_f(x, 0.0f, 40.0f);
    const int k = int(t * std::numbers::log2e_v<float> - 0.5f);
    const float kf = float(k);
    const float r = (t - kf * 0.693145751953125f) - kf * 1.4286067653301870e-6f;
    float p = 0.00138888889f;
    p = p * r + 0.00833333333f;
    p = p * r + 0.0416666667f;
    p = p * r + 0.166666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t bits = uint32_t(127 + k) << 23;
    return p * std::bit_cast<float>(bits);
}

#if defined(__aarch64__)
inline float32x4_t weight_exp4_neon(float32x4_t x) {
    const float32x4_t t = vnegq_f32(vminq_f32(vdupq_n_f32(40.0f), vmaxq_f32(vdupq_n_f32(0.0f), x)));
    const int32x4_t k_i = vcvtq_s32_f32(vfmaq_n_f32(vdupq_n_f32(-0.5f), t, std::numbers::log2e_v<float>));
    const float32x4_t kf = vcvtq_f32_s32(k_i);
    const float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(t, kf, 0.693145751953125f), kf, 1.4286067653301870e-6f);
    float32x4_t p = vdupq_n_f32(0.00138888889f);
    p = vfmaq_f32(vdupq_n_f32(0.00833333333f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.0416666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.166666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k_i, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, scale);
}
#elif defined(__AVX2__)
inline __m128 weight_exp4_avx2(__m128 x) {
    const __m128 zero = _mm_setzero_ps();
    const __m128 forty = _mm_set1_ps(40.0f);
    const __m128 t = _mm_sub_ps(zero, _mm_min_ps(forty, _mm_max_ps(zero, x)));
    const __m128i k_i = _mm_cvttps_epi32(_mm_fmadd_ps(t, _mm_set1_ps(std::numbers::log2e_v<float>), _mm_set1_ps(-0.5f)));
    const __m128 kf = _mm_cvtepi32_ps(k_i);
    const __m128 r = _mm_fnmadd_ps(kf, _mm_set1_ps(1.4286067653301870e-6f),
                     _mm_fnmadd_ps(kf, _mm_set1_ps(0.693145751953125f), t));
    __m128 p = _mm_set1_ps(0.00138888889f);
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(0.00833333333f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(0.0416666667f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(0.166666667f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(0.5f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    const __m128 scale = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(k_i, _mm_set1_epi32(127)), 23));
    return _mm_mul_ps(p, scale);
}

inline __m256 weight_exp8_avx2(__m256 x) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 forty = _mm256_set1_ps(40.0f);
    const __m256 t = _mm256_sub_ps(zero, _mm256_min_ps(forty, _mm256_max_ps(zero, x)));
    const __m256i k_i = _mm256_cvttps_epi32(_mm256_fmadd_ps(t, _mm256_set1_ps(std::numbers::log2e_v<float>), _mm256_set1_ps(-0.5f)));
    const __m256 kf = _mm256_cvtepi32_ps(k_i);
    const __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.4286067653301870e-6f),
                     _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693145751953125f), t));
    __m256 p = _mm256_set1_ps(0.00138888889f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.00833333333f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k_i, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, scale);
}

#if HERAW_AVX512_ENABLED
__attribute__((always_inline, target("avx512f,avx512vl,avx512bw,avx512dq,fma")))
inline __m512 weight_exp16_avx512(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 forty = _mm512_set1_ps(40.0f);
    const __m512 t = _mm512_sub_ps(zero, _mm512_min_ps(forty, _mm512_max_ps(zero, x)));
    const __m512i k_i = _mm512_cvttps_epi32(_mm512_fmadd_ps(t, _mm512_set1_ps(std::numbers::log2e_v<float>), _mm512_set1_ps(-0.5f)));
    const __m512 kf = _mm512_cvtepi32_ps(k_i);
    const __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.4286067653301870e-6f),
                     _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), t));
    __m512 p = _mm512_set1_ps(0.00138888889f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.00833333333f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.166666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, kf);
}
#endif
#endif

inline float chroma_anchor(const heraw_gpu::Stage45GpuJob& j, int y, int x, int ch) {
    float sum = 0.0f, weights = 0.0f;
    const int r0 = std::max(0, y - 3), r1 = std::min(j.H1 - 1, y + 3);
    const int c0 = std::max(0, x - 3), c1 = std::min(j.W1 - 1, x + 3);
    int rmod = r0 % 6;
    const int cmod0 = c0 % 6;
    for (int r = r0; r <= r1; ++r) {
        const uint8_t* rcfa = j.cfa6x6[rmod];
        if (++rmod == 6) rmod = 0;
        const float* arow = j.c_anc_1x + size_t(r) * j.W1;
        const int dy2 = (r - y) * (r - y);
        int cmod = cmod0;
        for (int c = c0; c <= c1; ++c) {
            const uint8_t cc = rcfa[cmod];
            if (++cmod == 6) cmod = 0;
            if (cc != ch) continue;
            const float w = 1.0f / (0.25f + float(dy2 + (c - x) * (c - x)));
            sum += w * arow[c];
            weights += w;
        }
    }
    return sum / std::max(weights, 1e-12f);
}

struct AnchorTapList {
    int count = 0;
    int8_t dy[49]{};
    int8_t dx[49]{};
    float nw[49]{}; // Normalized weights (sum to 1.0 when count > 0)
};

inline constexpr std::array<float, 6> kAtrousLvDecay = {
    1.0f,
    0.56f,
    0.56f * 0.56f,
    0.56f * 0.56f * 0.56f,
    0.56f * 0.56f * 0.56f * 0.56f,
    0.56f * 0.56f * 0.56f * 0.56f * 0.56f,
};

using AnchorTapGrid = std::array<std::array<std::array<AnchorTapList, 6>, 6>, 2>;

constexpr AnchorTapGrid build_anchor_tap_grid(const uint8_t cfa6x6[6][6]) noexcept {
    AnchorTapGrid anc_taps{};
    for (int b = 0; b < 2; ++b) {
        const uint8_t target = b ? 2 : 0;
        for (int ym = 0; ym < 6; ++ym) {
            for (int xm = 0; xm < 6; ++xm) {
                auto& lst = anc_taps[b][ym][xm];
                float wsum = 0.0f;
                for (int dy = -3; dy <= 3; ++dy) {
                    const uint8_t* rcfa = cfa6x6[(ym + dy + 6) % 6];
                    for (int dx = -3; dx <= 3; ++dx) {
                        if (rcfa[(xm + dx + 6) % 6] == target) {
                            const float w = 1.0f / (0.25f + float(dy * dy + dx * dx));
                            lst.dy[lst.count] = int8_t(dy);
                            lst.dx[lst.count] = int8_t(dx);
                            lst.nw[lst.count] = w;
                            ++lst.count;
                            wsum += w;
                        }
                    }
                }
                const float inv_w = 1.0f / (wsum > 1e-12f ? wsum : 1e-12f);
                for (int k = 0; k < lst.count; ++k) lst.nw[k] *= inv_w;
            }
        }
    }
    return anc_taps;
}

consteval AnchorTapGrid make_canonical_rggb_taps_r3() noexcept {
    constexpr uint8_t rggb[6][6] = {
        {0, 1, 0, 1, 0, 1},
        {1, 2, 1, 2, 1, 2},
        {0, 1, 0, 1, 0, 1},
        {1, 2, 1, 2, 1, 2},
        {0, 1, 0, 1, 0, 1},
        {1, 2, 1, 2, 1, 2},
    };
    return build_anchor_tap_grid(rggb);
}

inline constexpr AnchorTapGrid kCanonicalRggbTapsR3 = make_canonical_rggb_taps_r3();

inline bool is_canonical_rggb_6x6(const uint8_t cfa[6][6]) noexcept {
    for (int y = 0; y < 6; ++y) {
        const uint8_t c0 = (y & 1) ? 1u : 0u;
        const uint8_t c1 = (y & 1) ? 2u : 1u;
        for (int x = 0; x < 6; x += 2) {
            if (cfa[y][x] != c0 || cfa[y][x + 1] != c1) return false;
        }
    }
    return true;
}

inline float unpack_half(uint16_t h) {
    const uint32_t exp = (h >> 10) & 31u;
    const uint32_t mant = h & 1023u;
    if (exp > 0u && exp < 31u) {
        const uint32_t bits = (uint32_t(h & 0x8000u) << 16) | ((exp + 112u) << 23) | (mant << 13);
        return std::bit_cast<float>(bits);
    }
    const float v = exp == 0u ? std::ldexp(float(mant), -24) :
        (mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity());
    return (h & 0x8000u) ? -v : v;
}

struct CpuStage45Scratch {
    UninitBuf<float> green, red, blue, guide, z, den, variance, dct_pilot;
    UninitBuf<float> mr, mb, bg, tr, tb, anc_r, anc_b;
    UninitBuf<float> rl_gain, rl_thr, patch, gain_p, thr_p;
    RlWorkspace rl_ws;
};

namespace detail_s45 {

#if HERAW_AVX512_ENABLED
__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,fma")))
inline int atrous_h_span_avx512(
    const float* __restrict g_row, const float* __restrict sr_row, const float* __restrict sb_row,
    const float* __restrict b_row, float* __restrict dr_out, float* __restrict db_out,
    int x_start, int x0, int x1, int step, int step2, float inv_g, float inv_c
) {
    constexpr float k0 = 6.0f / 16.0f, k1 = 4.0f / 16.0f, k2 = 1.0f / 16.0f;
    const __m512 k0_v = _mm512_set1_ps(k0), k1_v = _mm512_set1_ps(k1), k2_v = _mm512_set1_ps(k2);
    const __m512 ig_v = _mm512_set1_ps(inv_g), ic_base = _mm512_set1_ps(inv_c), eps_v = _mm512_set1_ps(1e-12f);
    const __m512i dup_idx = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    int x = x_start;
    for (; x + 16 <= x1; x += 16) {
        const __m512 bh8 = _mm512_castps256_ps512(_mm256_loadu_ps(b_row + (x >> 1)));
        const __m512 b16 = _mm512_permutexvar_ps(dup_idx, bh8);
        const __m512 ic = _mm512_div_ps(ic_base, _mm512_mul_ps(b16, b16));
        const __m512 g0 = _mm512_loadu_ps(g_row + x), r0 = _mm512_loadu_ps(sr_row + x), b0 = _mm512_loadu_ps(sb_row + x);
        __m512 wr = k0_v, vr = _mm512_mul_ps(k0_v, r0), wb = k0_v, vb = _mm512_mul_ps(k0_v, b0);
        const int offs[4] = {-step2, -step, step, step2};
        const __m512 kws[4] = {k2_v, k1_v, k1_v, k2_v};
        for (int t = 0; t < 4; ++t) {
            const int off = offs[t];
            const __m512 gq = _mm512_loadu_ps(g_row + x + off);
            const __m512 rq = _mm512_loadu_ps(sr_row + x + off);
            const __m512 bq = _mm512_loadu_ps(sb_row + x + off);
            const __m512 dg = _mm512_sub_ps(gq, g0);
            const __m512 wg = _mm512_mul_ps(kws[t], weight_exp16_avx512(_mm512_mul_ps(_mm512_mul_ps(dg, dg), ig_v)));
            const __m512 rd = _mm512_sub_ps(rq, r0), bd = _mm512_sub_ps(bq, b0);
            const __m512 rw = _mm512_mul_ps(wg, weight_exp16_avx512(_mm512_mul_ps(_mm512_mul_ps(rd, rd), ic)));
            const __m512 bw = _mm512_mul_ps(wg, weight_exp16_avx512(_mm512_mul_ps(_mm512_mul_ps(bd, bd), ic)));
            wr = _mm512_add_ps(wr, rw); vr = _mm512_fmadd_ps(rw, rq, vr);
            wb = _mm512_add_ps(wb, bw); vb = _mm512_fmadd_ps(bw, bq, vb);
        }
        _mm512_storeu_ps(dr_out + (x - x0), _mm512_div_ps(vr, _mm512_max_ps(wr, eps_v)));
        _mm512_storeu_ps(db_out + (x - x0), _mm512_div_ps(vb, _mm512_max_ps(wb, eps_v)));
    }
    return x;
}

struct AtrousVSpanArgs {
    const float* gp[4];
    const float* rp[4];
    const float* bp[4];
    const float* g0p;
    const float* r0p;
    const float* b0p;
    const float* b_row_full;
    float* dr_out;
    float* db_out;
    int x0, i_start, len;
    float inv_g, inv_c;
};

__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,fma")))
inline int atrous_v_span_avx512(const AtrousVSpanArgs& a) {
    constexpr float k0 = 6.0f / 16.0f, k1 = 4.0f / 16.0f, k2 = 1.0f / 16.0f;
    const __m512 k0_v = _mm512_set1_ps(k0), k1_v = _mm512_set1_ps(k1), k2_v = _mm512_set1_ps(k2);
    const __m512 ig_v = _mm512_set1_ps(a.inv_g), ic_base = _mm512_set1_ps(a.inv_c), eps_v = _mm512_set1_ps(1e-12f);
    const __m512i dup_idx = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512 kws[4] = {k2_v, k1_v, k1_v, k2_v};
    int i = a.i_start;
    for (; i + 16 <= a.len; i += 16) {
        const __m512 bh8 = _mm512_castps256_ps512(_mm256_loadu_ps(a.b_row_full + ((a.x0 + i) >> 1)));
        const __m512 b16 = _mm512_permutexvar_ps(dup_idx, bh8);
        const __m512 ic = _mm512_div_ps(ic_base, _mm512_mul_ps(b16, b16));
        const __m512 g0 = _mm512_loadu_ps(a.g0p + i), r0 = _mm512_loadu_ps(a.r0p + i), b0 = _mm512_loadu_ps(a.b0p + i);
        __m512 wr = k0_v, vr = _mm512_mul_ps(k0_v, r0), wb = k0_v, vb = _mm512_mul_ps(k0_v, b0);
        for (int t = 0; t < 4; ++t) {
            const __m512 gq = _mm512_loadu_ps(a.gp[t] + i);
            const __m512 rq = _mm512_loadu_ps(a.rp[t] + i);
            const __m512 bq = _mm512_loadu_ps(a.bp[t] + i);
            const __m512 dg = _mm512_sub_ps(gq, g0);
            const __m512 wg = _mm512_mul_ps(kws[t], weight_exp16_avx512(_mm512_mul_ps(_mm512_mul_ps(dg, dg), ig_v)));
            const __m512 rd = _mm512_sub_ps(rq, r0), bd = _mm512_sub_ps(bq, b0);
            const __m512 rw = _mm512_mul_ps(wg, weight_exp16_avx512(_mm512_mul_ps(_mm512_mul_ps(rd, rd), ic)));
            const __m512 bw = _mm512_mul_ps(wg, weight_exp16_avx512(_mm512_mul_ps(_mm512_mul_ps(bd, bd), ic)));
            wr = _mm512_add_ps(wr, rw); vr = _mm512_fmadd_ps(rw, rq, vr);
            wb = _mm512_add_ps(wb, bw); vb = _mm512_fmadd_ps(bw, bq, vb);
        }
        _mm512_storeu_ps(a.dr_out + i, _mm512_div_ps(vr, _mm512_max_ps(wr, eps_v)));
        _mm512_storeu_ps(a.db_out + i, _mm512_div_ps(vb, _mm512_max_ps(wb, eps_v)));
    }
    return i;
}

__attribute__((target("avx512f,avx512vl,fma")))
inline std::size_t gat_fwd_span_avx512(
    const float* __restrict green, float* __restrict z,
    std::size_t i_start, std::size_t i_end,
    float ped_f, float gain_f, float gat_c_f, float sqrt_c_f
) {
    const __m512 zero_v = _mm512_setzero_ps(), two_v = _mm512_set1_ps(2.0f);
    const __m512 ped_v = _mm512_set1_ps(ped_f), gain_v = _mm512_set1_ps(gain_f);
    const __m512 gatc_v = _mm512_set1_ps(gat_c_f), sqrtc_v = _mm512_set1_ps(sqrt_c_f);
    std::size_t i = i_start;
    for (; i + 16 <= i_end; i += 16) {
        const __m512 v = _mm512_max_ps(zero_v, _mm512_add_ps(_mm512_loadu_ps(green + i), ped_v));
        const __m512 den_s = _mm512_add_ps(_mm512_sqrt_ps(_mm512_fmadd_ps(gain_v, v, gatc_v)), sqrtc_v);
        _mm512_storeu_ps(z + i, _mm512_div_ps(_mm512_mul_ps(two_v, v), den_s));
    }
    return i;
}

__attribute__((target("avx512f,avx512vl,fma")))
inline int gat_inv_row_avx512(
    const float* __restrict zm, const float* __restrict z0, const float* __restrict zp,
    const float* __restrict dn, const float* __restrict vr, float* __restrict gr,
    int x_start, int W2, float sqrt_c_f, float q_gain, float ped_f
) {
    const __m512 sc_v = _mm512_set1_ps(sqrt_c_f), qg_v = _mm512_set1_ps(q_gain), ped_v = _mm512_set1_ps(ped_f);
    const __m512i idx_4x4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    int x = x_start;
    for (; x + 16 <= W2 - 1; x += 16) {
        const __m512 m_l = _mm512_loadu_ps(zm + x - 1), m_c = _mm512_loadu_ps(zm + x), m_r = _mm512_loadu_ps(zm + x + 1);
        const __m512 c_l = _mm512_loadu_ps(z0 + x - 1), c_c = _mm512_loadu_ps(z0 + x), c_r = _mm512_loadu_ps(z0 + x + 1);
        const __m512 p_l = _mm512_loadu_ps(zp + x - 1), p_c = _mm512_loadu_ps(zp + x), p_r = _mm512_loadu_ps(zp + x + 1);
        const __m512 lo = _mm512_min_ps(_mm512_min_ps(_mm512_min_ps(m_l, m_c), _mm512_min_ps(m_r, c_l)),
                                        _mm512_min_ps(_mm512_min_ps(c_c, c_r), _mm512_min_ps(p_l, _mm512_min_ps(p_c, p_r))));
        const __m512 hi = _mm512_max_ps(_mm512_max_ps(_mm512_max_ps(m_l, m_c), _mm512_max_ps(m_r, c_l)),
                                        _mm512_max_ps(_mm512_max_ps(c_c, c_r), _mm512_max_ps(p_l, _mm512_max_ps(p_c, p_r))));
        const __m512 v = _mm512_min_ps(hi, _mm512_max_ps(lo, _mm512_loadu_ps(dn + x)));
        const __m512 dv = _mm512_permutexvar_ps(idx_4x4, _mm512_castps128_ps512(_mm_loadu_ps(vr + (x >> 2))));
        _mm512_storeu_ps(gr + x, _mm512_sub_ps(_mm512_fmadd_ps(qg_v, _mm512_fmadd_ps(v, v, dv), _mm512_mul_ps(sc_v, v)), ped_v));
    }
    return x;
}
#endif

inline void atrous_h_span_simd(
    const float* __restrict g_row, const float* __restrict sr_row, const float* __restrict sb_row,
    const float* __restrict b_row, float* __restrict dr_out, float* __restrict db_out,
    int x0, int x1, int step, int step2, float inv_g, float inv_c
) {
    constexpr float k0 = 6.0f / 16.0f, k1 = 4.0f / 16.0f, k2 = 1.0f / 16.0f;
    int x = x0;
    if ((x & 1) && x < x1) {
        const float boost = b_row[x >> 1];
        const float ic = inv_c / (boost * boost);
        const float g0 = g_row[x], r0 = sr_row[x], b0 = sb_row[x];
        float wr = k0, vr = k0 * r0, wb = k0, vb = k0 * b0;
        const int qs[4] = {x - step2, x - step, x + step, x + step2};
        const float kws[4] = {k2, k1, k1, k2};
        for (int t = 0; t < 4; ++t) {
            const int q = qs[t];
            const float dg = g_row[q] - g0;
            const float wg = kws[t] * weight_exp(dg * dg * inv_g);
            const float rq = sr_row[q], bq = sb_row[q];
            const float rd = rq - r0, bd = bq - b0;
            const float rw = wg * weight_exp(rd * rd * ic);
            const float bw = wg * weight_exp(bd * bd * ic);
            wr += rw; vr += rw * rq;
            wb += bw; vb += bw * bq;
        }
        dr_out[x - x0] = vr / std::max(wr, 1e-12f);
        db_out[x - x0] = vb / std::max(wb, 1e-12f);
        ++x;
    }
#if defined(__aarch64__)
    const float32x4_t k0_v = vdupq_n_f32(k0), k1_v = vdupq_n_f32(k1), k2_v = vdupq_n_f32(k2);
    const float32x4_t ig_v = vdupq_n_f32(inv_g), ic_base = vdupq_n_f32(inv_c), eps_v = vdupq_n_f32(1e-12f);
    for (; x + 4 <= x1; x += 4) {
        const float32x2_t bh2 = vld1_f32(b_row + (x >> 1));
        const float32x4_t b4 = vzip1q_f32(vcombine_f32(bh2, bh2), vcombine_f32(bh2, bh2));
        const float32x4_t ic = vdivq_f32(ic_base, vmulq_f32(b4, b4));
        const float32x4_t g0 = vld1q_f32(g_row + x), r0 = vld1q_f32(sr_row + x), b0 = vld1q_f32(sb_row + x);
        float32x4_t wr = k0_v, vr = vmulq_f32(k0_v, r0), wb = k0_v, vb = vmulq_f32(k0_v, b0);
        auto htap = [&](int off, float32x4_t kw) {
            const float32x4_t gq = vld1q_f32(g_row + x + off);
            const float32x4_t rq = vld1q_f32(sr_row + x + off);
            const float32x4_t bq = vld1q_f32(sb_row + x + off);
            const float32x4_t dg = vsubq_f32(gq, g0);
            const float32x4_t wg = vmulq_f32(kw, weight_exp4_neon(vmulq_f32(vmulq_f32(dg, dg), ig_v)));
            const float32x4_t rd = vsubq_f32(rq, r0), bd = vsubq_f32(bq, b0);
            const float32x4_t rw = vmulq_f32(wg, weight_exp4_neon(vmulq_f32(vmulq_f32(rd, rd), ic)));
            const float32x4_t bw = vmulq_f32(wg, weight_exp4_neon(vmulq_f32(vmulq_f32(bd, bd), ic)));
            wr = vaddq_f32(wr, rw); vr = vfmaq_f32(vr, rw, rq);
            wb = vaddq_f32(wb, bw); vb = vfmaq_f32(vb, bw, bq);
        };
        htap(-step2, k2_v); htap(-step, k1_v); htap(step, k1_v); htap(step2, k2_v);
        vst1q_f32(dr_out + (x - x0), vdivq_f32(vr, vmaxq_f32(wr, eps_v)));
        vst1q_f32(db_out + (x - x0), vdivq_f32(vb, vmaxq_f32(wb, eps_v)));
    }
#elif defined(__AVX2__)
#if HERAW_AVX512_ENABLED
    if (heraw_cache::use_avx512() && x + 16 <= x1) {
        x = atrous_h_span_avx512(g_row, sr_row, sb_row, b_row, dr_out, db_out, x, x0, x1, step, step2, inv_g, inv_c);
    }
#endif
    const __m256 k0_v = _mm256_set1_ps(k0), k1_v = _mm256_set1_ps(k1), k2_v = _mm256_set1_ps(k2);
    const __m256 ig_v = _mm256_set1_ps(inv_g), ic_base = _mm256_set1_ps(inv_c), eps_v = _mm256_set1_ps(1e-12f);
    const __m256i dup_idx = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    for (; x + 8 <= x1; x += 8) {
        const __m256 bh4 = _mm256_castps128_ps256(_mm_loadu_ps(b_row + (x >> 1)));
        const __m256 b8 = _mm256_permutevar8x32_ps(bh4, dup_idx);
        const __m256 ic = _mm256_div_ps(ic_base, _mm256_mul_ps(b8, b8));
        const __m256 g0 = _mm256_loadu_ps(g_row + x), r0 = _mm256_loadu_ps(sr_row + x), b0 = _mm256_loadu_ps(sb_row + x);
        __m256 wr = k0_v, vr = _mm256_mul_ps(k0_v, r0), wb = k0_v, vb = _mm256_mul_ps(k0_v, b0);
        auto htap = [&](int off, __m256 kw) {
            const __m256 gq = _mm256_loadu_ps(g_row + x + off);
            const __m256 rq = _mm256_loadu_ps(sr_row + x + off);
            const __m256 bq = _mm256_loadu_ps(sb_row + x + off);
            const __m256 dg = _mm256_sub_ps(gq, g0);
            const __m256 wg = _mm256_mul_ps(kw, weight_exp8_avx2(_mm256_mul_ps(_mm256_mul_ps(dg, dg), ig_v)));
            const __m256 rd = _mm256_sub_ps(rq, r0), bd = _mm256_sub_ps(bq, b0);
            const __m256 rw = _mm256_mul_ps(wg, weight_exp8_avx2(_mm256_mul_ps(_mm256_mul_ps(rd, rd), ic)));
            const __m256 bw = _mm256_mul_ps(wg, weight_exp8_avx2(_mm256_mul_ps(_mm256_mul_ps(bd, bd), ic)));
            wr = _mm256_add_ps(wr, rw); vr = _mm256_fmadd_ps(rw, rq, vr);
            wb = _mm256_add_ps(wb, bw); vb = _mm256_fmadd_ps(bw, bq, vb);
        };
        htap(-step2, k2_v); htap(-step, k1_v); htap(step, k1_v); htap(step2, k2_v);
        _mm256_storeu_ps(dr_out + (x - x0), _mm256_div_ps(vr, _mm256_max_ps(wr, eps_v)));
        _mm256_storeu_ps(db_out + (x - x0), _mm256_div_ps(vb, _mm256_max_ps(wb, eps_v)));
    }
#endif
    for (; x < x1; ++x) {
        const float boost = b_row[x >> 1];
        const float ic = inv_c / (boost * boost);
        const float g0 = g_row[x], r0 = sr_row[x], b0 = sb_row[x];
        float wr = k0, vr = k0 * r0, wb = k0, vb = k0 * b0;
        const int qs[4] = {x - step2, x - step, x + step, x + step2};
        const float kws[4] = {k2, k1, k1, k2};
        for (int t = 0; t < 4; ++t) {
            const int q = qs[t];
            const float dg = g_row[q] - g0;
            const float wg = kws[t] * weight_exp(dg * dg * inv_g);
            const float rq = sr_row[q], bq = sb_row[q];
            const float rd = rq - r0, bd = bq - b0;
            const float rw = wg * weight_exp(rd * rd * ic);
            const float bw = wg * weight_exp(bd * bd * ic);
            wr += rw; vr += rw * rq;
            wb += bw; vb += bw * bq;
        }
        dr_out[x - x0] = vr / std::max(wr, 1e-12f);
        db_out[x - x0] = vb / std::max(wb, 1e-12f);
    }
}

// Evaluates vertical 5-tap guided pass for x in [x0, x1), where rm2p..bp2p point to the start of [x0, x1)
// (stride 0 offset from x0), while gm2..gp2 and dr_row/db_row are indexed at + (x - x0).
inline void atrous_v_span_simd(
    const float* __restrict gm2, const float* __restrict gm1, const float* __restrict g0p,
    const float* __restrict gp1, const float* __restrict gp2,
    const float* __restrict rm2p, const float* __restrict rm1p, const float* __restrict r0p,
    const float* __restrict rp1p, const float* __restrict rp2p,
    const float* __restrict bm2p, const float* __restrict bm1p, const float* __restrict b0p,
    const float* __restrict bp1p, const float* __restrict bp2p,
    const float* __restrict b_row_full, int x0, int len,
    float* __restrict dr_out, float* __restrict db_out, float inv_g, float inv_c
) {
    constexpr float k0 = 6.0f / 16.0f, k1 = 4.0f / 16.0f, k2 = 1.0f / 16.0f;
    int i = 0;
    if (((x0 + i) & 1) && i < len) {
        const float boost = b_row_full[(x0 + i) >> 1];
        const float ic = inv_c / (boost * boost);
        const float g0 = g0p[i], r0 = r0p[i], b0 = b0p[i];
        float wr = k0, vr = k0 * r0, wb = k0, vb = k0 * b0;
        auto vtap = [&](float gq, float rq, float bq, float kw) {
            const float dg = gq - g0;
            const float wg = kw * weight_exp(dg * dg * inv_g);
            const float rd = rq - r0, bd = bq - b0;
            const float rw = wg * weight_exp(rd * rd * ic);
            const float bw = wg * weight_exp(bd * bd * ic);
            wr += rw; vr += rw * rq;
            wb += bw; vb += bw * bq;
        };
        vtap(gm2[i], rm2p[i], bm2p[i], k2);
        vtap(gm1[i], rm1p[i], bm1p[i], k1);
        vtap(gp1[i], rp1p[i], bp1p[i], k1);
        vtap(gp2[i], rp2p[i], bp2p[i], k2);
        dr_out[i] = vr / std::max(wr, 1e-12f);
        db_out[i] = vb / std::max(wb, 1e-12f);
        ++i;
    }
#if defined(__aarch64__)
    const float32x4_t k0_v = vdupq_n_f32(k0), k1_v = vdupq_n_f32(k1), k2_v = vdupq_n_f32(k2);
    const float32x4_t ig_v = vdupq_n_f32(inv_g), ic_base = vdupq_n_f32(inv_c), eps_v = vdupq_n_f32(1e-12f);
    for (; i + 4 <= len; i += 4) {
        const float32x2_t bh2 = vld1_f32(b_row_full + ((x0 + i) >> 1));
        const float32x4_t b4 = vzip1q_f32(vcombine_f32(bh2, bh2), vcombine_f32(bh2, bh2));
        const float32x4_t ic = vdivq_f32(ic_base, vmulq_f32(b4, b4));
        const float32x4_t g0 = vld1q_f32(g0p + i), r0 = vld1q_f32(r0p + i), b0 = vld1q_f32(b0p + i);
        float32x4_t wr = k0_v, vr = vmulq_f32(k0_v, r0), wb = k0_v, vb = vmulq_f32(k0_v, b0);
        auto vtap4 = [&](const float* gp, const float* rp, const float* bp, float32x4_t kw) {
            const float32x4_t gq = vld1q_f32(gp + i), rq = vld1q_f32(rp + i), bq = vld1q_f32(bp + i);
            const float32x4_t dg = vsubq_f32(gq, g0);
            const float32x4_t wg = vmulq_f32(kw, weight_exp4_neon(vmulq_f32(vmulq_f32(dg, dg), ig_v)));
            const float32x4_t rd = vsubq_f32(rq, r0), bd = vsubq_f32(bq, b0);
            const float32x4_t rw = vmulq_f32(wg, weight_exp4_neon(vmulq_f32(vmulq_f32(rd, rd), ic)));
            const float32x4_t bw = vmulq_f32(wg, weight_exp4_neon(vmulq_f32(vmulq_f32(bd, bd), ic)));
            wr = vaddq_f32(wr, rw); vr = vfmaq_f32(vr, rw, rq);
            wb = vaddq_f32(wb, bw); vb = vfmaq_f32(vb, bw, bq);
        };
        vtap4(gm2, rm2p, bm2p, k2_v);
        vtap4(gm1, rm1p, bm1p, k1_v);
        vtap4(gp1, rp1p, bp1p, k1_v);
        vtap4(gp2, rp2p, bp2p, k2_v);
        vst1q_f32(dr_out + i, vdivq_f32(vr, vmaxq_f32(wr, eps_v)));
        vst1q_f32(db_out + i, vdivq_f32(vb, vmaxq_f32(wb, eps_v)));
    }
#elif defined(__AVX2__)
#if HERAW_AVX512_ENABLED
    if (heraw_cache::use_avx512() && i + 16 <= len) {
        const AtrousVSpanArgs va{{gm2, gm1, gp1, gp2}, {rm2p, rm1p, rp1p, rp2p}, {bm2p, bm1p, bp1p, bp2p},
                                 g0p, r0p, b0p, b_row_full, dr_out, db_out, x0, i, len, inv_g, inv_c};
        i = atrous_v_span_avx512(va);
    }
#endif
    const __m256 k0_v = _mm256_set1_ps(k0), k1_v = _mm256_set1_ps(k1), k2_v = _mm256_set1_ps(k2);
    const __m256 ig_v = _mm256_set1_ps(inv_g), ic_base = _mm256_set1_ps(inv_c), eps_v = _mm256_set1_ps(1e-12f);
    const __m256i dup_idx = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    for (; i + 8 <= len; i += 8) {
        const __m256 bh4 = _mm256_castps128_ps256(_mm_loadu_ps(b_row_full + ((x0 + i) >> 1)));
        const __m256 b8 = _mm256_permutevar8x32_ps(bh4, dup_idx);
        const __m256 ic = _mm256_div_ps(ic_base, _mm256_mul_ps(b8, b8));
        const __m256 g0 = _mm256_loadu_ps(g0p + i), r0 = _mm256_loadu_ps(r0p + i), b0 = _mm256_loadu_ps(b0p + i);
        __m256 wr = k0_v, vr = _mm256_mul_ps(k0_v, r0), wb = k0_v, vb = _mm256_mul_ps(k0_v, b0);
        auto vtap8 = [&](const float* gp, const float* rp, const float* bp, __m256 kw) {
            const __m256 gq = _mm256_loadu_ps(gp + i), rq = _mm256_loadu_ps(rp + i), bq = _mm256_loadu_ps(bp + i);
            const __m256 dg = _mm256_sub_ps(gq, g0);
            const __m256 wg = _mm256_mul_ps(kw, weight_exp8_avx2(_mm256_mul_ps(_mm256_mul_ps(dg, dg), ig_v)));
            const __m256 rd = _mm256_sub_ps(rq, r0), bd = _mm256_sub_ps(bq, b0);
            const __m256 rw = _mm256_mul_ps(wg, weight_exp8_avx2(_mm256_mul_ps(_mm256_mul_ps(rd, rd), ic)));
            const __m256 bw = _mm256_mul_ps(wg, weight_exp8_avx2(_mm256_mul_ps(_mm256_mul_ps(bd, bd), ic)));
            wr = _mm256_add_ps(wr, rw); vr = _mm256_fmadd_ps(rw, rq, vr);
            wb = _mm256_add_ps(wb, bw); vb = _mm256_fmadd_ps(bw, bq, vb);
        };
        vtap8(gm2, rm2p, bm2p, k2_v);
        vtap8(gm1, rm1p, bm1p, k1_v);
        vtap8(gp1, rp1p, bp1p, k1_v);
        vtap8(gp2, rp2p, bp2p, k2_v);
        _mm256_storeu_ps(dr_out + i, _mm256_div_ps(vr, _mm256_max_ps(wr, eps_v)));
        _mm256_storeu_ps(db_out + i, _mm256_div_ps(vb, _mm256_max_ps(wb, eps_v)));
    }
#endif
    for (; i < len; ++i) {
        const float boost = b_row_full[(x0 + i) >> 1];
        const float ic = inv_c / (boost * boost);
        const float g0 = g0p[i], r0 = r0p[i], b0 = b0p[i];
        float wr = k0, vr = k0 * r0, wb = k0, vb = k0 * b0;
        auto vtap = [&](float gq, float rq, float bq, float kw) {
            const float dg = gq - g0;
            const float wg = kw * weight_exp(dg * dg * inv_g);
            const float rd = rq - r0, bd = bq - b0;
            const float rw = wg * weight_exp(rd * rd * ic);
            const float bw = wg * weight_exp(bd * bd * ic);
            wr += rw; vr += rw * rq;
            wb += bw; vb += bw * bq;
        };
        vtap(gm2[i], rm2p[i], bm2p[i], k2);
        vtap(gm1[i], rm1p[i], bm1p[i], k1);
        vtap(gp1[i], rp1p[i], bp1p[i], k1);
        vtap(gp2[i], rp2p[i], bp2p[i], k2);
        dr_out[i] = vr / std::max(wr, 1e-12f);
        db_out[i] = vb / std::max(wb, 1e-12f);
    }
}

} // namespace detail_s45

// Global edge statistics are shared across ROIs just like the GPU kernels.
inline void atrous_global(float* red, float* blue, const float* green,
                          const heraw_gpu::Stage45GpuJob& j, float sigma,
                          UninitBuf<float>& tr_buf, UninitBuf<float>& tb_buf) {
    if (j.global_edge_p80 < 0.0f) {
        atrous_chroma_denoise(red, blue, green, j.H1, j.W1, sigma, j.n_threads,
                             j.snr_boost_half, j.H1/2, j.W1/2, j.is_astro);
        return;
    }
    if (sigma <= 1e-6f) return;
    const int H = j.H1, W = j.W1, Wh = W / 2;
    const float sig_c = std::max(1e-5f, sigma);
    const float sig_g = std::max(1e-4f, 0.5f * sigma);
    const float edge = std::max(j.is_astro ? 0.14f : 3.0f * sig_g,
                               2.2f * j.global_edge_p80 + 0.006f);
    const float inv_g = 1.0f / (2.0f * edge * edge);
    constexpr float k0 = 6.0f / 16.0f, k1 = 4.0f / 16.0f, k2 = 1.0f / 16.0f;
    tr_buf.resize(size_t(H) * W);
    tb_buf.resize(size_t(H) * W);
    float* tr = tr_buf.data();
    float* tb = tb_buf.data();

    // Full-frame untiled fast path: fuse Pass H + Pass V per level inside a private L1/L2 ring buffer
    // (<= 132..264 KB/thread even at step=32), ping-ponging (red,blue) <-> (tr,tb) across the 6 levels (even count).
    // Cuts full-frame DRAM passes from 12 down to 6 with 0% halo recomputation!
    if (j.core_x1 <= 0 && j.core_y1 <= 0 && H >= 2 && W >= 2) {
        const int x_tile = (heraw_cache::host_cache_profile().l2_per_core_bytes >= 1024u * 1024u) ? 256 : 128;
        const int n_xtiles = (W + x_tile - 1) / x_tile;
        const int max_nt = std::max(1, j.n_threads);
        const int xt_chunk = std::max(1, (n_xtiles + max_nt * 2 - 1) / (max_nt * 2));
        struct alignas(64) AtrousRingSlot { std::vector<float> r, b; };
        std::vector<AtrousRingSlot> tls_ring(max_nt);

        for (int lv = 0; lv < 6; ++lv) {
            const int step = 1 << lv;
            const int step2 = 2 * step;
            const float sc = 2.7f * sig_c * kAtrousLvDecay[size_t(lv)] + 0.0015f;
            const float inv_c = 1.0f / (2.0f * sc * sc);
            const float* __restrict src_r = (lv & 1) ? tr : red;
            const float* __restrict src_b = (lv & 1) ? tb : blue;
            float* __restrict dst_r = (lv & 1) ? red : tr;
            float* __restrict dst_b = (lv & 1) ? blue : tb;
            const int ring_rows = 4 * step + 1;

            parallel_for_rows(n_xtiles, max_nt, [&](int xt0, int xt1, int tid) {
                auto& rr_vec = tls_ring[tid].r;
                auto& rb_vec = tls_ring[tid].b;
                const size_t need_sz = size_t(ring_rows) * size_t(x_tile);
                if (rr_vec.size() < need_sz) { rr_vec.resize(need_sz); rb_vec.resize(need_sz); }
                float* __restrict ring_r = rr_vec.data();
                float* __restrict ring_b = rb_vec.data();

                for (int xt = xt0; xt < xt1; ++xt) {
                    const int xb0 = xt * x_tile;
                    const int xb1 = std::min(W, xb0 + x_tile);
                    const int tw = xb1 - xb0;
                    const int xin0 = std::max(xb0, step2);
                    const int xin1 = std::min(xb1, W - step2);

                    auto compute_h_row = [&](int hy) {
                        const size_t row = size_t(hy) * W;
                        const float* __restrict g_row = green + row;
                        const float* __restrict sr_row = src_r + row;
                        const float* __restrict sb_row = src_b + row;
                        const float* __restrict b_row = j.snr_boost_half + size_t(hy >> 1) * Wh;
                        const size_t slot_off = size_t(hy % ring_rows) * size_t(x_tile);
                        float* __restrict dr_s = ring_r + slot_off;
                        float* __restrict db_s = ring_b + slot_off;

                        auto eval_clamped = [&](int x) {
                            const float boost = b_row[x >> 1];
                            const float ic = inv_c / (boost * boost);
                            const float g0 = g_row[x], r0 = sr_row[x], b0 = sb_row[x];
                            float wr = k0, vr = k0 * r0, wb = k0, vb = k0 * b0;
                            const int qs[4] = {clamp_i(x - step2, 0, W - 1), clamp_i(x - step, 0, W - 1),
                                               clamp_i(x + step, 0, W - 1),  clamp_i(x + step2, 0, W - 1)};
                            const float kws[4] = {k2, k1, k1, k2};
                            for (int t = 0; t < 4; ++t) {
                                const int q = qs[t];
                                const float dg = g_row[q] - g0;
                                const float wg = kws[t] * weight_exp(dg * dg * inv_g);
                                const float rq = sr_row[q], bq = sb_row[q];
                                const float rd = rq - r0, bd = bq - b0;
                                const float rw = wg * weight_exp(rd * rd * ic);
                                const float bw = wg * weight_exp(bd * bd * ic);
                                wr += rw; vr += rw * rq;
                                wb += bw; vb += bw * bq;
                            }
                            dr_s[x - xb0] = vr / std::max(wr, 1e-12f);
                            db_s[x - xb0] = vb / std::max(wb, 1e-12f);
                        };

                        if (xin0 >= xin1) {
                            for (int x = xb0; x < xb1; ++x) eval_clamped(x);
                        } else {
                            for (int x = xb0; x < xin0; ++x) eval_clamped(x);
                            detail_s45::atrous_h_span_simd(
                                g_row, sr_row, sb_row, b_row,
                                dr_s + (xin0 - xb0), db_s + (xin0 - xb0),
                                xin0, xin1, step, step2, inv_g, inv_c);
                            for (int x = xin1; x < xb1; ++x) eval_clamped(x);
                        }
                    };

                    const int prime_end = std::min(H - 1, step2 - 1);
                    for (int hy = 0; hy <= prime_end; ++hy) compute_h_row(hy);

                    for (int y = 0; y < H; ++y) {
                        if (y + step2 < H) compute_h_row(y + step2);
                        const int ym2 = clamp_i(y - step2, 0, H - 1);
                        const int ym1 = clamp_i(y - step,  0, H - 1);
                        const int yp1 = clamp_i(y + step,  0, H - 1);
                        const int yp2 = clamp_i(y + step2, 0, H - 1);

                        const size_t s_m2 = size_t(ym2 % ring_rows) * size_t(x_tile);
                        const size_t s_m1 = size_t(ym1 % ring_rows) * size_t(x_tile);
                        const size_t s_0  = size_t(y   % ring_rows) * size_t(x_tile);
                        const size_t s_p1 = size_t(yp1 % ring_rows) * size_t(x_tile);
                        const size_t s_p2 = size_t(yp2 % ring_rows) * size_t(x_tile);

                        detail_s45::atrous_v_span_simd(
                            green + size_t(ym2) * W + xb0,
                            green + size_t(ym1) * W + xb0,
                            green + size_t(y)   * W + xb0,
                            green + size_t(yp1) * W + xb0,
                            green + size_t(yp2) * W + xb0,
                            ring_r + s_m2, ring_r + s_m1, ring_r + s_0, ring_r + s_p1, ring_r + s_p2,
                            ring_b + s_m2, ring_b + s_m1, ring_b + s_0, ring_b + s_p1, ring_b + s_p2,
                            j.snr_boost_half + size_t(y >> 1) * Wh,
                            xb0, tw,
                            dst_r + size_t(y) * W + xb0,
                            dst_b + size_t(y) * W + xb0,
                            inv_g, inv_c);
                    }
                }
            }, xt_chunk);
        }
        return;
    }

    const int rl_halo = j.psf_iters > 0 ?
        j.psf_iters * heraw_gpu::make_olpf_psf_pc(1, 1, 0, j.psf_sigma, j.olpf_mode).radius + 8 : 0;

    for (int lv = 0; lv < 6; ++lv) {
        const int step = 1 << lv;
        const int step2 = 2 * step;
        const float sc = 2.7f * sig_c * kAtrousLvDecay[size_t(lv)] + 0.0015f;
        const float inv_c = 1.0f / (2.0f * sc * sc);
        const int remaining = 2 * (64 - (1 << (lv + 1)));
        const int hx = remaining + rl_halo + 3;

        // Pass 0: Horizontal (red, blue -> tr, tb)
        {
            const int hy = hx + step2;
            const int rx0 = j.core_x1 > 0 ? std::max(0, j.core_x0 - hx) : 0;
            const int rx1 = j.core_x1 > 0 ? std::min(W, j.core_x1 + hx) : W;
            const int ry0 = j.core_y1 > 0 ? std::max(0, j.core_y0 - hy) : 0;
            const int ry1 = j.core_y1 > 0 ? std::min(H, j.core_y1 + hy) : H;
            const int xin0 = std::max(rx0, step2);
            const int xin1 = std::min(rx1, W - step2);

            parallel_for_rows(H, j.n_threads, [&](int y0, int y1, int) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = size_t(y) * W;
                    if (y < ry0 || y >= ry1) {
                        std::copy_n(red + row, W, tr + row);
                        std::copy_n(blue + row, W, tb + row);
                        continue;
                    }
                    if (rx0 > 0) {
                        std::copy_n(red + row, rx0, tr + row);
                        std::copy_n(blue + row, rx0, tb + row);
                    }
                    if (rx1 < W) {
                        std::copy_n(red + row + rx1, W - rx1, tr + row + rx1);
                        std::copy_n(blue + row + rx1, W - rx1, tb + row + rx1);
                    }
                    const float* __restrict g_row = green + row;
                    const float* __restrict sr_row = red + row;
                    const float* __restrict sb_row = blue + row;
                    float* __restrict dr_row = tr + row;
                    float* __restrict db_row = tb + row;
                    const float* __restrict b_row = j.snr_boost_half + size_t(y >> 1) * Wh;

                    auto eval_x = [&](int x, int xm2, int xm1, int xp1, int xp2) {
                        const float boost = b_row[x >> 1];
                        const float ic = inv_c / (boost * boost);
                        const float g0 = g_row[x], r0 = sr_row[x], b0 = sb_row[x];
                        float wr = k0, vr = k0 * r0, wb = k0, vb = k0 * b0;
                        auto tap = [&](int q, float kw) {
                            const float dg = g_row[q] - g0;
                            const float wg = kw * weight_exp(dg * dg * inv_g);
                            const float rq = sr_row[q], bq = sb_row[q];
                            const float rd = rq - r0, bd = bq - b0;
                            const float rw = wg * weight_exp(rd * rd * ic);
                            const float bw = wg * weight_exp(bd * bd * ic);
                            wr += rw; vr += rw * rq;
                            wb += bw; vb += bw * bq;
                        };
                        tap(xm2, k2); tap(xm1, k1); tap(xp1, k1); tap(xp2, k2);
                        dr_row[x] = vr / std::max(wr, 1e-12f);
                        db_row[x] = vb / std::max(wb, 1e-12f);
                    };

                    if (xin0 >= xin1) {
                        for (int x = rx0; x < rx1; ++x)
                            eval_x(x, clamp_i(x - step2, 0, W - 1), clamp_i(x - step, 0, W - 1),
                                   clamp_i(x + step, 0, W - 1), clamp_i(x + step2, 0, W - 1));
                    } else {
                        for (int x = rx0; x < xin0; ++x)
                            eval_x(x, clamp_i(x - step2, 0, W - 1), clamp_i(x - step, 0, W - 1),
                                   clamp_i(x + step, 0, W - 1), clamp_i(x + step2, 0, W - 1));
                        detail_s45::atrous_h_span_simd(
                            g_row, sr_row, sb_row, b_row,
                            dr_row + xin0, db_row + xin0,
                            xin0, xin1, step, step2, inv_g, inv_c);
                        for (int x = xin1; x < rx1; ++x)
                            eval_x(x, clamp_i(x - step2, 0, W - 1), clamp_i(x - step, 0, W - 1),
                                   clamp_i(x + step, 0, W - 1), clamp_i(x + step2, 0, W - 1));
                    }
                }
            });
        }

        // Pass 1: Vertical (tr, tb -> red, blue)
        {
            const int hy = hx;
            const int rx0 = j.core_x1 > 0 ? std::max(0, j.core_x0 - hx) : 0;
            const int rx1 = j.core_x1 > 0 ? std::min(W, j.core_x1 + hx) : W;
            const int ry0 = j.core_y1 > 0 ? std::max(0, j.core_y0 - hy) : 0;
            const int ry1 = j.core_y1 > 0 ? std::min(H, j.core_y1 + hy) : H;

            parallel_for_rows(H, j.n_threads, [&](int y0, int y1, int) {
                for (int y = y0; y < y1; ++y) {
                    const size_t row = size_t(y) * W;
                    if (y < ry0 || y >= ry1) {
                        std::copy_n(tr + row, W, red + row);
                        std::copy_n(tb + row, W, blue + row);
                        continue;
                    }
                    if (rx0 > 0) {
                        std::copy_n(tr + row, rx0, red + row);
                        std::copy_n(tb + row, rx0, tb_buf.data() == tb ? blue + row : blue + row);
                    }
                    if (rx1 < W) {
                        std::copy_n(tr + row + rx1, W - rx1, red + row + rx1);
                        std::copy_n(tb + row + rx1, W - rx1, blue + row + rx1);
                    }
                    if (rx1 > rx0) {
                        const size_t rm2 = size_t(clamp_i(y - step2, 0, H - 1)) * W + rx0;
                        const size_t rm1 = size_t(clamp_i(y - step,  0, H - 1)) * W + rx0;
                        const size_t r0o = row + rx0;
                        const size_t rp1 = size_t(clamp_i(y + step,  0, H - 1)) * W + rx0;
                        const size_t rp2 = size_t(clamp_i(y + step2, 0, H - 1)) * W + rx0;
                        detail_s45::atrous_v_span_simd(
                            green + rm2, green + rm1, green + r0o, green + rp1, green + rp2,
                            tr + rm2, tr + rm1, tr + r0o, tr + rp1, tr + rp2,
                            tb + rm2, tb + rm1, tb + r0o, tb + rp1, tb + rp2,
                            j.snr_boost_half + size_t(y >> 1) * Wh,
                            rx0, rx1 - rx0,
                            red + r0o, blue + r0o, inv_g, inv_c);
                    }
                }
            });
        }
    }
}

inline bool run_stage45_cpu_roi_ws(heraw_gpu::Stage45GpuJob& j, CpuStage45Scratch& sc) {
    const auto start = std::chrono::steady_clock::now();
    auto cost_start = start;
    j.out_wall_seconds.fill(0); j.out_device_seconds.fill(0);
    auto cost_mark = [&](size_t phase) {
        const auto now = std::chrono::steady_clock::now();
        j.out_wall_seconds[phase] += std::chrono::duration<double>(now - cost_start).count();
        cost_start = now;
    };
    const int H = j.H1, W = j.W1, Hh = H / 2, Wh = W / 2, H2 = H * 2, W2 = W * 2;
    const int nt = std::max(1, j.n_threads);
    const auto& cache_prof = heraw_cache::host_cache_profile();
    const int s4_xtile = cache_prof.stage4_x_tile();
    const auto& frames = *j.frames_lin;
    const auto& fy = *j.flows_fy;
    const auto& fx = *j.flows_fx;
    const auto& motion = *j.mw_half;
    const float* cov = j.inv_cov;
    const int cy1 = j.core_y1 > 0 ? j.core_y1 : H;
    const int cx1 = j.core_x1 > 0 ? j.core_x1 : W;

    bool is_bayer = !j.is_xtrans;
    if (is_bayer) {
        for (int r = 0; r < 6 && is_bayer; ++r)
            for (int c = 0; c < 6; ++c)
                if (j.cfa6x6[r][c] != j.cfa6x6[r & 1][c & 1]) { is_bayer = false; break; }
        if (is_bayer) {
            const bool g0 = (j.cfa6x6[0][0] == 1) != (j.cfa6x6[0][1] == 1);
            const bool g1 = (j.cfa6x6[1][0] == 1) != (j.cfa6x6[1][1] == 1);
            if (!g0 || !g1) is_bayer = false;
        }
    }
    const int g_col_par[2] = {j.cfa6x6[0][1] == 1 ? 1 : 0, j.cfa6x6[1][1] == 1 ? 1 : 0};
    const uint8_t cfa2x2[2][2] = {{j.cfa6x6[0][0], j.cfa6x6[0][1]}, {j.cfa6x6[1][0], j.cfa6x6[1][1]}};

    // Precompute sparse X-Trans 4x4 Green tap offsets (dr in [-1..2], dc in [-1..2]) per (rb%6, cb%6)
    struct G4Tap { int8_t dr, dc; };
    struct G4TapList { int count = 0; G4Tap taps[16]{}; };
    G4TapList xt_g_taps[6][6];
    if (!is_bayer) {
        for (int rm = 0; rm < 6; ++rm) {
            for (int cm = 0; cm < 6; ++cm) {
                auto& lst = xt_g_taps[rm][cm];
                for (int dr = -1; dr <= 2; ++dr) {
                    const uint8_t* rcfa = j.cfa6x6[(rm + dr + 6) % 6];
                    for (int dc = -1; dc <= 2; ++dc) {
                        if (rcfa[(cm + dc + 6) % 6] == 1) {
                            lst.taps[lst.count++] = {int8_t(dr), int8_t(dc)};
                        }
                    }
                }
            }
        }
    }

    std::vector<float> fw_arr(j.N);
    std::vector<uint8_t> rob_arr(j.N), unit_mw_arr(j.N, 1);
    std::vector<std::array<float, 4>> ois_arr(j.N, {0.0f, 0.0f, 0.0f, 0.0f});
    for (int n = 0; n < j.N; ++n) {
        fw_arr[n] = heraw_gpu::gpu_frame_weight(j, n);
        rob_arr[n] = heraw_gpu::gpu_use_robust(j, n) ? 1 : 0;
        if (j.frame_ois_shifts && j.frame_ois_shifts->size() >= size_t(n + 1) * 4) {
            for (int k = 0; k < 4; ++k) ois_arr[n][k] = (*j.frame_ois_shifts)[size_t(n) * 4 + k];
        }
        if (!j.is_virtual_nd) {
            for (float m : motion[n])
                if (m != 1.0f) { unit_mw_arr[n] = 0; break; }
        }
    }

    if (!j.eta_only) sc.green.resize(size_t(H2) * W2);
    float* green = j.eta_only ? nullptr : sc.green.data();
    std::vector<double> eta_row_sum(size_t(H), 0.0);
    std::vector<int64_t> eta_row_cnt(size_t(H), 0);
    const bool need_eta = j.eta_only || j.global_eta < 0.0 || j.eta_quarter_out != nullptr;
    const bool h_ge2 = (Hh >= 2 && Wh >= 2);

    // Precompute half-grid bilinear coordinates along Y and X so Stage 4 Green
    // avoids 3*N redundant bilerp_clamped index/clamp evaluations per pixel.
    struct HalfAxis { int i0; float f0, f1; };
    std::vector<HalfAxis> gy_axis(H), gx_axis(W);
    if (h_ge2) {
        for (int Y = 0; Y < H; ++Y) {
            const float yc = clamp_f(0.5f * Y + 0.125f, 0.0f, float(Hh - 1));
            const int y0 = clamp_i(int(yc), 0, Hh - 2);
            const float fy_v = clamp_f(yc - float(y0), 0.0f, 1.0f);
            gy_axis[Y] = {y0, 1.0f - fy_v, fy_v};
        }
        for (int X = 0; X < W; ++X) {
            const float xc = clamp_f(0.5f * X + 0.125f, 0.0f, float(Wh - 1));
            const int x0 = clamp_i(int(xc), 0, Wh - 2);
            const float fx_v = clamp_f(xc - float(x0), 0.0f, 1.0f);
            gx_axis[X] = {x0, 1.0f - fx_v, fx_v};
        }
    }

    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        const int n_loc = y1 - y0;
        double loc_s_stk[64] = {};
        int64_t loc_c_stk[64] = {};
        std::vector<double> loc_s_vec;
        std::vector<int64_t> loc_c_vec;
        double* loc_s = loc_s_stk;
        int64_t* loc_c = loc_c_stk;
        if (n_loc > 64) {
            loc_s_vec.assign(size_t(n_loc), 0.0);
            loc_c_vec.assign(size_t(n_loc), 0);
            loc_s = loc_s_vec.data();
            loc_c = loc_c_vec.data();
        }
        for (int xb = 0; xb < W; xb += s4_xtile) {
            const int xe = std::min(W, xb + s4_xtile);
            for (int Y = y0; Y < y1; ++Y) {
                const float yh = 0.5f * Y + 0.125f;
                const int yi_h = clamp_i(int(yh + 0.5f), 0, Hh - 1);
                const size_t hrow_off = size_t(yi_h) * Wh;
                const HalfAxis hay = h_ge2 ? gy_axis[Y] : HalfAxis{0, 1.0f, 0.0f};
                const size_t bi_row0 = size_t(hay.i0) * Wh;

                for (int X = xb; X < xe; ++X) {
                    const bool eta_site = need_eta && (((Y | X) & 3) == 0 && Y >= j.core_y0 &&
                        Y < cy1 && X >= j.core_x0 && X < cx1);
                    if (j.eta_only && !eta_site) continue;
                    const float xh = 0.5f * X + 0.125f;
                    const size_t hi = hrow_off + clamp_i(int(xh + 0.5f), 0, Wh - 1);
                    const float axx = cov[hi * 3], axy = cov[hi * 3 + 1], ayy = cov[hi * 3 + 2];
                    const float anchor = j.g_guide[hi];
                    const float a_pos = std::max(0.0f, anchor);
                    const float threshold = 3.5f * std::sqrt(float(j.pg_sig0_sq) +
                        float(j.pg_gain) * a_pos +
                        j.q_luma_var * heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, a_pos)) + 0.008f;

                    const HalfAxis hax = h_ge2 ? gx_axis[X] : HalfAxis{0, 1.0f, 0.0f};
                    const size_t b00 = bi_row0 + hax.i0;
                    const size_t b10 = b00 + Wh;
                    auto sample_half_fast = [&](const float* p) -> float {
                        if (!h_ge2) return p[0];
                        return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                               hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                    };

#if defined(__aarch64__)
                    float32x4_t ws_v = vdupq_n_f32(0.0f), vs_v = vdupq_n_f32(0.0f);
                    const float32x4_t dlim_v = vdupq_n_f32(6.5f), half_v = vdupq_n_f32(0.5f), zero_v = vdupq_n_f32(0.0f);
#elif defined(__AVX2__)
                    __m128 ws_v = _mm_setzero_ps(), vs_v = _mm_setzero_ps();
                    const __m128 dlim_v = _mm_set1_ps(6.5f), half_v = _mm_set1_ps(0.5f);
                    const __m256 dlim8_v = _mm256_set1_ps(6.5f), half8_v = _mm256_set1_ps(0.5f);
                    const __m256 axx8_v = _mm256_set1_ps(axx), axy2_8_v = _mm256_set1_ps(2.0f * axy), ayy8_v = _mm256_set1_ps(ayy);
#else
                    float ws[4] = {}, vs[4] = {};
#endif
                    float ws0_eta = 0.0f, vs0_eta = 0.0f, w2 = 0.0f;

                    for (int n = 0; n < j.N; ++n) {
                        const float fw = fw_arr[n];
                        if (fw <= 0.0f) continue;
                        const float mw_raw = unit_mw_arr[n] ? 1.0f : sample_half_fast(motion[n].data());
                        const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                        if (mw < 0.02f) continue;
                        const float dy = n ? 2.0f * sample_half_fast(fy[n].data()) : 0.0f;
                        const float dx = n ? 2.0f * sample_half_fast(fx[n].data()) : 0.0f;
                        const float yt = (float(Y + j.origin_y) + dy) - float(j.origin_y);
                        const float xt = (float(X + j.origin_x) + dx) - float(j.origin_x);
                        if (yt < -0.5f || yt > H - 0.5f || xt < -0.5f || xt > W - 0.5f) [[unlikely]] continue;
                        const int rb = int(std::floor(yt)), cb = int(std::floor(xt));
                        const float* f_ptr = frames[n].data();
                        const bool use_rob = rob_arr[n] != 0;

#if defined(__aarch64__)
                        float32x4_t f_ws = vdupq_n_f32(0.0f), f_vs = vdupq_n_f32(0.0f);
#elif defined(__AVX2__)
                        __m128 f_ws = _mm_setzero_ps(), f_vs = _mm_setzero_ps();
#else
                        float frame_ws[4] = {}, frame_vs[4] = {};
#endif
                        float frame_ws0 = 0.0f, frame_vs0 = 0.0f, frame_w2 = 0.0f;

                        auto accum_green_sample = [&](float v, float yy0, float xx0) {
                            float rob = mw;
                            if (use_rob) {
                                const float ad = std::fabs(v - anchor);
                                if (ad > threshold) [[unlikely]] { const float q = threshold / ad; rob *= q * q * q; }
                            }
                            if (j.eta_only) {
                                const float d = axx * xx0 * xx0 + 2.0f * axy * xx0 * yy0 + ayy * yy0 * yy0;
                                if (d <= 6.5f) {
                                    const float w = rob * weight_exp(0.5f * d);
                                    frame_ws0 += w; frame_vs0 += w * v;
                                    frame_w2 += w * w;
                                }
                            } else {
                                const float yy1 = yy0 - 0.5f, xx1 = xx0 - 0.5f;
                                const float ax0 = axx * xx0 * xx0, ax1 = axx * xx1 * xx1;
                                const float ay0 = ayy * yy0 * yy0, ay1 = ayy * yy1 * yy1;
                                const float d_arr[4] = {
                                    ax0 + 2.0f * axy * xx0 * yy0 + ay0,
                                    ax1 + 2.0f * axy * xx1 * yy0 + ay0,
                                    ax0 + 2.0f * axy * xx0 * yy1 + ay1,
                                    ax1 + 2.0f * axy * xx1 * yy1 + ay1
                                };
#if defined(__aarch64__)
                                const float32x4_t dv = vld1q_f32(d_arr);
                                const uint32x4_t mask = vcleq_f32(dv, dlim_v);
                                if (vmaxvq_u32(mask) != 0) {
                                    const float32x4_t wv = vbslq_f32(mask,
                                        vmulq_n_f32(weight_exp4_neon(vmulq_f32(dv, half_v)), rob), zero_v);
                                    f_ws = vaddq_f32(f_ws, wv);
                                    f_vs = vfmaq_n_f32(f_vs, wv, v);
                                    if (eta_site) {
                                        const float w0 = vgetq_lane_f32(wv, 0);
                                        frame_ws0 += w0;
                                        frame_w2 += w0 * w0;
                                    }
                                }
#elif defined(__AVX2__)
                                const __m128 dv = _mm_loadu_ps(d_arr);
                                const __m128 mask = _mm_cmp_ps(dv, dlim_v, _CMP_LE_OQ);
                                if (_mm_movemask_ps(mask) != 0) {
                                    const __m128 wv = _mm_and_ps(mask,
                                        _mm_mul_ps(weight_exp4_avx2(_mm_mul_ps(dv, half_v)), _mm_set1_ps(rob)));
                                    f_ws = _mm_add_ps(f_ws, wv);
                                    f_vs = _mm_fmadd_ps(wv, _mm_set1_ps(v), f_vs);
                                    if (eta_site) {
                                        const float w0 = _mm_cvtss_f32(wv);
                                        frame_ws0 += w0;
                                        frame_w2 += w0 * w0;
                                    }
                                }
#else
                                if (std::min({d_arr[0], d_arr[1], d_arr[2], d_arr[3]}) <= 6.5f) {
                                    for (int p = 0; p < 4; ++p) {
                                        const float w = (d_arr[p] <= 6.5f) ? rob * weight_exp(0.5f * d_arr[p]) : 0.0f;
                                        frame_ws[p] += w;
                                        frame_vs[p] += w * v;
                                        if (eta_site && p == 0) frame_w2 += w * w;
                                    }
                                }
#endif
                            }
                        };

                        if (is_bayer) {
                            if (rb >= 1 && rb + 2 < H && cb >= 1 && cb + 2 < W) [[likely]] {
#if defined(__AVX2__)
                                if (!j.eta_only) {
                                    __m256 f_ws8 = _mm256_setzero_ps(), f_vs8 = _mm256_setzero_ps();
                                    for (int rr = rb - 1; rr <= rb + 2; ++rr) {
                                        const float yy0 = float(rr) - yt, yy1 = yy0 - 0.5f;
                                        const float* r_ptr = f_ptr + size_t(rr) * W;
                                        int c0 = cb - 1;
                                        if ((c0 & 1) != g_col_par[rr & 1]) ++c0;
                                        const float vA = r_ptr[c0], vB = r_ptr[c0 + 2];
                                        float robA = mw, robB = mw;
                                        if (use_rob) {
                                            const float adA = std::fabs(vA - anchor);
                                            if (adA > threshold) [[unlikely]] { const float q = threshold / adA; robA *= q * q * q; }
                                            const float adB = std::fabs(vB - anchor);
                                            if (adB > threshold) [[unlikely]] { const float q = threshold / adB; robB *= q * q * q; }
                                        }
                                        const float xxA0 = float(c0) - xt, xxA1 = xxA0 - 0.5f;
                                        const float xxB0 = xxA0 + 2.0f,    xxB1 = xxB0 - 0.5f;
                                        const __m256 xx_v = _mm256_setr_ps(xxA0, xxA1, xxA0, xxA1, xxB0, xxB1, xxB0, xxB1);
                                        const __m256 yy_v = _mm256_setr_ps(yy0,  yy0,  yy1,  yy1,  yy0,  yy0,  yy1,  yy1);
                                        const __m256 dv8 = _mm256_fmadd_ps(axx8_v, _mm256_mul_ps(xx_v, xx_v),
                                                           _mm256_fmadd_ps(axy2_8_v, _mm256_mul_ps(xx_v, yy_v),
                                                                           _mm256_mul_ps(ayy8_v, _mm256_mul_ps(yy_v, yy_v))));
                                        const __m256 mask8 = _mm256_cmp_ps(dv8, dlim8_v, _CMP_LE_OQ);
                                        const int m8 = _mm256_movemask_ps(mask8);
                                        if (m8 != 0) {
                                            const __m256 rob8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(robA)), _mm_set1_ps(robB), 1);
                                            const __m256 val8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(vA)), _mm_set1_ps(vB), 1);
                                            const __m256 wv8 = _mm256_and_ps(mask8,
                                                _mm256_mul_ps(weight_exp8_avx2(_mm256_mul_ps(dv8, half8_v)), rob8));
                                            f_ws8 = _mm256_add_ps(f_ws8, wv8);
                                            f_vs8 = _mm256_fmadd_ps(wv8, val8, f_vs8);
                                            if (eta_site) {
                                                if (m8 & 1) {
                                                    const float w0 = _mm256_cvtss_f32(wv8);
                                                    frame_ws0 += w0; frame_w2 += w0 * w0;
                                                }
                                                if (m8 & 16) {
                                                    const float w4 = _mm_cvtss_f32(_mm256_extractf128_ps(wv8, 1));
                                                    frame_ws0 += w4; frame_w2 += w4 * w4;
                                                }
                                            }
                                        }
                                    }
                                    f_ws = _mm_add_ps(_mm256_castps256_ps128(f_ws8), _mm256_extractf128_ps(f_ws8, 1));
                                    f_vs = _mm_add_ps(_mm256_castps256_ps128(f_vs8), _mm256_extractf128_ps(f_vs8, 1));
                                } else
#endif
                                {
                                    for (int rr = rb - 1; rr <= rb + 2; ++rr) {
                                        const float yy0 = float(rr) - yt;
                                        const float* r_ptr = f_ptr + size_t(rr) * W;
                                        int c0 = cb - 1;
                                        if ((c0 & 1) != g_col_par[rr & 1]) ++c0;
                                        accum_green_sample(r_ptr[c0],     yy0, float(c0)     - xt);
                                        accum_green_sample(r_ptr[c0 + 2], yy0, float(c0 + 2) - xt);
                                    }
                                }
                            } else {
                                const int c_hi = std::min(W - 1, cb + 2);
                                for (int rr = rb - 1; rr <= rb + 2; ++rr) {
                                    const int r = clamp_i(rr, 0, H - 1);
                                    const float yy0 = float(rr) - yt;
                                    const float* r_ptr = f_ptr + size_t(r) * W;
                                    int c_lo = std::max(0, cb - 1);
                                    if ((c_lo & 1) != g_col_par[r & 1]) ++c_lo;
                                    for (int c = c_lo; c <= c_hi; c += 2)
                                        accum_green_sample(r_ptr[c], yy0, float(c) - xt);
                                }
                            }
                        } else {
                            if (rb >= 1 && rb + 2 < H && cb >= 1 && cb + 2 < W) [[likely]] {
                                const auto& lst = xt_g_taps[((rb % 6) + 6) % 6][((cb % 6) + 6) % 6];
                                for (int t = 0; t < lst.count; ++t) {
                                    const int rr = rb + lst.taps[t].dr;
                                    const int cc = cb + lst.taps[t].dc;
                                    accum_green_sample(f_ptr[size_t(rr) * W + cc], float(rr) - yt, float(cc) - xt);
                                }
                            } else {
                                const int c_lo = std::max(0, cb - 1), c_hi = std::min(W - 1, cb + 2);
                                const int cm0 = c_lo % 6;
                                for (int rr = rb - 1; rr <= rb + 2; ++rr) {
                                    const int r = clamp_i(rr, 0, H - 1);
                                    const uint8_t* rcfa = j.cfa6x6[r % 6];
                                    const float yy0 = float(rr) - yt;
                                    const float* r_ptr = f_ptr + size_t(r) * W;
                                    int cm = cm0;
                                    for (int c = c_lo; c <= c_hi; ++c) {
                                        const uint8_t cc = rcfa[cm];
                                        if (++cm == 6) cm = 0;
                                        if (cc == 1) accum_green_sample(r_ptr[c], yy0, float(c) - xt);
                                    }
                                }
                            }
                        }
                        if (j.eta_only) {
                            ws0_eta += frame_ws0; vs0_eta += frame_vs0;
                        } else {
                            if (eta_site) ws0_eta += frame_ws0;
#if defined(__aarch64__)
                            ws_v = vaddq_f32(ws_v, f_ws); vs_v = vaddq_f32(vs_v, f_vs);
#elif defined(__AVX2__)
                            ws_v = _mm_add_ps(ws_v, f_ws); vs_v = _mm_add_ps(vs_v, f_vs);
#else
                            for (int p = 0; p < 4; ++p) { ws[p] += frame_ws[p]; vs[p] += frame_vs[p]; }
#endif
                        }
                        w2 += frame_w2;
                    }
                    (void)vs0_eta;
#if defined(__aarch64__) || defined(__AVX2__)
                    float ws[4], vs[4];
                    if (j.eta_only) {
                        ws[0] = ws0_eta;
                    } else {
#if defined(__aarch64__)
                        vst1q_f32(ws, ws_v); vst1q_f32(vs, vs_v);
#else
                        _mm_storeu_ps(ws, ws_v); _mm_storeu_ps(vs, vs_v);
#endif
                    }
                    const float ws_eta_denom = j.eta_only ? ws0_eta : ws0_eta;
#else
                    if (j.eta_only) ws[0] = ws0_eta;
                    const float ws_eta_denom = j.eta_only ? ws0_eta : ws[0];
#endif
                    if (eta_site) {
                        const float eta = ws_eta_denom > 1e-8f ? w2 / (ws_eta_denom * ws_eta_denom) : -1.0f;
                        if (j.eta_quarter_out) {
                            const int width = ((j.full_W1 > 0 ? j.full_W1 : j.W1) + 3) / 4;
                            j.eta_quarter_out[size_t((j.origin_y + Y) / 4) * width + (j.origin_x + X) / 4] = eta;
                        }
                        if (eta >= 0.0f) { loc_s[Y - y0] += eta; ++loc_c[Y - y0]; }
                    }
                    if (j.eta_only) continue;
                    float g[4];
                    for (int p = 0; p < 4; ++p) g[p] = ws[p] > 1e-8f ? vs[p] / ws[p] : anchor;
                    const float avg = 0.25f * (ws[0] + ws[1] + ws[2] + ws[3]);
                    const float phase = clamp_f((0.72f - std::min(ws[0], ws[3]) /
                        std::max(std::max(ws[1], ws[2]), 1e-6f)) / 0.28f, 0.0f, 0.48f);
                    const float alpha = std::max(clamp_f((2.3f - avg) / 1.35f, 0.0f, 0.88f), phase);
                    if (alpha > 1e-3f) {
                        const int xp = std::min(X + 1, W - 1), yp = std::min(Y + 1, H - 1);
                        const float a = j.g0_ha_1x[size_t(Y) * W + X], b = j.g0_ha_1x[size_t(Y) * W + xp];
                        const float c = j.g0_ha_1x[size_t(yp) * W + X], d = j.g0_ha_1x[size_t(yp) * W + xp];
                        const float nw = 1.0f / (std::fabs(a - d) + 0.002f), ne = 1.0f / (std::fabs(b - c) + 0.002f);
                        const float ha[4] = {a, 0.5f * (a + b), 0.5f * (a + c),
                            (nw * 0.5f * (a + d) + ne * 0.5f * (b + c)) / (nw + ne)};
                        for (int p = 0; p < 4; ++p) g[p] += alpha * (ha[p] - g[p]);
                    }
                    float* g_r0 = green + size_t(Y * 2) * W2 + X * 2;
                    float* g_r1 = g_r0 + W2;
                    g_r0[0] = g[0]; g_r0[1] = g[1];
                    g_r1[0] = g[2]; g_r1[1] = g[3];
                }
            }
        }
        if (need_eta) {
            for (int Y = y0; Y < y1; ++Y) {
                eta_row_sum[size_t(Y)] = loc_s[Y - y0];
                eta_row_cnt[size_t(Y)] = loc_c[Y - y0];
            }
        }
    }, 16);

    j.out_eta_sum = 0; j.out_eta_count = 0;
    for (int Y = 0; Y < H; ++Y) {
        j.out_eta_sum += eta_row_sum[size_t(Y)]; j.out_eta_count += eta_row_cnt[size_t(Y)];
    }
    j.out_eta_eff = j.global_eta >= 0 ? j.global_eta :
        std::max(0.01, j.out_eta_sum / double(std::max<int64_t>(1, j.out_eta_count)));
    j.out_device_label = "CPU SIMD tiled";
    cost_mark(1);
    if (j.eta_only) return true;

    sc.red.resize(size_t(H) * W);
    sc.blue.resize(size_t(H) * W);
    sc.guide.resize(size_t(H) * W);
    sc.anc_r.resize(size_t(Hh) * Wh);
    sc.anc_b.resize(size_t(Hh) * Wh);
    float* red = sc.red.data();
    float* blue = sc.blue.data();
    float* guide = sc.guide.data();
    float* anc_r = sc.anc_r.data();
    float* anc_b = sc.anc_b.data();

    // Precompute sparse normalized [-3..3]x[-3..3] chroma_anchor tap tables per (y%6, x%6, ch in {R,B})
    const bool use_canon_taps = !j.is_xtrans && is_canonical_rggb_6x6(j.cfa6x6);
    AnchorTapGrid anc_taps_dyn{};
    if (!use_canon_taps) anc_taps_dyn = build_anchor_tap_grid(j.cfa6x6);
    const AnchorTapGrid& anc_taps = use_canon_taps ? kCanonicalRggbTapsR3 : anc_taps_dyn;

    parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
        for (int yi = r0; yi < r1; ++yi) {
            const int ay0 = clamp_i(2 * yi, 0, H - 1);
            const int ay1 = clamp_i(2 * yi + 1, 0, H - 1);
            float* ar = anc_r + size_t(yi) * Wh;
            float* ab = anc_b + size_t(yi) * Wh;
            const bool y_in = (ay0 >= 3 && ay1 + 3 < H);
            for (int xi = 0; xi < Wh; ++xi) {
                const int ax0 = clamp_i(2 * xi, 0, W - 1);
                const int ax1 = clamp_i(2 * xi + 1, 0, W - 1);
                if (y_in && ax0 >= 3 && ax1 + 3 < W) {
                    const auto& lr = anc_taps[0][ay0 % 6][ax0 % 6];
                    float sr = 0.0f;
                    const float* base_r = j.c_anc_1x + size_t(ay0) * W + ax0;
                    for (int k = 0; k < lr.count; ++k)
                        sr += lr.nw[k] * base_r[ptrdiff_t(lr.dy[k]) * W + lr.dx[k]];
                    ar[xi] = sr;

                    const auto& lb = anc_taps[1][ay1 % 6][ax1 % 6];
                    float sb = 0.0f;
                    const float* base_b = j.c_anc_1x + size_t(ay1) * W + ax1;
                    for (int k = 0; k < lb.count; ++k)
                        sb += lb.nw[k] * base_b[ptrdiff_t(lb.dy[k]) * W + lb.dx[k]];
                    ab[xi] = sb;
                } else {
                    ar[xi] = chroma_anchor(j, ay0, ax0, 0);
                    ab[xi] = chroma_anchor(j, ay1, ax1, 2);
                }
            }
        }
    });

    // Precompute sparse X-Trans 6x6 R/B tap lists (exact 8 taps out of 36 per 6x6 cell!)
    struct RBTapList { int count = 0; int8_t ky[12]{}; int8_t kx[12]{}; };
    RBTapList xt_rb_taps[2][6][6];
    if (j.is_xtrans) {
        for (int b = 0; b < 2; ++b) {
            const uint8_t target = b ? 2 : 0;
            for (int ym = 0; ym < 6; ++ym) {
                for (int xm = 0; xm < 6; ++xm) {
                    auto& lst = xt_rb_taps[b][ym][xm];
                    for (int ky = 0; ky < 6; ++ky) {
                        const uint8_t* rcfa = j.cfa6x6[(ym + ky) % 6];
                        for (int kx = 0; kx < 6; ++kx) {
                            if (rcfa[(xm + kx) % 6] == target && lst.count < 12) {
                                lst.ky[lst.count] = int8_t(ky);
                                lst.kx[lst.count] = int8_t(kx);
                                ++lst.count;
                            }
                        }
                    }
                }
            }
        }
    }

    // Precompute half-grid bilinear coordinates for Stage 4 R (b=0) and B (b=1)
    std::vector<HalfAxis> cy_axis[2], cx_axis[2];
    if (h_ge2) {
        for (int b = 0; b < 2; ++b) {
            cy_axis[b].resize(H);
            cx_axis[b].resize(W);
            for (int Y = 0; Y < H; ++Y) {
                const float yc = clamp_f(0.25f * float(2 * Y + b), 0.0f, float(Hh - 1));
                const int y0 = clamp_i(int(yc), 0, Hh - 2);
                const float fy_v = clamp_f(yc - float(y0), 0.0f, 1.0f);
                cy_axis[b][Y] = {y0, 1.0f - fy_v, fy_v};
            }
            for (int X = 0; X < W; ++X) {
                const float xc = clamp_f(0.25f * float(2 * X + b), 0.0f, float(Wh - 1));
                const int x0 = clamp_i(int(xc), 0, Wh - 2);
                const float fx_v = clamp_f(xc - float(x0), 0.0f, 1.0f);
                cx_axis[b][X] = {x0, 1.0f - fx_v, fx_v};
            }
        }
    }

    const int opt_oy_legacy = j.eff_opt_origin_y(), opt_ox_legacy = j.eff_opt_origin_x();
    const float opt_cy = 0.5f * float(j.eff_opt_full_H1()), opt_cx = 0.5f * float(j.eff_opt_full_W1());
    const float inv_opt_r = 1.0f / std::max(1.0f, std::max(opt_cy, opt_cx));
    const float hl_lim = j.glint_desat ? (j.is_astro ? 0.88f : 0.85f) : 1.0e6f;
    const bool bayer_rb_direct[2] = {is_bayer && cfa2x2[0][0] == 0, is_bayer && cfa2x2[1][1] == 2};

    auto sample_green_2x = [&](float gy_s, float gx_s) -> float {
        if (gy_s >= 0.0f && gy_s < float(H2 - 1) && gx_s >= 0.0f && gx_s < float(W2 - 1)) {
            const int y0 = int(gy_s), x0 = int(gx_s);
            const float fy_v = gy_s - float(y0), fx_v = gx_s - float(x0);
            const float* r0 = green + size_t(y0) * W2 + x0;
            const float* r1 = r0 + W2;
            return (1.0f - fy_v) * ((1.0f - fx_v) * r0[0] + fx_v * r0[1]) +
                   fy_v * ((1.0f - fx_v) * r1[0] + fx_v * r1[1]);
        }
        return bilerp_clamped(green, H2, W2, gy_s, gx_s);
    };

    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        for (int xb = 0; xb < W; xb += s4_xtile) {
            const int xe = std::min(W, xb + s4_xtile);
            for (int Y = y0; Y < y1; ++Y) {
                const int yi = clamp_i((Y + 1) >> 1, 0, Hh - 1);
                const size_t hrow = size_t(yi) * Wh;
                const HalfAxis hay0 = h_ge2 ? cy_axis[0][Y] : HalfAxis{0, 1.0f, 0.0f};
                const HalfAxis hay1 = h_ge2 ? cy_axis[1][Y] : HalfAxis{0, 1.0f, 0.0f};

                for (int X = xb; X < xe; ++X) {
                    const int xi = clamp_i((X + 1) >> 1, 0, Wh - 1);
                    const size_t hi = hrow + xi;
                    const float axx = 0.6f * cov[hi * 3], axy = 0.6f * cov[hi * 3 + 1], ayy = 0.6f * cov[hi * 3 + 2];
                    const float g_gd = j.g_guide[hi];

                    for (int b = 0; b < 2; ++b) {
                        const int r2 = 2 * Y + b, c2 = 2 * X + b;
                        const float yr = 0.5f * r2, xr = 0.5f * c2;
                        const float anchor = b ? anc_b[hi] : anc_r[hi];
                        const float c_pos = std::max(0.0f, std::max(anchor, g_gd));
                        const float threshold = 4.0f * std::sqrt(float(j.pg_sig0_sq) + float(j.pg_gain) * c_pos +
                            j.q_chroma_var * heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, c_pos)) + 0.01f;
                        const float wb = b ? j.wb_b : j.wb_r;
                        const float anchor_wb = anchor * wb, thr_wb = threshold * wb;
                        const float ry = yr + opt_oy_legacy - opt_cy, rx = xr + opt_ox_legacy - opt_cx;
                        const float rn = (rx * inv_opt_r) * (rx * inv_opt_r) + (ry * inv_opt_r) * (ry * inv_opt_r);
                        const float lca = (b ? j.lca_b_k1 : j.lca_r_k1) + (b ? j.lca_b_k2 : j.lca_r_k2) * rn;
                        const float lca_dy = lca * ry, lca_dx = lca * rx;
                        const uint8_t target_ch = b ? 2 : 0;

                        const HalfAxis& hay = b ? hay1 : hay0;
                        const HalfAxis hax = h_ge2 ? cx_axis[b][X] : HalfAxis{0, 1.0f, 0.0f};
                        const size_t b00 = size_t(hay.i0) * Wh + hax.i0;
                        const size_t b10 = b00 + Wh;
                        auto sample_half_c = [&](const float* p) -> float {
                            if (!h_ge2) return p[0];
                            return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                                   hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                        };

                        float weight = 0.0f, value = 0.0f;
                        for (int n = 0; n < j.N; ++n) {
                            const float fw = fw_arr[n];
                            if (fw <= 0.0f) continue;
                            const float mw_raw = unit_mw_arr[n] ? 1.0f : sample_half_c(motion[n].data());
                            const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                            if (mw < 0.02f) continue;
                            const float dy = (n ? 2.0f * sample_half_c(fy[n].data()) : 0.0f) + lca_dy + ois_arr[n][b * 2];
                            const float dx = (n ? 2.0f * sample_half_c(fx[n].data()) : 0.0f) + lca_dx + ois_arr[n][b * 2 + 1];
                            const float yt = ((yr + j.origin_y) + dy) - j.origin_y;
                            const float xt = ((xr + j.origin_x) + dx) - j.origin_x;
                            if (yt < 0.0f || yt > H - 1 || xt < 0.0f || xt > W - 1) continue;
                            const float* f_ptr = frames[n].data();
                            const bool use_rob = rob_arr[n] != 0;
                            float frame_weight = 0.0f, frame_value = 0.0f;

                            if (!j.is_xtrans) {
                                const int qy = int(std::floor((yt - b) * 0.5f)), qx = int(std::floor((xt - b) * 0.5f));
                                const int rr0 = 2 * qy + b, rr1 = rr0 + 2;
                                const int cc0 = 2 * qx + b, cc1 = cc0 + 2;
                                if (bayer_rb_direct[b] && rr0 >= b && rr1 <= H - 2 + b && rr1 < H &&
                                    cc0 >= b && cc1 <= W - 2 + b && cc1 < W) {
                                    const float yy0 = float(rr0) - yt, yy1 = float(rr1) - yt;
                                    const float xx0 = float(cc0) - xt, xx1 = float(cc1) - xt;
                                    const float ax0 = axx * xx0 * xx0, ax1 = axx * xx1 * xx1;
                                    const float ay0 = ayy * yy0 * yy0, ay1 = ayy * yy1 * yy1;
                                    const float d4[4] = {
                                        ax0 + 2.0f * axy * xx0 * yy0 + ay0,
                                        ax1 + 2.0f * axy * xx1 * yy0 + ay0,
                                        ax0 + 2.0f * axy * xx0 * yy1 + ay1,
                                        ax1 + 2.0f * axy * xx1 * yy1 + ay1
                                    };
                                    float w_exp4[4];
#if defined(__aarch64__)
                                    vst1q_f32(w_exp4, weight_exp4_neon(vmulq_n_f32(vld1q_f32(d4), 0.5f)));
#elif defined(__AVX2__)
                                    _mm_storeu_ps(w_exp4, weight_exp4_avx2(_mm_mul_ps(_mm_loadu_ps(d4), _mm_set1_ps(0.5f))));
#else
                                    for (int l = 0; l < 4; ++l) w_exp4[l] = (d4[l] <= 7.5f) ? weight_exp(0.5f * d4[l]) : 0.0f;
#endif
                                    const int rrs[2] = {rr0, rr1}, ccs[2] = {cc0, cc1};
                                    const float gy_src0 = 2.0f * ((float(rr0 + j.origin_y) - dy) - j.origin_y);
                                    const float gx_src0 = 2.0f * ((float(cc0 + j.origin_x) - dx) - j.origin_x);
                                    if (gy_src0 >= 0.0f && gy_src0 + 4.0f < float(H2 - 1) &&
                                        gx_src0 >= 0.0f && gx_src0 + 4.0f < float(W2 - 1)) {
                                        const int y0_g = int(gy_src0), x0_g = int(gx_src0);
                                        if (y0_g + 5 < H2 && x0_g + 5 < W2) {
                                            const float fy_g = gy_src0 - float(y0_g), fx_g = gx_src0 - float(x0_g);
                                            const float w00 = (1.0f - fy_g) * (1.0f - fx_g);
                                            const float w01 = (1.0f - fy_g) * fx_g;
                                            const float w10 = fy_g * (1.0f - fx_g);
                                            const float w11 = fy_g * fx_g;
                                            const float* g_base = green + size_t(y0_g) * W2 + x0_g;
                                            for (int ky = 0; ky < 2; ++ky) {
                                                const float* f_row = f_ptr + size_t(rrs[ky]) * W;
                                                const float* g_ky = g_base + size_t(4 * ky) * W2;
                                                for (int kx = 0; kx < 2; ++kx) {
                                                    const int idx4 = ky * 2 + kx;
                                                    if (d4[idx4] > 7.5f) continue;
                                                    const float v = f_row[ccs[kx]] * wb;
                                                    const float* gp = g_ky + 4 * kx;
                                                    const float g = w00 * gp[0] + w01 * gp[1] + w10 * gp[W2] + w11 * gp[W2 + 1];
                                                    float rob = 1.0f;
                                                    if (use_rob) {
                                                        const float ad = std::fabs(v - anchor_wb);
                                                        if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                                    }
                                                    const float w = mw * rob * w_exp4[idx4];
                                                    frame_weight += w; frame_value += w * (v - g);
                                                }
                                            }
                                        } else {
                                            for (int ky = 0; ky < 2; ++ky) {
                                                const int rr = rrs[ky];
                                                const float gy_src = 2.0f * ((float(rr + j.origin_y) - dy) - j.origin_y);
                                                const float* f_row = f_ptr + size_t(rr) * W;
                                                for (int kx = 0; kx < 2; ++kx) {
                                                    const int idx4 = ky * 2 + kx;
                                                    if (d4[idx4] > 7.5f) continue;
                                                    const int cc = ccs[kx];
                                                    const float v = f_row[cc] * wb;
                                                    const float gx_src = 2.0f * ((float(cc + j.origin_x) - dx) - j.origin_x);
                                                    const float g = sample_green_2x(gy_src, gx_src);
                                                    float rob = 1.0f;
                                                    if (use_rob) {
                                                        const float ad = std::fabs(v - anchor_wb);
                                                        if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                                    }
                                                    const float w = mw * rob * w_exp4[idx4];
                                                    frame_weight += w; frame_value += w * (v - g);
                                                }
                                            }
                                        }
                                    } else {
                                        for (int ky = 0; ky < 2; ++ky) {
                                            const int rr = rrs[ky];
                                            const float gy_src = 2.0f * ((float(rr + j.origin_y) - dy) - j.origin_y);
                                            const float* f_row = f_ptr + size_t(rr) * W;
                                            for (int kx = 0; kx < 2; ++kx) {
                                                const int idx4 = ky * 2 + kx;
                                                if (d4[idx4] > 7.5f) continue;
                                                const int cc = ccs[kx];
                                                const float v = f_row[cc] * wb;
                                                const float gx_src = 2.0f * ((float(cc + j.origin_x) - dx) - j.origin_x);
                                                const float g = sample_green_2x(gy_src, gx_src);
                                                float rob = 1.0f;
                                                if (use_rob) {
                                                    const float ad = std::fabs(v - anchor_wb);
                                                    if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                                }
                                                const float w = mw * rob * w_exp4[idx4];
                                                frame_weight += w; frame_value += w * (v - g);
                                            }
                                        }
                                    }
                                } else {
                                    for (int ky = 0; ky < 2; ++ky) {
                                        const int rr = clamp_i(2 * (qy + ky) + b, b, H - 2 + b);
                                        if (rr < 0 || rr >= H) continue;
                                        const float yy = float(rr) - yt;
                                        const float gy_src = 2.0f * ((float(rr + j.origin_y) - dy) - j.origin_y);
                                        for (int kx = 0; kx < 2; ++kx) {
                                            const int cc = clamp_i(2 * (qx + kx) + b, b, W - 2 + b);
                                            if (cc < 0 || cc >= W) continue;
                                            const uint8_t ch_here = is_bayer ? cfa2x2[rr & 1][cc & 1] : j.cfa6x6[rr % 6][cc % 6];
                                            if (ch_here != target_ch) continue;
                                            const float xx = float(cc) - xt;
                                            const float d = axx * xx * xx + 2.0f * axy * xx * yy + ayy * yy * yy;
                                            if (d > 7.5f) continue;
                                            const float v = f_ptr[size_t(rr) * W + cc] * wb;
                                            const float gx_src = 2.0f * ((float(cc + j.origin_x) - dx) - j.origin_x);
                                            const float g = sample_green_2x(gy_src, gx_src);
                                            float rob = 1.0f;
                                            if (use_rob) {
                                                const float ad = std::fabs(v - anchor_wb);
                                                if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                            }
                                            const float w = mw * rob * weight_exp(0.5f * d);
                                            frame_weight += w; frame_value += w * (v - g);
                                        }
                                    }
                                }
                            } else {
                                const int by = int(std::floor(yt)) - 2, bx = int(std::floor(xt)) - 2;
                                if (by >= 0 && by + 5 < H && bx >= 0 && bx + 5 < W) {
                                    const auto& lst = xt_rb_taps[b][by % 6][bx % 6];
                                    float d_buf[12];
                                    for (int t = 0; t < lst.count; ++t) {
                                        const float yy = float(by + lst.ky[t]) - yt;
                                        const float xx = float(bx + lst.kx[t]) - xt;
                                        d_buf[t] = 0.55f * (axx * xx * xx + 2.0f * axy * xx * yy + ayy * yy * yy);
                                    }
                                    for (int t = lst.count; t < 12; ++t) d_buf[t] = 80.0f;
                                    float w_buf[12];
#if defined(__aarch64__)
                                    for (int t = 0; t < lst.count; t += 4)
                                        vst1q_f32(w_buf + t, weight_exp4_neon(vmulq_n_f32(vld1q_f32(d_buf + t), 0.5f)));
#elif defined(__AVX2__)
                                    if (lst.count <= 8) {
                                        _mm256_storeu_ps(w_buf, weight_exp8_avx2(_mm256_mul_ps(_mm256_loadu_ps(d_buf), _mm256_set1_ps(0.5f))));
                                    } else {
                                        for (int t = 0; t < lst.count; t += 4)
                                            _mm_storeu_ps(w_buf + t, weight_exp4_avx2(_mm_mul_ps(_mm_loadu_ps(d_buf + t), _mm_set1_ps(0.5f))));
                                    }
#else
                                    for (int t = 0; t < lst.count; ++t)
                                        w_buf[t] = (d_buf[t] <= 9.5f) ? weight_exp(0.5f * d_buf[t]) : 0.0f;
#endif
                                    for (int t = 0; t < lst.count; ++t) {
                                        if (d_buf[t] > 9.5f) continue;
                                        const int rr = by + lst.ky[t], cc = bx + lst.kx[t];
                                        const float v = f_ptr[size_t(rr) * W + cc] * wb;
                                        const float gy_src = 2.0f * ((float(rr + j.origin_y) - dy) - j.origin_y);
                                        const float gx_src = 2.0f * ((float(cc + j.origin_x) - dx) - j.origin_x);
                                        const float g = sample_green_2x(gy_src, gx_src);
                                        float rob = 1.0f;
                                        if (use_rob) {
                                            const float ad = std::fabs(v - anchor_wb);
                                            if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                        }
                                        const float w = mw * rob * w_buf[t];
                                        frame_weight += w; frame_value += w * (v - g);
                                    }
                                } else {
                                    for (int ky = 0; ky < 6; ++ky) {
                                        const int rr = by + ky;
                                        if (rr < 0 || rr >= H) continue;
                                        const uint8_t* rcfa = j.cfa6x6[rr % 6];
                                        const float yy = float(rr) - yt;
                                        const float gy_src = 2.0f * ((float(rr + j.origin_y) - dy) - j.origin_y);
                                        for (int kx = 0; kx < 6; ++kx) {
                                            const int cc = bx + kx;
                                            if (cc < 0 || cc >= W || rcfa[cc % 6] != target_ch) continue;
                                            const float xx = float(cc) - xt;
                                            const float d = 0.55f * (axx * xx * xx + 2.0f * axy * xx * yy + ayy * yy * yy);
                                            if (d > 9.5f) continue;
                                            const float v = f_ptr[size_t(rr) * W + cc] * wb;
                                            const float gx_src = 2.0f * ((float(cc + j.origin_x) - dx) - j.origin_x);
                                            const float g = sample_green_2x(gy_src, gx_src);
                                            float rob = 1.0f;
                                            if (use_rob) {
                                                const float ad = std::fabs(v - anchor_wb);
                                                if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                            }
                                            const float w = mw * rob * weight_exp(0.5f * d);
                                            frame_weight += w; frame_value += w * (v - g);
                                        }
                                    }
                                }
                            }
                            weight += frame_weight; value += frame_value;
                        }
                        const float g = green[size_t(r2) * W2 + c2];
                        float diff = weight > 1e-8f ? float(value / weight) : anchor_wb - g;
                        const float peak = std::max(g, anchor);
                        if (peak > hl_lim) {
                            const float t = clamp_f((peak - hl_lim) / 0.14f, 0.0f, 1.0f);
                            diff *= (1.0f - t) * (1.0f - t);
                        }
                        (b ? blue : red)[size_t(Y) * W + X] = diff;
                    }
                }
            }
        }
    }, 16);

    const bool untiled_full = !(j.core_y1 > 0 && j.core_x1 > 0);
    if (untiled_full) {
        sc.anc_r.release();
        sc.anc_b.release();
    }

    if (j.on_stage4_done) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        j.on_stage4_done(j.out_eta_eff, seconds, j.out_device_label);
    }
    double sig2 = 0.0, gain = 0.0;
    heraw_gpu::gpu_stage5_gat_params(j, j.out_eta_eff, sig2, gain);
    cost_mark(2);
    const double ped = 4.0 * std::sqrt(sig2), gat_c = 0.375 * gain * gain + sig2, sqrt_c = std::sqrt(gat_c);
    const float ped_f = float(ped), gain_f = float(gain), gat_c_f = float(gat_c), sqrt_c_f = float(sqrt_c);

    sc.z.resize(size_t(H2) * W2);
    float* z = sc.z.data();
    parallel_for_rows(H2, nt, [&](int y0, int y1, int) {
        size_t i = size_t(y0) * W2;
        const size_t i_end = size_t(y1) * W2;
#if defined(__aarch64__)
        const float32x4_t zero_v = vdupq_n_f32(0.0f), two_v = vdupq_n_f32(2.0f);
        const float32x4_t ped_v = vdupq_n_f32(ped_f), gain_v = vdupq_n_f32(gain_f);
        const float32x4_t gatc_v = vdupq_n_f32(gat_c_f), sqrtc_v = vdupq_n_f32(sqrt_c_f);
        for (; i + 4 <= i_end; i += 4) {
            const float32x4_t v = vmaxq_f32(zero_v, vaddq_f32(vld1q_f32(green + i), ped_v));
            const float32x4_t den_s = vaddq_f32(vsqrtq_f32(vfmaq_f32(gatc_v, gain_v, v)), sqrtc_v);
            vst1q_f32(z + i, vdivq_f32(vmulq_f32(two_v, v), den_s));
        }
#elif defined(__AVX2__)
#if HERAW_AVX512_ENABLED
        if (heraw_cache::use_avx512() && i + 16 <= i_end) {
            i = detail_s45::gat_fwd_span_avx512(green, z, i, i_end, ped_f, gain_f, gat_c_f, sqrt_c_f);
        }
#endif
        const __m256 zero_v = _mm256_setzero_ps(), two_v = _mm256_set1_ps(2.0f);
        const __m256 ped_v = _mm256_set1_ps(ped_f), gain_v = _mm256_set1_ps(gain_f);
        const __m256 gatc_v = _mm256_set1_ps(gat_c_f), sqrtc_v = _mm256_set1_ps(sqrt_c_f);
        for (; i + 8 <= i_end; i += 8) {
            const __m256 v = _mm256_max_ps(zero_v, _mm256_add_ps(_mm256_loadu_ps(green + i), ped_v));
            const __m256 den_s = _mm256_add_ps(_mm256_sqrt_ps(_mm256_fmadd_ps(gain_v, v, gatc_v)), sqrtc_v);
            _mm256_storeu_ps(z + i, _mm256_div_ps(_mm256_mul_ps(two_v, v), den_s));
        }
#endif
        for (; i < i_end; ++i) {
            const float v = std::max(0.0f, green[i] + ped_f);
            z[i] = 2.0f * v / (std::sqrt(gain_f * v + gat_c_f) + sqrt_c_f);
        }
    });

    const float* den = z;
    if (j.denoise_strength > 1e-4f) {
        sc.den.resize(size_t(H2) * W2);
        multiscale_dct_denoise_gat(sc.den.data(), H2, W2, nt, j.denoise_strength, j.edge_polish,
                                   j.snr_boost_half, Hh, Wh, &j, z, &sc.dct_pilot);
        den = sc.den.data();
    }

    sc.variance.resize(size_t(Hh) * Wh);
    float* variance = sc.variance.data();
    parallel_for_rows(Hh, nt, [&](int y0, int y1, int) {
        for (int y = y0; y < y1; ++y) {
            float* __restrict vrow = variance + size_t(y) * Wh;
            for (int x = 0; x < Wh; ++x) {
                const size_t base = size_t(y * 4) * W2 + size_t(x * 4);
#if defined(__AVX2__)
                const __m128 d0 = _mm_sub_ps(_mm_loadu_ps(z + base), _mm_loadu_ps(den + base));
                const __m128 d1 = _mm_sub_ps(_mm_loadu_ps(z + base + W2), _mm_loadu_ps(den + base + W2));
                const __m128 d2 = _mm_sub_ps(_mm_loadu_ps(z + base + 2 * W2), _mm_loadu_ps(den + base + 2 * W2));
                const __m128 d3 = _mm_sub_ps(_mm_loadu_ps(z + base + 3 * W2), _mm_loadu_ps(den + base + 3 * W2));
                const __m128 s01 = _mm_fmadd_ps(d1, d1, _mm_mul_ps(d0, d0));
                const __m128 s23 = _mm_fmadd_ps(d3, d3, _mm_mul_ps(d2, d2));
                __m128 s = _mm_add_ps(s01, s23);
                s = _mm_hadd_ps(s, s);
                s = _mm_hadd_ps(s, s);
                vrow[x] = std::min(_mm_cvtss_f32(s) * 0.0625f, 1.25f);
#elif defined(__aarch64__)
                const float32x4_t d0 = vsubq_f32(vld1q_f32(z + base), vld1q_f32(den + base));
                const float32x4_t d1 = vsubq_f32(vld1q_f32(z + base + W2), vld1q_f32(den + base + W2));
                const float32x4_t d2 = vsubq_f32(vld1q_f32(z + base + 2 * W2), vld1q_f32(den + base + 2 * W2));
                const float32x4_t d3 = vsubq_f32(vld1q_f32(z + base + 3 * W2), vld1q_f32(den + base + 3 * W2));
                const float32x4_t s = vaddq_f32(vfmaq_f32(vmulq_f32(d0, d0), d1, d1),
                                                vfmaq_f32(vmulq_f32(d2, d2), d3, d3));
                vrow[x] = std::min(vaddvq_f32(s) * 0.0625f, 1.25f);
#else
                float sum = 0.0f;
                for (int dy = 0; dy < 4; ++dy) {
                    const size_t roff = base + size_t(dy) * W2;
                    for (int dx = 0; dx < 4; ++dx) {
                        const float diff = z[roff + dx] - den[roff + dx];
                        sum += diff * diff;
                    }
                }
                vrow[x] = std::min(sum * 0.0625f, 1.25f);
#endif
            }
        }
    });
    sep_gaussian_2d(variance, variance, Hh, Wh, 8.0f, nt);
    parallel_for_rows(H2, nt, [&](int y0, int y1, int) {
        const float q_gain = 0.25f * gain_f;
        for (int y = y0; y < y1; ++y) {
            const float* __restrict zm = z + size_t(clamp_i(y - 1, 0, H2 - 1)) * W2;
            const float* __restrict z0 = z + size_t(y) * W2;
            const float* __restrict zp = z + size_t(clamp_i(y + 1, 0, H2 - 1)) * W2;
            const float* __restrict dn = den + size_t(y) * W2;
            const float* __restrict vr = variance + size_t(y >> 2) * Wh;
            float* __restrict gr = green + size_t(y) * W2;

            auto eval_inv = [&](int x, int xm, int xp) {
                const float lo = std::min({zm[xm], zm[x], zm[xp], z0[xm], z0[x], z0[xp], zp[xm], zp[x], zp[xp]});
                const float hi = std::max({zm[xm], zm[x], zm[xp], z0[xm], z0[x], z0[xp], zp[xm], zp[x], zp[xp]});
                const float v = clamp_f(dn[x], lo, hi);
                const float dv = vr[x >> 2];
                gr[x] = sqrt_c_f * v + q_gain * (v * v + dv) - ped_f;
            };
            eval_inv(0, 0, std::min(1, W2 - 1));
            int x = 1;
#if defined(__aarch64__)
            const float32x4_t sc_v = vdupq_n_f32(sqrt_c_f), qg_v = vdupq_n_f32(q_gain), ped_v = vdupq_n_f32(ped_f);
            for (; x < W2 - 1 && (x & 3); ++x) eval_inv(x, x - 1, x + 1);
            for (; x + 4 <= W2 - 1; x += 4) {
                const float32x4_t m_l = vld1q_f32(zm + x - 1), m_c = vld1q_f32(zm + x), m_r = vld1q_f32(zm + x + 1);
                const float32x4_t c_l = vld1q_f32(z0 + x - 1), c_c = vld1q_f32(z0 + x), c_r = vld1q_f32(z0 + x + 1);
                const float32x4_t p_l = vld1q_f32(zp + x - 1), p_c = vld1q_f32(zp + x), p_r = vld1q_f32(zp + x + 1);
                const float32x4_t lo = vminq_f32(vminq_f32(vminq_f32(m_l, m_c), vminq_f32(m_r, c_l)),
                                                 vminq_f32(vminq_f32(c_c, c_r), vminq_f32(p_l, vminq_f32(p_c, p_r))));
                const float32x4_t hi = vmaxq_f32(vmaxq_f32(vmaxq_f32(m_l, m_c), vmaxq_f32(m_r, c_l)),
                                                 vmaxq_f32(vmaxq_f32(c_c, c_r), vmaxq_f32(p_l, vmaxq_f32(p_c, p_r))));
                const float32x4_t v = vminq_f32(hi, vmaxq_f32(lo, vld1q_f32(dn + x)));
                const float32x4_t dv = vdupq_n_f32(vr[x >> 2]);
                vst1q_f32(gr + x, vsubq_f32(vfmaq_f32(vmulq_f32(sc_v, v), qg_v, vfmaq_f32(dv, v, v)), ped_v));
            }
#elif defined(__AVX2__)
            for (; x < W2 - 1 && (x & 3); ++x) eval_inv(x, x - 1, x + 1);
#if HERAW_AVX512_ENABLED
            if (heraw_cache::use_avx512() && x + 16 <= W2 - 1) {
                x = detail_s45::gat_inv_row_avx512(zm, z0, zp, dn, vr, gr, x, W2, sqrt_c_f, q_gain, ped_f);
            }
#endif
            const __m256 sc_v = _mm256_set1_ps(sqrt_c_f), qg_v = _mm256_set1_ps(q_gain), ped_v = _mm256_set1_ps(ped_f);
            for (; x + 8 <= W2 - 1; x += 8) {
                const __m256 m_l = _mm256_loadu_ps(zm + x - 1), m_c = _mm256_loadu_ps(zm + x), m_r = _mm256_loadu_ps(zm + x + 1);
                const __m256 c_l = _mm256_loadu_ps(z0 + x - 1), c_c = _mm256_loadu_ps(z0 + x), c_r = _mm256_loadu_ps(z0 + x + 1);
                const __m256 p_l = _mm256_loadu_ps(zp + x - 1), p_c = _mm256_loadu_ps(zp + x), p_r = _mm256_loadu_ps(zp + x + 1);
                const __m256 lo = _mm256_min_ps(_mm256_min_ps(_mm256_min_ps(m_l, m_c), _mm256_min_ps(m_r, c_l)),
                                                _mm256_min_ps(_mm256_min_ps(c_c, c_r), _mm256_min_ps(p_l, _mm256_min_ps(p_c, p_r))));
                const __m256 hi = _mm256_max_ps(_mm256_max_ps(_mm256_max_ps(m_l, m_c), _mm256_max_ps(m_r, c_l)),
                                                _mm256_max_ps(_mm256_max_ps(c_c, c_r), _mm256_max_ps(p_l, _mm256_max_ps(p_c, p_r))));
                const __m256 v = _mm256_min_ps(hi, _mm256_max_ps(lo, _mm256_loadu_ps(dn + x)));
                const __m128 dv0 = _mm_set1_ps(vr[x >> 2]), dv1 = _mm_set1_ps(vr[(x + 4) >> 2]);
                const __m256 dv = _mm256_insertf128_ps(_mm256_castps128_ps256(dv0), dv1, 1);
                _mm256_storeu_ps(gr + x, _mm256_sub_ps(_mm256_fmadd_ps(qg_v, _mm256_fmadd_ps(v, v, dv), _mm256_mul_ps(sc_v, v)), ped_v));
            }
#endif
            for (; x < W2 - 1; ++x) eval_inv(x, x - 1, x + 1);
            if (W2 > 1) eval_inv(W2 - 1, W2 - 2, W2 - 1);
        }
    });
    if (untiled_full) {
        if (j.psf_iters > 0) {
            std::swap(sc.rl_ws.lum0, sc.z);
        }
        sc.z.release();
        sc.den.release();
        sc.dct_pilot.release();
        sc.variance.release();
    }

    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        for (int y = y0; y < y1; ++y) {
            const float* g0 = green + size_t(2 * y) * W2;
            const float* g1 = g0 + W2;
            float* gd = guide + size_t(y) * W;
            for (int x = 0; x < W; ++x)
                gd[x] = 0.5f * (g0[2 * x + 1] + g1[2 * x]);
        }
    });
    double mean = j.global_mean_g;
    cost_mark(3);
    if (mean < 0) {
        mean = 0;
        for (size_t i = 0; i < size_t(H) * W; i += 16) mean += std::max(0.0f, guide[i]);
        mean /= double((size_t(H) * W + 15) / 16);
    }
    if (j.chroma_denoise > 1e-4f) {
        sc.mr.resize(size_t(H) * W);
        sc.mb.resize(size_t(H) * W);
        median3x3_plane(red, sc.mr.data(), H, W, nt);
        median3x3_plane(blue, sc.mb.data(), H, W, nt);
        if (j.is_astro) {
            std::swap(sc.red, sc.mr);
            std::swap(sc.blue, sc.mb);
            red = sc.red.data(); blue = sc.blue.data();
        } else {
            median3x3_plane(sc.mr.data(), red, H, W, nt);
            median3x3_plane(sc.mb.data(), blue, H, W, nt);
        }
        if (j.glint_desat) {
            float* bg = sc.mr.data();
            sep_gaussian_2d(guide, bg, H, W, 2.5f, nt);
            const float inv_wbr_gd = 1.0f / std::max(1e-4f, j.wb_r);
            const float inv_wbb_gd = 1.0f / std::max(1e-4f, j.wb_b);
            parallel_for_rows(H, nt, [&](int y0, int y1, int) {
                for (size_t i = size_t(y0) * W; i < size_t(y1) * W; ++i) {
                    const float spike_g = std::max(0.0f, guide[i] - bg[i]);
                    const float excess = spike_g > 0.015f ? (spike_g + 0.35f * std::max(0.0f, std::max(red[i], blue[i]))) : 0.0f;
                    const float peak = std::max(guide[i], std::max((guide[i] + red[i]) * inv_wbr_gd, (guide[i] + blue[i]) * inv_wbb_gd));
                    const float ds = std::max(clamp_f((excess - 0.045f) / 0.12f, 0.0f, 0.92f),
                                              clamp_f((peak - 0.94f) / 0.10f, 0.0f, 0.85f));
                    red[i] *= 1.0f - ds; blue[i] *= 1.0f - ds;
                }
            });
        }
    }
    const float sigma = heraw_gpu::gpu_stage5_chroma_sigma(j, j.out_eta_eff, mean);
    if (j.chroma_denoise > 1e-4f) {
        atrous_global(red, blue, guide, j, sigma, sc.mr, sc.mb);
    } else {
        atrous_global(red, blue, guide, j, sigma, sc.tr, sc.tb);
    }

    const float inv_wbr = 1.0f / std::max(1e-4f, j.wb_r);
    const float inv_wbb = 1.0f / std::max(1e-4f, j.wb_b);
    auto assemble_region = [&](float* dst_base, int dst_stride_px, int ry0_2, int ry1_2, int rx0_2, int rx1_2) {
        const int rows_2 = ry1_2 - ry0_2;
        parallel_for_rows(rows_2, nt, [&](int dr0, int dr1, int) {
            for (int dr = dr0; dr < dr1; ++dr) {
                const int y = ry0_2 + dr;
                const float* __restrict gr = green + size_t(y) * W2;
                float* __restrict dst = dst_base + size_t(dr) * dst_stride_px * 3;
                if (H >= 2 && W >= 2 && (rx0_2 & 1) == 0 && rx1_2 >= rx0_2 + 4) {
                    // Exact 2x2 dyadic upsampling: red sampled at (0.5*y, 0.5*x), blue at (0.5*(y-1), 0.5*(x-1)).
                    const int yr0 = clamp_i(y >> 1, 0, H - 1);
                    const int yr1 = clamp_i((y >> 1) + (y & 1), 0, H - 1);
                    const int yb0 = clamp_i((y - 1) >> 1, 0, H - 1);
                    const int yb1 = clamp_i(((y - 1) >> 1) + ((y - 1) & 1), 0, H - 1);
                    const float* __restrict rr0 = red + size_t(yr0) * W;
                    const float* __restrict rr1 = red + size_t(yr1) * W;
                    const float* __restrict br0 = blue + size_t(yb0) * W;
                    const float* __restrict br1 = blue + size_t(yb1) * W;
                    int x = rx0_2;
                    // Leftmost pair (x == 0 has x-1 = -1 clamped to 0 for blue)
                    if (x == 0) {
                        for (int s = 0; s < 2 && x < rx1_2; ++s, ++x) {
                            const float gv = gr[x];
                            const float rv = (s == 0)
                                ? 0.5f * (rr0[0] + rr1[0])
                                : 0.25f * ((rr0[0] + rr0[1]) + (rr1[0] + rr1[1]));
                            const float bv = 0.5f * (br0[0] + br1[0]);
                            const int dx = x - rx0_2;
                            dst[dx * 3 + 0] = std::max(0.0f, (gv + rv) * inv_wbr);
                            dst[dx * 3 + 1] = std::max(0.0f, gv);
                            dst[dx * 3 + 2] = std::max(0.0f, (gv + bv) * inv_wbb);
                        }
                    }
                    const int x_pair_end = std::min(rx1_2 - 1, (W - 1) * 2);
                    for (; x < x_pair_end; x += 2) {
                        const int hx = x >> 1;
                        const float r_e = 0.5f * (rr0[hx] + rr1[hx]);
                        const float r_n = 0.5f * (rr0[hx + 1] + rr1[hx + 1]);
                        const float r_o = 0.5f * (r_e + r_n);
                        const float b_p = 0.5f * (br0[hx - 1] + br1[hx - 1]);
                        const float b_o = 0.5f * (br0[hx] + br1[hx]);
                        const float b_e = 0.5f * (b_p + b_o);

                        const float g0 = gr[x], g1 = gr[x + 1];
                        float* d = dst + (x - rx0_2) * 3;
                        d[0] = std::max(0.0f, (g0 + r_e) * inv_wbr);
                        d[1] = std::max(0.0f, g0);
                        d[2] = std::max(0.0f, (g0 + b_e) * inv_wbb);
                        d[3] = std::max(0.0f, (g1 + r_o) * inv_wbr);
                        d[4] = std::max(0.0f, g1);
                        d[5] = std::max(0.0f, (g1 + b_o) * inv_wbb);
                    }
                    for (; x < rx1_2; ++x) {
                        const float gv = gr[x];
                        const float rv = bilerp_clamped(red, H, W, 0.5f * y, 0.5f * x);
                        const float bv = bilerp_clamped(blue, H, W, 0.5f * (y - 1), 0.5f * (x - 1));
                        const int dx = x - rx0_2;
                        dst[dx * 3 + 0] = std::max(0.0f, (gv + rv) * inv_wbr);
                        dst[dx * 3 + 1] = std::max(0.0f, gv);
                        dst[dx * 3 + 2] = std::max(0.0f, (gv + bv) * inv_wbb);
                    }
                    continue;
                }
                for (int x = rx0_2; x < rx1_2; ++x) {
                    const float gv = gr[x];
                    const float rv = bilerp_clamped(red, H, W, 0.5f * y, 0.5f * x);
                    const float bv = bilerp_clamped(blue, H, W, 0.5f * (y - 1), 0.5f * (x - 1));
                    const int dx = x - rx0_2;
                    dst[dx * 3 + 0] = std::max(0.0f, (gv + rv) * inv_wbr);
                    dst[dx * 3 + 1] = std::max(0.0f, gv);
                    dst[dx * 3 + 2] = std::max(0.0f, (gv + bv) * inv_wbb);
                }
            }
        });
    };

    j.out_resid_noise_2x = 0.35f * float(std::sqrt(sig2 + gain * mean));
    const bool direct_out = (j.direct_stitch_rgb2x != nullptr);
    const int c_rows2 = (cy1 - j.core_y0) * 2;
    const int c_cols2 = (cx1 - j.core_x0) * 2;

    if (j.psf_iters <= 0) {
        if (direct_out) {
            float* dst = j.direct_stitch_rgb2x + (size_t(j.direct_y2) * j.direct_w2_stride + j.direct_x2) * 3;
            assemble_region(dst, j.direct_w2_stride, j.core_y0 * 2, cy1 * 2, j.core_x0 * 2, cx1 * 2);
        } else {
            assemble_region(j.rgb_2x_out, W2, 0, H2, 0, W2);
        }
        cost_mark(4);
        cost_mark(5);
        return true;
    }

    if (!direct_out) {
        assemble_region(j.rgb_2x_out, W2, 0, H2, 0, W2);
    }
    cost_mark(4);

    sc.rl_gain.resize(size_t(Hh) * Wh);
    sc.rl_thr.resize(size_t(Hh) * Wh);
    float* rl_gain = sc.rl_gain.data();
    float* rl_thr = sc.rl_thr.data();
    parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
        for (size_t i = size_t(r0) * Wh; i < size_t(r1) * Wh; ++i) {
            const uint32_t pk = j.rl_mod_f16[i];
            rl_gain[i] = unpack_half(uint16_t(pk));
            rl_thr[i] = unpack_half(uint16_t(pk >> 16));
        }
    });

    if (j.core_y1 > 0 && j.core_x1 > 0) {
        const int halo = j.psf_iters * heraw_gpu::make_olpf_psf_pc(1, 1, 0, j.psf_sigma, j.olpf_mode).radius + 8;
        const int y0 = std::max(0, (j.core_y0 - halo) / 2 * 2), x0 = std::max(0, (j.core_x0 - halo) / 2 * 2);
        const int y1 = std::min(H, (j.core_y1 + halo + 1) / 2 * 2), x1 = std::min(W, (j.core_x1 + halo + 1) / 2 * 2);
        const int h = y1 - y0, w = x1 - x0;
        sc.patch.resize(size_t(h * 2) * (w * 2) * 3);
        if (direct_out) {
            assemble_region(sc.patch.data(), w * 2, y0 * 2, y1 * 2, x0 * 2, x1 * 2);
        } else {
            for (int r = 0; r < h * 2; ++r)
                std::copy_n(j.rgb_2x_out + (size_t(y0 * 2 + r) * W2 + x0 * 2) * 3,
                            size_t(w * 2) * 3, sc.patch.data() + size_t(r) * (w * 2) * 3);
        }
        sc.gain_p.resize(size_t(h / 2) * (w / 2));
        sc.thr_p.resize(size_t(h / 2) * (w / 2));
        for (int r = 0; r < h / 2; ++r) {
            std::copy_n(rl_gain + size_t(y0 / 2 + r) * Wh + x0 / 2, size_t(w / 2), sc.gain_p.data() + size_t(r) * (w / 2));
            std::copy_n(rl_thr  + size_t(y0 / 2 + r) * Wh + x0 / 2, size_t(w / 2), sc.thr_p.data()  + size_t(r) * (w / 2));
        }
        snr_gated_rl_deconv(sc.patch.data(), h * 2, w * 2, j.psf_iters, j.psf_sigma, 0.18f, j.out_resid_noise_2x, nt,
            sc.rl_ws, sc.gain_p.data(), sc.thr_p.data(), h / 2, w / 2, j.is_astro, j.olpf_mode);
        if (direct_out) {
            parallel_for_rows(c_rows2, nt, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    const float* src_p = sc.patch.data() + (size_t(j.core_y0 * 2 - y0 * 2 + r) * (w * 2) + (j.core_x0 * 2 - x0 * 2)) * 3;
                    float* dst_p = j.direct_stitch_rgb2x + (size_t(j.direct_y2 + r) * j.direct_w2_stride + j.direct_x2) * 3;
                    std::copy_n(src_p, size_t(c_cols2) * 3, dst_p);
                }
            });
        } else {
            for (int y = j.core_y0 * 2; y < j.core_y1 * 2; ++y)
                std::copy_n(sc.patch.data() + (size_t(y - y0 * 2) * (w * 2) + (j.core_x0 - x0) * 2) * 3,
                    size_t(j.core_x1 - j.core_x0) * 6, j.rgb_2x_out + (size_t(y) * W2 + j.core_x0 * 2) * 3);
        }
    } else {
        // Untiled full-frame CPU path: stream RL in worker-local 2D luminance tiles!
        sc.green.release();
        sc.red.release();
        sc.blue.release();
        sc.guide.release();
        sc.mr.release();
        sc.mb.release();
        sc.tr.release();
        sc.tb.release();
        snr_gated_rl_bands(j.rgb_2x_out, H2, W2, j.psf_iters, j.psf_sigma, 0.18f, j.out_resid_noise_2x, nt,
            sc.rl_ws, rl_gain, rl_thr, Hh, Wh, j.is_astro, j.olpf_mode);
    }
    cost_mark(5);
    return true;
}

inline bool run_stage45_cpu_roi(heraw_gpu::Stage45GpuJob& j) {
    CpuStage45Scratch sc;
    return run_stage45_cpu_roi_ws(j, sc);
}

namespace detail_v3 {

struct alignas(64) Twiddle64 {
    float cos_f[64]{};
    float sin_f[64]{};
    uint8_t bitrev[64]{};
    float sin_win[64]{};
    Twiddle64() {
        const double two_pi = 2.0 * std::numbers::pi_v<double>;
        for (int k = 0; k < 64; ++k) {
            cos_f[k] = float(std::cos(two_pi * double(k) / 64.0));
            sin_f[k] = float(std::sin(two_pi * double(k) / 64.0));
            uint8_t rev = 0;
            for (int b = 0; b < 6; ++b) rev = uint8_t((rev << 1) | ((k >> b) & 1));
            bitrev[k] = rev;
            sin_win[k] = float(std::sin(std::numbers::pi_v<double> * (double(k) + 0.5) / 64.0));
        }
    }
};

inline const Twiddle64& twiddle64() {
    static const Twiddle64 tbl;
    return tbl;
}

inline void fft64_complex(float* __restrict re, float* __restrict im, bool inverse) {
    const auto& tw = twiddle64();
    for (int i = 0; i < 64; ++i) {
        const int j = int(tw.bitrev[i]);
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const float dir = inverse ? 1.0f : -1.0f;
    for (int s = 1; s <= 6; ++s) {
        const int m = 1 << s;
        const int mh = m >> 1;
        const int step = 64 >> s;
        for (int k = 0; k < 64; k += m) {
            for (int j = 0; j < mh; ++j) {
                const int widx = j * step;
                const float wr = tw.cos_f[widx];
                const float wi = dir * tw.sin_f[widx];
                const int i0 = k + j;
                const int i1 = i0 + mh;
                const float tr = wr * re[i1] - wi * im[i1];
                const float ti = wr * im[i1] + wi * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
    }
}

struct V3OctaveMap64 {
    uint8_t oct[4096]{};
    int counts[4] = {};
    float psi_1x[4096]{};
    float psi_2x[4096]{};
    V3OctaveMap64() {
        double raw1[4096]{}, raw2[4096]{};
        double s1 = 0.0, s2 = 0.0;
        const double k_w = 2.0 * std::numbers::pi_v<double> / 64.0;
        for (int ky = 0; ky < 64; ++ky) {
            const int sy = (ky <= 32) ? ky : (ky - 64);
            for (int kx = 0; kx < 64; ++kx) {
                const int sx = (kx <= 32) ? kx : (kx - 64);
                const int r2 = sy * sy + sx * sx;
                const size_t idx = size_t(ky) * 64 + kx;
                if (r2 == 0) continue;
                uint8_t o = 3;
                if (r2 <= 16) o = 0;
                else if (r2 <= 64) o = 1;
                else if (r2 <= 256) o = 2;
                else o = 3;
                oct[idx] = o;
                ++counts[o];
                const double w2 = k_w * k_w * double(r2);
                raw1[idx] = 0.85 * std::exp(-0.50 * 0.50 * w2) + 0.15;
                raw2[idx] = 0.985 * std::exp(-0.90 * 0.90 * w2) + 0.015;
                s1 += raw1[idx];
                s2 += raw2[idx];
            }
        }
        const double inv1 = 4095.0 / std::max(1e-12, s1);
        const double inv2 = 4095.0 / std::max(1e-12, s2);
        psi_1x[0] = 1.0f;
        psi_2x[0] = 1.0f;
        for (int k = 1; k < 4096; ++k) {
            psi_1x[k] = float(raw1[k] * inv1);
            psi_2x[k] = float(raw2[k] * inv2);
        }
    }
};

inline const V3OctaveMap64& v3_octave_map64() {
    static const V3OctaveMap64 m;
    return m;
}

inline int reflect_coord(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i < 0) i = -i;
    while (i >= n) {
        i = (i >= 2 * n - 1) ? (i % std::max(1, 2 * n - 2)) : (2 * n - 2 - i);
        if (i < 0) i = -i;
    }
    return clamp_i(i, 0, n - 1);
}

inline std::vector<float> v3_downsample2(const float* src, int h, int w, int nt) {
    const int hd = std::max(1, (h + 1) / 2);
    const int wd = std::max(1, (w + 1) / 2);
    std::vector<float> tmp(size_t(h) * wd);
    constexpr float kw[5] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
    parallel_for_rows(h, nt, [&](int y0, int y1, int) {
        for (int y = y0; y < y1; ++y) {
            const float* srow = src + size_t(y) * w;
            float* drow = tmp.data() + size_t(y) * wd;
            for (int xd = 0; xd < wd; ++xd) {
                const int xc = std::min(w - 1, 2 * xd);
                float acc = 0.0f;
                for (int k = -2; k <= 2; ++k) {
                    acc += kw[k + 2] * srow[reflect_coord(xc + k, w)];
                }
                drow[xd] = acc;
            }
        }
    });
    std::vector<float> dst(size_t(hd) * wd);
    parallel_for_rows(hd, nt, [&](int yd0, int yd1, int) {
        for (int yd = yd0; yd < yd1; ++yd) {
            const int yc = std::min(h - 1, 2 * yd);
            const float* r0 = tmp.data() + size_t(reflect_coord(yc - 2, h)) * wd;
            const float* r1 = tmp.data() + size_t(reflect_coord(yc - 1, h)) * wd;
            const float* r2 = tmp.data() + size_t(yc) * wd;
            const float* r3 = tmp.data() + size_t(reflect_coord(yc + 1, h)) * wd;
            const float* r4 = tmp.data() + size_t(reflect_coord(yc + 2, h)) * wd;
            float* drow = dst.data() + size_t(yd) * wd;
            for (int xd = 0; xd < wd; ++xd) {
                drow[xd] = kw[0] * r0[xd] + kw[1] * r1[xd] + kw[2] * r2[xd] + kw[3] * r3[xd] + kw[4] * r4[xd];
            }
        }
    });
    return dst;
}

inline void v3_upsample2_bilerp(const float* src, int hs, int ws, float* dst, int hd, int wd, int nt) {
    parallel_for_rows(hd, nt, [&](int y0, int y1, int) {
        for (int y = y0; y < y1; ++y) {
            const float ys = clamp_f(0.5f * float(y), 0.0f, float(std::max(0, hs - 1)));
            const int r0 = clamp_i(int(ys), 0, std::max(0, hs - 1));
            const int r1 = std::min(hs - 1, r0 + 1);
            const float fy = ys - float(r0);
            const float* sr0 = src + size_t(r0) * ws;
            const float* sr1 = src + size_t(r1) * ws;
            float* drow = dst + size_t(y) * wd;
            for (int x = 0; x < wd; ++x) {
                const float xs = clamp_f(0.5f * float(x), 0.0f, float(std::max(0, ws - 1)));
                const int c0 = clamp_i(int(xs), 0, std::max(0, ws - 1));
                const int c1 = std::min(ws - 1, c0 + 1);
                const float fx = xs - float(c0);
                const float v0 = (1.0f - fx) * sr0[c0] + fx * sr0[c1];
                const float v1 = (1.0f - fx) * sr1[c0] + fx * sr1[c1];
                drow[x] = (1.0f - fy) * v0 + fy * v1;
            }
        }
    });
}

} // namespace detail_v3

inline bool run_stage45_unified_v3(heraw_gpu::Stage45GpuJob& j, int out_scale, RlWorkspace* out_rl_ws = nullptr) {
    if (out_scale != 1 && out_scale != 2) {
        j.out_err = "unified v3 requires scale 1 or 2";
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    auto cost_start = start;
    j.out_wall_seconds.fill(0);
    j.out_device_seconds.fill(0);
    j.out_has_device_timing = false;
    j.out_plan_seconds = j.out_crop_seconds = j.out_stitch_seconds = 0.0;
    auto cost_mark = [&](size_t phase) {
        const auto now = std::chrono::steady_clock::now();
        j.out_wall_seconds[phase] += std::chrono::duration<double>(now - cost_start).count();
        cost_start = now;
    };

    const int H = j.H1, W = j.W1, Hh = H / 2, Wh = W / 2;
    const int H_out = H * out_scale, W_out = W * out_scale;
    if (H < 2 || W < 2 || j.N <= 0 || !j.frames_lin || int(j.frames_lin->size()) < j.N ||
        !j.rgb_2x_out || !j.flows_fy || !j.flows_fx || !j.mw_half ||
        !j.inv_cov || !j.g_guide || !j.c_anc_1x || !j.g0_ha_1x) {
        j.out_err = "invalid unified v3 Stage45 inputs";
        return false;
    }
    const size_t pixels_1x = size_t(H) * size_t(W);
    if (j.tile_size_1x > 0 && j.max_tile_pixels > 0 &&
        size_t(std::min(H, j.tile_size_1x)) * size_t(std::min(W, j.tile_size_1x)) > j.max_tile_pixels) {
        j.out_err = "unified v3 tile pixel budget exceeded";
        return false;
    }
    const auto& frames = *j.frames_lin;
    const auto& fy = *j.flows_fy;
    const auto& fx = *j.flows_fx;
    const auto& motion = *j.mw_half;
    for (int n = 0; n < j.N; ++n) {
        if (frames[n].size() < pixels_1x) { j.out_err = "frame size mismatch"; return false; }
        if (!fy.empty() && n < int(fy.size()) && !fy[n].empty()) {
            for (float v : fy[n]) {
                if (!std::isfinite(v)) { j.out_err = "non-finite flow y"; return false; }
            }
        }
        if (!fx.empty() && n < int(fx.size()) && !fx[n].empty()) {
            for (float v : fx[n]) {
                if (!std::isfinite(v)) { j.out_err = "non-finite flow x"; return false; }
            }
        }
    }

    const bool tiled_call = (j.full_H1 > 0 && j.full_W1 > 0);
    if (!tiled_call) {
        j.full_H1 = H; j.full_W1 = W; j.origin_y = 0; j.origin_x = 0;
    }
    const bool has_core_box = (j.core_y1 > j.core_y0 && j.core_x1 > j.core_x0);
    const int cy0_1x = has_core_box ? j.core_y0 : 0;
    const int cy1_1x = has_core_box ? j.core_y1 : H;
    const int cx0_1x = has_core_box ? j.core_x0 : 0;
    const int cx1_1x = has_core_box ? j.core_x1 : W;
    const int fcy0 = cy0_1x * out_scale, fcy1 = cy1_1x * out_scale;
    const int fcx0 = cx0_1x * out_scale, fcx1 = cx1_1x * out_scale;
    float* fc_dst = j.direct_stitch_fcomp ? j.direct_stitch_fcomp : j.fisher_comp_out;
    const int fy_g0 = j.direct_stitch_fcomp ? (j.direct_y2 - fcy0) : 0;
    const int fx_g0 = j.direct_stitch_fcomp ? (j.direct_x2 - fcx0) : 0;
    const size_t fc_W_out = j.direct_stitch_fcomp ? size_t(j.direct_w2_stride) : size_t(W_out);
    if (!tiled_call) {
        j.core_y0 = 0; j.core_y1 = 0; j.core_x0 = 0; j.core_x1 = 0;
    }
    j.out_tile_count = 1;
    j.out_peak_tile_pixels = pixels_1x;

    const int nt = std::max(1, j.n_threads);
    const int s4_xtile = heraw_cache::host_cache_profile().stage4_x_tile();
    const bool h_ge2 = (Hh >= 2 && Wh >= 2);

    bool is_bayer = !j.is_xtrans;
    if (is_bayer) {
        for (int r = 0; r < 6 && is_bayer; ++r)
            for (int c = 0; c < 6; ++c)
                if (j.cfa6x6[r][c] != j.cfa6x6[r & 1][c & 1]) { is_bayer = false; break; }
    }
    const uint8_t cfa2x2[2][2] = {{j.cfa6x6[0][0], j.cfa6x6[0][1]}, {j.cfa6x6[1][0], j.cfa6x6[1][1]}};

    std::vector<float> fw_arr(j.N), rv_arr(j.N), sh_arr(j.N), sat_arr(j.N), sat_lo_arr(j.N), sat_ispan_arr(j.N);
    std::vector<uint8_t> rob_arr(j.N), unit_mw_arr(j.N, 1), has_flow_arr(j.N, 0);
    std::vector<std::array<float, 4>> ois_arr(j.N, {0.0f, 0.0f, 0.0f, 0.0f});
    const float sig0_ref = float(j.pg_sig0_sq);
    const float gain_ref = float(j.pg_gain);
    const bool is_aeb = (j.frame_gains != nullptr || j.frame_read_vars != nullptr || j.frame_shot_coeffs != nullptr);
    bool any_rob = false;
    for (int n = 0; n < j.N; ++n) {
        fw_arr[n] = heraw_gpu::gpu_frame_weight(j, n);
        rob_arr[n] = heraw_gpu::gpu_use_robust(j, n) ? 1 : 0;
        if (rob_arr[n]) any_rob = true;
        rv_arr[n] = j.frame_read_vars ? j.frame_read_vars[n] : sig0_ref;
        sh_arr[n] = j.frame_shot_coeffs ? j.frame_shot_coeffs[n] : gain_ref;
        sat_arr[n] = j.frame_sat_levels ? j.frame_sat_levels[n] : 1.0e6f;
        sat_lo_arr[n] = is_aeb ? (0.82f * sat_arr[n]) : (0.9998f * sat_arr[n]);
        const float sat_hi_n = is_aeb ? (0.99f * sat_arr[n]) : (1.0005f * sat_arr[n]);
        sat_ispan_arr[n] = 1.0f / std::max(1e-6f, sat_hi_n - sat_lo_arr[n]);
        if (j.frame_ois_shifts && j.frame_ois_shifts->size() >= size_t(n + 1) * 4) {
            for (int k = 0; k < 4; ++k) ois_arr[n][k] = (*j.frame_ois_shifts)[size_t(n) * 4 + k];
        }
        if (!j.is_virtual_nd && n < int(motion.size()) && !motion[n].empty()) {
            unit_mw_arr[n] = 0;
        }
        if (n < int(fy.size()) && n < int(fx.size()) && !fy[n].empty() && !fx[n].empty()) {
            has_flow_arr[n] = 1;
        }
    }
    bool ff_zero=true;
    for(int n=0;n<j.N;n++){
        if(has_flow_arr[n]){
            bool zero=true;const auto count=std::min(fy[n].size(),fx[n].size());
            for(size_t i=0;i<count;i++) if(std::bit_cast<uint32_t>(fy[n][i])||std::bit_cast<uint32_t>(fx[n][i])) {zero=false;break;}
            if(zero && fy[n].size()==fx[n].size())has_flow_arr[n]=0;else ff_zero=false;
        }
        if(!unit_mw_arr[n] && std::all_of(motion[n].begin(),motion[n].end(),[](float v){return v==1.f;}))
            unit_mw_arr[n]=1;
    }
#ifdef FF_SUBPROFILE
    std::fprintf(stderr,"[flowfact] zero=%d nonzero=%d/%d mw1=%d\n",int(ff_zero),
        int(std::count(has_flow_arr.begin(),has_flow_arr.end(),1)),j.N,int(std::count(unit_mw_arr.begin(),unit_mw_arr.end(),1)));
#endif
    const float sat0 = sat_arr[0];
    const int g_col_par[2] = {cfa2x2[0][0] == 1 ? 0 : 1, cfa2x2[1][0] == 1 ? 0 : 1};
    int rb_ry[2] = {-1, -1}, rb_rx[2] = {-1, -1};
    if (is_bayer) {
        for (int b = 0; b < 2; ++b) {
            const uint8_t tch = b ? 2 : 0;
            int cnt = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    if (cfa2x2[dy][dx] == tch) { rb_ry[b] = dy; rb_rx[b] = dx; ++cnt; }
                }
            }
            if (cnt != 1) rb_ry[b] = -1;
        }
    }

    // Precompute GLRT-shrunk covariance over Hh x Wh: iso + snr2/(1+snr2) * (aniso - iso).
    std::vector<float> cov_glrt(size_t(std::max(1, Hh)) * std::max(1, Wh) * 3, 0.0f);
    if (Hh >= 1 && Wh >= 1) {
        parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                const float* gm = j.g_guide + size_t(clamp_i(r - 1, 0, Hh - 1)) * Wh;
                const float* g0 = j.g_guide + size_t(r) * Wh;
                const float* gp = j.g_guide + size_t(clamp_i(r + 1, 0, Hh - 1)) * Wh;
                const float* cin = j.inv_cov + size_t(r) * Wh * 3;
                float* cout = cov_glrt.data() + size_t(r) * Wh * 3;
                for (int c = 0; c < Wh; ++c) {
                    const float gx = g0[clamp_i(c + 1, 0, Wh - 1)] - g0[clamp_i(c - 1, 0, Wh - 1)];
                    const float gy = gp[c] - gm[c];
                    const float grad_sq = 0.25f * (gx * gx + gy * gy);
                    const float anchor_g = std::max(0.0f, g0[c]);
                    const float v_1px = sig0_ref + gain_ref * anchor_g;
                    const float v_loc = std::max(1e-16f, 2.0f * v_1px);
                    float g_mn = 1e30f, g_mx = -1e30f;
                    int g_cnt = 0;
                    const int y0_a = std::max(0, 2 * r - 1), y1_a = std::min(H - 1, 2 * r + 2);
                    const int x0_a = std::max(0, 2 * c - 1), x1_a = std::min(W - 1, 2 * c + 2);
                    for (int yy = y0_a; yy <= y1_a; ++yy) {
                        const uint8_t* rcfa = j.cfa6x6[yy % 6];
                        const float* arow = j.c_anc_1x + size_t(yy) * W;
                        for (int xx = x0_a; xx <= x1_a; ++xx) {
                            if (rcfa[xx % 6] == 1) {
                                const float gv = arow[xx];
                                g_mn = std::min(g_mn, gv);
                                g_mx = std::max(g_mx, gv);
                                ++g_cnt;
                            }
                        }
                    }
                    const float span_g = (g_cnt >= 2) ? (g_mx - g_mn) : 0.0f;
                    const float hf_sq = 0.25f * std::max(0.0f, span_g * span_g - 14.0f * v_1px);
                    const float snr2 = std::max(grad_sq, hf_sq) / v_loc;
                    const float gamma = snr2 / (1.0f + snr2);
                    float axx_r = cin[c * 3 + 0];
                    float axy_r = cin[c * 3 + 1];
                    float ayy_r = cin[c * 3 + 2];
                    if (j.tile_spec_map) {
                        heraw_gpu::eval_tile_modulated_icov(j, r, c, axx_r, axy_r, ayy_r);
                    }
                    const float iso = 0.5f * (axx_r + ayy_r);
                    cout[c * 3 + 0] = iso + gamma * (axx_r - iso);
                    cout[c * 3 + 1] = gamma * axy_r;
                    cout[c * 3 + 2] = iso + gamma * (ayy_r - iso);
                }
            }
        });
    }

    struct HalfAxis { int i0; float f0, f1; };
    std::vector<HalfAxis> hy_axis(H_out), hx_axis(W_out);
    const float inv_scale = 1.0f / float(out_scale);
    if (h_ge2) {
        for (int Y = 0; Y < H_out; ++Y) {
            const float y1 = float(Y) * inv_scale;
            const float yc = clamp_f(0.5f * y1 - 0.25f, 0.0f, float(Hh - 1));
            const int y0 = clamp_i(int(yc), 0, Hh - 2);
            const float fv = clamp_f(yc - float(y0), 0.0f, 1.0f);
            hy_axis[Y] = {y0, 1.0f - fv, fv};
        }
        for (int X = 0; X < W_out; ++X) {
            const float x1 = float(X) * inv_scale;
            const float xc = clamp_f(0.5f * x1 - 0.25f, 0.0f, float(Wh - 1));
            const int x0 = clamp_i(int(xc), 0, Wh - 2);
            const float fv = clamp_f(xc - float(x0), 0.0f, 1.0f);
            hx_axis[X] = {x0, 1.0f - fv, fv};
        }
    }

    const int xtile_out = s4_xtile * out_scale;
    const float scale_g = (out_scale == 2) ? 1.0f : 0.72f;
    const float scale_c = 0.55f;
    const int eta_shift = (out_scale == 2) ? 3 : 2;
    const int eta_stride = 1 << eta_shift;
    const int eta_h = (H + 3) / 4;
    const int eta_w = (W + 3) / 4;
    const float max_ha_blend = (out_scale == 1) ? 0.85f : 1.0f;
    const size_t wh_stride = size_t(std::max(1, Wh));
    std::vector<float> gamma_quad_half;
    if(out_scale==2) heraw_gpu::v3_host::compute_gamma_quad_half(j, gamma_quad_half);
    cost_mark(0);

    CpuStage45Scratch sc;
    sc.green.resize(size_t(H_out) * W_out);
    float* green = sc.green.data();
    std::vector<float> local_eta_q(size_t(eta_h) * eta_w, -1.0f);
    std::vector<double> eta_row_sum(size_t(H_out), 0.0);
    std::vector<int64_t> eta_row_cnt(size_t(H_out), 0);

    auto sat_taper_slow = [](float v, float lo, float inv_span) -> float {
        const float t = (v - lo) * inv_span;
        if (t >= 1.0f) return 1e-4f;
        return std::max(1e-4f, 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * t)));
    };

    auto eval_ha_cell_context = [&](int Y1, int X1, float& out_ha_c, float& out_c_loc, float& out_rho_hv, float out_keys[4]) {
        auto ha_at = [&](int r, int c) -> float {
            return j.g0_ha_1x[size_t(clamp_i(r, 0, H - 1)) * size_t(W) + size_t(clamp_i(c, 0, W - 1))];
        };
        const float g00 = ha_at(Y1, X1);
        out_ha_c = g00;
        float mn3 = g00, mx3 = g00;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const float v = ha_at(Y1 + dy, X1 + dx);
                mn3 = std::min(mn3, v);
                mx3 = std::max(mx3, v);
            }
        }
        out_c_loc = mx3 - mn3;
        const float g00_pos = std::max(0.0f, g00);
        const float min_tv = std::max(0.04f * g00_pos, 8.0f * std::sqrt(std::max(1e-12f, sig0_ref + gain_ref * g00_pos)));
        auto mono5 = [&](float u0, float u1, float u2, float u3, float u4) -> float {
            const float tv = std::fabs(u1 - u0) + std::fabs(u2 - u1) + std::fabs(u3 - u2) + std::fabs(u4 - u3);
            if (tv <= min_tv) return 0.0f;
            return clamp_f((tv - std::fabs(u4 - u0)) / tv, 0.0f, 1.0f);
        };
        const float gm2x = ha_at(Y1, X1 - 2), gm1x = ha_at(Y1, X1 - 1), gp1x = ha_at(Y1, X1 + 1), gp2x = ha_at(Y1, X1 + 2);
        const float gm2y = ha_at(Y1 - 2, X1), gm1y = ha_at(Y1 - 1, X1), gp1y = ha_at(Y1 + 1, X1), gp2y = ha_at(Y1 + 2, X1);
        out_rho_hv = std::max(mono5(gm2x, gm1x, g00, gp1x, gp2x), mono5(gm2y, gm1y, g00, gp1y, gp2y));
        out_keys[0] = g00;
        if (out_scale == 2) {
            const float g01 = gp1x, g10 = gp1y, g11 = ha_at(Y1 + 1, X1 + 1);
            out_keys[1] = clamp_f((-gm1x + 9.0f * g00 + 9.0f * g01 - gp2x) * 0.0625f, std::min(g00, g01), std::max(g00, g01));
            out_keys[2] = clamp_f((-gm1y + 9.0f * g00 + 9.0f * g10 - gp2y) * 0.0625f, std::min(g00, g10), std::max(g00, g10));
            float row_vals[4];
            for (int kr = -1; kr <= 2; ++kr) {
                row_vals[kr + 1] = (-ha_at(Y1 + kr, X1 - 1) + 9.0f * ha_at(Y1 + kr, X1) +
                                     9.0f * ha_at(Y1 + kr, X1 + 1) - ha_at(Y1 + kr, X1 + 2)) * 0.0625f;
            }
            const float mn2 = std::min(std::min(g00, g01), std::min(g10, g11));
            const float mx2 = std::max(std::max(g00, g01), std::max(g10, g11));
            out_keys[3] = clamp_f((-row_vals[0] + 9.0f * row_vals[1] + 9.0f * row_vals[2] - row_vals[3]) * 0.0625f, mn2, mx2);
        } else {
            out_keys[1] = out_keys[2] = out_keys[3] = g00;
        }
    };

    auto finalize_green_site = [&](float S0, float S0_cov, float Sx, float Sy, float Sxx, float Sxy, float Syy,
                                   float T0, float Tx, float Ty, float Sw2, float vmin, float vmax,
                                   bool use_curv, float nx_c, float ny_c, float anis,
                                   float Sqx, float Sqy, float Sqq, float Tq,
                                   float ha_base, float a_ha_blend, float y1_f, float x1_f,
                                   float& out_phi_fisher, float& out_eta_px, float area_norm = 1.0f) -> float {
        if (S0 > 1e-8f) {
            const float inv_area = 1.0f / std::max(1.0f, area_norm);
            const float inv_s0 = 1.0f / S0;
            const float g_nw = T0 * inv_s0;
            const float eta_nw = clamp_f(Sw2 * inv_s0 * inv_s0, 1e-4f, 1.0f);
            const float mx = Sx * inv_s0, my = Sy * inv_s0;
            const float F00 = std::max(0.0f, Sxx - Sx * mx);
            const float F01 = Sxy - Sx * my;
            const float F11 = std::max(0.0f, Syy - Sy * my);
            const float tr_f = (F00 + F11) * inv_s0;
            const float df_f = (F00 - F11) * inv_s0;
            const float s01 = (2.0f * F01) * inv_s0;
            const float disc = std::sqrt(std::max(0.0f, df_f * df_f + s01 * s01));
            const float lam_min = std::max(0.0f, 0.5f * (tr_f - disc));
            const float anis_scale = 1.0f - 0.55f * (use_curv ? anis : 0.0f);
            out_phi_fisher = clamp_f((lam_min * area_norm) / (0.16f * anis_scale), 0.0f, 1.0f) *
                             clamp_f((std::max(S0, S0_cov) * area_norm) / (3.0f * anis_scale), 0.0f, 1.0f);

            const float reg = (use_curv ? 0.008f : 0.02f) * S0 * inv_area;
            const float F00_r = F00 + reg, F11_r = F11 + reg;
            const float det_r = std::max(1e-12f, F00_r * F11_r - F01 * F01);
            const float rx_t = Tx - mx * T0, ry_t = Ty - my * T0;
            const float bx = (F11_r * rx_t - F01 * ry_t) / det_r;
            const float by = (F00_r * ry_t - F01 * rx_t) / det_r;
            const float q_lev = std::max(0.0f,
                S0 * (F11_r * mx * mx - 2.0f * F01 * mx * my + F00_r * my * my) / det_r);
            const float lev_cap = (q_lev > 0.5f) ? std::sqrt(0.5f / q_lev) : 1.0f;
            const float alpha_ll = out_phi_fisher * lev_cap;
            float delta_g = -alpha_ll * (bx * mx + by * my);
            float extra_var = alpha_ll * alpha_ll * q_lev;

            if (use_curv && S0 * area_norm > 0.85f) {
                const float inv_area2 = inv_area * inv_area;
                const float Sq = 0.5f * (nx_c * nx_c * Sxx + 2.0f * nx_c * ny_c * Sxy + ny_c * ny_c * Syy);
                const float mu_q = Sq * inv_s0;
                const float cqx = Sqx - mu_q * Sx, cqy = Sqy - mu_q * Sy;
                const float cqq = std::max(0.0f, Sqq - mu_q * Sq);
                const float rq = Tq - mu_q * T0;
                const float gx_q = (F11_r * cqx - F01 * cqy) / det_r;
                const float gy_q = (F00_r * cqy - F01 * cqx) / det_r;
                const float Dq = std::max(0.0f, cqq - (gx_q * cqx + gy_q * cqy));
                const float Dq_r = Dq + 0.003f * S0 * inv_area2;
                const float rq_orth = rq - (bx * cqx + by * cqy);
                const float bq = rq_orth / Dq_r;
                const float q0_orth = -mu_q + gx_q * mx + gy_q * my;
                const float q_lev_q = std::max(0.0f, S0 * q0_orth * q0_orth / Dq_r);
                const float lev_cap_q = (q_lev_q > 0.35f) ? std::sqrt(0.35f / q_lev_q) : 1.0f;
                const float gate_q = clamp_f((anis - 0.25f) * 2.0f, 0.0f, 1.0f) *
                                     clamp_f(Dq / (0.004f * S0 * inv_area2), 0.0f, 1.0f);
                const float alpha_q = alpha_ll * gate_q * lev_cap_q;
                delta_g += alpha_q * bq * q0_orth;
                extra_var += alpha_q * alpha_q * q_lev_q;
            }
            float g_val = clamp_f(g_nw + delta_g, vmin, vmax);

            const float a_ha = (j.is_clean_plate || j.is_virtual_nd || j.disable_ha_fallback)
                ? 0.0f : clamp_f(a_ha_blend, 0.0f, max_ha_blend);
            if (a_ha > 1e-4f) {
                g_val += a_ha * (ha_base - g_val);
            }
            out_eta_px = (1.0f - a_ha) * (1.0f - a_ha) * eta_nw * (1.0f + extra_var)
                       + a_ha * a_ha * 0.55f;
            return g_val;
        }
        out_phi_fisher = 0.0f;
        out_eta_px = 1.0f;
        if (j.is_clean_plate || j.is_virtual_nd) {
            return j.g0_ha_1x[clamp_i(int(y1_f + 0.5f), 0, H - 1) * size_t(W) + clamp_i(int(x1_f + 0.5f), 0, W - 1)];
        }
        return ha_base;
    };


#if defined(__aarch64__) && defined(__clang__)
// One bit per aligned 32x16 patch. Include the entire bilinear input halo,
// including the shifted tile origin and H4's inverse coordinate requirement.
constexpr int fr_tw = 32, fr_th = 16;
const int fr_nx = (W-1)/fr_tw+1, fr_ny = (H-1)/fr_th+1;
const bool fr_bayer = is_bayer && rb_ry[0]>=0 && rb_ry[1]>=0 &&
    rb_ry[0]!=rb_ry[1] && rb_rx[0]!=rb_rx[1] &&
    cfa2x2[rb_ry[0]][rb_rx[1]]==1 && cfa2x2[rb_ry[1]][rb_rx[0]]==1;
const bool fr_front = out_scale==1 && fr_bayer && !is_aeb && h_ge2 &&
    j.origin_y>=0 && j.origin_x>=0 &&
    int64_t(j.origin_x)+W<(1<<23) && int64_t(j.origin_y)+H<(1<<23);
[[maybe_unused]] const bool fr_opt0 = j.lca_r_k1==0.f && j.lca_r_k2==0.f && j.lca_b_k1==0.f && j.lca_b_k2==0.f &&
    std::all_of(ois_arr.begin(),ois_arr.end(),[](const auto &a){return a[0]==0.f&&a[1]==0.f&&a[2]==0.f&&a[3]==0.f;});
std::vector<uint8_t> fr_grid;
if (fr_front) {
    fr_grid.resize(size_t(fr_ny)*fr_nx,1u);
    if (!ff_zero) parallel_for_rows(fr_ny, nt, [&](int lo,int hi,int) {
        for (int by=lo; by<hi; ++by) for (int bx=0; bx<fr_nx; ++bx) {
            const int top=by*fr_th, left=bx*fr_tw;
            const int sy0=hy_axis[top].i0, sx0=hx_axis[left].i0;
            const int sy1=hy_axis[std::min(top+fr_th,H)-1].i0+1, sx1=hx_axis[std::min(left+fr_tw,W)-1].i0+1;
            // H4's inverse green lookup uses coord*2^-26 as its conservative
            // radius. Bound the unscaled half-grid values by another factor
            // four: bilerp is convex (three FP32 rounding points) and dy/dx
            // multiplies by two. This also covers the forward rounding test.
            const float ey=std::ldexp(float(std::max(0,j.origin_y+top-2)),-28);
            const float ex=std::ldexp(float(std::max(0,j.origin_x+left-2)),-28);
            bool ok=true;
            for (int n=0;n<j.N && ok;++n) if (has_flow_arr[n] && fw_arr[n]>0.f) {
                for(int y=sy0;y<=sy1 && ok;++y) {
                    const float* yp=fy[n].data()+size_t(y)*Wh;
                    const float* xp=fx[n].data()+size_t(y)*Wh;
                    for(int x=sx0;x<=sx1;++x) if(!(std::abs(yp[x])<=ey && std::abs(xp[x])<=ex)){ok=false;break;}
                }
            }
            fr_grid[size_t(by)*fr_nx+bx]=uint8_t(ok);
        }
    });
}

#endif

#if defined(__aarch64__) && defined(__clang__)
using MvI=int32x4_t;using MvF=float32x4_t;
const MvI mv_lane={0,2,4,6};
auto mv_same=[&](MvI q){return vminvq_u32(vceqq_s32(q,vdupq_n_s32(q[0])))!=0;};
auto mv_clampi=[](MvI q,int n){return vminq_s32(vmaxq_s32(q,vdupq_n_s32(0)),vdupq_n_s32(n-1));};
auto mv_floor=[](MvF q,int n){return vcvtmq_s32_f32(vminq_f32(vmaxq_f32(q,vdupq_n_f32(-1.f)),vdupq_n_f32(float(n))));};
auto mv_gather=[](const float* p,MvI id){return MvF{p[id[0]],p[id[1]],p[id[2]],p[id[3]]};};
// Saturation and robust weights are computed in their own lanes. Masking
// retains the previous FP32 on rejected sites (including the sign of zero).
auto mv_valid_rc=[&](MvI r,MvI c){
    return vandq_u32(vcltq_u32(vreinterpretq_u32_s32(r),vdupq_n_u32(unsigned(H))),
                     vcltq_u32(vreinterpretq_u32_s32(c),vdupq_n_u32(unsigned(W))));};

#endif
    // 1. Unified 1x/2x GLRT + Leverage-Capped 1st-Order Local Linear Green Fusion
    if (out_scale == 2) {
        parallel_for_rows(H, nt, [&](int y1_0, int y1_1, int) {
            const int n_loc = y1_1 - y1_0;
            double loc_s_stk[128] = {};
            int64_t loc_c_stk[128] = {};
            std::vector<double> loc_s_vec;
            std::vector<int64_t> loc_c_vec;
            double* loc_s = loc_s_stk;
            int64_t* loc_c = loc_c_stk;
            if (n_loc > 128) {
                loc_s_vec.assign(size_t(n_loc), 0.0);
                loc_c_vec.assign(size_t(n_loc), 0);
                loc_s = loc_s_vec.data();
                loc_c = loc_c_vec.data();
            }
            for (int xb = 0; xb < W; xb += s4_xtile) {
                const int xe = std::min(W, xb + s4_xtile);
                for (int Y1 = y1_0; Y1 < y1_1; ++Y1) {
                    const int yi_h = clamp_i(Y1 >> 1, 0, std::max(0, Hh - 1));
                    const size_t hrow_off = size_t(yi_h) * wh_stride;
                    const HalfAxis hay[2] = {
                        h_ge2 ? hy_axis[size_t(2 * Y1)] : HalfAxis{0, 1.0f, 0.0f},
                        h_ge2 ? hy_axis[size_t(2 * Y1 + 1)] : HalfAxis{0, 1.0f, 0.0f}
                    };
                    const bool eta_row_y = (j.N >= 1) && ((Y1 & 3) == 0);
                    float* g_row0 = green + size_t(2 * Y1) * W_out;
                    float* g_row1 = g_row0 + W_out;
                    const float yp0 = float(Y1), yp1 = float(Y1) + 0.5f;

                    for (int X1 = xb; X1 < xe; ++X1) {
                        const size_t hi = hrow_off + clamp_i(X1 >> 1, 0, std::max(0, Wh - 1));
                        const HalfAxis hax[2] = {
                            h_ge2 ? hx_axis[size_t(2 * X1)] : HalfAxis{0, 1.0f, 0.0f},
                            h_ge2 ? hx_axis[size_t(2 * X1 + 1)] : HalfAxis{0, 1.0f, 0.0f}
                        };
                        const size_t b00_p[4] = {
                            size_t(hay[0].i0) * wh_stride + hax[0].i0,
                            size_t(hay[0].i0) * wh_stride + hax[1].i0,
                            size_t(hay[1].i0) * wh_stride + hax[0].i0,
                            size_t(hay[1].i0) * wh_stride + hax[1].i0
                        };
                        auto sample_half_p = [&](const float* ptr, int p) -> float {
                            if (!h_ge2) return ptr[0];
                            const int py = p >> 1, px = p & 1;
                            const size_t idx0 = b00_p[p];
                            const size_t idx1 = idx0 + wh_stride;
                            return hay[py].f0 * (hax[px].f0 * ptr[idx0] + hax[px].f1 * ptr[idx0 + 1]) +
                                   hay[py].f1 * (hax[px].f0 * ptr[idx1] + hax[px].f1 * ptr[idx1 + 1]);
                        };

                        float ha_c = 0.0f, c_loc = 0.0f, rho_hv = 0.0f, ha_keys[4]{};
                        eval_ha_cell_context(Y1, X1, ha_c, c_loc, rho_hv, ha_keys);
                        const float anchor = j.g_guide[hi];
                        const float a_pos = std::max(0.0f, ha_c);
                        const float v_ref = sig0_ref + gain_ref * a_pos;
                        const float gq_cell = sample_half_p(gamma_quad_half.data(), 0);
                        const float snr_cell = std::max(0.0f, c_loc * c_loc - 16.0f * v_ref) / std::max(1e-10f, 64.0f * v_ref);
                        const float detail_g = snr_cell / (1.0f + snr_cell);
                        const float w_2x = j.eta_only ? 0.0f : (gq_cell * detail_g);
                        const float axx = cov_glrt[hi * 3 + 0] + w_2x * (22.0f - cov_glrt[hi * 3 + 0]);
                        const float axy = cov_glrt[hi * 3 + 1] * (1.0f - w_2x);
                        const float ayy = cov_glrt[hi * 3 + 2] + w_2x * (22.0f - cov_glrt[hi * 3 + 2]);
                        const float scale_g_loc = std::max(1.0f, 0.5f * (axx + ayy) * (1.0f / 6.57f));
                        const float tr_a = axx + ayy, df_a = axx - ayy;
                        const float disc_a = std::sqrt(std::max(0.0f, df_a * df_a + 4.0f * axy * axy));
                        const float anis = disc_a / std::max(1e-6f, tr_a);
                        const bool use_curv = (j.N >= 3) && !j.is_clean_plate && !j.is_virtual_nd && (anis > 0.25f) && (rho_hv <= 0.35f) && (w_2x < 0.45f);
                        float nx_c = 1.0f, ny_c = 0.0f;
                        if (use_curv) {
                            const float vx = (df_a >= 0.0f) ? (df_a + disc_a) : (2.0f * axy);
                            const float vy = (df_a >= 0.0f) ? (2.0f * axy) : (disc_a - df_a);
                            const float inv_vn = 1.0f / std::sqrt(std::max(1e-18f, vx * vx + vy * vy));
                            nx_c = vx * inv_vn; ny_c = vy * inv_vn;
                        }
                        const float nlt_sq = (j.q_luma_var > 0.0f)
                            ? heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, a_pos) : 0.0f;
                        const float thr_base = (!is_aeb && any_rob)
                            ? (3.5f * std::sqrt(std::max(0.0f, v_ref + j.q_luma_var * nlt_sq)) + 0.025f * a_pos) : 0.0f;
                        const float osc_slack_hi = 0.65f * c_loc + 0.35f * rho_hv * std::max(0.25f * a_pos, c_loc);
                        const float osc_slack_lo = 0.15f * c_loc;

                        const float y_base[4] = {yp0, yp0, yp1, yp1};
                        const float xp0 = float(X1), xp1 = float(X1) + 0.5f;
                        const float x_base[4] = {xp0, xp1, xp0, xp1};
                        float S0[4]{}, S0_cov[4]{}, Sx[4]{}, Sy[4]{}, Sxx[4]{}, Sxy[4]{}, Syy[4]{};
                        float Sqx[4]{}, Sqy[4]{}, Sqq[4]{}, Tq[4]{};
                        float T0[4]{}, Tx[4]{}, Ty[4]{}, Sw2[4]{};
                        float vmin[4], vmax[4];
                        for (int p = 0; p < 4; ++p) {
                            vmin[p] = std::numeric_limits<float>::infinity();
                            vmax[p] = -vmin[p];
                        }

                        for (int n = 0; n < j.N; ++n) {
                            const float fw = fw_arr[n];
                            if (fw <= 0.0f) continue;
                            float sy[4], sx[4], mw_p[4];
                            uint8_t act_mask = 0;
                            float max_mw_n = 0.0f;
                            const bool unit_m = j.is_virtual_nd || (unit_mw_arr[n] != 0);
                            const bool has_fl = has_flow_arr[n] != 0;
                            for (int p = 0; p < 4; ++p) {
                                const float mw = (unit_m ? 1.0f : sample_half_p(motion[n].data(), p)) * fw;
                                mw_p[p] = mw;
                                if (mw < 0.01f) continue;
                                max_mw_n = std::max(max_mw_n, mw);
                                const float dy = has_fl ? 2.0f * sample_half_p(fy[n].data(), p) : 0.0f;
                                const float dx = has_fl ? 2.0f * sample_half_p(fx[n].data(), p) : 0.0f;
                                const float syv = (float(Y1 + j.origin_y) + (y_base[p] - float(Y1)) + dy) - float(j.origin_y);
                                const float sxv = (float(X1 + j.origin_x) + (x_base[p] - float(X1)) + dx) - float(j.origin_x);
                                sy[p] = syv; sx[p] = sxv;
                                if (syv >= -0.5f && syv <= float(H) - 0.5f && sxv >= -0.5f && sxv <= float(W) - 0.5f) {
                                    act_mask |= uint8_t(1u << p);
                                }
                            }
                            if (act_mask == 0) continue;

                            const float* f_ptr = frames[n].data();
                            const float sat_lo_n = sat_lo_arr[n], sat_ispan_n = sat_ispan_arr[n];
                            float inv_var_rel = 1.0f, inv_wvar = 1.0f;
                            const bool use_rob = rob_arr[n] != 0;
                            float thr_n = thr_base;
                            if (is_aeb && !j.is_virtual_nd) {
                                const float v_n = rv_arr[n] + sh_arr[n] * a_pos;
                                if (v_ref > 1e-12f && v_n > 1e-12f) {
                                    inv_var_rel = clamp_f(v_ref / v_n, 0.004f, 64.0f);
                                    inv_wvar = 1.0f / inv_var_rel;
                                }
                                if (use_rob) thr_n = 3.5f * std::sqrt(std::max(0.0f, v_n + j.q_luma_var * nlt_sq)) + 0.025f * a_pos;
                            }

                            float min_sy = 1e9f, max_sy = -1e9f, min_sx = 1e9f, max_sx = -1e9f;
                            for (int p = 0; p < 4; ++p) {
                                if ((act_mask & (1u << p)) == 0) continue;
                                min_sy = std::min(min_sy, sy[p]); max_sy = std::max(max_sy, sy[p]);
                                min_sx = std::min(min_sx, sx[p]); max_sx = std::max(max_sx, sx[p]);
                            }
                            const int r_lo = std::max(0, int(std::floor(min_sy)) - 2);
                            const int r_hi = std::min(H - 1, int(std::floor(max_sy)) + 3);
                            const int c_lo = std::max(0, int(std::floor(min_sx)) - 2);
                            const int c_hi = std::min(W - 1, int(std::floor(max_sx)) + 3);

                            float nyq_slack = 0.0f;
                            if (use_rob && gq_cell >= 0.25f && max_mw_n >= 0.75f * fw) {
                                float g_mn1 = 1e30f, g_mn2 = 1e30f, g_mx1 = -1e30f, g_mx2 = -1e30f;
                                int g_cnt_s = 0;
                                auto push_gv = [&](float gv) {
                                    if (gv >= sat_lo_n) return;
                                    if (gv < g_mn1) { g_mn2 = g_mn1; g_mn1 = gv; } else if (gv < g_mn2) { g_mn2 = gv; }
                                    if (gv > g_mx1) { g_mx2 = g_mx1; g_mx1 = gv; } else if (gv > g_mx2) { g_mx2 = gv; }
                                    ++g_cnt_s;
                                };
                                if (is_bayer) {
                                    for (int rr = r_lo; rr <= r_hi; ++rr) {
                                        const float* f_row = f_ptr + size_t(rr) * W;
                                        int c_s = c_lo;
                                        if ((c_s & 1) != g_col_par[rr & 1]) ++c_s;
                                        for (int cc = c_s; cc <= c_hi; cc += 2) push_gv(f_row[cc]);
                                    }
                                } else {
                                    for (int rr = r_lo; rr <= r_hi; ++rr) {
                                        const uint8_t* rcfa = j.cfa6x6[rr % 6];
                                        const float* f_row = f_ptr + size_t(rr) * W;
                                        for (int cc = c_lo; cc <= c_hi; ++cc) {
                                            if (rcfa[cc % 6] == 1) push_gv(f_row[cc]);
                                        }
                                    }
                                }
                                if (g_cnt_s >= 4 && g_mx2 > g_mn2) {
                                    const float stat_g = clamp_f((max_mw_n / fw - 0.75f) * (1.0f / 0.20f), 0.0f, 1.0f);
                                    nyq_slack = 0.90f * (g_mx2 - g_mn2) * stat_g * clamp_f((gq_cell - 0.25f) * 2.5f, 0.0f, 1.0f);
                                }
                            }
                            const float thr_eff = thr_n + std::max((max_mw_n >= 0.55f * fw) ? osc_slack_hi : osc_slack_lo, nyq_slack);

                            auto accum_green_tap = [&](int rr, int cc, float v) {
                                float st = 1.0f;
                                if (v > sat_lo_n) [[unlikely]] st = sat_taper_slow(v, sat_lo_n, sat_ispan_n);
                                float rob = 1.0f;
                                if (use_rob && (anchor < 0.82f * sat0 && v < 0.82f * sat0)) {
                                    const float ad = std::fabs(v - ha_c);
                                    if (ad > thr_eff) { const float q = thr_eff / ad; rob = q * q * q; }
                                }
                                const float w_cov_base = st * rob;
                                const float w_base = inv_var_rel * w_cov_base;
                                float yya[4], xxa[4], da[4], ea[4];
                                for (int p = 0; p < 4; ++p) {
                                    const float yv = float(rr) - sy[p];
                                    const float xv = float(cc) - sx[p];
                                    yya[p] = yv; xxa[p] = xv;
                                    da[p] = axx * xv * xv + 2.0f * axy * xv * yv + ayy * yv * yv;
                                }
#if defined(__aarch64__)
                                vst1q_f32(ea, weight_exp4_neon(vmulq_n_f32(vld1q_f32(da), 0.5f)));
#elif defined(__AVX2__)
                                _mm_storeu_ps(ea, weight_exp4_avx2(_mm_mul_ps(_mm_loadu_ps(da), _mm_set1_ps(0.5f))));
#else
                                for (int p = 0; p < 4; ++p) ea[p] = (da[p] < 9.0f) ? weight_exp(0.5f * da[p]) : 0.0f;
#endif
                                for (int p = 0; p < 4; ++p) {
                                    if ((act_mask & (1u << p)) == 0 || da[p] >= 9.0f) continue;
                                    float tap_w = 1.0f;
                                    if (da[p] > 6.0f) {
                                        const float tt = (da[p] - 6.0f) * (1.0f / 3.0f);
                                        tap_w = 1.0f - tt * tt * (3.0f - 2.0f * tt);
                                    }
                                    const float k_tap = ea[p] * tap_w;
                                    const float w = mw_p[p] * w_base * k_tap;
                                    if (w <= 1e-12f) continue;
                                    S0_cov[p] += mw_p[p] * w_cov_base * k_tap;
                                    const float xx = xxa[p], yy = yya[p];
                                    S0[p] += w; Sx[p] += w * xx; Sy[p] += w * yy;
                                    Sxx[p] += w * xx * xx; Sxy[p] += w * xx * yy; Syy[p] += w * yy * yy;
                                    if (use_curv) {
                                        const float un = nx_c * xx + ny_c * yy;
                                        const float q = 0.5f * un * un;
                                        Sqx[p] += w * q * xx; Sqy[p] += w * q * yy;
                                        Sqq[p] += w * q * q; Tq[p] += w * q * v;
                                    }
                                    T0[p] += w * v; Tx[p] += w * xx * v; Ty[p] += w * yy * v;
                                    Sw2[p] += w * w * inv_wvar;
                                    vmin[p] = std::min(vmin[p], v);
                                    vmax[p] = std::max(vmax[p], v);
                                }
                            };

                            if (is_bayer) {
                                for (int rr = r_lo; rr <= r_hi; ++rr) {
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    int c_start = c_lo;
                                    if ((c_start & 1) != g_col_par[rr & 1]) ++c_start;
                                    for (int cc = c_start; cc <= c_hi; cc += 2) accum_green_tap(rr, cc, f_row[cc]);
                                }
                            } else {
                                for (int rr = r_lo; rr <= r_hi; ++rr) {
                                    const uint8_t* rcfa = j.cfa6x6[rr % 6];
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    for (int cc = c_lo; cc <= c_hi; ++cc) {
                                        if (rcfa[cc % 6] == 1) accum_green_tap(rr, cc, f_row[cc]);
                                    }
                                }
                            }
                        }

                        const float min_s0_cell = std::min(std::min(S0_cov[0], S0_cov[1]), std::min(S0_cov[2], S0_cov[3])) * scale_g_loc;
                        const float ts_cell = clamp_f((min_s0_cell - 0.20f) * (1.0f / 0.65f), 0.0f, 1.0f);
                        const float g_s0_cell = ts_cell * ts_cell * (3.0f - 2.0f * ts_cell);
                        const bool eta_site_p0 = eta_row_y && ((X1 & 3) == 0);
                        for (int p = 0; p < 4; ++p) {
                            const int Y = 2 * Y1 + (p >> 1), X = 2 * X1 + (p & 1);
                            const float gq = sample_half_p(gamma_quad_half.data(), p);
                            const float a_ha_p = 1.0f - gq * g_s0_cell;
                            float phi_fisher = 0.0f, eta_px = 1.0f;
                            const float g_val = finalize_green_site(
                                S0[p], S0_cov[p], Sx[p], Sy[p], Sxx[p], Sxy[p], Syy[p], T0[p], Tx[p], Ty[p],
                                Sw2[p], vmin[p], vmax[p], use_curv, nx_c, ny_c, anis,
                                Sqx[p], Sqy[p], Sqq[p], Tq[p], ha_keys[p], a_ha_p, y_base[p], x_base[p],
                                phi_fisher, eta_px, scale_g_loc);
                            ((p >> 1) ? g_row1 : g_row0)[X] = g_val;
                            if (fc_dst && Y >= fcy0 && Y < fcy1 && X >= fcx0 && X < fcx1) {
                                fc_dst[size_t(fy_g0 + Y) * fc_W_out + size_t(fx_g0 + X)] = 1.0f - phi_fisher;
                            }
                            if (p == 0 && eta_site_p0) {
                                loc_s[Y1 - y1_0] += double(eta_px);
                                ++loc_c[Y1 - y1_0];
                                const int ey = clamp_i(Y >> eta_shift, 0, eta_h - 1);
                                const int ex = clamp_i(X >> eta_shift, 0, eta_w - 1);
                                local_eta_q[size_t(ey) * eta_w + ex] = eta_px;
                            }
                        }
                    }
                }
            }
            for (int Y1 = y1_0; Y1 < y1_1; ++Y1) {
                eta_row_sum[size_t(2 * Y1)] = loc_s[Y1 - y1_0];
                eta_row_cnt[size_t(2 * Y1)] = loc_c[Y1 - y1_0];
            }
        }, 16);
    } else {
        parallel_for_rows(H_out, nt, [&](int y0, int y1, int) {
            const int n_loc = y1 - y0;
            double loc_s_stk[128] = {};
            int64_t loc_c_stk[128] = {};
            std::vector<double> loc_s_vec;
            std::vector<int64_t> loc_c_vec;
            double* loc_s = loc_s_stk;
            int64_t* loc_c = loc_c_stk;
            if (n_loc > 128) {
                loc_s_vec.assign(size_t(n_loc), 0.0);
                loc_c_vec.assign(size_t(n_loc), 0);
                loc_s = loc_s_vec.data();
                loc_c = loc_c_vec.data();
            }
            for (int xb = 0; xb < W_out; xb += xtile_out) {
                const int xe = std::min(W_out, xb + xtile_out);
                for (int Y = y0; Y < y1; ++Y) {
                    const float y1_f = float(Y);
                    const int yi_h = clamp_i(Y >> 1, 0, std::max(0, Hh - 1));
                    const size_t hrow_off = size_t(yi_h) * wh_stride;
                    const HalfAxis hay = h_ge2 ? hy_axis[Y] : HalfAxis{0, 1.0f, 0.0f};
                    const size_t bi_row0 = size_t(hay.i0) * wh_stride;
                    const bool eta_row = (j.N >= 1) && ((Y & (eta_stride - 1)) == 0);
                    float* g_out_row = green + size_t(Y) * W_out;


#if defined(__aarch64__) && defined(__clang__)
// Two parity vectors, four independent output sites per vector. All reductions
// stay frame-major, then sensor row-major. Per-lane exclusions do not reorder taps.
auto fr_green8 = [&](int X) {
    using F = float32x4_t; using M = uint32x4_t;
    const F z=vdupq_n_f32(0.f), one=vdupq_n_f32(1.f);
    for(int phase=0;phase<2;++phase){
        const int xc=X+phase;
        const size_t hi0=hrow_off+(xc>>1);
        const auto cov4=vld3q_f32(cov_glrt.data()+3*hi0);
        const F axx=cov4.val[0]*scale_g, axy=cov4.val[1]*scale_g, ayy=cov4.val[2]*scale_g;
        const F tr=axx+ayy, df=axx-ayy;
        const F disc=vsqrtq_f32(vmaxq_f32(z,df*df+4.f*axy*axy));
        const F anis=disc/vmaxq_f32(vdupq_n_f32(1e-6f),tr);
        F ha{},cl{},rho{};
        for(int l=0;l<4;++l){
            float h=0.f,c=0.f,r=0.f,key[4]{};
            eval_ha_cell_context(Y,xc+2*l,h,c,r,key);
            ha[l]=h;cl[l]=c;rho[l]=r;
        }
        const M curv=(j.N>=3 && !j.is_clean_plate && !j.is_virtual_nd)?
            vandq_u32(vcgtq_f32(anis,vdupq_n_f32(.25f)),vcleq_f32(rho,vdupq_n_f32(.35f))):vdupq_n_u32(0);
        const bool any_curv=vmaxvq_u32(curv)!=0;
        F nx=one,ny=z;
        if(any_curv){
            const M orient=vcgeq_f32(df,z);
            const F vx=vbslq_f32(orient,df+disc,2.f*axy), vy=vbslq_f32(orient,2.f*axy,disc-df);
            const F iv=1.f/vsqrtq_f32(vmaxq_f32(vdupq_n_f32(1e-18f),vx*vx+vy*vy));
            nx=vx*iv;ny=vy*iv;
        }
        const F anchor=vld1q_f32(j.g_guide+hi0), ap=vmaxq_f32(z,ha);
        const F vref=sig0_ref+gain_ref*ap, nlx=vminq_f32(one,ap);
        const F nlt=j.q_luma_var>0.f?vmaxq_f32(z,j.q_nlt_s0+nlx*(j.q_nlt_s1+nlx*j.q_nlt_s2)):z;
        const F thr=any_rob?(3.5f*vsqrtq_f32(vmaxq_f32(z,vref+j.q_luma_var*nlt))+.025f*ap):z;
        const F slack_hi=.65f*cl+.35f*rho*vmaxq_f32(.25f*ap,cl),slack_lo=.15f*cl;
        const F hix=thr+slack_hi,lox=thr+slack_lo;
        const auto hax=hx_axis[xc];
        const size_t b00=bi_row0+hax.i0,b10=b00+wh_stride;
        auto half4=[&](const float* m)->F{
            return hay.f0*(hax.f0*vld1q_f32(m+b00)+hax.f1*vld1q_f32(m+b00+1))+
                   hay.f1*(hax.f0*vld1q_f32(m+b10)+hax.f1*vld1q_f32(m+b10+1));
        };
        struct Tap{int off,xx,yy;F k,q;};
        Tap taps[18]; int count=0;
        for(int dy=-2;dy<=3;++dy){
            const int xfirst=-2+((xc+g_col_par[(Y+dy)&1])&1);
            for(int dx=xfirst;dx<=3;dx+=2){
                const float xx=float(dx),yy=float(dy);
                const F d=axx*xx*xx+2.f*axy*xx*yy+ayy*yy*yy;
                const M valid=vcltq_f32(d,vdupq_n_f32(9.f));
                if(!vmaxvq_u32(valid)) continue;
                const F tt=(d-6.f)*(1.f/3.f);
                const F tw=vbslq_f32(vcgtq_f32(d,vdupq_n_f32(6.f)),1.f-tt*tt*(3.f-2.f*tt),one);
                const F u=nx*xx+ny*yy;
                taps[count++]={dy*W+dx,dx,dy,vbslq_f32(valid,weight_exp4_neon(.5f*d)*tw,z),.5f*u*u};
            }
        }
        F S0{}, S0_cov{}, Sx{},Sy{},Sxx{},Sxy{},Syy{},T0{},Tx{},Ty{},Sw2{},Sqx{},Sqy{},Sqq{},Tq{};
        F vmin=vdupq_n_f32(INFINITY),vmax=-vmin;
        const size_t center=size_t(Y)*W+xc;
        for(int n=0;n<j.N;++n){
            const float fw=fw_arr[n];
            if(fw<=0.f)continue;
            const F mw=(unit_mw_arr[n]?one:half4(motion[n].data()))*fw;
            const M active=vcgeq_f32(mw,vdupq_n_f32(.01f));
            if(!vmaxvq_u32(active))continue;
            const F threshold=vbslq_f32(vcgeq_f32(mw,vdupq_n_f32(.55f*fw)),hix,lox);
            const float sat=sat_lo_arr[n];
            const float* row=frames[n].data()+center;
            for(int k=0;k<count;++k){
                const Tap &a=taps[k];const float xx=float(a.xx),yy=float(a.yy);
                const F v=vld2q_f32(row+a.off).val[0];
                F st=one, rob=one;
                if (vmaxvq_f32(v)>sat) for(int l=0;l<4;++l)
                    if(v[l]>sat)st[l]=sat_taper_slow(v[l],sat,sat_ispan_arr[n]);
                if(rob_arr[n]){
                    const F ad=vabsq_f32(v-ha);
                    const F satr=vdupq_n_f32(.82f*sat0);
                    const M bad=vandq_u32(vcgtq_f32(ad,threshold),vandq_u32(vcltq_f32(anchor,satr),vcltq_f32(v,satr)));
                    if(vmaxvq_u32(bad)){const F q=threshold/ad;rob=vbslq_f32(bad,q*q*q,one);}
                }
                const F prior=mw*st*rob;
                const F wt=prior*a.k;
                const M take=vandq_u32(active,vcgtq_f32(wt,vdupq_n_f32(1e-12f)));
                const F w=vbslq_f32(take,wt,z);
                const F wx=w*xx,wy=w*yy;
                S0+=w; S0_cov=vbslq_f32(take,vfmaq_f32(S0_cov,prior,a.k),S0_cov);
                Sx+=w*xx; Sy+=w*yy; Sxx+=wx*xx; Sxy+=wx*yy; Syy+=wy*yy;
                if(any_curv){
                    const F wq=w*a.q;Sqx+=wq*xx;Sqy+=wq*yy;Sqq+=wq*a.q;Tq+=wq*v;
                }
                T0+=w*v; Tx+=wx*v; Ty+=wy*v;
                const F ww=w*w; Sw2+=ww;
                // std::min/max retain the earlier observation on an equal
                // -0/+0. Arm fmin/fmax would choose by sign instead.
                vmin=vbslq_f32(vandq_u32(take,vcltq_f32(v,vmin)),v,vmin);
                vmax=vbslq_f32(vandq_u32(take,vcgtq_f32(v,vmax)),v,vmax);
            }
        }
        for(int l=0;l<4;++l){
            const int x=xc+2*l;
            const float blend=clamp_f((1.5f-S0_cov[l])/1.1f,0.f,max_ha_blend);
            float phi=0.f,eta=1.f;
            g_out_row[x]=finalize_green_site(S0[l],S0_cov[l],Sx[l],Sy[l],Sxx[l],Sxy[l],Syy[l],
                T0[l],Tx[l],Ty[l],Sw2[l],vmin[l],vmax[l],curv[l]!=0,nx[l],ny[l],anis[l],
                Sqx[l],Sqy[l],Sqq[l],Tq[l],ha[l],blend,y1_f,float(x),phi,eta);
            if(fc_dst && Y>=fcy0&&Y<fcy1&&x>=fcx0&&x<fcx1)
                fc_dst[size_t(fy_g0+Y)*fc_W_out+fx_g0+x]=1.f-phi;
            if(eta_row && !(x&(eta_stride-1))){
                loc_s[Y-y0]+=double(eta); ++loc_c[Y-y0]; local_eta_q[size_t(Y>>eta_shift)*eta_w+(x>>eta_shift)]=eta;
            }
        }
    }
};
auto mv_green8 = [&](int X) {
    using F = float32x4_t; using M = uint32x4_t;
    const F z=vdupq_n_f32(0.f), one=vdupq_n_f32(1.f);
    for(int phase=0;phase<2;++phase){
        const int xc=X+phase;
        const size_t hi0=hrow_off+(xc>>1);
        const auto cov4=vld3q_f32(cov_glrt.data()+3*hi0);
        const F axx=cov4.val[0]*scale_g, axy=cov4.val[1]*scale_g, ayy=cov4.val[2]*scale_g;
        const F tr=axx+ayy, df=axx-ayy;
        const F disc=vsqrtq_f32(vmaxq_f32(z,df*df+4.f*axy*axy));
        const F anis=disc/vmaxq_f32(vdupq_n_f32(1e-6f),tr);
        F ha{},cl{},rho{};
        for(int l=0;l<4;++l){
            float h=0.f,c=0.f,r=0.f,key[4]{};
            eval_ha_cell_context(Y,xc+2*l,h,c,r,key);
            ha[l]=h;cl[l]=c;rho[l]=r;
        }
        const M curv=(j.N>=3 && !j.is_clean_plate && !j.is_virtual_nd)?
            vandq_u32(vcgtq_f32(anis,vdupq_n_f32(.25f)),vcleq_f32(rho,vdupq_n_f32(.35f))):vdupq_n_u32(0);
        const bool any_curv=vmaxvq_u32(curv)!=0;
        F nx=one,ny=z;
        if(any_curv){
            const M orient=vcgeq_f32(df,z);
            const F vx=vbslq_f32(orient,df+disc,2.f*axy), vy=vbslq_f32(orient,2.f*axy,disc-df);
            const F iv=1.f/vsqrtq_f32(vmaxq_f32(vdupq_n_f32(1e-18f),vx*vx+vy*vy));
            nx=vx*iv;ny=vy*iv;
        }
        const F anchor=vld1q_f32(j.g_guide+hi0), ap=vmaxq_f32(z,ha);
        const F vref=sig0_ref+gain_ref*ap, nlx=vminq_f32(one,ap);
        const F nlt=j.q_luma_var>0.f?vmaxq_f32(z,j.q_nlt_s0+nlx*(j.q_nlt_s1+nlx*j.q_nlt_s2)):z;
        const F thr=any_rob?(3.5f*vsqrtq_f32(vmaxq_f32(z,vref+j.q_luma_var*nlt))+.025f*ap):z;
        const F slack_hi=.65f*cl+.35f*rho*vmaxq_f32(.25f*ap,cl),slack_lo=.15f*cl;
        const F hix=thr+slack_hi,lox=thr+slack_lo;
        const auto hax=hx_axis[xc];
        const size_t b00=bi_row0+hax.i0,b10=b00+wh_stride;
        auto half4=[&](const float* m)->F{
            return hay.f0*(hax.f0*vld1q_f32(m+b00)+hax.f1*vld1q_f32(m+b00+1))+
                   hay.f1*(hax.f0*vld1q_f32(m+b10)+hax.f1*vld1q_f32(m+b10+1));
        };
        F S0{},S0_cov{},Sx{},Sy{},Sxx{},Sxy{},Syy{},T0{},Tx{},Ty{},Sw2{},Sqx{},Sqy{},Sqq{},Tq{};
        F vmin=vdupq_n_f32(INFINITY),vmax=-vmin;
        const MvI x0i=vaddq_s32(vdupq_n_s32(xc),mv_lane);
        for(int n=0;n<j.N;++n){
            float fw=fw_arr[n];if(fw<=0.f)continue;
            const F mw=(unit_mw_arr[n]?one:half4(motion[n].data()))*fw;
            M active=vcgeq_f32(mw,vdupq_n_f32(.01f));if(!vmaxvq_u32(active))continue;
            const F dy=has_flow_arr[n]?2.f*half4(fy[n].data()):z,dx=has_flow_arr[n]?2.f*half4(fx[n].data()):z;
            const F sy=(vdupq_n_f32(float(Y+j.origin_y))+dy)-float(j.origin_y);
            const F sx=(vcvtq_f32_s32(vaddq_s32(x0i,vdupq_n_s32(j.origin_x)))+dx)-float(j.origin_x);
            active&=(sy>=-.5f)&(sy<=float(H)-.5f)&(sx>=-.5f)&(sx<=float(W)-.5f);
            if(!vmaxvq_u32(active))continue;
            const MvI rb=mv_floor(sy,H),cb=mv_floor(sx,W),local=cb-mv_lane;
            const bool interior=vminvq_s32(rb)>=2&&vmaxvq_s32(rb)+3<H&&vminvq_s32(cb)>=2&&vmaxvq_s32(cb)+4<W;
            const bool same=interior&&mv_same(rb)&&mv_same(local);
            const float* raw=frames[n].data();const float sat=sat_lo_arr[n];
            const F threshold=vbslq_f32(vcgeq_f32(mw,vdupq_n_f32(.55f*fw)),hix,lox);
            for(int iy=-2;iy<=3;++iy){
                const MvI rr=rb+iy,clo=cb-2;
                const MvI fst=clo+((rr^clo^g_col_par[0])&1);
                const F yy=vcvtq_f32_s32(rr)-sy;
                for(int k=0;k<3;++k){
                    const MvI cc=fst+2*k;const F xx=vcvtq_f32_s32(cc)-sx;
                    const F d=axx*xx*xx+2.f*axy*xx*yy+ayy*yy*yy;
                    M valid=active&(d<9.f);if(!interior)valid&=mv_valid_rc(rr,cc);if(!vmaxvq_u32(valid))continue;
                    F v;if(same)v=vld2q_f32(raw+size_t(rr[0])*W+cc[0]).val[0];
                    else v=mv_gather(raw,mv_clampi(rr,H)*W+mv_clampi(cc,W));
                    const F tt=(d-6.f)*(1.f/3.f);
                    const F tw=vbslq_f32(d>6.f,1.f-tt*tt*(3.f-2.f*tt),one);
                    const F kern=weight_exp4_neon(.5f*d)*tw;
                    F st=one,rob=one;
                    if(vmaxvq_f32(v)>sat)for(int l=0;l<4;++l)if(v[l]>sat)st[l]=sat_taper_slow(v[l],sat,sat_ispan_arr[n]);
                    if(rob_arr[n]){
                        const F ad=vabsq_f32(v-ha);const F limit=vdupq_n_f32(.82f*sat0);
                        const M bad=(ad>threshold)&(anchor<limit)&(v<limit);
                        if(vmaxvq_u32(bad)){const F q=threshold/ad;rob=vbslq_f32(bad,q*q*q,one);}
                    }
                    const F prior=mw*st*rob,w=prior*kern;
                    const M take=valid&(w>1.e-12f);
                    const F wx=w*xx,wy=w*yy;
                    auto add=[&](F before,F after){return vbslq_f32(take,after,before);};
                    S0=add(S0,S0+w);S0_cov=add(S0_cov,vfmaq_f32(S0_cov,prior,kern));
                    Sx=add(Sx,Sx+w*xx);Sy=add(Sy,Sy+w*yy);Sxx=add(Sxx,Sxx+wx*xx);Sxy=add(Sxy,Sxy+wx*yy);Syy=add(Syy,Syy+wy*yy);
                    if(any_curv){const F u=nx*xx+ny*yy,q=.5f*u*u,wq=w*q;
                        Sqx=add(Sqx,Sqx+wq*xx);Sqy=add(Sqy,Sqy+wq*yy);Sqq=add(Sqq,Sqq+wq*q);Tq=add(Tq,Tq+wq*v);}
                    T0=add(T0,T0+w*v);Tx=add(Tx,Tx+wx*v);Ty=add(Ty,Ty+wy*v);
                    const F ww=w*w;Sw2=add(Sw2,Sw2+ww);
                    vmin=vbslq_f32(take&(v<vmin),v,vmin);vmax=vbslq_f32(take&(v>vmax),v,vmax);
                }
            }
        }

        for(int l=0;l<4;++l){
            const int x=xc+2*l;
            const float blend=clamp_f((1.5f-S0_cov[l])/1.1f,0.f,max_ha_blend);
            float phi=0.f,eta=1.f;
            g_out_row[x]=finalize_green_site(S0[l],S0_cov[l],Sx[l],Sy[l],Sxx[l],Sxy[l],Syy[l],
                T0[l],Tx[l],Ty[l],Sw2[l],vmin[l],vmax[l],curv[l]!=0,nx[l],ny[l],anis[l],
                Sqx[l],Sqy[l],Sqq[l],Tq[l],ha[l],blend,y1_f,float(x),phi,eta);
            if(fc_dst && Y>=fcy0&&Y<fcy1&&x>=fcx0&&x<fcx1)
                fc_dst[size_t(fy_g0+Y)*fc_W_out+fx_g0+x]=1.f-phi;
            if(eta_row && !(x&(eta_stride-1))){
                loc_s[Y-y0]+=double(eta); ++loc_c[Y-y0]; local_eta_q[size_t(Y>>eta_shift)*eta_w+(x>>eta_shift)]=eta;
            }
        }
    }
};

#endif
                    for (int X = xb; X < xe; ++X) {
#if defined(__aarch64__) && defined(__clang__)
if(fr_front && (X&7)==0 && X>=2 && X+10<W && X+8<=xe && Y>=2 && Y+3<H &&
                  fr_grid[size_t(Y/fr_th)*fr_nx+X/fr_tw]) { fr_green8(X);X+=7;continue; }
              if(fr_front && int64_t(W)*H<INT32_MAX && (X&7)==0 && X>=2 && X+10<W && X+8<=xe && Y>=2 && Y+3<H){
                  mv_green8(X);X+=7;continue;
              }
#endif

                        const float x1_f = float(X);
                        const size_t hi = hrow_off + clamp_i(X >> 1, 0, std::max(0, Wh - 1));
                        const float axx = scale_g * cov_glrt[hi * 3 + 0];
                        const float axy = scale_g * cov_glrt[hi * 3 + 1];
                        const float ayy = scale_g * cov_glrt[hi * 3 + 2];
                        const float tr_a = axx + ayy, df_a = axx - ayy;
                        const float disc_a = std::sqrt(std::max(0.0f, df_a * df_a + 4.0f * axy * axy));
                        const float anis = disc_a / std::max(1e-6f, tr_a);
                        float ha_c = 0.0f, c_loc = 0.0f, rho_hv = 0.0f, ha_keys[4]{};
                        eval_ha_cell_context(Y, X, ha_c, c_loc, rho_hv, ha_keys);
                        const bool use_curv = (j.N >= 3) && !j.is_clean_plate && !j.is_virtual_nd && (anis > 0.25f) && (rho_hv <= 0.35f);
                        float nx_c = 1.0f, ny_c = 0.0f;
                        if (use_curv) {
                            const float vx = (df_a >= 0.0f) ? (df_a + disc_a) : (2.0f * axy);
                            const float vy = (df_a >= 0.0f) ? (2.0f * axy) : (disc_a - df_a);
                            const float inv_vn = 1.0f / std::sqrt(std::max(1e-18f, vx * vx + vy * vy));
                            nx_c = vx * inv_vn; ny_c = vy * inv_vn;
                        }
                        const float anchor = j.g_guide[hi];
                        const float a_pos = std::max(0.0f, ha_c);
                        const float v_ref = sig0_ref + gain_ref * a_pos;
                        const float nlt_sq = (j.q_luma_var > 0.0f)
                            ? heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, a_pos) : 0.0f;
                        const float thr_base = (!is_aeb && any_rob)
                            ? (3.5f * std::sqrt(std::max(0.0f, v_ref + j.q_luma_var * nlt_sq)) + 0.025f * a_pos) : 0.0f;
                        const float osc_slack_hi = 0.65f * c_loc + 0.35f * rho_hv * std::max(0.25f * a_pos, c_loc);
                        const float osc_slack_lo = 0.15f * c_loc;

                        const HalfAxis hax = h_ge2 ? hx_axis[X] : HalfAxis{0, 1.0f, 0.0f};
                        const size_t b00 = bi_row0 + hax.i0;
                        const size_t b10 = b00 + wh_stride;
                        auto sample_half = [&](const float* p) -> float {
                            if (!h_ge2) return p[0];
                            return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                                   hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                        };

                        const bool eta_site = eta_row && ((X & (eta_stride - 1)) == 0);
                        struct FFTapG{size_t off;float xx,yy,k;};
                        FFTapG ff_tap[18];int ff_ntap=0;
                        const bool ff_green_tab=is_bayer && out_scale==1;
                        if(ff_green_tab){
                            for(int r=std::max(0,Y-2); r<=std::min(H-1,Y+3);r++){
                                const float yy=float(r)-y1_f;int start=std::max(0,X-2);
                                if((start&1)!=g_col_par[r&1])++start;
                                for(int x=start;x<=std::min(W-1,X+3);x+=2){
                                    const float xx=float(x)-x1_f;
                                    const float d=axx*xx*xx+2.0f*axy*xx*yy+ayy*yy*yy;
                                    if(d>=9.f)continue;
                                    float tap=1.f;
                                    if(d>6.f){const float t=(d-6.f)*(1.f/3.f);tap=1.f-t*t*(3.f-2.f*t);}
                                    ff_tap[ff_ntap++]={size_t(r)*W+x,xx,yy,weight_exp(.5f*d)*tap};
                                }
                            }
                        }

                        float S0 = 0.0f, S0_cov = 0.0f, Sx = 0.0f, Sy = 0.0f;
                        float Sxx = 0.0f, Sxy = 0.0f, Syy = 0.0f;
                        float Sqx = 0.0f, Sqy = 0.0f, Sqq = 0.0f, Tq = 0.0f;
                        float T0 = 0.0f, Tx = 0.0f, Ty = 0.0f;
                        float Sw2 = 0.0f;
                        float vmin = std::numeric_limits<float>::infinity();
                        float vmax = -vmin;

                        for (int n = 0; n < j.N; ++n) {
                            const float fw = fw_arr[n];
                            if (fw <= 0.0f) continue;
                            const float mw_raw = unit_mw_arr[n] ? 1.0f : sample_half(motion[n].data());
                            const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                            if (mw < 0.01f) continue;

                            const float dy = has_flow_arr[n] ? 2.0f * sample_half(fy[n].data()) : 0.0f;
                            const float dx = has_flow_arr[n] ? 2.0f * sample_half(fx[n].data()) : 0.0f;
                            const float sy = (float(Y + j.origin_y) + dy) - float(j.origin_y);
                            const float sx = (float(X + j.origin_x) + dx) - float(j.origin_x);
                            if (sy < -0.5f || sy > float(H) - 0.5f || sx < -0.5f || sx > float(W) - 0.5f) continue;

                            const float* f_ptr = frames[n].data();
                            const float sat_lo_n = sat_lo_arr[n], sat_ispan_n = sat_ispan_arr[n];
                            float inv_var_rel = 1.0f, inv_wvar = 1.0f;
                            const bool use_rob = rob_arr[n] != 0;
                            float thr_n = thr_base;
                            if (is_aeb && !j.is_virtual_nd) {
                                const float v_n = rv_arr[n] + sh_arr[n] * a_pos;
                                if (v_ref > 1e-12f && v_n > 1e-12f) {
                                    inv_var_rel = clamp_f(v_ref / v_n, 0.004f, 64.0f);
                                    inv_wvar = 1.0f / inv_var_rel;
                                }
                                if (use_rob) thr_n = 3.5f * std::sqrt(std::max(0.0f, v_n + j.q_luma_var * nlt_sq)) + 0.025f * a_pos;
                            }
                            const float thr_eff = thr_n + ((mw >= 0.55f * fw) ? osc_slack_hi : osc_slack_lo);

                            const int rb = int(std::floor(sy)), cb = int(std::floor(sx));
                            const int r_lo = std::max(0, rb - 2), r_hi = std::min(H - 1, rb + 3);
                            const int c_lo = std::max(0, cb - 2), c_hi = std::min(W - 1, cb + 3);
                            auto accum_known = [&](const float xx,const float yy,float v,const float k_tap) {
                                float st = 1.0f;
                                if (v > sat_lo_n) [[unlikely]] st = sat_taper_slow(v, sat_lo_n, sat_ispan_n);
                                float rob = 1.0f;
                                if (use_rob && (anchor < 0.82f * sat0 && v < 0.82f * sat0)) {
                                    const float ad = std::fabs(v - ha_c);
                                    if (ad > thr_eff) { const float q = thr_eff / ad; rob = q * q * q; }
                                }

                                const float w = mw * inv_var_rel * st * rob * k_tap;
                                if (w <= 1e-12f) return;
                                S0_cov += mw * st * rob * k_tap;
                                S0 += w; Sx += w * xx; Sy += w * yy;
                                Sxx += w * xx * xx; Sxy += w * xx * yy; Syy += w * yy * yy;
                                if (use_curv) {
                                    const float un = nx_c * xx + ny_c * yy;
                                    const float q = 0.5f * un * un;
                                    Sqx += w * q * xx; Sqy += w * q * yy;
                                    Sqq += w * q * q; Tq += w * q * v;
                                }
                                T0 += w * v; Tx += w * xx * v; Ty += w * yy * v;
                                Sw2 += w * w * inv_wvar;
                                vmin = std::min(vmin, v);
                                vmax = std::max(vmax, v);
                            };

                            if(ff_green_tab && sy==y1_f && sx==x1_f){
                                for(int i=0;i<ff_ntap;i++){
                                    const auto &a=ff_tap[i];accum_known(a.xx,a.yy,f_ptr[a.off],a.k);
                                }
                                continue;
                            }
                            auto accum_g = [&](int cc, float yy, float v) {
                                const float xx = float(cc) - sx;
                                const float d = axx * xx * xx + 2.0f * axy * xx * yy + ayy * yy * yy;
                                if (d >= 9.0f) return;
                                float tap_w = 1.0f;
                                if (d > 6.0f) {
                                    const float tt = (d - 6.0f) * (1.0f / 3.0f);
                                    tap_w = 1.0f - tt * tt * (3.0f - 2.0f * tt);
                                }
                                accum_known(xx,yy,v,weight_exp(0.5f*d)*tap_w);
                            };
                            if (is_bayer) {
                                for (int rr = r_lo; rr <= r_hi; ++rr) {
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    const float yy = float(rr) - sy;
                                    int c_start = c_lo;
                                    if ((c_start & 1) != g_col_par[rr & 1]) ++c_start;
                                    for (int cc = c_start; cc <= c_hi; cc += 2) accum_g(cc, yy, f_row[cc]);
                                }
                            } else {
                                for (int rr = r_lo; rr <= r_hi; ++rr) {
                                    const uint8_t* rcfa = j.cfa6x6[rr % 6];
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    const float yy = float(rr) - sy;
                                    for (int cc = c_lo; cc <= c_hi; ++cc) {
                                        if (rcfa[cc % 6] == 1) accum_g(cc, yy, f_row[cc]);
                                    }
                                }
                            }
                        }

                        const float a_ha_1x = clamp_f((1.5f - S0_cov) / 1.1f, 0.0f, max_ha_blend);
                        float phi_fisher = 0.0f, eta_px = 1.0f;
                        g_out_row[X] = finalize_green_site(
                            S0, S0_cov, Sx, Sy, Sxx, Sxy, Syy, T0, Tx, Ty, Sw2, vmin, vmax,
                            use_curv, nx_c, ny_c, anis, Sqx, Sqy, Sqq, Tq,
                            ha_c, a_ha_1x, y1_f, x1_f, phi_fisher, eta_px);
                        if (fc_dst && Y >= fcy0 && Y < fcy1 && X >= fcx0 && X < fcx1) {
                            fc_dst[size_t(fy_g0 + Y) * fc_W_out + size_t(fx_g0 + X)] = 1.0f - phi_fisher;
                        }
                        if (eta_site) {
                            loc_s[Y - y0] += double(eta_px);
                            ++loc_c[Y - y0];
                            const int ey = clamp_i(Y >> eta_shift, 0, eta_h - 1);
                            const int ex = clamp_i(X >> eta_shift, 0, eta_w - 1);
                            local_eta_q[size_t(ey) * eta_w + ex] = eta_px;
                        }
                    }
                }
            }
            for (int Y = y0; Y < y1; ++Y) {
                eta_row_sum[size_t(Y)] = loc_s[Y - y0];
                eta_row_cnt[size_t(Y)] = loc_c[Y - y0];
            }
        }, 16);
    }

    if (j.eta_quarter_out) {
        const int full_eta_h = (j.full_H1 + 3) / 4;
        const int full_eta_w = (j.full_W1 + 3) / 4;
        const int eq_y0 = clamp_i(cy0_1x >> 2, 0, eta_h);
        const int eq_y1 = clamp_i((cy1_1x + 3) >> 2, 0, eta_h);
        const int eq_x0 = clamp_i(cx0_1x >> 2, 0, eta_w);
        const int eq_x1 = clamp_i((cx1_1x + 3) >> 2, 0, eta_w);
        const int oy_q = j.origin_y >> 2;
        const int ox_q = j.origin_x >> 2;
        for (int ey = eq_y0; ey < eq_y1; ++ey) {
            const int gy = oy_q + ey;
            if (gy < 0 || gy >= full_eta_h) continue;
            for (int ex = eq_x0; ex < eq_x1; ++ex) {
                const int gx = ox_q + ex;
                if (gx < 0 || gx >= full_eta_w) continue;
                const float vq = local_eta_q[size_t(ey) * eta_w + ex];
                if (vq >= 0.0f) j.eta_quarter_out[size_t(gy) * full_eta_w + gx] = vq;
            }
        }
    }
    j.out_eta_sum = 0.0; j.out_eta_count = 0;
    for (int Y = fcy0; Y < fcy1; ++Y) {
        j.out_eta_sum += eta_row_sum[size_t(Y)];
        j.out_eta_count += eta_row_cnt[size_t(Y)];
    }
    j.out_eta_eff = (j.global_eta > 0.0) ? j.global_eta
        : std::max(0.005, j.out_eta_sum / double(std::max<int64_t>(1, j.out_eta_count)));
    j.out_device_label = (out_scale == 2) ? "CPU V3-Unified 2x" : "CPU V3-Unified 1x";
    cost_mark(1);
    if (j.eta_only) return true;

    // 2. Unified 1x Sensor-Grid Auto-LCA + OIS + Saturation-Tapered Color-Difference Fusion
    const size_t n_chroma = size_t(H) * W;
    sc.red.resize(n_chroma);
    sc.blue.resize(n_chroma);
    const size_t n_half_c = size_t(std::max(1, Hh)) * std::max(1, Wh);
    sc.anc_r.resize(n_half_c);
    sc.anc_b.resize(n_half_c);
    std::vector<float> span_r_half(n_half_c, 0.0f), span_b_half(n_half_c, 0.0f);
    float* red = sc.red.data();
    float* blue = sc.blue.data();
    float* anc_r = sc.anc_r.data();
    float* anc_b = sc.anc_b.data();

    std::vector<float> beta_r_half(std::max<size_t>(1, size_t(Hh) * Wh), 1.0f);
    std::vector<float> beta_b_half(std::max<size_t>(1, size_t(Hh) * Wh), 1.0f);
    const float sat_lo_0 = sat_lo_arr[0], sat_ispan_0 = sat_ispan_arr[0];
    float g_sat_lo = sat_lo_0, g_sat_ispan = sat_ispan_0;
    if (is_aeb) {
        for (int n = 1; n < j.N; ++n) {
            if (sat_lo_arr[n] > g_sat_lo) {
                g_sat_lo = sat_lo_arr[n];
                g_sat_ispan = sat_ispan_arr[n];
            }
        }
    }
    if (Hh >= 1 && Wh >= 1) {
        parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
            auto local_g_anc = [&](int rr, int cc, float fallback_g) -> float {
                const int rm = std::max(0, rr - 1), rp = std::min(H - 1, rr + 1);
                const int cm = std::max(0, cc - 1), cp = std::min(W - 1, cc + 1);
                float gs = 0.0f, gc = 0.0f;
                const int coords[4][2] = {{rm, cc}, {rp, cc}, {rr, cm}, {rr, cp}};
                for (int k = 0; k < 4; ++k) {
                    const int yr = coords[k][0], xc = coords[k][1];
                    const uint8_t ch = is_bayer ? cfa2x2[yr & 1][xc & 1] : j.cfa6x6[yr % 6][xc % 6];
                    if (ch == 1) {
                        gs += j.c_anc_1x[size_t(yr) * W + xc];
                        gc += 1.0f;
                    }
                }
                return (gc > 0.0f) ? (gs / gc) : fallback_g;
            };
            auto g_bar_cell_init = [&](int hr, int hc) -> float {
                const int rm = std::max(0, hr - 1), rp = std::min(std::max(0, Hh - 1), hr + 1);
                const int cm = std::max(0, hc - 1), cp = std::min(std::max(0, Wh - 1), hc + 1);
                const int rs[3] = {rm, hr, rp}, cs[3] = {cm, hc, cp};
                const float kw[3] = {0.25f, 0.50f, 0.25f};
                float acc = 0.0f;
                for (int dy = 0; dy < 3; ++dy) {
                    const float* gr_h = j.g_guide + size_t(rs[dy]) * std::max(1, Wh);
                    acc += kw[dy] * (kw[0] * gr_h[cs[0]] + kw[1] * gr_h[cs[1]] + kw[2] * gr_h[cs[2]]);
                }
                return acc;
            };
            auto eval_concentric_diff_anchor = [&](int yi, int xi, uint8_t tch, float wb, float fallback_g,
                                                   float& out_span, float& out_beta) -> float {
                const float yc = float(2 * yi) + 0.5f, xc = float(2 * xi) + 0.5f;
                const int ry0_8 = std::max(0, 2 * yi - 3), ry1_8 = std::min(H - 1, 2 * yi + 4);
                const int cx0_8 = std::max(0, 2 * xi - 3), cx1_8 = std::min(W - 1, 2 * xi + 4);
                const int ry0_6 = std::max(0, 2 * yi - 2), ry1_6 = std::min(H - 1, 2 * yi + 3);
                const int cx0_6 = std::max(0, 2 * xi - 2), cx1_6 = std::min(W - 1, 2 * xi + 3);
                const float v_1px = sig0_ref + gain_ref * std::max(0.0f, fallback_g);
                float sw_c = 0.0f, sv_c = 0.0f, sg_c = 0.0f, sgg_c = 0.0f, svg_c = 0.0f;
                float sum_v6 = 0.0f, sum_g6 = 0.0f, sum_w6 = 0.0f;
                float g_mn_loc = 1e30f, g_mx_loc = -1e30f;
                float vv_s[16], gg_s[16];
                int d_cnt = 0;
                bool any_hi = false;
                for (int rr = ry0_8; rr <= ry1_8; ++rr) {
                    const float dy2 = (float(rr) - yc) * (float(rr) - yc);
                    const bool in_r6 = (rr >= ry0_6 && rr <= ry1_6);
                    for (int cc = cx0_8; cc <= cx1_8; ++cc) {
                        const uint8_t ch = is_bayer ? cfa2x2[rr & 1][cc & 1] : j.cfa6x6[rr % 6][cc % 6];
                        if (ch != tch) continue;
                        const float raw_c = j.c_anc_1x[size_t(rr) * W + cc];
                        const float g_loc = local_g_anc(rr, cc, fallback_g);
                        const float v_wb = raw_c * wb;
                        const float st_c = (raw_c > g_sat_lo) ? sat_taper_slow(raw_c, g_sat_lo, g_sat_ispan) : 1.0f;
                        const float st_g = (g_loc > g_sat_lo) ? sat_taper_slow(g_loc, g_sat_lo, g_sat_ispan) : 1.0f;
                        const float d2 = dy2 + (float(cc) - xc) * (float(cc) - xc);
                        const float wc = (st_c * st_g) / (2.0f + d2);
                        sw_c += wc;
                        sv_c += wc * v_wb;
                        sg_c += wc * g_loc;
                        sgg_c += wc * g_loc * g_loc;
                        svg_c += wc * v_wb * g_loc;
                        if (in_r6 && cc >= cx0_6 && cc <= cx1_6) {
                            const float w6 = (st_c * st_g) / (0.25f + d2);
                            sum_v6 += w6 * v_wb;
                            sum_g6 += w6 * g_loc;
                            sum_w6 += w6;
                            if (raw_c >= 0.60f * g_sat_lo || g_loc >= 0.60f * g_sat_lo) any_hi = true;
                            if (raw_c < g_sat_lo && g_loc < g_sat_lo && d_cnt < 16) {
                                vv_s[d_cnt] = v_wb;
                                gg_s[d_cnt] = g_loc;
                                g_mn_loc = std::min(g_mn_loc, g_loc);
                                g_mx_loc = std::max(g_mx_loc, g_loc);
                                ++d_cnt;
                            }
                        }
                    }
                }
                float beta_c = 1.0f;
                if (sw_c > 1e-6f) {
                    const float inv_sw = 1.0f / sw_c;
                    const float mv = sv_c * inv_sw, mg = sg_c * inv_sw;
                    const float cov_vg = svg_c * inv_sw - mv * mg;
                    const float var_g_sig = std::max(0.0f, (sgg_c * inv_sw - mg * mg) - v_1px);
                    const float v_gate = std::max(8.0f * v_1px, 1e-4f * mg * mg + 1e-16f);
                    if (var_g_sig > v_gate && cov_vg < 0.45f * var_g_sig) {
                        const float raw_b = clamp_f(std::max(0.0f, cov_vg) / std::max(1e-18f, var_g_sig), 0.0f, 1.0f);
                        const float g_str = clamp_f((var_g_sig - v_gate) / v_gate, 0.0f, 1.0f);
                        const float c_str = clamp_f((0.45f * var_g_sig - cov_vg) / (0.30f * var_g_sig), 0.0f, 1.0f);
                        beta_c = 1.0f - (g_str * c_str) * (1.0f - raw_b);
                    }
                }
                out_beta = beta_c;
                const float g_bar_h = (beta_c < 0.9999f) ? g_bar_cell_init(yi, xi) : fallback_g;
                float d_mn1 = 1e30f, d_mn2 = 1e30f, d_mx1 = -1e30f, d_mx2 = -1e30f;
                for (int k = 0; k < d_cnt; ++k) {
                    const float u_k = vv_s[k] - beta_c * gg_s[k];
                    if (u_k < d_mn1) { d_mn2 = d_mn1; d_mn1 = u_k; } else if (u_k < d_mn2) { d_mn2 = u_k; }
                    if (u_k > d_mx1) { d_mx2 = d_mx1; d_mx1 = u_k; } else if (u_k > d_mx2) { d_mx2 = u_k; }
                }
                const float n_floor = 3.5f * wb * std::sqrt(std::max(1e-16f, v_1px));
                (void)any_hi; (void)g_mn_loc; (void)g_mx_loc;
                out_span = (d_cnt >= 4 && d_mx2 > d_mn2) ? std::max(0.0f, (d_mx2 - d_mn2) - n_floor) : 0.0f;
                return (sum_w6 > 1e-12f)
                    ? ((sum_v6 - beta_c * sum_g6) / sum_w6 - (1.0f - beta_c) * g_bar_h)
                    : 0.0f;
            };
#if defined(__aarch64__) && defined(__clang__)
// Four successive half-grid cells. Each lane sees precisely the scalar row-major 4x4
// same-colour list and its nested 3x3; saturated/clipped/edge cells use the full evaluator.
auto fr_anchor4 = [&](int yi, int xi, int b, float* anc, float* span, float* beta) -> bool {
    using F = float32x4_t;
    const int yp = rb_ry[b], xp = rb_rx[b];
    const int ystart = 2 * yi - 2 - yp, xstart = 2 * xi - 2 - xp;
    const float wb = b ? j.wb_b : j.wb_r;
    const F fb = vld1q_f32(j.g_guide + size_t(yi) * Wh + xi);
    const F noise = sig0_ref + gain_ref * vmaxq_f32(vdupq_n_f32(0.f), fb);
    F sw{}, sv{}, sg{}, sgg{}, svg{}, v6{}, g6{}, w6{};
    F vv[9], gg[9]; int cnt = 0;
    F highest = vdupq_n_f32(-INFINITY);
    for (int ky = 0; ky < 4; ++ky) {
        const int rr = ystart + 2 * ky;
        const float dy = float(-2 - yp + 2 * ky) - .5f;
        const float* row = j.c_anc_1x + size_t(rr) * W + xstart;
        for (int kx = 0; kx < 4; ++kx) {
            const int dx = -2 - xp + 2 * kx;
            const float xx = float(dx) - .5f;
            const float d2 = dy * dy + xx * xx;
            const int i = 2 * kx;
            const F raw = vld2q_f32(row + i).val[0];
            const F g = (vld2q_f32(row - W + i).val[0] + vld2q_f32(row + W + i).val[0] +
                         vld2q_f32(row + i - 1).val[0] + vld2q_f32(row + i + 1).val[0]) * .25f;
            highest = vmaxq_f32(highest, vmaxq_f32(raw, g));
            const F v = raw * wb;
            const float wc = 1.f / (2.f + d2);
            sw += wc; sv += wc * v; sg += wc * g;
            sgg += (wc * g) * g; svg += (wc * v) * g;
            if (-2 - yp + 2 * ky >= -2 && -2 - yp + 2 * ky <= 3 && dx >= -2 && dx <= 3) {
                const float wt = 1.f / (.25f + d2);
                v6 += wt * v; g6 += wt * g; w6 += wt;
                vv[cnt] = v; gg[cnt++] = g;
            }
        }
    }
    if (!(vmaxvq_f32(highest) < g_sat_lo)) return false;
    const F inv_sw = 1.f / sw;
    const F mv = sv * inv_sw, mg = sg * inv_sw;
    const F cov_vg = svg * inv_sw - mv * mg;
    const F var_g = vmaxq_f32(vdupq_n_f32(0.f), (sgg * inv_sw - mg * mg) - noise);
    const F gate = vmaxq_f32(8.f * noise, 1e-4f * mg * mg + 1e-16f);
    F be = vdupq_n_f32(1.f);
    const uint32x4_t weak = vandq_u32(vcgtq_f32(var_g, gate), vcltq_f32(cov_vg, .45f * var_g));
    if (vmaxvq_u32(weak)) {
        auto unit = [](F v){return vminq_f32(vdupq_n_f32(1.f), vmaxq_f32(vdupq_n_f32(0.f),v));};
        const F raw = unit(vmaxq_f32(vdupq_n_f32(0.f),cov_vg) / vmaxq_f32(vdupq_n_f32(1e-18f), var_g));
        const F strength = unit((var_g - gate) / gate);
        const F cstrength = unit((.45f * var_g - cov_vg) / (.30f * var_g));
        be = vbslq_f32(weak, 1.f - (strength * cstrength) * (1.f - raw), be);
    }
    F gbar = fb;
    for (int lane=0; lane<4; ++lane)
        if (be[lane] < .9999f) gbar[lane] = g_bar_cell_init(yi, xi + lane);
    F mn1 = vdupq_n_f32(1e30f), mn2 = mn1;
    F mx1 = -mn1, mx2 = mx1;
    for (int k = 0; k < 9; ++k) {
        const F u = vv[k] - be * gg[k];
        mn2 = vminq_f32(mn2, vmaxq_f32(mn1, u)); mn1 = vminq_f32(mn1, u);
        mx2 = vmaxq_f32(mx2, vminq_f32(mx1, u)); mx1 = vmaxq_f32(mx1, u);
    }
    const F noise_floor = (3.5f * wb) * vsqrtq_f32(vmaxq_f32(vdupq_n_f32(1e-16f), noise));
    vst1q_f32(span + xi, vmaxq_f32(vdupq_n_f32(0.f), (mx2 - mn2) - noise_floor));
    vst1q_f32(beta + xi, be);
    vst1q_f32(anc + xi, (v6 - be * g6) / w6 - (1.f - be) * gbar);
    return true;
};

#endif
            for (int yi = r0; yi < r1; ++yi) {
                float* ar = anc_r + size_t(yi) * Wh;
                float* ab = anc_b + size_t(yi) * Wh;
                float* sr = span_r_half.data() + size_t(yi) * Wh;
                float* sb = span_b_half.data() + size_t(yi) * Wh;
                float* br = beta_r_half.data() + size_t(yi) * Wh;
                float* bb = beta_b_half.data() + size_t(yi) * Wh;
                const float* gg = j.g_guide + size_t(yi) * Wh;
                for (int xi = 0; xi < Wh; ++xi) {
#if defined(__aarch64__) && defined(__clang__)
                    if (out_scale == 1 && rb_ry[0] >= 0 && rb_ry[1] >= 0 &&
                        rb_ry[0] != rb_ry[1] && rb_rx[0] != rb_rx[1] &&
                        cfa2x2[rb_ry[0]][rb_rx[1]] == 1 && cfa2x2[rb_ry[1]][rb_rx[0]] == 1 &&
                        2*yi >= 4 && 2*yi + 5 < H && 2*xi >= 4 && 2*xi+12 < W &&
                        2*xi + 12 < (1<<23) && 2*yi+5 < (1<<23)) {
                        const bool ok_r = fr_anchor4(yi,xi,0,ar,sr,br);
                        const bool ok_b = fr_anchor4(yi,xi,1,ab,sb,bb);
                        if (!ok_r || !ok_b) for (int lane=0; lane<4; ++lane) {
                            const int i=xi+lane;
                            if (!ok_r) ar[i]=eval_concentric_diff_anchor(yi,i,0,j.wb_r,gg[i],sr[i],br[i]);
                            if (!ok_b) ab[i]=eval_concentric_diff_anchor(yi,i,2,j.wb_b,gg[i],sb[i],bb[i]);
                        }
                        xi+=3; continue;
                    }
#endif

                    ar[xi] = eval_concentric_diff_anchor(yi, xi, 0, j.wb_r, gg[xi], sr[xi], br[xi]);
                    ab[xi] = eval_concentric_diff_anchor(yi, xi, 2, j.wb_b, gg[xi], sb[xi], bb[xi]);
                }
            }
        });
    }

    const int opt_oy_v3 = j.eff_opt_origin_y(), opt_ox_v3 = j.eff_opt_origin_x();
    const float opt_cy = 0.5f * float(j.eff_opt_full_H1()), opt_cx = 0.5f * float(j.eff_opt_full_W1());
    const float inv_opt_r = 1.0f / std::max(1.0f, std::max(opt_cy, opt_cx));
    const float hl_lim = j.glint_desat ? (j.is_astro ? 0.88f : 0.85f) : 1.0e6f;
    auto sample_green_out = [&](float gy_o, float gx_o) -> float {
        if (gy_o >= 0.0f && gy_o < float(H_out - 1) && gx_o >= 0.0f && gx_o < float(W_out - 1)) {
            const int y0 = int(gy_o), x0 = int(gx_o);
            const float fy_v = gy_o - float(y0), fx_v = gx_o - float(x0);
            const float* r0 = green + size_t(y0) * W_out + x0;
            const float* r1 = r0 + W_out;
            return (1.0f - fy_v) * ((1.0f - fx_v) * r0[0] + fx_v * r0[1]) +
                   fy_v * ((1.0f - fx_v) * r1[0] + fx_v * r1[1]);
        }
        return bilerp_clamped(green, H_out, W_out, gy_o, gx_o);
    };

    const bool ff_native=ff_zero && j.lca_r_k1==0.f && j.lca_r_k2==0.f && j.lca_b_k1==0.f && j.lca_b_k2==0.f &&
        std::all_of(ois_arr.begin(),ois_arr.end(),[](const auto &a){return a[0]==0.f&&a[1]==0.f&&a[2]==0.f&&a[3]==0.f;});
#ifdef FF_SUBPROFILE
    std::fprintf(stderr,"[nativefact] exact=%d\n",int(ff_native));
#endif
    const bool emit_gc2s_pilots = (j.chroma_pyr_levels >= 5 && j.N >= 2);
    std::vector<uint32_t> pilA_1x, pilB_1x;
    if (emit_gc2s_pilots) {
        pilA_1x.assign(n_chroma, 0x7FFF7FFFu);
        pilB_1x.assign(n_chroma, 0x7FFF7FFFu);
    }

    auto eval_g_bar = [&](int hr, int hc) -> float {
                            const int rm = std::max(0, hr - 1), rp = std::min(std::max(0, Hh - 1), hr + 1);
                            const int cm = std::max(0, hc - 1), cp = std::min(std::max(0, Wh - 1), hc + 1);
                            const int rs[3] = {rm, hr, rp}, cs[3] = {cm, hc, cp};
                            const float kw[3] = {0.25f, 0.50f, 0.25f};
                            float acc = 0.0f;
                            for (int dy = 0; dy < 3; ++dy) {
                                const float* gr_h = j.g_guide + size_t(rs[dy]) * std::max(1, Wh);
                                acc += kw[dy] * (kw[0] * gr_h[cs[0]] + kw[1] * gr_h[cs[1]] + kw[2] * gr_h[cs[2]]);
                            }
                            return acc;
                        };
    std::vector<float> shared_g_bar;
    if(out_scale==1 && Hh>0 && Wh>0){
        shared_g_bar.resize(size_t(Hh)*Wh);
        parallel_for_rows(Hh, nt,[&](int lo,int hi,int){
            for(int y=lo;y<hi;++y)for(int x=0;x<Wh;++x)shared_g_bar[size_t(y)*Wh+x]=eval_g_bar(y,x);
        });
    }
    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        const float out_s_f = float(out_scale);
        const int rad_c = j.is_xtrans ? 3 : 2;
        const float xt_scale = j.is_xtrans ? ((j.N >= 4) ? 0.85f : 0.58f) : 1.0f;
        const float dlim_c = j.is_xtrans ? 9.5f : 7.5f;
        for (int xb = 0; xb < W; xb += s4_xtile) {
            const int xe = std::min(W, xb + s4_xtile);
            for (int Y = y0; Y < y1; ++Y) {
                const float y1_f = float(Y);
                const int yi = clamp_i(Y >> 1, 0, std::max(0, Hh - 1));
                const size_t hrow = size_t(yi) * wh_stride;
                const HalfAxis hay = h_ge2 ? hy_axis[size_t(Y * out_scale)] : HalfAxis{0, 1.0f, 0.0f};
                const size_t bi_row0 = size_t(hay.i0) * wh_stride;
                const float ry = (y1_f + float(opt_oy_v3)) - opt_cy;
                const float ryn = ry * inv_opt_r;


#if defined(__aarch64__) && defined(__clang__)
auto fr_chroma8=[&](int X){
    using F=float32x4_t; using M=uint32x4_t;
    const F z=vdupq_n_f32(0.f),one=vdupq_n_f32(1.f),satr=vdupq_n_f32(.82f*sat0);
    auto unit=[&](F v){return vminq_f32(one,vmaxq_f32(z,v));};
    for(int phase=0;phase<2;++phase){
        const int xc=X+phase;
        const size_t hi=hrow+(xc>>1),center=size_t(Y)*W+xc;
        const auto hax=hx_axis[xc];
        const size_t b00=bi_row0+hax.i0,b10=b00+wh_stride;
        auto half4=[&](const float* m)->F{
            return hay.f0*(hax.f0*vld1q_f32(m+b00)+hax.f1*vld1q_f32(m+b00+1))+
                   hay.f1*(hax.f0*vld1q_f32(m+b10)+hax.f1*vld1q_f32(m+b10+1));
        };
        const auto cv=vld3q_f32(cov_glrt.data()+hi*3);
        const F axx=cv.val[0]*scale_c,axy=cv.val[1]*scale_c,ayy=cv.val[2]*scale_c;
        const F gd=vld1q_f32(j.g_guide+hi), gh=vld2q_f32(green+center).val[0];
        const F br=unit(half4(beta_r_half.data())),bb=unit(half4(beta_b_half.data()));
        const M nongrey=vcltq_f32(vminq_f32(br,bb),vdupq_n_f32(.9999f));
        F gm=gd;
        if(vmaxvq_u32(nongrey))gm=vbslq_f32(nongrey,half4(shared_g_bar.data()),gd);
        F mw4[16];M act4[16];
        for(int n=0;n<j.N;++n) {
            const float fw=fw_arr[n];
            const F mw=(unit_mw_arr[n]?one:half4(motion[n].data()))*fw;
            mw4[n]=mw;act4[n]=vcgeq_f32(mw,vdupq_n_f32(.01f));
        }
        F pa[2]{},pb[2]{};M pairs=vdupq_n_u32(~0u);
        for(int b=0;b<2;++b){
            const F anc=half4(b?anc_b:anc_r), span=half4(b?span_b_half.data():span_r_half.data());
            const F be=b?bb:br, off=(1.f-be)*gm;
            const float wb=b?j.wb_b:j.wb_r;
            const F ar=vmaxq_f32(z,(be*gd+off+anc)/std::max(1e-4f,wb));
            const F cp=vmaxq_f32(z,vmaxq_f32(ar,gd));
            const F scv=vmaxq_f32(vdupq_n_f32(1e-7f),vmaxq_f32(gm,cp*wb));
            const F opp=unit((span-.04f*scv)/(.30f*scv));
            const F tight=(scale_c+1.05f*opp)*(1.f/.55f);
            const F vref=sig0_ref+gain_ref*cp,nlx=vminq_f32(one,cp);
            const F nl=j.q_chroma_var>0.f?vmaxq_f32(z,j.q_nlt_s0+nlx*(j.q_nlt_s1+nlx*j.q_nlt_s2)):z;
            const F thr=any_rob?wb*(4.f*vsqrtq_f32(vmaxq_f32(z,vref+j.q_chroma_var*nl))+.03f*cp):z;
            struct Tap{int off,dx,dy;F k,pred,stg;};Tap taps[4];int cnt=0;
            for(int dy=-1+(((Y-1)&1)!=rb_ry[b]);dy<=2;dy+=2)
                for(int dx=-1+(((xc-1)&1)!=rb_rx[b]);dx<=2;dx+=2){
                    const float xx=float(dx),yy=float(dy);
                    const F d=axx*xx*xx+2.f*axy*xx*yy+ayy*yy*yy;
                    const M valid=vcleq_f32(d,vdupq_n_f32(7.5f));
                    if(!vmaxvq_u32(valid))continue;
                    const F k=weight_exp4_neon(.5f*d*tight)+.035f*weight_exp4_neon(.5f*d);
                    const float* gp=green+center+dy*ptrdiff_t(W)+dx;
                    F g=vld2q_f32(gp).val[0]; // all four sample coordinates round to the native grid
                    if(vminvq_f32(vabsq_f32(g))==0.f)
                        for(int l=0;l<4;++l)if(g[l]==0.f)g[l]=sample_green_out(float(Y+dy),float(xc+dx+2*l));
                    F st=one;
                    if(vmaxvq_f32(g)>g_sat_lo)for(int l=0;l<4;++l)
                        if(g[l]>g_sat_lo)st[l]=sat_taper_slow(g[l],g_sat_lo,g_sat_ispan);
                    taps[cnt++]={dy*W+dx,dx,dy,vbslq_f32(valid,k,z),be*g+off,st};
                }
            F S0{},Sx{},Sy{},Sxx{},Sxy{},Syy{},T0{},Tx{},Ty{},A{},Ad{},B{},Bd{};
            F dmin=vdupq_n_f32(INFINITY),dmax=-dmin;
            for(int n=0;n<j.N;++n){
                const float fw=fw_arr[n];
                const M active=act4[n];
                if(fw<=0.f || !vmaxvq_u32(active))continue;
                const F mw=mw4[n];
                const bool split=((n+1)>>1)&1;
                F threshold=thr;
                if(rob_arr[n]){
                    const M st=vandq_u32(vcgtq_f32(span,z),vcgeq_f32(mw,vdupq_n_f32(.72f*fw)));
                    if(vmaxvq_u32(st)){
                        const F stthr=thr+1.35f*span*unit((mw/fw-.72f)*(1.f/.20f));
                        threshold=vbslq_f32(st,stthr,thr);
                    }
                }
                const float sat=sat_lo_arr[n];
                const float* row=frames[n].data()+center;
                for(int i=0;i<cnt;++i){
                    const Tap& a=taps[i];const float xx=float(a.dx),yy=float(a.dy);
                    const F raw=vld2q_f32(row+a.off).val[0];const F v=raw*wb;
                    const F dv=v-a.pred;
                    F st=one,rob=one;
                    if(vmaxvq_f32(raw)>sat)for(int l=0;l<4;++l)
                        if(raw[l]>sat)st[l]=sat_taper_slow(raw[l],sat,sat_ispan_arr[n]);
                    if(rob_arr[n]){
                        const F ad=vabsq_f32(dv-anc);
                        const M bad=vandq_u32(vcgtq_f32(ad,threshold),vandq_u32(vcltq_f32(gd,satr),vcltq_f32(raw,satr)));
                        if(vmaxvq_u32(bad)){const F q=threshold/ad;rob=vbslq_f32(bad,q*q*q,one);}
                    }
                    const F wt=mw*(st*a.stg)*rob*a.k;
                    const M take=vandq_u32(active,vcgtq_f32(wt,vdupq_n_f32(1e-12f)));
                    const F w=vbslq_f32(take,wt,z);
                    const F wx=w*xx,wy=w*yy;
                    S0+=w;Sx+=w*xx;Sy+=w*yy;Sxx+=wx*xx;Sxy+=wx*yy;Syy+=wy*yy;
                    T0+=w*dv;Tx+=wx*dv;Ty+=wy*dv;
                    if(split){B+=w;Bd+=w*dv;}else{A+=w;Ad+=w*dv;}
                    dmin=vbslq_f32(vandq_u32(take,vcltq_f32(dv,dmin)),dv,dmin);
                    dmax=vbslq_f32(vandq_u32(take,vcgtq_f32(dv,dmax)),dv,dmax);
                }
            }
            F diff=anc;
            const M covered=vcgtq_f32(S0,vdupq_n_f32(1e-8f));
            if(vmaxvq_u32(covered)){
                const F iv=1.f/S0,mx=Sx*iv,my=Sy*iv;
                const F f00=vmaxq_f32(z,Sxx-Sx*mx),f01=Sxy-Sx*my,f11=vmaxq_f32(z,Syy-Sy*my);
                const F tr=(f00+f11)*iv,df=(f00-f11)*iv,s01=(2.f*f01)*iv;
                const F disc=vsqrtq_f32(vmaxq_f32(z,df*df+s01*s01));
                const F lmin=vmaxq_f32(z,.5f*(tr-disc));
                const F phi=unit((lmin*tight)/.14f)*unit((S0*tight)/1.5f);
                const F reg=(.02f*S0)/tight, f0=f00+reg,f1=f11+reg;
                const F det=vmaxq_f32(vdupq_n_f32(1.e-12f),f0*f1-f01*f01);
                const F bx=(f1*(Tx-mx*T0)-f01*(Ty-my*T0))/det;
                const F by=(f0*(Ty-my*T0)-f01*(Tx-mx*T0))/det;
                const F lev=vmaxq_f32(z,S0*(f1*mx*mx-2.f*f01*mx*my+f0*my*my)/det);
                const F cap=vbslq_f32(vcgtq_f32(lev,vdupq_n_f32(.35f)),vsqrtq_f32(.35f/lev),one);
                const F alpha=phi*cap;
                const F nw=T0*iv;
                const F fit=nw-alpha*(bx*mx+by*my);
                const F dl=vbslq_f32(vcltq_f32(fit,dmin),dmin,vbslq_f32(vcgtq_f32(fit,dmax),dmax,fit));
                const F cw=unit(S0/.35f);
                diff=vbslq_f32(covered,cw*dl+(1.f-cw)*anc,anc);
            }
            F hm=one;
            if(j.glint_desat){
                const M warm=vandq_u32(vcgtq_f32(gh,satr),vcgtq_f32(diff,z));
                if(vmaxvq_u32(warm)){const F t=unit((gh-satr)/std::max(1e-5f,.16f*sat0));hm=vbslq_f32(warm,1.f-t*t*(3.f-2.f*t),one);}
            }
            const F peak=vmaxq_f32(gh,ar);const M hot=vcgtq_f32(peak,vdupq_n_f32(hl_lim));
            if(vmaxvq_u32(hot)){
                const F t=unit((peak-hl_lim)/.14f);hm=vbslq_f32(hot,hm*((1.f-t)*(1.f-t)),hm);
            }
            diff*=hm;
            if(emit_gc2s_pilots){
                const M valid=vandq_u32(vcgtq_f32(S0,vdupq_n_f32(1e-6f)),vandq_u32(vcgtq_f32(A,.05f*S0),vcgtq_f32(B,.05f*S0)));
                auto ordered_clamp=[&](F t){return vbslq_f32(vcltq_f32(t,dmin),dmin,vbslq_f32(vcgtq_f32(t,dmax),dmax,t));};
                pairs=vandq_u32(pairs,valid);pa[b]=ordered_clamp(Ad/A)*hm;pb[b]=ordered_clamp(Bd/B)*hm;
            }
            for(int l=0;l<4;++l)(b?blue:red)[center+2*l]=diff[l];
        }
        if(emit_gc2s_pilots)for(int l=0;l<4;++l)if(pairs[l]){
            pilA_1x[center+2*l]=heraw_gc2s::pack_f16x2(pa[0][l],pa[1][l]);
            pilB_1x[center+2*l]=heraw_gc2s::pack_f16x2(pb[0][l],pb[1][l]);
        }
    }
};
auto mv_chroma8=[&](int X){
    using F=float32x4_t; using M=uint32x4_t;
    const F z=vdupq_n_f32(0.f),one=vdupq_n_f32(1.f),satr=vdupq_n_f32(.82f*sat0);
    auto unit=[&](F v){return vminq_f32(one,vmaxq_f32(z,v));};
    for(int phase=0;phase<2;++phase){
        const int xc=X+phase;
        const size_t hi=hrow+(xc>>1),center=size_t(Y)*W+xc;
        const auto hax=hx_axis[xc];
        const size_t b00=bi_row0+hax.i0,b10=b00+wh_stride;
        auto half4=[&](const float* m)->F{
            return hay.f0*(hax.f0*vld1q_f32(m+b00)+hax.f1*vld1q_f32(m+b00+1))+
                   hay.f1*(hax.f0*vld1q_f32(m+b10)+hax.f1*vld1q_f32(m+b10+1));
        };
        const auto cv=vld3q_f32(cov_glrt.data()+hi*3);
        const F axx=cv.val[0]*scale_c,axy=cv.val[1]*scale_c,ayy=cv.val[2]*scale_c;
        const F gd=vld1q_f32(j.g_guide+hi), gh=vld2q_f32(green+center).val[0];
        const F br=unit(half4(beta_r_half.data())),bb=unit(half4(beta_b_half.data()));
        const M nongrey=vcltq_f32(vminq_f32(br,bb),vdupq_n_f32(.9999f));
        F gm=gd;
        if(vmaxvq_u32(nongrey))gm=vbslq_f32(nongrey,half4(shared_g_bar.data()),gd);
        const MvI x0i=vaddq_s32(vdupq_n_s32(xc),mv_lane);
        const MvF xglobal=vcvtq_f32_s32(x0i+j.origin_x);
        const MvF rx=(vcvtq_f32_s32(x0i)+float(opt_ox_v3))-opt_cx;
        const MvF rxn=rx*inv_opt_r,rn=rxn*rxn+ryn*ryn;
        const MvF tiny_x=vcvtq_f32_s32(x0i+j.origin_x-2)*0x1p-26f;
        const float tiny_y=std::ldexp(float(std::max(0,Y+j.origin_y-2)),-26);
        F dy0[16],dx0[16];
        F mw4[16];M act4[16];
        for(int n=0;n<j.N;++n) {
            const float fw=fw_arr[n];
            const F mw=(unit_mw_arr[n]?one:half4(motion[n].data()))*fw;
            dy0[n]=has_flow_arr[n]?2.f*half4(fy[n].data()):z;
            dx0[n]=has_flow_arr[n]?2.f*half4(fx[n].data()):z;
            mw4[n]=mw;act4[n]=vcgeq_f32(mw,vdupq_n_f32(.01f));
        }
        F pa[2]{},pb[2]{};M pairs=vdupq_n_u32(~0u);
        for(int b=0;b<2;++b){
            const F anc=half4(b?anc_b:anc_r), span=half4(b?span_b_half.data():span_r_half.data());
            const F be=b?bb:br, off=(1.f-be)*gm;
            const float wb=b?j.wb_b:j.wb_r;
            const F ar=vmaxq_f32(z,(be*gd+off+anc)/std::max(1e-4f,wb));
            const F cp=vmaxq_f32(z,vmaxq_f32(ar,gd));
            const F scv=vmaxq_f32(vdupq_n_f32(1e-7f),vmaxq_f32(gm,cp*wb));
            const F opp=unit((span-.04f*scv)/(.30f*scv));
            const F tight=(scale_c+1.05f*opp)*(1.f/.55f);
            const F vref=sig0_ref+gain_ref*cp,nlx=vminq_f32(one,cp);
            const F nl=j.q_chroma_var>0.f?vmaxq_f32(z,j.q_nlt_s0+nlx*(j.q_nlt_s1+nlx*j.q_nlt_s2)):z;
            const F thr=any_rob?wb*(4.f*vsqrtq_f32(vmaxq_f32(z,vref+j.q_chroma_var*nl))+.03f*cp):z;
            const F lca=(b?j.lca_b_k1:j.lca_r_k1)+(b?j.lca_b_k2:j.lca_r_k2)*rn;
            const F ldy=lca*ry,ldx=lca*rx;
            F S0{},Sx{},Sy{},Sxx{},Sxy{},Syy{},T0{},Tx{},Ty{},A{},Ad{},B{},Bd{};
            F dmin=vdupq_n_f32(INFINITY),dmax=-dmin;
            for(int n=0;n<j.N;++n){
                float fw=fw_arr[n];M active=act4[n];if(fw<=0.f||!vmaxvq_u32(active))continue;
                const F mw=mw4[n],dy=(dy0[n]+ldy)+ois_arr[n][2*b],dx=(dx0[n]+ldx)+ois_arr[n][2*b+1];
                const F yt=(vdupq_n_f32(float(Y+j.origin_y))+dy)-float(j.origin_y),xt=(xglobal+dx)-float(j.origin_x);
                active&=(yt>=-.5f)&(yt<=float(H)-.5f)&(xt>=-.5f)&(xt<=float(W)-.5f);if(!vmaxvq_u32(active))continue;
                const MvI rb=mv_floor(yt,H),cb=mv_floor(xt,W);
                const MvI rbase=(rb-1)+((rb-1-rb_ry[b])&1),cbase=(cb-1)+((cb-1-rb_rx[b])&1);
                const bool interior=vminvq_s32(rbase)>=0&&vmaxvq_s32(rbase)+2<H&&vminvq_s32(cbase)>=0&&vmaxvq_s32(cbase)+3<W;
                const bool reg=interior&&mv_same(rbase)&&mv_same(cbase-mv_lane);
                const M exact=(yt==float(Y))&(xt==vcvtq_f32_s32(x0i))&
                    ((vabsq_f32(dx)<tiny_x)|(dx==0.f))&((vabsq_f32(dy)<tiny_y)|(dy==0.f));
                F threshold=thr;
                if(rob_arr[n]){const M st=(span>0.f)&(mw>=.72f*fw);
                    if(vmaxvq_u32(st)){const F tt=thr+1.35f*span*unit((mw/fw-.72f)*(1.f/.20f));
                        threshold=vbslq_f32(st,tt,thr);}}
                const float sat=sat_lo_arr[n];const bool split=((n+1)>>1)&1;const float* raw=frames[n].data();
                for(int k=0;k<2;++k){
                    const MvI rr=rbase+2*k;const F yf=vcvtq_f32_s32(rr),yy=yf-yt;
                    const F gy0=(vcvtq_f32_s32(rr+j.origin_y)-dy)-float(j.origin_y);
                    const F gy=vminq_f32(vmaxq_f32(vbslq_f32(exact,yf,gy0),z),vdupq_n_f32(float(H-1)));
                    const MvI top=vminq_s32(vcvtq_s32_f32(gy),vdupq_n_s32(H-2));const F fyf=gy-vcvtq_f32_s32(top);
                    const bool rowreg=mv_same(top);
                    for(int t=0;t<2;++t){
                        const MvI cc=cbase+2*t;const F xf=vcvtq_f32_s32(cc),xx=xf-xt;
                        const F dd=axx*xx*xx+2.f*axy*xx*yy+ayy*yy*yy;
                        M valid=active&(dd<=7.5f);if(!interior)valid&=mv_valid_rc(rr,cc);if(!vmaxvq_u32(valid))continue;
                        const F gx0=(vcvtq_f32_s32(cc+j.origin_x)-dx)-float(j.origin_x);
                        const F gx=vminq_f32(vmaxq_f32(vbslq_f32(exact,xf,gx0),z),vdupq_n_f32(float(W-1)));
                        const MvI col=vminq_s32(vcvtq_s32_f32(gx),vdupq_n_s32(W-2));const F fxf=gx-vcvtq_f32_s32(col);
                        F g00,g01,g10,g11;
                        if(rowreg&&mv_same(col-mv_lane)){
                            const auto* grow=green+size_t(top[0])*W+col[0];const auto u=vld2q_f32(grow),v=vld2q_f32(grow+W);
                            g00=u.val[0];g01=u.val[1];g10=v.val[0];g11=v.val[1];
                        }else{
                            const MvI ix=top*W+col;g00=mv_gather(green,ix);g01=mv_gather(green+1,ix);
                            g10=mv_gather(green+W,ix);g11=mv_gather(green+W+1,ix);
                        }
                        const F g=(one-fyf)*((one-fxf)*g00+fxf*g01)+fyf*((one-fxf)*g10+fxf*g11);
                        const F pred=be*g+off;
                        const F rv=reg?vld2q_f32(raw+size_t(rr[0])*W+cc[0]).val[0]:mv_gather(raw,mv_clampi(rr,H)*W+mv_clampi(cc,W));
                        const F ww=rv*wb;const F dv=ww-pred;
                        const F kern=weight_exp4_neon(.5f*dd*tight)+.035f*weight_exp4_neon(.5f*dd);
                        F st=one,stg=one,rob=one;
                        if(vmaxvq_f32(g)>g_sat_lo)for(int l=0;l<4;++l)if(g[l]>g_sat_lo)stg[l]=sat_taper_slow(g[l],g_sat_lo,g_sat_ispan);
                        if(vmaxvq_f32(rv)>sat)for(int l=0;l<4;++l)if(rv[l]>sat)st[l]=sat_taper_slow(rv[l],sat,sat_ispan_arr[n]);
                        if(rob_arr[n]){const F ad=vabsq_f32(dv-anc);const M bad=(ad>threshold)&(gd<satr)&(rv<satr);
                            if(vmaxvq_u32(bad)){const F q=threshold/ad;rob=vbslq_f32(bad,q*q*q,one);}}
                        const F w=mw*(st*stg)*rob*kern;
                        const M take=valid&(w>1.e-12f);const F wx=w*xx,wy=w*yy;
                        auto add=[&](F before,F after){return vbslq_f32(take,after,before);};
                        S0=add(S0,S0+w);Sx=add(Sx,Sx+w*xx);Sy=add(Sy,Sy+w*yy);Sxx=add(Sxx,Sxx+wx*xx);
                        Sxy=add(Sxy,Sxy+wx*yy);Syy=add(Syy,Syy+wy*yy);T0=add(T0,T0+w*dv);
                        Tx=add(Tx,Tx+wx*dv);Ty=add(Ty,Ty+wy*dv);
                        if(split){B=add(B,B+w);Bd=add(Bd,Bd+w*dv);}else{A=add(A,A+w);Ad=add(Ad,Ad+w*dv);}
                        dmin=vbslq_f32(take&(dv<dmin),dv,dmin);dmax=vbslq_f32(take&(dv>dmax),dv,dmax);
                    }
                }
            }

            F diff=anc;
            const M covered=vcgtq_f32(S0,vdupq_n_f32(1e-8f));
            if(vmaxvq_u32(covered)){
                const F iv=1.f/S0,mx=Sx*iv,my=Sy*iv;
                const F f00=vmaxq_f32(z,Sxx-Sx*mx),f01=Sxy-Sx*my,f11=vmaxq_f32(z,Syy-Sy*my);
                const F tr=(f00+f11)*iv,df=(f00-f11)*iv,s01=(2.f*f01)*iv;
                const F disc=vsqrtq_f32(vmaxq_f32(z,df*df+s01*s01));
                const F lmin=vmaxq_f32(z,.5f*(tr-disc));
                const F phi=unit((lmin*tight)/.14f)*unit((S0*tight)/1.5f);
                const F reg=(.02f*S0)/tight, f0=f00+reg,f1=f11+reg;
                const F det=vmaxq_f32(vdupq_n_f32(1.e-12f),f0*f1-f01*f01);
                const F bx=(f1*(Tx-mx*T0)-f01*(Ty-my*T0))/det;
                const F by=(f0*(Ty-my*T0)-f01*(Tx-mx*T0))/det;
                const F lev=vmaxq_f32(z,S0*(f1*mx*mx-2.f*f01*mx*my+f0*my*my)/det);
                const F cap=vbslq_f32(vcgtq_f32(lev,vdupq_n_f32(.35f)),vsqrtq_f32(.35f/lev),one);
                const F alpha=phi*cap;
                const F nw=T0*iv;
                const F fit=nw-alpha*(bx*mx+by*my);
                const F dl=vbslq_f32(vcltq_f32(fit,dmin),dmin,vbslq_f32(vcgtq_f32(fit,dmax),dmax,fit));
                const F cw=unit(S0/.35f);
                diff=vbslq_f32(covered,cw*dl+(1.f-cw)*anc,anc);
            }
            F hm=one;
            if(j.glint_desat){
                const M warm=vandq_u32(vcgtq_f32(gh,satr),vcgtq_f32(diff,z));
                if(vmaxvq_u32(warm)){const F t=unit((gh-satr)/std::max(1e-5f,.16f*sat0));hm=vbslq_f32(warm,1.f-t*t*(3.f-2.f*t),one);}
            }
            const F peak=vmaxq_f32(gh,ar);const M hot=vcgtq_f32(peak,vdupq_n_f32(hl_lim));
            if(vmaxvq_u32(hot)){
                const F t=unit((peak-hl_lim)/.14f);hm=vbslq_f32(hot,hm*((1.f-t)*(1.f-t)),hm);
            }
            diff*=hm;
            if(emit_gc2s_pilots){
                const M valid=vandq_u32(vcgtq_f32(S0,vdupq_n_f32(1e-6f)),vandq_u32(vcgtq_f32(A,.05f*S0),vcgtq_f32(B,.05f*S0)));
                auto ordered_clamp=[&](F t){return vbslq_f32(vcltq_f32(t,dmin),dmin,vbslq_f32(vcgtq_f32(t,dmax),dmax,t));};
                pairs=vandq_u32(pairs,valid);pa[b]=ordered_clamp(Ad/A)*hm;pb[b]=ordered_clamp(Bd/B)*hm;
            }
            for(int l=0;l<4;++l)(b?blue:red)[center+2*l]=diff[l];
        }
        if(emit_gc2s_pilots)for(int l=0;l<4;++l)if(pairs[l]){
            pilA_1x[center+2*l]=heraw_gc2s::pack_f16x2(pa[0][l],pa[1][l]);
            pilB_1x[center+2*l]=heraw_gc2s::pack_f16x2(pb[0][l],pb[1][l]);
        }
    }
};

#endif
                for (int X = xb; X < xe; ++X) {
#if defined(__aarch64__) && defined(__clang__)
if(fr_front && fr_opt0 && j.N<=16 && (X&7)==0 && X>=1 && X+10<W && X+8<=xe && Y>=1 && Y+2<H &&
                 fr_grid[size_t(Y/fr_th)*fr_nx+X/fr_tw]) {fr_chroma8(X);X+=7;continue;}
              if(fr_front && j.N<=16 && int64_t(W)*H<INT32_MAX && (X&7)==0 && X>=2 && X+10<W && X+8<=xe && Y>=2 && Y+2<H){
                  mv_chroma8(X);X+=7;continue;
              }
#endif

                    const float x1_f = float(X);
                    const int xi = clamp_i(X >> 1, 0, std::max(0, Wh - 1));
                    const size_t hi = hrow + xi;
                    const HalfAxis hax = h_ge2 ? hx_axis[size_t(X * out_scale)] : HalfAxis{0, 1.0f, 0.0f};
                    const size_t b00 = bi_row0 + hax.i0;
                    const size_t b10 = b00 + wh_stride;
                    auto sample_half_c = [&](const float* p) -> float {
                        if (!h_ge2) return p[0];
                        return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                               hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                    };
                    const float base_axx = scale_c * cov_glrt[hi * 3 + 0];
                    const float base_axy = scale_c * cov_glrt[hi * 3 + 1];
                    const float base_ayy = scale_c * cov_glrt[hi * 3 + 2];
                    const float g_gd = j.g_guide[hi];
                    const float g_here = green[size_t(Y * out_scale) * W_out + size_t(X * out_scale)];

                    const float rx = (x1_f + float(opt_ox_v3)) - opt_cx;
                    const float rxn = rx * inv_opt_r;
                    const float rn = rxn * rxn + ryn * ryn;
                    const float br_x = clamp_f(sample_half_c(beta_r_half.data()), 0.0f, 1.0f);
                    const float bb_x = clamp_f(sample_half_c(beta_b_half.data()), 0.0f, 1.0f);
                    float g_mean_here = g_gd;
                    if (br_x < 0.9999f || bb_x < 0.9999f) {
                        auto g_bar_cell_s4=[&](int r,int c){
                            return shared_g_bar.empty()?eval_g_bar(r,c):shared_g_bar[size_t(r)*Wh+c];};
                        if (!h_ge2) {
                            g_mean_here = g_bar_cell_s4(0, 0);
                        } else {
                            const int hr0 = hay.i0, hr1 = std::min(std::max(0, Hh - 1), hr0 + 1);
                            const int hc0 = hax.i0, hc1 = std::min(std::max(0, Wh - 1), hc0 + 1);
                            g_mean_here = hay.f0 * (hax.f0 * g_bar_cell_s4(hr0, hc0) + hax.f1 * g_bar_cell_s4(hr0, hc1)) +
                                          hay.f1 * (hax.f0 * g_bar_cell_s4(hr1, hc0) + hax.f1 * g_bar_cell_s4(hr1, hc1));
                        }
                    }
                    const bool reuse_fl=(out_scale==1 && j.N<=16);
                    float mo_shared[16],fy_shared[16],fx_shared[16];
                    if(reuse_fl)for(int n=0;n<j.N;++n){
                        mo_shared[n]=unit_mw_arr[n]?1.0f:sample_half_c(motion[n].data());
                        fy_shared[n]=has_flow_arr[n]?2.0f*sample_half_c(fy[n].data()):0.0f;
                        fx_shared[n]=has_flow_arr[n]?2.0f*sample_half_c(fx[n].data()):0.0f;
                    }
                    float pil_a_ch[2] = {0.0f, 0.0f}, pil_b_ch[2] = {0.0f, 0.0f};
                    bool has_pil_ch[2] = {false, false};
                    for (int b = 0; b < 2; ++b) {
                        const float anc_diff = sample_half_c(b ? anc_b : anc_r);
                        const float chr_span = sample_half_c(b ? span_b_half.data() : span_r_half.data());
                        const float beta_c = b ? bb_x : br_x;
                        const float g_off_c = (1.0f - beta_c) * g_mean_here;
                        const float wb = b ? j.wb_b : j.wb_r;
                        const float anchor_raw = std::max(0.0f, (beta_c * g_gd + g_off_c + anc_diff) / std::max(1e-4f, wb));
                        const float c_pos = std::max(0.0f, std::max(anchor_raw, g_gd));
                        const float s_scale = std::max(1e-7f, std::max(g_mean_here, c_pos * wb));
                        const float opp_b = clamp_f((chr_span - 0.04f * s_scale) / (0.30f * s_scale), 0.0f, 1.0f);
                        const float tight_mul = (scale_c + 1.05f * opp_b) * (1.0f / 0.55f);
                        const float area_c_norm = tight_mul;
                        const float v_ref = sig0_ref + gain_ref * c_pos;
                        const float nlt_sq = (j.q_chroma_var > 0.0f)
                            ? heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, c_pos) : 0.0f;
                        const float thr_base_wb = (!is_aeb && any_rob)
                            ? (wb * (4.0f * std::sqrt(std::max(0.0f, v_ref + j.q_chroma_var * nlt_sq)) + 0.03f * c_pos)) : 0.0f;
                        const float lca = (b ? j.lca_b_k1 : j.lca_r_k1) + (b ? j.lca_b_k2 : j.lca_r_k2) * rn;
                        const float lca_dy = lca * ry, lca_dx = lca * rx;
                        const uint8_t target_ch = b ? 2 : 0;
                        const int rb_y_par = rb_ry[b], rb_x_par = rb_rx[b];
                        struct FFTapRB{size_t off;float xx,yy,k,pred,stg;};
                        FFTapRB ff_rb[4];int ff_crn=0;
                        const bool ff_chroma_tab=out_scale==1 && rb_y_par>=0 && !j.is_xtrans;
                        const float ff_dxrad=std::ldexp(float(std::max(0,X+j.origin_x-2)),-26);
                        const float ff_dyrad=std::ldexp(float(std::max(0,Y+j.origin_y-2)),-26);
                        if(ff_chroma_tab){
                            int rs=std::max(0,Y-1),xs=std::max(0,X-1);
                            if((rs&1)!=rb_y_par)++rs;
                            if((xs&1)!=rb_x_par)++xs;
                            for(int r=rs;r<=std::min(H-1,Y+2);r+=2)for(int x=xs;x<=std::min(W-1,X+2);x+=2){
                                const float xx=float(x)-x1_f,yy=float(r)-y1_f;
                                const float d=xt_scale*(base_axx*xx*xx+2.f*base_axy*xx*yy+base_ayy*yy*yy);
                                if(d>dlim_c)continue;
                                const float k=weight_exp(.5f*d*tight_mul)+.035f*weight_exp(.5f*d);
                                const size_t off=size_t(r)*W+x;
                                // Keep original interpolator, including boundary arithmetic.
                                const float g=sample_green_out(float(r),float(x));const float pred=beta_c*g+g_off_c;
                                ff_rb[ff_crn++]={off,xx,yy,k,pred,(g>g_sat_lo?sat_taper_slow(g,g_sat_lo,g_sat_ispan):1.f)};
                            }
                        }


                        float S0 = 0.0f, Sx = 0.0f, Sy = 0.0f;
                        float Sxx = 0.0f, Sxy = 0.0f, Syy = 0.0f;
                        float T0 = 0.0f, Tx = 0.0f, Ty = 0.0f;
                        float s0_a = 0.0f, t0_a = 0.0f, s0_b = 0.0f, t0_b = 0.0f;
                        float dmin = std::numeric_limits<float>::infinity();
                        float dmax = -dmin;

                        for (int n = 0; n < j.N; ++n) {
                            const float fw = fw_arr[n];
                            if (fw <= 0.0f) continue;
                            const int fold_n = ((n + 1) >> 1) & 1;
                            const float mw_raw = reuse_fl ? mo_shared[n] : (unit_mw_arr[n] ? 1.0f : sample_half_c(motion[n].data()));
                            const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                            if (mw < 0.01f) continue;

                            const float dy = (reuse_fl ? fy_shared[n] : (has_flow_arr[n] ? 2.0f * sample_half_c(fy[n].data()) : 0.0f))
                                           + lca_dy + ois_arr[n][b * 2];
                            const float dx = (reuse_fl ? fx_shared[n] : (has_flow_arr[n] ? 2.0f * sample_half_c(fx[n].data()) : 0.0f))
                                           + lca_dx + ois_arr[n][b * 2 + 1];
                            const float yt = (float(Y + j.origin_y) + dy) - float(j.origin_y);
                            const float xt = (float(X + j.origin_x) + dx) - float(j.origin_x);
                            if (yt < -0.5f || yt > float(H) - 0.5f || xt < -0.5f || xt > float(W) - 0.5f) continue;

                            const float* f_ptr = frames[n].data();
                            const float sat_lo_n = sat_lo_arr[n], sat_ispan_n = sat_ispan_arr[n];
                            float inv_var_rel = 1.0f;
                            const bool use_rob = rob_arr[n] != 0;
                            float thr_wb = thr_base_wb;
                            if (is_aeb && !j.is_virtual_nd) {
                                const float v_n = rv_arr[n] + sh_arr[n] * c_pos;
                                if (v_ref > 1e-12f && v_n > 1e-12f) {
                                    inv_var_rel = clamp_f(v_ref / v_n, 0.02f, 32.0f);
                                }
                                if (use_rob) thr_wb = wb * (4.0f * std::sqrt(std::max(0.0f, v_n + j.q_chroma_var * nlt_sq)) + 0.03f * c_pos);
                            }
                            if (use_rob && chr_span > 0.0f && mw >= 0.72f * fw) {
                                thr_wb += 1.35f * chr_span * clamp_f((mw / fw - 0.72f) * (1.0f / 0.20f), 0.0f, 1.0f);
                            }

                            const int r_lo = std::max(0, int(std::floor(yt)) - (rad_c - 1));
                            const int r_hi = std::min(H - 1, int(std::floor(yt)) + rad_c);
                            const int c_lo = std::max(0, int(std::floor(xt)) - (rad_c - 1));
                            const int c_hi = std::min(W - 1, int(std::floor(xt)) + rad_c);
                            auto accum_prepared_rb = [&](float xx,float yy,float raw_v,float pred,float st_g,float w_kern) {
                                float st_raw = 1.0f;
                                if (raw_v > sat_lo_n) [[unlikely]] st_raw = sat_taper_slow(raw_v, sat_lo_n, sat_ispan_n);
                                const float v = raw_v * wb;

                                const float dv=v-pred;
                                float rob = 1.0f;
                                if (use_rob && (g_gd < 0.82f * sat0 && raw_v < 0.82f * sat0)) {
                                    const float ad = std::fabs(dv - anc_diff);
                                    if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                }

                                const float w = mw * inv_var_rel * (st_raw * st_g) * rob * w_kern;
                                if (w <= 1e-12f) return;
                                S0 += w; Sx += w * xx; Sy += w * yy;
                                Sxx += w * xx * xx; Sxy += w * xx * yy; Syy += w * yy * yy;
                                T0 += w * dv; Tx += w * xx * dv; Ty += w * yy * dv;
                                if (fold_n == 0) { s0_a += w; t0_a += w * dv; }
                                else             { s0_b += w; t0_b += w * dv; }
                                dmin = std::min(dmin, dv);
                                dmax = std::max(dmax, dv);
                            };
                            auto accum_known_rb=[&](float xx,float yy,float rv,float g,float k){
                                accum_prepared_rb(xx,yy,rv,beta_c*g+g_off_c,
                                    g>g_sat_lo?sat_taper_slow(g,g_sat_lo,g_sat_ispan):1.f,k);
                            };
                            if(ff_chroma_tab && yt==y1_f && xt==x1_f &&
                               (ff_native || ((dx==0.f||std::abs(dx)<ff_dxrad)&&(dy==0.f||std::abs(dy)<ff_dyrad))) &&
                               std::abs(j.origin_x)+W < (1<<23) && std::abs(j.origin_y)+H < (1<<23)){
                                for(int i=0;i<ff_crn;i++){const auto &a=ff_rb[i];accum_prepared_rb(a.xx,a.yy,f_ptr[a.off],a.pred,a.stg,a.k);}
                                continue;
                            }
                            auto accum_rb = [&](int cc, float yy, float gy_src, float raw_v) {
                                const float xx = float(cc) - xt;
                                const float d_base = xt_scale * (base_axx * xx * xx + 2.0f * base_axy * xx * yy + base_ayy * yy * yy);
                                if (d_base > dlim_c) return;
                                const float gx_src = ((float(cc + j.origin_x) - dx) - float(j.origin_x)) * out_s_f;
                                const float g_ref = sample_green_out(gy_src, gx_src);
                                const float w_kern = weight_exp(0.5f * d_base * tight_mul) + 0.035f * weight_exp(0.5f * d_base);
                                accum_known_rb(xx,yy,raw_v,g_ref,w_kern);
                            };
                            if (rb_y_par >= 0) {
                                int rr_start = r_lo;
                                if ((rr_start & 1) != rb_y_par) ++rr_start;
                                int cc_start = c_lo;
                                if ((cc_start & 1) != rb_x_par) ++cc_start;
                                for (int rr = rr_start; rr <= r_hi; rr += 2) {
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    const float yy = float(rr) - yt;
                                    const float gy_src = ((float(rr + j.origin_y) - dy) - float(j.origin_y)) * out_s_f;
                                    for (int cc = cc_start; cc <= c_hi; cc += 2) accum_rb(cc, yy, gy_src, f_row[cc]);
                                }
                            } else {
                                for (int rr = r_lo; rr <= r_hi; ++rr) {
                                    const uint8_t* rcfa = j.cfa6x6[rr % 6];
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    const float yy = float(rr) - yt;
                                    const float gy_src = ((float(rr + j.origin_y) - dy) - float(j.origin_y)) * out_s_f;
                                    for (int cc = c_lo; cc <= c_hi; ++cc) {
                                        const uint8_t ch = is_bayer ? cfa2x2[rr & 1][cc & 1] : rcfa[cc % 6];
                                        if (ch == target_ch) accum_rb(cc, yy, gy_src, f_row[cc]);
                                    }
                                }
                            }
                        }

                        float diff = anc_diff;
                        if (S0 > 1e-8f) {
                            const float inv_s0 = 1.0f / S0;
                            const float nw_diff = T0 * inv_s0;
                            const float mx = Sx * inv_s0, my = Sy * inv_s0;
                            const float F00 = std::max(0.0f, Sxx - Sx * mx);
                            const float F01 = Sxy - Sx * my;
                            const float F11 = std::max(0.0f, Syy - Sy * my);
                            const float tr_f = (F00 + F11) * inv_s0;
                            const float df_f = (F00 - F11) * inv_s0;
                            const float s01 = (2.0f * F01) * inv_s0;
                            const float disc = std::sqrt(std::max(0.0f, df_f * df_f + s01 * s01));
                            const float lam_min = std::max(0.0f, 0.5f * (tr_f - disc));
                            const float phi_c = clamp_f((lam_min * area_c_norm) / 0.14f, 0.0f, 1.0f) *
                                                clamp_f((S0 * area_c_norm) / 1.5f, 0.0f, 1.0f);
                            const float reg = (0.02f * S0) / area_c_norm;
                            const float F00_r = F00 + reg, F11_r = F11 + reg;
                            const float det_r = std::max(1e-12f, F00_r * F11_r - F01 * F01);
                            const float bx = (F11_r * (Tx - mx * T0) - F01 * (Ty - my * T0)) / det_r;
                            const float by = (F00_r * (Ty - my * T0) - F01 * (Tx - mx * T0)) / det_r;
                            const float q_lev = std::max(0.0f,
                                S0 * (F11_r * mx * mx - 2.0f * F01 * mx * my + F00_r * my * my) / det_r);
                            const float lev_cap = (q_lev > 0.35f) ? std::sqrt(0.35f / q_lev) : 1.0f;
                            const float alpha_ll = phi_c * lev_cap;
                            const float d_ll = clamp_f(nw_diff - alpha_ll * (bx * mx + by * my), dmin, dmax);
                            const float cov_w = clamp_f(S0 / 0.35f, 0.0f, 1.0f);
                            diff = cov_w * d_ll + (1.0f - cov_w) * anc_diff;
                        }
                        float hl_mul = 1.0f;
                        if (j.glint_desat && g_here > 0.82f * sat0 && diff > 0.0f) {
                            const float tg = clamp_f((g_here - 0.82f * sat0) / std::max(1e-5f, 0.16f * sat0), 0.0f, 1.0f);
                            hl_mul *= 1.0f - tg * tg * (3.0f - 2.0f * tg);
                        }
                        const float peak = std::max(g_here, anchor_raw);
                        if (peak > hl_lim) {
                            const float t = clamp_f((peak - hl_lim) / 0.14f, 0.0f, 1.0f);
                            hl_mul *= (1.0f - t) * (1.0f - t);
                        }
                        diff *= hl_mul;
                        if (emit_gc2s_pilots && S0 > 1e-6f && s0_a > 0.05f * S0 && s0_b > 0.05f * S0) {
                            pil_a_ch[b] = clamp_f(t0_a / s0_a, dmin, dmax) * hl_mul;
                            pil_b_ch[b] = clamp_f(t0_b / s0_b, dmin, dmax) * hl_mul;
                            has_pil_ch[b] = true;
                        }
                        (b ? blue : red)[size_t(Y) * W + X] = diff;
                    }
                    if (emit_gc2s_pilots && has_pil_ch[0] && has_pil_ch[1]) {
                        const size_t idx_c = size_t(Y) * W + X;
                        pilA_1x[idx_c] = heraw_gc2s::pack_f16x2(pil_a_ch[0], pil_a_ch[1]);
                        pilB_1x[idx_c] = heraw_gc2s::pack_f16x2(pil_b_ch[0], pil_b_ch[1]);
                    }
                }
            }
        }
    }, 16);
    sc.anc_r.release();
    sc.anc_b.release();

    if (j.on_stage4_done) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        j.on_stage4_done(j.out_eta_eff, seconds, j.out_device_label);
    }
    cost_mark(2);

    // 3. M4.1 + M4.2: 16 KB Exact-Integral NLT-VST + 64x64 Overlap-Add 2D FFT 4-Octave SURE
    heraw_gpu::Stage45GpuJob j5 = j;
    if (j5.global_mean_g < 0.0) {
        double m1 = 0.0;
        const size_t ntot = size_t(H_out) * W_out;
        for (size_t i = 0; i < ntot; i += 16) m1 += std::max(0.0f, green[i]);
        j5.global_mean_g = m1 / double((ntot + 15) / 16);
    }
    double sig2 = 0.0, gain = 0.0;
    heraw_gpu::gpu_stage5_gat_params(j5, j.out_eta_eff, sig2, gain);
    const double eta_q = (j.q_luma_var > 0.0f)
        ? (j.out_eta_eff + double(j.q_corr_gain) * std::max(0.0, 1.0 - j.out_eta_eff))
        : 0.0;

    float min_g = 0.0f, max_g = 1.0f;
    if (j.has_global_g_range) {
        min_g = j.global_min_g;
        max_g = j.global_max_g;
    } else {
        min_g = green[0]; max_g = green[0];
        for (size_t i = 0; i < size_t(H_out) * W_out; i += 8) {
            const float v = green[i];
            min_g = std::min(min_g, v);
            max_g = std::max(max_g, v);
        }
    }

    const bool has_luma_noise = (sig2 + gain * std::max(0.0, j5.global_mean_g)) > 1e-20;
    if (j.denoise_strength > 1e-4f && has_luma_noise) {
        constexpr int B_BANDS = 16;
        constexpr int LUT_N = 256;
        const int full_H_out = std::max(1, ((j.full_H1 > 0) ? j.full_H1 : j.H1) * out_scale);
        const int origin_out_y = j.origin_y * out_scale;
        const int origin_out_x = j.origin_x * out_scale;
        const int phase_y = origin_out_y & 31;
        const int phase_x = origin_out_x & 31;
        const float sig0_total_mean = std::max(1e-16f, float(sig2));
        const float sig0_sd = std::sqrt(sig0_total_mean);
        const float span_g_lut = std::max(1e-6f, max_g - min_g);
        const float u_min = std::max(std::min(min_g, 0.0f), -6.0f * sig0_sd) - 4.0f * sig0_sd;
        const float u_max = (j.q_luma_var > 0.0f)
            ? std::max(1.05f, max_g + 0.05f)
            : std::max(1e-5f, std::max(0.0f, max_g) + 0.10f * span_g_lut);
        const float du = (u_max - u_min) / float(LUT_N - 1);
        const float inv_du = 1.0f / du;

        std::array<std::array<float, LUT_N>, B_BANDS> vst_fwd{};
        std::array<std::array<float, LUT_N>, B_BANDS> vst_inv{};
        std::array<std::array<float, LUT_N>, B_BANDS> dsig2_du{};
        std::array<float, B_BANDS> slope_lo{}, slope_hi{}, z_min_b{}, z_max_b{}, inv_dz_b{};

        auto eval_nlt_s = [&](float u) -> float {
            const float x = clamp_f(u, 0.0f, 1.0f);
            if (j.nlt_slope_lut256) {
                const float f = x * 255.0f;
                const int idx = std::min(254, int(f));
                const float t = f - float(idx);
                return j.nlt_slope_lut256[idx] + t * (j.nlt_slope_lut256[idx + 1] - j.nlt_slope_lut256[idx]);
            }
            return std::sqrt(heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, x));
        };

        const float sig0_pg_scaled = float(j.pg_sig0_sq * j.out_eta_eff);
        const float gain_pg_scaled = float(j.pg_gain * j.out_eta_eff);
        for (int b = 0; b < B_BANDS; ++b) {
            float q_row_val = j.q_luma_var;
            if (j.qvar_luma_row && j.qvar_rows > 0) {
                const int yr0 = (b * j.qvar_rows) / B_BANDS;
                const int yr1 = std::max(yr0 + 1, ((b + 1) * j.qvar_rows) / B_BANDS);
                double qs = 0.0;
                for (int yr = yr0; yr < yr1; ++yr) qs += j.qvar_luma_row[yr];
                q_row_val = float(qs / double(yr1 - yr0));
            }
            auto var_u = [&](double u) -> double {
                const double up = std::max(0.0, u);
                const float ns = eval_nlt_s(float(up));
                const double v = double(sig0_pg_scaled) + double(gain_pg_scaled) * up
                               + eta_q * double(q_row_val) * double(ns) * double(ns);
                return std::max(1e-18, v);
            };

            vst_fwd[b][0] = 0.0f;
            static constexpr double qp[4] = {0.06943184, 0.33000948, 0.66999052, 0.93056816};
            static constexpr double qw[4] = {0.17392742, 0.32607258, 0.32607258, 0.17392742};
            double acc_t = 0.0;
            for (int k = 1; k < LUT_N; ++k) {
                const double u0 = double(u_min) + double(k - 1) * double(du);
                double seg = 0.0;
                for (int q = 0; q < 4; ++q) {
                    seg += qw[q] / std::sqrt(var_u(u0 + qp[q] * double(du)));
                }
                acc_t += seg * double(du);
                vst_fwd[b][k] = float(acc_t);
            }
            for (int k = 0; k < LUT_N; ++k) {
                const double uk = double(u_min) + double(k) * double(du);
                if (uk <= 0.0) {
                    dsig2_du[b][k] = 0.0f;
                } else {
                    const double hh = std::max(1e-9, 1e-3 * double(du));
                    const double vm = var_u(std::max(0.0, uk - hh));
                    const double vp = var_u(uk + hh);
                    dsig2_du[b][k] = float(std::max(0.0, (vp - vm) / (2.0 * hh + (uk < hh ? uk - hh : 0.0))));
                }
            }
            slope_lo[b] = float(1.0 / std::sqrt(var_u(double(u_min))));
            slope_hi[b] = float(1.0 / std::sqrt(var_u(double(u_max))));
            const float zmin = vst_fwd[b][0];
            const float zmax = std::max(zmin + 1e-6f, vst_fwd[b][LUT_N - 1]);
            z_min_b[b] = zmin;
            z_max_b[b] = zmax;
            inv_dz_b[b] = float(LUT_N - 1) / (zmax - zmin);
            int cur_k = 0;
            for (int jz = 0; jz < LUT_N; ++jz) {
                const float zt = zmin + (zmax - zmin) * float(jz) / float(LUT_N - 1);
                while (cur_k + 2 < LUT_N && vst_fwd[b][cur_k + 1] < zt) ++cur_k;
                const float z0 = vst_fwd[b][cur_k];
                const float z1 = vst_fwd[b][cur_k + 1];
                const float frac = (z1 > z0 + 1e-12f) ? clamp_f((zt - z0) / (z1 - z0), 0.0f, 1.0f) : 0.0f;
                vst_inv[b][jz] = u_min + (float(cur_k) + frac) * du;
            }
        }

        sc.z.resize(size_t(H_out) * W_out);
        float* z = sc.z.data();
        parallel_for_rows(H_out, nt, [&](int y0, int y1, int) {
            for (int y = y0; y < y1; ++y) {
                const int b = clamp_i(((y + origin_out_y) * B_BANDS) / full_H_out, 0, B_BANDS - 1);
                const float* fwd = vst_fwd[b].data();
                const float slo = slope_lo[b], shi = slope_hi[b], zmax = z_max_b[b];
                const float* grow = green + size_t(y) * W_out;
                float* zrow = z + size_t(y) * W_out;
                for (int x = 0; x < W_out; ++x) {
                    const float u = grow[x];
                    if (u <= u_min) {
                        zrow[x] = (u - u_min) * slo;
                    } else if (u >= u_max) {
                        zrow[x] = zmax + (u - u_max) * shi;
                    } else {
                        const float f = (u - u_min) * inv_du;
                        const int idx = std::min(LUT_N - 2, int(f));
                        const float t = f - float(idx);
                        zrow[x] = fwd[idx] + t * (fwd[idx + 1] - fwd[idx]);
                    }
                }
            }
        });

        // M4.2: 64x64 Overlap-Add Sine-Windowed 2D Radix-2 FFT 4-Octave SURE
        sc.den.resize(size_t(H_out) * W_out);
        float* den = sc.den.data();
        std::fill_n(den, size_t(H_out) * W_out, 0.0f);

        const int nr_t = (H_out + phase_y + 63) / 32;
        const int nc_t = (W_out + phase_x + 63) / 32;
        sc.variance.resize(size_t(nr_t) * nc_t);
        float* tile_dv = sc.variance.data();
        std::fill_n(tile_dv, size_t(nr_t) * nc_t, 0.0f);
        float walsh_hi_mul = 1.0f;
        if (j.walsh16_norm) {
            const float w0 = std::max(0.25f, j.walsh16_norm[0]);
            double hi_s = 0.0;
            for (int k = 8; k < 16; ++k) hi_s += j.walsh16_norm[k] / w0;
            const float q_mid = j.q_luma_var * heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, 0.18f);
            const float pg_m = float(j.pg_sig0_sq + j.pg_gain * 0.18);
            const float fq = q_mid / (pg_m + q_mid + 1e-10f);
            walsh_hi_mul = (1.0f - fq) + fq * clamp_f(float(hi_s / 8.0), 0.7f, 1.8f);
        }
        const float str2 = j.denoise_strength * j.denoise_strength;
        const float oct_mul[4] = {
            str2 * j.dct_scale_mul[0],
            str2 * j.dct_scale_mul[1],
            str2 * j.dct_scale_mul[2],
            str2 * 0.5f * (j.dct_scale_mul[3] + j.dct_scale_mul[4]) * walsh_hi_mul
        };

        const auto& tw = detail_v3::twiddle64();
        const auto& omap = detail_v3::v3_octave_map64();
        const float* psi = (out_scale == 2) ? omap.psi_2x : omap.psi_1x;
        const float eps_w = clamp_f(0.10f / std::max(0.75f, j.denoise_strength), 0.04f, 0.15f);
        float g_floor_tbl[4096]{};
        for (int k = 1; k < 4096; ++k) {
            g_floor_tbl[k] = clamp_f(eps_w / std::sqrt(psi[k]), 0.04f, 0.36f);
        }
        const float inv_mean_eta = float(1.0 / std::max(1e-4, j.out_eta_eff));
        const int inv_out_s = (out_scale == 2) ? 1 : 0;

        struct alignas(64) FftWork {
            float re[4096]{};
            float im[4096]{};
            float col_re[64]{};
            float col_im[64]{};
            std::vector<float> oct3_pow;
            FftWork() { oct3_pow.reserve(900); }
        };
        std::vector<FftWork> tls_fft((size_t)nt);

        for (int color = 0; color < 4; ++color) {
            const int c_r = color >> 1;
            const int c_c = color & 1;
            const int ntr_c = (nr_t - c_r + 1) / 2;
            const int ntc_c = (nc_t - c_c + 1) / 2;
            if (ntr_c <= 0 || ntc_c <= 0) continue;
            parallel_for_rows(ntr_c * ntc_c, nt, [&](int t0, int t1, int tid) {
                FftWork& w = tls_fft[tid];
                float* fre = w.re;
                float* fim = w.im;
                float* cre = w.col_re;
                float* cim = w.col_im;
                for (int idx = t0; idx < t1; ++idx) {
                    const int tr = (idx / ntc_c) * 2 + c_r;
                    const int tc = (idx % ntc_c) * 2 + c_c;
                    const int py = tr * 32 - 32 - phase_y;
                    const int px = tc * 32 - 32 - phase_x;

                    const int cy1 = clamp_i((py + 32) >> (1 + inv_out_s), 0, std::max(0, Hh - 1));
                    const int cx1 = clamp_i((px + 32) >> (1 + inv_out_s), 0, std::max(0, Wh - 1));
                    const float boost = j.snr_boost_half ? j.snr_boost_half[size_t(cy1) * std::max(1, Wh) + cx1] : 1.0f;
                    float eta_ratio = 1.0f;
                    {
                        const int ey = clamp_i((py + 32) >> eta_shift, 0, eta_h - 1);
                        const int ex = clamp_i((px + 32) >> eta_shift, 0, eta_w - 1);
                        const float el = local_eta_q[size_t(ey) * eta_w + ex];
                        if (el >= 0.0f) eta_ratio = clamp_f(el * inv_mean_eta, 0.25f, 3.0f);
                    }
                    const float nu_ana = 1024.0f * eta_ratio * boost * boost;

                    // COLA-weighted patch mean prevents DC sidelobe leakage into low octaves
                    double sum_wz = 0.0;
                    for (int r = 0; r < 64; ++r) {
                        const int ry = detail_v3::reflect_coord(py + r, H_out);
                        const float wy2 = tw.sin_win[r] * tw.sin_win[r];
                        const float* sr = z + size_t(ry) * W_out;
                        double row_s = 0.0;
                        for (int c = 0; c < 64; ++c) {
                            const int rx = detail_v3::reflect_coord(px + c, W_out);
                            const float wc = tw.sin_win[c];
                            row_s += double(wc * wc) * double(sr[rx]);
                        }
                        sum_wz += double(wy2) * row_s;
                    }
                    const float mu_p = float(sum_wz * (1.0 / 1024.0));

                    // Load zero-mean windowed patch & pack pairs of real rows (2r, 2r+1)
                    for (int r = 0; r < 64; r += 2) {
                        const int ry0 = detail_v3::reflect_coord(py + r, H_out);
                        const int ry1 = detail_v3::reflect_coord(py + r + 1, H_out);
                        const float wy0 = tw.sin_win[r];
                        const float wy1 = tw.sin_win[r + 1];
                        const float* sr0 = z + size_t(ry0) * W_out;
                        const float* sr1 = z + size_t(ry1) * W_out;
                        float row_re[64], row_im[64];
                        for (int c = 0; c < 64; ++c) {
                            const int rx = detail_v3::reflect_coord(px + c, W_out);
                            const float wc = tw.sin_win[c];
                            row_re[c] = (wy0 * wc) * (sr0[rx] - mu_p);
                            row_im[c] = (wy1 * wc) * (sr1[rx] - mu_p);
                        }
                        detail_v3::fft64_complex(row_re, row_im, false);
                        float* dr0_re = fre + size_t(r) * 64;
                        float* dr0_im = fim + size_t(r) * 64;
                        float* dr1_re = dr0_re + 64;
                        float* dr1_im = dr0_im + 64;
                        dr0_re[0] = row_re[0]; dr0_im[0] = 0.0f;
                        dr1_re[0] = row_im[0]; dr1_im[0] = 0.0f;
                        for (int k = 1; k < 64; ++k) {
                            const int kc = 64 - k;
                            dr0_re[k] = 0.5f * (row_re[k] + row_re[kc]);
                            dr0_im[k] = 0.5f * (row_im[k] - row_im[kc]);
                            dr1_re[k] = 0.5f * (row_im[k] + row_im[kc]);
                            dr1_im[k] = 0.5f * (row_re[kc] - row_re[k]);
                        }
                    }

                    // Column forward FFTs
                    for (int kx = 0; kx < 64; ++kx) {
                        for (int ky = 0; ky < 64; ++ky) {
                            cre[ky] = fre[size_t(ky) * 64 + kx];
                            cim[ky] = fim[size_t(ky) * 64 + kx];
                        }
                        detail_v3::fft64_complex(cre, cim, false);
                        for (int ky = 0; ky < 64; ++ky) {
                            fre[size_t(ky) * 64 + kx] = cre[ky];
                            fim[size_t(ky) * 64 + kx] = cim[ky];
                        }
                    }

                    // Parseval-whitened 4-octave radial energy + empirical HF tracking
                    double oct_Ew[4] = {};
                    w.oct3_pow.clear();
                    for (int k = 1; k < 4096; ++k) {
                        const float pw = (fre[k] * fre[k] + fim[k] * fim[k]) / psi[k];
                        const uint8_t o = omap.oct[k];
                        oct_Ew[o] += double(pw);
                        if (o == 3 && (k & 3) == 0) w.oct3_pow.push_back(pw);
                    }
                    float nu_eff = nu_ana;
                    if (!w.oct3_pow.empty()) {
                        const size_t mid = w.oct3_pow.size() / 2;
                        std::nth_element(w.oct3_pow.begin(), w.oct3_pow.begin() + mid, w.oct3_pow.end());
                        const float nu_emp = clamp_f(w.oct3_pow[mid] / 0.6931472f, 0.5f * nu_ana, 2.0f * nu_ana);
                        nu_eff = 0.65f * nu_ana + 0.35f * nu_emp;
                    }
                    float g_oct[4];
                    for (int o = 0; o < 4; ++o) {
                        const float thr_o = nu_eff * oct_mul[o];
                        const float M_dof = std::max(1.0f, float(omap.counts[o]) - 2.0f);
                        g_oct[o] = clamp_f(1.0f - (M_dof * thr_o) / std::max(1e-12f, float(oct_Ew[o])), 0.0f, 1.0f);
                    }
                    fre[0] *= g_oct[0];
                    fim[0] *= g_oct[0];
                    double keep_sum = double(g_oct[0]) * double(g_oct[0]);
                    for (int k = 1; k < 4096; ++k) {
                        const uint8_t o = omap.oct[k];
                        const float p = fre[k] * fre[k] + fim[k] * fim[k];
                        const float nu_k = nu_eff * oct_mul[o] * psi[k];
                        const float g_spike = std::max(0.0f, p - 2.4f * nu_k) / (p + 1e-12f);
                        const float gk = std::max(g_floor_tbl[k], std::max(g_oct[o], g_spike));
                        fre[k] *= gk;
                        fim[k] *= gk;
                        keep_sum += double(gk * gk) * double(psi[k]);
                    }
                    const float rho_keep = clamp_f(float(keep_sum * (1.0 / 4096.0)), 0.0f, 1.0f);
                    tile_dv[size_t(tr) * nc_t + tc] = clamp_f(eta_ratio * (1.0f - rho_keep), 0.0f, eta_ratio);

                    // Column inverse FFTs
                    for (int kx = 0; kx < 64; ++kx) {
                        for (int ky = 0; ky < 64; ++ky) {
                            cre[ky] = fre[size_t(ky) * 64 + kx];
                            cim[ky] = fim[size_t(ky) * 64 + kx];
                        }
                        detail_v3::fft64_complex(cre, cim, true);
                        for (int ky = 0; ky < 64; ++ky) {
                            fre[size_t(ky) * 64 + kx] = cre[ky];
                            fim[size_t(ky) * 64 + kx] = cim[ky];
                        }
                    }

                    // Row inverse FFTs paired + sine synthesis window overlap-add with mu_p restore
                    const int r_beg = std::max(0, -py);
                    const int r_end = std::min(64, H_out - py);
                    const int c_beg = std::max(0, -px);
                    const int c_end = std::min(64, W_out - px);
                    constexpr float inv_n2 = 1.0f / 4096.0f;
                    for (int r = 0; r < 64; r += 2) {
                        if (r + 1 < r_beg || r >= r_end) continue;
                        const float* sr0_re = fre + size_t(r) * 64;
                        const float* sr0_im = fim + size_t(r) * 64;
                        const float* sr1_re = sr0_re + 64;
                        const float* sr1_im = sr0_im + 64;
                        float row_re[64], row_im[64];
                        for (int k = 0; k < 64; ++k) {
                            row_re[k] = sr0_re[k] - sr1_im[k];
                            row_im[k] = sr0_im[k] + sr1_re[k];
                        }
                        detail_v3::fft64_complex(row_re, row_im, true);
                        const float wy0 = tw.sin_win[r];
                        const float wy1 = tw.sin_win[r + 1];
                        if (r >= r_beg && r < r_end) {
                            float* drow = den + size_t(py + r) * W_out;
                            for (int c = c_beg; c < c_end; ++c) {
                                const float w0c = wy0 * tw.sin_win[c];
                                drow[px + c] += w0c * (inv_n2 * row_re[c] + w0c * mu_p);
                            }
                        }
                        if (r + 1 >= r_beg && r + 1 < r_end) {
                            float* drow = den + size_t(py + r + 1) * W_out;
                            for (int c = c_beg; c < c_end; ++c) {
                                const float w1c = wy1 * tw.sin_win[c];
                                drow[px + c] += w1c * (inv_n2 * row_im[c] + w1c * mu_p);
                            }
                        }
                    }
                }
            });
        }

        // Analytic Parseval VST variance de-biasing via bilinear interpolation over tile_dv
        parallel_for_rows(H_out, nt, [&](int y0, int y1, int) {
            for (int y = y0; y < y1; ++y) {
                const int b = clamp_i(((y + origin_out_y) * B_BANDS) / full_H_out, 0, B_BANDS - 1);
                const float* inv_lut = vst_inv[b].data();
                const float* dsig2 = dsig2_du[b].data();
                const float zmin = z_min_b[b], zmax = z_max_b[b], idz = inv_dz_b[b];
                const float inv_slo = 1.0f / std::max(1e-12f, slope_lo[b]);
                const float inv_shi = 1.0f / std::max(1e-12f, slope_hi[b]);

                const float* zm = z + size_t(clamp_i(y - 1, 0, H_out - 1)) * W_out;
                const float* z0 = z + size_t(y) * W_out;
                const float* zp = z + size_t(clamp_i(y + 1, 0, H_out - 1)) * W_out;
                const float* dn = den + size_t(y) * W_out;
                const float ty = clamp_f(float(y + phase_y) * (1.0f / 32.0f), 0.0f, float(nr_t - 1));
                const int ty0 = int(ty), ty1 = std::min(nr_t - 1, ty0 + 1);
                const float fty = ty - float(ty0);
                const float* dvr0 = tile_dv + size_t(ty0) * nc_t;
                const float* dvr1 = tile_dv + size_t(ty1) * nc_t;
                float* gr = green + size_t(y) * W_out;

                for (int x = 0; x < W_out; ++x) {
                    const int xm = clamp_i(x - 1, 0, W_out - 1), xp = clamp_i(x + 1, 0, W_out - 1);
                    const float lo = std::min({zm[xm], zm[x], zm[xp], z0[xm], z0[x], z0[xp], zp[xm], zp[x], zp[xp]});
                    const float hi = std::max({zm[xm], zm[x], zm[xp], z0[xm], z0[x], z0[xp], zp[xm], zp[x], zp[xp]});
                    const float zv = clamp_f(dn[x], lo, hi);
                    float u_est = 0.0f;
                    if (zv <= zmin) {
                        u_est = u_min + (zv - zmin) * inv_slo;
                    } else if (zv >= zmax) {
                        u_est = u_max + (zv - zmax) * inv_shi;
                    } else {
                        const float f = (zv - zmin) * idz;
                        const int idx = std::min(LUT_N - 2, int(f));
                        const float t = f - float(idx);
                        u_est = inv_lut[idx] + t * (inv_lut[idx + 1] - inv_lut[idx]);
                    }
                    if (u_est > u_min && u_est < u_max) {
                        const float fu = (u_est - u_min) * inv_du;
                        const int uidx = std::min(LUT_N - 2, std::max(0, int(fu)));
                        const float ut = fu - float(uidx);
                        const float ds2 = dsig2[uidx] + ut * (dsig2[uidx + 1] - dsig2[uidx]);
                        const float tx = clamp_f(float(x + phase_x) * (1.0f / 32.0f), 0.0f, float(nc_t - 1));
                        const int tx0 = int(tx), tx1 = std::min(nc_t - 1, tx0 + 1);
                        const float ftx = tx - float(tx0);
                        const float dv_z = (1.0f - fty) * ((1.0f - ftx) * dvr0[tx0] + ftx * dvr0[tx1]) +
                                           fty * ((1.0f - ftx) * dvr1[tx0] + ftx * dvr1[tx1]);
                        u_est += 0.25f * ds2 * dv_z;
                    }
                    gr[x] = u_est;
                }
            }
        });
        sc.z.release();
        sc.den.release();
        sc.variance.release();
    }

    double mean = 0.0;
    if (j.global_mean_g >= 0.0) {
        mean = j.global_mean_g;
    } else {
        const size_t n_out = size_t(H_out) * W_out;
        for (size_t i = 0; i < n_out; i += 16) mean += std::max(0.0f, green[i]);
        mean /= double((n_out + 15) / 16);
    }
    cost_mark(3);

    // 4. M4.3: 3-Level Coarse Pyramid Strictly Odd-Symmetric Luma-Edge-Stopped Huber Chroma (1x sensor grid)
    const float sigma_c_base = heraw_gpu::gpu_stage5_chroma_sigma(j, j.out_eta_eff, mean);
    if (j.chroma_denoise > 1e-4f && sigma_c_base > 1e-9f) {
        std::vector<float> g_chroma_1x;
        const float* gc_ptr = green;
        if (out_scale == 2) {
            g_chroma_1x.resize(n_chroma);
            parallel_for_rows(H, nt, [&](int y0, int y1, int) {
                for (int y = y0; y < y1; ++y) {
                    const float* gs = green + size_t(2 * y) * W_out;
                    float* gd = g_chroma_1x.data() + size_t(y) * W;
                    for (int x = 0; x < W; ++x) gd[x] = gs[size_t(2 * x)];
                }
            });
            gc_ptr = g_chroma_1x.data();
        }
        sc.mr.resize(n_chroma);
        sc.mb.resize(n_chroma);
        const float imp_thr = 4.0f * sigma_c_base + 0.01f * float(std::max(1e-7, mean));
        parallel_for_rows(H, nt, [&](int y0, int y1, int) {
            for (int y = y0; y < y1; ++y) {
                const int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
                const int ys[3] = {ym, y, yp};
                float* dr_out = sc.mr.data() + size_t(y) * W;
                float* db_out = sc.mb.data() + size_t(y) * W;
                for (int x = 0; x < W; ++x) {
                    const int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
                    const int xs[3] = {xm, x, xp};
                    float r_mn = 1e30f, r_mx = -1e30f, b_mn = 1e30f, b_mx = -1e30f;
                    for (int dy = 0; dy < 3; ++dy) {
                        const size_t ro = size_t(ys[dy]) * W;
                        for (int dx = 0; dx < 3; ++dx) {
                            if (dy == 1 && dx == 1) continue;
                            const float rv = red[ro + xs[dx]], bv = blue[ro + xs[dx]];
                            r_mn = std::min(r_mn, rv); r_mx = std::max(r_mx, rv);
                            b_mn = std::min(b_mn, bv); b_mx = std::max(b_mx, bv);
                        }
                    }
                    const float vr = red[size_t(y) * W + x], vb = blue[size_t(y) * W + x];
                    const float tol_r = imp_thr + 0.55f * std::max(0.0f, r_mx - r_mn);
                    const float tol_b = imp_thr + 0.55f * std::max(0.0f, b_mx - b_mn);
                    dr_out[x] = (r_mx >= r_mn) ? clamp_f(vr, r_mn - tol_r, r_mx + tol_r) : vr;
                    db_out[x] = (b_mx >= b_mn) ? clamp_f(vb, b_mn - tol_b, b_mx + tol_b) : vb;
                }
            }
        });
        std::swap(sc.red, sc.mr); std::swap(sc.blue, sc.mb);
        red = sc.red.data(); blue = sc.blue.data();
        if (j.glint_desat) {
            float* bg = sc.mr.data();
            sep_gaussian_2d(gc_ptr, bg, H, W, 2.0f, nt);
            const float inv_wbr_gd = 1.0f / std::max(1e-4f, j.wb_r);
            const float inv_wbb_gd = 1.0f / std::max(1e-4f, j.wb_b);
            parallel_for_rows(H, nt, [&](int y0, int y1, int) {
                for (size_t i = size_t(y0) * W; i < size_t(y1) * W; ++i) {
                    const float spike_g = std::max(0.0f, gc_ptr[i] - bg[i]);
                    const float excess = spike_g > 0.015f ? (spike_g + 0.35f * std::max(0.0f, std::max(red[i], blue[i]))) : 0.0f;
                    const float peak = std::max(gc_ptr[i], std::max((gc_ptr[i] + red[i]) * inv_wbr_gd, (gc_ptr[i] + blue[i]) * inv_wbb_gd));
                    const float ds = std::max(clamp_f((excess - 0.045f) / 0.12f, 0.0f, 0.92f),
                                              clamp_f((peak - 0.94f) / 0.10f, 0.0f, 0.85f));
                    red[i] *= 1.0f - ds;
                    blue[i] *= 1.0f - ds;
                }
            });
        }
        sc.mr.release();
        sc.mb.release();

        float cov_lut_544[heraw_gpu::v3_host::kStage5bCovTableFloats] = {};
        heraw_gpu::v3_host::build_v3_stage5b_cov_table(j, j.out_eta_eff, cov_lut_544);

        std::vector<float> guide_half_f4(std::max<size_t>(1, size_t(Hh) * Wh) * 4, 0.0f);
        parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
            const float kw3[3] = {0.25f, 0.50f, 0.25f};
            const float scale_pg = cov_lut_544[432];
            const float scale_q = cov_lut_544[433];
            for (int hr = r0; hr < r1; ++hr) {
                const int rm = std::max(0, hr - 1), rp = std::min(std::max(0, Hh - 1), hr + 1);
                const int rs[3] = {rm, hr, rp};
                for (int hc = 0; hc < Wh; ++hc) {
                    const int cm = std::max(0, hc - 1), cp = std::min(std::max(0, Wh - 1), hc + 1);
                    const int cs[3] = {cm, hc, cp};
                    float gm = 0.0f;
                    for (int dy = 0; dy < 3; ++dy) {
                        const float* gr_h = j.g_guide + size_t(rs[dy]) * std::max(1, Wh);
                        gm += kw3[dy] * (kw3[0] * gr_h[cs[0]] + kw3[1] * gr_h[cs[1]] + kw3[2] * gr_h[cs[2]]);
                    }
                    const size_t hi = size_t(hr) * Wh + hc;
                    const float br = clamp_f(heraw_stage5b::round_f16_to_f32(beta_r_half[hi]), 0.0f, 1.0f);
                    const float bb = clamp_f(heraw_stage5b::round_f16_to_f32(beta_b_half[hi]), 0.0f, 1.0f);
                    const float g_pos = std::max(0.0f, j.g_guide[hi]);
                    const float nlt2 = heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, g_pos);
                    const float vloc = std::max(0.0f, scale_pg * (sig0_ref + gain_ref * g_pos) + scale_q * nlt2);
                    guide_half_f4[4 * hi + 0] = gm;
                    guide_half_f4[4 * hi + 1] = br;
                    guide_half_f4[4 * hi + 2] = bb;
                    guide_half_f4[4 * hi + 3] = vloc;
                }
            }
        });

        heraw_gpu::ensure_v3_global_chroma_stats(j);
        const float edge_base = heraw_gpu::compute_v3_gc2s_edge_base(j, mean, sigma_c_base);

        if (j.chroma_pyr_levels >= 5) {
            const size_t gc_bytes = heraw_gc2s::run_gc2s_stage5b_cpu(
                H, W, Hh, Wh, red, blue,
                emit_gc2s_pilots ? pilA_1x.data() : nullptr,
                emit_gc2s_pilots ? pilB_1x.data() : nullptr,
                gc_ptr, guide_half_f4.data(), cov_lut_544, edge_base, sigma_c_base,
                [&](int rows, auto&& fn) { parallel_for_rows(rows, nt, fn); },
                j.global_kr_neutral, j.global_kb_neutral, !j.is_astro
            );
            j.out_gc2s_logical_bytes = gc_bytes;
            j.out_gc2s_net_new_bytes = gc_bytes;
            pilA_1x.clear(); pilA_1x.shrink_to_fit();
            pilB_1x.clear(); pilB_1x.shrink_to_fit();
            g_chroma_1x.clear(); g_chroma_1x.shrink_to_fit();
        } else {
            constexpr int L = 3; // total L+1 Gaussian levels on 1x chroma grid
            std::vector<int> lh(L + 1), lw(L + 1);
            std::vector<std::vector<float>> g_pyr(L + 1), r_lap(L + 1), b_lap(L + 1);
            lh[0] = H; lw[0] = W;
            g_pyr[0].assign(gc_ptr, gc_ptr + n_chroma);
            g_chroma_1x.clear(); g_chroma_1x.shrink_to_fit();
            std::vector<float> r_cur(red, red + n_chroma), b_cur(blue, blue + n_chroma);
            for (int lv = 0; lv < L; ++lv) {
                lh[lv + 1] = std::max(1, (lh[lv] + 1) / 2);
                lw[lv + 1] = std::max(1, (lw[lv] + 1) / 2);
                g_pyr[lv + 1] = detail_v3::v3_downsample2(g_pyr[lv].data(), lh[lv], lw[lv], nt);
                auto r_next = detail_v3::v3_downsample2(r_cur.data(), lh[lv], lw[lv], nt);
                auto b_next = detail_v3::v3_downsample2(b_cur.data(), lh[lv], lw[lv], nt);
                std::vector<float> r_up(r_cur.size()), b_up(b_cur.size());
                detail_v3::v3_upsample2_bilerp(r_next.data(), lh[lv + 1], lw[lv + 1], r_up.data(), lh[lv], lw[lv], nt);
                detail_v3::v3_upsample2_bilerp(b_next.data(), lh[lv + 1], lw[lv + 1], b_up.data(), lh[lv], lw[lv], nt);
                r_lap[lv].resize(r_cur.size());
                b_lap[lv].resize(b_cur.size());
                const size_t sz = r_cur.size();
                parallel_for_rows(lh[lv], nt, [&](int y0, int y1, int) {
                    const size_t i0 = size_t(y0) * lw[lv];
                    const size_t i1 = size_t(y1) * lw[lv];
                    for (size_t i = i0; i < i1 && i < sz; ++i) {
                        r_lap[lv][i] = r_cur[i] - r_up[i];
                        b_lap[lv][i] = b_cur[i] - b_up[i];
                    }
                });
                r_cur = std::move(r_next);
                b_cur = std::move(b_next);
            }
            r_lap[L] = std::move(r_cur);
            b_lap[L] = std::move(b_cur);

            std::vector<float> drb_interleaved;
            for (int lv = L; lv >= 0; --lv) {
                const int ch_h = lh[lv], ch_w = lw[lv];
                if (ch_h < 2 || ch_w < 2) continue;
                const size_t n_lv = size_t(ch_h) * ch_w;
                drb_interleaved.resize(n_lv * 2);
                parallel_for_rows(ch_h, nt, [&](int y0, int y1, int) {
                    for (size_t i = size_t(y0) * ch_w; i < size_t(y1) * ch_w; ++i) {
                        drb_interleaved[2 * i + 0] = r_lap[lv][i];
                        drb_interleaved[2 * i + 1] = b_lap[lv][i];
                    }
                });
                const float edge_lv = std::max(1e-7f, edge_base * std::pow(0.85f, float(lv)));
                heraw_stage5b::PC_V3OddHuberV2 pcoh{};
                pcoh.H = ch_h;
                pcoh.W = ch_w;
                pcoh.Hh = Hh;
                pcoh.Wh = Wh;
                pcoh.lv = lv;
                pcoh.apply_zero_shrink = (lv < L) ? 1 : 0;
                pcoh.parity_mode = 0;
                pcoh.flags = 1;
                pcoh.rank_rel = 1.0e-6f;
                pcoh.hub1 = 1.96f;
                pcoh.hub2 = 2.448f;
                pcoh.shrink_tau_z = 1.25f;
                pcoh.lum_barrier_inv2s2 = 1.0f / (2.0f * edge_lv * edge_lv);
                parallel_for_rows(ch_h, nt, [&](int y0, int y1, int) {
                    for (int y = y0; y < y1; ++y) {
                        float* dst_r = r_lap[lv].data() + size_t(y) * ch_w;
                        float* dst_b = b_lap[lv].data() + size_t(y) * ch_w;
                        for (int x = 0; x < ch_w; ++x) {
                            float out_dr = 0.0f, out_db = 0.0f;
                            heraw_stage5b::eval_v3_odd_huber_v2_pixel<float>(
                                y, x, drb_interleaved.data(), g_pyr[lv].data(),
                                guide_half_f4.data(), cov_lut_544, pcoh, out_dr, out_db
                            );
                            dst_r[x] = out_dr;
                            dst_b[x] = out_db;
                        }
                    }
                });
            }

            // Reconstruct coarse-to-fine from R/B Laplacian pyramids
            std::vector<float> r_rec = std::move(r_lap[L]);
            std::vector<float> b_rec = std::move(b_lap[L]);
            for (int lv = L - 1; lv >= 0; --lv) {
                std::vector<float> r_next(size_t(lh[lv]) * lw[lv]);
                std::vector<float> b_next(size_t(lh[lv]) * lw[lv]);
                detail_v3::v3_upsample2_bilerp(r_rec.data(), lh[lv + 1], lw[lv + 1], r_next.data(), lh[lv], lw[lv], nt);
                detail_v3::v3_upsample2_bilerp(b_rec.data(), lh[lv + 1], lw[lv + 1], b_next.data(), lh[lv], lw[lv], nt);
                const size_t sz = r_next.size();
                parallel_for_rows(lh[lv], nt, [&](int y0, int y1, int) {
                    const size_t i0 = size_t(y0) * lw[lv];
                    const size_t i1 = size_t(y1) * lw[lv];
                    for (size_t i = i0; i < i1 && i < sz; ++i) {
                        r_next[i] += r_lap[lv][i];
                        b_next[i] += b_lap[lv][i];
                    }
                });
                r_rec = std::move(r_next);
                b_rec = std::move(b_next);
            }
            std::copy_n(r_rec.data(), n_chroma, red);
            std::copy_n(b_rec.data(), n_chroma, blue);
        }
    }

    // 5. Signed output assembly (2x2 luminance-guided bilateral chroma upsampling when 2x; preserves signed dark excursions)
    j.out_resid_noise_2x = 0.35f * float(std::sqrt(std::max(0.0, sig2 + gain * mean)));
    const float sig_g_up = std::max(0.06f * float(std::max(1e-7, mean)), 3.5f * j.out_resid_noise_2x);
    const float inv_2sig_g2 = 0.5f / (sig_g_up * sig_g_up);
    const float inv_wbr = 1.0f / std::max(1e-4f, j.wb_r);
    const float inv_wbb = 1.0f / std::max(1e-4f, j.wb_b);
    const float h_step_out = (out_scale == 2) ? 0.25f : 0.5f;
    auto g_bar_cell_out = [&](int hr, int hc) noexcept -> float {
        if (!shared_g_bar.empty()) return shared_g_bar[size_t(hr)*Wh + hc];
        const int rm = std::max(0, hr - 1), rp = std::min(std::max(0, Hh - 1), hr + 1);
        const int cm = std::max(0, hc - 1), cp = std::min(std::max(0, Wh - 1), hc + 1);
        const int rs[3] = {rm, hr, rp}, cs[3] = {cm, hc, cp};
        const float kw[3] = {0.25f, 0.50f, 0.25f};
        float acc = 0.0f;
        for (int dy = 0; dy < 3; ++dy) {
            const float* gr_h = j.g_guide + size_t(rs[dy]) * std::max(1, Wh);
            acc += kw[dy] * (kw[0] * gr_h[cs[0]] + kw[1] * gr_h[cs[1]] + kw[2] * gr_h[cs[2]]);
        }
        return acc;
    };
    auto sample_beta_and_mean = [&](int y, int x, float gv, float& out_br, float& out_bb, float& out_gmean) noexcept {
        if (Hh <= 1 && Wh <= 1) {
            out_br = beta_r_half[0];
            out_bb = beta_b_half[0];
            out_gmean = (out_br < 0.9999f || out_bb < 0.9999f) ? g_bar_cell_out(0, 0) : gv;
            return;
        }
        const float yh = clamp_f((float(y) + 0.5f) * h_step_out - 0.5f, 0.0f, float(std::max(0, Hh - 1)));
        const float xh = clamp_f((float(x) + 0.5f) * h_step_out - 0.5f, 0.0f, float(std::max(0, Wh - 1)));
        const int r0i = std::min(int(yh), std::max(0, Hh - 2));
        const int r1i = std::min(r0i + 1, std::max(0, Hh - 1));
        const int c0i = std::min(int(xh), std::max(0, Wh - 2));
        const int c1i = std::min(c0i + 1, std::max(0, Wh - 1));
        const float fy_b = yh - float(r0i), fx_b = xh - float(c0i);
        const size_t i00 = size_t(r0i) * Wh + c0i, i01 = size_t(r0i) * Wh + c1i;
        const size_t i10 = size_t(r1i) * Wh + c0i, i11 = size_t(r1i) * Wh + c1i;
        out_br = (1.0f - fy_b) * ((1.0f - fx_b) * beta_r_half[i00] + fx_b * beta_r_half[i01]) +
                 fy_b * ((1.0f - fx_b) * beta_r_half[i10] + fx_b * beta_r_half[i11]);
        out_bb = (1.0f - fy_b) * ((1.0f - fx_b) * beta_b_half[i00] + fx_b * beta_b_half[i01]) +
                 fy_b * ((1.0f - fx_b) * beta_b_half[i10] + fx_b * beta_b_half[i11]);
        if (out_br < 0.9999f || out_bb < 0.9999f) {
            out_gmean = (1.0f - fy_b) * ((1.0f - fx_b) * g_bar_cell_out(r0i, c0i) + fx_b * g_bar_cell_out(r0i, c1i)) +
                        fy_b * ((1.0f - fx_b) * g_bar_cell_out(r1i, c0i) + fx_b * g_bar_cell_out(r1i, c1i));
        } else {
            out_gmean = gv;
        }
    };
    parallel_for_rows(H_out, nt, [&](int y0, int y1, int) {
        if (out_scale == 1) {
            for (int y = y0; y < y1; ++y) {
                const size_t roff = size_t(y) * W;
                float* dst = j.rgb_2x_out + roff * 3;
                for (int x = 0; x < W; ++x) {
                    const float gv = green[roff + x];
                    float br = 1.0f, bb = 1.0f, gm = gv;
                    sample_beta_and_mean(y, x, gv, br, bb, gm);
                    dst[x * 3 + 0] = (br * gv + (1.0f - br) * gm + red[roff + x]) * inv_wbr;
                    dst[x * 3 + 1] = gv;
                    dst[x * 3 + 2] = (bb * gv + (1.0f - bb) * gm + blue[roff + x]) * inv_wbb;
                }
            }
        } else {
            for (int y = y0; y < y1; ++y) {
                const int ry0 = clamp_i(y >> 1, 0, H - 1);
                const int ry1 = (y & 1) ? std::min(H - 1, ry0 + 1) : ry0;
                const float wy0 = (y & 1) ? 0.5f : 1.0f;
                const float wy1 = (y & 1) ? 0.5f : 0.0f;
                const float* rr0 = red + size_t(ry0) * W;
                const float* rr1 = red + size_t(ry1) * W;
                const float* br0 = blue + size_t(ry0) * W;
                const float* br1 = blue + size_t(ry1) * W;
                const float* gr0 = green + size_t(2 * ry0) * W_out;
                const float* gr1 = green + size_t(2 * ry1) * W_out;
                const float* gr = green + size_t(y) * W_out;
                float* dst = j.rgb_2x_out + size_t(y) * W_out * 3;
                for (int x = 0; x < W_out; ++x) {
                    const int cx0 = clamp_i(x >> 1, 0, W - 1);
                    const int cx1 = (x & 1) ? std::min(W - 1, cx0 + 1) : cx0;
                    const float wx0 = (x & 1) ? 0.5f : 1.0f;
                    const float wx1 = (x & 1) ? 0.5f : 0.0f;
                    const float gv = gr[x];
                    float br = 1.0f, bb = 1.0f, gm = gv;
                    sample_beta_and_mean(y, x, gv, br, bb, gm);
                    const float dg00 = gr0[2 * cx0] - gv, dg01 = gr0[2 * cx1] - gv;
                    const float dg10 = gr1[2 * cx0] - gv, dg11 = gr1[2 * cx1] - gv;
                    const float br2_s = br * br * inv_2sig_g2;
                    const float bb2_s = bb * bb * inv_2sig_g2;
                    const float wr00 = wy0 * wx0 * (weight_exp(dg00 * dg00 * br2_s) + 1e-4f);
                    const float wr01 = wy0 * wx1 * (weight_exp(dg01 * dg01 * br2_s) + 1e-4f);
                    const float wr10 = wy1 * wx0 * (weight_exp(dg10 * dg10 * br2_s) + 1e-4f);
                    const float wr11 = wy1 * wx1 * (weight_exp(dg11 * dg11 * br2_s) + 1e-4f);
                    const float dr = (wr00 * rr0[cx0] + wr01 * rr0[cx1] + wr10 * rr1[cx0] + wr11 * rr1[cx1]) /
                                     std::max(1e-12f, wr00 + wr01 + wr10 + wr11);
                    const float wb00 = wy0 * wx0 * (weight_exp(dg00 * dg00 * bb2_s) + 1e-4f);
                    const float wb01 = wy0 * wx1 * (weight_exp(dg01 * dg01 * bb2_s) + 1e-4f);
                    const float wb10 = wy1 * wx0 * (weight_exp(dg10 * dg10 * bb2_s) + 1e-4f);
                    const float wb11 = wy1 * wx1 * (weight_exp(dg11 * dg11 * bb2_s) + 1e-4f);
                    const float db = (wb00 * br0[cx0] + wb01 * br0[cx1] + wb10 * br1[cx0] + wb11 * br1[cx1]) /
                                     std::max(1e-12f, wb00 + wb01 + wb10 + wb11);
                    dst[x * 3 + 0] = (br * gv + (1.0f - br) * gm + dr) * inv_wbr;
                    dst[x * 3 + 1] = gv;
                    dst[x * 3 + 2] = (bb * gv + (1.0f - bb) * gm + db) * inv_wbb;
                }
            }
        }
    });
    sc.green.release();
    sc.red.release();
    sc.blue.release();
    cost_mark(4);

    if (!j.defer_optical_psf && j.psf_iters > 0 && j.rl_mod_f16) {
        const int Hq = std::max(1, H_out / 4), Wq = std::max(1, W_out / 4);
        std::vector<float> rlg_m(size_t(Hh) * Wh), rlt_m(size_t(Hh) * Wh);
        parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
            for (size_t i = size_t(r0) * Wh; i < size_t(r1) * Wh; ++i) {
                const uint32_t pk = j.rl_mod_f16[i];
                rlg_m[i] = unpack_half(uint16_t(pk));
                rlt_m[i] = unpack_half(uint16_t(pk >> 16));
            }
        });
        const float* rlg_ptr = rlg_m.data();
        const float* rlt_ptr = rlt_m.data();
        int mod_h = Hh, mod_w = Wh;
        std::vector<float> rlg_q, rlt_q;
        if (out_scale == 1) {
            mod_h = Hq; mod_w = Wq;
            rlg_q.assign(size_t(Hq) * Wq, 1.0f);
            rlt_q.assign(size_t(Hq) * Wq, 1.0f);
            for (int r = 0; r < Hq; ++r) {
                for (int c = 0; c < Wq; ++c) {
                    float sg = 0.0f, st = 0.0f;
                    for (int dy = 0; dy < 2; ++dy) {
                        const int ry = clamp_i(2 * r + dy, 0, std::max(0, Hh - 1));
                        for (int dx = 0; dx < 2; ++dx) {
                            const int cx = clamp_i(2 * c + dx, 0, std::max(0, Wh - 1));
                            sg += rlg_m[size_t(ry) * std::max(1, Wh) + cx];
                            st += rlt_m[size_t(ry) * std::max(1, Wh) + cx];
                        }
                    }
                    rlg_q[size_t(r) * Wq + c] = 0.25f * sg;
                    rlt_q[size_t(r) * Wq + c] = 0.25f * st;
                }
            }
            rlg_ptr = rlg_q.data();
            rlt_ptr = rlt_q.data();
        }
        const int it_use = (out_scale == 2) ? j.psf_iters : std::max(1, (j.psf_iters + 1) / 2 + 1);
        const float sig_use = (out_scale == 2) ? j.psf_sigma : std::max(0.42f, 0.56f * j.psf_sigma);
        snr_gated_rl_bands(j.rgb_2x_out, H_out, W_out, it_use, sig_use,
            out_scale == 2 ? 0.18f : 0.15f, j.out_resid_noise_2x, nt,
            sc.rl_ws, rlg_ptr, rlt_ptr, mod_h, mod_w, j.is_astro, j.olpf_mode);
        if (out_rl_ws && sc.rl_ws.lum0.n > out_rl_ws->lum0.n) {
            std::swap(*out_rl_ws, sc.rl_ws);
        }
    }
    cost_mark(5);
    return true;
}

inline bool run_stage45_cpu_dispatch(heraw_gpu::Stage45GpuJob& job, int out_scale, RlWorkspace* out_rl_ws = nullptr) {
    auto work = job;
    if (work.tile_size_1x > 0) work.tile_size_1x = std::min(1920, work.tile_size_1x);
    work.keep_frames_lin = true;
    work.is_1x_mode = (out_scale == 1);
    work.n_threads = std::max(1, work.n_threads);
    const size_t pixels = size_t(work.H1) * size_t(work.W1);
    const bool will_tile = !(work.tile_size_1x <= 0 ||
        (work.H1 <= work.tile_size_1x && work.W1 <= work.tile_size_1x && pixels <= work.max_tile_pixels));
    if (job.math_v3_unified) {
        work.can_direct_stitch = false;
        bool ok = heraw_gpu::run_stage45_streamed(work, [&](heraw_gpu::Stage45GpuJob& sub) {
            return run_stage45_unified_v3(sub, out_scale, will_tile ? nullptr : out_rl_ws);
        }, true);
        job.out_err = work.out_err;
        job.out_device_label = work.out_device_label;
        job.out_eta_eff = work.out_eta_eff;
        job.out_resid_noise_2x = work.out_resid_noise_2x;
        job.out_peak_tile_pixels = work.out_peak_tile_pixels;
        job.out_tile_count = work.out_tile_count;
        job.out_gc2s_logical_bytes = work.out_gc2s_logical_bytes;
        job.out_gc2s_net_new_bytes = work.out_gc2s_net_new_bytes;
        job.out_tile_diagnostics = work.out_tile_diagnostics;
        job.out_wall_seconds = work.out_wall_seconds;
        job.out_device_seconds = work.out_device_seconds;
        job.out_has_device_timing = work.out_has_device_timing;
        job.out_plan_seconds = work.out_plan_seconds;
        job.out_crop_seconds = work.out_crop_seconds;
        job.out_stitch_seconds = work.out_stitch_seconds;
        return ok;
    }
    if (out_scale == 2) {
        work.can_direct_stitch = true;
        CpuStage45Scratch scratch;
        bool ok = heraw_gpu::run_stage45_streamed(work, [&](heraw_gpu::Stage45GpuJob& sub) {
            return run_stage45_cpu_roi_ws(sub, scratch);
        }, will_tile);
        if (out_rl_ws && scratch.rl_ws.lum0.n > out_rl_ws->lum0.n) {
            std::swap(*out_rl_ws, scratch.rl_ws);
        }
        job.out_err = work.out_err;
        job.out_device_label = work.out_device_label;
        job.out_eta_eff = work.out_eta_eff;
        job.out_resid_noise_2x = work.out_resid_noise_2x;
        job.out_peak_tile_pixels = work.out_peak_tile_pixels;
        job.out_tile_count = work.out_tile_count;
        job.out_gc2s_logical_bytes = work.out_gc2s_logical_bytes;
        job.out_gc2s_net_new_bytes = work.out_gc2s_net_new_bytes;
        job.out_tile_diagnostics = work.out_tile_diagnostics;
        job.out_wall_seconds = work.out_wall_seconds;
        job.out_device_seconds = work.out_device_seconds;
        job.out_has_device_timing = work.out_has_device_timing;
        job.out_plan_seconds = work.out_plan_seconds;
        job.out_crop_seconds = work.out_crop_seconds;
        job.out_stitch_seconds = work.out_stitch_seconds;
        return ok;
    }
    return false;
}

inline bool run_stage45_cpu(heraw_gpu::Stage45GpuJob& job, RlWorkspace* out_rl_ws = nullptr) {
    return run_stage45_cpu_dispatch(job, 2, out_rl_ws);
}

inline bool run_stage45_1x_cpu(heraw_gpu::Stage45GpuJob& j, RlWorkspace* out_rl_ws = nullptr) {
    if (j.math_v3_unified) return run_stage45_cpu_dispatch(j, 1, out_rl_ws);
    const auto start = std::chrono::steady_clock::now();
    auto cost_start = start;
    j.out_wall_seconds.fill(0);
    j.out_device_seconds.fill(0);
    j.out_has_device_timing = false;
    j.out_plan_seconds = j.out_crop_seconds = j.out_stitch_seconds = 0.0;
    auto cost_mark = [&](size_t phase) {
        const auto now = std::chrono::steady_clock::now();
        j.out_wall_seconds[phase] += std::chrono::duration<double>(now - cost_start).count();
        cost_start = now;
    };

    const int H = j.H1, W = j.W1, Hh = H / 2, Wh = W / 2;
    if (H < 2 || W < 2 || !j.frames_lin || j.frames_lin->empty() || !j.rgb_2x_out) {
        j.out_err = "invalid 1x Stage45 dimensions or buffers";
        return false;
    }
    j.full_H1 = H;
    j.full_W1 = W;
    j.origin_y = 0;
    j.origin_x = 0;
    j.core_y0 = 0; j.core_y1 = 0;
    j.core_x0 = 0; j.core_x1 = 0;
    j.out_tile_count = 1;
    j.out_peak_tile_pixels = size_t(H) * size_t(W);

    const int nt = std::max(1, j.n_threads);
    const int s4_xtile = heraw_cache::host_cache_profile().stage4_x_tile();
    const auto& frames = *j.frames_lin;
    const auto& fy = *j.flows_fy;
    const auto& fx = *j.flows_fx;
    const auto& motion = *j.mw_half;
    const float* cov = j.inv_cov;
    const bool h_ge2 = (Hh >= 2 && Wh >= 2);

    bool is_bayer = !j.is_xtrans;
    if (is_bayer) {
        for (int r = 0; r < 6 && is_bayer; ++r)
            for (int c = 0; c < 6; ++c)
                if (j.cfa6x6[r][c] != j.cfa6x6[r & 1][c & 1]) { is_bayer = false; break; }
    }
    const uint8_t cfa2x2[2][2] = {{j.cfa6x6[0][0], j.cfa6x6[0][1]}, {j.cfa6x6[1][0], j.cfa6x6[1][1]}};

    std::vector<float> fw_arr(j.N);
    std::vector<uint8_t> rob_arr(j.N), unit_mw_arr(j.N, 1);
    std::vector<std::array<float, 4>> ois_arr(j.N, {0.0f, 0.0f, 0.0f, 0.0f});
    for (int n = 0; n < j.N; ++n) {
        fw_arr[n] = heraw_gpu::gpu_frame_weight(j, n);
        rob_arr[n] = heraw_gpu::gpu_use_robust(j, n) ? 1 : 0;
        if (j.frame_ois_shifts && j.frame_ois_shifts->size() >= size_t(n + 1) * 4) {
            for (int k = 0; k < 4; ++k) ois_arr[n][k] = (*j.frame_ois_shifts)[size_t(n) * 4 + k];
        }
        if (!j.is_virtual_nd) {
            for (float m : motion[n])
                if (m != 1.0f) { unit_mw_arr[n] = 0; break; }
        }
    }

    struct HalfAxis { int i0; float f0, f1; };
    std::vector<HalfAxis> hy_axis(H), hx_axis(W);
    if (h_ge2) {
        for (int Y = 0; Y < H; ++Y) {
            const float yc = clamp_f(0.5f * float(Y) - 0.25f, 0.0f, float(Hh - 1));
            const int y0 = clamp_i(int(yc), 0, Hh - 2);
            const float fv = clamp_f(yc - float(y0), 0.0f, 1.0f);
            hy_axis[Y] = {y0, 1.0f - fv, fv};
        }
        for (int X = 0; X < W; ++X) {
            const float xc = clamp_f(0.5f * float(X) - 0.25f, 0.0f, float(Wh - 1));
            const int x0 = clamp_i(int(xc), 0, Wh - 2);
            const float fv = clamp_f(xc - float(x0), 0.0f, 1.0f);
            hx_axis[X] = {x0, 1.0f - fv, fv};
        }
    }
    cost_mark(0);

    CpuStage45Scratch sc;
    sc.green.resize(size_t(H) * W);
    float* green = sc.green.data();
    std::vector<double> eta_row_sum(size_t(H), 0.0);
    std::vector<int64_t> eta_row_cnt(size_t(H), 0);
    const int eta_w = (W + 3) / 4;

    // 1. Native 1x Anisotropic Multi-Frame Green Fusion (true sensor-sampled Green + HA fallback on fast motion)
    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        const int n_loc = y1 - y0;
        double loc_s_stk[64] = {};
        int64_t loc_c_stk[64] = {};
        std::vector<double> loc_s_vec;
        std::vector<int64_t> loc_c_vec;
        double* loc_s = loc_s_stk;
        int64_t* loc_c = loc_c_stk;
        if (n_loc > 64) {
            loc_s_vec.assign(size_t(n_loc), 0.0);
            loc_c_vec.assign(size_t(n_loc), 0);
            loc_s = loc_s_vec.data();
            loc_c = loc_c_vec.data();
        }
        for (int xb = 0; xb < W; xb += s4_xtile) {
            const int xe = std::min(W, xb + s4_xtile);
            for (int Y = y0; Y < y1; ++Y) {
                const int yi_h = clamp_i(Y >> 1, 0, std::max(0, Hh - 1));
                const size_t hrow_off = size_t(yi_h) * std::max(1, Wh);
                const HalfAxis hay = h_ge2 ? hy_axis[Y] : HalfAxis{0, 1.0f, 0.0f};
                const size_t bi_row0 = size_t(hay.i0) * std::max(1, Wh);
                for (int X = xb; X < xe; ++X) {
                    const size_t hi = hrow_off + clamp_i(X >> 1, 0, std::max(0, Wh - 1));
                    // Scale 2x precision by 0.72 so 1x Nyquist aperture prevents subpixel aliasing without softening
                    const float axx = 0.72f * cov[hi * 3 + 0];
                    const float axy = 0.72f * cov[hi * 3 + 1];
                    const float ayy = 0.72f * cov[hi * 3 + 2];
                    const float anchor = j.g_guide[hi];
                    const float a_pos = std::max(0.0f, anchor);
                    const float threshold = 3.5f * std::sqrt(float(j.pg_sig0_sq) +
                        float(j.pg_gain) * a_pos +
                        j.q_luma_var * heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, a_pos)) + 0.008f;
                    const HalfAxis hax = h_ge2 ? hx_axis[X] : HalfAxis{0, 1.0f, 0.0f};
                    const size_t b00 = bi_row0 + hax.i0;
                    const size_t b10 = b00 + std::max(1, Wh);
                    auto sample_half_fast = [&](const float* p) -> float {
                        if (!h_ge2) return p[0];
                        return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                               hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                    };

                    const bool eta_site = (((Y | X) & 3) == 0);
                    float ws = 0.0f, vs = 0.0f, w2 = 0.0f;
                    for (int n = 0; n < j.N; ++n) {
                        const float fw = fw_arr[n];
                        if (fw <= 0.0f) continue;
                        const float mw_raw = unit_mw_arr[n] ? 1.0f : sample_half_fast(motion[n].data());
                        const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                        if (mw < 0.01f) continue;
                        const float dy = n ? 2.0f * sample_half_fast(fy[n].data()) : 0.0f;
                        const float dx = n ? 2.0f * sample_half_fast(fx[n].data()) : 0.0f;
                        const float sy = float(Y) + dy, sx = float(X) + dx;
                        if (sy < 0.0f || sy > float(H - 1) || sx < 0.0f || sx > float(W - 1)) [[unlikely]] continue;
                        const float* f_ptr = frames[n].data();
                        const bool use_rob = rob_arr[n] != 0;
                        const int rb = int(std::floor(sy)), cb = int(std::floor(sx));
                        const int r_lo = std::max(0, rb - 1), r_hi = std::min(H - 1, rb + 2);
                        const int c_lo = std::max(0, cb - 1), c_hi = std::min(W - 1, cb + 2);
                        for (int rr = r_lo; rr <= r_hi; ++rr) {
                            const uint8_t* rcfa = j.cfa6x6[rr % 6];
                            const float* f_row = f_ptr + size_t(rr) * W;
                            const float yy = float(rr) - sy;
                            for (int cc = c_lo; cc <= c_hi; ++cc) {
                                const uint8_t ch = is_bayer ? cfa2x2[rr & 1][cc & 1] : rcfa[cc % 6];
                                if (ch != 1) continue;
                                const float xx = float(cc) - sx;
                                const float d = axx * xx * xx + 2.0f * axy * xx * yy + ayy * yy * yy;
                                if (d > 7.0f) continue;
                                const float v = f_row[cc];
                                float rob = 1.0f;
                                if (use_rob) {
                                    const float ad = std::fabs(v - anchor);
                                    if (ad > threshold) [[unlikely]] { const float q = threshold / ad; rob = q * q * q; }
                                }
                                const float w = mw * rob * weight_exp(0.5f * d);
                                ws += w;
                                vs += w * v;
                                if (eta_site) w2 += w * w;
                            }
                        }
                    }
                    float g_val = (ws > 1e-8f) ? (vs / ws) : j.g0_ha_1x[size_t(Y) * W + X];
                    const float alpha = clamp_f((1.85f - ws) / 1.25f, 0.0f, 0.85f);
                    if (alpha > 1e-3f) {
                        g_val += alpha * (j.g0_ha_1x[size_t(Y) * W + X] - g_val);
                    }
                    green[size_t(Y) * W + X] = g_val;
                    if (eta_site) {
                        const float eta_px = (ws > 1e-8f) ? (w2 / (ws * ws)) : 1.0f;
                        const float eff = (1.0f - alpha) * (1.0f - alpha) * eta_px + alpha * alpha * 0.55f;
                        loc_s[Y - y0] += double(eff);
                        ++loc_c[Y - y0];
                        if (j.eta_quarter_out) {
                            j.eta_quarter_out[size_t(Y >> 2) * eta_w + (X >> 2)] = eff;
                        }
                    }
                }
            }
        }
        for (int Y = y0; Y < y1; ++Y) {
            eta_row_sum[size_t(Y)] = loc_s[Y - y0];
            eta_row_cnt[size_t(Y)] = loc_c[Y - y0];
        }
    }, 16);

    j.out_eta_sum = 0; j.out_eta_count = 0;
    for (int Y = 0; Y < H; ++Y) {
        j.out_eta_sum += eta_row_sum[size_t(Y)];
        j.out_eta_count += eta_row_cnt[size_t(Y)];
    }
    j.out_eta_eff = std::max(0.01, j.out_eta_sum / double(std::max<int64_t>(1, j.out_eta_count)));
    j.out_device_label = "CPU SIMD 1x-TrueRGB";
    cost_mark(1);

    // 2. Native 1x Subpixel Auto-LCA True-Sampled R/B Color-Difference Fusion
    sc.red.resize(size_t(H) * W);
    sc.blue.resize(size_t(H) * W);
    sc.anc_r.resize(size_t(std::max(1, Hh)) * std::max(1, Wh));
    sc.anc_b.resize(size_t(std::max(1, Hh)) * std::max(1, Wh));
    float* red = sc.red.data();
    float* blue = sc.blue.data();
    float* anc_r = sc.anc_r.data();
    float* anc_b = sc.anc_b.data();

    const bool use_canon_taps = !j.is_xtrans && is_canonical_rggb_6x6(j.cfa6x6);
    AnchorTapGrid anc_taps_dyn{};
    if (!use_canon_taps) anc_taps_dyn = build_anchor_tap_grid(j.cfa6x6);
    const AnchorTapGrid& anc_taps = use_canon_taps ? kCanonicalRggbTapsR3 : anc_taps_dyn;
    parallel_for_rows(std::max(1, Hh), nt, [&](int r0, int r1, int) {
        for (int yi = r0; yi < r1; ++yi) {
            const int ay0 = clamp_i(2 * yi, 0, H - 1);
            const int ay1 = clamp_i(2 * yi + 1, 0, H - 1);
            float* ar = anc_r + size_t(yi) * std::max(1, Wh);
            float* ab = anc_b + size_t(yi) * std::max(1, Wh);
            const bool y_in = (ay0 >= 3 && ay1 + 3 < H);
            for (int xi = 0; xi < std::max(1, Wh); ++xi) {
                const int ax0 = clamp_i(2 * xi, 0, W - 1);
                const int ax1 = clamp_i(2 * xi + 1, 0, W - 1);
                if (y_in && ax0 >= 3 && ax1 + 3 < W) {
                    const auto& lr = anc_taps[0][ay0 % 6][ax0 % 6];
                    float sr = 0.0f;
                    const float* base_r = j.c_anc_1x + size_t(ay0) * W + ax0;
                    for (int k = 0; k < lr.count; ++k) sr += lr.nw[k] * base_r[ptrdiff_t(lr.dy[k]) * W + lr.dx[k]];
                    ar[xi] = sr;
                    const auto& lb = anc_taps[1][ay1 % 6][ax1 % 6];
                    float sb = 0.0f;
                    const float* base_b = j.c_anc_1x + size_t(ay1) * W + ax1;
                    for (int k = 0; k < lb.count; ++k) sb += lb.nw[k] * base_b[ptrdiff_t(lb.dy[k]) * W + lb.dx[k]];
                    ab[xi] = sb;
                } else {
                    ar[xi] = chroma_anchor(j, ay0, ax0, 0);
                    ab[xi] = chroma_anchor(j, ay1, ax1, 2);
                }
            }
        }
    });

    const int opt_oy_1x = j.eff_opt_origin_y(), opt_ox_1x = j.eff_opt_origin_x();
    const float opt_cy = 0.5f * float(j.eff_opt_full_H1()), opt_cx = 0.5f * float(j.eff_opt_full_W1());
    const float inv_opt_r = 1.0f / std::max(1.0f, std::max(opt_cy, opt_cx));
    const float hl_lim = j.glint_desat ? (j.is_astro ? 0.88f : 0.85f) : 1.0e6f;
    auto sample_green_1x = [&](float gy_s, float gx_s) -> float {
        if (gy_s >= 0.0f && gy_s < float(H - 1) && gx_s >= 0.0f && gx_s < float(W - 1)) {
            const int y0 = int(gy_s), x0 = int(gx_s);
            const float fy_v = gy_s - float(y0), fx_v = gx_s - float(x0);
            const float* r0 = green + size_t(y0) * W + x0;
            const float* r1 = r0 + W;
            return (1.0f - fy_v) * ((1.0f - fx_v) * r0[0] + fx_v * r0[1]) +
                   fy_v * ((1.0f - fx_v) * r1[0] + fx_v * r1[1]);
        }
        return bilerp_clamped(green, H, W, gy_s, gx_s);
    };

    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        for (int xb = 0; xb < W; xb += s4_xtile) {
            const int xe = std::min(W, xb + s4_xtile);
            for (int Y = y0; Y < y1; ++Y) {
                const int yi = clamp_i(Y >> 1, 0, std::max(0, Hh - 1));
                const size_t hrow = size_t(yi) * std::max(1, Wh);
                const HalfAxis hay = h_ge2 ? hy_axis[Y] : HalfAxis{0, 1.0f, 0.0f};
                const size_t bi_row0 = size_t(hay.i0) * std::max(1, Wh);
                for (int X = xb; X < xe; ++X) {
                    const int xi = clamp_i(X >> 1, 0, std::max(0, Wh - 1));
                    const size_t hi = hrow + xi;
                    const float axx = 0.55f * cov[hi * 3 + 0];
                    const float axy = 0.55f * cov[hi * 3 + 1];
                    const float ayy = 0.55f * cov[hi * 3 + 2];
                    const float g_gd = j.g_guide[hi];
                    const float g_here = green[size_t(Y) * W + X];
                    const HalfAxis hax = h_ge2 ? hx_axis[X] : HalfAxis{0, 1.0f, 0.0f};
                    const size_t b00 = bi_row0 + hax.i0;
                    const size_t b10 = b00 + std::max(1, Wh);
                    auto sample_half_c = [&](const float* p) -> float {
                        if (!h_ge2) return p[0];
                        return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                               hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                    };

                    const float ry = float(Y + opt_oy_1x) - opt_cy, rx = float(X + opt_ox_1x) - opt_cx;
                    const float rn = (rx * inv_opt_r) * (rx * inv_opt_r) + (ry * inv_opt_r) * (ry * inv_opt_r);
                    for (int b = 0; b < 2; ++b) {
                        const float anchor = b ? anc_b[hi] : anc_r[hi];
                        const float c_pos = std::max(0.0f, std::max(anchor, g_gd));
                        const float threshold = 4.0f * std::sqrt(float(j.pg_sig0_sq) + float(j.pg_gain) * c_pos +
                            j.q_chroma_var * heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, c_pos)) + 0.01f;
                        const float wb = b ? j.wb_b : j.wb_r;
                        const float anchor_wb = anchor * wb, thr_wb = threshold * wb;
                        const float lca = (b ? j.lca_b_k1 : j.lca_r_k1) + (b ? j.lca_b_k2 : j.lca_r_k2) * rn;
                        const float lca_dy = lca * ry, lca_dx = lca * rx;
                        const uint8_t target_ch = b ? 2 : 0;

                        float weight = 0.0f, value = 0.0f;
                        for (int n = 0; n < j.N; ++n) {
                            const float fw = fw_arr[n];
                            if (fw <= 0.0f) continue;
                            const float mw_raw = unit_mw_arr[n] ? 1.0f : sample_half_c(motion[n].data());
                            const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                            if (mw < 0.02f) continue;
                            const float dy = (n ? 2.0f * sample_half_c(fy[n].data()) : 0.0f) + lca_dy + ois_arr[n][b * 2];
                            const float dx = (n ? 2.0f * sample_half_c(fx[n].data()) : 0.0f) + lca_dx + ois_arr[n][b * 2 + 1];
                            const float yt = float(Y) + dy, xt = float(X) + dx;
                            if (yt < 0.0f || yt > float(H - 1) || xt < 0.0f || xt > float(W - 1)) continue;
                            const float* f_ptr = frames[n].data();
                            const bool use_rob = rob_arr[n] != 0;
                            const int rad = j.is_xtrans ? 3 : 2;
                            const int r_lo = std::max(0, int(std::floor(yt)) - (rad - 1));
                            const int r_hi = std::min(H - 1, int(std::floor(yt)) + rad);
                            const int c_lo = std::max(0, int(std::floor(xt)) - (rad - 1));
                            const int c_hi = std::min(W - 1, int(std::floor(xt)) + rad);
                            for (int rr = r_lo; rr <= r_hi; ++rr) {
                                const uint8_t* rcfa = j.cfa6x6[rr % 6];
                                const float* f_row = f_ptr + size_t(rr) * W;
                                const float yy = float(rr) - yt;
                                const float gy_src = float(rr) - dy;
                                for (int cc = c_lo; cc <= c_hi; ++cc) {
                                    const uint8_t ch = is_bayer ? cfa2x2[rr & 1][cc & 1] : rcfa[cc % 6];
                                    if (ch != target_ch) continue;
                                    const float xx = float(cc) - xt;
                                    const float d = (j.is_xtrans ? 0.58f : 1.0f) * (axx * xx * xx + 2.0f * axy * xx * yy + ayy * yy * yy);
                                    if (d > (j.is_xtrans ? 9.5f : 7.5f)) continue;
                                    const float v = f_row[cc] * wb;
                                    const float g_ref = sample_green_1x(gy_src, float(cc) - dx);
                                    float rob = 1.0f;
                                    if (use_rob) {
                                        const float ad = std::fabs(v - anchor_wb);
                                        if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                    }
                                    const float w = mw * rob * weight_exp(0.5f * d);
                                    weight += w;
                                    value += w * (v - g_ref);
                                }
                            }
                        }
                        const float anc_diff = anchor_wb - g_here;
                        const float cov_w = clamp_f(weight / 0.35f, 0.0f, 1.0f);
                        float diff = (weight > 1e-8f) ? (cov_w * (value / weight) + (1.0f - cov_w) * anc_diff) : anc_diff;
                        const float peak = std::max(g_here, anchor);
                        if (peak > hl_lim) {
                            const float t = clamp_f((peak - hl_lim) / 0.14f, 0.0f, 1.0f);
                            diff *= (1.0f - t) * (1.0f - t);
                        }
                        (b ? blue : red)[size_t(Y) * W + X] = diff;
                    }
                }
            }
        }
    }, 16);
    sc.anc_r.release();
    sc.anc_b.release();

    if (j.on_stage4_done) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        j.on_stage4_done(j.out_eta_eff, seconds, j.out_device_label);
    }
    cost_mark(2);

    // 3. 1x Poisson-Gaussian GAT + Multiscale DCT Empirical Wiener + Unbiased Inverse GAT
    heraw_gpu::Stage45GpuJob j5 = j;
    if (j5.global_mean_g < 0.0) {
        double m1 = 0.0;
        for (size_t i = 0; i < size_t(H) * W; i += 16) m1 += std::max(0.0f, green[i]);
        j5.global_mean_g = m1 / double((size_t(H) * W + 15) / 16);
    }
    double sig2 = 0.0, gain = 0.0;
    heraw_gpu::gpu_stage5_gat_params(j5, j.out_eta_eff, sig2, gain);
    const double ped = 4.0 * std::sqrt(sig2), gat_c = 0.375 * gain * gain + sig2, sqrt_c = std::sqrt(gat_c);
    const float ped_f = float(ped), gain_f = float(gain), gat_c_f = float(gat_c), sqrt_c_f = float(sqrt_c);

    sc.z.resize(size_t(H) * W);
    float* z = sc.z.data();
    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        for (size_t i = size_t(y0) * W; i < size_t(y1) * W; ++i) {
            const float v = std::max(0.0f, green[i] + ped_f);
            z[i] = 2.0f * v / (std::sqrt(gain_f * v + gat_c_f) + sqrt_c_f);
        }
    });
    const float* den = z;
    if (j.denoise_strength > 1e-4f) {
        sc.den.resize(size_t(H) * W);
        multiscale_dct_denoise_gat(sc.den.data(), H, W, nt, j.denoise_strength, j.edge_polish,
                                   j.snr_boost_half, Hh, Wh, &j5, z, &sc.dct_pilot, 2);
        den = sc.den.data();
    }
    const int Hv = std::max(1, Hh), Wv = std::max(1, Wh);
    sc.variance.resize(size_t(Hv) * Wv);
    float* variance = sc.variance.data();
    parallel_for_rows(Hv, nt, [&](int y0, int y1, int) {
        for (int y = y0; y < y1; ++y) {
            float* vrow = variance + size_t(y) * Wv;
            for (int x = 0; x < Wv; ++x) {
                float sum = 0.0f; int cnt = 0;
                for (int dy = 0; dy < 2 && 2 * y + dy < H; ++dy) {
                    const size_t roff = size_t(2 * y + dy) * W;
                    for (int dx = 0; dx < 2 && 2 * x + dx < W; ++dx) {
                        const float diff = z[roff + 2 * x + dx] - den[roff + 2 * x + dx];
                        sum += diff * diff;
                        ++cnt;
                    }
                }
                vrow[x] = std::min((cnt > 0 ? sum / float(cnt) : 0.0f), 1.25f);
            }
        }
    });
    sep_gaussian_2d(variance, variance, Hv, Wv, 6.0f, nt);
    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        const float q_gain = 0.25f * gain_f;
        for (int y = y0; y < y1; ++y) {
            const float* zm = z + size_t(clamp_i(y - 1, 0, H - 1)) * W;
            const float* z0 = z + size_t(y) * W;
            const float* zp = z + size_t(clamp_i(y + 1, 0, H - 1)) * W;
            const float* dn = den + size_t(y) * W;
            const float* vr = variance + size_t(clamp_i(y >> 1, 0, Hv - 1)) * Wv;
            float* gr = green + size_t(y) * W;
            for (int x = 0; x < W; ++x) {
                const int xm = clamp_i(x - 1, 0, W - 1), xp = clamp_i(x + 1, 0, W - 1);
                const float lo = std::min({zm[xm], zm[x], zm[xp], z0[xm], z0[x], z0[xp], zp[xm], zp[x], zp[xp]});
                const float hi = std::max({zm[xm], zm[x], zm[xp], z0[xm], z0[x], z0[xp], zp[xm], zp[x], zp[xp]});
                const float v = clamp_f(dn[x], lo, hi);
                const float dv = vr[clamp_i(x >> 1, 0, Wv - 1)];
                gr[x] = sqrt_c_f * v + q_gain * (v * v + dv) - ped_f;
            }
        }
    });
    if (j.psf_iters > 0) std::swap(sc.rl_ws.lum0, sc.z);
    sc.z.release();
    sc.den.release();
    sc.dct_pilot.release();
    sc.variance.release();

    double mean = 0.0;
    for (size_t i = 0; i < size_t(H) * W; i += 16) mean += std::max(0.0f, green[i]);
    mean /= double((size_t(H) * W + 15) / 16);
    cost_mark(3);

    // 4. 1x Luminance-Guided A-Trous Chroma Denoising (preserves true-sampled fine color detail)
    if (j.chroma_denoise > 1e-4f) {
        sc.mr.resize(size_t(H) * W);
        sc.mb.resize(size_t(H) * W);
        median3x3_plane(red, sc.mr.data(), H, W, nt);
        median3x3_plane(blue, sc.mb.data(), H, W, nt);
        std::swap(sc.red, sc.mr);
        std::swap(sc.blue, sc.mb);
        red = sc.red.data();
        blue = sc.blue.data();
        if (j.glint_desat) {
            float* bg = sc.mr.data();
            sep_gaussian_2d(green, bg, H, W, 2.0f, nt);
            const float inv_wbr_gd = 1.0f / std::max(1e-4f, j.wb_r);
            const float inv_wbb_gd = 1.0f / std::max(1e-4f, j.wb_b);
            parallel_for_rows(H, nt, [&](int y0, int y1, int) {
                for (size_t i = size_t(y0) * W; i < size_t(y1) * W; ++i) {
                    const float spike_g = std::max(0.0f, green[i] - bg[i]);
                    const float excess = spike_g > 0.015f ? (spike_g + 0.35f * std::max(0.0f, std::max(red[i], blue[i]))) : 0.0f;
                    const float peak = std::max(green[i], std::max((green[i] + red[i]) * inv_wbr_gd, (green[i] + blue[i]) * inv_wbb_gd));
                    const float ds = std::max(clamp_f((excess - 0.045f) / 0.12f, 0.0f, 0.92f),
                                              clamp_f((peak - 0.94f) / 0.10f, 0.0f, 0.85f));
                    red[i] *= 1.0f - ds;
                    blue[i] *= 1.0f - ds;
                }
            });
        }
        const float sigma_c = 0.85f * heraw_gpu::gpu_stage5_chroma_sigma(j, j.out_eta_eff, mean);
        atrous_global(red, blue, green, j, sigma_c, sc.mr, sc.mb);
    }

    const float inv_wbr = 1.0f / std::max(1e-4f, j.wb_r);
    const float inv_wbb = 1.0f / std::max(1e-4f, j.wb_b);
    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        for (int y = y0; y < y1; ++y) {
            const size_t roff = size_t(y) * W;
            float* dst = j.rgb_2x_out + roff * 3;
            for (int x = 0; x < W; ++x) {
                const float gv = green[roff + x];
                dst[x * 3 + 0] = std::max(0.0f, (gv + red[roff + x]) * inv_wbr);
                dst[x * 3 + 1] = std::max(0.0f, gv);
                dst[x * 3 + 2] = std::max(0.0f, (gv + blue[roff + x]) * inv_wbb);
            }
        }
    });
    sc.green.release();
    sc.red.release();
    sc.blue.release();
    sc.mr.release();
    sc.mb.release();
    j.out_resid_noise_2x = 0.35f * float(std::sqrt(sig2 + gain * mean));
    cost_mark(4);

    // 5. 1x Focus-Coupled OLPF RL Deconvolution
    if (j.psf_iters > 0 && j.rl_mod_f16) {
        const int Hq = std::max(1, H / 4), Wq = std::max(1, W / 4);
        std::vector<float> rlg_q(size_t(Hq) * Wq, 1.0f), rlt_q(size_t(Hq) * Wq, 1.0f);
        parallel_for_rows(Hq, nt, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int c = 0; c < Wq; ++c) {
                    float sg = 0.0f, st = 0.0f; int cnt = 0;
                    for (int dy = 0; dy < 2; ++dy) {
                        const int ry = clamp_i(2 * r + dy, 0, std::max(0, Hh - 1));
                        for (int dx = 0; dx < 2; ++dx) {
                            const int cx = clamp_i(2 * c + dx, 0, std::max(0, Wh - 1));
                            const uint32_t pk = j.rl_mod_f16[size_t(ry) * std::max(1, Wh) + cx];
                            sg += unpack_half(uint16_t(pk));
                            st += unpack_half(uint16_t(pk >> 16));
                            ++cnt;
                        }
                    }
                    rlg_q[size_t(r) * Wq + c] = sg / float(std::max(1, cnt));
                    rlt_q[size_t(r) * Wq + c] = st / float(std::max(1, cnt));
                }
            }
        });
        const int iters_1x = std::max(1, (j.psf_iters + 1) / 2 + 1);
        const float sigma_1x = std::max(0.42f, 0.56f * j.psf_sigma);
        snr_gated_rl_bands(j.rgb_2x_out, H, W, iters_1x, sigma_1x, 0.15f, j.out_resid_noise_2x, nt,
                           sc.rl_ws, rlg_q.data(), rlt_q.data(), Hq, Wq, j.is_astro, j.olpf_mode);
        if (out_rl_ws && sc.rl_ws.lum0.n > out_rl_ws->lum0.n) {
            std::swap(*out_rl_ws, sc.rl_ws);
        }
    }
    cost_mark(5);
    return true;
}

} // namespace heraw_cpu
