// Shared CPU/GPU camera-linear Suite stages. C++20, header-only.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#include "heraw_cpu_cache.hpp"
#include "heraw_types.hpp"

namespace heraw_core {

using Frames = std::vector<std::vector<float>>;
using RangeTask = std::function<void(int, int)>;
// The callback must execute each index exactly once and join before returning.
struct AdcDomain {
    int begin = 0;
    int end = 0;
};
struct Noise;
struct Execution {
    int tile = 64;
    std::function<void(int, const RangeTask&)> parallel;
    int diagnostic_stride = 1; // Forward-error telemetry only; updates use all samples.
    std::function<bool(const float*,Frames&)> sensor_residual;
    std::function<bool(Frames&, int, int, const uint8_t*, const Frames&, const Frames&, const Frames&, const Noise&, struct StageStats&)> silicon_cleanup;
    std::vector<AdcDomain> row_adc_domains;
    std::vector<AdcDomain> col_adc_domains;
    const std::vector<std::array<int, 2>>* crop_shifts_yx = nullptr;
};
struct Noise {
    float read_variance = 1e-6f;
    float shot = 0.0f;
    // Optional N-element arrays after exposure normalization. Caller owns them.
    const float* frame_read_variances = nullptr;
    const float* frame_shot_coefficients = nullptr;
    const float* frame_saturation_levels = nullptr;
    float quad = 0.0f;
    float variance(float signal) const {
        const float s = std::max(0.0f, signal);
        return std::max(1e-12f, read_variance + shot * s + quad * s * s);
    }
    float frame_variance(std::size_t n, float signal) const {
        const float read = frame_read_variances ? frame_read_variances[n] : read_variance;
        const float gain = frame_shot_coefficients ? frame_shot_coefficients[n] : shot;
        const float s = std::max(0.0f, signal);
        return std::max(1e-12f, read + gain * s + quad * s * s);
    }
    bool unsaturated(std::size_t n, float signal) const {
        return !frame_saturation_levels || signal < frame_saturation_levels[n];
    }
};
struct ExposureStats {
    std::vector<float> gains; // Multiplier applied to each source, reference = 1.
    std::vector<float> variance_scales;
    std::vector<float> read_variances, shot_coefficients, saturation_levels;
    std::size_t samples = 0;
};
struct alignas(64) StageStats {
    std::size_t samples = 0, changed = 0, rejected = 0;
    double before = 0.0, after = 0.0, rms_update = 0.0;
    double noise_variance = 0.0, signal_power = 0.0;
    std::size_t peak_scratch_bytes = 0; // Per worker, excludes caller buffers.
    int iterations = 0;
    std::size_t candidate_samples = 0, index_bytes = 0;
    std::size_t gls_active_tiles = 0, gls_total_tiles = 0;
    std::vector<uint32_t> m5a_tile_stats_it0;
    // C6: fill/transform/filter worker sums. C1: index/diagnostics/update wall time.
    std::array<double,3> worker_seconds{};
};
struct HalfStackOptions {
    float strength = 1.0f;
    float effective_frames = 0.0f;
    bool phase_balanced = false;
    // Optional H2*W2 static/effective-count maps, in reference coordinates.
    const float* effective_count = nullptr;
    const float* static_weight = nullptr;
    // Optional 16-bin power response of the reconstruction kernel, DC first.
    const float* kernel_power = nullptr;
    const float* fusion_eta=nullptr;
    int fusion_eta_h=0,fusion_eta_w=0;
};
struct SpatialPsfZone {
    // Normalized image coordinates [0,1], sigma in RGB2x pixels, radians.
    float cx = .5f, cy = .5f;
    float sigma_major_2x = 0, sigma_minor_2x = 0, angle = 0;
    bool valid = false;
};

// Power transfer in the native 4x4 Walsh order, DC=1. Covariance units
// are squared output pixels. The inverse-covariance overload converts
// reconstruction precision (usually in RAW pixels) using pixel_scale=2.
std::array<float, 16> kernel_power_from_covariance(float cov_xx, float cov_xy,
                                                  float cov_yy,
                                                  float minimum_power = .02f);
std::array<float, 16> kernel_power_from_inverse_covariance(float inv_xx,
                                                          float inv_xy,
                                                          float inv_yy,
                                                          float pixel_scale = 2.0f,
                                                          float minimum_power = .02f);
// Compact measured Gaussian PSF, support ceil(3*sigma) capped at 12 pixels.
// Noise is the effective noise of rgb2x. Invalid/unmeasured zones are skipped.
// Additive matched residual descent preserves signed camera-linear values.
StageStats spatial_psf_deconvolve(float* rgb2x, int H2, int W2,
                                 const std::vector<SpatialPsfZone>& zones,
                                 const Noise& noise, int iterations = 1,
                                 float strength = .7f,
                                 const Execution& execution = {});

// H1/W1 are even RAW dimensions; RGB2x is interleaved camera-linear RGB,
// H2=2*H1, W2=2*W1. Signed samples are retained by all stages.
// fy/fx/mw have N planes of (H1/2)*(W1/2), or are empty (identity/unit).
// Flow is reference -> source, in half-resolution pixels. A RAW coordinate
// (r,c) reads flow at (r/2,c/2), and source=(r,c)+2*(fy,fx).
// CFA is the sensor-origin 6x6 repeating table, R=0 G=1 B=2.
ExposureStats exposure_normalize(Frames& raw, Frames& g_halfs, int H1, int W1,
                                const Noise& noise = {}, const Frames& fy = {},
                                const Frames& fx = {}, const Frames& mw = {},
                                const Execution& execution = {});
StageStats silicon_residual_cleanup(Frames& raw, int H1, int W1,
                                   const uint8_t* cfa6x6, const Frames& fy,
                                   const Frames& fx, const Frames& mw, const Noise& noise,
                                   const float* scene_rgb2x = nullptr,
                                   const Execution& execution = {});
StageStats silicon_flatfield_dust_prnu_cleanup(Frames& raw, int H1, int W1,
                                              const uint8_t* cfa6x6, const Frames& fy,
                                              const Frames& fx, const Frames& mw, const Noise& noise,
                                              const Execution& execution = {},
                                              const std::vector<std::array<int, 2>>* crop_shifts_yx = nullptr);
StageStats isoplanatic_lucky_weights(const Frames& g_halfs, int Hh, int Wh,
                                     const Frames& fy, const Frames& fx,
                                     const Noise& noise, Frames& mw_half,
                                     float keep_fraction = 0.25f,
                                     const Execution& execution = {});
StageStats row_rolling_shutter_smooth(Frames& fy, Frames& fx, const Frames& mw,
                                    int Hh, int Wh, float strength = 0.5f,
                                    const Execution& execution = {});
// Four interleaved directions, or one caller-selected direction per pixel.
StageStats directional_lucky_weights(const Frames& g_halfs, int Hh, int Wh,
                                     const Frames& fy, const Frames& fx,
                                     const Noise& noise, Frames& weights,
                                      const Execution& execution = {},
                                      const uint8_t* selected_direction = nullptr,
                                      const Frames* motion_mask = nullptr);
StageStats compact_ibp(const Frames& raw, int H1, int W1,
                       const uint8_t* cfa6x6, const Frames& fy,
                       const Frames& fx, const Frames& mw, const Noise& noise,
                       float* rgb2x, int iterations = 1,
                       const Execution& execution = {});
StageStats color_line_refine(float* rgb2x, int H2, int W2, const Noise& noise,
                            float strength = 0.25f,
                            const Execution& execution = {});
// Caller can provide independent reconstructed halves, or use the RAW overload
// below to reconstruct small half-stack tiles without N full RGB canvases.
StageStats half_stack_denoise(float* rgb2x, const float* half_a,
                             const float* half_b, int H2, int W2, const Noise& noise,
                             const HalfStackOptions& options = {},
                             const Execution& execution = {});
StageStats half_stack_denoise(const Frames& raw, int H1, int W1,
                             const uint8_t* cfa6x6, const Frames& fy,
                             const Frames& fx, const Frames& mw, const Noise& noise,
                             float* rgb2x, const HalfStackOptions& options = {},
                             const Execution& execution = {});

namespace detail {
inline int clamp(int x, int n) { return std::max(0, std::min(n - 1, x)); }
inline float clamp01(float x) { return std::max(0.0f, std::min(1.0f, x)); }
inline void run(int n, const Execution& e, const RangeTask& f) {
    if (e.parallel) e.parallel(n, f); else f(0, n);
}
inline void shape(int h, int w) {
    if (h < 1 || w < 1 || h > (1 << 25) || w > (1 << 25))
        throw std::invalid_argument("invalid image dimensions");
}
inline void planes(const Frames& p, std::size_t n, std::size_t size,
                   bool optional = true) {
    if (optional && p.empty()) return;
    if (p.size() != n) throw std::invalid_argument("plane count mismatch");
    for (const auto& v : p)
        if (v.size() != size) throw std::invalid_argument("plane size mismatch");
}
inline void validate(const Frames& raw, int h, int w, const uint8_t* cfa,
                     const Frames& fy, const Frames& fx, const Frames& mw) {
    shape(h, w);
    if ((h & 1) || (w & 1) || raw.empty())
        throw std::invalid_argument("RAW dimensions must be even and stack nonempty");
    planes(raw, raw.size(), std::size_t(h) * w, false);
    const auto half = std::size_t(h / 2) * (w / 2);
    planes(fy, raw.size(), half); planes(fx, raw.size(), half);
    planes(mw, raw.size(), half);
    if (fy.empty() != fx.empty()) throw std::invalid_argument("flow pair required");
    if (cfa) for (int k = 0; k < 36; ++k)
        if (cfa[k] > 2) throw std::invalid_argument("invalid CFA color");
}
inline float sample(const float* a, int h, int w, float y, float x,
                    int stride = 1, int channel = 0) {
    y = std::max(0.0f, std::min(float(h - 1), y));
    x = std::max(0.0f, std::min(float(w - 1), x));
    const int r = int(y), c = int(x), r1 = std::min(r + 1, h - 1),
              c1 = std::min(c + 1, w - 1);
    const float ty = y - r, tx = x - c;
    const float oty = 1.0f - ty, otx = 1.0f - tx;
    auto at = [&](int yy, int xx) { return a[(std::size_t(yy) * w + xx) * stride + channel]; };
    return std::fma(oty, std::fma(otx, at(r, c), tx * at(r, c1)),
                    ty * std::fma(otx, at(r1, c), tx * at(r1, c1)));
}
inline float field(const Frames& p, std::size_t n, int h, int w,
                   float y, float x, float fallback = 0.0f) {
    return p.empty() ? fallback : sample(p[n].data(), h, w, y, x);
}
inline bool inside(float y, float x, int h, int w) {
    return std::isfinite(y) && std::isfinite(x) && y >= 0 && x >= 0 &&
           y <= h - 1 && x <= w - 1;
}
inline float median(std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    auto m = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), m, v.end());
    return *m;
}
#if HERAW_AVX512_ENABLED
__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,avx512cd,fma")))
inline bool plane_all_finite_lt_avx512(const float* p, std::size_t n, float upper_exclusive) {
    std::size_t i = 0;
    const __m512 up_v = _mm512_set1_ps(upper_exclusive);
    __mmask16 ok_all = 0xFFFFu;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(p + i);
        const __mmask16 non_fin = _mm512_fpclass_ps_mask(x, 0x99); // QNaN | +Inf | -Inf | SNaN
        const __mmask16 lt = _mm512_cmp_ps_mask(x, up_v, _CMP_LT_OQ);
        ok_all = __mmask16(ok_all & (~non_fin) & lt);
    }
    if (ok_all != 0xFFFFu) return false;
    for (; i < n; ++i) {
        if (!std::isfinite(p[i]) || !(p[i] < upper_exclusive)) return false;
    }
    return true;
}

__attribute__((target("avx512f,avx512vl,fma")))
inline void scale_ci_w_avx512(
    const float* __restrict ci, const float* __restrict sqrt_inv_hp,
    float* __restrict ci_w, std::size_t n_blocks
) {
    const __m512 w = _mm512_loadu_ps(sqrt_inv_hp);
    for (std::size_t bi = 0; bi < n_blocks; ++bi) {
        _mm512_storeu_ps(ci_w + bi * 16, _mm512_mul_ps(_mm512_loadu_ps(ci + bi * 48), w));
    }
}

__attribute__((target("avx512f,avx512vl,fma")))
inline void compute_hsum_row_avx512(const float* __restrict row_ci, float* __restrict dst_row, int bw) {
    for (int bx = 1; bx < bw - 1; ++bx) {
        const float* p0 = row_ci + std::size_t(bx - 1) * 48;
        const float* p1 = p0 + 48;
        const float* p2 = p1 + 48;
        float* d = dst_row + std::size_t(bx) * 48;
        for (int kf = 0; kf < 48; kf += 16) {
            const __m512 v0 = _mm512_loadu_ps(p0 + kf);
            const __m512 v1 = _mm512_loadu_ps(p1 + kf);
            const __m512 v2 = _mm512_loadu_ps(p2 + kf);
            _mm512_storeu_ps(d + kf, _mm512_fmadd_ps(v2, v2, _mm512_fmadd_ps(v1, v1, _mm512_mul_ps(v0, v0))));
        }
    }
}
#endif

inline bool plane_all_finite_lt(std::span<const float> v, float upper_exclusive) {
    const float* p = v.data();
    const std::size_t n = v.size();
#if HERAW_AVX512_ENABLED
    if (heraw_cache::use_avx512()) {
        return plane_all_finite_lt_avx512(p, n, upper_exclusive);
    }
#endif
    std::size_t i = 0;
#if defined(__aarch64__)
    const float32x4_t up_v = vdupq_n_f32(upper_exclusive);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t ok_all = vdupq_n_u32(0xFFFFFFFFu);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(p + i);
        const uint32x4_t fin = vmvnq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(x), exp_mask), exp_mask));
        ok_all = vandq_u32(ok_all, vandq_u32(fin, vcltq_f32(x, up_v)));
    }
    if (vminvq_u32(ok_all) == 0) return false;
#elif defined(__AVX2__)
    const __m256 up_v = _mm256_set1_ps(upper_exclusive);
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256 ok_all = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(p + i);
        const __m256i xi = _mm256_castps_si256(x);
        const __m256 fin = _mm256_castsi256_ps(_mm256_xor_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(xi, exp_mask), exp_mask), _mm256_set1_epi32(-1)));
        ok_all = _mm256_and_ps(ok_all, _mm256_and_ps(fin, _mm256_cmp_ps(x, up_v, _CMP_LT_OQ)));
    }
    if (_mm256_movemask_ps(ok_all) != 0xFF) return false;
#endif
    for (; i < n; ++i) {
        if (!std::isfinite(p[i]) || !(p[i] < upper_exclusive)) return false;
    }
    return true;
}

inline void inverse_flow(const Frames& fy, const Frames& fx, std::size_t n,
                         int h, int w, float sy, float sx, float& ry, float& rx) {
    ry = sy; rx = sx;
    if (fy.empty()) return;
    const float* py = fy[n].data();
    const float* px = fx[n].data();
    const float h_max = float(h - 1), w_max = float(w - 1);
    int prev_r = -1, prev_c = -1;
    float py00 = 0, py01 = 0, py10 = 0, py11 = 0;
    float px00 = 0, px01 = 0, px10 = 0, px11 = 0;
    for (int k = 0; k < 5; ++k) {
        const float y = std::max(0.0f, std::min(h_max, ry * .5f));
        const float x = std::max(0.0f, std::min(w_max, rx * .5f));
        const int r = int(y), c = int(x);
        if (r != prev_r || c != prev_c) {
            prev_r = r; prev_c = c;
            const int r1 = std::min(r + 1, h - 1), c1 = std::min(c + 1, w - 1);
            const std::size_t i00 = std::size_t(r) * w + c, i01 = std::size_t(r) * w + c1;
            const std::size_t i10 = std::size_t(r1) * w + c, i11 = std::size_t(r1) * w + c1;
            py00 = py[i00]; py01 = py[i01]; py10 = py[i10]; py11 = py[i11];
            px00 = px[i00]; px01 = px[i01]; px10 = px[i10]; px11 = px[i11];
        }
        const float ty = y - r, tx = x - c;
        const float oty = 1.0f - ty, otx = 1.0f - tx;
        const float dy = std::fma(oty, std::fma(otx, py00, tx * py01), ty * std::fma(otx, py10, tx * py11));
        const float dx = std::fma(oty, std::fma(otx, px00, tx * px01), ty * std::fma(otx, px10, tx * px11));
        const float next_y = std::fma(-2.0f, dy, sy), next_x = std::fma(-2.0f, dx, sx);
        const bool settled = std::fabs(next_y - ry) <= 1e-7f && std::fabs(next_x - rx) <= 1e-7f;
        ry = next_y; rx = next_x;
        if (settled) break;
    }
}

inline void inverse_flow4(const float* py, const float* px, int h, int w,
                          float sy, float sx0, float ry_out[4], float rx_out[4]) {
#if defined(__aarch64__)
    if(sy>=0.f && sx0>=0.f && sy<float(2*h) && sx0<float(2*w)-3.f){
        const int r=int(sy*.5f),c=int(sx0*.5f);
        if(r+1<h && c+3<w){
            const size_t i=size_t(r)*w+c;
            uint32x4_t bits=vorrq_u32(vreinterpretq_u32_f32(vld1q_f32(py+i)),vreinterpretq_u32_f32(vld1q_f32(px+i)));
            bits=vorrq_u32(bits,vreinterpretq_u32_f32(vld1q_f32(py+i+w)));
            bits=vorrq_u32(bits,vreinterpretq_u32_f32(vld1q_f32(px+i+w)));
            if(vmaxvq_u32(vshlq_n_u32(bits,1))==0u){
                vst1q_f32(ry_out,vdupq_n_f32(sy));rx_out[0]=sx0;rx_out[1]=sx0+1.f;
                rx_out[2]=sx0+2.f;rx_out[3]=sx0+3.f;return;
            }
        }
    }
    const float32x4_t zero_v = vdupq_n_f32(0.0f);
    const float32x4_t one_v = vdupq_n_f32(1.0f);
    const float32x4_t two_v = vdupq_n_f32(2.0f);
    const float32x4_t half_v = vdupq_n_f32(0.5f);
    const float32x4_t eps_v = vdupq_n_f32(1e-7f);
    const float32x4_t hmax_v = vdupq_n_f32(float(h - 1));
    const float32x4_t wmax_v = vdupq_n_f32(float(w - 1));
    const float32x4_t sy_v = vdupq_n_f32(sy);
    const float sx_init[4] = {sx0, sx0 + 1.0f, sx0 + 2.0f, sx0 + 3.0f};
    const float32x4_t sx_v = vld1q_f32(sx_init);
    float32x4_t ry_v = sy_v, rx_v = sx_v;
    uint32x4_t active = vdupq_n_u32(0xFFFFFFFFu);
    const uint8x16_t byte_seq = {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3};
    for (int k = 0; k < 5; ++k) {
        const float32x4_t y_v = vminq_f32(hmax_v, vmaxq_f32(zero_v, vmulq_f32(ry_v, half_v)));
        const float32x4_t x_v = vminq_f32(wmax_v, vmaxq_f32(zero_v, vmulq_f32(rx_v, half_v)));
        const int32x4_t r_i = vcvtq_s32_f32(y_v);
        const int32x4_t c_i = vcvtq_s32_f32(x_v);
        const float32x4_t ty = vsubq_f32(y_v, vcvtq_f32_s32(r_i));
        const float32x4_t tx = vsubq_f32(x_v, vcvtq_f32_s32(c_i));
        const float32x4_t oty = vsubq_f32(one_v, ty);
        const float32x4_t otx = vsubq_f32(one_v, tx);
        float32x4_t py00, py01, py10, py11, px00, px01, px10, px11;
        const int r_min = vminvq_s32(r_i), r_max = vmaxvq_s32(r_i);
        const int c_min = vminvq_s32(c_i), c_max = vmaxvq_s32(c_i);
        if (r_min == r_max && c_max <= c_min + 2 && c_min >= 0 && c_min + 3 < w) [[likely]] {
            const int r1 = std::min(r_min + 1, h - 1);
            const std::size_t off0 = std::size_t(r_min) * w + c_min;
            const std::size_t off1 = std::size_t(r1) * w + c_min;
            const uint32x4_t dc4 = vreinterpretq_u32_s32(vshlq_n_s32(vsubq_s32(c_i, vdupq_n_s32(c_min)), 2));
            const uint8x16_t idx0 = vaddq_u8(vreinterpretq_u8_u32(vmulq_n_u32(dc4, 0x01010101u)), byte_seq);
            const uint8x16_t idx1 = vaddq_u8(idx0, vdupq_n_u8(4));
            const uint8x16_t vy0 = vreinterpretq_u8_f32(vld1q_f32(py + off0));
            const uint8x16_t vy1 = vreinterpretq_u8_f32(vld1q_f32(py + off1));
            const uint8x16_t vx0 = vreinterpretq_u8_f32(vld1q_f32(px + off0));
            const uint8x16_t vx1 = vreinterpretq_u8_f32(vld1q_f32(px + off1));
            py00 = vreinterpretq_f32_u8(vqtbl1q_u8(vy0, idx0));
            py01 = vreinterpretq_f32_u8(vqtbl1q_u8(vy0, idx1));
            py10 = vreinterpretq_f32_u8(vqtbl1q_u8(vy1, idx0));
            py11 = vreinterpretq_f32_u8(vqtbl1q_u8(vy1, idx1));
            px00 = vreinterpretq_f32_u8(vqtbl1q_u8(vx0, idx0));
            px01 = vreinterpretq_f32_u8(vqtbl1q_u8(vx0, idx1));
            px10 = vreinterpretq_f32_u8(vqtbl1q_u8(vx1, idx0));
            px11 = vreinterpretq_f32_u8(vqtbl1q_u8(vx1, idx1));
        } else {
            int rl[4], cl[4];
            vst1q_s32(rl, r_i); vst1q_s32(cl, c_i);
            float ay00[4], ay01[4], ay10[4], ay11[4], ax00[4], ax01[4], ax10[4], ax11[4];
            for (int l = 0; l < 4; ++l) {
                const int r = rl[l], c = cl[l];
                const int r1 = std::min(r + 1, h - 1), c1 = std::min(c + 1, w - 1);
                const std::size_t i00 = std::size_t(r) * w + c, i01 = std::size_t(r) * w + c1;
                const std::size_t i10 = std::size_t(r1) * w + c, i11 = std::size_t(r1) * w + c1;
                ay00[l] = py[i00]; ay01[l] = py[i01]; ay10[l] = py[i10]; ay11[l] = py[i11];
                ax00[l] = px[i00]; ax01[l] = px[i01]; ax10[l] = px[i10]; ax11[l] = px[i11];
            }
            py00 = vld1q_f32(ay00); py01 = vld1q_f32(ay01); py10 = vld1q_f32(ay10); py11 = vld1q_f32(ay11);
            px00 = vld1q_f32(ax00); px01 = vld1q_f32(ax01); px10 = vld1q_f32(ax10); px11 = vld1q_f32(ax11);
        }
        const float32x4_t dy = vfmaq_f32(vmulq_f32(ty, vfmaq_f32(vmulq_f32(tx, py11), otx, py10)),
                                         oty, vfmaq_f32(vmulq_f32(tx, py01), otx, py00));
        const float32x4_t dx = vfmaq_f32(vmulq_f32(ty, vfmaq_f32(vmulq_f32(tx, px11), otx, px10)),
                                         oty, vfmaq_f32(vmulq_f32(tx, px01), otx, px00));
        const float32x4_t ny = vbslq_f32(active, vfmsq_f32(sy_v, two_v, dy), ry_v);
        const float32x4_t nx = vbslq_f32(active, vfmsq_f32(sx_v, two_v, dx), rx_v);
        const uint32x4_t moving = vcgtq_f32(vmaxq_f32(vabdq_f32(ny, ry_v), vabdq_f32(nx, rx_v)), eps_v);
        active = vandq_u32(active, moving);
        ry_v = ny; rx_v = nx;
        if (vmaxvq_u32(active) == 0) break;
    }
    vst1q_f32(ry_out, ry_v);
    vst1q_f32(rx_out, rx_v);
#elif defined(__AVX2__)
    const __m128 zero_v = _mm_setzero_ps();
    const __m128 one_v = _mm_set1_ps(1.0f);
    const __m128 two_v = _mm_set1_ps(2.0f);
    const __m128 half_v = _mm_set1_ps(0.5f);
    const __m128 hmax_v = _mm_set1_ps(float(h - 1));
    const __m128 wmax_v = _mm_set1_ps(float(w - 1));
    const __m128 sy_v = _mm_set1_ps(sy);
    const __m128 sx_v = _mm_setr_ps(sx0, sx0 + 1.0f, sx0 + 2.0f, sx0 + 3.0f);
    const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 eps_v = _mm_set1_ps(1e-7f);
    __m128 ry_v = sy_v, rx_v = sx_v;
    __m128 active = _mm_castsi128_ps(_mm_set1_epi32(-1));
    for (int k = 0; k < 5; ++k) {
        const __m128 y_v = _mm_min_ps(hmax_v, _mm_max_ps(zero_v, _mm_mul_ps(ry_v, half_v)));
        const __m128 x_v = _mm_min_ps(wmax_v, _mm_max_ps(zero_v, _mm_mul_ps(rx_v, half_v)));
        const __m128i r_i = _mm_cvttps_epi32(y_v);
        const __m128i c_i = _mm_cvttps_epi32(x_v);
        const __m128 ty = _mm_sub_ps(y_v, _mm_cvtepi32_ps(r_i));
        const __m128 tx = _mm_sub_ps(x_v, _mm_cvtepi32_ps(c_i));
        const __m128 oty = _mm_sub_ps(one_v, ty);
        const __m128 otx = _mm_sub_ps(one_v, tx);
        int rl[4], cl[4];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(rl), r_i);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(cl), c_i);
        __m128 py00, py01, py10, py11, px00, px01, px10, px11;
        const int r0 = rl[0], c_min = std::min({cl[0], cl[1], cl[2], cl[3]});
        const int c_max = std::max({cl[0], cl[1], cl[2], cl[3]});
        if (rl[1] == r0 && rl[2] == r0 && rl[3] == r0 && c_max <= c_min + 2 && c_min >= 0 && c_min + 3 < w) [[likely]] {
            const int r1 = std::min(r0 + 1, h - 1);
            const std::size_t off0 = std::size_t(r0) * w + c_min;
            const std::size_t off1 = std::size_t(r1) * w + c_min;
            const __m128i dc = _mm_sub_epi32(c_i, _mm_set1_epi32(c_min));
            const __m128i dc1 = _mm_add_epi32(dc, _mm_set1_epi32(1));
            const __m128 vy0 = _mm_loadu_ps(py + off0), vy1 = _mm_loadu_ps(py + off1);
            const __m128 vx0 = _mm_loadu_ps(px + off0), vx1 = _mm_loadu_ps(px + off1);
            py00 = _mm_permutevar_ps(vy0, dc); py01 = _mm_permutevar_ps(vy0, dc1);
            py10 = _mm_permutevar_ps(vy1, dc); py11 = _mm_permutevar_ps(vy1, dc1);
            px00 = _mm_permutevar_ps(vx0, dc); px01 = _mm_permutevar_ps(vx0, dc1);
            px10 = _mm_permutevar_ps(vx1, dc); px11 = _mm_permutevar_ps(vx1, dc1);
        } else {
            float ay00[4], ay01[4], ay10[4], ay11[4], ax00[4], ax01[4], ax10[4], ax11[4];
            for (int l = 0; l < 4; ++l) {
                const int r = rl[l], c = cl[l];
                const int r1 = std::min(r + 1, h - 1), c1 = std::min(c + 1, w - 1);
                const std::size_t i00 = std::size_t(r) * w + c, i01 = std::size_t(r) * w + c1;
                const std::size_t i10 = std::size_t(r1) * w + c, i11 = std::size_t(r1) * w + c1;
                ay00[l] = py[i00]; ay01[l] = py[i01]; ay10[l] = py[i10]; ay11[l] = py[i11];
                ax00[l] = px[i00]; ax01[l] = px[i01]; ax10[l] = px[i10]; ax11[l] = px[i11];
            }
            py00 = _mm_loadu_ps(ay00); py01 = _mm_loadu_ps(ay01); py10 = _mm_loadu_ps(ay10); py11 = _mm_loadu_ps(ay11);
            px00 = _mm_loadu_ps(ax00); px01 = _mm_loadu_ps(ax01); px10 = _mm_loadu_ps(ax10); px11 = _mm_loadu_ps(ax11);
        }
        const __m128 dy = _mm_fmadd_ps(oty, _mm_fmadd_ps(otx, py00, _mm_mul_ps(tx, py01)),
                                       _mm_mul_ps(ty, _mm_fmadd_ps(otx, py10, _mm_mul_ps(tx, py11))));
        const __m128 dx = _mm_fmadd_ps(oty, _mm_fmadd_ps(otx, px00, _mm_mul_ps(tx, px01)),
                                       _mm_mul_ps(ty, _mm_fmadd_ps(otx, px10, _mm_mul_ps(tx, px11))));
        const __m128 ny = _mm_blendv_ps(ry_v, _mm_fnmadd_ps(two_v, dy, sy_v), active);
        const __m128 nx = _mm_blendv_ps(rx_v, _mm_fnmadd_ps(two_v, dx, sx_v), active);
        const __m128 err = _mm_max_ps(_mm_and_ps(_mm_sub_ps(ny, ry_v), abs_mask),
                                      _mm_and_ps(_mm_sub_ps(nx, rx_v), abs_mask));
        active = _mm_and_ps(active, _mm_cmpgt_ps(err, eps_v));
        ry_v = ny; rx_v = nx;
        if (_mm_movemask_ps(active) == 0) break;
    }
    _mm_storeu_ps(ry_out, ry_v);
    _mm_storeu_ps(rx_out, rx_v);
#else
    const float h_max = float(h - 1), w_max = float(w - 1);
    for (int l = 0; l < 4; ++l) {
        const float sx = sx0 + float(l);
        float ry = sy, rx = sx;
        int prev_r = -1, prev_c = -1;
        float py00 = 0, py01 = 0, py10 = 0, py11 = 0;
        float px00 = 0, px01 = 0, px10 = 0, px11 = 0;
        for (int k = 0; k < 5; ++k) {
            const float y = std::max(0.0f, std::min(h_max, ry * .5f));
            const float x = std::max(0.0f, std::min(w_max, rx * .5f));
            const int r = int(y), c = int(x);
            if (r != prev_r || c != prev_c) {
                prev_r = r; prev_c = c;
                const int r1 = std::min(r + 1, h - 1), c1 = std::min(c + 1, w - 1);
                const std::size_t i00 = std::size_t(r) * w + c, i01 = std::size_t(r) * w + c1;
                const std::size_t i10 = std::size_t(r1) * w + c, i11 = std::size_t(r1) * w + c1;
                py00 = py[i00]; py01 = py[i01]; py10 = py[i10]; py11 = py[i11];
                px00 = px[i00]; px01 = px[i01]; px10 = px[i10]; px11 = px[i11];
            }
            const float ty = y - r, tx = x - c;
            const float oty = 1.0f - ty, otx = 1.0f - tx;
            const float dy = std::fma(oty, std::fma(otx, py00, tx * py01), ty * std::fma(otx, py10, tx * py11));
            const float dx = std::fma(oty, std::fma(otx, px00, tx * px01), ty * std::fma(otx, px10, tx * px11));
            const float next_y = std::fma(-2.0f, dy, sy), next_x = std::fma(-2.0f, dx, sx);
            const bool settled = std::fabs(next_y - ry) <= 1e-7f && std::fabs(next_x - rx) <= 1e-7f;
            ry = next_y; rx = next_x;
            if (settled) break;
        }
        ry_out[l] = ry; rx_out[l] = rx;
    }
#endif
}
inline float raw_color(const std::vector<float>& a, int h, int w,
                       const uint8_t* cfa, float y, float x, int color,
                       const Noise* noise=nullptr,std::size_t frame=0) {
    const int iy = int(std::floor(y)), ix = int(std::floor(x));
    const int r_lo = std::max(0, iy - 2), r_hi = std::min(h - 1, iy + 3);
    const int c_lo = std::max(0, ix - 2), c_hi = std::min(w - 1, ix + 3);
    float kx[6];
    int cm[6];
    for (int c = c_lo; c <= c_hi; ++c) {
        kx[c - c_lo] = std::max(0.0f, 3.0f - std::fabs(c - x));
        cm[c - c_lo] = c % 6;
    }
    float sum = 0, weight = 0;
    for (int r = r_lo; r <= r_hi; ++r) {
        const float ky = std::max(0.0f, 3.0f - std::fabs(r - y));
        if (ky <= 0.0f) continue;
        const uint8_t* rcfa = cfa + (r % 6) * 6;
        const float* row = a.data() + std::size_t(r) * w;
        for (int c = c_lo; c <= c_hi; ++c) {
            if (rcfa[cm[c - c_lo]] == color) {
                const float k = ky * kx[c - c_lo];
                const float value = row[c];
                if (std::isfinite(value) && (!noise||noise->unsaturated(frame,value))) {
                    sum += k * value; weight += k;
                }
            }
        }
    }
    return weight > 0 ? sum / weight : 0;
}
inline std::array<float,3> raw_rgb(const std::vector<float>& a,int h,int w,
                                 const uint8_t* cfa,float y,float x) {
    const int iy=int(std::floor(y)),ix=int(std::floor(x));
    const int r_lo=std::max(0,iy-2),r_hi=std::min(h-1,iy+3);
    const int c_lo=std::max(0,ix-2),c_hi=std::min(w-1,ix+3);
    const int cw = c_hi - c_lo + 1;
    float kx[6];
    int cm[6];
    int cmod = c_lo % 6;
    for(int dc=0;dc<cw;++dc) {
        kx[dc]=std::max(0.0f,3-std::fabs((c_lo+dc)-x));
        cm[dc]=cmod;
        if(++cmod==6) cmod=0;
    }
    std::array<float,3> sum{},weight{};
    int rmod = r_lo % 6;
    for(int r=r_lo;r<=r_hi;++r) {
        const float ky=std::max(0.0f,3-std::fabs(r-y));
        const int cur_rmod = rmod;
        if(++rmod==6) rmod=0;
        if(ky<=0.0f) continue;
        const uint8_t* rcfa=cfa+cur_rmod*6;
        const float* row=a.data()+std::size_t(r)*w+c_lo;
        for(int dc=0;dc<cw;++dc) {
            const float value=row[dc];
            if(!std::isfinite(value)) continue;
            const int channel=rcfa[cm[dc]];
            const float k=ky*kx[dc];
            sum[channel]+=k*value;weight[channel]+=k;
        }
    }
    for(int k=0;k<3;++k) sum[k]=weight[k]>0?sum[k]/weight[k]:0;
    return sum;
}
inline float median_small(float* v, int n) {
    if (n <= 0) return 0.0f;
    for (int i = 1; i < n; ++i) {
        const float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; --j; }
        v[j + 1] = key;
    }
    return v[n / 2];
}
inline std::array<float,3> raw_rgb_bayer(const std::vector<float>& a, int h, int w,
                                         const uint8_t* cfa, float y, float x) {
    const int iy = int(std::floor(y)), ix = int(std::floor(x));
    if (iy < 2 || iy + 3 >= h || ix < 2 || ix + 3 >= w)
        return raw_rgb(a, h, w, cfa, y, x);
    const float fy = y - float(iy), fx = x - float(ix);
    const float kx0 = 1.0f - fx, kx1 = 2.0f - fx, kx2 = 3.0f - fx;
    const float kx3 = 2.0f + fx, kx4 = 1.0f + fx, kx5 = fx;
    const float ky0 = 1.0f - fy, ky1 = 2.0f - fy, ky2 = 3.0f - fy;
    const float ky3 = 2.0f + fy, ky4 = 1.0f + fy, ky5 = fy;
    const int r_lo = iy - 2, c_lo = ix - 2;
    const float* base = a.data() + std::size_t(r_lo) * w + c_lo;
    float he[6], ho[6];
    for (int dr = 0; dr < 6; ++dr) {
        const float* rptr = base + std::size_t(dr) * w;
        he[dr] = kx0 * rptr[0] + kx2 * rptr[2] + kx4 * rptr[4];
        ho[dr] = kx1 * rptr[1] + kx3 * rptr[3] + kx5 * rptr[5];
    }
    const float s_ee = ky0 * he[0] + ky2 * he[2] + ky4 * he[4];
    const float s_eo = ky0 * ho[0] + ky2 * ho[2] + ky4 * ho[4];
    const float s_oe = ky1 * he[1] + ky3 * he[3] + ky5 * he[5];
    const float s_oo = ky1 * ho[1] + ky3 * ho[3] + ky5 * ho[5];
    if (!std::isfinite(s_ee + s_eo + s_oe + s_oo))
        return raw_rgb(a, h, w, cfa, y, x);
    const int pr = r_lo & 1, pc = c_lo & 1;
    const int c_ee = cfa[pr * 6 + pc];
    const int c_eo = cfa[pr * 6 + (pc ^ 1)];
    const int c_oe = cfa[(pr ^ 1) * 6 + pc];
    const int c_oo = cfa[(pr ^ 1) * 6 + (pc ^ 1)];
    const float wy_e = 5.0f - fy, wy_o = 4.0f + fy;
    const float wx_e = 5.0f - fx, wx_o = 4.0f + fx;
    std::array<float,3> sum{}, weight{};
    sum[c_ee] += s_ee; weight[c_ee] += wy_e * wx_e;
    sum[c_eo] += s_eo; weight[c_eo] += wy_e * wx_o;
    sum[c_oe] += s_oe; weight[c_oe] += wy_o * wx_e;
    sum[c_oo] += s_oo; weight[c_oo] += wy_o * wx_o;
    return {weight[0] > 0 ? sum[0] / weight[0] : 0.0f,
            weight[1] > 0 ? sum[1] / weight[1] : 0.0f,
            weight[2] > 0 ? sum[2] / weight[2] : 0.0f};
}
inline void add_stats(StageStats& a, const StageStats& b) {
    a.samples += b.samples; a.changed += b.changed; a.rejected += b.rejected;
    a.before += b.before; a.after += b.after;
    a.rms_update += b.rms_update; a.noise_variance += b.noise_variance;
    a.signal_power += b.signal_power;
    a.candidate_samples += b.candidate_samples;
    for(size_t i=0;i<a.worker_seconds.size();++i) a.worker_seconds[i]+=b.worker_seconds[i];
    a.peak_scratch_bytes = std::max(a.peak_scratch_bytes, b.peak_scratch_bytes);
}
} // namespace detail

inline ExposureStats exposure_normalize(Frames& raw, Frames& g, int h, int w,
                                        const Noise& noise, const Frames& fy,
                                        const Frames& fx, const Frames& mw,
                                        const Execution& execution) {
    detail::validate(raw, h, w, nullptr, fy, fx, mw);
    const int hh = h / 2, wh = w / 2;
    detail::planes(g, raw.size(), std::size_t(hh) * wh, false);
    const int n_frames = int(raw.size());
    ExposureStats result;
    result.gains.assign(raw.size(), 1);
    result.variance_scales.assign(raw.size(), 1);
    result.read_variances.assign(raw.size(), noise.read_variance);
    result.shot_coefficients.assign(raw.size(), noise.shot);
    result.saturation_levels.assign(raw.size(), .98f);
    if (noise.frame_read_variances && !raw.empty()) result.read_variances[0] = noise.frame_read_variances[0];
    if (noise.frame_shot_coefficients && !raw.empty()) result.shot_coefficients[0] = noise.frame_shot_coefficients[0];
    if (noise.frame_saturation_levels && !raw.empty()) result.saturation_levels[0] = noise.frame_saturation_levels[0];
    if (n_frames <= 1) return result;

    // All-pairs Fisher-weighted linear ratio bundle adjustment over [low, sat_hi]
    // (computes linear weighted flux sums E[w*gi] / E[w*gj] with 1-pass MAD trim,
    // preventing pixelwise E[log(a/b)] Jensen bias across extreme +/-4 EV brackets).
    const int step = std::max(1, int(std::sqrt(double(hh) * wh / 16384.0)));
    const float rv_base = noise.read_variance > 0 ? noise.read_variance : 1e-8f;
    const float sh_base = noise.shot > 0 ? noise.shot : 0.0f;
    const float low = 4.0f * std::sqrt(rv_base);
    struct PairEdge { int i, j; double log_r, w_tot; std::size_t cnt; };
    std::vector<std::pair<int, int>> pairs;
    if (n_frames <= 16) {
        pairs.reserve(std::size_t(n_frames) * std::size_t(n_frames - 1) / 2);
        for (int i = 0; i < n_frames; ++i)
            for (int j = i + 1; j < n_frames; ++j) pairs.emplace_back(i, j);
    } else {
        pairs.reserve(std::size_t(n_frames) * 3u);
        for (int j = 1; j < n_frames; ++j) pairs.emplace_back(0, j);
        for (int j = 2; j < n_frames; ++j) pairs.emplace_back(j - 1, j);
        for (int j = 9; j < n_frames; ++j) pairs.emplace_back(j - 8, j);
    }
    std::vector<PairEdge> edges(pairs.size());
    detail::run(int(pairs.size()), execution, [&](int begin, int end) {
        std::vector<float> logs, s_a, s_b;
        for (int pid = begin; pid < end; ++pid) {
            const int fi = pairs[pid].first, fj = pairs[pid].second;
            edges[pid] = {fi, fj, 0.0, 0.0, 0};
            auto cell_uncensored_1x = [&](int fn, float yh, float xh, float lim) -> bool {
                if (raw[std::size_t(fn)].size() != std::size_t(h) * std::size_t(w)) return true;
                const int r0_1x = std::clamp(2 * int(std::floor(yh)), 0, std::max(0, h - 4));
                const int c0_1x = std::clamp(2 * int(std::floor(xh)), 0, std::max(0, w - 4));
                const float* p = raw[std::size_t(fn)].data();
                for (int dy = 0; dy < 4 && r0_1x + dy < h; ++dy) {
                    const float* row = p + std::size_t(r0_1x + dy) * std::size_t(w) + c0_1x;
                    for (int dx = 0; dx < 4 && c0_1x + dx < w; ++dx) {
                        if (row[dx] >= lim) return false;
                    }
                }
                return true;
            };
            auto measure_with_sat = [&](float sat_lim) -> bool {
                logs.clear(); s_a.clear(); s_b.clear();
                const float raw_lim = std::min(0.92f, sat_lim + 0.10f);
                for (int r = 0; r < hh; r += step) {
                    for (int c = 0; c < wh; c += step) {
                        const float yi = fi ? (r + detail::field(fy, fi, hh, wh, float(r), float(c))) : float(r);
                        const float xi = fi ? (c + detail::field(fx, fi, hh, wh, float(r), float(c))) : float(c);
                        if (!detail::inside(yi, xi, hh, wh) ||
                            (fi && detail::field(mw, fi, hh, wh, float(r), float(c), 1) < .5f)) continue;
                        const float yj = r + detail::field(fy, fj, hh, wh, float(r), float(c));
                        const float xj = c + detail::field(fx, fj, hh, wh, float(r), float(c));
                        if (!detail::inside(yj, xj, hh, wh) ||
                            detail::field(mw, fj, hh, wh, float(r), float(c), 1) < .5f) continue;
                        if (!cell_uncensored_1x(fi, yi, xi, raw_lim) || !cell_uncensored_1x(fj, yj, xj, raw_lim)) continue;
                        const float a = fi ? detail::sample(g[fi].data(), hh, wh, yi, xi) : g[0][std::size_t(r) * wh + c];
                        const float b = detail::sample(g[fj].data(), hh, wh, yj, xj);
                        if (a > low && b > low && a < sat_lim && b < sat_lim && std::isfinite(a + b)) {
                            logs.push_back(std::log(a / b));
                            s_a.push_back(a); s_b.push_back(b);
                        }
                    }
                }
                return logs.size() >= 8;
            };
            if (!measure_with_sat(0.78f)) {
                if (!measure_with_sat(0.88f)) continue;
            }
            const auto logs_tmp = logs;
            const float center = detail::median(logs);
            // Symmetric common-radiance ceiling eliminates unaligned truncation bias across +/-EV brackets
            const float r0 = std::clamp(std::exp(center), 1.0f / 64.0f, 64.0f);
            const float eff_sat_hi = (logs_tmp.size() >= 8) ? 0.78f : 0.88f;
            const float sat_a = std::min(eff_sat_hi, eff_sat_hi * r0);
            const float sat_b = std::min(eff_sat_hi, eff_sat_hi / r0);
            std::vector<float> sym_logs, sym_a, sym_b;
            sym_logs.reserve(logs_tmp.size());
            for (std::size_t k = 0; k < logs_tmp.size(); ++k) {
                if (s_a[k] < sat_a && s_b[k] < sat_b) {
                    sym_logs.push_back(logs_tmp[k]);
                    sym_a.push_back(s_a[k]);
                    sym_b.push_back(s_b[k]);
                }
            }
            const auto& use_logs = (sym_logs.size() >= 16) ? sym_logs : logs_tmp;
            const auto& use_a    = (sym_logs.size() >= 16) ? sym_a    : s_a;
            const auto& use_b    = (sym_logs.size() >= 16) ? sym_b    : s_b;
            auto logs_mut = use_logs;
            const float sym_center = detail::median(logs_mut);
            std::vector<float> dev(use_logs.size());
            for (std::size_t k = 0; k < use_logs.size(); ++k) dev[k] = std::fabs(use_logs[k] - sym_center);
            const float tolerance = std::max(.015f, 3.0f * 1.4826f * detail::median(dev));
            double sum_wa = 0.0, sum_wb = 0.0, sum_w = 0.0;
            std::size_t inl = 0;
            for (std::size_t k = 0; k < use_logs.size(); ++k) {
                if (std::fabs(use_logs[k] - sym_center) <= tolerance) {
                    const float va_k = rv_base + sh_base * std::max(0.0f, use_a[k]);
                    const float vb_k = rv_base + sh_base * std::max(0.0f, use_b[k]);
                    const double wk = 1.0 / std::max(1e-12, double(va_k) + double(r0) * double(r0) * double(vb_k));
                    sum_wa += wk * use_a[k];
                    sum_wb += wk * use_b[k];
                    sum_w += wk;
                    ++inl;
                }
            }
            if (inl >= 4 && sum_wa > 1e-12 && sum_wb > 1e-12) {
                edges[pid].log_r = std::log(sum_wa / sum_wb);
                edges[pid].w_tot = sum_w * double(inl);
                edges[pid].cnt = inl;
            }
        }
    });

    // Global graph Laplacian least-squares solve for log_gain[1..N-1] anchored at log_gain[0] = 0
    const int m = n_frames - 1;
    std::vector<double> L(std::size_t(m) * m, 0.0), rhs(m, 0.0);
    for (int k = 0; k < m; ++k) L[std::size_t(k) * m + k] = 1e-12;
    std::size_t total_samples = 0;
    for (const auto& e : edges) {
        if (e.i == 0) total_samples += e.cnt;
        if (e.w_tot <= 0.0) continue;
        const double w = e.w_tot;
        // residual: (log_gain[j] - log_gain[i]) - log(gi / gj)
        if (e.i == 0 && e.j >= 1) {
            const int jj = e.j - 1;
            L[std::size_t(jj) * m + jj] += w;
            rhs[jj] += w * e.log_r;
        } else if (e.i >= 1 && e.j >= 1) {
            const int ii = e.i - 1, jj = e.j - 1;
            L[std::size_t(ii) * m + ii] += w;
            L[std::size_t(jj) * m + jj] += w;
            L[std::size_t(ii) * m + jj] -= w;
            L[std::size_t(jj) * m + ii] -= w;
            rhs[jj] += w * e.log_r;
            rhs[ii] -= w * e.log_r;
        }
    }
    // Solve symmetric positive-definite system via Gaussian elimination with partial pivoting
    std::vector<double> sol = rhs;
    for (int p = 0; p < m; ++p) {
        int piv = p;
        for (int r = p + 1; r < m; ++r)
            if (std::fabs(L[std::size_t(r) * m + p]) > std::fabs(L[std::size_t(piv) * m + p])) piv = r;
        if (piv != p) {
            for (int c = p; c < m; ++c) std::swap(L[std::size_t(p) * m + c], L[std::size_t(piv) * m + c]);
            std::swap(sol[p], sol[piv]);
        }
        const double diag = L[std::size_t(p) * m + p];
        if (std::fabs(diag) < 1e-15) continue;
        for (int c = p; c < m; ++c) L[std::size_t(p) * m + c] /= diag;
        sol[p] /= diag;
        for (int r = 0; r < m; ++r) {
            if (r == p) continue;
            const double f = L[std::size_t(r) * m + p];
            if (f == 0.0) continue;
            for (int c = p; c < m; ++c) L[std::size_t(r) * m + c] -= f * L[std::size_t(p) * m + c];
            sol[r] -= f * sol[p];
        }
    }
    for (int n = 1; n < n_frames; ++n) {
        const float gain = std::isfinite(sol[n - 1]) ? std::exp(float(sol[n - 1])) : 1.0f;
        result.gains[n] = std::max(1.0f / 256.0f, std::min(256.0f, gain));
        result.variance_scales[n] = result.gains[n] * result.gains[n];
        const float read = noise.frame_read_variances ? noise.frame_read_variances[n] : noise.read_variance;
        const float shot = noise.frame_shot_coefficients ? noise.frame_shot_coefficients[n] : noise.shot;
        result.read_variances[n] = read * result.variance_scales[n];
        result.shot_coefficients[n] = shot * result.gains[n];
        result.saturation_levels[n] = (noise.frame_saturation_levels ? noise.frame_saturation_levels[n] : .98f) * result.gains[n];
        for (float& v : raw[n]) v *= result.gains[n];
        for (float& v : g[n]) v *= result.gains[n];
    }
    result.samples = total_samples;
    return result;
}

inline StageStats row_rolling_shutter_smooth(Frames& fy, Frames& fx, const Frames& mw,
                                            int h, int w, float strength,
                                            const Execution& execution) {
    detail::shape(h, w);
    detail::planes(fx, fy.size(), std::size_t(h) * w, false);
    detail::planes(fy, fy.size(), std::size_t(h) * w, false);
    detail::planes(mw, fy.size(), std::size_t(h) * w);
    strength = detail::clamp01(strength);
    const int n_frames = int(fy.size());
    const int n_planes = n_frames * 2;
    std::vector<std::vector<float>> rows(n_planes, std::vector<float>(h, 0.0f));
    std::vector<std::vector<unsigned char>> has_row(n_planes, std::vector<unsigned char>(h, 0));
    detail::run(n_planes * h, execution, [&](int begin, int end) {
        std::vector<float> values;
        values.reserve(w);
        for (int idx = begin; idx < end; ++idx) {
            const int p = idx / h, r = idx % h;
            const int n = p >> 1;
            const float* fptr = ((p & 1) ? fx[n] : fy[n]).data() + std::size_t(r) * w;
            const float* mptr = mw.empty() ? nullptr : (mw[n].data() + std::size_t(r) * w);
            values.clear();
            for (int c = 0; c < w; ++c) {
                const float fv = fptr[c];
                if ((!mptr || mptr[c] >= .5f) && std::isfinite(fv)) values.push_back(fv);
            }
            if (!values.empty()) {
                rows[p][r] = detail::median(values);
                has_row[p][r] = 1;
            }
        }
    });
    for (int p = 0; p < n_planes; ++p) {
        for (int r = 0; r < h; ++r) {
            if (!has_row[p][r]) rows[p][r] = r ? rows[p][r - 1] : 0.0f;
        }
    }
    std::vector<float> deltas(std::size_t(n_planes) * h, 0.0f);
    const int k[5] = {1, 4, 6, 4, 1};
    for (int p = 0; p < n_planes; ++p) {
        const auto& row = rows[p];
        for (int r = 0; r < h; ++r) {
            float sum = 0, den = 0;
            for (int d = -2; d <= 2; ++d) if (r + d >= 0 && r + d < h) {
                sum += k[d + 2] * row[r + d]; den += k[d + 2];
            }
            const float sm = (r < 2 || r >= h - 2) ? row[r] : sum / den;
            deltas[std::size_t(p) * h + r] = strength * (sm - row[r]);
        }
    }
    std::vector<double> row_rms(std::size_t(n_planes) * h, 0.0);
    std::vector<std::size_t> row_changed(std::size_t(n_planes) * h, 0);
    detail::run(n_planes * h, execution, [&](int begin, int end) {
        for (int idx = begin; idx < end; ++idx) {
            const int p = idx / h, r = idx % h;
            const int n = p >> 1;
            const float delta = deltas[idx];
            if (delta == 0.0f) continue;
            float* fptr = ((p & 1) ? fx[n] : fy[n]).data() + std::size_t(r) * w;
            const float* mptr = mw.empty() ? nullptr : (mw[n].data() + std::size_t(r) * w);
            double l_rms = 0.0;
            std::size_t l_chg = 0;
            if (!mptr) {
                for (int c = 0; c < w; ++c) fptr[c] += delta;
                l_rms = double(w) * double(delta) * double(delta);
                l_chg = std::size_t(w);
            } else {
                for (int c = 0; c < w; ++c) {
                    const float gd = detail::clamp01(mptr[c]) * delta;
                    fptr[c] += gd;
                    l_rms += double(gd) * double(gd);
                    if (gd != 0.0f) ++l_chg;
                }
            }
            row_rms[idx] = l_rms;
            row_changed[idx] = l_chg;
        }
    });
    StageStats out;
    out.samples = std::size_t(n_planes) * h * w;
    out.peak_scratch_bytes = std::size_t(2 * h + w) * sizeof(float);
    for (std::size_t i = 0; i < row_rms.size(); ++i) {
        out.rms_update += row_rms[i];
        out.changed += row_changed[i];
    }
    out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, out.samples));
    return out;
}

inline StageStats directional_lucky_weights(const Frames& g, int h, int w,
                                             const Frames& fy, const Frames& fx,
                                             const Noise& noise, Frames& weights,
                                             const Execution& execution,
                                             const uint8_t* selected_direction,
                                             const Frames* motion_mask) {
    detail::shape(h, w);
    detail::planes(g, g.size(), std::size_t(h) * w, false);
    detail::planes(fy, g.size(), std::size_t(h) * w);
    detail::planes(fx, g.size(), std::size_t(h) * w);
    if (motion_mask && !motion_mask->empty()) detail::planes(*motion_mask, g.size(), std::size_t(h) * w);
    if (fy.empty() != fx.empty()) throw std::invalid_argument("flow pair required");
    const int directions=selected_direction?1:4;
    if(selected_direction) for(size_t i=0;i<std::size_t(h)*w;++i)
        if(selected_direction[i]>3) throw std::invalid_argument("direction must be 0..3");
    weights.assign(g.size(), std::vector<float>(std::size_t(h) * w * directions, 1));
    const int dy[4] = {0, 1, 1, 1}, dx[4] = {1, 1, 0, -1};
    std::vector<StageStats> row_stats(h);
    const bool has_flow = !fy.empty();
    const bool has_mw = (motion_mask && !motion_mask->empty());
    detail::run(h, execution, [&](int begin, int end) {
        float scores[32][4];
        const std::size_t n_frames = g.size();
        for (int r = begin; r < end; ++r) {
            double r_after = 0;
            std::size_t r_changed = 0;
            for (int c = 0; c < w; ++c) {
                const auto pixel=std::size_t(r)*w+c;
                float best[4] = {};
                const auto eval_native_sc = [&](const float* gp, int iy, int ix, int d, float nvar6) -> float {
                    const int s_step = dy[d] * w + dx[d];
                    const int t_step = dx[d] * w - dy[d];
                    const float* center = gp + std::size_t(iy) * w + ix;
                    float sum_sq = 0.0f;
                    for (int s = -1; s <= 1; ++s) {
                        const float* row_c = center + s * s_step;
                        const float v_m = row_c[-t_step + s_step] + row_c[-t_step - s_step] - 2.0f * row_c[-t_step];
                        const float v_0 = row_c[s_step] + row_c[-s_step] - 2.0f * row_c[0];
                        const float v_p = row_c[t_step + s_step] + row_c[t_step - s_step] - 2.0f * row_c[t_step];
                        sum_sq += (v_m * v_m + v_0 * v_0 + v_p * v_p);
                    }
                    return std::max(0.0f, sum_sq * (1.0f / 9.0f) - nvar6);
                };
                for (std::size_t n = 0; n < n_frames; ++n) {
                    const float mw_g = has_mw ? detail::clamp01((*motion_mask)[n][pixel]) : 1.0f;
                    const float y = has_flow ? (float(r) + fy[n][pixel]) : float(r);
                    const float x = has_flow ? (float(c) + fx[n][pixel]) : float(c);
                    const float* gp = g[n].data();
                    if (mw_g >= 0.05f && h >= 8 && w >= 8 &&
                        y >= 3.0f && y < float(h - 4) && x >= 3.0f && x < float(w - 4)) {
                        const int iy = int(y), ix = int(x);
                        const float ty = y - float(iy), tx = x - float(ix);
                        const float* base = gp + std::size_t(iy) * w + ix;
                        if (ty == 0.0f && tx == 0.0f) {
                            const float mid = base[0];
                            const float nvar6 = has_mw ? (3.0f * noise.frame_variance(n, mid)) : (6.0f * noise.variance(mid));
                            for (int index = 0; index < directions; ++index) {
                                const int d = selected_direction ? selected_direction[pixel] : index;
                                const float score = eval_native_sc(gp, iy, ix, d, nvar6) * mw_g;
                                if (n_frames <= 32) scores[n][index] = score;
                                else weights[n][pixel * directions + index] = score;
                                if (mw_g >= 0.5f) best[d] = std::max(best[d], score);
                            }
                        } else {
                            const float oty = 1.0f - ty, otx = 1.0f - tx;
                            const float mid = oty * (otx * base[0] + tx * base[1]) + ty * (otx * base[w] + tx * base[w + 1]);
                            const float nvar6 = has_mw ? (3.0f * noise.frame_variance(n, mid)) : (6.0f * noise.variance(mid));
                            for (int index = 0; index < directions; ++index) {
                                const int d = selected_direction ? selected_direction[pixel] : index;
                                const float sc00 = eval_native_sc(gp, iy, ix, d, nvar6);
                                const float sc01 = eval_native_sc(gp, iy, ix + 1, d, nvar6);
                                const float sc10 = eval_native_sc(gp, iy + 1, ix, d, nvar6);
                                const float sc11 = eval_native_sc(gp, iy + 1, ix + 1, d, nvar6);
                                const float raw_sc = oty * (otx * sc00 + tx * sc01) + ty * (otx * sc10 + tx * sc11);
                                const float score = raw_sc * mw_g;
                                if (n_frames <= 32) scores[n][index] = score;
                                else weights[n][pixel * directions + index] = score;
                                if (mw_g >= 0.5f) best[d] = std::max(best[d], score);
                            }
                        }
                    } else if (mw_g >= 0.05f) {
                        const int iy = std::clamp(int(std::lround(y)), 2, std::max(2, h - 3));
                        const int ix = std::clamp(int(std::lround(x)), 2, std::max(2, w - 3));
                        const float mid = detail::sample(gp, h, w, y, x);
                        const float nvar6 = has_mw ? (3.0f * noise.frame_variance(n, mid)) : (6.0f * noise.variance(mid));
                        for (int index = 0; index < directions; ++index) {
                            const int d = selected_direction ? selected_direction[pixel] : index;
                            float score = 0.0f;
                            if (h >= 6 && w >= 6) {
                                const int iy_s = std::clamp(iy, 2, h - 3), ix_s = std::clamp(ix, 2, w - 3);
                                const int s_step = dy[d] * w + dx[d], t_step = dx[d] * w - dy[d];
                                const float* b = gp + std::size_t(iy_s) * w + ix_s;
                                const float v_m = b[-t_step + s_step] + b[-t_step - s_step] - 2.0f * b[-t_step];
                                const float v_0 = b[s_step] + b[-s_step] - 2.0f * b[0];
                                const float v_p = b[t_step + s_step] + b[t_step - s_step] - 2.0f * b[t_step];
                                score = std::max(0.0f, (v_m * v_m + v_0 * v_0 + v_p * v_p) * (1.0f / 3.0f) - nvar6) * mw_g;
                            } else {
                                for (int t = -1; t <= 1; ++t) {
                                    const float yy = y + t * dx[d], xx = x - t * dy[d];
                                    const float v = detail::sample(gp, h, w, yy + dy[d], xx + dx[d]) +
                                                    detail::sample(gp, h, w, yy - dy[d], xx - dx[d]) -
                                                    2 * detail::sample(gp, h, w, yy, xx);
                                    score += v * v * (1.0f / 3.0f);
                                }
                                score = std::max(0.0f, score - nvar6) * mw_g;
                            }
                            if (n_frames <= 32) scores[n][index] = score;
                            else weights[n][pixel*directions+index] = score;
                            if (mw_g >= 0.5f) best[d] = std::max(best[d], score);
                        }
                    } else {
                        for (int index = 0; index < directions; ++index) {
                            if (n_frames <= 32) scores[n][index] = 0.0f;
                            else weights[n][pixel * directions + index] = 0.0f;
                        }
                    }
                }
                const float mid0 = std::max(0.0f, g[0][pixel]);
                const float sc_reg = has_mw ? (12.0f * noise.frame_variance(0, mid0) + 2e-5f)
                                            : (24.0f * noise.variance(mid0));
                for (std::size_t n = 0; n < n_frames; ++n) for (int index = 0; index < directions; ++index) {
                    const int d=selected_direction?selected_direction[pixel]:index;
                    const float sc = (n_frames <= 32) ? scores[n][index] : weights[n][pixel*directions+index];
                    const float v = best[d] > 1e-12f ? .25f + .75f * std::sqrt((sc + sc_reg) / (best[d] + sc_reg)) : 1.0f;
                    weights[n][pixel*directions+index] = v;
                    r_after += v;
                    if (v < .999f) ++r_changed;
                }
            }
            row_stats[r].after = r_after;
            row_stats[r].changed = r_changed;
        }
    });
    StageStats out;
    out.samples = std::size_t(h) * w * g.size() * directions;
    out.before = double(out.samples);
    for (const auto& rs : row_stats) { out.after += rs.after; out.changed += rs.changed; }
    return out;
}

namespace detail {
struct Footprint {
    std::array<std::size_t, 16> index{};
    std::array<float, 16> weight{};
    int count = 0;
};
struct InverseFlowCache {
    std::vector<std::array<float,4>> bounds;
    const Frames* mask=nullptr;
};
inline void cached_inverse_flow(const Frames& fy,const Frames& fx,size_t n,int h,int w,
                                float sy,float sx,float& y,float& x,const InverseFlowCache* cache,
                                float* gate=nullptr) {
    if(!cache) {inverse_flow(fy,fx,n,h,w,sy,sx,y,x);return;}
    const auto& b=cache->bounds[n];
    if(b[0]==b[1]&&b[2]==b[3]) {
        y=sy-b[0];x=sx-b[2];
    } else {
        // A positive bilinear stencil with four zero displacements is already
        // the exact fixed point. The reference repeats that same coordinate.
        const int r=int(sy*.5f),c=int(sx*.5f);
        bool fixed=false;
        if(r>=0&&c>=0&&r+1<h&&c+1<w){
            auto lane=[&](const float* a){uint32_t u=0;for(int i:{0,1,w,w+1})u|=std::bit_cast<uint32_t>(a[i]);return u;};
            const size_t i=size_t(r)*w+c;
            fixed=((lane(fy[n].data()+i)|lane(fx[n].data()+i))<<1)==0;
        }
        if(fixed){y=sy;x=sx;}else inverse_flow(fy,fx,n,h,w,sy,sx,y,x);
    }
    if(gate) *gate=inside(y,x,h*2,w*2)?(cache->mask?field(*cache->mask,n,h,w,y*.5f,x*.5f,1):1):0;
}
// Pixel-aperture tent, width two RAW pixels, normalized at sensor boundaries.
// The very same coefficients are used in projection and its exact transpose.
inline Footprint footprint(float ry, float rx, int h2, int w2, int color) {
    Footprint a;
    const float y = 2 * ry, x = 2 * rx;
    const int r0 = int(std::floor(y)) - 1, c0 = int(std::floor(x)) - 1;
    float sum = 0;
    for (int r = r0; r < r0 + 4; ++r) for (int c = c0; c < c0 + 4; ++c) {
        if (r < 0 || c < 0 || r >= h2 || c >= w2) continue;
        const float k = std::max(0.0f, 1 - .5f * std::fabs(r - y)) *
                        std::max(0.0f, 1 - .5f * std::fabs(c - x));
        if (k <= 0) continue;
        a.index[a.count] = (std::size_t(r) * w2 + c) * 3 + color;
        a.weight[a.count++] = k; sum += k;
    }
    if (sum > 0) {
        const float inverse_sum=1/sum;
        for (int k = 0; k < a.count; ++k) a.weight[k] *= inverse_sum;
    }
    return a;
}
inline float project(const float* rgb, const Footprint& a) {
    float value = 0;
    for (int k = 0; k < a.count; ++k) value += a.weight[k] * rgb[a.index[k]];
    return value;
}
inline float project_tent(const float* rgb, float ry, float rx, int h2, int w2, int ch) {
    const float y = 2 * ry, x = 2 * rx;
    const int fr0 = int(std::floor(y)) - 1, fc0 = int(std::floor(x)) - 1;
    if (fr0 >= 0 && fr0 + 3 < h2 && fc0 >= 0 && fc0 + 3 < w2) {
        const float fy_f = y - float(fr0 + 1), fx_f = x - float(fc0 + 1);
        const float ky0 = 0.25f * (1.0f - fy_f), ky1 = 0.5f - 0.25f * fy_f;
        const float ky2 = 0.25f * (1.0f + fy_f), ky3 = 0.25f * fy_f;
        const float kx0 = 0.25f * (1.0f - fx_f), kx1 = 0.5f - 0.25f * fx_f;
        const float kx2 = 0.25f * (1.0f + fx_f), kx3 = 0.25f * fx_f;
        const std::size_t row_str = std::size_t(w2) * 3;
        const float* rp0 = rgb + std::size_t(fr0) * row_str + std::size_t(fc0) * 3 + ch;
        const float* rp1 = rp0 + row_str;
        const float* rp2 = rp1 + row_str;
        const float* rp3 = rp2 + row_str;
        return ky0 * (kx0 * rp0[0] + kx1 * rp0[3] + kx2 * rp0[6] + kx3 * rp0[9]) +
               ky1 * (kx0 * rp1[0] + kx1 * rp1[3] + kx2 * rp1[6] + kx3 * rp1[9]) +
               ky2 * (kx0 * rp2[0] + kx1 * rp2[3] + kx2 * rp2[6] + kx3 * rp2[9]) +
               ky3 * (kx0 * rp3[0] + kx1 * rp3[3] + kx2 * rp3[6] + kx3 * rp3[9]);
    }
    float ky[4], kx[4];
    for (int d = 0; d < 4; ++d) {
        ky[d] = std::max(0.0f, 1 - .5f * std::fabs((fr0 + d) - y));
        kx[d] = std::max(0.0f, 1 - .5f * std::fabs((fc0 + d) - x));
    }
    float wgt[16];
    const float* ptr[16];
    int cnt = 0;
    float sum = 0;
    for (int dr = 0; dr < 4; ++dr) {
        const int fr = fr0 + dr;
        if (fr < 0 || fr >= h2 || ky[dr] <= 0) continue;
        const float* row = rgb + std::size_t(fr) * w2 * 3 + ch;
        for (int dc = 0; dc < 4; ++dc) {
            const int fc = fc0 + dc;
            if (fc < 0 || fc >= w2) continue;
            const float k = ky[dr] * kx[dc];
            if (k <= 0) continue;
            wgt[cnt] = k;
            ptr[cnt++] = row + std::size_t(fc) * 3;
            sum += k;
        }
    }
    if (sum <= 0) return 0;
    const float inv_sum = 1 / sum;
    float value = 0;
    for (int i = 0; i < cnt; ++i) value += (wgt[i] * inv_sum) * (*ptr[i]);
    return value;
}
inline double forward_error(const Frames& raw, int h, int w, const uint8_t* cfa,
                             const Frames& fy, const Frames& fx, const Frames& mw,
                             const Noise& noise, const float* rgb, std::size_t& count,
                             const Execution& execution = {}, const InverseFlowCache* cache=nullptr,
                             const std::vector<uint8_t>* frame_all_valid = nullptr,
                             const std::vector<uint8_t>* frame_unit_mw = nullptr) {
    double sum = 0; count = 0;
    std::vector<double> row_sum(raw.size()*h,0);
    std::vector<std::size_t> row_count(row_sum.size(),0);
    const int stride=std::max(1,execution.diagnostic_stride);
    const int hh = h / 2, wh = w / 2, h2 = 2 * h, w2 = 2 * w;
    run(int(row_sum.size()),execution,[&](int begin,int end) {
      for(int row=begin;row<end;++row) {
        const std::size_t n=std::size_t(row)/h;
        const int r=row%h;
        const uint8_t* rcfa = cfa + (r % 6) * 6;
        const float* rptr = raw[n].data() + std::size_t(r) * w;
        const int first_c=int((stride-(std::size_t(r)*w+n*19)%stride)%stride);
        const bool all_valid = frame_all_valid && (*frame_all_valid)[n] != 0;
        const bool unit_mw = (frame_unit_mw && (*frame_unit_mw)[n] != 0) || mw.empty();
        const float rv_n = noise.frame_read_variances ? noise.frame_read_variances[n] : noise.read_variance;
        const float sh_n = noise.frame_shot_coefficients ? noise.frame_shot_coefficients[n] : noise.shot;
        double r_s = 0.0;
        std::size_t r_c = 0;
        if (stride == 1 && !fy.empty() && cache &&
            !(cache->bounds[n][0] == cache->bounds[n][1] && cache->bounds[n][2] == cache->bounds[n][3])) {
            const float* py = fy[n].data();
            const float* px = fx[n].data();
            int c = 0;
            for (; c + 4 <= w; c += 4) {
                float y4[4], x4[4];
                inverse_flow4(py, px, hh, wh, float(r), float(c), y4, x4);
                for (int l = 0; l < 4; ++l) {
                    const int cc = c + l;
                    const float y = y4[l], x = x4[l];
                    if (!inside(y, x, h, w)) continue;
                    const float v = rptr[cc];
                    if (!all_valid && (!std::isfinite(v) || !noise.unsaturated(n, v))) continue;
                    const float weight = unit_mw ? 1.0f : clamp01(sample(mw[n].data(), hh, wh, .5f * y, .5f * x));
                    if (weight <= 0) continue;
                    const double residual = v - project_tent(rgb, y, x, h2, w2, rcfa[cc % 6]);
                    const float fvar = std::max(1e-12f, rv_n + sh_n * std::max(0.0f, v));
                    r_s += residual * residual * weight / fvar;
                    ++r_c;
                }
            }
            for (; c < w; ++c) {
                float y, x, gate = 0;
                cached_inverse_flow(fy, fx, n, hh, wh, float(r), float(c), y, x, cache, &gate);
                if (!inside(y, x, h, w)) continue;
                const float v = rptr[c];
                if (!all_valid && (!std::isfinite(v) || !noise.unsaturated(n, v))) continue;
                const float weight = unit_mw ? 1.0f : clamp01(gate);
                if (weight <= 0) continue;
                const double residual = v - project_tent(rgb, y, x, h2, w2, rcfa[c % 6]);
                const float fvar = std::max(1e-12f, rv_n + sh_n * std::max(0.0f, v));
                r_s += residual * residual * weight / fvar;
                ++r_c;
            }
        } else {
            for (int c = first_c; c < w; c += stride) {
                float y, x, gate = 0;
                cached_inverse_flow(fy, fx, n, hh, wh, float(r), float(c), y, x, cache, &gate);
                if (!inside(y, x, h, w)) continue;
                const float v = rptr[c];
                if (!all_valid && (!std::isfinite(v) || !noise.unsaturated(n, v))) continue;
                const float weight = unit_mw ? 1.0f : clamp01(cache ? gate : field(mw, n, hh, wh, .5f * y, .5f * x, 1));
                if (weight <= 0) continue;
                const double residual = v - project_tent(rgb, y, x, h2, w2, rcfa[c % 6]);
                const float fvar = std::max(1e-12f, rv_n + sh_n * std::max(0.0f, v));
                r_s += residual * residual * weight / fvar;
                ++r_c;
            }
        }
        row_sum[row] = r_s;
        row_count[row] = r_c;
      }
    });
    for(std::size_t row=0;row<row_sum.size();++row) {sum+=row_sum[row];count+=row_count[row];}
    return sum;
}

struct IbpSourceIndex {
    static constexpr int block = 8;
    int columns = 0;
    std::vector<std::size_t> offsets;
    std::vector<uint32_t> blocks;
};

inline IbpSourceIndex index_ibp_sources(const Frames& raw, std::size_t n, int h, int w,
                                       const Frames& fy, const Frames& fx, const Frames& mw,
                                       const Noise& noise, int tile, const Execution& execution,
                                       const InverseFlowCache* cache=nullptr,
                                       bool frame_all_valid=false,
                                       int out_scale=2, float margin_px=2.0f) {
    IbpSourceIndex result;
    const int block=IbpSourceIndex::block;
    const int br=(h+block-1)/block,bc=(w+block-1)/block;
    const int nr=(out_scale*h+tile-1)/tile,nc=(out_scale*w+tile-1)/tile;
    result.columns=bc;
    std::vector<std::array<int,4>> rectangles(std::size_t(br)*bc,{-1,-1,-1,-1});
    std::vector<uint8_t> unit_mw_blk(std::size_t(br)*bc, 0);
    const int hh=h/2, wh=w/2;
    const bool can_fast_patch = (tile >= 16 && !fy.empty() && hh >= 2 && wh >= 2);
    run(br*bc,execution,[&](int begin,int end) {
        for(int b=begin;b<end;++b) {
            const int r0=(b/bc)*block,c0=(b%bc)*block;
            const int r_end=std::min(h,r0+block), c_end=std::min(w,c0+block);
            if(can_fast_patch) {
                const float* pfy=fy[n].data();
                const float* pfx=fx[n].data();
                const float* pmw=mw.empty()?nullptr:mw[n].data();
                const int sr0=std::max(0, std::min(hh-1, r0/2));
                const int sr1=std::max(0, std::min(hh-1, (r_end-1)/2 + 1));
                const int sc0=std::max(0, std::min(wh-1, c0/2));
                const int sc1=std::max(0, std::min(wh-1, (c_end-1)/2 + 1));
                float fy0_min=std::numeric_limits<float>::infinity(), fy0_max=-fy0_min;
                float fx0_min=fy0_min, fx0_max=-fy0_min;
                for(int hr=sr0; hr<=sr1; ++hr) {
                    const std::size_t off=std::size_t(hr)*wh;
                    for(int hc=sc0; hc<=sc1; ++hc) {
                        const float vy=pfy[off+hc], vx=pfx[off+hc];
                        fy0_min=std::min(fy0_min,vy); fy0_max=std::max(fy0_max,vy);
                        fx0_min=std::min(fx0_min,vx); fx0_max=std::max(fx0_max,vx);
                    }
                }
                if (std::isfinite(fy0_min + fy0_max + fx0_min + fx0_max) &&
                    (fy0_max - fy0_min) <= 12.0f && (fx0_max - fx0_min) <= 12.0f) {
                    // 2-step interval refinement handles panning shifts with spatial flow gradients.
                    const int tr0 = std::max(0, std::min(hh - 1, int(std::floor(0.5f * float(r0) - fy0_max)) - 2));
                    const int tr1 = std::max(0, std::min(hh - 1, int(std::ceil(0.5f * float(r_end - 1) - fy0_min)) + 3));
                    const int tc0 = std::max(0, std::min(wh - 1, int(std::floor(0.5f * float(c0) - fx0_max)) - 2));
                    const int tc1 = std::max(0, std::min(wh - 1, int(std::ceil(0.5f * float(c_end - 1) - fx0_min)) + 3));
                    if (tr1 - tr0 <= 24 && tc1 - tc0 <= 24) {
                        float fy1_min = std::numeric_limits<float>::infinity(), fy1_max = -fy1_min;
                        float fx1_min = fy1_min, fx1_max = -fy1_min;
                        for (int hr = tr0; hr <= tr1; ++hr) {
                            const std::size_t off = std::size_t(hr) * wh;
                            for (int hc = tc0; hc <= tc1; ++hc) {
                                const float vy = pfy[off + hc], vx = pfx[off + hc];
                                fy1_min = std::min(fy1_min, vy); fy1_max = std::max(fy1_max, vy);
                                fx1_min = std::min(fx1_min, vx); fx1_max = std::max(fx1_max, vx);
                            }
                        }
                        const float env_fy_min = std::min(fy0_min, fy1_min), env_fy_max = std::max(fy0_max, fy1_max);
                        const float env_fx_min = std::min(fx0_min, fx1_min), env_fx_max = std::max(fx0_max, fx1_max);
                        const int cr0 = std::max(0, std::min(hh - 1, int(std::floor(0.5f * float(r0) - env_fy_max)) - 3));
                        const int cr1 = std::max(0, std::min(hh - 1, int(std::ceil(0.5f * float(r_end - 1) - env_fy_min)) + 4));
                        const int cc0 = std::max(0, std::min(wh - 1, int(std::floor(0.5f * float(c0) - env_fx_max)) - 3));
                        const int cc1 = std::max(0, std::min(wh - 1, int(std::ceil(0.5f * float(c_end - 1) - env_fx_min)) + 4));
                        if (std::isfinite(fy1_min + fy1_max + fx1_min + fx1_max) &&
                            cr1 - cr0 <= 32 && cc1 - cc0 <= 32) {
                            float fy_min = std::numeric_limits<float>::infinity(), fy_max = -fy_min;
                            float fx_min = fy_min, fx_max = -fy_min;
                            float mw_max = pmw ? 0.0f : 1.0f, mw_min = 1.0f;
                            for (int hr = cr0; hr <= cr1; ++hr) {
                                const std::size_t off = std::size_t(hr) * wh;
                                for (int hc = cc0; hc <= cc1; ++hc) {
                                    const float vy = pfy[off + hc], vx = pfx[off + hc];
                                    fy_min = std::min(fy_min, vy); fy_max = std::max(fy_max, vy);
                                    fx_min = std::min(fx_min, vx); fx_max = std::max(fx_max, vx);
                                    if (pmw) {
                                        const float vm = pmw[off + hc];
                                        mw_max = std::max(mw_max, vm);
                                        mw_min = std::min(mw_min, vm);
                                    }
                                }
                            }
                            const float all_fy_max = std::max(fy0_max, fy_max), all_fy_min = std::min(fy0_min, fy_min);
                            const float all_fx_max = std::max(fx0_max, fx_max), all_fx_min = std::min(fx0_min, fx_min);
                            const float u_lo_y = std::max(0.0f, std::min(float(hh - 1), 0.5f * float(r0) - all_fy_max));
                            const float u_hi_y = std::max(0.0f, std::min(float(hh - 1), 0.5f * float(r_end - 1) - all_fy_min));
                            const float u_lo_x = std::max(0.0f, std::min(float(wh - 1), 0.5f * float(c0) - all_fx_max));
                            const float u_hi_x = std::max(0.0f, std::min(float(wh - 1), 0.5f * float(c_end - 1) - all_fx_min));
                            if (std::isfinite(fy_min + fy_max + fx_min + fx_max) &&
                                int(u_lo_y) >= cr0 && std::min(int(u_hi_y) + 1, hh - 1) <= cr1 &&
                                int(u_lo_x) >= cc0 && std::min(int(u_hi_x) + 1, wh - 1) <= cc1) {
                                if (mw_max <= 0.0f) continue;
                                const float ry_lo = float(r0) - 2.0f * all_fy_max, ry_hi = float(r_end - 1) - 2.0f * all_fy_min;
                                const float rx_lo = float(c0) - 2.0f * all_fx_max, rx_hi = float(c_end - 1) - 2.0f * all_fx_min;
                                if (ry_hi < 0.0f || ry_lo > float(h - 1) || rx_hi < 0.0f || rx_lo > float(w - 1)) continue;
                                bool any_valid = frame_all_valid;
                                for (int r = r0; r < r_end && !any_valid; ++r) {
                                    const float* rptr = raw[n].data() + std::size_t(r) * w;
                                    for (int c = c0; c < c_end; ++c) {
                                        const float v = rptr[c];
                                        if (std::isfinite(v) && noise.unsaturated(n, v)) { any_valid = true; break; }
                                    }
                                }
                                if (!any_valid) continue;
                                const float ymin = float(out_scale) * std::max(0.0f, ry_lo), ymax = float(out_scale) * std::min(float(h - 1), ry_hi);
                                const float xmin = float(out_scale) * std::max(0.0f, rx_lo), xmax = float(out_scale) * std::min(float(w - 1), rx_hi);
                                rectangles[b] = {
                                    clamp(int(std::floor((ymin - margin_px) / tile)), nr), clamp(int(std::floor((ymax + margin_px) / tile)), nr),
                                    clamp(int(std::floor((xmin - margin_px) / tile)), nc), clamp(int(std::floor((xmax + margin_px) / tile)), nc)};
                                if (mw_min >= 1.0f) unit_mw_blk[b] = 1;
                                continue;
                            }
                        }
                    }
                }
            }
            float ymin=std::numeric_limits<float>::infinity(),ymax=-ymin,xmin=ymin,xmax=-ymin;
            bool all_unit = true;
            for(int r=r0;r<r_end;++r) {
                const float* rptr = raw[n].data() + std::size_t(r) * w;
                for(int c=c0;c<c_end;++c) {
                    const float v=rptr[c];
                    if(!frame_all_valid && (!std::isfinite(v)||!noise.unsaturated(n,v))) continue;
                    float y,x,gate=0;cached_inverse_flow(fy,fx,n,hh,wh,float(r),float(c),y,x,cache,&gate);
                    const float gval = clamp01(cache?gate:field(mw,n,hh,wh,y*.5f,x*.5f,1));
                    if(!inside(y,x,h,w)||gval<=0) continue;
                    if(gval < 1.0f) all_unit = false;
                    ymin=std::min(ymin,float(out_scale)*y);ymax=std::max(ymax,float(out_scale)*y);
                    xmin=std::min(xmin,float(out_scale)*x);xmax=std::max(xmax,float(out_scale)*x);
                }
            }
            if(ymin<=ymax) {
                rectangles[b]={
                    clamp(int(std::floor((ymin-margin_px)/tile)),nr),clamp(int(std::floor((ymax+margin_px)/tile)),nr),
                    clamp(int(std::floor((xmin-margin_px)/tile)),nc),clamp(int(std::floor((xmax+margin_px)/tile)),nc)};
                if(all_unit) unit_mw_blk[b] = 1;
            }
        }
    });
    result.offsets.assign(std::size_t(nr)*nc+1,0);
    for(const auto& r:rectangles) if(r[0]>=0)
        for(int y=r[0];y<=r[1];++y) for(int x=r[2];x<=r[3];++x) ++result.offsets[std::size_t(y)*nc+x+1];
    std::partial_sum(result.offsets.begin(),result.offsets.end(),result.offsets.begin());
    result.blocks.resize(result.offsets.back());
    auto cursor=result.offsets;
    // Ascending source-block IDs allow each consumer to retain n/r/c summation order.
    for(std::size_t b=0;b<rectangles.size();++b) {
        const auto& r=rectangles[b];
        if(r[0]<0) continue;
        const uint32_t packed = uint32_t(b) | (unit_mw_blk[b] ? 0x80000000u : 0u);
        for(int y=r[0];y<=r[1];++y) for(int x=r[2];x<=r[3];++x)
            result.blocks[cursor[std::size_t(y)*nc+x]++]=packed;
    }
    return result;
}
} // namespace detail

namespace c13_cross {

inline constexpr int kRegions = 4;
inline constexpr int kColStrip = 128;

inline std::vector<AdcDomain> normalize_domains(std::span<const AdcDomain> doms, int span) {
    std::vector<AdcDomain> out;
    for (const auto& d : doms) {
        const int b = std::clamp(d.begin, 0, span);
        const int e = std::clamp(d.end, b, span);
        if (e > b) out.push_back({b, e});
    }
    if (out.empty()) out.push_back({0, std::max(0, span)});
    return out;
}

inline std::array<int, kRegions + 1> region_cutoffs(AdcDomain d) noexcept {
    const int span = std::max(0, d.end - d.begin);
    std::array<int, kRegions + 1> cuts{};
    for (int r = 0; r <= kRegions; ++r) {
        cuts[std::size_t(r)] = (span > 0)
            ? (d.begin + int((std::int64_t(r) * span + (kRegions - 1)) / kRegions))
            : d.begin;
    }
    return cuts;
}

struct AxisWorkspace {
    std::vector<std::vector<float>> row_est, col_est;
    std::vector<std::vector<unsigned char>> row_pres, col_pres;

    void prepare_rows(std::size_t n_tracks, int h) {
        if (row_est.size() < n_tracks) row_est.resize(n_tracks);
        if (row_pres.size() < n_tracks) row_pres.resize(n_tracks);
        for (std::size_t t = 0; t < n_tracks; ++t) {
            row_est[t].assign(std::size_t(h), 0.0f);
            row_pres[t].assign(std::size_t(h), 0);
        }
    }

    void prepare_cols(std::size_t n_tracks, int w) {
        if (col_est.size() < n_tracks) col_est.resize(n_tracks);
        if (col_pres.size() < n_tracks) col_pres.resize(n_tracks);
        for (std::size_t t = 0; t < n_tracks; ++t) {
            col_est[t].assign(std::size_t(w), 0.0f);
            col_pres[t].assign(std::size_t(w), 0);
        }
    }
};

template <class Highpass>
inline void estimate_rows_batch(
    std::span<const float* const> res_ptrs, int h, int w, bool banks4,
    std::span<const std::array<int, kRegions + 1>> c_cuts, int max_dom_span,
    std::span<float* const> row4_ptrs,
    const Highpass& highpass, const Execution& execution,
    AxisWorkspace& ws
) {
    const int n_batch = int(res_ptrs.size());
    const int n_doms = int(c_cuts.size());
    if (n_batch <= 0 || n_doms <= 0 || h <= 0 || w <= 0) return;
    const int phases = banks4 ? 4 : 1;
    const int tracks_per_dom = phases * kRegions;
    const int total_tracks = n_batch * n_doms * tracks_per_dom;
    ws.prepare_rows(std::size_t(total_tracks), h);

    detail::run(n_batch * h, execution, [&](int first, int last) {
        std::array<std::vector<float>, 4> bkts;
        const std::size_t cap = std::size_t(max_dom_span / (kRegions * phases) + 4);
        for (int ph = 0; ph < phases; ++ph) bkts[std::size_t(ph)].reserve(cap);
        for (int idx = first; idx < last; ++idx) {
            const int n = idx / h, r = idx % h;
            const float* rptr = res_ptrs[std::size_t(n)] + std::size_t(r) * w;
            for (int d = 0; d < n_doms; ++d) {
                const auto& cuts = c_cuts[std::size_t(d)];
                const int dom_base = (n * n_doms + d) * tracks_per_dom;
                for (int reg = 0; reg < kRegions; ++reg) {
                    const int c_beg = banks4 ? cuts[std::size_t(reg)] : ((cuts[std::size_t(reg)] + 1) & ~1);
                    const int c_end = cuts[std::size_t(reg + 1)];
                    if (banks4) {
                        for (int ph = 0; ph < 4; ++ph) bkts[std::size_t(ph)].clear();
                        for (int c = c_beg; c < c_end; ++c) {
                            const float v = rptr[c];
                            if (std::isfinite(v)) bkts[std::size_t(c & 3)].push_back(v);
                        }
                        for (int ph = 0; ph < 4; ++ph) {
                            if (bkts[std::size_t(ph)].size() >= 4u) {
                                const std::size_t tr = std::size_t(dom_base + ph * kRegions + reg);
                                ws.row_est[tr][std::size_t(r)] = detail::median(bkts[std::size_t(ph)]);
                                ws.row_pres[tr][std::size_t(r)] = 1;
                            }
                        }
                    } else {
                        bkts[0].clear();
                        for (int c = c_beg; c < c_end; c += 2) {
                            const float v = rptr[c];
                            if (std::isfinite(v)) bkts[0].push_back(v);
                        }
                        if (bkts[0].size() >= 4u) {
                            const std::size_t tr = std::size_t(dom_base + reg);
                            ws.row_est[tr][std::size_t(r)] = detail::median(bkts[0]);
                            ws.row_pres[tr][std::size_t(r)] = 1;
                        }
                    }
                }
            }
        }
    });

    detail::run(total_tracks, execution, [&](int t0, int t1) {
        for (int tr = t0; tr < t1; ++tr) {
            highpass(ws.row_est[std::size_t(tr)], ws.row_pres[std::size_t(tr)]);
        }
    });

    for (int n = 0; n < n_batch; ++n) {
        float* dst_n = row4_ptrs[std::size_t(n)];
        for (int d = 0; d < n_doms; ++d) {
            const int dom_base = (n * n_doms + d) * tracks_per_dom;
            for (int r = 0; r < h; ++r) {
                for (int ph = 0; ph < 4; ++ph) {
                    const int k = dom_base + (banks4 ? ph : 0) * kRegions;
                    std::array<float, kRegions> v{};
                    for (int reg = 0; reg < kRegions; ++reg) {
                        if (ws.row_pres[std::size_t(k + reg)][std::size_t(r)]) {
                            v[std::size_t(reg)] = ws.row_est[std::size_t(k + reg)][std::size_t(r)];
                        }
                    }
                    std::sort(v.begin(), v.end());
                    dst_n[(std::size_t(d) * h + std::size_t(r)) * 4 + std::size_t(ph)] = std::clamp(0.0f, v[1], v[2]);
                }
            }
        }
    }
}

template <class Highpass>
inline void estimate_cols_batch(
    std::span<const float* const> res_ptrs, int h, int w, bool banks4,
    bool single_full_rdom, std::span<const int> col_to_rdom,
    std::span<const std::array<int, kRegions + 1>> r_cuts, int max_dom_span,
    std::span<const float* const> row4_ptrs,
    std::span<float* const> col4_ptrs,
    const Highpass& highpass, const Execution& execution,
    AxisWorkspace& ws
) {
    const int n_batch = int(res_ptrs.size());
    const int n_cdoms = int(r_cuts.size());
    if (n_batch <= 0 || n_cdoms <= 0 || h <= 0 || w <= 0) return;
    const int phases = banks4 ? 4 : 1;
    const int tracks_per_dom = phases * kRegions;
    const int total_tracks = n_batch * n_cdoms * tracks_per_dom;
    const int n_strips = (w + kColStrip - 1) / kColStrip;
    ws.prepare_cols(std::size_t(total_tracks), w);

    detail::run(n_batch * n_strips, execution, [&](int first, int last) {
        std::array<std::array<std::vector<float>, kColStrip>, 4> bkts;
        const std::size_t cap = std::size_t(max_dom_span / (kRegions * phases) + 4);
        for (int pr = 0; pr < phases; ++pr) {
            for (auto& b : bkts[std::size_t(pr)]) b.reserve(cap);
        }
        const int r_step = banks4 ? 1 : 2;
        for (int idx = first; idx < last; ++idx) {
            const int n = idx / n_strips, s = idx % n_strips;
            const int c0 = s * kColStrip, c1 = std::min(w, c0 + kColStrip), cw = c1 - c0;
            const float* res_n = res_ptrs[std::size_t(n)];
            const float* row_n = row4_ptrs[std::size_t(n)];
            for (int d = 0; d < n_cdoms; ++d) {
                const auto& cuts = r_cuts[std::size_t(d)];
                const int dom_base = (n * n_cdoms + d) * tracks_per_dom;
                for (int reg = 0; reg < kRegions; ++reg) {
                    for (int pr = 0; pr < phases; ++pr) {
                        for (int dc = 0; dc < cw; ++dc) bkts[std::size_t(pr)][std::size_t(dc)].clear();
                    }
                    const int r_beg = banks4 ? cuts[std::size_t(reg)] : ((cuts[std::size_t(reg)] + 1) & ~1);
                    const int r_end = cuts[std::size_t(reg + 1)];
                    if (single_full_rdom) {
                        for (int r = r_beg; r < r_end; r += r_step) {
                            const float* rv4 = row_n + std::size_t(r) * 4;
                            const float* rptr = res_n + std::size_t(r) * w + c0;
                            const int pr = banks4 ? (r & 3) : 0;
                            auto& bkt_pr = bkts[std::size_t(pr)];
                            for (int dc = 0; dc < cw; ++dc) {
                                const float v = rptr[dc];
                                if (std::isfinite(v)) {
                                    bkt_pr[std::size_t(dc)].push_back(v - rv4[(c0 + dc) & 3]);
                                }
                            }
                        }
                    } else {
                        for (int r = r_beg; r < r_end; r += r_step) {
                            const float* rptr = res_n + std::size_t(r) * w + c0;
                            const int pr = banks4 ? (r & 3) : 0;
                            auto& bkt_pr = bkts[std::size_t(pr)];
                            for (int dc = 0; dc < cw; ++dc) {
                                const float v = rptr[dc];
                                if (std::isfinite(v)) {
                                    const int c = c0 + dc;
                                    const int rd = col_to_rdom[std::size_t(c)];
                                    const float rf = (rd >= 0)
                                        ? row_n[(std::size_t(rd) * h + std::size_t(r)) * 4 + std::size_t(c & 3)]
                                        : 0.0f;
                                    bkt_pr[std::size_t(dc)].push_back(v - rf);
                                }
                            }
                        }
                    }
                    for (int pr = 0; pr < phases; ++pr) {
                        const std::size_t tr = std::size_t(dom_base + pr * kRegions + reg);
                        auto& est_tr = ws.col_est[tr];
                        auto& pres_tr = ws.col_pres[tr];
                        auto& bkt_pr = bkts[std::size_t(pr)];
                        for (int dc = 0; dc < cw; ++dc) {
                            if (bkt_pr[std::size_t(dc)].size() >= 4u) {
                                est_tr[std::size_t(c0 + dc)] = detail::median(bkt_pr[std::size_t(dc)]);
                                pres_tr[std::size_t(c0 + dc)] = 1;
                            }
                        }
                    }
                }
            }
        }
    });

    detail::run(total_tracks, execution, [&](int t0, int t1) {
        for (int tr = t0; tr < t1; ++tr) {
            highpass(ws.col_est[std::size_t(tr)], ws.col_pres[std::size_t(tr)]);
        }
    });

    for (int n = 0; n < n_batch; ++n) {
        float* dst_n = col4_ptrs[std::size_t(n)];
        for (int d = 0; d < n_cdoms; ++d) {
            const int dom_base = (n * n_cdoms + d) * tracks_per_dom;
            for (int c = 0; c < w; ++c) {
                for (int pr = 0; pr < 4; ++pr) {
                    const int k = dom_base + (banks4 ? pr : 0) * kRegions;
                    std::array<float, kRegions> v{};
                    for (int reg = 0; reg < kRegions; ++reg) {
                        if (ws.col_pres[std::size_t(k + reg)][std::size_t(c)]) {
                            v[std::size_t(reg)] = ws.col_est[std::size_t(k + reg)][std::size_t(c)];
                        }
                    }
                    std::sort(v.begin(), v.end());
                    dst_n[(std::size_t(d) * 4 + std::size_t(pr)) * w + std::size_t(c)] = std::clamp(0.0f, v[1], v[2]);
                }
            }
        }
    }
}

} // namespace c13_cross

inline StageStats silicon_residual_cleanup(Frames& raw, int h, int w,
                                          const uint8_t* cfa, const Frames& fy,
                                          const Frames& fx, const Frames& mw,
                                          const Noise& noise, const float* scene_rgb,
                                          const Execution& execution) {
    detail::validate(raw, h, w, cfa, fy, fx, mw);
    if (!cfa) throw std::invalid_argument("CFA required");
    StageStats out;
    if (raw.size() < 4 || fy.empty()) return out;
    auto shift_yx_at = [&](std::size_t n) noexcept -> std::array<int, 2> {
        if (execution.crop_shifts_yx && n < execution.crop_shifts_yx->size()) {
            return (*execution.crop_shifts_yx)[n];
        }
        return {0, 0};
    };
    bool has_crop_shifts = false;
    for (std::size_t n = 1; n < raw.size(); ++n) {
        const auto sh = shift_yx_at(n);
        if (sh[0] != 0 || sh[1] != 0) { has_crop_shifts = true; break; }
    }
    float dither = 0.0f;
    {
        std::vector<float> f_disp, f_fy, f_fx;
        f_disp.reserve(4100); f_fy.reserve(4100); f_fx.reserve(4100);
        const int hh_d = h / 2, wh_d = w / 2;
        auto box4_same_cfa = [&](int r_even, int c_even) noexcept -> float {
            float s = 0.0f;
            for (int dr = -2; dr <= 4; dr += 2) {
                const std::size_t ro = static_cast<std::size_t>(r_even + dr) * static_cast<std::size_t>(w);
                for (int dc = -2; dc <= 4; dc += 2) s += raw[0][ro + static_cast<std::size_t>(c_even + dc)];
            }
            return 0.0625f * s;
        };
        for (std::size_t n = 1; n < raw.size(); ++n) {
            f_disp.clear(); f_fy.clear(); f_fx.clear();
            const auto sh_n = shift_yx_at(n);
            const bool shifted_n = (sh_n[0] != 0 || sh_n[1] != 0);
            const float sh_y = static_cast<float>(sh_n[0]), sh_x = static_cast<float>(sh_n[1]);
            const std::size_t step_i = std::max<std::size_t>(1, fy[n].size() / 4096);
            const float* mwp = (!mw.empty() && n < mw.size() && mw[n].size() == fy[n].size()) ? mw[n].data() : nullptr;
            for (std::size_t i = 0; i < fy[n].size(); i += step_i) {
                if (mwp && mwp[i] < 0.7f) continue;
                if (shifted_n && wh_d >= 12 && hh_d >= 12) {
                    const int rh = static_cast<int>(i / static_cast<std::size_t>(wh_d));
                    const int ch_x = static_cast<int>(i % static_cast<std::size_t>(wh_d));
                    if (rh < 4 || rh >= hh_d - 5 || ch_x < 4 || ch_x >= wh_d - 5) continue;
                    const int r0 = 2 * rh, c0 = 2 * ch_x;
                    const float v0 = box4_same_cfa(r0, c0);
                    const float gy = box4_same_cfa(r0 + 4, c0) - box4_same_cfa(r0 - 4, c0);
                    const float gx = box4_same_cfa(r0, c0 + 4) - box4_same_cfa(r0, c0 - 4);
                    if (!(gx * gx + gy * gy > 2.5f * noise.variance(std::max(0.0f, v0)))) continue;
                }
                const float dy = 2.0f * fy[n][i] + sh_y, dx = 2.0f * fx[n][i] + sh_x;
                const float d = std::hypot(dy, dx);
                if (std::isfinite(d)) {
                    f_disp.push_back(d);
                    f_fy.push_back(dy);
                    f_fx.push_back(dx);
                }
            }
            if (f_disp.size() >= 64) {
                const float med_d = detail::median(f_disp);
                std::sort(f_fy.begin(), f_fy.end());
                std::sort(f_fx.begin(), f_fx.end());
                const float iqr_y = f_fy[(f_fy.size() * 3) / 4] - f_fy[f_fy.size() / 4];
                const float iqr_x = f_fx[(f_fx.size() * 3) / 4] - f_fx[f_fx.size() / 4];
                if (std::hypot(iqr_y, iqr_x) <= 0.45f * med_d + 1.2f) {
                    dither = std::max(dither, med_d);
                }
            }
        }
    }
    if (dither < 4.0f) return out;
    if (!has_crop_shifts && !scene_rgb && w >= 64 && h >= 64 && execution.silicon_cleanup &&
        execution.silicon_cleanup(raw, h, w, cfa, fy, fx, mw, noise, out)) {
        return out;
    }
    const int hh = h / 2, wh = w / 2;
    bool is_bayer = true;
    for (int r = 0; r < 6 && is_bayer; ++r)
        for (int c = 0; c < 6; ++c)
            if (cfa[r * 6 + c] != cfa[(r & 1) * 6 + (c & 1)]) { is_bayer = false; break; }
    std::vector<float> scene;
    if (!scene_rgb) {
        scene.resize(std::size_t(hh) * wh * 3);
        const std::size_t n_frames = raw.size();
        const std::size_t step_n = (n_frames > 16) ? std::max<std::size_t>(1, n_frames / 16) : 1;
        detail::run(hh, execution, [&](int first, int last) {
            for (int r = first; r < last; ++r) for (int c = 0; c < wh; ++c) {
                const std::size_t hi = std::size_t(r) * wh + c;
                float vals[3][16];
                int cnt = 0;
                for (std::size_t off = 0; off < step_n && cnt < 16; ++off) {
                    for (std::size_t n = off; n < n_frames && cnt < 16; n += step_n) {
                        if (!mw.empty() && mw[n][hi] < .7f) continue;
                        const float y = 2 * (r + fy[n][hi]);
                        const float x = 2 * (c + fx[n][hi]);
                        if (!detail::inside(y, x, h, w)) continue;
                        const auto v = is_bayer ? detail::raw_rgb_bayer(raw[n], h, w, cfa, y, x)
                                                : detail::raw_rgb(raw[n], h, w, cfa, y, x);
                        vals[0][cnt] = v[0]; vals[1][cnt] = v[1]; vals[2][cnt] = v[2];
                        ++cnt;
                    }
                }
                float* dst = scene.data() + (std::size_t(r) * wh + c) * 3;
                if (cnt == 0) {
                    const auto fb = is_bayer ? detail::raw_rgb_bayer(raw[0], h, w, cfa, float(2 * r), float(2 * c))
                                             : detail::raw_rgb(raw[0], h, w, cfa, float(2 * r), float(2 * c));
                    dst[0] = fb[0]; dst[1] = fb[1]; dst[2] = fb[2];
                } else {
                    dst[0] = detail::median_small(vals[0], cnt);
                    dst[1] = detail::median_small(vals[1], cnt);
                    dst[2] = detail::median_small(vals[2], cnt);
                }
            }
        });
    }
    auto predicted = [&](float y, float x, int color) {
        if (scene_rgb)
            return detail::project_tent(scene_rgb, y, x, 2 * h, 2 * w, color);
        return detail::sample(scene.data(), hh, wh, y * .5f, x * .5f, 3, color);
    };
    const std::size_t n_frames_all = raw.size();
    std::vector<uint8_t> zero_flow(n_frames_all, 1), high_mw(n_frames_all, 1);
    for (std::size_t n = 0; n < n_frames_all; ++n) {
        if (!fy.empty()) {
            for (std::size_t i = 0; i < fy[n].size(); ++i)
                if (fy[n][i] != 0.0f || fx[n][i] != 0.0f) { zero_flow[n] = 0; break; }
        }
        if (!mw.empty()) {
            for (float m : mw[n])
                if (!(m >= .7f)) { high_mw[n] = 0; break; }
        }
    }
    const float* scene_ptr = scene.empty() ? nullptr : scene.data();
    const float sy_hi = float(hh - 2), sx_hi = float(wh - 2);
    auto eval_pixel_val = [&](int k, float ry, float rx, float v, bool zf, const float* mw_n) -> float {
        if (!zf && !detail::inside(ry, rx, h, w))
            return std::numeric_limits<float>::quiet_NaN();
        const float sy = 0.5f * ry, sx = 0.5f * rx;
        if (mw_n && detail::sample(mw_n, hh, wh, sy, sx) < .7f)
            return std::numeric_limits<float>::quiet_NaN();
        if (!scene_rgb && scene_ptr && sy >= 1.0f && sy < sy_hi && sx >= 1.0f && sx < sx_hi) {
            const int r0 = int(sy), c0 = int(sx);
            const float ty = sy - float(r0), tx = sx - float(c0);
            const float oty = 1.0f - ty, otx = 1.0f - tx;
            const std::size_t s_str = std::size_t(wh) * 3;
            const float* sr0 = scene_ptr + std::size_t(r0) * s_str + k;
            const float* sr1 = sr0 + s_str;
            const float a00 = sr0[std::size_t(c0) * 3], a01 = sr0[std::size_t(c0 + 1) * 3];
            const float a10 = sr1[std::size_t(c0) * 3], a11 = sr1[std::size_t(c0 + 1) * 3];
            const float h0 = otx * a00 + tx * a01;
            const float h1 = otx * a10 + tx * a11;
            const float estimate = oty * h0 + ty * h1;
            if (!std::isfinite(v + estimate) || estimate >= .15f)
                return std::numeric_limits<float>::quiet_NaN();
            const float var4 = 4.0f * noise.variance(estimate);
            float pred_xp, pred_xm, pred_yp, pred_ym;
            if (tx < 0.5f) {
                const float tx_s = tx + 0.5f, otx_s = 1.0f - tx_s;
                const float a0m = sr0[std::size_t(c0 - 1) * 3], a1m = sr1[std::size_t(c0 - 1) * 3];
                pred_xp = oty * (otx_s * a00 + tx_s * a01) + ty * (otx_s * a10 + tx_s * a11);
                pred_xm = oty * (otx_s * a0m + tx_s * a00) + ty * (otx_s * a1m + tx_s * a10);
            } else {
                const float tx_s = tx - 0.5f, otx_s = 1.0f - tx_s;
                const float a0p = sr0[std::size_t(c0 + 2) * 3], a1p = sr1[std::size_t(c0 + 2) * 3];
                pred_xm = oty * (otx_s * a00 + tx_s * a01) + ty * (otx_s * a10 + tx_s * a11);
                pred_xp = oty * (otx_s * a01 + tx_s * a0p) + ty * (otx_s * a11 + tx_s * a1p);
            }
            if (ty < 0.5f) {
                const float ty_s = ty + 0.5f, oty_s = 1.0f - ty_s;
                const float* srm1 = sr0 - s_str;
                const float hm1 = otx * srm1[std::size_t(c0) * 3] + tx * srm1[std::size_t(c0 + 1) * 3];
                pred_yp = oty_s * h0 + ty_s * h1;
                pred_ym = oty_s * hm1 + ty_s * h0;
            } else {
                const float ty_s = ty - 0.5f, oty_s = 1.0f - ty_s;
                const float* sr2 = sr1 + s_str;
                const float hp2 = otx * sr2[std::size_t(c0) * 3] + tx * sr2[std::size_t(c0 + 1) * 3];
                pred_ym = oty_s * h0 + ty_s * h1;
                pred_yp = oty_s * h1 + ty_s * hp2;
            }
            const float gx = 0.5f * (pred_xp - pred_xm);
            const float gy = 0.5f * (pred_yp - pred_ym);
            return (gx * gx + gy * gy < var4) ? (v - estimate) : std::numeric_limits<float>::quiet_NaN();
        }
        const float estimate = predicted(ry, rx, k);
        if (!std::isfinite(v + estimate) || estimate >= .15f)
            return std::numeric_limits<float>::quiet_NaN();
        const float var4 = 4.0f * noise.variance(estimate);
        const float gx = .5f * (predicted(ry, rx + 1, k) - predicted(ry, rx - 1, k));
        const float gy = .5f * (predicted(ry + 1, rx, k) - predicted(ry - 1, rx, k));
        return (gx * gx + gy * gy < var4) ? (v - estimate) : std::numeric_limits<float>::quiet_NaN();
    };
    auto fill_res_row = [&](std::size_t n, int r, float* res_row) {
        const uint8_t* rcfa = cfa + (r % 6) * 6;
        const float* raw_row = raw[n].data() + std::size_t(r) * w;
        const bool zf = zero_flow[n] != 0;
        const bool hmw = high_mw[n] != 0;
        const float* mw_n = (!hmw && !mw.empty()) ? mw[n].data() : nullptr;
        int cm = 0, c = 0;
        if (!zf && !fy.empty()) {
            const float* py = fy[n].data();
            const float* px = fx[n].data();
            for (; c + 4 <= w; c += 4) {
                float ry4[4], rx4[4];
                detail::inverse_flow4(py, px, hh, wh, float(r), float(c), ry4, rx4);
                for (int l = 0; l < 4; ++l) {
                    const int k = rcfa[cm];
                    if (++cm == 6) cm = 0;
                    res_row[c + l] = eval_pixel_val(k, ry4[l], rx4[l], raw_row[c + l], zf, mw_n);
                }
            }
        }
        for (; c < w; ++c) {
            const int k = rcfa[cm];
            if (++cm == 6) cm = 0;
            float ry = float(r), rx = float(c);
            if (!zf) detail::inverse_flow(fy, fx, n, hh, wh, float(r), float(c), ry, rx);
            res_row[c] = eval_pixel_val(k, ry, rx, raw_row[c], zf, mw_n);
        }
    };

    // 4-phase, 4-region cross-axis consensus for row (r, c%4) and column (c, r%4) ADC-bank FPN
    const bool use_4phase = (w >= 64 && h >= 64);
    const auto rdoms = c13_cross::normalize_domains(execution.row_adc_domains, w);
    const auto cdoms = c13_cross::normalize_domains(execution.col_adc_domains, h);
    const int n_rdoms = int(rdoms.size());
    const int n_cdoms = int(cdoms.size());
    const bool single_full_rdom = (n_rdoms == 1 && rdoms[0].begin == 0 && rdoms[0].end == w);
    const bool single_full_cdom = (n_cdoms == 1 && cdoms[0].begin == 0 && cdoms[0].end == h);

    std::vector<std::array<int, c13_cross::kRegions + 1>> c_cuts(static_cast<std::size_t>(n_rdoms));
    std::vector<std::array<int, c13_cross::kRegions + 1>> r_cuts(static_cast<std::size_t>(n_cdoms));
    int max_rdom_span = 0, max_cdom_span = 0;
    std::vector<int> col_to_rdom;
    if (!single_full_rdom) col_to_rdom.assign(std::size_t(w), -1);
    for (int d = 0; d < n_rdoms; ++d) {
        c_cuts[std::size_t(d)] = c13_cross::region_cutoffs(rdoms[std::size_t(d)]);
        max_rdom_span = std::max(max_rdom_span, rdoms[std::size_t(d)].end - rdoms[std::size_t(d)].begin);
        if (!single_full_rdom) {
            for (int c = rdoms[std::size_t(d)].begin; c < rdoms[std::size_t(d)].end; ++c) {
                col_to_rdom[std::size_t(c)] = d;
            }
        }
    }
    std::vector<int> row_to_cdom;
    std::vector<float> zero_col;
    if (!single_full_cdom) {
        row_to_cdom.assign(std::size_t(h), -1);
        zero_col.assign(std::size_t(w), 0.0f);
    }
    for (int d = 0; d < n_cdoms; ++d) {
        r_cuts[std::size_t(d)] = c13_cross::region_cutoffs(cdoms[std::size_t(d)]);
        max_cdom_span = std::max(max_cdom_span, cdoms[std::size_t(d)].end - cdoms[std::size_t(d)].begin);
        if (!single_full_cdom) {
            for (int r = cdoms[std::size_t(d)].begin; r < cdoms[std::size_t(d)].end; ++r) {
                row_to_cdom[std::size_t(r)] = d;
            }
        }
    }

    std::vector<std::vector<float>> row4(n_frames_all, std::vector<float>(std::size_t(n_rdoms) * h * 4, 0.0f)),
                                    col4(n_frames_all, std::vector<float>(std::size_t(n_cdoms) * 4 * w, 0.0f));
    static constexpr std::array<double, 97> kSiliconHpWeights = []() consteval {
        auto cexp = [](double x) constexpr noexcept -> double {
            constexpr double kLn2Hi = 0.693147180369123816490;
            constexpr double kLn2Lo = 1.90821492927058770002e-10;
            const int k = static_cast<int>(x >= 0.0 ? (x * std::numbers::log2e_v<double> + 0.5)
                                                    : (x * std::numbers::log2e_v<double> - 0.5));
            const double kf = static_cast<double>(k);
            const double r = (x - kf * kLn2Hi) - kf * kLn2Lo;
            double term = 1.0, sum = 1.0;
            for (int i = 1; i <= 20; ++i) {
                term *= r / static_cast<double>(i);
                sum += term;
            }
            if (k >= 0) {
                for (int i = 0; i < k; ++i) sum *= 2.0;
            } else {
                for (int i = 0; i < -k; ++i) sum *= 0.5;
            }
            return sum;
        };
        std::array<double, 97> hp{};
        for (int d = -48; d <= 48; ++d) hp[std::size_t(d + 48)] = cexp(-0.5 * double(d * d) / 256.0);
        return hp;
    }();
    auto highpass = [](std::vector<float>& v, const std::vector<unsigned char>& valid) {
        const auto source = v;
        const int sz = int(v.size());
        for (int i = 0; i < sz; ++i) {
            if (!valid[i]) { v[i] = 0; continue; }
            double sum = 0, den = 0;
            const int d0 = std::max(-48, -i), d1 = std::min(48, sz - 1 - i);
            for (int d = d0; d <= d1; ++d) {
                const int j = i + d;
                if (!valid[j]) continue;
                const double weight = kSiliconHpWeights[std::size_t(d + 48)];
                sum += weight * source[j]; den += weight;
            }
            v[i] = source[i] - float(sum / std::max(1e-20, den));
        }
    };
    const float hot_sigma = std::sqrt(noise.variance(.075f));
    const float hot_thr = 4 * hot_sigma;
    if (n_frames_all > 16 || has_crop_shifts) {
        const std::size_t np = std::size_t(h) * w;
        std::vector<float> res_buf(np, 0.0f);
        std::vector<uint16_t> cov_cnt(np, 0), valid_cnt(np, 0), above_cnt(np, 0);
        std::vector<double> acc_before(h, 0.0), acc_after(h, 0.0), acc_rms(h, 0.0);
        std::vector<std::size_t> acc_samples(h, 0), acc_changed(h, 0);
        {
            c13_cross::AxisWorkspace ws;
            for (std::size_t n = 0; n < n_frames_all; ++n) {
                const auto sh_n = shift_yx_at(n);
                const int sh_y = sh_n[0], sh_x = sh_n[1];
                detail::run(h, execution, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) fill_res_row(n, r, res_buf.data() + std::size_t(r) * w);
                });
                const float* res_one[1] = {res_buf.data()};
                float* row4_mut[1] = {row4[n].data()};
                const float* row4_const[1] = {row4[n].data()};
                float* col4_mut[1] = {col4[n].data()};
                c13_cross::estimate_rows_batch(
                    res_one, h, w, use_4phase, c_cuts, max_rdom_span, row4_mut, highpass, execution, ws);
                c13_cross::estimate_cols_batch(
                    res_one, h, w, use_4phase, single_full_rdom, col_to_rdom,
                    r_cuts, max_cdom_span, row4_const, col4_mut, highpass, execution, ws);

                float* raw_n = raw[n].data();
                const float* res_n = res_buf.data();
                const float* row_n = row4[n].data();
                const float* col_n = col4[n].data();
                detail::run(h, execution, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const int sr = r + sh_y;
                        const bool sr_ok = (unsigned(sr) < unsigned(h));
                        const int cd = single_full_cdom ? 0 : row_to_cdom[std::size_t(r)];
                        const float* col_r = (cd >= 0)
                            ? (col_n + (std::size_t(cd) * 4 + std::size_t(r & 3)) * w)
                            : zero_col.data();
                        const float* rv4_full = row_n + std::size_t(r) * 4;
                        const std::size_t row_off = std::size_t(r) * w;
                        const std::size_t srow_off = sr_ok ? (std::size_t(sr) * w) : 0u;
                        double rb_bef = 0.0, rb_aft = 0.0, rb_rms = 0.0;
                        std::size_t rb_samp = 0, rb_chg = 0;
                        for (int c = 0; c < w; ++c) {
                            const std::size_t pix = row_off + c;
                            float rf = 0.0f;
                            if (single_full_rdom) {
                                rf = rv4_full[c & 3];
                            } else {
                                const int rd = col_to_rdom[std::size_t(c)];
                                if (rd >= 0) rf = row_n[(std::size_t(rd) * h + std::size_t(r)) * 4 + std::size_t(c & 3)];
                            }
                            const float corr0 = rf + col_r[c];
                            raw_n[pix] -= corr0;
                            rb_rms += double(corr0) * corr0;
                            if (corr0 != 0.0f) ++rb_chg;
                            const int sc = c + sh_x;
                            const bool spix_ok = sr_ok && (unsigned(sc) < unsigned(w));
                            const std::size_t spix = spix_ok ? (srow_off + std::size_t(sc)) : 0u;
                            if (spix_ok && cov_cnt[spix] < 65535u) ++cov_cnt[spix];
                            const float cv = res_n[pix];
                            if (std::isfinite(cv)) {
                                const float d0 = cv - corr0;
                                if (spix_ok) {
                                    if (valid_cnt[spix] < 65535u) ++valid_cnt[spix];
                                    if (std::fabs(d0) > hot_thr && above_cnt[spix] < 65535u) ++above_cnt[spix];
                                }
                                rb_bef += double(cv) * cv;
                                rb_aft += double(d0) * d0;
                                ++rb_samp;
                            }
                        }
                        acc_before[r] += rb_bef;
                        acc_after[r] += rb_aft;
                        acc_rms[r] += rb_rms;
                        acc_samples[r] += rb_samp;
                        acc_changed[r] += rb_chg;
                    }
                });
            }
        }
        std::vector<float>().swap(res_buf);
        std::vector<std::size_t> hot_cands;
        for (std::size_t spix = 0; spix < np; ++spix) {
            const std::size_t fc = cov_cnt[spix];
            const std::size_t vc = valid_cnt[spix];
            if (fc >= 3 && vc * 4 >= fc * 3 && vc >= 3 && above_cnt[spix] >= vc / 2)
                hot_cands.push_back(spix);
        }
        std::vector<uint16_t>().swap(cov_cnt);
        std::vector<uint16_t>().swap(valid_cnt);
        std::vector<uint16_t>().swap(above_cnt);
        auto corr0_at = [&](std::size_t n, int r, int c) noexcept -> float {
            float rf = 0.0f;
            if (single_full_rdom) {
                rf = row4[n][std::size_t(r) * 4 + std::size_t(c & 3)];
            } else {
                const int rd = col_to_rdom[std::size_t(c)];
                if (rd >= 0) rf = row4[n][(std::size_t(rd) * h + std::size_t(r)) * 4 + std::size_t(c & 3)];
            }
            float cf = 0.0f;
            if (single_full_cdom) {
                cf = col4[n][std::size_t(r & 3) * w + std::size_t(c)];
            } else {
                const int cd = row_to_cdom[std::size_t(r)];
                if (cd >= 0) cf = col4[n][(std::size_t(cd) * 4 + std::size_t(r & 3)) * w + std::size_t(c)];
            }
            return rf + cf;
        };
        double hot_daft = 0.0, hot_drms = 0.0;
        std::ptrdiff_t hot_dchg = 0;
        if (!hot_cands.empty()) {
            const std::size_t step_n = (n_frames_all <= 32 || hot_cands.size() <= 4096)
                ? 1 : std::max<std::size_t>(1, n_frames_all / 16);
            const std::size_t n_chunks = std::min<std::size_t>(hot_cands.size(), 64);
            std::vector<double> ch_daft(n_chunks, 0.0), ch_drms(n_chunks, 0.0);
            std::vector<std::ptrdiff_t> ch_dchg(n_chunks, 0);
            detail::run(int(n_chunks), execution, [&](int c0, int c1) {
                std::vector<float> vals;
                vals.reserve(n_frames_all / step_n + 2);
                for (int ci = c0; ci < c1; ++ci) {
                    const std::size_t i0 = (hot_cands.size() * std::size_t(ci)) / n_chunks;
                    const std::size_t i1 = (hot_cands.size() * std::size_t(ci + 1)) / n_chunks;
                    double l_aft = 0.0, l_rms = 0.0;
                    std::ptrdiff_t l_chg = 0;
                    for (std::size_t hi = i0; hi < i1; ++hi) {
                        const std::size_t spix = hot_cands[hi];
                        const int sr = int(spix / w), sc = int(spix % w);
                        vals.clear();
                        std::size_t samp_cov = 0;
                        for (std::size_t n = 0; n < n_frames_all; n += step_n) {
                            const auto sh_n = shift_yx_at(n);
                            const int rn = sr - sh_n[0], cn = sc - sh_n[1];
                            if (unsigned(rn) >= unsigned(h) || unsigned(cn) >= unsigned(w)) continue;
                            ++samp_cov;
                            const int k = cfa[(rn % 6) * 6 + (cn % 6)];
                            const std::size_t pix = std::size_t(rn) * w + std::size_t(cn);
                            const bool zf = zero_flow[n] != 0;
                            const bool hmw = high_mw[n] != 0;
                            const float* mw_n = (!hmw && !mw.empty()) ? mw[n].data() : nullptr;
                            float ry = float(rn), rx = float(cn);
                            if (!zf) detail::inverse_flow(fy, fx, n, hh, wh, float(rn), float(cn), ry, rx);
                            const float corr0 = corr0_at(n, rn, cn);
                            const float res_orig = eval_pixel_val(k, ry, rx, raw[n][pix] + corr0, zf, mw_n);
                            if (std::isfinite(res_orig)) vals.push_back(res_orig - corr0);
                        }
                        if (vals.size() < 3 || vals.size() * 4 < samp_cov * 3) continue;
                        const float center = detail::median(vals);
                        const float tol = std::max(3 * hot_sigma, .35f * std::fabs(center));
                        int agree = 0;
                        for (float v : vals)
                            if (v * center > 0 && std::fabs(v - center) < tol) ++agree;
                        if (std::fabs(center) <= hot_thr || agree * 4 < int(vals.size()) * 3) continue;
                        const float hot = center;
                        for (float dv0 : vals)
                            l_aft += double(hot) * (double(hot) - 2.0 * double(dv0)) * double(step_n);
                        for (std::size_t n = 0; n_frames_all > n; ++n) {
                            const auto sh_n = shift_yx_at(n);
                            const int rn = sr - sh_n[0], cn = sc - sh_n[1];
                            if (unsigned(rn) >= unsigned(h) || unsigned(cn) >= unsigned(w)) continue;
                            const std::size_t pix = std::size_t(rn) * w + std::size_t(cn);
                            const float corr0 = corr0_at(n, rn, cn);
                            const float corr1 = corr0 + hot;
                            raw[n][pix] -= hot;
                            l_rms += double(corr1) * corr1 - double(corr0) * corr0;
                            if (corr0 == 0.0f && corr1 != 0.0f) ++l_chg;
                            else if (corr0 != 0.0f && corr1 == 0.0f) --l_chg;
                        }
                    }
                    ch_daft[ci] = l_aft; ch_drms[ci] = l_rms; ch_dchg[ci] = l_chg;
                }
            });
            for (std::size_t ci = 0; ci < n_chunks; ++ci) {
                hot_daft += ch_daft[ci];
                hot_drms += ch_drms[ci];
                hot_dchg += ch_dchg[ci];
            }
        }
        for (int r = 0; r < h; ++r) {
            out.before += acc_before[r];
            out.after += acc_after[r];
            out.rms_update += acc_rms[r];
            out.samples += acc_samples[r];
            out.changed += acc_changed[r];
        }
        out.after = std::max(0.0, out.after + hot_daft);
        out.rms_update = std::max(0.0, out.rms_update + hot_drms);
        out.changed = std::size_t(std::max<std::ptrdiff_t>(0, std::ptrdiff_t(out.changed) + hot_dchg));
        out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, np * n_frames_all));
        out.peak_scratch_bytes = (scene.size() + np + n_frames_all * (std::size_t(4) * n_rdoms * h + std::size_t(4) * n_cdoms * w)) * sizeof(float)
                               + 2 * np * sizeof(uint16_t);
        return out;
    }

    Frames residual_cache(n_frames_all, std::vector<float>(std::size_t(h) * w));
    const bool accelerated = !scene_rgb && execution.sensor_residual &&
        execution.sensor_residual(scene.data(), residual_cache);
    if (!accelerated) {
        detail::run(int(n_frames_all * h), execution, [&](int first, int last) {
            for (int row = first; row < last; ++row) {
                const std::size_t n = std::size_t(row) / h;
                const int r = row % h;
                fill_res_row(n, r, residual_cache[n].data() + std::size_t(r) * w);
            }
        });
    }
    const std::size_t n_frames = raw.size();
    std::vector<const float*> res_ptrs(n_frames), col_ptrs(n_frames), row4_ptrs(n_frames);
    std::vector<float*> row4_mut(n_frames), col4_mut(n_frames), raw_ptrs(n_frames);
    for (std::size_t n = 0; n < n_frames; ++n) {
        res_ptrs[n] = residual_cache[n].data();
        col_ptrs[n] = col4[n].data();
        row4_ptrs[n] = row4[n].data();
        row4_mut[n] = row4[n].data();
        col4_mut[n] = col4[n].data();
        raw_ptrs[n] = raw[n].data();
    }
    {
        c13_cross::AxisWorkspace ws;
        c13_cross::estimate_rows_batch(
            res_ptrs, h, w, use_4phase, c_cuts, max_rdom_span, row4_mut, highpass, execution, ws);
        c13_cross::estimate_cols_batch(
            res_ptrs, h, w, use_4phase, single_full_rdom, col_to_rdom,
            r_cuts, max_cdom_span, row4_ptrs, col4_mut, highpass, execution, ws);
    }
    std::vector<StageStats> row_stats(h);
    detail::run(h, execution, [&](int first, int last) {
        std::vector<float> values_vec, cached_vec;
        std::vector<const float*> row_r_vec(n_frames), col_r_vec(n_frames);
        std::vector<unsigned char> valid_vec;
        if (n_frames > 16) {
            values_vec.reserve(n_frames);
            cached_vec.resize(n_frames);
            valid_vec.resize(n_frames);
        }
        float values_s[16], cached_s[16];
        unsigned char valid_s[16];
        float* cached_p = (n_frames <= 16) ? cached_s : cached_vec.data();
        unsigned char* valid_p = (n_frames <= 16) ? valid_s : valid_vec.data();
        for (int r = first; r < last; ++r) {
            const int cd = single_full_cdom ? 0 : row_to_cdom[std::size_t(r)];
            const std::size_t c_phase_off = (std::size_t(std::max(0, cd)) * 4 + std::size_t(r & 3)) * w;
            const std::size_t r_off4 = std::size_t(r) * 4;
            for (std::size_t n = 0; n < n_frames; ++n) {
                row_r_vec[n] = row4_ptrs[n] + r_off4;
                col_r_vec[n] = (cd >= 0) ? (col_ptrs[n] + c_phase_off) : zero_col.data();
            }
            const float* const* row_r4 = row_r_vec.data();
            const float* const* col_rp = col_r_vec.data();
            auto row_val_n = [&](std::size_t n, int c, int c_ph) noexcept -> float {
                if (single_full_rdom) return row_r4[n][c_ph];
                const int rd = col_to_rdom[std::size_t(c)];
                return (rd >= 0) ? row4_ptrs[n][(std::size_t(rd) * h + std::size_t(r)) * 4 + std::size_t(c_ph)] : 0.0f;
            };
            double r_before = 0, r_after = 0, r_rms = 0;
            std::size_t r_samples = 0, r_changed = 0;
            const std::size_t row_off = std::size_t(r) * w;
            auto scalar_col = [&](int c) {
                const std::size_t pix = row_off + c;
                const int c_ph = c & 3;
                int valid_cnt = 0, above_thr = 0;
                for (std::size_t n = 0; n < n_frames; ++n) {
                    const float cv = res_ptrs[n][pix];
                    cached_p[n] = cv;
                    if (std::isfinite(cv)) {
                        valid_p[n] = 1;
                        ++valid_cnt;
                        const float dv = cv - row_val_n(n, c, c_ph) - col_rp[n][c];
                        if (std::fabs(dv) > hot_thr) ++above_thr;
                    } else {
                        valid_p[n] = 0;
                    }
                }
                float hot = 0;
                if (std::size_t(valid_cnt) * 4 >= n_frames * 3 && valid_cnt >= 3 &&
                    above_thr >= valid_cnt / 2) {
                    if (n_frames <= 16) {
                        int k = 0;
                        for (std::size_t n = 0; n < n_frames; ++n)
                            if (valid_p[n]) values_s[k++] = cached_p[n] - row_val_n(n, c, c_ph) - col_rp[n][c];
                        float tmp_m[16];
                        std::copy_n(values_s, valid_cnt, tmp_m);
                        const float center = detail::median_small(tmp_m, valid_cnt);
                        const float tol = std::max(3 * hot_sigma, .35f * std::fabs(center));
                        int agree = 0;
                        for (int i = 0; i < valid_cnt; ++i)
                            if (values_s[i] * center > 0 && std::fabs(values_s[i] - center) < tol) ++agree;
                        if (std::fabs(center) > hot_thr && agree * 4 >= valid_cnt * 3) hot = center;
                    } else {
                        values_vec.clear();
                        for (std::size_t n = 0; n < n_frames; ++n)
                            if (valid_p[n]) values_vec.push_back(cached_p[n] - row_val_n(n, c, c_ph) - col_rp[n][c]);
                        const float center = detail::median(values_vec);
                        const float tol = std::max(3 * hot_sigma, .35f * std::fabs(center));
                        int agree = 0;
                        for (float v : values_vec)
                            if (v * center > 0 && std::fabs(v - center) < tol) ++agree;
                        if (std::fabs(center) > hot_thr && agree * 4 >= valid_cnt * 3) hot = center;
                    }
                }
                for (std::size_t n = 0; n < n_frames; ++n) {
                    const float correction = row_val_n(n, c, c_ph) + col_rp[n][c] + hot;
                    if (valid_p[n]) {
                        const float v = cached_p[n];
                        r_before += double(v) * v;
                        const float d = v - correction;
                        r_after += double(d) * d;
                        ++r_samples;
                    }
                    raw_ptrs[n][pix] -= correction;
                    r_rms += double(correction) * correction;
                    if (correction != 0) ++r_changed;
                }
            };
            int c = 0;
#if defined(__aarch64__)
            if (single_full_rdom) {
                const float32x4_t thr_v = vdupq_n_f32(hot_thr);
                const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
                for (; c + 4 <= w; c += 4) {
                    const std::size_t pix = row_off + c;
                    uint32x4_t any_hot = vdupq_n_u32(0);
                    for (std::size_t n = 0; n < n_frames; ++n) {
                        const float32x4_t cv = vld1q_f32(res_ptrs[n] + pix);
                        const float32x4_t corr = vaddq_f32(vld1q_f32(row_r4[n]), vld1q_f32(col_rp[n] + c));
                        any_hot = vorrq_u32(any_hot, vcgtq_f32(vabdq_f32(cv, corr), thr_v));
                    }
                    if (vmaxvq_u32(any_hot) != 0) [[unlikely]] {
                        for (int l = 0; l < 4; ++l) scalar_col(c + l);
                        continue;
                    }
                    for (std::size_t n = 0; n < n_frames; ++n) {
                        const float32x4_t cv = vld1q_f32(res_ptrs[n] + pix);
                        const float32x4_t corr = vaddq_f32(vld1q_f32(row_r4[n]), vld1q_f32(col_rp[n] + c));
                        const float32x4_t rw = vld1q_f32(raw_ptrs[n] + pix);
                        vst1q_f32(raw_ptrs[n] + pix, vsubq_f32(rw, corr));
                        const uint32x4_t fin = vmvnq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(cv), exp_mask), exp_mask));
                        float cv_a[4], cr_a[4];
                        uint32_t fn_a[4];
                        vst1q_f32(cv_a, cv); vst1q_f32(cr_a, corr); vst1q_u32(fn_a, fin);
                        for (int l = 0; l < 4; ++l) {
                            const float cor = cr_a[l];
                            if (fn_a[l]) {
                                const float v = cv_a[l];
                                const float d = v - cor;
                                r_before += double(v) * v;
                                r_after += double(d) * d;
                                ++r_samples;
                            }
                            r_rms += double(cor) * cor;
                            if (cor != 0.0f) ++r_changed;
                        }
                    }
                }
            }
#elif defined(__AVX2__)
            if (single_full_rdom) {
                const __m128 thr_v = _mm_set1_ps(hot_thr);
                const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
                const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
                for (; c + 4 <= w; c += 4) {
                    const std::size_t pix = row_off + c;
                    __m128 any_hot = _mm_setzero_ps();
                    for (std::size_t n = 0; n < n_frames; ++n) {
                        const __m128 cv = _mm_loadu_ps(res_ptrs[n] + pix);
                        const __m128 corr = _mm_add_ps(_mm_loadu_ps(row_r4[n]), _mm_loadu_ps(col_rp[n] + c));
                        const __m128 ad = _mm_and_ps(_mm_sub_ps(cv, corr), abs_mask);
                        any_hot = _mm_or_ps(any_hot, _mm_cmp_ps(ad, thr_v, _CMP_GT_OQ));
                    }
                    if (_mm_movemask_ps(any_hot) != 0) [[unlikely]] {
                        for (int l = 0; l < 4; ++l) scalar_col(c + l);
                        continue;
                    }
                    for (std::size_t n = 0; n < n_frames; ++n) {
                        const __m128 cv = _mm_loadu_ps(res_ptrs[n] + pix);
                        const __m128 corr = _mm_add_ps(_mm_loadu_ps(row_r4[n]), _mm_loadu_ps(col_rp[n] + c));
                        const __m128 rw = _mm_loadu_ps(raw_ptrs[n] + pix);
                        _mm_storeu_ps(raw_ptrs[n] + pix, _mm_sub_ps(rw, corr));
                        const int fin_mask = _mm_movemask_ps(_mm_castsi128_ps(
                            _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(cv), exp_mask), exp_mask))) ^ 0xF;
                        float cv_a[4], cr_a[4];
                        _mm_storeu_ps(cv_a, cv); _mm_storeu_ps(cr_a, corr);
                        for (int l = 0; l < 4; ++l) {
                            const float cor = cr_a[l];
                            if ((fin_mask >> l) & 1) {
                                const float v = cv_a[l];
                                const float d = v - cor;
                                r_before += double(v) * v;
                                r_after += double(d) * d;
                                ++r_samples;
                            }
                            r_rms += double(cor) * cor;
                            if (cor != 0.0f) ++r_changed;
                        }
                    }
                }
            }
#endif
            for (; c < w; ++c) scalar_col(c);
            row_stats[r].before = r_before;
            row_stats[r].after = r_after;
            row_stats[r].rms_update = r_rms;
            row_stats[r].samples = r_samples;
            row_stats[r].changed = r_changed;
        }
    });
    for (auto& s : row_stats) detail::add_stats(out, s);
    out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, std::size_t(h) * w * raw.size()));
    out.peak_scratch_bytes = (scene.size() + raw.size() * (std::size_t(h) * w + 4 * std::size_t(n_rdoms) * h + 4 * std::size_t(n_cdoms) * w + 1)) * sizeof(float);
    return out;
}

inline StageStats demodulate_rolling_shutter_flicker(
    Frames& raw, const Frames& g_halfs, const Frames& fy, const Frames& fx, const Frames& mw,
    int h, int w, const Noise& noise, const Execution& execution,
    const std::vector<std::array<int, 2>>* crop_shifts_yx = nullptr
);

struct MultiframeRowPwmPlan {
    bool active = false;
    int n_frames = 0;
    int h = 0;
    std::vector<float> inv_gain; // [n * h * 3 + r * 3 + ch]
    std::vector<float> row_bias; // [n * h * 3 + r * 3 + ch]

    inline void apply_rect(
        int n, int oy_1x, int ox_1x, int sub_h, int sub_w,
        const uint8_t cfa6x6[6][6], float* dst_lin, float sat_cut
    ) const noexcept {
        if (!active || n < 0 || n >= n_frames) return;
        const size_t f_base = static_cast<size_t>(n) * static_cast<size_t>(h) * 3u;
        for (int r = 0; r < sub_h; ++r) {
            const int gr = oy_1x + r;
            if (gr < 0 || gr >= h) continue;
            const size_t r_base = f_base + static_cast<size_t>(gr) * 3u;
            const float g0 = inv_gain[r_base + 0u], g1 = inv_gain[r_base + 1u], g2 = inv_gain[r_base + 2u];
            const float b0 = row_bias[r_base + 0u], b1 = row_bias[r_base + 1u], b2 = row_bias[r_base + 2u];
            if (std::fabs(g0 - 1.0f) < 1e-6f && std::fabs(g1 - 1.0f) < 1e-6f && std::fabs(g2 - 1.0f) < 1e-6f &&
                std::fabs(b0) < 1e-7f && std::fabs(b1) < 1e-7f && std::fabs(b2) < 1e-7f) {
                continue;
            }
            const float gs[3] = {g0, g1, g2};
            const float bs[3] = {b0, b1, b2};
            const uint8_t* rcfa = cfa6x6[gr % 6];
            float* drow = dst_lin + static_cast<size_t>(r) * static_cast<size_t>(sub_w);
            for (int c = 0; c < sub_w; ++c) {
                const float v = drow[c];
                if (v >= sat_cut) continue;
                const uint8_t ch = rcfa[(ox_1x + c) % 6];
                if (ch < 3u) drow[c] = (v - bs[ch]) * gs[ch];
            }
        }
    }
};

inline double demean_rows_2d(const float* src, float* dst, int h, int w) noexcept {
    if (h <= 0 || w <= 0) return 0.0;
    double sq_tot = 0.0;
    const double inv_w = 1.0 / double(w);
    for (int r = 0; r < h; ++r) {
        const float* sr = src + static_cast<size_t>(r) * static_cast<size_t>(w);
        float* dr = dst + static_cast<size_t>(r) * static_cast<size_t>(w);
        double s = 0.0;
        for (int c = 0; c < w; ++c) s += double(sr[c]);
        const float m = float(s * inv_w);
        for (int c = 0; c < w; ++c) {
            const float d = sr[c] - m;
            dr[c] = d;
            sq_tot += double(d) * double(d);
        }
    }
    return std::sqrt(sq_tot / double(static_cast<size_t>(h) * static_cast<size_t>(w)));
}

inline double eval_warped_zncc_half(
    const float* ref_p, const float* cur_p, int hh, int wh,
    const float* fy, const float* fx
) noexcept {
    if (hh < 12 || wh < 12 || !ref_p || !cur_p || !fy || !fx) return -1.0;
    const int sr = std::max(1, hh / 48), sc = std::max(1, wh / 48);
    double s0 = 0.0, s1 = 0.0, s00 = 0.0, s11 = 0.0, s01 = 0.0;
    size_t cnt = 0;
    const int pad = std::min(6, std::min(hh, wh) / 6);
    for (int r = pad; r + pad < hh; r += sr) {
        for (int c = pad; c + pad < wh; c += sc) {
            const size_t i = static_cast<size_t>(r) * static_cast<size_t>(wh) + static_cast<size_t>(c);
            const float yw = float(r) + fy[i], xw = float(c) + fx[i];
            if (yw < 0.0f || yw > float(hh - 1) || xw < 0.0f || xw > float(wh - 1)) continue;
            const double a = double(ref_p[i]);
            const double b = double(detail::sample(cur_p, hh, wh, yw, xw));
            s0 += a; s1 += b; s00 += a * a; s11 += b * b; s01 += a * b;
            ++cnt;
        }
    }
    if (cnt < 24u) return -1.0;
    const double inv = 1.0 / double(cnt);
    const double va = std::max(1e-14, s00 - s0 * s0 * inv);
    const double vb = std::max(1e-14, s11 - s1 * s1 * inv);
    return (s01 - s0 * s1 * inv) / std::sqrt(va * vb);
}

template <typename FetchSampleFn, typename FlowEvalFn>
inline MultiframeRowPwmPlan estimate_multiframe_row_pwm_plan(
    int n_frames, int h, int w, const uint8_t cfa6x6[6][6],
    const Noise& noise, FetchSampleFn&& fetch_sample, FlowEvalFn&& eval_flow_mw
) {
    MultiframeRowPwmPlan plan;
    if (n_frames < 3 || h < 48 || w < 32) return plan;
    bool is_bayer = true;
    for (int r = 0; r < 6 && is_bayer; ++r)
        for (int c = 0; c < 6; ++c)
            if (cfa6x6[r][c] != cfa6x6[r & 1][c & 1]) { is_bayer = false; break; }

    const int target_cols = std::min(w, 192);
    const int col_blk = is_bayer ? 2 : 6;
    const int n_blocks = std::max(8, target_cols / col_blk);
    const int blk_stride = std::max(col_blk, ((w - col_blk) / std::max(1, n_blocks - 1) / col_blk) * col_blk);
    std::vector<int> cols;
    cols.reserve(static_cast<size_t>(target_cols + 12));
    for (int b0 = 0; b0 + col_blk <= w && static_cast<int>(cols.size()) < 240; b0 += blk_stride) {
        for (int d = 0; d < col_blk && b0 + d < w; ++d) cols.push_back(b0 + d);
    }
    const int nc = static_cast<int>(cols.size());
    if (nc < 16) return plan;

    // Cache strided samples y_sub[n][r * nc + j] and aligned anchor coords (y_anc, j_anc_ok)
    const size_t stride_f = static_cast<size_t>(h) * static_cast<size_t>(nc);
    std::vector<float> y_sub(static_cast<size_t>(n_frames) * stride_f, 0.0f);
    std::vector<float> ya_sub(static_cast<size_t>(n_frames) * stride_f, 0.0f);
    std::vector<float> xa_sub(static_cast<size_t>(n_frames) * stride_f, 0.0f);
    std::vector<uint8_t> ok_sub(static_cast<size_t>(n_frames) * stride_f, 0u);
    const float min_sig = std::max(0.012f, 4.5f * std::sqrt(std::max(1e-10f, noise.read_variance)));

    size_t comp_inb_sites = 0;
    size_t comp_good_mw = 0;
    for (int n = 0; n < n_frames; ++n) {
        const float sat_n = noise.frame_saturation_levels
            ? (0.88f * noise.frame_saturation_levels[static_cast<size_t>(n)])
            : 0.88f;
        for (int r = 0; r < h; ++r) {
            for (int j = 0; j < nc; ++j) {
                const int c = cols[static_cast<size_t>(j)];
                const size_t idx = static_cast<size_t>(n) * stride_f + static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(j);
                const float v = fetch_sample(n, r, c);
                float dy1 = 0.0f, dx1 = 0.0f, mw = 1.0f;
                if (n > 0) eval_flow_mw(n, r, c, dy1, dx1, mw);
                const float ya = float(r) - dy1;
                const float xa = float(c) - dx1;
                y_sub[idx] = v;
                ya_sub[idx] = ya;
                xa_sub[idx] = xa;
                const bool inb_unsat = std::isfinite(v) && v >= 0.0f && v < sat_n &&
                    ya >= 1.0f && ya <= float(h - 2) && xa >= 1.0f && xa <= float(w - 2) &&
                    std::fabs(dy1) <= 24.0f && std::fabs(dx1) <= 24.0f;
                if (n > 0 && inb_unsat && v >= min_sig) {
                    ++comp_inb_sites;
                    if (mw >= 0.50f) ++comp_good_mw;
                }
                if (inb_unsat && (n == 0 || mw >= 0.50f)) {
                    ok_sub[idx] = 1u;
                }
            }
        }
    }
    if (comp_inb_sites < 64u || double(comp_good_mw) < 0.65 * double(comp_inb_sites)) {
        return plan;
    }

    // Build 1x native-row x coarse-col scene per-channel reference via aligned cross-frame median,
    // plus exact cross-frame scene-row zero-sum gauge projection so static horizontal scene lines have 0 projection!
    const int gw = std::max(8, (w + 3) / 4);
    std::vector<float> scene_ref(static_cast<size_t>(h) * static_cast<size_t>(gw) * 3u, 0.0f);
    std::vector<uint8_t> scene_ok(static_cast<size_t>(h) * static_cast<size_t>(gw) * 3u, 0u);
    std::vector<float> cur_inv(static_cast<size_t>(n_frames) * static_cast<size_t>(h) * 3u, 1.0f);

    auto rebuild_scene_ref = [&]() {
        std::vector<float> acc_sum(scene_ref.size(), 0.0f), acc_w(scene_ref.size(), 0.0f);
        for (int n = 0; n < n_frames; ++n) {
            for (int r = 0; r < h; ++r) {
                const uint8_t* rcfa = cfa6x6[r % 6];
                for (int j = 0; j < nc; ++j) {
                    const size_t idx = static_cast<size_t>(n) * stride_f + static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(j);
                    if (!ok_sub[idx]) continue;
                    const int c = cols[static_cast<size_t>(j)];
                    const uint8_t ch = rcfa[c % 6];
                    if (ch >= 3u) continue;
                    const float v_corr = y_sub[idx] * cur_inv[(static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u + ch];
                    const float ya = ya_sub[idx];
                    const float gx_f = xa_sub[idx] * 0.25f;
                    const int r0 = std::clamp(int(std::floor(ya)), 0, h - 1);
                    const int r1 = std::min(h - 1, r0 + 1);
                    const float ty = ya - float(r0);
                    const int x0 = std::clamp(int(std::floor(gx_f)), 0, gw - 1);
                    const int x1 = std::min(gw - 1, x0 + 1);
                    const float tx = std::clamp(gx_f - float(x0), 0.0f, 1.0f);
                    const float w00 = (1.0f - ty) * (1.0f - tx);
                    const float w01 = (1.0f - ty) * tx;
                    const float w10 = ty * (1.0f - tx);
                    const float w11 = ty * tx;
                    auto splat = [&](int rr, int xx, float wt) {
                        if (wt <= 1e-5f) return;
                        const size_t si = (static_cast<size_t>(rr) * static_cast<size_t>(gw) + static_cast<size_t>(xx)) * 3u + ch;
                        acc_sum[si] += wt * v_corr;
                        acc_w[si] += wt;
                    };
                    splat(r0, x0, w00); splat(r0, x1, w01);
                    splat(r1, x0, w10); splat(r1, x1, w11);
                }
            }
        }
        // Fill sparse CFA rows on each channel via vertical 1-row neighbor interpolation when needed
        for (int r = 0; r < h; ++r) {
            for (int x = 0; x < gw; ++x) {
                const size_t si = (static_cast<size_t>(r) * static_cast<size_t>(gw) + static_cast<size_t>(x)) * 3u;
                for (int ch = 0; ch < 3; ++ch) {
                    if (acc_w[si + ch] > 0.15f) {
                        scene_ref[si + ch] = acc_sum[si + ch] / acc_w[si + ch];
                        scene_ok[si + ch] = 1u;
                    } else {
                        scene_ok[si + ch] = 0u;
                    }
                }
            }
        }
        for (int r = 0; r < h; ++r) {
            for (int x = 0; x < gw; ++x) {
                const size_t si = (static_cast<size_t>(r) * static_cast<size_t>(gw) + static_cast<size_t>(x)) * 3u;
                for (int ch = 0; ch < 3; ++ch) {
                    if (scene_ok[si + ch]) continue;
                    float s_nb = 0.0f, w_nb = 0.0f;
                    for (int dr = -2; dr <= 2; ++dr) {
                        const int rr = std::clamp(r + dr, 0, h - 1);
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int xx = std::clamp(x + dx, 0, gw - 1);
                            const size_t ni = (static_cast<size_t>(rr) * static_cast<size_t>(gw) + static_cast<size_t>(xx)) * 3u + ch;
                            if (scene_ok[ni]) {
                                const float wt = 1.0f / (1.0f + float( std::abs(dr) + std::abs(dx) ));
                                s_nb += wt * scene_ref[ni];
                                w_nb += wt;
                            }
                        }
                    }
                    if (w_nb > 0.0f) {
                        scene_ref[si + ch] = s_nb / w_nb;
                        scene_ok[si + ch] = 2u;
                    }
                }
            }
        }
    };

    auto sample_scene = [&](float ya, float xa, uint8_t ch, float& out_s, float& out_gy) -> bool {
        const int r0 = std::clamp(int(std::floor(ya)), 0, h - 1);
        const int r1 = std::min(h - 1, r0 + 1);
        const float ty = std::clamp(ya - float(r0), 0.0f, 1.0f);
        const float gx_f = std::clamp(xa * 0.25f, 0.0f, float(gw - 1));
        const int x0 = std::clamp(int(std::floor(gx_f)), 0, gw - 1);
        const int x1 = std::min(gw - 1, x0 + 1);
        const float tx = std::clamp(gx_f - float(x0), 0.0f, 1.0f);
        auto at = [&](int rr, int xx) -> std::pair<float, bool> {
            const size_t si = (static_cast<size_t>(rr) * static_cast<size_t>(gw) + static_cast<size_t>(xx)) * 3u + ch;
            return {scene_ref[si], scene_ok[si] != 0u};
        };
        auto p00 = at(r0, x0), p01 = at(r0, x1), p10 = at(r1, x0), p11 = at(r1, x1);
        if (!p00.second || !p01.second || !p10.second || !p11.second) return false;
        const float v0 = (1.0f - tx) * p00.first + tx * p01.first;
        const float v1 = (1.0f - tx) * p10.first + tx * p11.first;
        out_s = (1.0f - ty) * v0 + ty * v1;
        const int rm = std::max(0, r0 - 1), rp = std::min(h - 1, r1 + 1);
        auto pm = at(rm, x0), pp = at(rp, x0);
        out_gy = (pm.second && pp.second) ? (0.5f * std::fabs(pp.first - pm.first)) : std::fabs(v1 - v0);
        return true;
    };

    bool pwm_certified = false;
    std::vector<float> eta_n_r_c(static_cast<size_t>(n_frames) * static_cast<size_t>(h) * 3u, 0.0f);
    std::vector<float> sig_n_r_c(static_cast<size_t>(n_frames) * static_cast<size_t>(h) * 3u, 1e-2f);
    std::vector<uint8_t> has_n_r_c(static_cast<size_t>(n_frames) * static_cast<size_t>(h) * 3u, 0u);

    for (int iter = 0; iter < 2; ++iter) {
        rebuild_scene_ref();
        std::fill(eta_n_r_c.begin(), eta_n_r_c.end(), 0.0f);
        std::fill(has_n_r_c.begin(), has_n_r_c.end(), 0u);

        for (int n = 0; n < n_frames; ++n) {
            std::vector<float> row_logs[3], row_y[3], row_s[3], row_pv[3];
            for (int ch = 0; ch < 3; ++ch) {
                row_logs[ch].reserve(static_cast<size_t>(nc));
                row_y[ch].reserve(static_cast<size_t>(nc));
                row_s[ch].reserve(static_cast<size_t>(nc));
                row_pv[ch].reserve(static_cast<size_t>(nc));
            }
            for (int r = 0; r < h; ++r) {
                const uint8_t* rcfa = cfa6x6[r % 6];
                for (int ch = 0; ch < 3; ++ch) {
                    row_logs[ch].clear(); row_y[ch].clear(); row_s[ch].clear(); row_pv[ch].clear();
                }
                for (int j = 0; j < nc; ++j) {
                    const size_t idx = static_cast<size_t>(n) * stride_f + static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(j);
                    if (!ok_sub[idx]) continue;
                    const int c = cols[static_cast<size_t>(j)];
                    const uint8_t ch = rcfa[c % 6];
                    if (ch >= 3u) continue;
                    const float yv = y_sub[idx];
                    if (yv <= 1e-5f) continue;
                    float s_ref = 0.0f, s_gy = 0.0f;
                    if (!sample_scene(ya_sub[idx], xa_sub[idx], ch, s_ref, s_gy)) continue;
                    if (s_ref < min_sig || s_ref > 0.82f) continue;
                    const float pix_var = std::max(1e-8f, noise.frame_variance(n, s_ref));
                    if (s_gy * s_gy > 12.0f * pix_var + 0.0006f * s_ref * s_ref) continue;
                    row_logs[ch].push_back(std::log(std::clamp(yv / s_ref, 0.5f, 2.0f)));
                    row_y[ch].push_back(yv);
                    row_s[ch].push_back(s_ref);
                    row_pv[ch].push_back(pix_var);
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t ri = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u + static_cast<size_t>(ch);
                    if (row_logs[ch].size() < 6u) continue;
                    std::vector<float> ltmp = row_logs[ch];
                    const float med_l = detail::median(ltmp);
                    double sum_ws = 0.0, sum_wy = 0.0, sum_var = 0.0;
                    int inl_cnt = 0;
                    for (size_t k = 0; k < row_logs[ch].size(); ++k) {
                        const float tol = std::max(0.06f, 3.5f * std::sqrt(row_pv[ch][k]) / row_s[ch][k]);
                        if (std::fabs(row_logs[ch][k] - med_l) > tol) continue;
                        const double wt = double(row_s[ch][k]) / double(row_pv[ch][k]);
                        sum_wy += wt * double(row_y[ch][k]);
                        sum_ws += wt * double(row_s[ch][k]);
                        sum_var += wt * wt * double(row_pv[ch][k]);
                        ++inl_cnt;
                    }
                    if (inl_cnt >= 5 && sum_ws > 1e-8 && sum_wy > 1e-8) {
                        const double ratio = std::clamp(sum_wy / sum_ws, 0.72, 1.38);
                        eta_n_r_c[ri] = float(std::log(ratio));
                        sig_n_r_c[ri] = float(std::sqrt(sum_var) / sum_ws);
                        has_n_r_c[ri] = 1u;
                    }
                }
            }
            // Interpolate missing CFA rows (e.g. R absent on odd RGGB rows, B absent on even RGGB rows) along r
            for (int ch = 0; ch < 3; ++ch) {
                int last_valid = -1;
                for (int r = 0; r < h; ++r) {
                    const size_t ri = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u + static_cast<size_t>(ch);
                    if (has_n_r_c[ri]) {
                        if (last_valid < 0) {
                            for (int rr = 0; rr < r; ++rr) {
                                const size_t dst_i = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(rr)) * 3u + static_cast<size_t>(ch);
                                eta_n_r_c[dst_i] = eta_n_r_c[ri];
                                sig_n_r_c[dst_i] = sig_n_r_c[ri];
                            }
                        } else if (r - last_valid > 1) {
                            const size_t li = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(last_valid)) * 3u + static_cast<size_t>(ch);
                            for (int rr = last_valid + 1; rr < r; ++rr) {
                                const float t = float(rr - last_valid) / float(r - last_valid);
                                const size_t dst_i = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(rr)) * 3u + static_cast<size_t>(ch);
                                eta_n_r_c[dst_i] = (1.0f - t) * eta_n_r_c[li] + t * eta_n_r_c[ri];
                                sig_n_r_c[dst_i] = 0.5f * (sig_n_r_c[li] + sig_n_r_c[ri]);
                            }
                        }
                        last_valid = r;
                    }
                }
                if (last_valid >= 0 && last_valid < h - 1) {
                    const size_t li = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(last_valid)) * 3u + static_cast<size_t>(ch);
                    for (int rr = last_valid + 1; rr < h; ++rr) {
                        const size_t dst_i = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(rr)) * 3u + static_cast<size_t>(ch);
                        eta_n_r_c[dst_i] = eta_n_r_c[li];
                        sig_n_r_c[dst_i] = sig_n_r_c[li];
                    }
                }
            }
        }

        // Continuous subpixel cross-frame scene-row zero-sum projection: cancels static horizontal scene features!
        std::vector<double> scene_eta_sum(static_cast<size_t>(h) * 3u, 0.0);
        std::vector<double> scene_eta_w(static_cast<size_t>(h) * 3u, 0.0);
        std::vector<float> med_dy_frame(static_cast<size_t>(n_frames), 0.0f);
        for (int n = 1; n < n_frames; ++n) {
            std::vector<float> dys;
            dys.reserve(256);
            for (int r = h / 8; r < h - h / 8; r += std::max(1, h / 16)) {
                for (int j = 0; j < nc; j += std::max(1, nc / 16)) {
                    const size_t idx = static_cast<size_t>(n) * stride_f + static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(j);
                    if (ok_sub[idx]) dys.push_back(float(r) - ya_sub[idx]);
                }
            }
            if (!dys.empty()) med_dy_frame[static_cast<size_t>(n)] = detail::median(dys);
        }
        for (int n = 0; n < n_frames; ++n) {
            for (int r = 0; r < h; ++r) {
                const float ys = std::clamp(float(r) - med_dy_frame[static_cast<size_t>(n)], 0.0f, float(h - 1));
                const int s0 = std::clamp(int(std::floor(ys)), 0, h - 1);
                const int s1 = std::min(h - 1, s0 + 1);
                const double t = double(ys - float(s0));
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t ri = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u + static_cast<size_t>(ch);
                    const double v = double(eta_n_r_c[ri]);
                    scene_eta_sum[static_cast<size_t>(s0) * 3u + static_cast<size_t>(ch)] += (1.0 - t) * v;
                    scene_eta_w[static_cast<size_t>(s0) * 3u + static_cast<size_t>(ch)] += (1.0 - t);
                    scene_eta_sum[static_cast<size_t>(s1) * 3u + static_cast<size_t>(ch)] += t * v;
                    scene_eta_w[static_cast<size_t>(s1) * 3u + static_cast<size_t>(ch)] += t;
                }
            }
        }
        auto eval_scene_eta = [&](float ys, int ch) -> float {
            ys = std::clamp(ys, 0.0f, float(h - 1));
            const int s0 = std::clamp(int(std::floor(ys)), 0, h - 1);
            const int s1 = std::min(h - 1, s0 + 1);
            const float t = ys - float(s0);
            const size_t i0 = static_cast<size_t>(s0) * 3u + static_cast<size_t>(ch);
            const size_t i1 = static_cast<size_t>(s1) * 3u + static_cast<size_t>(ch);
            const float v0 = (scene_eta_w[i0] > 1e-6) ? float(scene_eta_sum[i0] / scene_eta_w[i0]) : 0.0f;
            const float v1 = (scene_eta_w[i1] > 1e-6) ? float(scene_eta_sum[i1] / scene_eta_w[i1]) : v0;
            return (1.0f - t) * v0 + t * v1;
        };

        auto sg9_eval = [&](const std::vector<float>& vec, int r) -> float {
            if (r >= 4 && r <= h - 5) {
                static constexpr float kSg[9] = {
                    -21.0f / 231.0f, 14.0f / 231.0f, 39.0f / 231.0f, 54.0f / 231.0f, 59.0f / 231.0f,
                     54.0f / 231.0f, 39.0f / 231.0f, 14.0f / 231.0f, -21.0f / 231.0f
                };
                float s = 0.0f;
                for (int d = -4; d <= 4; ++d) s += kSg[d + 4] * vec[static_cast<size_t>(r + d)];
                return s;
            }
            // Exact boundary quadratic WLS (preserves slope & curvature right up to r=0 and r=h-1!)
            double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0;
            double b0 = 0.0, b1 = 0.0, b2 = 0.0;
            const int r_lo = std::max(0, r - 6), r_hi = std::min(h - 1, r + 6);
            for (int rr = r_lo; rr <= r_hi; ++rr) {
                const double x = double(rr - r);
                const double w = 1.0 / (1.0 + 0.04 * x * x);
                const double y = double(vec[static_cast<size_t>(rr)]);
                const double x2 = x * x;
                m0 += w; m1 += w * x; m2 += w * x2; m3 += w * x * x2; m4 += w * x2 * x2;
                b0 += w * y; b1 += w * x * y; b2 += w * x2 * y;
            }
            // Cramer's rule for 3x3 symmetric system evaluated at x = 0 (c0)
            const double a00 = m0, a01 = m1, a02 = m2;
            const double a11 = m2, a12 = m3, a22 = m4;
            const double det = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02) + a02 * (a01 * a12 - a11 * a02);
            if (std::fabs(det) <= 1e-12) return vec[static_cast<size_t>(r)];
            const double num0 = b0 * (a11 * a22 - a12 * a12) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a12 - a11 * b2);
            return float(num0 / det);
        };

        std::vector<float> smooth_eta(eta_n_r_c.size(), 0.0f);
        int active_frame_channels = 0;
        for (int n = 0; n < n_frames; ++n) {
            for (int ch = 0; ch < 3; ++ch) {
                std::vector<float> centered(static_cast<size_t>(h), 0.0f);
                double mean_f = 0.0;
                for (int r = 0; r < h; ++r) {
                    const float ys = float(r) - med_dy_frame[static_cast<size_t>(n)];
                    const float sc_m = eval_scene_eta(ys, ch);
                    const size_t ri = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u + static_cast<size_t>(ch);
                    centered[static_cast<size_t>(r)] = eta_n_r_c[ri] - sc_m;
                    mean_f += double(centered[static_cast<size_t>(r)]);
                }
                mean_f /= double(h);
                for (int r = 0; r < h; ++r) centered[static_cast<size_t>(r)] -= float(mean_f);

                // Lag-1 and lag-2 autocorrelation on un-smoothed centered[r] cleanly separates bandlimited
                // rolling-shutter PWM/flicker (rho_1 > 0.50, rho_2 > 0.20) from white row readout noise (rho ~ 0)!
                double c00 = 0.0, c01 = 0.0, c02 = 0.0;
                for (int r = 0; r < h; ++r) {
                    const double v0 = double(centered[static_cast<size_t>(r)]);
                    c00 += v0 * v0;
                    if (r + 1 < h) c01 += v0 * double(centered[static_cast<size_t>(r + 1)]);
                    if (r + 2 < h) c02 += v0 * double(centered[static_cast<size_t>(r + 2)]);
                }
                const double rho1 = (c00 > 1e-12) ? (c01 / c00) : 0.0;
                const double rho2 = (c00 > 1e-12) ? (c02 / c00) : 0.0;

                double dev_sq = 0.0, nse_sq = 0.0;
                int eval_cnt = 0, flips = 0, prev_sgn = 0;
                for (int r = 0; r < h; ++r) {
                    const float sm = sg9_eval(centered, r);
                    const size_t ri = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u + static_cast<size_t>(ch);
                    smooth_eta[ri] = sm;
                    if (has_n_r_c[ri]) {
                        const double nse = std::max(1.5e-3, double(sig_n_r_c[ri]) * 0.55);
                        dev_sq += double(sm) * double(sm);
                        nse_sq += nse * nse;
                        ++eval_cnt;
                        const int sgn = (double(sm) > 1.8 * nse) ? 1 : ((double(sm) < -1.8 * nse) ? -1 : 0);
                        if (sgn != 0 && prev_sgn != 0 && sgn != prev_sgn) ++flips;
                        if (sgn != 0) prev_sgn = sgn;
                    }
                }
                if (eval_cnt >= 16) {
                    const double rms_d = std::sqrt(dev_sq / double(eval_cnt));
                    const double rms_n = std::sqrt(nse_sq / double(eval_cnt));
                    if (rho1 > 0.50 && rho2 > 0.20 && flips >= 3 && rms_d > 3.5 * rms_n && rms_d > 0.012) {
                        ++active_frame_channels;
                    }
                }
            }
        }
        if (active_frame_channels < std::max(2, n_frames / 2)) {
            return plan;
        }
        pwm_certified = true;
        for (size_t i = 0; i < cur_inv.size(); ++i) {
            cur_inv[i] = std::clamp(std::exp(-smooth_eta[i]), 0.72f, 1.38f);
        }
    }

    if (!pwm_certified) return plan;

    // Estimate temporally independent scalar row-line readout clamp offset pooled across all columns on row (n, r)
    rebuild_scene_ref();
    std::vector<float> row_bias(cur_inv.size(), 0.0f);
    std::vector<double> scene_bias_sum(static_cast<size_t>(h), 0.0);
    std::vector<double> scene_bias_w(static_cast<size_t>(h), 0.0);
    std::vector<float> raw_bias_1d(static_cast<size_t>(n_frames) * static_cast<size_t>(h), 0.0f);
    std::vector<float> sig_bias_1d(static_cast<size_t>(n_frames) * static_cast<size_t>(h), 1e-2f);
    std::vector<uint8_t> has_bias_1d(static_cast<size_t>(n_frames) * static_cast<size_t>(h), 0u);
    std::vector<float> med_dy_f(static_cast<size_t>(n_frames), 0.0f);
    for (int n = 1; n < n_frames; ++n) {
        std::vector<float> dys;
        for (int r = h / 8; r < h - h / 8; r += std::max(1, h / 16))
            for (int j = 0; j < nc; j += std::max(1, nc / 16)) {
                const size_t idx = static_cast<size_t>(n) * stride_f + static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(j);
                if (ok_sub[idx]) dys.push_back(float(r) - ya_sub[idx]);
            }
        if (!dys.empty()) med_dy_f[static_cast<size_t>(n)] = detail::median(dys);
    }
    for (int n = 0; n < n_frames; ++n) {
        for (int r = 0; r < h; ++r) {
            const uint8_t* rcfa = cfa6x6[r % 6];
            double sum_wd = 0.0, sum_w = 0.0;
            int cnt_b = 0;
            for (int j = 0; j < nc; ++j) {
                const size_t idx = static_cast<size_t>(n) * stride_f + static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(j);
                if (!ok_sub[idx]) continue;
                const int c = cols[static_cast<size_t>(j)];
                const uint8_t ch = rcfa[c % 6];
                if (ch >= 3u) continue;
                float s_ref = 0.0f, s_gy = 0.0f;
                if (!sample_scene(ya_sub[idx], xa_sub[idx], ch, s_ref, s_gy)) continue;
                if (s_ref > 0.82f) continue;
                const float pix_var = std::max(1e-8f, noise.frame_variance(n, s_ref));
                if (s_gy * s_gy > 8.0f * pix_var) continue;
                const size_t ri = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u + static_cast<size_t>(ch);
                const float v_demod = y_sub[idx] * cur_inv[ri];
                const double wt = 1.0 / double(pix_var);
                sum_wd += wt * double(v_demod - s_ref);
                sum_w += wt;
                ++cnt_b;
            }
            const size_t bi = static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r);
            if (cnt_b >= 16 && sum_w > 0.0) {
                const double b_val = sum_wd / sum_w;
                raw_bias_1d[bi] = float(b_val);
                sig_bias_1d[bi] = float(1.0 / std::sqrt(sum_w));
                has_bias_1d[bi] = 1u;
                const float ys = std::clamp(float(r) - med_dy_f[static_cast<size_t>(n)], 0.0f, float(h - 1));
                const int s0 = std::clamp(int(std::floor(ys)), 0, h - 1);
                const int s1 = std::min(h - 1, s0 + 1);
                const double t = double(ys - float(s0));
                scene_bias_sum[static_cast<size_t>(s0)] += (1.0 - t) * b_val;
                scene_bias_w[static_cast<size_t>(s0)] += (1.0 - t);
                scene_bias_sum[static_cast<size_t>(s1)] += t * b_val;
                scene_bias_w[static_cast<size_t>(s1)] += t;
            }
        }
    }
    for (int n = 0; n < n_frames; ++n) {
        double b_sq = 0.0, n_sq = 0.0;
        int cnt = 0;
        for (int r = 0; r < h; ++r) {
            const size_t bi = static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r);
            if (!has_bias_1d[bi]) continue;
            const float ys = std::clamp(float(r) - med_dy_f[static_cast<size_t>(n)], 0.0f, float(h - 1));
            const int s0 = std::clamp(int(std::floor(ys)), 0, h - 1);
            const int s1 = std::min(h - 1, s0 + 1);
            const float t = ys - float(s0);
            const float sb0 = (scene_bias_w[static_cast<size_t>(s0)] > 1e-6) ? float(scene_bias_sum[static_cast<size_t>(s0)] / scene_bias_w[static_cast<size_t>(s0)]) : 0.0f;
            const float sb1 = (scene_bias_w[static_cast<size_t>(s1)] > 1e-6) ? float(scene_bias_sum[static_cast<size_t>(s1)] / scene_bias_w[static_cast<size_t>(s1)]) : sb0;
            const float cb = raw_bias_1d[bi] - ((1.0f - t) * sb0 + t * sb1);
            raw_bias_1d[bi] = cb;
            b_sq += double(cb) * double(cb);
            n_sq += double(sig_bias_1d[bi]) * double(sig_bias_1d[bi]);
            ++cnt;
        }
        const double wiener = (cnt >= 16 && b_sq > 2.2 * n_sq) ? std::clamp(1.0 - (1.2 * n_sq) / b_sq, 0.0, 0.90) : 0.0;
        if (wiener > 0.0) {
            for (int r = 0; r < h; ++r) {
                const size_t bi = static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r);
                if (!has_bias_1d[bi]) continue;
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t ri = bi * 3u + static_cast<size_t>(ch);
                    row_bias[ri] = float(wiener * double(raw_bias_1d[bi]) / std::max(0.5, double(cur_inv[ri])));
                }
            }
        }
    }

    plan.active = true;
    plan.n_frames = n_frames;
    plan.h = h;
    plan.inv_gain = std::move(cur_inv);
    plan.row_bias = std::move(row_bias);
    return plan;
}

inline StageStats apply_multiframe_row_pwm_plan_in_place(
    Frames& raw, const MultiframeRowPwmPlan& plan, const uint8_t cfa6x6[6][6],
    int h, int w, const Noise& noise, const Execution& execution
) {
    StageStats out;
    if (!plan.active) return out;
    const int n_frames = std::min(static_cast<int>(raw.size()), plan.n_frames);
    for (int n = 0; n < n_frames; ++n) {
        const float sat_cut = noise.frame_saturation_levels ? (0.985f * noise.frame_saturation_levels[n]) : 0.985f;
        std::vector<double> row_sq(static_cast<size_t>(h), 0.0);
        detail::run(h, execution, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                float* rptr = raw[static_cast<size_t>(n)].data() + static_cast<size_t>(r) * static_cast<size_t>(w);
                double lsq = 0.0;
                const size_t r_base = (static_cast<size_t>(n) * static_cast<size_t>(h) + static_cast<size_t>(r)) * 3u;
                const float gs[3] = {plan.inv_gain[r_base], plan.inv_gain[r_base + 1u], plan.inv_gain[r_base + 2u]};
                const float bs[3] = {plan.row_bias[r_base], plan.row_bias[r_base + 1u], plan.row_bias[r_base + 2u]};
                const uint8_t* rcfa = cfa6x6[r % 6];
                for (int c = 0; c < w; ++c) {
                    const float v = rptr[c];
                    if (v >= sat_cut) continue;
                    const uint8_t ch = rcfa[c % 6];
                    if (ch < 3u) {
                        const float vn = (v - bs[ch]) * gs[ch];
                        rptr[c] = vn;
                        lsq += double(vn - v) * double(vn - v);
                    }
                }
                row_sq[static_cast<size_t>(r)] = lsq;
            }
        });
        double f_sq = 0.0;
        for (double s : row_sq) f_sq += s;
        out.changed += static_cast<size_t>(h) * static_cast<size_t>(w);
        out.samples += static_cast<size_t>(h) * static_cast<size_t>(w);
        out.rms_update = std::max(out.rms_update, std::sqrt(f_sq / std::max<size_t>(1, static_cast<size_t>(h) * static_cast<size_t>(w))));
    }
    return out;
}

inline StageStats demodulate_multiframe_row_pwm_in_place(
    Frames& raw, const uint8_t cfa6x6[6][6], const Frames& fy, const Frames& fx, const Frames& mw,
    int h, int w, const Noise& noise, const Execution& execution
) {
    const int n_frames = static_cast<int>(raw.size());
    const int hh = h / 2, wh = w / 2;
    if (n_frames < 3 || h < 48 || w < 32) return {};
    auto plan = estimate_multiframe_row_pwm_plan(
        n_frames, h, w, cfa6x6, noise,
        [&](int n, int r, int c) noexcept -> float {
            return raw[static_cast<size_t>(n)][static_cast<size_t>(r) * static_cast<size_t>(w) + static_cast<size_t>(c)];
        },
        [&](int n, int r, int c, float& dy1, float& dx1, float& mw_out) noexcept {
            const float h_hi = float(std::max(0, hh - 1));
            const float w_hi = float(std::max(0, wh - 1));
            float yh = std::clamp(0.5f * float(r), 0.0f, h_hi);
            float xh = std::clamp(0.5f * float(c), 0.0f, w_hi);
            dy1 = 0.0f;
            dx1 = 0.0f;
            const bool has_fy = (!fy.empty() && !fy[static_cast<size_t>(n)].empty());
            const bool has_fx = (!fx.empty() && !fx[static_cast<size_t>(n)].empty());
            for (int it = 0; it < 2; ++it) {
                dy1 = has_fy ? (2.0f * detail::sample(fy[static_cast<size_t>(n)].data(), hh, wh, yh, xh)) : 0.0f;
                dx1 = has_fx ? (2.0f * detail::sample(fx[static_cast<size_t>(n)].data(), hh, wh, yh, xh)) : 0.0f;
                yh = std::clamp(0.5f * (float(r) - dy1), 0.0f, h_hi);
                xh = std::clamp(0.5f * (float(c) - dx1), 0.0f, w_hi);
            }
            dy1 = has_fy ? (2.0f * detail::sample(fy[static_cast<size_t>(n)].data(), hh, wh, yh, xh)) : 0.0f;
            dx1 = has_fx ? (2.0f * detail::sample(fx[static_cast<size_t>(n)].data(), hh, wh, yh, xh)) : 0.0f;
            mw_out = (!mw.empty() && !mw[static_cast<size_t>(n)].empty())
                ? detail::sample(mw[static_cast<size_t>(n)].data(), hh, wh, yh, xh) : 1.0f;
        });
    return apply_multiframe_row_pwm_plan_in_place(raw, plan, cfa6x6, h, w, noise, execution);
}

inline StageStats demodulate_rolling_shutter_flicker(
    Frames& raw, const Frames& g_halfs, const Frames& fy, const Frames& fx, const Frames& mw,
    int h, int w, const Noise& noise, const Execution& execution,
    const std::vector<std::array<int, 2>>* crop_shifts_yx
) {
    StageStats out;
    const int n_frames = int(raw.size());
    const int hh = h / 2, wh = w / 2;
    if (n_frames < 2 || hh < 48 || wh < 16 || g_halfs.size() < raw.size() || fy.empty() || fx.empty()) return out;
    const auto* shifts_ptr = crop_shifts_yx ? crop_shifts_yx : execution.crop_shifts_yx;
    auto shift_hr_at = [&](int n) noexcept -> int {
        if (shifts_ptr && static_cast<size_t>(n) < shifts_ptr->size()) {
            return (*shifts_ptr)[static_cast<size_t>(n)][0] / 2;
        }
        return 0;
    };
    const int col_step = std::max(1, wh / 128);
    const float min_sig = std::max(0.015f, 6.0f * std::sqrt(noise.read_variance > 0 ? noise.read_variance : 1e-8f));
    const float sat0 = noise.frame_saturation_levels ? noise.frame_saturation_levels[0] : 1.0f;

    struct FlickerObs {
        int r_anc = 0;
        int hr_n = 0;
        float log_rat = 0.0f;
        float var_log = 0.0f;
    };
    std::vector<std::vector<FlickerObs>> obs_by_n(static_cast<size_t>(n_frames));
    for (int n = 1; n < n_frames; ++n) {
        const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[static_cast<size_t>(n)] : 1.0f;
        std::vector<std::vector<FlickerObs>> row_obs(static_cast<size_t>(hh));
        detail::run(hh, execution, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                auto& dst = row_obs[static_cast<size_t>(r)];
                for (int c = 2; c < wh - 2; c += col_step) {
                    const std::size_t hi = std::size_t(r) * wh + c;
                    if (!mw.empty() && mw[n][hi] < 0.7f) continue;
                    const float dy = fy[n][hi], dx = fx[n][hi];
                    if (!std::isfinite(dy) || !std::isfinite(dx) || std::fabs(dy) > 6.0f || std::fabs(dx) > 6.0f) continue;
                    const int hr_n = int(std::lround(float(r) + dy));
                    if (hr_n < 0 || hr_n >= hh) continue;
                    const float g0 = g_halfs[0][hi];
                    if (!std::isfinite(g0) || g0 < min_sig || g0 > 0.78f * sat0) continue;
                    const float gn = detail::sample(g_halfs[n].data(), hh, wh, float(r) + dy, float(c) + dx);
                    if (!std::isfinite(gn) || gn < min_sig || gn > 0.78f * sat_n) continue;
                    const float lr = std::log(gn / g0);
                    const float vl = float(noise.frame_variance(static_cast<size_t>(n), gn) / (double(gn) * double(gn)) +
                                           noise.variance(g0) / (double(g0) * double(g0)));
                    dst.push_back(FlickerObs{r, hr_n, lr, vl});
                }
            }
        });
        size_t tot = 0;
        for (const auto& ro : row_obs) tot += ro.size();
        obs_by_n[static_cast<size_t>(n)].reserve(tot);
        for (auto& ro : row_obs) {
            obs_by_n[static_cast<size_t>(n)].insert(obs_by_n[static_cast<size_t>(n)].end(), ro.begin(), ro.end());
        }
    }

    std::vector<std::vector<float>> log_gain(static_cast<size_t>(n_frames), std::vector<float>(static_cast<size_t>(hh), 0.0f));
    std::vector<std::vector<double>> row_sig_all(static_cast<size_t>(n_frames), std::vector<double>(static_cast<size_t>(hh), 1.0));
    std::vector<std::vector<uint8_t>> row_ok_all(static_cast<size_t>(n_frames), std::vector<uint8_t>(static_cast<size_t>(hh), 0u));

    auto smooth_and_center = [&](std::vector<float>& prof, const std::vector<uint8_t>& rok) -> bool {
        std::vector<float> vals;
        vals.reserve(static_cast<size_t>(hh));
        for (int r = 0; r < hh; ++r) if (rok[static_cast<size_t>(r)]) vals.push_back(prof[static_cast<size_t>(r)]);
        if (static_cast<int>(vals.size()) < hh / 3) {
            std::fill(prof.begin(), prof.end(), 0.0f);
            return false;
        }
        const float med = detail::median(vals);
        for (int r = 0; r < hh; ++r) {
            if (rok[static_cast<size_t>(r)]) prof[static_cast<size_t>(r)] -= med;
            else prof[static_cast<size_t>(r)] = (r > 0 ? prof[static_cast<size_t>(r - 1)] : 0.0f);
        }
        for (int r = hh - 2; r >= 0; --r) {
            if (!rok[static_cast<size_t>(r)] && rok[static_cast<size_t>(r + 1)]) {
                prof[static_cast<size_t>(r)] = prof[static_cast<size_t>(r + 1)];
            }
        }
        std::vector<float> sm(static_cast<size_t>(hh), 0.0f);
        for (int r = 0; r < hh; ++r) {
            double s = 0.0; int k = 0;
            for (int d = -4; d <= 4; ++d) {
                const int rr = std::clamp(r + d, 0, hh - 1);
                s += prof[static_cast<size_t>(rr)];
                ++k;
            }
            sm[static_cast<size_t>(r)] = float(s / double(k));
        }
        prof.swap(sm);
        return true;
    };

    int min_shr = 0, max_shr = hh - 1;
    for (int n = 0; n < n_frames; ++n) {
        const int sh = shift_hr_at(n);
        min_shr = std::min(min_shr, sh);
        max_shr = std::max(max_shr, (hh - 1) + sh);
    }

    for (int iter = 0; iter < 2; ++iter) {
        std::vector<std::vector<float>> next_lg(static_cast<size_t>(n_frames), std::vector<float>(static_cast<size_t>(hh), 0.0f));
        for (int n = 1; n < n_frames; ++n) {
            std::vector<std::vector<float>> bins(static_cast<size_t>(hh));
            std::vector<double> var_sum(static_cast<size_t>(hh), 0.0);
            for (const auto& ob : obs_by_n[static_cast<size_t>(n)]) {
                bins[static_cast<size_t>(ob.hr_n)].push_back(ob.log_rat + log_gain[0][static_cast<size_t>(ob.r_anc)]);
                var_sum[static_cast<size_t>(ob.hr_n)] += ob.var_log;
            }
            auto& rok = row_ok_all[static_cast<size_t>(n)];
            auto& rsig = row_sig_all[static_cast<size_t>(n)];
            std::fill(rok.begin(), rok.end(), 0u);
            for (int r = 0; r < hh; ++r) {
                auto& b = bins[static_cast<size_t>(r)];
                if (b.size() >= 12u) {
                    next_lg[static_cast<size_t>(n)][static_cast<size_t>(r)] = detail::median(b);
                    rsig[static_cast<size_t>(r)] = std::sqrt(var_sum[static_cast<size_t>(r)] / double(b.size())) /
                                                   std::sqrt(double(b.size())) * 1.2533;
                    rok[static_cast<size_t>(r)] = 1u;
                }
            }
            (void)smooth_and_center(next_lg[static_cast<size_t>(n)], rok);
        }
        {
            std::vector<std::vector<float>> bins0(static_cast<size_t>(hh));
            std::vector<double> var_sum0(static_cast<size_t>(hh), 0.0);
            for (int n = 1; n < n_frames; ++n) {
                for (const auto& ob : obs_by_n[static_cast<size_t>(n)]) {
                    bins0[static_cast<size_t>(ob.r_anc)].push_back(
                        next_lg[static_cast<size_t>(n)][static_cast<size_t>(ob.hr_n)] - ob.log_rat);
                    var_sum0[static_cast<size_t>(ob.r_anc)] += ob.var_log;
                }
            }
            auto& rok0 = row_ok_all[0];
            auto& rsig0 = row_sig_all[0];
            std::fill(rok0.begin(), rok0.end(), 0u);
            for (int r = 0; r < hh; ++r) {
                auto& b = bins0[static_cast<size_t>(r)];
                if (b.size() >= 12u) {
                    next_lg[0][static_cast<size_t>(r)] = detail::median(b);
                    rsig0[static_cast<size_t>(r)] = std::sqrt(var_sum0[static_cast<size_t>(r)] / double(b.size())) /
                                                    std::sqrt(double(b.size())) * 1.2533;
                    rok0[static_cast<size_t>(r)] = 1u;
                }
            }
            (void)smooth_and_center(next_lg[0], rok0);
        }
        // Zero-mean cross-frame gauge binned by physical sensor readout half-row
        for (int shr = min_shr; shr <= max_shr; ++shr) {
            double s = 0.0;
            int cnt = 0;
            for (int n = 0; n < n_frames; ++n) {
                const int br = shr - shift_hr_at(n);
                if (br >= 0 && br < hh && row_ok_all[static_cast<size_t>(n)][static_cast<size_t>(br)]) {
                    s += next_lg[static_cast<size_t>(n)][static_cast<size_t>(br)];
                    ++cnt;
                }
            }
            const float mean_lg = (cnt >= 2) ? float(s / double(cnt)) : 0.0f;
            for (int n = 0; n < n_frames; ++n) {
                const int br = shr - shift_hr_at(n);
                if (br >= 0 && br < hh) {
                    if (cnt >= 2) next_lg[static_cast<size_t>(n)][static_cast<size_t>(br)] -= mean_lg;
                    else next_lg[static_cast<size_t>(n)][static_cast<size_t>(br)] = 0.0f;
                }
            }
        }
        log_gain.swap(next_lg);
    }

    std::vector<uint8_t> frame_pass(static_cast<size_t>(n_frames), 0u);
    int pass_cnt = 0;
    const double gauge_scale = std::sqrt(double(n_frames - 1) / double(n_frames));
    for (int n = 0; n < n_frames; ++n) {
        int sign_flips = 0, prev_sgn = 0, eval_cnt = 0;
        double dev_sq = 0.0, noise_sq = 0.0;
        for (int r = 0; r < hh; ++r) {
            if (!row_ok_all[static_cast<size_t>(n)][static_cast<size_t>(r)]) continue;
            const double dev = double(log_gain[static_cast<size_t>(n)][static_cast<size_t>(r)]);
            const double nse = std::max(1e-4, row_sig_all[static_cast<size_t>(n)][static_cast<size_t>(r)] * gauge_scale);
            dev_sq += dev * dev;
            noise_sq += nse * nse;
            ++eval_cnt;
            const int sgn = (dev > 1.5 * nse) ? 1 : ((dev < -1.5 * nse) ? -1 : 0);
            if (sgn != 0 && prev_sgn != 0 && sgn != prev_sgn) ++sign_flips;
            if (sgn != 0) prev_sgn = sgn;
        }
        if (eval_cnt < 16) continue;
        const double rms_dev = std::sqrt(dev_sq / double(eval_cnt));
        const double rms_nse = std::sqrt(noise_sq / double(eval_cnt));
        if (sign_flips >= 5 && rms_dev >= 2.5 * rms_nse) {
            frame_pass[static_cast<size_t>(n)] = 1u;
            ++pass_cnt;
        }
    }
    if (pass_cnt < 2) return out;

    for (int n = 0; n < n_frames; ++n) {
        if (!frame_pass[static_cast<size_t>(n)]) continue;
        const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[static_cast<size_t>(n)] : 1.0f;
        const float sat_preserve = 0.999f * sat_n;
        double frame_rms = 0.0;
        std::vector<std::size_t> row_chg(static_cast<size_t>(hh), 0u);
        std::vector<double> row_upd_sq(static_cast<size_t>(hh), 0.0);
        detail::run(hh, execution, [&](int r0, int r1) {
            for (int hr = r0; hr < r1; ++hr) {
                const float g_corr = std::clamp(std::exp(-log_gain[static_cast<size_t>(n)][static_cast<size_t>(hr)]), 0.80f, 1.25f);
                if (std::fabs(g_corr - 1.0f) < 1e-5f) continue;
                double local_sq = 0.0;
                std::size_t local_chg = 0;
                for (int sub = 0; sub < 2; ++sub) {
                    const int r = 2 * hr + sub;
                    if (r >= h) continue;
                    float* rp = raw[n].data() + std::size_t(r) * w;
                    for (int c = 0; c < w; ++c) {
                        const float v = rp[c];
                        if (!(v < sat_preserve)) continue;
                        const float v_new = v * g_corr;
                        rp[c] = v_new;
                        local_sq += double(v_new - v) * double(v_new - v);
                        ++local_chg;
                    }
                }
                row_upd_sq[static_cast<size_t>(hr)] = local_sq;
                row_chg[static_cast<size_t>(hr)] = local_chg;
            }
        });
        for (int hr = 0; hr < hh; ++hr) {
            frame_rms += row_upd_sq[static_cast<size_t>(hr)];
            out.changed += row_chg[static_cast<size_t>(hr)];
        }
        out.samples += std::size_t(h) * w;
        out.rms_update = std::max(out.rms_update, std::sqrt(frame_rms / std::max<std::size_t>(1, std::size_t(h) * w)));
    }
    return out;
}

inline StageStats silicon_flatfield_dust_prnu_cleanup(Frames& raw, int h, int w,
                                                     const uint8_t* cfa, const Frames& fy,
                                                     const Frames& fx, const Frames& mw,
                                                     const Noise& noise, const Execution& execution,
                                                     const std::vector<std::array<int, 2>>* crop_shifts_yx) {
    detail::validate(raw, h, w, cfa, fy, fx, mw);
    if (!cfa) throw std::invalid_argument("CFA required");
    StageStats out;
    const int n_frames = int(raw.size());
    if (n_frames < 10 || fy.empty() || fx.empty() || h < 16 || w < 16) return out;
    const auto* shifts_ptr = crop_shifts_yx ? crop_shifts_yx : execution.crop_shifts_yx;
    auto shift_yx_at = [&](int n) noexcept -> std::array<int, 2> {
        if (shifts_ptr && static_cast<size_t>(n) < shifts_ptr->size()) {
            return (*shifts_ptr)[static_cast<size_t>(n)];
        }
        return {0, 0};
    };
    float dither = 0.0f;
    for (int n = 1; n < n_frames; ++n) {
        const auto sh_n = shift_yx_at(n);
        const bool shifted_n = (sh_n[0] != 0 || sh_n[1] != 0);
        const float sh_y = static_cast<float>(sh_n[0]), sh_x = static_cast<float>(sh_n[1]);
        const std::size_t step = std::max<std::size_t>(1, fy[n].size() / 4096);
        const int hh_d = h / 2, wh_d = w / 2;
        auto box4_same_ff = [&](int r_even, int c_even) noexcept -> float {
            float s = 0.0f;
            for (int dr = -2; dr <= 4; dr += 2) {
                const std::size_t ro = static_cast<std::size_t>(r_even + dr) * static_cast<std::size_t>(w);
                for (int dc = -2; dc <= 4; dc += 2) s += raw[0][ro + static_cast<std::size_t>(c_even + dc)];
            }
            return 0.0625f * s;
        };
        for (std::size_t i = 0; i < fy[n].size(); i += step) {
            if (!mw.empty() && mw[n][i] < 0.35f) continue;
            if (shifted_n && wh_d >= 12 && hh_d >= 12) {
                const int rh = static_cast<int>(i / static_cast<std::size_t>(wh_d));
                const int ch_x = static_cast<int>(i % static_cast<std::size_t>(wh_d));
                if (rh < 4 || rh >= hh_d - 5 || ch_x < 4 || ch_x >= wh_d - 5) continue;
                const int r0 = 2 * rh, c0 = 2 * ch_x;
                const float v0 = box4_same_ff(r0, c0);
                const float gy = box4_same_ff(r0 + 4, c0) - box4_same_ff(r0 - 4, c0);
                const float gx = box4_same_ff(r0, c0 + 4) - box4_same_ff(r0, c0 - 4);
                if (!(gx * gx + gy * gy > 2.5f * noise.variance(std::max(0.0f, v0)))) continue;
            }
            dither = std::max(dither, std::hypot(2.0f * fy[n][i] + sh_y, 2.0f * fx[n][i] + sh_x));
        }
    }
    if (dither < 12.0f) return out;

    const int hh = h / 2, wh = w / 2;
    const std::size_t hp = std::size_t(hh) * wh;
    std::array<std::vector<float>, 3> ref_sum, ref_wt;
    for (int c = 0; c < 3; ++c) {
        ref_sum[c].assign(hp, 0.0f);
        ref_wt[c].assign(hp, 0.0f);
    }
    std::vector<float> ref_grad(hp, 0.0f);
    const float rv = std::max(1e-9f, noise.read_variance);
    const float min_sig = std::max(0.015f, 6.0f * std::sqrt(rv));

    auto build_ref_and_grad = [&](const std::vector<float>& dust_prior_half) {
        for (int c = 0; c < 3; ++c) {
            std::fill(ref_sum[c].begin(), ref_sum[c].end(), 0.0f);
            std::fill(ref_wt[c].begin(), ref_wt[c].end(), 0.0f);
        }
        detail::run(hh, execution, [&](int r0, int r1) {
            for (int yr = r0; yr < r1; ++yr) {
                for (int xc = 0; xc < wh; ++xc) {
                    const std::size_t hi = std::size_t(yr) * wh + xc;
                    double cs[3] = {0.0, 0.0, 0.0}, cw[3] = {0.0, 0.0, 0.0};
                    for (int n = 0; n < n_frames; ++n) {
                        const float wm = mw.empty() ? 1.0f : mw[n][hi];
                        if (wm < 0.35f) continue;
                        const int br = int(std::lround(yr + fy[n][hi]));
                        const int bc = int(std::lround(xc + fx[n][hi]));
                        if (br < 0 || br >= hh || bc < 0 || bc >= wh) continue;
                        const auto sh_n = shift_yx_at(n);
                        const int sr_h = br + sh_n[0] / 2;
                        const int sc_h = bc + sh_n[1] / 2;
                        const float g_prior = (!dust_prior_half.empty() && sr_h >= 0 && sr_h < hh && sc_h >= 0 && sc_h < wh)
                            ? std::max(0.55f, dust_prior_half[std::size_t(sr_h) * wh + sc_h])
                            : 1.0f;
                        for (int dy = 0; dy < 2; ++dy) {
                            const int rr = 2 * br + dy;
                            for (int dx = 0; dx < 2; ++dx) {
                                const int cc = 2 * bc + dx;
                                const uint8_t ch = cfa[(rr % 6) * 6 + (cc % 6)];
                                const float v = raw[n][std::size_t(rr) * w + cc];
                                if (!std::isfinite(v) || v <= 0.002f || v >= 0.90f) continue;
                                cs[ch] += double(wm) * double(v / g_prior);
                                cw[ch] += wm;
                            }
                        }
                    }
                    for (int c = 0; c < 3; ++c) {
                        if (cw[c] > 1e-4) {
                            ref_sum[c][hi] = float(cs[c] / cw[c]);
                            ref_wt[c][hi] = 1.0f;
                        }
                    }
                }
            }
        });
        for (int c = 0; c < 3; ++c) {
            std::vector<float> filled = ref_sum[c];
            detail::run(hh, execution, [&](int r0, int r1) {
                for (int yr = r0; yr < r1; ++yr) {
                    for (int xc = 0; xc < wh; ++xc) {
                        const std::size_t hi = std::size_t(yr) * wh + xc;
                        if (ref_wt[c][hi] > 0.5f) continue;
                        double s = 0.0, sw = 0.0;
                        for (int dy = -1; dy <= 1; ++dy) {
                            const int yy = std::max(0, std::min(hh - 1, yr + dy));
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int xx = std::max(0, std::min(wh - 1, xc + dx));
                                const std::size_t qi = std::size_t(yy) * wh + xx;
                                if (ref_wt[c][qi] > 0.5f) { s += ref_sum[c][qi]; sw += 1.0; }
                            }
                        }
                        if (sw > 0.0) filled[hi] = float(s / sw);
                    }
                }
            });
            ref_sum[c].swap(filled);
        }
        detail::run(hh, execution, [&](int r0, int r1) {
            for (int yr = r0; yr < r1; ++yr) {
                const int ym = std::max(0, yr - 1), yp = std::min(hh - 1, yr + 1);
                for (int xc = 0; xc < wh; ++xc) {
                    const int xm = std::max(0, xc - 1), xp = std::min(wh - 1, xc + 1);
                    const float gx = 0.5f * (ref_sum[1][std::size_t(yr) * wh + xp] - ref_sum[1][std::size_t(yr) * wh + xm]);
                    const float gy = 0.5f * (ref_sum[1][std::size_t(yp) * wh + xc] - ref_sum[1][std::size_t(ym) * wh + xc]);
                    ref_grad[std::size_t(yr) * wh + xc] = std::hypot(gx, gy);
                }
            }
        });
    };

    auto solve_dust_half = [&](const std::vector<float>& h_dev, const std::vector<float>& h_var,
                               const std::vector<float>& h_agr, std::vector<float>& out_dust_half) {
        std::vector<float> dust_box(hp, 0.0f);
        out_dust_half.assign(hp, 1.0f);
        detail::run(hh, execution, [&](int r0, int r1) {
            for (int yr = r0; yr < r1; ++yr) {
                for (int xc = 0; xc < wh; ++xc) {
                    double ds = 0.0, vs = 0.0, as = 0.0;
                    int cnt = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int yy = std::max(0, std::min(hh - 1, yr + dy));
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int xx = std::max(0, std::min(wh - 1, xc + dx));
                            const std::size_t qi = std::size_t(yy) * wh + xx;
                            ds += h_dev[qi]; vs += h_var[qi]; as += h_agr[qi]; ++cnt;
                        }
                    }
                    const float mean_dev = float(ds / cnt);
                    const float sig_dev = std::sqrt(std::max(1e-10f, float(vs) / float(cnt * cnt)));
                    const float mean_agr = float(as / cnt);
                    const std::size_t hi = std::size_t(yr) * wh + xc;
                    if (mean_dev < -std::max(0.012f, 4.5f * sig_dev) && mean_agr >= 0.65f) {
                        dust_box[hi] = std::max(-0.40f, mean_dev);
                    }
                }
            }
        });
        detail::run(hh, execution, [&](int r0, int r1) {
            static constexpr float kw[3] = {0.25f, 0.50f, 0.25f};
            for (int yr = r0; yr < r1; ++yr) {
                for (int xc = 0; xc < wh; ++xc) {
                    const std::size_t hi = std::size_t(yr) * wh + xc;
                    if (dust_box[hi] >= 0.0f) continue;
                    double s = 0.0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int yy = std::max(0, std::min(hh - 1, yr + dy));
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int xx = std::max(0, std::min(wh - 1, xc + dx));
                            s += double(kw[dy + 1] * kw[dx + 1]) * dust_box[std::size_t(yy) * wh + xx];
                        }
                    }
                    out_dust_half[hi] = std::max(0.60f, std::min(1.02f, 1.0f + float(s)));
                }
            }
        });
    };

    // Pass 1 (half-grid): 3 Gauss-Seidel iterations to debias ref_sum along the sweep path
    std::vector<float> dust_prior_half(hp, 1.0f);
    std::vector<float> ch_dev(hp, 0.0f), ch_var(hp, 1.0f), ch_agr(hp, 0.0f);
    for (int gs = 0; gs < 3; ++gs) {
        build_ref_and_grad(gs == 0 ? std::vector<float>{} : dust_prior_half);
        std::fill(ch_dev.begin(), ch_dev.end(), 0.0f);
        std::fill(ch_var.begin(), ch_var.end(), 1.0f);
        std::fill(ch_agr.begin(), ch_agr.end(), 0.0f);
        detail::run(hh, execution, [&](int yr0, int yr1) {
            std::vector<float> q_list;
            q_list.reserve(std::size_t(n_frames) * 4u);
            for (int yr = yr0; yr < yr1; ++yr) {
                for (int xc = 0; xc < wh; ++xc) {
                    double w_sum = 0.0, q_sum = 0.0;
                    double w_min_y = 1e9, w_max_y = -1e9, w_min_x = 1e9, w_max_x = -1e9;
                    q_list.clear();
                    for (int n = 0; n < n_frames; ++n) {
                        const auto sh_n = shift_yx_at(n);
                        const int br = yr - sh_n[0] / 2;
                        const int bc = xc - sh_n[1] / 2;
                        if (br < 0 || br >= hh || bc < 0 || bc >= wh) continue;
                        float wy = static_cast<float>(br), wx = static_cast<float>(bc);
                        for (int it = 0; it < 2; ++it) {
                            const float dy = detail::sample(fy[n].data(), hh, wh, wy, wx);
                            const float dx = detail::sample(fx[n].data(), hh, wh, wy, wx);
                            wy = static_cast<float>(br) - dy;
                            wx = static_cast<float>(bc) - dx;
                        }
                        if (!detail::inside(wy, wx, hh, wh)) continue;
                        const float wm = mw.empty() ? 1.0f : detail::sample(mw[n].data(), hh, wh, wy, wx);
                        if (wm < 0.60f) continue;
                        const float rg = detail::sample(ref_grad.data(), hh, wh, wy, wx);
                        if (rg > 0.025f) continue;
                        w_min_y = std::min(w_min_y, double(wy)); w_max_y = std::max(w_max_y, double(wy));
                        w_min_x = std::min(w_min_x, double(wx)); w_max_x = std::max(w_max_x, double(wx));
                        for (int dy = 0; dy < 2; ++dy) {
                            const int rr = 2 * br + dy;
                            const int rmod = rr % 6;
                            for (int dx = 0; dx < 2; ++dx) {
                                const int cc = 2 * bc + dx;
                                const uint8_t ch = cfa[rmod * 6 + (cc % 6)];
                                const float yv = raw[n][std::size_t(rr) * w + cc];
                                if (!std::isfinite(yv) || yv < min_sig || yv >= 0.88f) continue;
                                const float rv_scene = detail::sample(ref_sum[ch].data(), hh, wh, wy, wx);
                                if (rv_scene < min_sig || rv_scene >= 0.88f) continue;
                                const float var_y = std::max(1e-9f, rv + noise.shot * rv_scene);
                                const double wk = double(rv_scene) * double(rv_scene) / double(var_y);
                                const float qk = yv / rv_scene;
                                if (qk >= 0.55f && qk <= 1.20f) {
                                    q_sum += wk * double(qk);
                                    w_sum += wk;
                                    q_list.push_back(qk);
                                }
                            }
                        }
                    }
                    const double span_1x = 2.0 * std::hypot(w_max_y - w_min_y, w_max_x - w_min_x);
                    if (q_list.size() >= 12 && span_1x >= 6.0 && w_sum > 1e-6) {
                        const std::size_t hi = std::size_t(yr) * wh + xc;
                        const float q_mean = float(q_sum / w_sum);
                        int dark_cnt = 0;
                        for (float qv : q_list) if (qv < 0.985f) ++dark_cnt;
                        ch_dev[hi] = q_mean - 1.0f;
                        ch_var[hi] = float(1.0 / w_sum);
                        ch_agr[hi] = float(dark_cnt) / float(q_list.size());
                    }
                }
            }
        });
        solve_dust_half(ch_dev, ch_var, ch_agr, dust_prior_half);
    }
    build_ref_and_grad(dust_prior_half);
    std::vector<float>().swap(dust_prior_half);
    std::vector<float>().swap(ch_dev);
    std::vector<float>().swap(ch_var);
    std::vector<float>().swap(ch_agr);
    for (int c = 0; c < 3; ++c) std::vector<float>().swap(ref_wt[c]);

    const std::size_t np = std::size_t(h) * w;
    std::vector<float> ratio_est(np, 1.0f), ratio_vmeas(np, 1.0f), ratio_agree(np, 0.0f);
    detail::run(h, execution, [&](int r0, int r1) {
        std::vector<float> q_list;
        q_list.reserve(std::size_t(n_frames));
        for (int sr = r0; sr < r1; ++sr) {
            const int rmod = sr % 6;
            for (int sc = 0; sc < w; ++sc) {
                const uint8_t ch = cfa[rmod * 6 + (sc % 6)];
                double w_sum = 0.0, q_sum = 0.0;
                double w_min_y = 1e9, w_max_y = -1e9, w_min_x = 1e9, w_max_x = -1e9;
                q_list.clear();
                for (int n = 0; n < n_frames; ++n) {
                    const auto sh_n = shift_yx_at(n);
                    const int rn = sr - sh_n[0];
                    const int cn = sc - sh_n[1];
                    if (rn < 0 || rn >= h || cn < 0 || cn >= w) continue;
                    const float yv = raw[n][std::size_t(rn) * w + cn];
                    if (!std::isfinite(yv) || yv < min_sig || yv >= 0.88f) continue;
                    const float rn_h = 0.5f * (float(rn) - 0.5f);
                    const float cn_h = 0.5f * (float(cn) - 0.5f);
                    float wy = rn_h, wx = cn_h;
                    for (int it = 0; it < 2; ++it) {
                        const float dy = detail::sample(fy[n].data(), hh, wh, wy, wx);
                        const float dx = detail::sample(fx[n].data(), hh, wh, wy, wx);
                        wy = rn_h - dy;
                        wx = cn_h - dx;
                    }
                    if (!detail::inside(wy, wx, hh, wh)) continue;
                    const float wm = mw.empty() ? 1.0f : detail::sample(mw[n].data(), hh, wh, wy, wx);
                    if (wm < 0.60f) continue;
                    const float rg = detail::sample(ref_grad.data(), hh, wh, wy, wx);
                    if (rg > 0.025f) continue;
                    const float rv_scene = detail::sample(ref_sum[ch].data(), hh, wh, wy, wx);
                    if (rv_scene < min_sig || rv_scene >= 0.88f) continue;
                    w_min_y = std::min(w_min_y, double(wy)); w_max_y = std::max(w_max_y, double(wy));
                    w_min_x = std::min(w_min_x, double(wx)); w_max_x = std::max(w_max_x, double(wx));
                    const float var_y = std::max(1e-9f, rv + noise.shot * rv_scene);
                    const double wk = double(rv_scene) * double(rv_scene) / double(var_y);
                    const float qk = yv / rv_scene;
                    if (qk >= 0.55f && qk <= 1.20f) {
                        q_sum += wk * double(qk);
                        w_sum += wk;
                        q_list.push_back(qk);
                    }
                }
                const double span_1x = 2.0 * std::hypot(w_max_y - w_min_y, w_max_x - w_min_x);
                if (q_list.size() >= 6 && span_1x >= 6.0 && w_sum > 1e-6) {
                    const std::size_t idx = std::size_t(sr) * w + sc;
                    const float q_mean = float(q_sum / w_sum);
                    int dark_cnt = 0;
                    for (float qv : q_list) if (qv < 0.985f) ++dark_cnt;
                    ratio_est[idx] = q_mean;
                    ratio_vmeas[idx] = float(1.0 / w_sum);
                    ratio_agree[idx] = float(dark_cnt) / float(q_list.size());
                }
            }
        }
    });
    for (int c = 0; c < 3; ++c) std::vector<float>().swap(ref_sum[c]);
    std::vector<float>().swap(ref_grad);

    // Separate spatially smooth sensor dust attenuation on half grid from high-frequency PRNU
    std::vector<float> h_dev(hp, 0.0f), h_var(hp, 0.0f), h_agr(hp, 0.0f);
    detail::run(hh, execution, [&](int r0, int r1) {
        for (int yr = r0; yr < r1; ++yr) {
            for (int xc = 0; xc < wh; ++xc) {
                double ds = 0.0, vs = 0.0, as = 0.0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const std::size_t idx = std::size_t(2 * yr + dy) * w + (2 * xc + dx);
                        ds += double(ratio_est[idx] - 1.0f);
                        vs += double(ratio_vmeas[idx]);
                        as += double(ratio_agree[idx]);
                    }
                }
                const std::size_t hi = std::size_t(yr) * wh + xc;
                h_dev[hi] = float(0.25 * ds);
                h_var[hi] = float(0.0625 * vs);
                h_agr[hi] = float(0.25 * as);
            }
        }
    });
    std::vector<float>().swap(ratio_agree);
    std::vector<float> dust_gain_half;
    solve_dust_half(h_dev, h_var, h_agr, dust_gain_half);
    std::vector<float>().swap(h_dev);
    std::vector<float>().swap(h_var);
    std::vector<float>().swap(h_agr);

    std::vector<float> flat_gain(np, 1.0f);
    detail::run(h, execution, [&](int r0, int r1) {
        for (int sr = r0; sr < r1; ++sr) {
            const int rmod = sr % 6;
            const float sr_h = 0.5f * (float(sr) - 0.5f);
            for (int sc = 0; sc < w; ++sc) {
                const uint8_t ch = cfa[rmod * 6 + (sc % 6)];
                const std::size_t idx = std::size_t(sr) * w + sc;
                const float gd = detail::sample(dust_gain_half.data(), hh, wh, sr_h, 0.5f * (float(sc) - 0.5f));
                float gp = 1.0f;
                if (n_frames >= 20 && ratio_vmeas[idx] < 0.005f * 0.005f) {
                    const float d_res = ratio_est[idx] / std::max(0.5f, gd) - 1.0f;
                    double loc_sq = 0.0, loc_vm = 0.0; int lcnt = 0;
                    for (int dy = -4; dy <= 4; dy += 2) {
                        const int yy = std::max(0, std::min(h - 1, sr + dy));
                        const uint8_t* ycfa = cfa + (yy % 6) * 6;
                        for (int dx = -4; dx <= 4; dx += 2) {
                            const int xx = std::max(0, std::min(w - 1, sc + dx));
                            if (ycfa[xx % 6] != ch) continue;
                            const std::size_t qi = std::size_t(yy) * w + xx;
                            if (ratio_vmeas[qi] >= 0.5f) continue;
                            const float gd_q = detail::sample(dust_gain_half.data(), hh, wh,
                                                              0.5f * (float(yy) - 0.5f), 0.5f * (float(xx) - 0.5f));
                            const float dq = ratio_est[qi] / std::max(0.5f, gd_q) - 1.0f;
                            loc_sq += double(dq) * dq;
                            loc_vm += double(ratio_vmeas[qi]);
                            ++lcnt;
                        }
                    }
                    if (lcnt >= 4) {
                        const double v_emp = std::max(0.0, (loc_sq - loc_vm) / double(lcnt));
                        const double shrink = v_emp / (v_emp + double(ratio_vmeas[idx]) + 1e-12);
                        gp = std::max(0.970f, std::min(1.030f, 1.0f + float(shrink * d_res)));
                    }
                }
                const float gtot = std::max(0.60f, std::min(1.03f, gd * gp));
                if (std::fabs(gtot - 1.0f) > 3e-4f) flat_gain[idx] = gtot;
            }
        }
    });
    std::vector<float>().swap(ratio_est);
    std::vector<float>().swap(ratio_vmeas);
    std::vector<float>().swap(dust_gain_half);

    std::vector<StageStats> row_stats(h);
    detail::run(h, execution, [&](int r0, int r1) {
        for (int rn = r0; rn < r1; ++rn) {
            double r_before = 0.0, r_after = 0.0, r_rms = 0.0;
            std::size_t r_samp = 0, r_chg = 0;
            for (int n = 0; n < n_frames; ++n) {
                const auto sh_n = shift_yx_at(n);
                const int sr = rn + sh_n[0];
                if (sr < 0 || sr >= h) continue;
                float* raw_row = raw[n].data() + std::size_t(rn) * w;
                const float* fg_row = flat_gain.data() + std::size_t(sr) * w;
                for (int cn = 0; cn < w; ++cn) {
                    const int sc = cn + sh_n[1];
                    if (sc < 0 || sc >= w) continue;
                    const float gf = fg_row[sc];
                    if (std::fabs(gf - 1.0f) <= 3e-4f) continue;
                    const float v = raw_row[cn];
                    if (!std::isfinite(v) || v <= 0.002f || v >= 0.96f) continue;
                    const float vn = v / gf;
                    raw_row[cn] = vn;
                    r_before += double(v) * v;
                    r_after += double(vn) * vn;
                    r_rms += double(vn - v) * double(vn - v);
                    ++r_samp;
                    ++r_chg;
                }
            }
            row_stats[rn].before = r_before;
            row_stats[rn].after = r_after;
            row_stats[rn].rms_update = r_rms;
            row_stats[rn].samples = r_samp;
            row_stats[rn].changed = r_chg;
        }
    });
    for (const auto& s : row_stats) detail::add_stats(out, s);
    out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, np * n_frames));
    return out;
}

inline StageStats isoplanatic_lucky_weights(const Frames& g_halfs, int hh, int wh,
                                            const Frames& fy, const Frames& fx,
                                            const Noise& noise, Frames& mw_half,
                                            float keep_fraction, const Execution& execution) {
    StageStats out;
    const int n_frames = int(g_halfs.size());
    if (n_frames < 10 || hh < 64 || wh < 64 || int(fy.size()) != n_frames ||
        int(fx.size()) != n_frames || int(mw_half.size()) != n_frames)
        return out;
    const float kfrac = std::max(0.10f, std::min(1.0f, keep_fraction));
    constexpr int TILE = 64, STRIDE = 32;
    const int ny = std::max(1, (hh - 1) / STRIDE + 1);
    const int nx = std::max(1, (wh - 1) / STRIDE + 1);
    const int n_tiles = ny * nx;
    const int k_keep = std::max(4, std::min(n_frames, int(std::lround(double(kfrac) * n_frames))));
    std::vector<float> tile_mult(std::size_t(n_frames) * std::size_t(n_tiles), 1.0f);

    detail::run(n_tiles, execution, [&](int t0, int t1) {
        std::vector<float> acu(n_frames, 0.0f);
        std::vector<int> rank_idx;
        rank_idx.reserve(n_frames);
        for (int ti = t0; ti < t1; ++ti) {
            const int ty = ti / nx, tx = ti % nx;
            const int y0 = std::max(1, std::min(hh - TILE - 1, ty * STRIDE - STRIDE / 2));
            const int x0 = std::max(1, std::min(wh - TILE - 1, tx * STRIDE - STRIDE / 2));
            const int y1 = std::min(hh - 1, y0 + TILE), x1 = std::min(wh - 1, x0 + TILE);
            rank_idx.clear();
            for (int n = 0; n < n_frames; ++n) {
                double msum = 0.0, gsum = 0.0, nsum = 0.0;
                int mcnt = 0, gcnt = 0;
                for (int y = y0; y < y1; y += 2) {
                    for (int x = x0; x < x1; x += 2) {
                        const std::size_t hi = std::size_t(y) * wh + x;
                        const float mval = mw_half[n][hi];
                        msum += mval; ++mcnt;
                        if (mval < 0.50f) continue;
                        const float sy = float(y) + fy[n][hi];
                        const float sx = float(x) + fx[n][hi];
                        const float ym = detail::sample(g_halfs[n].data(), hh, wh, sy - 1.0f, sx);
                        const float yp = detail::sample(g_halfs[n].data(), hh, wh, sy + 1.0f, sx);
                        const float xm = detail::sample(g_halfs[n].data(), hh, wh, sy, sx - 1.0f);
                        const float xp = detail::sample(g_halfs[n].data(), hh, wh, sy, sx + 1.0f);
                        const float gc = g_halfs[0][hi];
                        const float fy_f = sy - std::floor(sy);
                        const float fx_f = sx - std::floor(sx);
                        const float ay = 1.0f - 2.0f * fy_f * (1.0f - fy_f);
                        const float ax = 1.0f - 2.0f * fx_f * (1.0f - fx_f);
                        const float mtf_comp = 1.0f / std::max(0.25f, ay * ax);
                        gsum += 0.25 * (double(yp - ym) * (yp - ym) + double(xp - xm) * (xp - xm)) * double(mtf_comp);
                        nsum += 0.5 * double(noise.frame_variance(n, std::max(0.0f, gc)));
                        ++gcnt;
                    }
                }
                if (gcnt >= 64 && mcnt > 0 && (msum / mcnt) >= 0.55) {
                    acu[n] = float(std::max(0.0, (gsum - nsum) / gcnt));
                    rank_idx.push_back(n);
                }
            }
            if ((int)rank_idx.size() <= 6) continue;
            std::stable_sort(rank_idx.begin(), rank_idx.end(), [&](int a, int b) { return acu[a] > acu[b]; });
            const float top_e = acu[rank_idx.front()];
            const float bot_e = acu[rank_idx.back()];
            if (top_e <= 1e-10f || top_e < 1.06f * bot_e) continue;
            const int eff_keep = std::max(4, std::min(int(rank_idx.size()), k_keep));
            for (size_t ri = 0; ri < rank_idx.size(); ++ri) {
                const int fn = rank_idx[ri];
                float m = 1.0f;
                if (int(ri) < eff_keep) {
                    const float t = (eff_keep > 1) ? (1.0f - float(ri) / float(eff_keep - 1)) : 1.0f;
                    m = 0.82f + 0.18f * t;
                } else {
                    const float ratio = std::max(0.0f, std::min(1.0f, acu[fn] / std::max(1e-10f, top_e)));
                    m = std::max(0.15f, std::min(0.82f, 0.82f * ratio * ratio));
                }
                tile_mult[std::size_t(fn) * n_tiles + ti] = m;
            }
        }
    });

    std::atomic<std::size_t> chg{0};
    detail::run(hh, execution, [&](int r0, int r1) {
        std::size_t local_chg = 0;
        for (int y = r0; y < r1; ++y) {
            const float fty = std::max(0.0f, std::min(float(ny - 1), (float(y) - 16.0f) / float(STRIDE)));
            const int ty0 = int(std::floor(fty)), ty1 = std::min(ny - 1, ty0 + 1);
            const float wy = fty - ty0;
            for (int x = 0; x < wh; ++x) {
                const float ftx = std::max(0.0f, std::min(float(nx - 1), (float(x) - 16.0f) / float(STRIDE)));
                const int tx0 = int(std::floor(ftx)), tx1 = std::min(nx - 1, tx0 + 1);
                const float wx = ftx - tx0;
                const std::size_t hi = std::size_t(y) * wh + x;
                const std::size_t t00 = std::size_t(ty0) * nx + tx0, t01 = std::size_t(ty0) * nx + tx1;
                const std::size_t t10 = std::size_t(ty1) * nx + tx0, t11 = std::size_t(ty1) * nx + tx1;
                for (int n = 0; n < n_frames; ++n) {
                    const std::size_t off = std::size_t(n) * n_tiles;
                    const float mult = (1.0f - wy) * ((1.0f - wx) * tile_mult[off + t00] + wx * tile_mult[off + t01]) +
                                       wy * ((1.0f - wx) * tile_mult[off + t10] + wx * tile_mult[off + t11]);
                    if (std::fabs(mult - 1.0f) > 1e-3f) {
                        mw_half[n][hi] = std::max(0.0f, std::min(1.5f, mw_half[n][hi] * mult));
                        ++local_chg;
                    }
                }
            }
        }
        chg.fetch_add(local_chg, std::memory_order_relaxed);
    });
    out.changed = chg.load(std::memory_order_relaxed);
    out.samples = std::size_t(hh) * wh * n_frames;
    return out;
}

inline StageStats compact_ibp(const Frames& raw, int h, int w, const uint8_t* cfa,
                              const Frames& fy, const Frames& fx, const Frames& mw,
                              const Noise& noise, float* rgb, int iterations,
                              const Execution& execution) {
    detail::validate(raw, h, w, cfa, fy, fx, mw);
    if (!rgb || !cfa) throw std::invalid_argument("RGB and CFA required");
    StageStats out;
    iterations = std::max(0, std::min(2, iterations));
    if (!iterations) return out;
    const auto index_start=std::chrono::steady_clock::now();
    const int h2 = 2 * h, w2 = 2 * w, tile = std::max(16, std::min(128, execution.tile));
    const int hh = h / 2, wh = w / 2;
    const int nr = (h2 + tile - 1) / tile, nc = (w2 + tile - 1) / tile;
    std::vector<std::array<float, 4>> bounds(raw.size(), {0, 0, 0, 0});
    if (!fy.empty()) for (std::size_t n = 0; n < raw.size(); ++n) {
        bounds[n]={2*fy[n][0],2*fy[n][0],2*fx[n][0],2*fx[n][0]};
        for (std::size_t i = 0; i < fy[n].size(); ++i) {
            if (!std::isfinite(fy[n][i]) || !std::isfinite(fx[n][i]))
                throw std::invalid_argument("nonfinite flow");
            bounds[n][0] = std::min(bounds[n][0], 2 * fy[n][i]);
            bounds[n][1] = std::max(bounds[n][1], 2 * fy[n][i]);
            bounds[n][2] = std::min(bounds[n][2], 2 * fx[n][i]);
            bounds[n][3] = std::max(bounds[n][3], 2 * fx[n][i]);
        }
    }
    std::vector<uint8_t> frame_unit_mw(raw.size(), 1), frame_all_valid(raw.size(), 0);
    for (std::size_t n = 0; n < raw.size(); ++n) {
        if (!mw.empty()) {
            for (float m : mw[n]) {
                if (!(m >= 1.0f)) { frame_unit_mw[n] = 0; break; }
            }
        }
        const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[n] : std::numeric_limits<float>::infinity();
        frame_all_valid[n] = detail::plane_all_finite_lt(raw[n], sat_n) ? 1 : 0;
    }
    const detail::InverseFlowCache mapping{bounds,mw.empty()?nullptr:&mw};
    std::vector<detail::IbpSourceIndex> source_index(raw.size());
    const double span=tile*.5+6;
    for(std::size_t n=0;n<raw.size();++n) {
        const auto& b=bounds[n];
        const double area=(span+double(b[1])-b[0])*(span+double(b[3])-b[2]);
        if(!std::isfinite(area)||area>1.25*span*span) {
            source_index[n]=detail::index_ibp_sources(raw,n,h,w,fy,fx,mw,noise,tile,execution,&mapping,frame_all_valid[n]!=0);
            out.index_bytes+=source_index[n].offsets.size()*sizeof(std::size_t)+
                source_index[n].blocks.size()*sizeof(uint32_t);
        }
    }
    const auto before_start=std::chrono::steady_clock::now();
    out.worker_seconds[0]=std::chrono::duration<double>(before_start-index_start).count();
    out.before = detail::forward_error(raw, h, w, cfa, fy, fx, mw, noise, rgb, out.samples, execution, &mapping, &frame_all_valid, &frame_unit_mw);
    const auto update_start=std::chrono::steady_clock::now();
    out.worker_seconds[1]=std::chrono::duration<double>(update_start-before_start).count();
    std::vector<StageStats> stats(std::size_t(nr) * nc);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        // Four-color block coordinate descent keeps halo reads race-free.
        for (int color = 0; color < 4; ++color) detail::run(nr * nc, execution, [&](int first, int last) {
            std::vector<float> gradient, mass;
            for (int ti = first; ti < last; ++ti) {
                const int tr = ti / nc, tc = ti % nc;
                if ((tr % 2) * 2 + tc % 2 != color) continue;
                StageStats local_stat = stats[ti];
                const int r0 = tr * tile, c0 = tc * tile;
                const int th = std::min(tile, h2 - r0), tw = std::min(tile, w2 - c0);
                const std::size_t plane_sz = std::size_t(th) * tw;
                const std::size_t gsize = plane_sz * 3;
                gradient.assign(gsize, 0.0f);
                mass.assign(gsize, 0.0f);
                for (std::size_t n = 0; n < raw.size(); ++n) {
                    const float* rframe = raw[n].data();
                    const bool const_shift = (bounds[n][0] == bounds[n][1] && bounds[n][2] == bounds[n][3]);
                    const float shift_y = bounds[n][0], shift_x = bounds[n][2];
                    const bool all_valid = frame_all_valid[n] != 0;
                    const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[n] : std::numeric_limits<float>::infinity();
                    const float rv_n = noise.frame_read_variances ? noise.frame_read_variances[n] : noise.read_variance;
                    const float sh_n = noise.frame_shot_coefficients ? noise.frame_shot_coefficients[n] : noise.shot;
                    const float* py = fy.empty() ? nullptr : fy[n].data();
                    const float* px = fx.empty() ? nullptr : fx[n].data();
                    const float* mw_n = mw.empty() ? nullptr : mw[n].data();
                    auto accumulate_resolved = [&](int ch, float v, float ry, float rx, bool known_unit_mw) {
                        if (!detail::inside(ry, rx, h, w) || 2 * ry < r0 - 2 ||
                            2 * ry > r0 + th + 1 || 2 * rx < c0 - 2 || 2 * rx > c0 + tw + 1) return;
                        const float gate = (known_unit_mw || !mw_n) ? 1.0f :
                            detail::clamp01(detail::sample(mw_n, hh, wh, ry * .5f, rx * .5f));
                        if (gate <= 0) return;
                        const float iw = gate / std::max(1e-12f, rv_n + sh_n * std::max(0.0f, v));
                        const float y2 = 2 * ry, x2 = 2 * rx;
                        const int fr0 = int(std::floor(y2)) - 1, fc0 = int(std::floor(x2)) - 1;
                        float* grad_ch = gradient.data() + std::size_t(ch) * plane_sz;
                        float* mass_ch = mass.data() + std::size_t(ch) * plane_sz;
                        if (fr0 >= 0 && fr0 + 3 < h2 && fc0 >= 0 && fc0 + 3 < w2) [[likely]] {
                            const float fy_f = y2 - float(fr0 + 1), fx_f = x2 - float(fc0 + 1);
                            const float ky[4] = {0.25f * (1.0f - fy_f), 0.5f - 0.25f * fy_f, 0.25f * (1.0f + fy_f), 0.25f * fy_f};
                            const float kx[4] = {0.25f * (1.0f - fx_f), 0.5f - 0.25f * fx_f, 0.25f * (1.0f + fx_f), 0.25f * fx_f};
                            const std::size_t row_str = std::size_t(w2) * 3;
                            const float* rp0 = rgb + std::size_t(fr0) * row_str + std::size_t(fc0) * 3 + ch;
                            const float* rp1 = rp0 + row_str;
                            const float* rp2 = rp1 + row_str;
                            const float* rp3 = rp2 + row_str;
                            const float proj =
                                ky[0] * (kx[0] * rp0[0] + kx[1] * rp0[3] + kx[2] * rp0[6] + kx[3] * rp0[9]) +
                                ky[1] * (kx[0] * rp1[0] + kx[1] * rp1[3] + kx[2] * rp1[6] + kx[3] * rp1[9]) +
                                ky[2] * (kx[0] * rp2[0] + kx[1] * rp2[3] + kx[2] * rp2[6] + kx[3] * rp2[9]) +
                                ky[3] * (kx[0] * rp3[0] + kx[1] * rp3[3] + kx[2] * rp3[6] + kx[3] * rp3[9]);
                            const float g_scale = iw * (v - proj);
                            if (fr0 >= r0 && fr0 + 3 < r0 + th && fc0 >= c0 && fc0 + 3 < c0 + tw) [[likely]] {
                                float* gp = grad_ch + std::size_t(fr0 - r0) * tw + (fc0 - c0);
                                float* mp = mass_ch + std::size_t(fr0 - r0) * tw + (fc0 - c0);
#if defined(__aarch64__)
                                const float32x4_t kx_v = vld1q_f32(kx);
                                for (int dr = 0; dr < 4; ++dr, gp += tw, mp += tw) {
                                    vst1q_f32(gp, vaddq_f32(vld1q_f32(gp), vmulq_n_f32(kx_v, ky[dr] * g_scale)));
                                    vst1q_f32(mp, vaddq_f32(vld1q_f32(mp), vmulq_n_f32(kx_v, ky[dr] * iw)));
                                }
#elif defined(__AVX2__)
                                const __m128 kx_v = _mm_loadu_ps(kx);
                                for (int dr = 0; dr < 4; ++dr, gp += tw, mp += tw) {
                                    _mm_storeu_ps(gp, _mm_fmadd_ps(kx_v, _mm_set1_ps(ky[dr] * g_scale), _mm_loadu_ps(gp)));
                                    _mm_storeu_ps(mp, _mm_fmadd_ps(kx_v, _mm_set1_ps(ky[dr] * iw), _mm_loadu_ps(mp)));
                                }
#else
                                for (int dr = 0; dr < 4; ++dr, gp += tw, mp += tw) {
                                    const float wy_g = ky[dr] * g_scale;
                                    const float wy_m = ky[dr] * iw;
                                    for (int dc = 0; dc < 4; ++dc) {
                                        gp[dc] += wy_g * kx[dc];
                                        mp[dc] += wy_m * kx[dc];
                                    }
                                }
#endif
                            } else {
                                for (int dr = 0; dr < 4; ++dr) {
                                    const int ly = fr0 - r0 + dr;
                                    if (ly < 0 || ly >= th) continue;
                                    const float wy_g = ky[dr] * g_scale;
                                    const float wy_m = ky[dr] * iw;
                                    float* gp = grad_ch + std::size_t(ly) * tw;
                                    float* mp = mass_ch + std::size_t(ly) * tw;
                                    for (int dc = 0; dc < 4; ++dc) {
                                        const int lx = fc0 - c0 + dc;
                                        if (lx < 0 || lx >= tw) continue;
                                        gp[lx] += wy_g * kx[dc];
                                        mp[lx] += wy_m * kx[dc];
                                    }
                                }
                            }
                            return;
                        }
                        float ky[4], kx[4];
                        for (int d = 0; d < 4; ++d) {
                            ky[d] = std::max(0.0f, 1 - .5f * std::fabs((fr0 + d) - y2));
                            kx[d] = std::max(0.0f, 1 - .5f * std::fabs((fc0 + d) - x2));
                        }
                        float wgt[16];
                        int ly_arr[16], lx_arr[16];
                        const float* ptr[16];
                        int cnt = 0;
                        float sum = 0;
                        for (int dr = 0; dr < 4; ++dr) {
                            const int fr = fr0 + dr;
                            if (fr < 0 || fr >= h2 || ky[dr] <= 0) continue;
                            const float* rgb_row = rgb + std::size_t(fr) * w2 * 3 + ch;
                            for (int dc = 0; dc < 4; ++dc) {
                                const int fc = fc0 + dc;
                                if (fc < 0 || fc >= w2) continue;
                                const float k = ky[dr] * kx[dc];
                                if (k <= 0) continue;
                                wgt[cnt] = k;
                                ly_arr[cnt] = fr - r0;
                                lx_arr[cnt] = fc - c0;
                                ptr[cnt++] = rgb_row + std::size_t(fc) * 3;
                                sum += k;
                            }
                        }
                        if (sum <= 0) return;
                        const float inv_sum = 1 / sum;
                        float proj = 0;
                        for (int k = 0; k < cnt; ++k) {
                            wgt[k] *= inv_sum;
                            proj += wgt[k] * (*ptr[k]);
                        }
                        const float residual = v - proj;
                        for (int k = 0; k < cnt; ++k) {
                            const int ly = ly_arr[k], lx = lx_arr[k];
                            if (ly < 0 || ly >= th || lx < 0 || lx >= tw) continue;
                            const auto local = std::size_t(ly) * tw + lx;
                            grad_ch[local] += wgt[k] * iw * residual;
                            mass_ch[local] += wgt[k] * iw;
                        }
                    };
                    auto accumulate_span = [&](int r, int c_beg, int c_end_excl, const uint8_t* rcfa, bool blk_unit) {
                        if (c_beg >= c_end_excl) return;
                        local_stat.candidate_samples += std::size_t(c_end_excl - c_beg);
                        const float* rrow = rframe + std::size_t(r) * w;
                        int cm = c_beg % 6;
                        int c = c_beg;
                        if (const_shift) {
                            const float ry = float(r) - shift_y;
                            if (ry < 0.0f || ry > float(h - 1) || 2 * ry < r0 - 2 || 2 * ry > r0 + th + 1) return;
                            for (; c < c_end_excl; ++c) {
                                const int ch = rcfa[cm];
                                if (++cm == 6) cm = 0;
                                const float v = rrow[c];
                                if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                                accumulate_resolved(ch, v, ry, float(c) - shift_x, blk_unit);
                            }
                            return;
                        }
                        for (; c + 4 <= c_end_excl; c += 4) {
                            if (!all_valid) {
                                const float v0 = rrow[c], v1 = rrow[c + 1], v2 = rrow[c + 2], v3 = rrow[c + 3];
                                const bool ok0 = std::isfinite(v0) && (v0 < sat_n);
                                const bool ok1 = std::isfinite(v1) && (v1 < sat_n);
                                const bool ok2 = std::isfinite(v2) && (v2 < sat_n);
                                const bool ok3 = std::isfinite(v3) && (v3 < sat_n);
                                if (!(ok0 || ok1 || ok2 || ok3)) {
                                    cm += 4; if (cm >= 6) cm -= 6;
                                    continue;
                                }
                                float ry4[4], rx4[4];
                                detail::inverse_flow4(py, px, hh, wh, float(r), float(c), ry4, rx4);
                                const bool oks[4] = {ok0, ok1, ok2, ok3};
                                const float vs[4] = {v0, v1, v2, v3};
                                for (int l = 0; l < 4; ++l) {
                                    const int ch = rcfa[cm];
                                    if (++cm == 6) cm = 0;
                                    if (oks[l]) accumulate_resolved(ch, vs[l], ry4[l], rx4[l], blk_unit);
                                }
                            } else {
                                float ry4[4], rx4[4];
                                detail::inverse_flow4(py, px, hh, wh, float(r), float(c), ry4, rx4);
                                for (int l = 0; l < 4; ++l) {
                                    const int ch = rcfa[cm];
                                    if (++cm == 6) cm = 0;
                                    accumulate_resolved(ch, rrow[c + l], ry4[l], rx4[l], blk_unit);
                                }
                            }
                        }
                        for (; c < c_end_excl; ++c) {
                            const int ch = rcfa[cm];
                            if (++cm == 6) cm = 0;
                            const float v = rrow[c];
                            if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                            float ry, rx;
                            detail::inverse_flow(fy, fx, n, hh, wh, float(r), float(c), ry, rx);
                            accumulate_resolved(ch, v, ry, rx, blk_unit);
                        }
                    };
                    const auto& index=source_index[n];
                    const bool fn_unit = frame_unit_mw[n] != 0;
                    if(index.offsets.empty()) {
                        const auto lower = [](float v, int size) {
                            return int(std::clamp(double(std::floor(v))-1, 0.0, double(size)));
                        };
                        const auto upper = [](float v, int size) {
                            return int(std::clamp(double(std::ceil(v))+1, -1.0, double(size-1)));
                        };
                        const int sy0 = lower(.5f * (r0 - 2) + bounds[n][0], h);
                        const int sy1 = upper(.5f * (r0 + th + 2) + bounds[n][1], h);
                        const int sx0 = lower(.5f * (c0 - 2) + bounds[n][2], w);
                        const int sx1 = upper(.5f * (c0 + tw + 2) + bounds[n][3], w);
                        for(int r=sy0;r<=sy1;++r) {
                            const uint8_t* rcfa = cfa + (r % 6) * 6;
                            accumulate_span(r, sx0, sx1 + 1, rcfa, fn_unit);
                        }
                    } else {
                        const int block=detail::IbpSourceIndex::block;
                        std::size_t begin=index.offsets[ti],end=index.offsets[ti+1];
                        while(begin<end) {
                            const int block_row=int(index.blocks[begin] & 0x7FFFFFFFu)/index.columns;
                            std::size_t next=begin+1;
                            while(next<end && int(index.blocks[next] & 0x7FFFFFFFu)/index.columns==block_row) ++next;
                            for(int r=block_row*block;r<std::min(h,(block_row+1)*block);++r) {
                                const uint8_t* rcfa = cfa + (r % 6) * 6;
                                std::size_t k = begin;
                                while (k < next) {
                                    const uint32_t pk = index.blocks[k];
                                    const bool blk_unit = fn_unit || ((pk & 0x80000000u) != 0);
                                    int col_blk = int((pk & 0x7FFFFFFFu) % index.columns);
                                    const int x_beg = col_blk * block;
                                    ++k;
                                    while (k < next) {
                                        const uint32_t pk2 = index.blocks[k];
                                        const bool blk_unit2 = fn_unit || ((pk2 & 0x80000000u) != 0);
                                        const int col_blk2 = int((pk2 & 0x7FFFFFFFu) % index.columns);
                                        if (col_blk2 != col_blk + 1 || blk_unit2 != blk_unit) break;
                                        col_blk = col_blk2;
                                        ++k;
                                    }
                                    accumulate_span(r, x_beg, std::min(w, (col_blk + 1) * block), rcfa, blk_unit);
                                }
                            }
                            begin=next;
                        }
                    }
                }
                for (int r = 0; r < th; ++r) {
                    float* rgb_row = rgb + (std::size_t(r + r0) * w2 + c0) * 3;
                    const std::size_t r_off = std::size_t(r) * tw;
                    for (int c = 0; c < tw; ++c) {
                        for (int channel = 0; channel < 3; ++channel) {
                            const auto pi = std::size_t(channel) * plane_sz + r_off + c;
                            const float m = mass[pi];
                            if (m <= 0) continue;
                            const float delta = .9f * gradient[pi] / m;
                            rgb_row[c * 3 + channel] += delta;
                            local_stat.rms_update += double(delta) * delta;
                            if (delta != 0) ++local_stat.changed;
                        }
                    }
                }
                local_stat.peak_scratch_bytes = gsize * sizeof(float) * 2;
                stats[ti] = local_stat;
            }
        });
    }
    for (const auto& s : stats) detail::add_stats(out, s);
    std::size_t count = 0;
    const auto after_start=std::chrono::steady_clock::now();
    out.worker_seconds[2]=std::chrono::duration<double>(after_start-update_start).count();
    out.after = detail::forward_error(raw, h, w, cfa, fy, fx, mw, noise, rgb, count, execution, &mapping, &frame_all_valid, &frame_unit_mw);
    out.worker_seconds[1]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-after_start).count();
    out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, out.changed));
    out.iterations = iterations;
    return out;
}

inline StageStats compact_ibp_1x(const Frames& raw, int h, int w, const uint8_t* cfa,
                                 const Frames& fy, const Frames& fx, const Frames& mw,
                                 const Noise& noise, float* rgb_1x, int iterations,
                                 const Execution& execution) {
    detail::validate(raw, h, w, cfa, fy, fx, mw);
    if (!rgb_1x || !cfa) throw std::invalid_argument("RGB and CFA required");
    StageStats out;
    iterations = std::max(0, std::min(2, iterations));
    if (!iterations) return out;
    const auto index_start = std::chrono::steady_clock::now();
    const int tile = std::max(16, std::min(128, execution.tile));
    const int hh = h / 2, wh = w / 2;
    const int nr = (h + tile - 1) / tile, nc = (w + tile - 1) / tile;
    std::vector<std::array<float, 4>> bounds(raw.size(), {0, 0, 0, 0});
    if (!fy.empty()) for (std::size_t n = 0; n < raw.size(); ++n) {
        bounds[n] = {2 * fy[n][0], 2 * fy[n][0], 2 * fx[n][0], 2 * fx[n][0]};
        for (std::size_t i = 0; i < fy[n].size(); ++i) {
            if (!std::isfinite(fy[n][i]) || !std::isfinite(fx[n][i]))
                throw std::invalid_argument("nonfinite flow");
            bounds[n][0] = std::min(bounds[n][0], 2 * fy[n][i]);
            bounds[n][1] = std::max(bounds[n][1], 2 * fy[n][i]);
            bounds[n][2] = std::min(bounds[n][2], 2 * fx[n][i]);
            bounds[n][3] = std::max(bounds[n][3], 2 * fx[n][i]);
        }
    }
    std::vector<uint8_t> frame_unit_mw(raw.size(), 1), frame_all_valid(raw.size(), 0);
    for (std::size_t n = 0; n < raw.size(); ++n) {
        if (!mw.empty()) {
            for (float m : mw[n]) {
                if (!(m >= 1.0f)) { frame_unit_mw[n] = 0; break; }
            }
        }
        const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[n] : std::numeric_limits<float>::infinity();
        frame_all_valid[n] = detail::plane_all_finite_lt(raw[n], sat_n) ? 1 : 0;
    }
    const detail::InverseFlowCache mapping{bounds, mw.empty() ? nullptr : &mw};
    std::vector<detail::IbpSourceIndex> source_index(raw.size());
    const double span = double(tile) + 6.0;
    for (std::size_t n = 0; n < raw.size(); ++n) {
        const auto& b = bounds[n];
        const double area = (span + double(b[1]) - b[0]) * (span + double(b[3]) - b[2]);
        if (!std::isfinite(area) || area > 1.25 * span * span) {
            source_index[n] = detail::index_ibp_sources(raw, n, h, w, fy, fx, mw, noise, tile, execution, &mapping, frame_all_valid[n] != 0, 1, 2.0f);
            out.index_bytes += source_index[n].offsets.size() * sizeof(std::size_t) +
                source_index[n].blocks.size() * sizeof(uint32_t);
        }
    }
    auto project_bilerp_1x = [&](const float* rgb, float ry, float rx, int ch) -> float {
        const float yc = std::max(0.0f, std::min(float(h - 1), ry));
        const float xc = std::max(0.0f, std::min(float(w - 1), rx));
        const int r0 = int(yc), c0 = int(xc);
        const int r1 = std::min(r0 + 1, h - 1), c1 = std::min(c0 + 1, w - 1);
        const float ty = yc - float(r0), tx = xc - float(c0);
        const float* rp0 = rgb + std::size_t(r0) * w * 3 + ch;
        const float* rp1 = rgb + std::size_t(r1) * w * 3 + ch;
        return (1.0f - ty) * ((1.0f - tx) * rp0[std::size_t(c0) * 3] + tx * rp0[std::size_t(c1) * 3]) +
               ty * ((1.0f - tx) * rp1[std::size_t(c0) * 3] + tx * rp1[std::size_t(c1) * 3]);
    };
    auto eval_forward_1x = [&](std::size_t& count) -> double {
        std::vector<double> row_sum(raw.size() * h, 0.0);
        std::vector<std::size_t> row_cnt(row_sum.size(), 0);
        const int stride = std::max(1, execution.diagnostic_stride);
        detail::run(int(row_sum.size()), execution, [&](int begin, int end) {
            for (int row = begin; row < end; ++row) {
                const std::size_t n = std::size_t(row) / h;
                const int r = row % h;
                const uint8_t* rcfa = cfa + (r % 6) * 6;
                const float* rptr = raw[n].data() + std::size_t(r) * w;
                const int first_c = int((stride - (std::size_t(r) * w + n * 19) % stride) % stride);
                const bool all_valid = frame_all_valid[n] != 0;
                const bool unit_mw = frame_unit_mw[n] != 0 || mw.empty();
                const float rv_n = noise.frame_read_variances ? noise.frame_read_variances[n] : noise.read_variance;
                const float sh_n = noise.frame_shot_coefficients ? noise.frame_shot_coefficients[n] : noise.shot;
                double rs = 0.0;
                std::size_t rc = 0;
                for (int c = first_c; c < w; c += stride) {
                    float ry = float(r), rx = float(c);
                    if (!fy.empty()) detail::inverse_flow(fy, fx, n, hh, wh, float(r), float(c), ry, rx);
                    if (!detail::inside(ry, rx, h, w)) continue;
                    const float v = rptr[c];
                    if (!all_valid && (!std::isfinite(v) || !noise.unsaturated(n, v))) continue;
                    const float weight = unit_mw ? 1.0f : detail::clamp01(detail::sample(mw[n].data(), hh, wh, .5f * ry, .5f * rx));
                    if (weight <= 0.0f) continue;
                    const double residual = v - project_bilerp_1x(rgb_1x, ry, rx, rcfa[c % 6]);
                    const float fvar = std::max(1e-12f, rv_n + sh_n * std::max(0.0f, v));
                    rs += residual * residual * weight / fvar;
                    ++rc;
                }
                row_sum[row] = rs;
                row_cnt[row] = rc;
            }
        });
        double sum = 0.0; count = 0;
        for (std::size_t i = 0; i < row_sum.size(); ++i) { sum += row_sum[i]; count += row_cnt[i]; }
        return sum;
    };
    const auto before_start = std::chrono::steady_clock::now();
    out.worker_seconds[0] = std::chrono::duration<double>(before_start - index_start).count();
    out.before = eval_forward_1x(out.samples);
    const auto update_start = std::chrono::steady_clock::now();
    out.worker_seconds[1] = std::chrono::duration<double>(update_start - before_start).count();
    std::vector<StageStats> stats(std::size_t(nr) * nc);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (int color = 0; color < 4; ++color) detail::run(nr * nc, execution, [&](int first, int last) {
            std::vector<float> gradient, mass;
            for (int ti = first; ti < last; ++ti) {
                const int tr = ti / nc, tc = ti % nc;
                if ((tr % 2) * 2 + tc % 2 != color) continue;
                StageStats local_stat = stats[ti];
                const int r0 = tr * tile, c0 = tc * tile;
                const int th = std::min(tile, h - r0), tw = std::min(tile, w - c0);
                const std::size_t plane_sz = std::size_t(th) * tw;
                const std::size_t gsize = plane_sz * 3;
                gradient.assign(gsize, 0.0f);
                mass.assign(gsize, 0.0f);
                for (std::size_t n = 0; n < raw.size(); ++n) {
                    const float* rframe = raw[n].data();
                    const bool const_shift = (bounds[n][0] == bounds[n][1] && bounds[n][2] == bounds[n][3]);
                    const float shift_y = bounds[n][0], shift_x = bounds[n][2];
                    const bool all_valid = frame_all_valid[n] != 0;
                    const bool fn_unit = frame_unit_mw[n] != 0;
                    const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[n] : std::numeric_limits<float>::infinity();
                    const float rv_n = noise.frame_read_variances ? noise.frame_read_variances[n] : noise.read_variance;
                    const float sh_n = noise.frame_shot_coefficients ? noise.frame_shot_coefficients[n] : noise.shot;
                    const float* py = fy.empty() ? nullptr : fy[n].data();
                    const float* px = fx.empty() ? nullptr : fx[n].data();
                    const float* mw_n = mw.empty() ? nullptr : mw[n].data();
                    auto accum_one = [&](int ch, float v, float ry, float rx) {
                        if (!detail::inside(ry, rx, h, w) || ry < r0 - 1 || ry > r0 + th || rx < c0 - 1 || rx > c0 + tw) return;
                        const float gate = (fn_unit || !mw_n) ? 1.0f : detail::clamp01(detail::sample(mw_n, hh, wh, ry * .5f, rx * .5f));
                        if (gate <= 0.0f) return;
                        const float iw = gate / std::max(1e-12f, rv_n + sh_n * std::max(0.0f, v));
                        const int ir0 = int(std::floor(ry)), ic0 = int(std::floor(rx));
                        const int ir1 = std::min(ir0 + 1, h - 1), ic1 = std::min(ic0 + 1, w - 1);
                        const float fy_f = ry - float(ir0), fx_f = rx - float(ic0);
                        const float wgt[4] = {(1.0f - fy_f) * (1.0f - fx_f), (1.0f - fy_f) * fx_f,
                                              fy_f * (1.0f - fx_f), fy_f * fx_f};
                        const int frs[4] = {ir0, ir0, ir1, ir1};
                        const int fcs[4] = {ic0, ic1, ic0, ic1};
                        float proj = 0.0f;
                        for (int k = 0; k < 4; ++k) proj += wgt[k] * rgb_1x[(std::size_t(frs[k]) * w + fcs[k]) * 3 + ch];
                        const float residual = v - proj;
                        float* grad_ch = gradient.data() + std::size_t(ch) * plane_sz;
                        float* mass_ch = mass.data() + std::size_t(ch) * plane_sz;
                        for (int k = 0; k < 4; ++k) {
                            const int ly = frs[k] - r0, lx = fcs[k] - c0;
                            if (ly < 0 || ly >= th || lx < 0 || lx >= tw || wgt[k] <= 0.0f) continue;
                            const auto local = std::size_t(ly) * tw + lx;
                            grad_ch[local] += wgt[k] * iw * residual;
                            mass_ch[local] += wgt[k] * iw;
                        }
                    };
                    auto accum_span_1x = [&](int r, int c_beg, int c_end_excl, const uint8_t* rcfa) {
                        if (c_beg >= c_end_excl) return;
                        local_stat.candidate_samples += std::size_t(c_end_excl - c_beg);
                        const float* rrow = rframe + std::size_t(r) * w;
                        int cm = c_beg % 6;
                        int c = c_beg;
                        if (const_shift) {
                            const float ry = float(r) - shift_y;
                            if (ry < -1.0f || ry > float(h) || ry < r0 - 1 || ry > r0 + th) return;
                            for (; c < c_end_excl; ++c) {
                                const int ch = rcfa[cm]; if (++cm == 6) cm = 0;
                                const float v = rrow[c];
                                if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                                accum_one(ch, v, ry, float(c) - shift_x);
                            }
                            return;
                        }
                        if (py && px) {
                            for (; c + 4 <= c_end_excl; c += 4) {
                                float ry4[4], rx4[4];
                                detail::inverse_flow4(py, px, hh, wh, float(r), float(c), ry4, rx4);
                                for (int l = 0; l < 4; ++l) {
                                    const int ch = rcfa[cm]; if (++cm == 6) cm = 0;
                                    const float v = rrow[c + l];
                                    if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                                    accum_one(ch, v, ry4[l], rx4[l]);
                                }
                            }
                        }
                        for (; c < c_end_excl; ++c) {
                            const int ch = rcfa[cm]; if (++cm == 6) cm = 0;
                            const float v = rrow[c];
                            if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                            float ry = float(r), rx = float(c);
                            if (py && px) detail::inverse_flow(fy, fx, n, hh, wh, float(r), float(c), ry, rx);
                            accum_one(ch, v, ry, rx);
                        }
                    };
                    const auto& index = source_index[n];
                    if (index.offsets.empty()) {
                        const int sy0 = std::max(0, int(std::floor(float(r0 - 2) + bounds[n][0])));
                        const int sy1 = std::min(h - 1, int(std::ceil(float(r0 + th + 2) + bounds[n][1])));
                        const int sx0 = std::max(0, int(std::floor(float(c0 - 2) + bounds[n][2])));
                        const int sx1 = std::min(w - 1, int(std::ceil(float(c0 + tw + 2) + bounds[n][3])));
                        for (int r = sy0; r <= sy1; ++r) {
                            const uint8_t* rcfa = cfa + (r % 6) * 6;
                            accum_span_1x(r, sx0, sx1 + 1, rcfa);
                        }
                    } else {
                        const int block = detail::IbpSourceIndex::block;
                        std::size_t begin = index.offsets[ti], end = index.offsets[ti + 1];
                        while (begin < end) {
                            const int block_row = int(index.blocks[begin] & 0x7FFFFFFFu) / index.columns;
                            std::size_t next = begin + 1;
                            while (next < end && int(index.blocks[next] & 0x7FFFFFFFu) / index.columns == block_row) ++next;
                            for (int r = block_row * block; r < std::min(h, (block_row + 1) * block); ++r) {
                                const uint8_t* rcfa = cfa + (r % 6) * 6;
                                std::size_t k = begin;
                                while (k < next) {
                                    const uint32_t pk = index.blocks[k];
                                    int col_blk = int((pk & 0x7FFFFFFFu) % index.columns);
                                    const int x_beg = col_blk * block;
                                    ++k;
                                    while (k < next) {
                                        const uint32_t pk2 = index.blocks[k];
                                        const int col_blk2 = int((pk2 & 0x7FFFFFFFu) % index.columns);
                                        if (col_blk2 != col_blk + 1) break;
                                        col_blk = col_blk2;
                                        ++k;
                                    }
                                    accum_span_1x(r, x_beg, std::min(w, (col_blk + 1) * block), rcfa);
                                }
                            }
                            begin = next;
                        }
                    }
                }
                for (int r = 0; r < th; ++r) {
                    float* rgb_row = rgb_1x + (std::size_t(r + r0) * w + c0) * 3;
                    const std::size_t r_off = std::size_t(r) * tw;
                    for (int c = 0; c < tw; ++c) {
                        for (int channel = 0; channel < 3; ++channel) {
                            const auto pi = std::size_t(channel) * plane_sz + r_off + c;
                            const float m = mass[pi];
                            if (m <= 0.0f) continue;
                            const float cur = rgb_row[c * 3 + channel];
                            const float prior_prec = 0.35f / std::max(1e-10f, noise.variance(cur));
                            const float delta = 0.65f * gradient[pi] / (m + prior_prec);
                            rgb_row[c * 3 + channel] = cur + delta;
                            local_stat.rms_update += double(delta) * delta;
                            if (delta != 0.0f) ++local_stat.changed;
                        }
                    }
                }
                local_stat.peak_scratch_bytes = gsize * sizeof(float) * 2;
                stats[ti] = local_stat;
            }
        });
    }
    for (const auto& s : stats) detail::add_stats(out, s);
    std::size_t count = 0;
    const auto after_start = std::chrono::steady_clock::now();
    out.worker_seconds[2] = std::chrono::duration<double>(after_start - update_start).count();
    out.after = eval_forward_1x(count);
    out.worker_seconds[1] += std::chrono::duration<double>(std::chrono::steady_clock::now() - after_start).count();
    out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, out.changed));
    out.iterations = iterations;
    return out;
}

inline StageStats color_line_refine(float* rgb, int h, int w, const Noise& noise,
                                   float strength, const Execution& execution) {
    detail::shape(h, w);
    if (!rgb) throw std::invalid_argument("RGB required");
    strength = detail::clamp01(strength);
    const int tile = std::max(16, std::min(256, execution.tile));
    const int nr = (h + tile - 1) / tile, nc = (w + tile - 1) / tile;
    const std::ptrdiff_t row_str = std::ptrdiff_t(w) * 3;
    std::vector<StageStats> stats(std::size_t(nr) * nc);
    for (int color = 0; color < 4; ++color)
        detail::run(nr * nc, execution, [&](int first, int last) {
            std::vector<float> output;
            for (int ti = first; ti < last; ++ti) {
                const int tr = ti / nc, tc = ti % nc;
                if ((tr % 2) * 2 + tc % 2 != color) continue;
                const int r0 = tr * tile, c0 = tc * tile;
                const int th = std::min(tile, h - r0), tw = std::min(tile, w - c0);
                output.resize(std::size_t(th) * tw * 3);
                double rms_acc = 0.0;
                std::size_t chg_acc = 0;
                auto eval_px = [&](const float* p_ptr, const float* n_up, const float* n_dn,
                                   const float* n_lt, const float* n_rt, float* dst) {
                    const float p0 = p_ptr[0], p1 = p_ptr[1], p2 = p_ptr[2];
                    const float m0 = 0.25f * (n_up[0] + n_dn[0] + n_lt[0] + n_rt[0]);
                    const float m1 = 0.25f * (n_up[1] + n_dn[1] + n_lt[1] + n_rt[1]);
                    const float m2 = 0.25f * (n_up[2] + n_dn[2] + n_lt[2] + n_rt[2]);
                    const float dg_u = n_up[1] - p1, dg_d = n_dn[1] - p1;
                    const float dg_l = n_lt[1] - p1, dg_r = n_rt[1] - p1;
                    const float lum_grad = dg_u * dg_u + dg_d * dg_d + dg_l * dg_l + dg_r * dg_r;
                    const float dc_u0 = n_up[0] - p0 - dg_u, dc_u2 = n_up[2] - p2 - dg_u;
                    const float dc_d0 = n_dn[0] - p0 - dg_d, dc_d2 = n_dn[2] - p2 - dg_d;
                    const float dc_l0 = n_lt[0] - p0 - dg_l, dc_l2 = n_lt[2] - p2 - dg_l;
                    const float dc_r0 = n_rt[0] - p0 - dg_r, dc_r2 = n_rt[2] - p2 - dg_r;
                    const float chroma_grad =
                        dc_u0 * dc_u0 + dc_u2 * dc_u2 + dc_d0 * dc_d0 + dc_d2 * dc_d2 +
                        dc_l0 * dc_l0 + dc_l2 * dc_l2 + dc_r0 * dc_r0 + dc_r2 * dc_r2;
                    const float v8 = 8.0f * noise.variance(p1);
                    const float gate = strength * (lum_grad / (lum_grad + v8)) * (v8 / (v8 + chroma_grad));
                    const float lap0 = p0 - m0, lap1 = p1 - m1, lap2 = p2 - m2;
                    const float iw0 = 1.0f / noise.variance(p0);
                    const float iw1 = 1.0f / noise.variance(p1);
                    const float iw2 = 1.0f / noise.variance(p2);
                    const float shared = (iw0 * lap0 + iw1 * lap1 + iw2 * lap2) / (iw0 + iw1 + iw2);
                    const float d0 = gate * (shared - lap0);
                    const float d1 = gate * (shared - lap1);
                    const float d2 = gate * (shared - lap2);
                    dst[0] = p0 + d0; dst[1] = p1 + d1; dst[2] = p2 + d2;
                    rms_acc += double(d0) * d0 + double(d1) * d1 + double(d2) * d2;
                    chg_acc += std::size_t(d0 != 0.0f) + std::size_t(d1 != 0.0f) + std::size_t(d2 != 0.0f);
                };
                for (int r = 0; r < th; ++r) {
                    const int y = r + r0;
                    const float* row_p = rgb + std::size_t(y) * row_str;
                    const float* row_u = rgb + std::size_t(y > 0 ? y - 1 : 0) * row_str;
                    const float* row_d = rgb + std::size_t(y + 1 < h ? y + 1 : h - 1) * row_str;
                    float* out_row = output.data() + std::size_t(r) * tw * 3;
                    int c = 0;
                    if (c0 == 0 && tw > 0) {
                        const int xr = (w > 1) ? 1 : 0;
                        eval_px(row_p, row_u, row_d, row_p, row_p + xr * 3, out_row);
                        c = 1;
                    }
                    const int c_int_end = (c0 + tw >= w) ? (tw - 1) : tw;
                    for (; c < c_int_end; ++c) {
                        const std::size_t x3 = std::size_t(c0 + c) * 3;
                        eval_px(row_p + x3, row_u + x3, row_d + x3, row_p + x3 - 3, row_p + x3 + 3, out_row + c * 3);
                    }
                    for (; c < tw; ++c) {
                        const int x = c0 + c;
                        const std::size_t x3 = std::size_t(x) * 3;
                        const std::size_t xl3 = std::size_t(x > 0 ? x - 1 : 0) * 3;
                        const std::size_t xr3 = std::size_t(x + 1 < w ? x + 1 : w - 1) * 3;
                        eval_px(row_p + x3, row_u + x3, row_d + x3, row_p + xl3, row_p + xr3, out_row + c * 3);
                    }
                }
                stats[ti].rms_update += rms_acc;
                stats[ti].samples += std::size_t(th) * tw * 3;
                stats[ti].changed += chg_acc;
                for (int r = 0; r < th; ++r)
                    std::copy_n(output.data() + std::size_t(r) * tw * 3, std::size_t(tw) * 3,
                                rgb + (std::size_t(r0 + r) * w + c0) * 3);
                stats[ti].peak_scratch_bytes = output.size() * sizeof(float);
            }
        });
    StageStats out; for (auto& s : stats) detail::add_stats(out, s);
    out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, out.samples));
    return out;
}

namespace detail {
inline void hadamard8(float* a) {
    const float u0 = a[0] + a[1], v0 = a[0] - a[1];
    const float u1 = a[2] + a[3], v1 = a[2] - a[3];
    const float u2 = a[4] + a[5], v2 = a[4] - a[5];
    const float u3 = a[6] + a[7], v3 = a[6] - a[7];
    const float b0 = u0 + u1, b1 = v0 + v1, b2 = u0 - u1, b3 = v0 - v1;
    const float b4 = u2 + u3, b5 = v2 + v3, b6 = u2 - u3, b7 = v2 - v3;
    constexpr float s = 0.25f * std::numbers::sqrt2_v<float>;
    a[0] = (b0 + b4) * s; a[1] = (b1 + b5) * s; a[2] = (b2 + b6) * s; a[3] = (b3 + b7) * s;
    a[4] = (b0 - b4) * s; a[5] = (b1 - b5) * s; a[6] = (b2 - b6) * s; a[7] = (b3 - b7) * s;
}
inline void hadamard(float* a, int n) {
    if (n == 8) { hadamard8(a); return; }
    if (n <= 0 || !std::has_single_bit(static_cast<unsigned>(n)))
        throw std::invalid_argument("hadamard size must be power of two");
    for (int width = 1; width < n; width *= 2)
        for (int base = 0; base < n; base += 2 * width)
            for (int k = 0; k < width; ++k) {
                const float u = a[base + k], v = a[base + k + width];
                a[base + k] = u + v; a[base + k + width] = u - v;
            }
    const float scale = 1 / std::sqrt(float(n));
    for (int i = 0; i < n; ++i) a[i] *= scale;
}
inline void transform4(float* a) {
#if defined(__aarch64__)
    auto trn4 = [](float32x4_t& x0, float32x4_t& x1, float32x4_t& x2, float32x4_t& x3) {
        const float32x4_t t0 = vtrn1q_f32(x0, x1);
        const float32x4_t t1 = vtrn2q_f32(x0, x1);
        const float32x4_t t2 = vtrn1q_f32(x2, x3);
        const float32x4_t t3 = vtrn2q_f32(x2, x3);
        x0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
        x1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
        x2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
        x3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    };
    float32x4_t x0 = vld1q_f32(a + 0), x1 = vld1q_f32(a + 4);
    float32x4_t x2 = vld1q_f32(a + 8), x3 = vld1q_f32(a + 12);
    trn4(x0, x1, x2, x3);
    const float32x4_t hs0 = vaddq_f32(x0, x1), hd0 = vsubq_f32(x0, x1);
    const float32x4_t hs1 = vaddq_f32(x2, x3), hd1 = vsubq_f32(x2, x3);
    x0 = vaddq_f32(hs0, hs1); x1 = vaddq_f32(hd0, hd1);
    x2 = vsubq_f32(hs0, hs1); x3 = vsubq_f32(hd0, hd1);
    trn4(x0, x1, x2, x3);
    const float32x4_t vs0 = vaddq_f32(x0, x1), vd0 = vsubq_f32(x0, x1);
    const float32x4_t vs1 = vaddq_f32(x2, x3), vd1 = vsubq_f32(x2, x3);
    const float32x4_t q = vdupq_n_f32(0.25f);
    vst1q_f32(a + 0,  vmulq_f32(vaddq_f32(vs0, vs1), q));
    vst1q_f32(a + 4,  vmulq_f32(vaddq_f32(vd0, vd1), q));
    vst1q_f32(a + 8,  vmulq_f32(vsubq_f32(vs0, vs1), q));
    vst1q_f32(a + 12, vmulq_f32(vsubq_f32(vd0, vd1), q));
#elif defined(__AVX2__)
    __m128 x0 = _mm_loadu_ps(a + 0), x1 = _mm_loadu_ps(a + 4);
    __m128 x2 = _mm_loadu_ps(a + 8), x3 = _mm_loadu_ps(a + 12);
    _MM_TRANSPOSE4_PS(x0, x1, x2, x3);
    const __m128 hs0 = _mm_add_ps(x0, x1), hd0 = _mm_sub_ps(x0, x1);
    const __m128 hs1 = _mm_add_ps(x2, x3), hd1 = _mm_sub_ps(x2, x3);
    x0 = _mm_add_ps(hs0, hs1); x1 = _mm_add_ps(hd0, hd1);
    x2 = _mm_sub_ps(hs0, hs1); x3 = _mm_sub_ps(hd0, hd1);
    _MM_TRANSPOSE4_PS(x0, x1, x2, x3);
    const __m128 vs0 = _mm_add_ps(x0, x1), vd0 = _mm_sub_ps(x0, x1);
    const __m128 vs1 = _mm_add_ps(x2, x3), vd1 = _mm_sub_ps(x2, x3);
    const __m128 q = _mm_set1_ps(0.25f);
    _mm_storeu_ps(a + 0,  _mm_mul_ps(_mm_add_ps(vs0, vs1), q));
    _mm_storeu_ps(a + 4,  _mm_mul_ps(_mm_add_ps(vd0, vd1), q));
    _mm_storeu_ps(a + 8,  _mm_mul_ps(_mm_sub_ps(vs0, vs1), q));
    _mm_storeu_ps(a + 12, _mm_mul_ps(_mm_sub_ps(vd0, vd1), q));
#else
    float t[16];
    for (int r = 0; r < 4; ++r) {
        const float* p = a + r * 4;
        const float s0 = p[0] + p[1], d0 = p[0] - p[1];
        const float s1 = p[2] + p[3], d1 = p[2] - p[3];
        t[r * 4 + 0] = s0 + s1; t[r * 4 + 1] = d0 + d1;
        t[r * 4 + 2] = s0 - s1; t[r * 4 + 3] = d0 - d1;
    }
    for (int c = 0; c < 4; ++c) {
        const float s0 = t[0 + c] + t[4 + c], d0 = t[0 + c] - t[4 + c];
        const float s1 = t[8 + c] + t[12 + c], d1 = t[8 + c] - t[12 + c];
        a[0 + c]  = 0.25f * (s0 + s1);
        a[4 + c]  = 0.25f * (d0 + d1);
        a[8 + c]  = 0.25f * (s0 - s1);
        a[12 + c] = 0.25f * (d0 - d1);
    }
#endif
}
inline std::array<float, 9> klt_basis(std::span<const float> rgb,
                                     const std::array<float, 3>& scale) {
    double mean[3] = {}, cov[3][3] = {};
    const std::size_t count = rgb.size() / 3;
    const float inv_s0 = 1.0f / scale[0], inv_s1 = 1.0f / scale[1], inv_s2 = 1.0f / scale[2];
    const float* p = rgb.data();
    for (std::size_t i = 0; i < count; ++i) {
        mean[0] += double(p[i * 3 + 0] * inv_s0);
        mean[1] += double(p[i * 3 + 1] * inv_s1);
        mean[2] += double(p[i * 3 + 2] * inv_s2);
    }
    const double inverse_count = 1.0 / double(std::max<std::size_t>(1, count));
    mean[0] *= inverse_count; mean[1] *= inverse_count; mean[2] *= inverse_count;
    double c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double d0 = double(p[i * 3 + 0] * inv_s0) - mean[0];
        const double d1 = double(p[i * 3 + 1] * inv_s1) - mean[1];
        const double d2 = double(p[i * 3 + 2] * inv_s2) - mean[2];
        c00 += d0 * d0; c01 += d0 * d1; c02 += d0 * d2;
        c11 += d1 * d1; c12 += d1 * d2; c22 += d2 * d2;
    }
    cov[0][0] = c00 * inverse_count; cov[0][1] = cov[1][0] = c01 * inverse_count;
    cov[0][2] = cov[2][0] = c02 * inverse_count; cov[1][1] = c11 * inverse_count;
    cov[1][2] = cov[2][1] = c12 * inverse_count; cov[2][2] = c22 * inverse_count;
    std::array<float, 9> basis = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sweep = 0; sweep < 12; ++sweep) {
        int p = 0, q = 1;
        if (std::fabs(cov[0][2]) > std::fabs(cov[p][q])) { p = 0; q = 2; }
        if (std::fabs(cov[1][2]) > std::fabs(cov[p][q])) { p = 1; q = 2; }
        if (std::fabs(cov[p][q]) < 1e-12) break;
        const double angle = .5 * std::atan2(2 * cov[p][q], cov[q][q] - cov[p][p]);
        const double cs = std::cos(angle), sn = std::sin(angle);
        for (int i = 0; i < 3; ++i) {
            const double a = cov[i][p], b = cov[i][q];
            cov[i][p] = cs * a - sn * b; cov[i][q] = sn * a + cs * b;
        }
        for (int i = 0; i < 3; ++i) {
            const double a = cov[p][i], b = cov[q][i];
            cov[p][i] = cs * a - sn * b; cov[q][i] = sn * a + cs * b;
            const float u = basis[i * 3 + p], v = basis[i * 3 + q];
            basis[i * 3 + p] = float(cs * u - sn * v);
            basis[i * 3 + q] = float(sn * u + cs * v);
        }
    }
    return basis;
}
struct HalfTileTls {
    std::vector<float> values, gates, ys, xs, horizontal, filtered;
};

template<class Fill>
concept PixelHalfFill = std::invocable<Fill&, int, int, float*, float*, float&>;

template<class Fill>
concept TileHalfFill = std::invocable<Fill&, int, int, int, int, float*, float*, float*>;

template<class Fill>
concept TileHalfFillTls = std::invocable<Fill&, int, int, int, int, float*, float*, float*, HalfTileTls*>;

template<class Fill>
concept HalfStackFiller = PixelHalfFill<Fill> || TileHalfFill<Fill> || TileHalfFillTls<Fill>;

// Fill produces two independent camera-linear estimates and measured N_eff.
template<HalfStackFiller Fill>
inline StageStats denoise_tiles(float* rgb, int h, int w, const Noise& noise,
                                const HalfStackOptions& opt, const Execution& execution,
                                bool independent, Fill fill) {
    shape(h, w);
    if (!rgb) throw std::invalid_argument("RGB required");
    const int tile = 64; // A shared color KLT per 64x64 region.
    const int nr = (h + tile - 1) / tile, nc = (w + tile - 1) / tile;
    const float strength = clamp01(opt.strength);
    std::vector<StageStats> stats(std::size_t(nr) * nc);
    float hp_arr[16], inv_hp[16], sqrt_inv_hp[16];
    for (int f = 0; f < 16; ++f) {
        hp_arr[f] = opt.kernel_power ? std::max(.02f, opt.kernel_power[f]) : 1.0f;
        inv_hp[f] = 1.0f / hp_arr[f];
        sqrt_inv_hp[f] = std::sqrt(inv_hp[f]);
    }
    const bool avx512 = heraw_cache::use_avx512();
    (void)avx512;
    for (int checker = 0; checker < 4; ++checker)
        run(nr * nc, execution, [&](int first, int last) {
            std::vector<float> input, a, b, neff, ci, ci_w, hsum, ca, cb, output;
            HalfTileTls tile_tls;
            for (int ti = first; ti < last; ++ti) {
                const int tr = ti / nc, tc = ti % nc;
                if ((tr % 2) * 2 + tc % 2 != checker) continue;
                StageStats local_stat{};
                const int r0 = tr * tile, c0 = tc * tile;
                const int th = std::min(tile, h - r0), tw = std::min(tile, w - c0);
                const int bh = (th + 3) / 4 + 4, bw = (tw + 3) / 4 + 4;
                const int ph = bh * 4, pw = bw * 4;
                auto cost_start=std::chrono::steady_clock::now();
                auto cost_mark=[&](size_t phase) {
                    const auto now=std::chrono::steady_clock::now();
                    local_stat.worker_seconds[phase]+=std::chrono::duration<double>(now-cost_start).count();
                    cost_start=now;
                };
                const std::size_t pixels = std::size_t(ph) * pw;
                input.resize(pixels * 3);
                a.resize(independent ? input.size() : 0);
                b.resize(a.size());
                neff.resize(pixels);
                std::size_t fill_scratch=0;
                std::array<float, 3> scales{};
                const float inv_pixels = 1.0f / float(pixels);
                for (int r = 0; r < ph; ++r) {
                    const int y = clamp(r0 + r - 8, h);
                    const float* rgb_row = rgb + std::size_t(y) * w * 3;
                    for (int c = 0; c < pw; ++c) {
                        const int x = clamp(c0 + c - 8, w);
                        const auto p = std::size_t(r) * pw + c;
                        for (int k = 0; k < 3; ++k) {
                            const float val = rgb_row[std::size_t(x) * 3 + k];
                            input[p * 3 + k] = val;
                            scales[k] += noise.variance(val) * inv_pixels;
                        }
                        if constexpr (PixelHalfFill<Fill>)
                            fill(y, x, independent?a.data()+p*3:nullptr, independent?b.data()+p*3:nullptr, neff[p]);
                    }
                }
                if constexpr (TileHalfFillTls<Fill>)
                    fill_scratch=fill(r0-8,c0-8,ph,pw,a.data(),b.data(),neff.data(),&tile_tls);
                else if constexpr (TileHalfFill<Fill>)
                    fill_scratch=fill(r0-8,c0-8,ph,pw,a.data(),b.data(),neff.data());
                for (float& s : scales) s = std::sqrt(std::max(1e-12f, s));
                cost_mark(0);
                const auto basis = klt_basis(input, scales);
                std::array<float,9> whitened_basis;
                for(int j=0;j<3;++j) for(int k=0;k<3;++k)
                    whitened_basis[j*3+k]=basis[j*3+k]/scales[j];
                const bool spectrum=independent && opt.phase_balanced;
                ci.resize(input.size());
                ca.resize(spectrum ? input.size() : 0);
                cb.resize(ca.size());
                const float wb00 = whitened_basis[0], wb01 = whitened_basis[1], wb02 = whitened_basis[2];
                const float wb10 = whitened_basis[3], wb11 = whitened_basis[4], wb12 = whitened_basis[5];
                const float wb20 = whitened_basis[6], wb21 = whitened_basis[7], wb22 = whitened_basis[8];
                auto forward = [&](const std::vector<float>& src, std::vector<float>& dst) {
                    if (bh <= 0 || bw <= 0) return;
                    const std::size_t need = std::size_t(bh) * bw * 48;
                    if (dst.size() < need) dst.resize(need);
                    const float* sp = src.data();
                    for (int by = 0; by < bh; ++by) for (int bx = 0; bx < bw; ++bx) {
                        float blk0[16], blk1[16], blk2[16];
                        for (int y = 0; y < 4; ++y) {
                            const float* srow = sp + (std::size_t(by * 4 + y) * pw + bx * 4) * 3;
                            for (int x = 0; x < 4; ++x) {
                                const float s0 = srow[x * 3 + 0], s1 = srow[x * 3 + 1], s2 = srow[x * 3 + 2];
                                const int idx = y * 4 + x;
                                blk0[idx] = wb00 * s0 + wb10 * s1 + wb20 * s2;
                                blk1[idx] = wb01 * s0 + wb11 * s1 + wb21 * s2;
                                blk2[idx] = wb02 * s0 + wb12 * s1 + wb22 * s2;
                            }
                        }
                        transform4(blk0);
                        transform4(blk1);
                        transform4(blk2);
                        float* dp = dst.data() + (std::size_t(by) * bw + bx) * 48;
                        for (int i = 0; i < 16; ++i) {
                            dp[i] = blk0[i];
                            dp[16 + i] = blk1[i];
                            dp[32 + i] = blk2[i];
                        }
                    }
                };
                forward(input, ci);
                if (spectrum) { forward(a, ca); forward(b, cb); }
                const std::size_t n_blocks = std::size_t(bh) * bw;
                ci_w.resize(n_blocks * 16);
#if HERAW_AVX512_ENABLED
                if (avx512) {
                    detail::scale_ci_w_avx512(ci.data(), sqrt_inv_hp, ci_w.data(), n_blocks);
                } else
#endif
                {
                    for (std::size_t bi = 0; bi < n_blocks; ++bi) {
                        const float* c0_ptr = ci.data() + bi * 48;
                        float* cw_ptr = ci_w.data() + bi * 16;
                        for (int f = 0; f < 16; ++f) cw_ptr[f] = c0_ptr[f] * sqrt_inv_hp[f];
                    }
                }
                cost_mark(1);
                output.resize(std::size_t(th) * tw * 3);
                const std::size_t row_stride48 = std::size_t(bw) * 48;
                hsum.resize(3 * row_stride48);
                float* hsum_base = hsum.data();
                auto compute_hsum_row = [&](int r_blk, float* dst_row) {
                    const float* row_ci = ci.data() + std::size_t(r_blk) * row_stride48;
#if HERAW_AVX512_ENABLED
                    if (avx512) {
                        detail::compute_hsum_row_avx512(row_ci, dst_row, bw);
                        return;
                    }
#endif
                    for (int bx = 1; bx < bw - 1; ++bx) {
                        const float* p0 = row_ci + std::size_t(bx - 1) * 48;
                        const float* p1 = p0 + 48;
                        const float* p2 = p1 + 48;
                        float* d = dst_row + std::size_t(bx) * 48;
#if defined(__aarch64__)
                        for (int kf = 0; kf < 48; kf += 4) {
                            const float32x4_t v0 = vld1q_f32(p0 + kf);
                            const float32x4_t v1 = vld1q_f32(p1 + kf);
                            const float32x4_t v2 = vld1q_f32(p2 + kf);
                            vst1q_f32(d + kf, vfmaq_f32(vfmaq_f32(vmulq_f32(v0, v0), v1, v1), v2, v2));
                        }
#elif defined(__AVX2__)
                        for (int kf = 0; kf < 48; kf += 8) {
                            const __m256 v0 = _mm256_loadu_ps(p0 + kf);
                            const __m256 v1 = _mm256_loadu_ps(p1 + kf);
                            const __m256 v2 = _mm256_loadu_ps(p2 + kf);
                            _mm256_storeu_ps(d + kf, _mm256_fmadd_ps(v2, v2, _mm256_fmadd_ps(v1, v1, _mm256_mul_ps(v0, v0))));
                        }
#else
                        for (int kf = 0; kf < 48; ++kf)
                            d[kf] = p0[kf] * p0[kf] + p1[kf] * p1[kf] + p2[kf] * p2[kf];
#endif
                    }
                };
                if (bh >= 5 && bw >= 5) {
                    compute_hsum_row(1, hsum_base + (1 % 3) * row_stride48);
                    compute_hsum_row(2, hsum_base + (2 % 3) * row_stride48);
                }
                for (int by = 2; by < bh - 2; ++by) {
                    compute_hsum_row(by + 1, hsum_base + ((by + 1) % 3) * row_stride48);
                    const float* hs0 = hsum_base + ((by - 1) % 3) * row_stride48;
                    const float* hs1 = hsum_base + (by % 3) * row_stride48;
                    const float* hs2 = hsum_base + ((by + 1) % 3) * row_stride48;
                    for (int bx = 2; bx < bw - 2; ++bx) {
                    const auto block_index = std::size_t(by) * bw + bx;
                    float count = std::numeric_limits<float>::max(), gate = 1;
                    if (!opt.effective_count && !opt.static_weight) {
                        for (int y = 0; y < 4; ++y) {
                            const float* np = neff.data() + std::size_t(by * 4 + y) * pw + bx * 4;
                            count = std::min(count, std::min(std::min(np[0], np[1]), std::min(np[2], np[3])));
                        }
                    } else {
                        for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                            const auto p = std::size_t(by * 4 + y) * pw + bx * 4 + x;
                            count = std::min(count, neff[p]);
                            const auto global = std::size_t(clamp(r0 + by * 4 + y - 8, h)) * w +
                                                clamp(c0 + bx * 4 + x - 8, w);
                            if (opt.effective_count) count = std::min(count, opt.effective_count[global]);
                            if (opt.static_weight) gate = std::min(gate, clamp01(opt.static_weight[global]));
                        }
                    }
                    const bool ensemble = independent && opt.phase_balanced && count >= 5 && gate >= .7f;
                    const float analytic = 1 / std::max(1.0f, count);
                    std::pair<float, std::size_t> top8[8];
                    bool use_nonlocal = false;
                    int central = -1;
                    if (count >= 2) {
                        const float max_inf = std::numeric_limits<float>::infinity();
                        const float nl_limit = 64.0f * analytic;
                        for (int m = 0; m < 8; ++m) top8[m] = {max_inf, std::numeric_limits<std::size_t>::max()};
                        int valid_found = 0;
                        {
                        const float* cw_ref = ci_w.data() + block_index * 16;
#if defined(__aarch64__)
                        const float32x4_t ref0 = vld1q_f32(cw_ref + 0);
                        const float32x4_t ref1 = vld1q_f32(cw_ref + 4);
                        const float32x4_t ref2 = vld1q_f32(cw_ref + 8);
                        const float32x4_t ref3 = vld1q_f32(cw_ref + 12);
#elif defined(__AVX2__)
                        const __m128 ref0_128 = _mm_loadu_ps(cw_ref + 0);
                        const __m128 ref1_128 = _mm_loadu_ps(cw_ref + 4);
                        const __m256 ref23_256 = _mm256_loadu_ps(cw_ref + 8);
#endif
                        int rem = 25;
                        for (int dy = -2; dy <= 2 && valid_found + rem >= 8; ++dy) {
                            for (int dx = -2; dx <= 2; ++dx) {
                                --rem;
                                const auto j = std::size_t(by + dy) * bw + bx + dx;
                                const float* cw_j = ci_w.data() + j * 16;
                                const float cutoff = std::min(nl_limit, top8[7].first);
                                float distance = 0.0f;
#if defined(__aarch64__)
                                const float32x4_t d0 = vsubq_f32(vld1q_f32(cw_j + 0), ref0);
                                distance = vaddvq_f32(vmulq_f32(d0, d0));
                                if (distance > cutoff) { if (valid_found + rem < 8) break; continue; }
                                const float32x4_t d1 = vsubq_f32(vld1q_f32(cw_j + 4), ref1);
                                const float32x4_t d2 = vsubq_f32(vld1q_f32(cw_j + 8), ref2);
                                const float32x4_t d3 = vsubq_f32(vld1q_f32(cw_j + 12), ref3);
                                const float32x4_t acc = vfmaq_f32(vfmaq_f32(vmulq_f32(d1, d1), d2, d2), d3, d3);
                                distance += vaddvq_f32(acc);
#elif defined(__AVX2__)
                                const __m128 d0 = _mm_sub_ps(_mm_loadu_ps(cw_j + 0), ref0_128);
                                __m128 sq0 = _mm_mul_ps(d0, d0);
                                sq0 = _mm_hadd_ps(sq0, sq0);
                                sq0 = _mm_hadd_ps(sq0, sq0);
                                distance = _mm_cvtss_f32(sq0);
                                if (distance > cutoff) { if (valid_found + rem < 8) break; continue; }
                                const __m128 d1 = _mm_sub_ps(_mm_loadu_ps(cw_j + 4), ref1_128);
                                const __m256 d23 = _mm256_sub_ps(_mm256_loadu_ps(cw_j + 8), ref23_256);
                                const __m256 sq23 = _mm256_mul_ps(d23, d23);
                                __m128 sum128 = _mm_fmadd_ps(d1, d1,
                                    _mm_add_ps(_mm256_castps256_ps128(sq23), _mm256_extractf128_ps(sq23, 1)));
                                sum128 = _mm_hadd_ps(sum128, sum128);
                                sum128 = _mm_hadd_ps(sum128, sum128);
                                distance += _mm_cvtss_f32(sum128);
#else
                                const float d0 = cw_j[0] - cw_ref[0];
                                distance = d0 * d0;
                                if (distance > cutoff) { if (valid_found + rem < 8) break; continue; }
                                for (int f = 1; f < 4; ++f) {
                                    const float d = cw_j[f] - cw_ref[f];
                                    distance += d * d;
                                }
                                if (distance > cutoff) { if (valid_found + rem < 8) break; continue; }
                                for (int f = 4; f < 16; ++f) {
                                    const float d = cw_j[f] - cw_ref[f];
                                    distance += d * d;
                                }
#endif
                                if (distance <= nl_limit) ++valid_found;
                                if (distance < cutoff ||
                                    (distance == cutoff && j < top8[7].second)) {
                                    int pos = 7;
                                    while (pos > 0 && (distance < top8[pos - 1].first ||
                                           (distance == top8[pos - 1].first && j < top8[pos - 1].second))) {
                                        top8[pos] = top8[pos - 1];
                                        --pos;
                                    }
                                    top8[pos] = {distance, j};
                                }
                                if (valid_found + rem < 8) break;
                            }
                        }
                        }
                        use_nonlocal = (top8[7].first <= nl_limit);
                        if (use_nonlocal) {
                            for (int j = 0; j < 8; ++j)
                                if (top8[j].second == block_index) { central = j; break; }
                        }
                    }
                    float channels[3][16];
                    const std::size_t bx48 = std::size_t(bx) * 48;
                    for (int k = 0; k < 3; ++k) {
                        float filtered[16];
                        if (ensemble) {
                            for (int f = 0; f < 16; ++f) {
                                const auto idx = block_index * 48 + k * 16 + f;
                                const float hp = hp_arr[f];
                                double signal = 0, nv = 0;
                                for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                                    const auto j = (std::size_t(by + dy) * bw + bx + dx) * 48 + k * 16 + f;
                                    const double difference = ca[j] - cb[j];
                                    nv += .25 * difference * difference;
                                    signal += double(ca[j]) * cb[j];
                                }
                                nv = (nv * inv_hp[f] + 4 * analytic) / 13;
                                signal = std::max(0.0, signal / (9 * double(hp)));
                                const float gain = f == 0 ? 1 : float(signal / (signal + nv + 1e-20));
                                filtered[f] = ci[idx] * (1 - strength * gate * (1 - gain));
                                if (f) {
                                    local_stat.noise_variance += nv * hp * scales[k] * scales[k];
                                    local_stat.signal_power += signal * hp * scales[k] * scales[k];
                                    ++local_stat.samples;
                                }
                            }
                        } else {
                            const float* s0 = hs0 + bx48 + k * 16;
                            const float* s1 = hs1 + bx48 + k * 16;
                            const float* s2 = hs2 + bx48 + k * 16;
                            const float* ci_p = ci.data() + block_index * 48 + k * 16;
                            filtered[0] = ci_p[0];
                            const float sk2 = scales[k] * scales[k];
                            const float sg = strength * gate;
                            double sp_sum = 0;
                            for (int f = 1; f < 16; ++f) {
                                const float sig_sq = s0[f] + s1[f] + s2[f];
                                const double signal = std::max(0.0, double(sig_sq) * (1.0 / 9.0) * inv_hp[f] - analytic);
                                const float gain = float(signal / (signal + analytic + 1e-20));
                                filtered[f] = ci_p[f] * (1.0f - sg * (1.0f - gain));
                                sp_sum += signal * hp_arr[f];
                            }
                            local_stat.signal_power += sp_sum * sk2;
                            for (int f = 1; f < 16; ++f)
                                local_stat.noise_variance += double(analytic) * hp_arr[f] * sk2;
                            local_stat.samples += 15;
                        }
                        if (use_nonlocal && central >= 0) {
                            constexpr int freqs[4] = {0, 1, 4, 5};
                            float g4[8][4];
                            for (int j = 0; j < 8; ++j) {
                                const float* cp = ci.data() + top8[j].second * 48 + k * 16;
                                g4[j][0] = cp[0]; g4[j][1] = cp[1]; g4[j][2] = cp[4]; g4[j][3] = cp[5];
                            }
#if defined(__aarch64__)
                            auto h8_4_simd = [](float32x4_t& x0, float32x4_t& x1, float32x4_t& x2, float32x4_t& x3,
                                                float32x4_t& x4, float32x4_t& x5, float32x4_t& x6, float32x4_t& x7) {
                                const float32x4_t s = vdupq_n_f32(0.25f * std::numbers::sqrt2_v<float>);
                                const float32x4_t u0 = vaddq_f32(x0, x1), v0 = vsubq_f32(x0, x1);
                                const float32x4_t u1 = vaddq_f32(x2, x3), v1 = vsubq_f32(x2, x3);
                                const float32x4_t u2 = vaddq_f32(x4, x5), v2 = vsubq_f32(x4, x5);
                                const float32x4_t u3 = vaddq_f32(x6, x7), v3 = vsubq_f32(x6, x7);
                                const float32x4_t b0 = vaddq_f32(u0, u1), b1 = vaddq_f32(v0, v1), b2 = vsubq_f32(u0, u1), b3 = vsubq_f32(v0, v1);
                                const float32x4_t b4 = vaddq_f32(u2, u3), b5 = vaddq_f32(v2, v3), b6 = vsubq_f32(u2, u3), b7 = vsubq_f32(v2, v3);
                                x0 = vmulq_f32(vaddq_f32(b0, b4), s); x1 = vmulq_f32(vaddq_f32(b1, b5), s);
                                x2 = vmulq_f32(vaddq_f32(b2, b6), s); x3 = vmulq_f32(vaddq_f32(b3, b7), s);
                                x4 = vmulq_f32(vsubq_f32(b0, b4), s); x5 = vmulq_f32(vsubq_f32(b1, b5), s);
                                x6 = vmulq_f32(vsubq_f32(b2, b6), s); x7 = vmulq_f32(vsubq_f32(b3, b7), s);
                            };
                            float32x4_t r[8] = {
                                vld1q_f32(g4[0]), vld1q_f32(g4[1]), vld1q_f32(g4[2]), vld1q_f32(g4[3]),
                                vld1q_f32(g4[4]), vld1q_f32(g4[5]), vld1q_f32(g4[6]), vld1q_f32(g4[7])
                            };
                            h8_4_simd(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                            const float ahp4[4] = {analytic * hp_arr[0], analytic * hp_arr[1],
                                                   analytic * hp_arr[4], analytic * hp_arr[5]};
                            const float32x4_t ahp_v = vld1q_f32(ahp4);
                            const float32x4_t eps_v = vdupq_n_f32(1e-20f), one_v = vdupq_n_f32(1.0f), zero_v = vdupq_n_f32(0.0f);
                            for (int j = 1; j < 8; ++j) {
                                const float32x4_t pw_v = vaddq_f32(vmulq_f32(r[j], r[j]), eps_v);
                                r[j] = vmulq_f32(r[j], vmaxq_f32(zero_v, vsubq_f32(one_v, vdivq_f32(ahp_v, pw_v))));
                            }
                            h8_4_simd(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                            float c_out[4];
                            vst1q_f32(c_out, r[central]);
                            const float blend = .25f * strength * gate;
                            for (int l = 0; l < 4; ++l) {
                                const int f = freqs[l];
                                filtered[f] = (1.0f - blend) * filtered[f] + blend * c_out[l];
                            }
#elif defined(__AVX2__)
                            auto h8_4_simd = [](__m128& x0, __m128& x1, __m128& x2, __m128& x3,
                                                __m128& x4, __m128& x5, __m128& x6, __m128& x7) {
                                const __m128 s = _mm_set1_ps(0.25f * std::numbers::sqrt2_v<float>);
                                const __m128 u0 = _mm_add_ps(x0, x1), v0 = _mm_sub_ps(x0, x1);
                                const __m128 u1 = _mm_add_ps(x2, x3), v1 = _mm_sub_ps(x2, x3);
                                const __m128 u2 = _mm_add_ps(x4, x5), v2 = _mm_sub_ps(x4, x5);
                                const __m128 u3 = _mm_add_ps(x6, x7), v3 = _mm_sub_ps(x6, x7);
                                const __m128 b0 = _mm_add_ps(u0, u1), b1 = _mm_add_ps(v0, v1), b2 = _mm_sub_ps(u0, u1), b3 = _mm_sub_ps(v0, v1);
                                const __m128 b4 = _mm_add_ps(u2, u3), b5 = _mm_add_ps(v2, v3), b6 = _mm_sub_ps(u2, u3), b7 = _mm_sub_ps(v2, v3);
                                x0 = _mm_mul_ps(_mm_add_ps(b0, b4), s); x1 = _mm_mul_ps(_mm_add_ps(b1, b5), s);
                                x2 = _mm_mul_ps(_mm_add_ps(b2, b6), s); x3 = _mm_mul_ps(_mm_add_ps(b3, b7), s);
                                x4 = _mm_mul_ps(_mm_sub_ps(b0, b4), s); x5 = _mm_mul_ps(_mm_sub_ps(b1, b5), s);
                                x6 = _mm_mul_ps(_mm_sub_ps(b2, b6), s); x7 = _mm_mul_ps(_mm_sub_ps(b3, b7), s);
                            };
                            __m128 r[8] = {
                                _mm_loadu_ps(g4[0]), _mm_loadu_ps(g4[1]), _mm_loadu_ps(g4[2]), _mm_loadu_ps(g4[3]),
                                _mm_loadu_ps(g4[4]), _mm_loadu_ps(g4[5]), _mm_loadu_ps(g4[6]), _mm_loadu_ps(g4[7])
                            };
                            h8_4_simd(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                            const __m128 ahp_v = _mm_setr_ps(analytic * hp_arr[0], analytic * hp_arr[1],
                                                             analytic * hp_arr[4], analytic * hp_arr[5]);
                            const __m128 eps_v = _mm_set1_ps(1e-20f), one_v = _mm_set1_ps(1.0f), zero_v = _mm_setzero_ps();
                            for (int j = 1; j < 8; ++j) {
                                const __m128 pw_v = _mm_add_ps(_mm_mul_ps(r[j], r[j]), eps_v);
                                r[j] = _mm_mul_ps(r[j], _mm_max_ps(zero_v, _mm_sub_ps(one_v, _mm_div_ps(ahp_v, pw_v))));
                            }
                            h8_4_simd(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                            float c_out[4];
                            _mm_storeu_ps(c_out, r[central]);
                            const float blend = .25f * strength * gate;
                            for (int l = 0; l < 4; ++l) {
                                const int f = freqs[l];
                                filtered[f] = (1.0f - blend) * filtered[f] + blend * c_out[l];
                            }
#else
                            auto h8_4 = [](float (&x)[8][4]) {
                                constexpr float s = 0.25f * std::numbers::sqrt2_v<float>;
                                for (int l = 0; l < 4; ++l) {
                                    const float u0 = x[0][l] + x[1][l], v0 = x[0][l] - x[1][l];
                                    const float u1 = x[2][l] + x[3][l], v1 = x[2][l] - x[3][l];
                                    const float u2 = x[4][l] + x[5][l], v2 = x[4][l] - x[5][l];
                                    const float u3 = x[6][l] + x[7][l], v3 = x[6][l] - x[7][l];
                                    const float b0 = u0 + u1, b1 = v0 + v1, b2 = u0 - u1, b3 = v0 - v1;
                                    const float b4 = u2 + u3, b5 = v2 + v3, b6 = u2 - u3, b7 = v2 - v3;
                                    x[0][l] = (b0 + b4) * s; x[1][l] = (b1 + b5) * s;
                                    x[2][l] = (b2 + b6) * s; x[3][l] = (b3 + b7) * s;
                                    x[4][l] = (b0 - b4) * s; x[5][l] = (b1 - b5) * s;
                                    x[6][l] = (b2 - b6) * s; x[7][l] = (b3 - b7) * s;
                                }
                            };
                            h8_4(g4);
                            const float ahp4[4] = {analytic * hp_arr[0], analytic * hp_arr[1],
                                                   analytic * hp_arr[4], analytic * hp_arr[5]};
                            for (int j = 1; j < 8; ++j) {
                                for (int l = 0; l < 4; ++l) {
                                    const float power = g4[j][l] * g4[j][l];
                                    g4[j][l] *= std::max(0.0f, 1.0f - ahp4[l] / (power + 1e-20f));
                                }
                            }
                            h8_4(g4);
                            const float blend = .25f * strength * gate;
                            for (int l = 0; l < 4; ++l) {
                                const int f = freqs[l];
                                filtered[f] = (1.0f - blend) * filtered[f] + blend * g4[central][l];
                            }
#endif
                        }
                        transform4(filtered);
                        std::copy_n(filtered, 16, channels[k]);
                    }
                    const float bs00 = basis[0] * scales[0], bs01 = basis[1] * scales[0], bs02 = basis[2] * scales[0];
                    const float bs10 = basis[3] * scales[1], bs11 = basis[4] * scales[1], bs12 = basis[5] * scales[1];
                    const float bs20 = basis[6] * scales[2], bs21 = basis[7] * scales[2], bs22 = basis[8] * scales[2];
                    for (int y = 0; y < 4; ++y) {
                        const int ly = by * 4 + y - 8;
                        if (ly >= th) continue;
                        for (int x = 0; x < 4; ++x) {
                            const int lx = bx * 4 + x - 8;
                            if (lx >= tw) continue;
                            const int idx = y * 4 + x;
                            const float c0_v = channels[0][idx], c1_v = channels[1][idx], c2_v = channels[2][idx];
                            const float v0 = bs00 * c0_v + bs01 * c1_v + bs02 * c2_v;
                            const float v1 = bs10 * c0_v + bs11 * c1_v + bs12 * c2_v;
                            const float v2 = bs20 * c0_v + bs21 * c1_v + bs22 * c2_v;
                            const float* old_p = input.data() + (std::size_t(by * 4 + y) * pw + bx * 4 + x) * 3;
                            float* out_p = output.data() + (std::size_t(ly) * tw + lx) * 3;
                            out_p[0] = v0; out_p[1] = v1; out_p[2] = v2;
                            const double d0 = v0 - old_p[0], d1 = v1 - old_p[1], d2 = v2 - old_p[2];
                            local_stat.rms_update += d0 * d0 + d1 * d1 + d2 * d2;
                            if (std::fabs(d0) > 1e-9) ++local_stat.changed;
                            if (std::fabs(d1) > 1e-9) ++local_stat.changed;
                            if (std::fabs(d2) > 1e-9) ++local_stat.changed;
                        }
                    }
                    if (!ensemble) ++local_stat.rejected;
                    }
                }
                for (int r = 0; r < th; ++r)
                    std::copy_n(output.data() + std::size_t(r) * tw * 3, std::size_t(tw) * 3,
                                rgb + (std::size_t(r0 + r) * w + c0) * 3);
                local_stat.peak_scratch_bytes = fill_scratch+
                    (input.size() * 2 + ci_w.size() + a.size() + b.size() + ca.size() + cb.size() + neff.size() + output.size()) * sizeof(float);
                cost_mark(2);
                stats[ti] = local_stat;
            }
        });
    StageStats out; for (auto& s : stats) add_stats(out, s);
    out.rms_update = std::sqrt(out.rms_update / (double(h) * w * 3));
    out.noise_variance /= double(std::max<std::size_t>(1, out.samples));
    out.signal_power /= double(std::max<std::size_t>(1, out.samples));
    return out;
}
} // namespace detail

inline StageStats half_stack_denoise(float* rgb, const float* half_a, const float* half_b,
                                    int h, int w, const Noise& noise,
                                    const HalfStackOptions& options,
                                    const Execution& execution) {
    if ((half_a == nullptr) != (half_b == nullptr))
        throw std::invalid_argument("both independent half stacks required");
    if(options.fusion_eta && (options.fusion_eta_h<=0||options.fusion_eta_w<=0))
        throw std::invalid_argument("fusion eta dimensions required");
    return detail::denoise_tiles(rgb, h, w, noise, options, execution, half_a && half_b,
        [&](int y, int x, float* a, float* b, float& count) {
            const auto p = (std::size_t(y) * w + x) * 3;
            if(half_a && half_b) for (int k = 0; k < 3; ++k) {
                a[k] = half_a[p + k];
                b[k] = half_b[p + k];
            }
            count = std::max(1.0f, options.effective_frames);
            if(options.fusion_eta) {
                const float eta_scale = (h > options.fusion_eta_h * 6) ? 0.125f : 0.25f;
                const float eta=detail::sample(options.fusion_eta,options.fusion_eta_h,options.fusion_eta_w,
                    y*eta_scale,x*eta_scale);
                count=eta>0?std::min(count,std::max(1.0f,1/eta)):1;
            }
        });
}

namespace detail {
inline std::size_t reconstruct_half_tile(const Frames& raw,int h,int w,const uint8_t* cfa,
                                  const Frames& fy,const Frames& fx,const Frames& mw,
                                  const Noise& noise,const float* rgb,const HalfStackOptions& options,
                                  int y0,int x0,int th,int tw,float* a,float* b,float* count,
                                  HalfTileTls* ext_tls = nullptr) {
    const size_t pixels=size_t(th)*tw;
    const float missing=std::numeric_limits<float>::quiet_NaN();
    HalfTileTls local_tls;
    HalfTileTls& tls = ext_tls ? *ext_tls : local_tls;
    auto& values = tls.values;
    auto& gates = tls.gates;
    auto& ys = tls.ys;
    auto& xs = tls.xs;
    auto& horizontal = tls.horizontal;
    auto& filtered = tls.filtered;
    values.assign(raw.size()*pixels*3,missing);
    gates.assign(raw.size()*pixels,0);
    ys.resize(pixels);
    xs.resize(pixels);
    const size_t base_scratch=(values.size()+gates.size()+ys.size()+xs.size())*sizeof(float);
    size_t peak_scratch=base_scratch;
    const int hh = h / 2, wh = w / 2;
    const float hh_max = float(hh - 1), wh_max = float(wh - 1);
    for(size_t n=0;n<raw.size();++n) {
        int lo_y=h,lo_x=w,hi_y=-1,hi_x=-1;
        size_t active=0;
        const float* mw_p = mw.empty() ? nullptr : mw[n].data();
        const float* fy_p = fy.empty() ? nullptr : fy[n].data();
        const float* fx_p = fx.empty() ? nullptr : fx[n].data();
        for(int r=0;r<th;++r) {
            const int y=clamp(y0+r,2*h);
            const float qy = std::max(0.0f, std::min(hh_max, .25f * y));
            const int ry0 = int(qy), ry1 = std::min(ry0 + 1, hh - 1);
            const float ty = qy - ry0;
            for(int c=0;c<tw;++c) {
                const size_t i=size_t(r)*tw+c;
                const int x=clamp(x0+c,2*w);
                const float qx = std::max(0.0f, std::min(wh_max, .25f * x));
                const int rx0 = int(qx), rx1 = std::min(rx0 + 1, wh - 1);
                const float tx = qx - rx0;
                const size_t i00 = size_t(ry0) * wh + rx0, i01 = size_t(ry0) * wh + rx1;
                const size_t i10 = size_t(ry1) * wh + rx0, i11 = size_t(ry1) * wh + rx1;
                const float weight = mw_p ? clamp01((1 - ty) * ((1 - tx) * mw_p[i00] + tx * mw_p[i01]) +
                                                    ty * ((1 - tx) * mw_p[i10] + tx * mw_p[i11])) : 1.0f;
                if(weight<=.01f) continue;
                const float dy = fy_p ? ((1 - ty) * ((1 - tx) * fy_p[i00] + tx * fy_p[i01]) +
                                         ty * ((1 - tx) * fy_p[i10] + tx * fy_p[i11])) : 0.0f;
                const float dx = fx_p ? ((1 - ty) * ((1 - tx) * fx_p[i00] + tx * fx_p[i01]) +
                                         ty * ((1 - tx) * fx_p[i10] + tx * fx_p[i11])) : 0.0f;
                const float yy=.5f*y+2*dy;
                const float xx=.5f*x+2*dx;
                if(!inside(yy,xx,h,w)) continue;
                gates[n*pixels+i]=weight;ys[i]=yy;xs[i]=xx;++active;
                const int iy=int(std::floor(yy)),ix=int(std::floor(xx));
                lo_y=std::min(lo_y,iy);lo_x=std::min(lo_x,ix);
                hi_y=std::max(hi_y,std::min(h-1,iy+1));hi_x=std::max(hi_x,std::min(w-1,ix+1));
            }
        }
        if(!active) continue;
        const int fh=hi_y-lo_y+1,fw=hi_x-lo_x+1;
        filtered.clear();
        // A radius-three tent is bilinear interpolation of a separable
        // integer [1,2,3,2,1] convolution. Dense local warps reuse those sums.
        if(size_t(fh)*fw*2<=active) {
            const int top=std::max(0,lo_y-2),bottom=std::min(h-1,hi_y+2);
            horizontal.assign(size_t(bottom-top+1)*fw*6,0);
            filtered.assign(size_t(fh)*fw*6,0);
            peak_scratch=std::max(peak_scratch,base_scratch+(filtered.size()+horizontal.size())*sizeof(float));
            for(int y=top;y<=bottom;++y) {
                const uint8_t* rcfa = cfa + (y % 6) * 6;
                const float* rptr = raw[n].data() + size_t(y) * w;
                for(int x=lo_x;x<=hi_x;++x) {
                    float* dst=horizontal.data()+(size_t(y-top)*fw+x-lo_x)*6;
                    for(int dx=-2;dx<=2;++dx) {
                        const int xx=x+dx;
                        if(xx<0||xx>=w) continue;
                        const float v=rptr[xx];
                        if(!std::isfinite(v)||!noise.unsaturated(n,v)) continue;
                        const int ch=rcfa[xx%6];
                        const float k=float(3-std::abs(dx));
                        dst[ch]+=k*v;dst[ch+3]+=k;
                    }
                }
            }
            for(int y=lo_y;y<=hi_y;++y) for(int x=0;x<fw;++x) {
                float* dst=filtered.data()+(size_t(y-lo_y)*fw+x)*6;
                for(int dy=-2;dy<=2;++dy) {
                    const int yy=y+dy;
                    if(yy<top||yy>bottom) continue;
                    const float* src=horizontal.data()+(size_t(yy-top)*fw+x)*6;
                    const float k=float(3-std::abs(dy));
                    for(int ch=0;ch<6;++ch) dst[ch]+=k*src[ch];
                }
            }
        }
        for(size_t i=0;i<pixels;++i) {
            if(gates[n*pixels+i]<=0) continue;
            const float yy=ys[i],xx=xs[i];
            float v[3]={},den[3]={};
            if(!filtered.empty()) {
                const float sy = std::max(0.0f, std::min(float(fh - 1), yy - lo_y));
                const float sx = std::max(0.0f, std::min(float(fw - 1), xx - lo_x));
                const int sr = int(sy), sc = int(sx);
                const int sr1 = std::min(sr + 1, fh - 1), sc1 = std::min(sc + 1, fw - 1);
                const float sty = sy - sr, stx = sx - sc;
                const float* p00 = filtered.data() + (size_t(sr) * fw + sc) * 6;
                const float* p01 = filtered.data() + (size_t(sr) * fw + sc1) * 6;
                const float* p10 = filtered.data() + (size_t(sr1) * fw + sc) * 6;
                const float* p11 = filtered.data() + (size_t(sr1) * fw + sc1) * 6;
                for(int ch=0;ch<3;++ch) {
                    v[ch]=(1-sty)*((1-stx)*p00[ch]+stx*p01[ch])+sty*((1-stx)*p10[ch]+stx*p11[ch]);
                    den[ch]=(1-sty)*((1-stx)*p00[ch+3]+stx*p01[ch+3])+sty*((1-stx)*p10[ch+3]+stx*p11[ch+3]);
                }
            } else {
                const int iy=int(std::floor(yy)),ix=int(std::floor(xx));
                for(int r=std::max(0,iy-2);r<=std::min(h-1,iy+3);++r) {
                    const uint8_t* rcfa = cfa + (r % 6) * 6;
                    const float ky = std::max(0.0f, 3 - std::fabs(r - yy));
                    for(int c=std::max(0,ix-2);c<=std::min(w-1,ix+3);++c) {
                        const int ch=rcfa[c%6];
                        const float k=ky*std::max(0.0f,3-std::fabs(c-xx));
                        const float value=raw[n][size_t(r)*w+c];
                        if(std::isfinite(value)&&noise.unsaturated(n,value)) {v[ch]+=k*value;den[ch]+=k;}
                    }
                }
            }
            for(int ch=0;ch<3;++ch) if(den[ch]>0) values[(n*pixels+i)*3+ch]=v[ch]/den[ch];
        }
    }
    for(int r=0;r<th;++r) for(int c=0;c<tw;++c) {
        const size_t i=size_t(r)*tw+c;
        float sums[2][3]={},weights[2][3]={},total=0,squared=0;
        int contributed[2]={};
        for(size_t n=0;n<raw.size();++n) {
            const float weight=gates[n*pixels+i];
            if(weight<=0) continue;
            const int half=int(n%2);
            bool valid=true;float precision=0;
            for(int ch=0;ch<3;++ch) {
                const float v=values[(n*pixels+i)*3+ch];
                if(std::isfinite(v)) {
                    const float optimal=weight/noise.frame_variance(n,v);
                    sums[half][ch]+=optimal*v;weights[half][ch]+=optimal;
                    if(ch==1) precision=optimal;
                } else valid=false;
            }
            if(valid) {total+=precision;squared+=precision*precision;++contributed[half];}
        }
        const size_t global=size_t(clamp(y0+r,2*h))*(2*w)+clamp(x0+c,2*w);
        for(int ch=0;ch<3;++ch) {
            a[i*3+ch]=weights[0][ch]>0?sums[0][ch]/weights[0][ch]:rgb[global*3+ch];
            b[i*3+ch]=weights[1][ch]>0?sums[1][ch]/weights[1][ch]:rgb[global*3+ch];
        }
        count[i]=squared>0?total*total/squared:1;
        // Re-evaluate the original accumulation near hard N_eff gates, where
        // equivalent separable arithmetic could change a discrete decision.
        if(std::fabs(count[i]-2)<2e-5f || (options.phase_balanced&&std::fabs(count[i]-5)<5e-5f)) {
            total=0;squared=0;
            const int y=clamp(y0+r,2*h),x=clamp(x0+c,2*w);
            for(size_t n=0;n<raw.size();++n) {
                if(gates[n*pixels+i]<=0) continue;
                const float* v=values.data()+(n*pixels+i)*3;
                if(!std::isfinite(v[0])||!std::isfinite(v[1])||!std::isfinite(v[2])) continue;
                const float yy=.5f*y+2*field(fy,n,h/2,w/2,.25f*y,.25f*x);
                const float xx=.5f*x+2*field(fx,n,h/2,w/2,.25f*y,.25f*x);
                const float value=raw_color(raw[n],h,w,cfa,yy,xx,1,&noise,n);
                const float precision=gates[n*pixels+i]/noise.frame_variance(n,value);
                total+=precision;squared+=precision*precision;
            }
            count[i]=squared>0?total*total/squared:1;
        }
        if(contributed[0]<2||contributed[1]<2) count[i]=std::min(count[i],4.0f);
        if(options.effective_frames>0) count[i]=std::min(count[i],options.effective_frames);
    }
    return peak_scratch;
}
} // namespace detail

inline StageStats half_stack_denoise(const Frames& raw, int h, int w,
                                    const uint8_t* cfa, const Frames& fy,
                                    const Frames& fx, const Frames& mw, const Noise& noise,
                                    float* rgb, const HalfStackOptions& options,
                                    const Execution& execution) {
    detail::validate(raw, h, w, cfa, fy, fx, mw);
    if (!cfa) throw std::invalid_argument("CFA required");
    return detail::denoise_tiles(rgb, 2 * h, 2 * w, noise, options, execution, raw.size() >= 2,
        [&](int y0,int x0,int th,int tw,float* a,float* b,float* count,detail::HalfTileTls* tls) {
            return detail::reconstruct_half_tile(raw,h,w,cfa,fy,fx,mw,noise,rgb,options,y0,x0,th,tw,a,b,count,tls);
        });
}

inline std::array<float, 16> kernel_power_from_covariance(float xx, float xy,
                                                        float yy, float floor) {
    if (!std::isfinite(xx) || !std::isfinite(xy) || !std::isfinite(yy) ||
        !std::isfinite(floor) || xx < 0 || yy < 0 ||
        double(xx) * yy < double(xy) * xy || floor < 0 || floor > 1)
        throw std::invalid_argument("finite positive-semidefinite covariance required");
    // WHT-4 natural-order rows: DC, Nyquist, quarter-cycle, quarter-cycle.
    // Real Walsh modes mix +/- Fourier frequencies. Average both signs,
    // including Nyquist, so an oblique covariance respects real symmetry.
    const double frequency[4] = {0, .5, .25, .25};
    constexpr double four_pi_squared = 4.0 * std::numbers::pi_v<double> * std::numbers::pi_v<double>;
    std::array<float, 16> result{};
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
        double power = 0;
        for (int sy : {-1, 1}) for (int sx : {-1, 1}) {
            const double fx = sx * frequency[c], fy = sy * frequency[r];
            const double quadratic = std::max(0.0, xx * fx * fx + 2 * xy * fx * fy + yy * fy * fy);
            power += .25 * std::exp(-four_pi_squared * quadratic);
        }
        result[r * 4 + c] = std::max(floor, float(power));
    }
    result[0] = 1;
    return result;
}

inline std::array<float, 16> kernel_power_from_inverse_covariance(float xx, float xy,
                                                                float yy, float scale,
                                                                float floor) {
    const double determinant = double(xx) * yy - double(xy) * xy;
    if (!std::isfinite(xx) || !std::isfinite(xy) || !std::isfinite(yy) ||
        !std::isfinite(scale) || xx <= 0 || yy <= 0 || determinant <= 0 || scale <= 0)
        throw std::invalid_argument("finite positive-definite precision required");
    const double factor = double(scale) * scale / determinant;
    return kernel_power_from_covariance(float(yy * factor), float(-xy * factor),
                                        float(xx * factor), floor);
}

namespace detail {
inline bool valid_psf(const SpatialPsfZone& z) {
    return z.valid && std::isfinite(z.cx) && std::isfinite(z.cy) &&
           std::isfinite(z.sigma_major_2x) && std::isfinite(z.sigma_minor_2x) &&
           std::isfinite(z.angle) && z.cx >= 0 && z.cx <= 1 && z.cy >= 0 && z.cy <= 1 &&
           z.sigma_major_2x > 0 && z.sigma_minor_2x > 0;
}
inline std::array<double, 3> psf_covariance(std::span<const SpatialPsfZone> zones,
                                          double y, double x) {
    std::array<double, 3> result{};
    double sum = 0;
    for (const auto& z : zones) {
        const double cs = std::cos(z.angle), sn = std::sin(z.angle);
        const double major = double(z.sigma_major_2x) * z.sigma_major_2x;
        const double minor = double(z.sigma_minor_2x) * z.sigma_minor_2x;
        const std::array<double, 3> cov = {cs * cs * major + sn * sn * minor,
                                         cs * sn * (major - minor),
                                         sn * sn * major + cs * cs * minor};
        const double distance = (x - z.cx) * (x - z.cx) + (y - z.cy) * (y - z.cy);
        if (distance < 1e-16) return cov;
        const double weight = 1 / distance;
        for (int k = 0; k < 3; ++k) result[k] += weight * cov[k];
        sum += weight;
    }
    for (double& value : result) value /= sum;
    return result;
}
// Gaussian kernels on a globally anchored 16-pixel grid; interpolating
// normalized kernels gives continuous weights independent of tile partition.
struct PsfGrid {
    int y0, x0, rows, cols, radius, taps;
    std::vector<float> kernels;
    PsfGrid(int top, int left, int bottom, int right, int h, int w, int rad,
            const std::vector<SpatialPsfZone>& zones)
        : y0((top / 16) * 16), x0((left / 16) * 16),
          rows((bottom - 1 - y0) / 16 + 2), cols((right - 1 - x0) / 16 + 2),
          radius(rad), taps((2 * rad + 1) * (2 * rad + 1)),
          kernels(std::size_t(rows) * cols * taps) {
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
            const double y = std::min(1.0, double(y0 + r * 16) / std::max(1, h - 1));
            const double x = std::min(1.0, double(x0 + c * 16) / std::max(1, w - 1));
            const auto cov = psf_covariance(zones, y, x);
            // A tiny eigenvalue floor represents subpixel delta-like axes.
            const double xx = cov[0] + 1e-8, xy = cov[1], yy = cov[2] + 1e-8;
            const double determinant = std::max(1e-16, xx * yy - xy * xy);
            const std::size_t base = (std::size_t(r) * cols + c) * taps;
            double sum = 0; int t = 0;
            for (int dy = -radius; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx) {
                const double exponent = -.5 * (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / determinant;
                const float value = float(std::exp(std::min(0.0, exponent)));
                kernels[base + t++] = value; sum += value;
            }
            for (int k = 0; k < taps; ++k) kernels[base + k] /= float(sum);
        }
    }
    struct View {
        const float* p[4];
        float weight[4];
        float operator()(int k) const {
            return weight[0] * p[0][k] + weight[1] * p[1][k] +
                   weight[2] * p[2][k] + weight[3] * p[3][k];
        }
    };
    View at(int y, int x) const {
        const int r = (y - y0) / 16, c = (x - x0) / 16;
        const float ty = float(y - y0 - r * 16) / 16, tx = float(x - x0 - c * 16) / 16;
        const std::size_t base = (std::size_t(r) * cols + c) * taps;
        return {{kernels.data() + base, kernels.data() + base + taps,
                 kernels.data() + base + std::size_t(cols) * taps,
                 kernels.data() + base + std::size_t(cols + 1) * taps},
                {(1 - ty) * (1 - tx), (1 - ty) * tx, ty * (1 - tx), ty * tx}};
    }
};
} // namespace detail

inline StageStats spatial_psf_deconvolve(float* rgb, int h, int w,
                                        const std::vector<SpatialPsfZone>& input_zones,
                                        const Noise& noise, int iterations, float strength,
                                        const Execution& execution) {
    detail::shape(h, w);
    if (!rgb) throw std::invalid_argument("RGB required");
    if (!std::isfinite(strength) || !std::isfinite(noise.read_variance) ||
        !std::isfinite(noise.shot) || noise.read_variance < 0 || noise.shot < 0)
        throw std::invalid_argument("finite nonnegative noise and strength required");
    StageStats result;
    std::vector<SpatialPsfZone> zones;
    float max_sigma = 0;
    for (const auto& zone : input_zones) {
        if (detail::valid_psf(zone)) {
            zones.push_back(zone);
            max_sigma = std::max(max_sigma, std::max(zone.sigma_major_2x, zone.sigma_minor_2x));
        } else ++result.rejected;
    }
    iterations = std::max(0, std::min(2, iterations));
    strength = detail::clamp01(strength);
    if (zones.empty() || !iterations || strength == 0) return result;
    const int radius = std::max(1, int(std::ceil(std::min(12.0f, 3 * max_sigma))));
    const int halo = (2 * iterations + 1) * radius;
    const int tile = execution.tile > 0 ? std::max(16, std::min(256, execution.tile)) : 192;
    const int nr = (h + tile - 1) / tile, nc = (w + tile - 1) / tile;
    const int strip_rows = std::min(h, tile + 2 * halo);
    std::vector<float> strip(std::size_t(strip_rows) * w * 3);
    std::vector<StageStats> stats(std::size_t(nr) * nc);
    int previous_top = 0, previous_bottom = 0;
    for (int tr = 0; tr < nr; ++tr) {
        const int core_top = tr * tile, core_bottom = std::min(h, core_top + tile);
        const int strip_top = std::max(0, core_top - halo);
        const int strip_bottom = std::min(h, core_bottom + halo);
        // Preserve original rows needed by the next stripe before output writes.
        const int overlap = std::max(0, previous_bottom - strip_top);
        if (overlap)
            std::memmove(strip.data(), strip.data() + std::size_t(strip_top - previous_top) * w * 3,
                         std::size_t(overlap) * w * 3 * sizeof(float));
        for (int y = strip_top + overlap; y < strip_bottom; ++y)
            std::copy_n(rgb + std::size_t(y) * w * 3, std::size_t(w) * 3,
                        strip.data() + std::size_t(y - strip_top) * w * 3);
        previous_top = strip_top; previous_bottom = strip_bottom;
        detail::run(nc, execution, [&](int first, int last) {
            for (int tc = first; tc < last; ++tc) {
                auto& stat = stats[std::size_t(tr) * nc + tc];
                const int core_left = tc * tile, core_right = std::min(w, core_left + tile);
                const int left = std::max(0, core_left - halo), right = std::min(w, core_right + halo);
                const int top = strip_top, bottom = strip_bottom, lh = bottom - top, lw = right - left;
                const std::size_t pixels = std::size_t(lh) * lw;
                std::vector<float> original(pixels * 3), current(pixels * 3),
                                   gradient(pixels * 3), mass(pixels), norm(pixels);
                for (int y = top; y < bottom; ++y)
                    std::copy_n(strip.data() + (std::size_t(y - top) * w + left) * 3, std::size_t(lw) * 3,
                                original.data() + std::size_t(y - top) * lw * 3);
                current = original;
                const detail::PsfGrid grid(top, left, bottom, right, h, w, radius, zones);
                auto local = [&](int y, int x) { return std::size_t(y - top) * lw + x - left; };
                for (int y = top; y < bottom; ++y) for (int x = left; x < right; ++x) {
                    const auto kernel = grid.at(y, x);
                    float sum = 0; int t = 0;
                    for (int dy = -radius; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx, ++t)
                        if (y + dy >= 0 && y + dy < h && x + dx >= 0 && x + dx < w) sum += kernel(t);
                    norm[local(y, x)] = 1 / std::max(1e-20f, sum);
                }
                auto project = [&](int y, int x, const detail::PsfGrid::View& kernel, float* predicted) {
                    predicted[0] = predicted[1] = predicted[2] = 0;
                    int t = 0;
                    for (int dy = -radius; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx, ++t) {
                        const int yy = y + dy, xx = x + dx;
                        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                        const float weight = kernel(t) * norm[local(y, x)];
                        const auto p = local(yy, xx) * 3;
                        for (int k = 0; k < 3; ++k) predicted[k] += weight * current[p + k];
                    }
                };
                for (int y = core_top; y < core_bottom; ++y) for (int x = core_left; x < core_right; ++x) {
                    float prediction[3]; project(y, x, grid.at(y, x), prediction);
                    for (int k = 0; k < 3; ++k) {
                        const double residual = original[local(y, x) * 3 + k] - prediction[k];
                        stat.before += residual * residual;
                    }
                }
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    std::fill(gradient.begin(), gradient.end(), 0);
                    std::fill(mass.begin(), mass.end(), 0);
                    const int shrink = (2 * iteration + 1) * radius;
                    const int ft = top == 0 ? 0 : top + shrink, fb = bottom == h ? h : bottom - shrink;
                    const int fl = left == 0 ? 0 : left + shrink, fr = right == w ? w : right - shrink;
                    const int ut = top == 0 ? 0 : ft + radius, ub = bottom == h ? h : fb - radius;
                    const int ul = left == 0 ? 0 : fl + radius, ur = right == w ? w : fr - radius;
                    for (int y = ft; y < fb; ++y) for (int x = fl; x < fr; ++x) {
                        const auto kernel = grid.at(y, x);
                        float prediction[3]; project(y, x, kernel, prediction);
                        const auto source = local(y, x);
                        float residual[3];
                        for (int k = 0; k < 3; ++k) residual[k] = original[source * 3 + k] - prediction[k];
                        int t = 0;
                        for (int dy = -radius; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx, ++t) {
                            const int yy = y + dy, xx = x + dx;
                            if (yy < ut || yy >= ub || xx < ul || xx >= ur) continue;
                            const auto target = local(yy, xx);
                            const float weight = kernel(t) * norm[source];
                            for (int k = 0; k < 3; ++k) gradient[target * 3 + k] += weight * residual[k];
                            mass[target] += weight;
                        }
                    }
                    for (int y = ut; y < ub; ++y) for (int x = ul; x < ur; ++x) {
                        const auto p = local(y, x);
                        const int ym = std::max(top, y - 1), yp = std::min(bottom - 1, y + 1);
                        const int xm = std::max(left, x - 1), xp = std::min(right - 1, x + 1);
                        float energy = 0, variance = 0;
                        for (int k = 0; k < 3; ++k) {
                            const float gx = .5f * (original[local(y, xp) * 3 + k] - original[local(y, xm) * 3 + k]);
                            const float gy = .5f * (original[local(yp, x) * 3 + k] - original[local(ym, x) * 3 + k]);
                            energy += (gx * gx + gy * gy) / 3;
                            variance += noise.variance(original[p * 3 + k]) / 3;
                        }
                        const float gate = std::max(0.0f, energy - 2 * variance) / (energy + 8 * variance);
                        const float limit = .5f * std::sqrt(energy) + 3 * std::sqrt(variance);
                        for (int k = 0; k < 3; ++k) {
                            const float update = strength * gate * gradient[p * 3 + k] / std::max(1e-20f, mass[p]);
                            current[p * 3 + k] += std::max(-limit, std::min(limit, update));
                        }
                    }
                }
                for (int y = core_top; y < core_bottom; ++y) for (int x = core_left; x < core_right; ++x) {
                    float prediction[3]; project(y, x, grid.at(y, x), prediction);
                    const auto p = local(y, x);
                    for (int k = 0; k < 3; ++k) {
                        const double residual = original[p * 3 + k] - prediction[k];
                        stat.after += residual * residual;
                        const double update = current[p * 3 + k] - original[p * 3 + k];
                        stat.rms_update += update * update;
                        if (update != 0) ++stat.changed;
                        ++stat.samples;
                        rgb[(std::size_t(y) * w + x) * 3 + k] = current[p * 3 + k];
                    }
                }
                stat.peak_scratch_bytes = (pixels * 11 + grid.kernels.size()) * sizeof(float);
            }
        });
    }
    for (const auto& s : stats) detail::add_stats(result, s);
    result.rms_update = std::sqrt(result.rms_update / std::max<std::size_t>(1, result.samples));
    // Shared frozen strip plus the largest per-worker tile allocation.
    result.peak_scratch_bytes += strip.size() * sizeof(float);
    result.iterations = iterations;
    return result;
}

struct UnifiedGlsOptions {
    int out_scale = 2;
    int iterations = 1;
    float morozov_target = 1.05f;
    float lca_r_k1 = 0.0f, lca_r_k2 = 0.0f;
    float lca_b_k1 = 0.0f, lca_b_k2 = 0.0f;
    const std::vector<float>* frame_ois_shifts = nullptr;   // [N*4]: r_dy, r_dx, b_dy, b_dx (1x raw px)
    const std::vector<float>* frame_sharp_scores = nullptr; // [N]
    const float* fisher_comp = nullptr; // [H_out * W_out] in [0, 1]
    bool wavelet_tobit_deadzone = false;
    float wavelet_deadzone_halfwidth = 0.0f;
    float jacobian_prox_strength = 0.35f;
    float optical_psf_sigma_1x = 0.0f;
    float wb_r = 1.0f;
    float wb_b = 1.0f;
    float sat0 = 1.0e6f;
    int origin_y = 0;
    int origin_x = 0;
    int full_h = 0;
    int full_w = 0;
    bool retain_tile_stats = false;
};

struct OpticalZone3Ch {
    float cx = 0.5f, cy = 0.5f;
    float sigma_major_px = 0.0f, sigma_minor_px = 0.0f, angle_rad = 0.0f;
    std::array<float, 3> sigma_rgb_px{0.0f, 0.0f, 0.0f};
    bool valid = false;
    const float* otf_re64 = nullptr; // Optional [3 * 4096] complex OTF real part (FFT order)
    const float* otf_im64 = nullptr; // Optional [3 * 4096] complex OTF imag part (FFT order)
};

struct TerminalDeconvOptions {
    int olpf_mode = 0; // 0=none, 1=weak4, 2=gauss16
    int out_scale = 2; // 1 or 2
    float psf_sigma_2x = 1.05f;
    int psf_iters = 4;
    float strength = 1.0f;
    bool is_astro = false;
    bool includes_pix_ap = false;
    float m5a_gamma = 1.0f;
    float m5a_alpha = 0.0f;
    float photo_shelf_k = 0.0f;
    float n_eff_burst = 1.0f; // Effective burst support (default 1.0 = single-frame => 0 extra multi-frame shelf)
    float wb_r = 1.0f;
    float wb_b = 1.0f;
    float sat0 = 1.0e6f;
    const float* focus_half = nullptr;
    const float* n_eff_half = nullptr;
    const float* phi_half = nullptr;
    int focus_h = 0, focus_w = 0;
    int full_h = 0, origin_y = 0;
    std::array<float, 4> dir_ident_gate{1.0f, 1.0f, 1.0f, 1.0f};
    const uint8_t* nlens_tile_mask = nullptr;
    const std::vector<OpticalZone3Ch>* fallback_zones = nullptr;
};

namespace detail {

struct alignas(64) Twiddle64 {
    float cos_f[64]{};
    float sin_f[64]{};
    uint8_t bitrev[64]{};
    Twiddle64() {
        const double two_pi = 2.0 * std::numbers::pi_v<double>;
        for (int k = 0; k < 64; ++k) {
            cos_f[k] = float(std::cos(two_pi * double(k) / 64.0));
            sin_f[k] = float(std::sin(two_pi * double(k) / 64.0));
            uint8_t rev = 0;
            for (int b = 0; b < 6; ++b) rev = uint8_t((rev << 1) | ((k >> b) & 1));
            bitrev[k] = rev;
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

inline int reflect_clamp(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

inline float a4_fast_erf(float x) noexcept {
    const float ax = std::fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float val = 1.0f - poly * std::exp(-ax * ax);
    return (x >= 0.0f) ? val : -val;
}

inline void a4_weights_6tap(float coord_2x, float inv_blur, int& out_f0, float w[6]) noexcept {
    const int i0 = int(std::floor(coord_2x));
    out_f0 = i0 - 2;
    const float u = coord_2x - float(i0);
    const float ib = std::max(0.35f, inv_blur);
    const float sig = std::max(0.32f, 0.90f * std::sqrt(std::max(0.0f, 1.0f / (ib * ib) - 0.75f)));
    const float inv_s2 = 0.70710678f / sig;
    float w0[6], ts[6];
    float s0 = 0.0f;
    for (int d = 0; d < 6; ++d) {
        const float t = float(d - 2) - u;
        ts[d] = t;
        const float b = 0.5f * (a4_fast_erf((t + 1.0f) * inv_s2) - a4_fast_erf((t - 1.0f) * inv_s2));
        const float at = std::fabs(t);
        float win = 1.0f;
        if (at > 2.0f) {
            const float st = std::min(1.0f, at - 2.0f);
            win = 1.0f - st * st * (3.0f - 2.0f * st);
        }
        w0[d] = std::max(0.0f, b * win);
        s0 += w0[d];
    }
    const float inv_sum0 = 1.0f / std::max(1e-12f, s0);
    float m1 = 0.0f, m2 = 0.0f;
    for (int d = 0; d < 6; ++d) {
        w0[d] *= inv_sum0;
        m1 += w0[d] * ts[d];
        m2 += w0[d] * ts[d] * ts[d];
    }
    const float alpha = m1 / std::max(1e-12f, m2);
    float sw = 0.0f;
    for (int d = 0; d < 6; ++d) {
        w[d] = std::max(0.0f, w0[d] * (1.0f - alpha * ts[d]));
        sw += w[d];
    }
    const float inv_sw = 1.0f / std::max(1e-12f, sw);
    for (int d = 0; d < 6; ++d) w[d] *= inv_sw;
}

inline double eval_forward_gls_chi2(
    const Frames& raw, int h, int w, const uint8_t* cfa,
    const Frames& fy, const Frames& fx, const Frames& mw,
    const Noise& noise, const float* rgb,
    const UnifiedGlsOptions& opts,
    const Execution& execution,
    const InverseFlowCache* cache,
    const std::vector<uint8_t>& frame_all_valid,
    const std::vector<uint8_t>& frame_unit_mw,
    const std::vector<float>& soft_mul,
    std::size_t& out_count
) {
    const int scale = opts.out_scale;
    const int h_out = scale * h, w_out = scale * w;
    const int hh = h / 2, wh = w / 2;
    const int stride = std::max(1, execution.diagnostic_stride);
    const int eff_fh = (opts.full_h > 0) ? opts.full_h : h;
    const int eff_fw = (opts.full_w > 0) ? opts.full_w : w;
    const float cy_opt = 0.5f * float(eff_fh) - float(opts.origin_y);
    const float cx_opt = 0.5f * float(eff_fw) - float(opts.origin_x);
    const float inv_ropt = 1.0f / std::max(1.0f, 0.5f * float(std::max(eff_fh, eff_fw)));

    std::vector<double> row_sum(raw.size() * h, 0.0);
    std::vector<std::size_t> row_cnt(row_sum.size(), 0);
    run(int(row_sum.size()), execution, [&](int begin, int end) {
        for (int row = begin; row < end; ++row) {
            const std::size_t n = std::size_t(row) / h;
            const int r = row % h;
            const uint8_t* rcfa = cfa + (r % 6) * 6;
            const float* rptr = raw[n].data() + std::size_t(r) * w;
            const int first_c = int((stride - (std::size_t(r) * w + n * 19) % stride) % stride);
            const bool all_valid = frame_all_valid[n] != 0;
            const bool unit_mw = frame_unit_mw[n] != 0 || mw.empty();
            const float rv_n = noise.frame_read_variances ? noise.frame_read_variances[n] : noise.read_variance;
            const float sh_n = noise.frame_shot_coefficients ? noise.frame_shot_coefficients[n] : noise.shot;
            const float ois_r[2] = {
                (opts.frame_ois_shifts && opts.frame_ois_shifts->size() >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 0] : 0.0f,
                (opts.frame_ois_shifts && opts.frame_ois_shifts->size() >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 1] : 0.0f
            };
            const float ois_b[2] = {
                (opts.frame_ois_shifts && opts.frame_ois_shifts->size() >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 2] : 0.0f,
                (opts.frame_ois_shifts && opts.frame_ois_shifts->size() >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 3] : 0.0f
            };
            const float inv_blur = 1.0f / std::max(1.0f, soft_mul[n]);

            double r_s = 0.0;
            std::size_t r_c = 0;
            for (int c = first_c; c < w; c += stride) {
                float yb = float(r), xb = float(c), gate = 0.0f;
                cached_inverse_flow(fy, fx, n, hh, wh, float(r), float(c), yb, xb, cache, &gate);
                if (!inside(yb, xb, h, w)) continue;
                const float v = rptr[c];
                if (!all_valid && (!std::isfinite(v) || !noise.unsaturated(n, v))) continue;
                const float weight = unit_mw ? 1.0f : clamp01(cache ? gate : field(mw, n, hh, wh, 0.5f * yb, 0.5f * xb, 1));
                if (weight <= 0.0f) continue;

                const int ch = rcfa[c % 6];
                float ry = yb, rx = xb;
                if (ch != 1) {
                    const float dyc = yb - cy_opt, dxc = xb - cx_opt;
                    const float rn = (dxc * inv_ropt) * (dxc * inv_ropt) + (dyc * inv_ropt) * (dyc * inv_ropt);
                    const float lca = (ch == 0) ? (opts.lca_r_k1 + opts.lca_r_k2 * rn) : (opts.lca_b_k1 + opts.lca_b_k2 * rn);
                    ry -= lca * dyc + (ch == 0 ? ois_r[0] : ois_b[0]);
                    rx -= lca * dxc + (ch == 0 ? ois_r[1] : ois_b[1]);
                }

                float proj = 0.0f, p_min = 1e30f, p_max = -1e30f;
                if (scale == 2) {
                    const float y2 = 2.0f * ry, x2 = 2.0f * rx;
                    int fr0 = 0, fc0 = 0;
                    float ky[6], kx[6];
                    a4_weights_6tap(y2, inv_blur, fr0, ky);
                    a4_weights_6tap(x2, inv_blur, fc0, kx);
                    for (int dr = 0; dr < 6; ++dr) {
                        if (ky[dr] <= 0.0f) continue;
                        const int fr = std::clamp(fr0 + dr, 0, h_out - 1);
                        const float* rr = rgb + std::size_t(fr) * w_out * 3 + ch;
                        float row_acc = 0.0f;
                        for (int dc = 0; dc < 6; ++dc) {
                            if (kx[dc] <= 0.0f) continue;
                            const int fc = std::clamp(fc0 + dc, 0, w_out - 1);
                            const float sv = rr[std::size_t(fc) * 3];
                            p_min = std::min(p_min, sv);
                            p_max = std::max(p_max, sv);
                            row_acc += kx[dc] * sv;
                        }
                        proj += ky[dr] * row_acc;
                    }
                } else {
                    const float yc = std::max(0.0f, std::min(float(h_out - 1), ry));
                    const float xc = std::max(0.0f, std::min(float(w_out - 1), rx));
                    const int ir0 = int(yc), ic0 = int(xc);
                    const int ir1 = std::min(ir0 + 1, h_out - 1), ic1 = std::min(ic0 + 1, w_out - 1);
                    const float ty = yc - float(ir0), tx = xc - float(ic0);
                    const float* rp0 = rgb + std::size_t(ir0) * w_out * 3 + ch;
                    const float* rp1 = rgb + std::size_t(ir1) * w_out * 3 + ch;
                    const float s00 = rp0[std::size_t(ic0) * 3], s01 = rp0[std::size_t(ic1) * 3];
                    const float s10 = rp1[std::size_t(ic0) * 3], s11 = rp1[std::size_t(ic1) * 3];
                    p_min = std::min(std::min(s00, s01), std::min(s10, s11));
                    p_max = std::max(std::max(s00, s01), std::max(s10, s11));
                    if(tx==0.f && ty==0.f && s00!=0.f && std::isfinite(s00+s01+s10+s11))proj=s00;
                    else proj = (1.0f - ty) * ((1.0f - tx) * s00 + tx * s01) +
                           ty * ((1.0f - tx) * s10 + tx * s11);
                }

                const float raw_res = v - proj;
                const float p_pos = std::max(0.0f, proj);
                const float fvar = std::max(1e-12f, rv_n + p_pos * (sh_n + noise.quad * p_pos));
                float w_rob = 1.0f;
                if (n > 0) {
                    const float cr2 = (scale == 1) ? 9.0f : 64.0f;
                    const float st_tol = 0.35f * std::max(0.0f, p_max - p_min);
                    const float zr = (raw_res * raw_res) / (cr2 * fvar + st_tol * st_tol);
                    w_rob = 1.0f / (1.0f + zr * zr);
                }
                const double residual = double(raw_res);
                r_s += residual * residual * double(weight * w_rob) / double(fvar);
                ++r_c;
            }
            row_sum[row] = r_s;
            row_cnt[row] = r_c;
        }
    });
    double total_err = 0.0;
    out_count = 0;
    for (std::size_t i = 0; i < row_sum.size(); ++i) {
        total_err += row_sum[i];
        out_count += row_cnt[i];
    }
    return total_err;
}

} // namespace detail

inline StageStats unified_forward_gls(
    const Frames& raw, int h, int w, const uint8_t* cfa,
    const Frames& fy, const Frames& fx, const Frames& mw,
    const Noise& noise, float* rgb, const UnifiedGlsOptions& opts,
    const Execution& execution = {}
) {
    detail::validate(raw, h, w, cfa, fy, fx, mw);
    if (!rgb || !cfa) throw std::invalid_argument("RGB and CFA required");
    if (opts.out_scale != 1 && opts.out_scale != 2) throw std::invalid_argument("scale must be 1 or 2");
    StageStats out;
    const auto index_start = std::chrono::steady_clock::now();
    const int scale = opts.out_scale;
    const int h_out = scale * h, w_out = scale * w;
    const int hh = h / 2, wh = w / 2;
    const int tile = execution.tile > 0 ? std::max(16, std::min(128, execution.tile))
        : std::min(64, std::max(16, std::min(h_out, w_out) / 2));
    const int nr = (h_out + tile - 1) / tile, nc = (w_out + tile - 1) / tile;
    const int iterations = std::max(0, std::min(8, opts.iterations));

    std::vector<std::array<float, 4>> bounds(raw.size(), {0, 0, 0, 0});
    if (!fy.empty()) {
        for (std::size_t n = 0; n < raw.size(); ++n) {
            if (fy[n].empty() || fx[n].empty()) continue;
            bounds[n] = {2 * fy[n][0], 2 * fy[n][0], 2 * fx[n][0], 2 * fx[n][0]};
            for (std::size_t i = 0; i < fy[n].size(); ++i) {
                if (!std::isfinite(fy[n][i]) || !std::isfinite(fx[n][i]))
                    throw std::invalid_argument("nonfinite flow");
                bounds[n][0] = std::min(bounds[n][0], 2 * fy[n][i]);
                bounds[n][1] = std::max(bounds[n][1], 2 * fy[n][i]);
                bounds[n][2] = std::min(bounds[n][2], 2 * fx[n][i]);
                bounds[n][3] = std::max(bounds[n][3], 2 * fx[n][i]);
            }
        }
    }

    float max_opt_shift = 0.0f;
    if (opts.frame_ois_shifts) {
        for (float s : *opts.frame_ois_shifts) max_opt_shift = std::max(max_opt_shift, std::fabs(s));
    }
    const float max_lca = std::max({std::fabs(opts.lca_r_k1) + std::fabs(opts.lca_r_k2),
                                    std::fabs(opts.lca_b_k1) + std::fabs(opts.lca_b_k2)});
    const float margin_px = 5.0f + float(scale) * (max_opt_shift + 2.0f * max_lca * float(std::max(h, w)));

    std::vector<float> soft_mul(raw.size(), 1.0f);
    if (opts.frame_sharp_scores && opts.frame_sharp_scores->size() >= raw.size()) {
        float s_max = 0.0f;
        for (std::size_t n = 0; n < raw.size(); ++n) s_max = std::max(s_max, (*opts.frame_sharp_scores)[n]);
        if (s_max > 1e-6f) {
            for (std::size_t n = 0; n < raw.size(); ++n) {
                const float sn = std::max(1e-6f, (*opts.frame_sharp_scores)[n]);
                soft_mul[n] = std::max(1.0f, std::min(1.6f, s_max / sn));
            }
        }
    }
    if (opts.optical_psf_sigma_1x > 0.12f) {
        const float opt_mul = std::min(2.2f, std::hypot(1.0f, 1.25f * opts.optical_psf_sigma_1x));
        for (float& sm : soft_mul) sm *= opt_mul;
    }

    std::vector<uint8_t> frame_unit_mw(raw.size(), 1), frame_all_valid(raw.size(), 0);
    for (std::size_t n = 0; n < raw.size(); ++n) {
        if (!mw.empty() && n < mw.size()) {
            for (float m : mw[n]) {
                if (!(m >= 1.0f)) { frame_unit_mw[n] = 0; break; }
            }
        }
        const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[n] : std::numeric_limits<float>::infinity();
        frame_all_valid[n] = detail::plane_all_finite_lt(raw[n], sat_n) ? 1 : 0;
    }

    const detail::InverseFlowCache mapping{bounds, mw.empty() ? nullptr : &mw};
    std::vector<detail::IbpSourceIndex> source_index(raw.size());
    const double span = double(tile) / double(scale) + 6.0;
    for (std::size_t n = 0; n < raw.size(); ++n) {
        const auto& b = bounds[n];
        const double area = (span + double(b[1]) - b[0]) * (span + double(b[3]) - b[2]);
        if (!std::isfinite(area) || area > 1.25 * span * span) {
            source_index[n] = detail::index_ibp_sources(raw, n, h, w, fy, fx, mw, noise, tile, execution, &mapping,
                                                        frame_all_valid[n] != 0, scale, margin_px);
            out.index_bytes += source_index[n].offsets.size() * sizeof(std::size_t) +
                source_index[n].blocks.size() * sizeof(uint32_t);
        }
    }

    const auto before_start = std::chrono::steady_clock::now();
    out.worker_seconds[0] = std::chrono::duration<double>(before_start - index_start).count();
    if (iterations == 0) {
        out.before = detail::eval_forward_gls_chi2(
            raw, h, w, cfa, fy, fx, mw, noise, rgb, opts, execution, &mapping, frame_all_valid, frame_unit_mw, soft_mul, out.samples);
    }
    const auto update_start = std::chrono::steady_clock::now();
    out.worker_seconds[1] = std::chrono::duration<double>(update_start - before_start).count();

    const int eff_fh = (opts.full_h > 0) ? opts.full_h : h;
    const int eff_fw = (opts.full_w > 0) ? opts.full_w : w;
    const float cy_opt = 0.5f * float(eff_fh) - float(opts.origin_y);
    const float cx_opt = 0.5f * float(eff_fw) - float(opts.origin_x);
    const float inv_ropt = 1.0f / std::max(1.0f, 0.5f * float(std::max(eff_fh, eff_fw)));

    std::vector<StageStats> stats(std::size_t(nr) * nc);
    int actual_iters = 0;

    if (iterations > 0) {
        const int N = int(raw.size());
        const int max_rows_gm = std::max(tile, int((256ULL << 20) / std::size_t(std::max(1, w_out * 24))));
        const int nr_band_cap = std::max(1, std::min({nr, (w_out <= 4096 ? 64 : 8), max_rows_gm / tile}));
        const int max_band_h = std::min(h_out, nr_band_cap * tile);
        const int max_rgb_in_h = std::min(h_out, max_band_h + 12);
        const int n_batches = (nr + nr_band_cap - 1) / nr_band_cap;
        const std::size_t row_floats = std::size_t(w_out) * 3;

        float min_rv = noise.read_variance;
        if (noise.frame_read_variances) {
            for (int n = 0; n < N; ++n) min_rv = std::min(min_rv, noise.frame_read_variances[n]);
        }
        const float v_scale = std::max(1e-12f, min_rv + 0.02f * noise.shot);
        uint32_t q_div = 1u;
        while (q_div * 16u < uint32_t(std::max(1, N))) q_div <<= 1;
        const float q_scale = 1.0f / float(q_div);

        const float k_pi_g_base = (scale == 1) ? 0.12f : 0.10f;
        const float k_pi_c_coarse_base = (scale == 1) ? 0.08f : 0.03f;
        const float k_pi_c_base = (scale == 1) ? 0.45f : 0.20f;
        int m_prop = 0;
        for (int n = 0; n < N; ++n) if ((((n + 1) >> 1) & 1) == 0) ++m_prop;
        const float prop_ratio = (N >= 2) ? (float(m_prop) / float(N)) : 1.0f;
        const float n_eff_mod = (N >= 2) ? detail::clamp01((float(N) - 1.0f) / 1.5f) : 0.0f;
        const float dof_factor = (N >= 2) ? (float(N - 1) / float(N)) : 0.35f;
        const float tau_morozov = dof_factor * opts.morozov_target;
        const float k_gls = heraw_m5a::kM5aGlsGateK * ((opts.morozov_target > 1.5f) ? std::sqrt(opts.morozov_target) : 1.0f);
        const float t_shared = heraw_m5a::kM5aSharedVarRatio;
        float sat0_eff = opts.sat0;
        if (noise.frame_saturation_levels && std::isfinite(noise.frame_saturation_levels[0]) && noise.frame_saturation_levels[0] > 0.0f) {
            sat0_eff = std::min(sat0_eff, noise.frame_saturation_levels[0]);
        }

        std::vector<float> rgb_band_in(std::size_t(max_rgb_in_h) * row_floats, 0.0f);
        std::vector<float> cand_delta(std::size_t(max_band_h) * row_floats, 0.0f);
        std::vector<float> rgb_band_out(std::size_t(max_band_h) * row_floats, 0.0f);
        std::vector<int32_t> gm_i32(std::size_t(max_band_h) * w_out * 6, 0);
        std::vector<uint32_t> band_tstats(std::size_t(nr_band_cap) * nc * heraw_m5a::kM5aTotalU32PerTile, 0u);
        std::vector<float> seam_prev6(6 * row_floats, 0.0f);
        if (opts.retain_tile_stats) {
            out.m5a_tile_stats_it0.assign(std::size_t(nr) * nc * heraw_m5a::kM5aTileStatsStride, 0u);
        }

        auto scatter_parity = [&](int band_y0, int band_h, int tr_b0, int nr_band,
                                  int rgb_in_y0, int rgb_in_h,
                                  int parity_sel, bool is_it0, bool zero_gm_only, bool eval_gls_mode) {
            const int b_tiles = nr_band * nc;
            const std::size_t sub_base_all = std::size_t(nr_band) * nc * heraw_m5a::kM5aTileStatsStride;
            detail::run(b_tiles, execution, [&](int first, int last) {
                for (int bi = first; bi < last; ++bi) {
                    const int tr = tr_b0 + bi / nc;
                    const int tc = bi % nc;
                    const int ti = tr * nc + tc;
                    StageStats local_stat = stats[ti];
                    const int r0 = tr * tile, c0 = tc * tile;
                    const int th = std::min(tile, h_out - r0), tw = std::min(tile, w_out - c0);
                    const std::size_t tb = std::size_t(bi) * heraw_m5a::kM5aTileStatsStride;
                    uint32_t* tp = band_tstats.data() + tb;
                    uint32_t* sp_tile = band_tstats.data() + sub_base_all + std::size_t(bi) * heraw_m5a::kM5aSubAccPerTile;

                    for (int n = 0; n < N; ++n) {
                        if (parity_sel >= 0 && (((n + 1) >> 1) & 1) != parity_sel) continue;
                        const float* rframe = raw[n].data();
                        const bool const_shift = (bounds[n][0] == bounds[n][1] && bounds[n][2] == bounds[n][3]);
                        const float shift_y = bounds[n][0], shift_x = bounds[n][2];
                        const bool all_valid = frame_all_valid[n] != 0;
                        const float sat_n = noise.frame_saturation_levels ? noise.frame_saturation_levels[n] : std::numeric_limits<float>::infinity();
                        const float rv_n = noise.frame_read_variances ? noise.frame_read_variances[n] : noise.read_variance;
                        const float sh_n = noise.frame_shot_coefficients ? noise.frame_shot_coefficients[n] : noise.shot;
                        const float* py = (fy.empty() || fy[n].empty()) ? nullptr : fy[n].data();
                        const float* px = (fx.empty() || fx[n].empty()) ? nullptr : fx[n].data();
                        const float* mw_n = (mw.empty() || mw[n].empty()) ? nullptr : mw[n].data();
                        const float ois_r[2] = {
                            (opts.frame_ois_shifts && int(opts.frame_ois_shifts->size()) >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 0] : 0.0f,
                            (opts.frame_ois_shifts && int(opts.frame_ois_shifts->size()) >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 1] : 0.0f
                        };
                        const float ois_b[2] = {
                            (opts.frame_ois_shifts && int(opts.frame_ois_shifts->size()) >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 2] : 0.0f,
                            (opts.frame_ois_shifts && int(opts.frame_ois_shifts->size()) >= (n + 1) * 4) ? (*opts.frame_ois_shifts)[n * 4 + 3] : 0.0f
                        };
                        const float inv_blur = 1.0f / std::max(1.0f, soft_mul[n]);
                        const float tobit_n_scale = (N >= 2) ? (1.0f / float(N)) : 1.0f;
                        const float tobit_tau = opts.wavelet_tobit_deadzone
                            ? tobit_n_scale * (opts.wavelet_deadzone_halfwidth > 0.0f
                                  ? opts.wavelet_deadzone_halfwidth
                                  : 1.5f * std::sqrt(std::max(1e-12f, rv_n)))
                            : 0.0f;
                        const float half_tau2 = 0.5f * tobit_tau * tobit_tau;

                        auto accum_sample = [&](int ch, float v, float yb, float xb, bool blk_unit) {
                            if (!detail::inside(yb, xb, h, w)) return;
                            float ry = yb, rx = xb;
                            if (ch != 1) {
                                const float dyc = yb - cy_opt, dxc = xb - cx_opt;
                                const float rn = (dxc * inv_ropt) * (dxc * inv_ropt) + (dyc * inv_ropt) * (dyc * inv_ropt);
                                const float lca = (ch == 0) ? (opts.lca_r_k1 + opts.lca_r_k2 * rn) : (opts.lca_b_k1 + opts.lca_b_k2 * rn);
                                ry -= lca * dyc + (ch == 0 ? ois_r[0] : ois_b[0]);
                                rx -= lca * dxc + (ch == 0 ? ois_r[1] : ois_b[1]);
                            }
                            const float yo = float(scale) * ry, xo = float(scale) * rx;
                            if (yo < float(r0) - 3.0f || yo > float(r0 + th) + 2.0f ||
                                xo < float(c0) - 3.0f || xo > float(c0 + tw) + 2.0f) return;
                            if (yo < float(band_y0) - 3.0f || yo > float(band_y0 + band_h) + 2.0f) return;
                            const float gate = (blk_unit || !mw_n) ? 1.0f :
                                detail::clamp01(detail::sample(mw_n, hh, wh, yb * 0.5f, xb * 0.5f));
                            if (gate <= 0.0f) return;

                            float proj = 0.0f, v_proj = 0.0f, p_min = 1e30f, p_max = -1e30f;
                            int fr0 = 0, fc0 = 0;
                            float ky[6], kx[6];
                            if (scale == 2) {
                                detail::a4_weights_6tap(yo, inv_blur, fr0, ky);
                                detail::a4_weights_6tap(xo, inv_blur, fc0, kx);
                                for (int dr = 0; dr < 6; ++dr) {
                                    if (ky[dr] <= 0.0f) continue;
                                    const int fr = std::clamp(fr0 + dr, 0, h_out - 1);
                                    const int lry = std::clamp(fr - rgb_in_y0, 0, rgb_in_h - 1);
                                    const float* rp = rgb_band_in.data() + std::size_t(lry) * row_floats + ch;
                                    const float* cp = eval_gls_mode
                                        ? (cand_delta.data() + std::size_t(std::clamp(fr - band_y0, 0, band_h - 1)) * row_floats + ch)
                                        : nullptr;
                                    float row_acc = 0.0f, v_acc = 0.0f;
                                    for (int dc = 0; dc < 6; ++dc) {
                                        if (kx[dc] <= 0.0f) continue;
                                        const int fc = std::clamp(fc0 + dc, 0, w_out - 1);
                                        const float sv = rp[std::size_t(fc) * 3];
                                        p_min = std::min(p_min, sv);
                                        p_max = std::max(p_max, sv);
                                        row_acc += kx[dc] * sv;
                                        if (cp) v_acc += kx[dc] * cp[std::size_t(fc) * 3];
                                    }
                                    proj += ky[dr] * row_acc;
                                    if (cp) v_proj += ky[dr] * v_acc;
                                }
                            } else {
                                const float y_c = std::clamp(yo, 0.0f, float(h_out - 1));
                                const float x_c = std::clamp(xo, 0.0f, float(w_out - 1));
                                fr0 = int(y_c); fc0 = int(x_c);
                                const int y1i = std::min(h_out - 1, fr0 + 1), x1i = std::min(w_out - 1, fc0 + 1);
                                const float ty = y_c - float(fr0), tx = x_c - float(fc0);
                                ky[0] = 1.0f - ty; ky[1] = ty;
                                kx[0] = 1.0f - tx; kx[1] = tx;
                                const int ly0 = std::clamp(fr0 - rgb_in_y0, 0, rgb_in_h - 1);
                                const int ly1 = std::clamp(y1i - rgb_in_y0, 0, rgb_in_h - 1);
                                const float s00 = rgb_band_in[(std::size_t(ly0) * w_out + fc0) * 3 + ch];
                                const float s01 = rgb_band_in[(std::size_t(ly0) * w_out + x1i) * 3 + ch];
                                const float s10 = rgb_band_in[(std::size_t(ly1) * w_out + fc0) * 3 + ch];
                                const float s11 = rgb_band_in[(std::size_t(ly1) * w_out + x1i) * 3 + ch];
                                p_min = std::min(std::min(s00, s01), std::min(s10, s11));
                                p_max = std::max(std::max(s00, s01), std::max(s10, s11));
                                proj = ky[0] * (kx[0] * s00 + kx[1] * s01) + ky[1] * (kx[0] * s10 + kx[1] * s11);
                                if (eval_gls_mode) {
                                    const int cy0 = std::clamp(fr0 - band_y0, 0, band_h - 1);
                                    const int cy1 = std::clamp(y1i - band_y0, 0, band_h - 1);
                                    const float c00 = cand_delta[(std::size_t(cy0) * w_out + fc0) * 3 + ch];
                                    const float c01 = cand_delta[(std::size_t(cy0) * w_out + x1i) * 3 + ch];
                                    const float c10 = cand_delta[(std::size_t(cy1) * w_out + fc0) * 3 + ch];
                                    const float c11 = cand_delta[(std::size_t(cy1) * w_out + x1i) * 3 + ch];
                                    v_proj = ky[0] * (kx[0] * c00 + kx[1] * c01) + ky[1] * (kx[0] * c10 + kx[1] * c11);
                                }
                            }

                            const float p_pos = std::max(0.0f, proj);
                            const float fvar = std::max(1e-12f, rv_n + p_pos * (sh_n + noise.quad * p_pos));
                            const float raw_res = v - proj;
                            float w_rob = 1.0f;
                            if (n > 0) {
                                const float cr2 = (scale == 1) ? 9.0f : 64.0f;
                                const float st_tol = 0.35f * std::max(0.0f, p_max - p_min);
                                const float zr = (raw_res * raw_res) / (cr2 * fvar + st_tol * st_tol);
                                w_rob = 1.0f / (1.0f + zr * zr);
                            }
                            const float iw = (gate * w_rob) / fvar;
                            const float z2 = iw * raw_res * raw_res;
                            const uint32_t q_tile = uint32_t(std::clamp(z2 * 256.0f, 0.0f, 4.0e8f));
                            const uint32_t q_sub = uint32_t(std::clamp(z2 * 16.0f, 0.0f, 65535.0f));

                            heraw_m5a::add_u64_u32(tp + 0, q_tile);
                            tp[2] += 1u;
                            const int sy_c = std::clamp(((int(yo) - r0) * 8) / std::max(1, th), 0, 7);
                            const int sx_c = std::clamp(((int(xo) - c0) * 8) / std::max(1, tw), 0, 7);
                            const int sb = (sy_c << 3) | sx_c;
                            tp[6 + sb] += q_sub;
                            tp[70 + sb] += 1u;

                            const int oy_i = int(std::floor(yo));
                            const int ox_i = int(std::floor(xo));
                            const int own_tr = (oy_i <= 0) ? 0 : std::min(nr - 1, oy_i / tile);
                            const int own_tc = (ox_i <= 0) ? 0 : std::min(nc - 1, ox_i / tile);
                            if (own_tr == tr && own_tc == tc) {
                                if (is_it0) {
                                    heraw_m5a::add_u64_u32(tp + 3, q_tile);
                                    tp[5] += 1u;
                                }
                                if (eval_gls_mode && !zero_gm_only) {
                                    const float iw_gls = gate / std::max(fvar, std::max(raw_res * raw_res, v_proj * v_proj) * (1.0f / 64.0f));
                                    const float siw = std::sqrt(std::max(0.0f, iw_gls));
                                    const float tv = std::clamp(siw * v_proj, -128.0f, 128.0f);
                                    const float tr_w = std::clamp(siw * raw_res, -128.0f, 128.0f);
                                    const uint32_t dq_vv = uint32_t(std::llround(double(tv * tv) * 65536.0));
                                    const int32_t dq_vr = int32_t(std::llround(double(tv * tr_w) * 65536.0));
                                    const int32_t dq_uv = int32_t(std::llround(double(tv) * 65536.0));
                                    const int32_t dq_ur = int32_t(std::llround(double(tr_w) * 65536.0));
                                    uint32_t* sb_acc = sp_tile + std::size_t(sb) * heraw_m5a::kM5aSubAccStride;
                                    heraw_m5a::add_u64_u32(sb_acc + 0, dq_vv);
                                    heraw_m5a::add_i64_u32(sb_acc + 2, dq_vr);
                                    heraw_m5a::add_i64_u32(sb_acc + 4, dq_uv);
                                    heraw_m5a::add_i64_u32(sb_acc + 6, dq_ur);
                                    sb_acc[8] += 1u;
                                }
                            }

                            if (zero_gm_only) return;
                            float res = raw_res;
                            if (half_tau2 > 0.0f) res *= (res * res) / (res * res + half_tau2);
                            const float w_tilde = std::clamp(iw * v_scale, 0.0f, 64.0f);
                            const float gs_clamped = std::clamp(w_tilde * res, -16.0f, 16.0f);
                            if (scale == 2) {
                                for (int dr = 0; dr < 6; ++dr) {
                                    if (ky[dr] <= 0.0f) continue;
                                    const int fr = std::clamp(fr0 + dr, 0, h_out - 1);
                                    if (fr < r0 || fr >= r0 + th) continue;
                                    const std::size_t ro = std::size_t(fr - band_y0) * w_out;
                                    for (int dc = 0; dc < 6; ++dc) {
                                        if (kx[dc] <= 0.0f) continue;
                                        const int fc = std::clamp(fc0 + dc, 0, w_out - 1);
                                        if (fc < c0 || fc >= c0 + tw) continue;
                                        const float wk = ky[dr] * kx[dc];
                                        const int32_t dg = int32_t(std::lround(wk * gs_clamped * (262144.0f * q_scale)));
                                        const int32_t dm = int32_t(std::lround(wk * w_tilde * (16384.0f * q_scale)));
                                        const std::size_t pi = (ro + std::size_t(fc)) * 6;
                                        gm_i32[pi + ch] += dg;
                                        gm_i32[pi + 3 + ch] += dm;
                                    }
                                }
                            } else {
                                const int frs[2] = {fr0, std::min(h_out - 1, fr0 + 1)};
                                const int fcs[2] = {fc0, std::min(w_out - 1, fc0 + 1)};
                                for (int dr = 0; dr < 2; ++dr) {
                                    const int fr = frs[dr];
                                    if (fr < r0 || fr >= r0 + th || ky[dr] <= 0.0f) continue;
                                    const std::size_t ro = std::size_t(fr - band_y0) * w_out;
                                    for (int dc = 0; dc < 2; ++dc) {
                                        const int fc = fcs[dc];
                                        if (fc < c0 || fc >= c0 + tw) continue;
                                        const float wk = ky[dr] * kx[dc];
                                        if (wk <= 0.0f) continue;
                                        const int32_t dg = int32_t(std::lround(wk * gs_clamped * (262144.0f * q_scale)));
                                        const int32_t dm = int32_t(std::lround(wk * w_tilde * (16384.0f * q_scale)));
                                        const std::size_t pi = (ro + std::size_t(fc)) * 6;
                                        gm_i32[pi + ch] += dg;
                                        gm_i32[pi + 3 + ch] += dm;
                                    }
                                }
                            }
                        };

                        auto native_sample = [&](int ch,float v,int r,int c,bool blk_unit) {
                            const float yb=float(r),xb=float(c);
                            if(r<r0-3||r>r0+th+2||c<c0-3||c>c0+tw+2||r<band_y0-3||r>band_y0+band_h+2)return;
                            const float gate = (blk_unit || !mw_n) ? 1.0f :
                                detail::clamp01(detail::sample(mw_n, hh, wh, yb * 0.5f, xb * 0.5f));
                            if (gate <= 0.0f) return;

                            const int ly0=std::clamp(r-rgb_in_y0,0,rgb_in_h-1);
                            const int ly1=std::clamp(std::min(h-1,r+1)-rgb_in_y0,0,rgb_in_h-1);
                            const int c1=std::min(w-1,c+1);
                            const float* a=rgb_band_in.data()+size_t(ly0)*row_floats+ch;
                            const float* b=rgb_band_in.data()+size_t(ly1)*row_floats+ch;
                            const float v0=a[3*c],v1=a[3*c1],v2=b[3*c],v3=b[3*c1];
                            const float p_min=std::min(std::min(v0,v1),std::min(v2,v3)),p_max=std::max(std::max(v0,v1),std::max(v2,v3));
                            const float proj=1.f*(1.f*v0+0.f*v1)+0.f*(1.f*v2+0.f*v3);
                            float v_proj=0.f;
                            if(eval_gls_mode){
                                const float* ca=cand_delta.data()+size_t(std::clamp(r-band_y0,0,band_h-1))*row_floats+ch;
                                const float* cb=cand_delta.data()+size_t(std::clamp(std::min(h-1,r+1)-band_y0,0,band_h-1))*row_floats+ch;
                                v_proj=1.f*(1.f*ca[3*c]+0.f*ca[3*c1])+0.f*(1.f*cb[3*c]+0.f*cb[3*c1]);
                            }
                            const float p_pos = std::max(0.0f, proj);
                            const float fvar = std::max(1e-12f, rv_n + p_pos * (sh_n + noise.quad * p_pos));
                            const float raw_res = v - proj;
                            float w_rob = 1.0f;
                            if (n > 0) {
                                const float cr2 = (scale == 1) ? 9.0f : 64.0f;
                                const float st_tol = 0.35f * std::max(0.0f, p_max - p_min);
                                const float zr = (raw_res * raw_res) / (cr2 * fvar + st_tol * st_tol);
                                w_rob = 1.0f / (1.0f + zr * zr);
                            }
                            const float iw = (gate * w_rob) / fvar;
                            const float z2 = iw * raw_res * raw_res;
                            const uint32_t q_tile = uint32_t(std::clamp(z2 * 256.0f, 0.0f, 4.0e8f));
                            const uint32_t q_sub = uint32_t(std::clamp(z2 * 16.0f, 0.0f, 65535.0f));

                            heraw_m5a::add_u64_u32(tp + 0, q_tile);
                            tp[2] += 1u;
                            const int sy_c = std::clamp(((r - r0) * 8) / std::max(1, th), 0, 7);
                            const int sx_c = std::clamp(((c - c0) * 8) / std::max(1, tw), 0, 7);
                            const int sb = (sy_c << 3) | sx_c;
                            tp[6 + sb] += q_sub;
                            tp[70 + sb] += 1u;

                            const int oy_i = r;
                            const int ox_i = c;
                            const int own_tr = (oy_i <= 0) ? 0 : std::min(nr - 1, oy_i / tile);
                            const int own_tc = (ox_i <= 0) ? 0 : std::min(nc - 1, ox_i / tile);
                            if (own_tr == tr && own_tc == tc) {
                                if (is_it0) {
                                    heraw_m5a::add_u64_u32(tp + 3, q_tile);
                                    tp[5] += 1u;
                                }
                                if (eval_gls_mode && !zero_gm_only) {
                                    const float iw_gls = gate / std::max(fvar, std::max(raw_res * raw_res, v_proj * v_proj) * (1.0f / 64.0f));
                                    const float siw = std::sqrt(std::max(0.0f, iw_gls));
                                    const float tv = std::clamp(siw * v_proj, -128.0f, 128.0f);
                                    const float tr_w = std::clamp(siw * raw_res, -128.0f, 128.0f);
                                    const uint32_t dq_vv = uint32_t(std::llround(double(tv * tv) * 65536.0));
                                    const int32_t dq_vr = int32_t(std::llround(double(tv * tr_w) * 65536.0));
                                    const int32_t dq_uv = int32_t(std::llround(double(tv) * 65536.0));
                                    const int32_t dq_ur = int32_t(std::llround(double(tr_w) * 65536.0));
                                    uint32_t* sb_acc = sp_tile + std::size_t(sb) * heraw_m5a::kM5aSubAccStride;
                                    heraw_m5a::add_u64_u32(sb_acc + 0, dq_vv);
                                    heraw_m5a::add_i64_u32(sb_acc + 2, dq_vr);
                                    heraw_m5a::add_i64_u32(sb_acc + 4, dq_uv);
                                    heraw_m5a::add_i64_u32(sb_acc + 6, dq_ur);
                                    sb_acc[8] += 1u;
                                }
                            }

                            if (zero_gm_only) return;
                            float res = raw_res;
                            if (half_tau2 > 0.0f) res *= (res * res) / (res * res + half_tau2);
                            const float w_tilde = std::clamp(iw * v_scale, 0.0f, 64.0f);
                            const float gs_clamped = std::clamp(w_tilde * res, -16.0f, 16.0f);
                            if(r<r0||r>=r0+th||c<c0||c>=c0+tw)return;
                            const size_t pi=(size_t(r-band_y0)*w_out+c)*6;
                            gm_i32[pi+ch]+=int32_t(std::lround(gs_clamped*(262144.f*q_scale)));
                            gm_i32[pi+3+ch]+=int32_t(std::lround(w_tilde*(16384.f*q_scale)));
                        };

                        const bool native=scale==1 && opts.lca_r_k1==0.f && opts.lca_r_k2==0.f && opts.lca_b_k1==0.f &&
                            opts.lca_b_k2==0.f && ois_r[0]==0.f && ois_r[1]==0.f && ois_b[0]==0.f && ois_b[1]==0.f;
                        auto accum_span = [&](int r, int c_beg, int c_end_excl, const uint8_t* rcfa, bool blk_unit) {
                            if (c_beg >= c_end_excl) return;
                            local_stat.candidate_samples += std::size_t(c_end_excl - c_beg);
                            const float* rrow = rframe + std::size_t(r) * w;
                            int cm = c_beg % 6;
                            int c = c_beg;
#if defined(__aarch64__)
                            if(scale==1){
                                using F=float32x4_t;using V=int32x4_t;using U=uint32x4_t;
                                const F one=vdupq_n_f32(1.f),zero=vdupq_n_f32(0.f);
                                auto max0=[&](F a){return vmaxq_f32(zero,a);};
                                const F clip_gate=vdupq_n_f32(1.e-12f),raw_tol=vdupq_n_f32(1.f/64.f);
                                const int d4[4]={0,1,2,3};
                                for(;c+4<=c_end_excl;c+=4){
                                    float yy[4],xx[4];
                                    if(const_shift||!py||!px){for(int l=0;l<4;l++){yy[l]=float(r)-(const_shift?shift_y:0.f);xx[l]=float(c+l)-(const_shift?shift_x:0.f);}}
                                    else detail::inverse_flow4(py,px,hh,wh,float(r),float(c),yy,xx);
                                    int chan[4];for(int l=0;l<4;l++){chan[l]=rcfa[cm];if(++cm==6)cm=0;}
                                    auto original=[&]{for(int l=0;l<4;l++){float v=rrow[c+l];
                                        if(all_valid||(std::isfinite(v)&&v<sat_n))accum_sample(chan[l],v,yy[l],xx[l],blk_unit);}};
                                    const F rv=vld1q_f32(rrow+c);
                                    if(!all_valid && (!vminvq_u32(vcltq_f32(rv,vdupq_n_f32(sat_n)))||vmaxvq_f32(vabsq_f32(rv))>FLT_MAX)){
                                        original();continue;}
                                    F ry=vld1q_f32(yy),rx=vld1q_f32(xx);
                                    U inside=vcgeq_f32(ry,zero)&vcgeq_f32(rx,zero)&vcleq_f32(ry,vdupq_n_f32(h-1))&vcleq_f32(rx,vdupq_n_f32(w-1));
                                    if(!vminvq_u32(inside)){original();continue;}
                                    float gates[4];for(int l=0;l<4;l++)gates[l]=(blk_unit||!mw_n)?1.f:detail::clamp01(detail::sample(mw_n,hh,wh,yy[l]*.5f,xx[l]*.5f));
                                    F gate=vld1q_f32(gates);
                                    if(!native){float ya[4],xa[4];for(int l=0;l<4;l++){
                                        ya[l]=yy[l];xa[l]=xx[l];const int ch=chan[l];if(ch==1)continue;
                                        const float dy=yy[l]-cy_opt,dx=xx[l]-cx_opt;
                                        const float rn=(dx*inv_ropt)*(dx*inv_ropt)+(dy*inv_ropt)*(dy*inv_ropt);
                                        const float lc=ch==0?opts.lca_r_k1+opts.lca_r_k2*rn:opts.lca_b_k1+opts.lca_b_k2*rn;
                                        ya[l]-=lc*dy+(ch==0?ois_r[0]:ois_b[0]);xa[l]-=lc*dx+(ch==0?ois_r[1]:ois_b[1]);
                                    }ry=vld1q_f32(ya);rx=vld1q_f32(xa);}
                                    // Interior packets own all four tent corners and share one tile's diagnostics.
                                    U core=vcgeq_f32(ry,vdupq_n_f32(r0))&vcltq_f32(ry,vdupq_n_f32(r0+th-1))&
                                        vcgeq_f32(rx,vdupq_n_f32(c0))&vcltq_f32(rx,vdupq_n_f32(c0+tw-1))&vcgtq_f32(gate,zero);
                                    if(!vminvq_u32(core)){original();continue;}
                                    const V y=vcvtq_s32_f32(ry),x=vcvtq_s32_f32(rx);
                                    const F ty=ry-vcvtq_f32_s32(y),tx=rx-vcvtq_f32_s32(x),wy=one-ty,wx=one-tx;
                                    const size_t row=std::size_t(w_out)*3;size_t base[4],gidx[4];int sub[4];
                                    for(int l=0;l<4;l++){base[l]=size_t(y[l]-band_y0)*row+size_t(x[l])*3+chan[l];
                                        gidx[l]=(size_t(y[l]-band_y0)*w_out+x[l])*6+chan[l];
                                        sub[l]=(((y[l]-r0)*8/th)<<3)|((x[l]-c0)*8/tw);}
                                    const float *rp=rgb_band_in.data()+size_t(band_y0-rgb_in_y0)*row;
                                    auto gather=[&](const float* p,int off){return F{p[base[0]+off],p[base[1]+off],p[base[2]+off],p[base[3]+off]};};
                                    auto interp=[&](F a,F b,F d,F e){return vfmaq_f32(ty*vfmaq_f32(tx*e,wx,d),wy,vfmaq_f32(tx*b,wx,a));};
                                    const F a=gather(rp,0),b=gather(rp,3),d=gather(rp,int(row)),e=gather(rp,int(row)+3);
                                    const F proj=interp(a,b,d,e);
                                    const F span=vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(d,e))-vminq_f32(vminq_f32(a,b),vminq_f32(d,e));
                                    const F v=max0(proj),fvar=vmaxq_f32(clip_gate,vfmaq_f32(vdupq_n_f32(rv_n),v,vfmaq_n_f32(vdupq_n_f32(sh_n),v,noise.quad)));
                                    const F rr=rv-proj,rr2=rr*rr,st=.35f*max0(span);
                                    const F zr=rr2/vfmaq_n_f32(st*st,fvar,9.f);
                                    const F weight=n?one/vfmaq_f32(one,zr,zr):one;
                                    const F iw=(gate*weight)/fvar,zz=(iw*rr)*rr;
                                    const U qt=vcvtq_u32_f32(vminq_f32(vdupq_n_f32(4.e8f),max0(zz*256.f)));
                                    const U qs=vcvtq_u32_f32(vminq_f32(vdupq_n_f32(65535.f),max0(zz*16.f)));
                                    for(int l:d4){heraw_m5a::add_u64_u32(tp,qt[l]);++tp[2];tp[6+sub[l]]+=qs[l];++tp[70+sub[l]];
                                        if(is_it0){heraw_m5a::add_u64_u32(tp+3,qt[l]);++tp[5];}}
                                    if(zero_gm_only)continue;
                                    if(eval_gls_mode){
                                        const float* cp=cand_delta.data();const F vp=interp(gather(cp,0),gather(cp,3),gather(cp,int(row)),gather(cp,int(row)+3));
                                        const F siw=vsqrtq_f32(max0(gate/vmaxq_f32(fvar,vmaxq_f32(rr2,vp*vp)*raw_tol)));
                                        auto lim=[](F z){return vmaxq_f32(vdupq_n_f32(-128.f),vminq_f32(vdupq_n_f32(128.f),z));};
                                        const F tv=lim(siw*vp),tr=lim(siw*rr);const V vv=vcvtaq_s32_f32((tv*tv)*65536.f),vr=vcvtaq_s32_f32((tv*tr)*65536.f);
                                        const V uv=vcvtaq_s32_f32(tv*65536.f),ur=vcvtaq_s32_f32(tr*65536.f);
                                        for(int l:d4){uint32_t* ac=sp_tile+size_t(sub[l])*heraw_m5a::kM5aSubAccStride;
                                            heraw_m5a::add_u64_u32(ac,vv[l]);heraw_m5a::add_i64_u32(ac+2,vr[l]);heraw_m5a::add_i64_u32(ac+4,uv[l]);
                                            heraw_m5a::add_i64_u32(ac+6,ur[l]);++ac[8];}
                                    }
                                    const F wtil=vminq_f32(vdupq_n_f32(64.f),max0(iw*v_scale));
                                    const F res=half_tau2>0.f?rr*(rr2/vfmaq_f32(vdupq_n_f32(half_tau2),rr,rr)):rr;
                                    const F g=vminq_f32(vdupq_n_f32(16.f),vmaxq_f32(vdupq_n_f32(-16.f),wtil*res));
                                    for(int k=0;k<4;k++){
                                        const F wk=(k&2?ty:wy)*(k&1?tx:wx);
                                        const V dg=vcvtaq_s32_f32((wk*g)*(262144.f*q_scale)),dm=vcvtaq_s32_f32((wk*wtil)*(16384.f*q_scale));
                                        const size_t off=size_t((k&2)?w_out:0)*6+size_t(k&1)*6;
                                        for(int l:d4){gm_i32[gidx[l]+off]+=dg[l];gm_i32[gidx[l]+off+3]+=dm[l];}
                                    }
                                }
                            }

#endif
                            if(native){
                                const int hy=std::min(r/2,hh-1),hy1=std::min(hy+1,hh-1);
                                for(;c<c_end_excl;){
                                    const int last=std::min(c+16,c_end_excl);bool stationary=const_shift && shift_y==0.f && shift_x==0.f;
                                    if(!const_shift&&py&&px){
                                        uint32_t bits=0;const int j1=std::min(wh-1,(last-1)/2+1);
                                        for(int j=std::min(wh-1,c/2);j<=j1;++j)for(int y:{hy,hy1}){
                                            size_t i=size_t(y)*wh+j;
                                            bits|=std::bit_cast<uint32_t>(py[i])|std::bit_cast<uint32_t>(px[i]);
                                        }
                                        stationary=(bits<<1)==0;
                                    }
                                    if(stationary){
                                        for(;c<last;++c){int ch=rcfa[cm];if(++cm==6)cm=0;float v=rrow[c];
                                            if(all_valid||(std::isfinite(v)&&v<sat_n))native_sample(ch,v,r,c,blk_unit);}
                                    }else break;
                                }
                                if(c==c_end_excl)return;
                            }
                            if (const_shift) {
                                const float ry = float(r) - shift_y;
                                if (ry < 0.0f || ry > float(h - 1)) return;
                                for (; c < c_end_excl; ++c) {
                                    const int ch = rcfa[cm]; if (++cm == 6) cm = 0;
                                    const float v = rrow[c];
                                    if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                                    accum_sample(ch, v, ry, float(c) - shift_x, blk_unit);
                                }
                                return;
                            }
                            if (py && px) {
                                for (; c + 4 <= c_end_excl; c += 4) {
                                    float ry4[4], rx4[4];
                                    detail::inverse_flow4(py, px, hh, wh, float(r), float(c), ry4, rx4);
                                    for (int l = 0; l < 4; ++l) {
                                        const int ch = rcfa[cm]; if (++cm == 6) cm = 0;
                                        const float v = rrow[c + l];
                                        if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                                        accum_sample(ch, v, ry4[l], rx4[l], blk_unit);
                                    }
                                }
                            }
                            for (; c < c_end_excl; ++c) {
                                const int ch = rcfa[cm]; if (++cm == 6) cm = 0;
                                const float v = rrow[c];
                                if (!all_valid && (!std::isfinite(v) || !(v < sat_n))) continue;
                                float ry = float(r), rx = float(c);
                                if (py && px) detail::inverse_flow(fy, fx, n, hh, wh, float(r), float(c), ry, rx);
                                accum_sample(ch, v, ry, rx, blk_unit);
                            }
                        };

                        const auto& index = source_index[n];
                        const bool fn_unit = frame_unit_mw[n] != 0;
                        if (index.offsets.empty()) {
                            const float s_inv = 1.0f / float(scale);
                            const int pad = int(std::ceil(margin_px * s_inv)) + 1;
                            const int sy0 = std::max(0, int(std::floor(s_inv * float(r0) + bounds[n][0])) - pad);
                            const int sy1 = std::min(h - 1, int(std::ceil(s_inv * float(r0 + th) + bounds[n][1])) + pad);
                            const int sx0 = std::max(0, int(std::floor(s_inv * float(c0) + bounds[n][2])) - pad);
                            const int sx1 = std::min(w - 1, int(std::ceil(s_inv * float(c0 + tw) + bounds[n][3])) + pad);
                            for (int r = sy0; r <= sy1; ++r) {
                                const uint8_t* rcfa = cfa + (r % 6) * 6;
                                accum_span(r, sx0, sx1 + 1, rcfa, fn_unit);
                            }
                        } else {
                            const int block = detail::IbpSourceIndex::block;
                            std::size_t begin = index.offsets[ti], end = index.offsets[ti + 1];
                            while (begin < end) {
                                const int block_row = int(index.blocks[begin] & 0x7FFFFFFFu) / index.columns;
                                std::size_t next = begin + 1;
                                while (next < end && int(index.blocks[next] & 0x7FFFFFFFu) / index.columns == block_row) ++next;
                                for (int r = block_row * block; r < std::min(h, (block_row + 1) * block); ++r) {
                                    const uint8_t* rcfa = cfa + (r % 6) * 6;
                                    std::size_t k = begin;
                                    while (k < next) {
                                        const uint32_t pk = index.blocks[k];
                                        const bool blk_unit = fn_unit || ((pk & 0x80000000u) != 0);
                                        int col_blk = int((pk & 0x7FFFFFFFu) % index.columns);
                                        const int x_beg = col_blk * block;
                                        ++k;
                                        while (k < next) {
                                            const uint32_t pk2 = index.blocks[k];
                                            const bool blk_unit2 = fn_unit || ((pk2 & 0x80000000u) != 0);
                                            const int col_blk2 = int((pk2 & 0x7FFFFFFFu) % index.columns);
                                            if (col_blk2 != col_blk + 1 || blk_unit2 != blk_unit) break;
                                            col_blk = col_blk2;
                                            ++k;
                                        }
                                        accum_span(r, x_beg, std::min(w, (col_blk + 1) * block), rcfa, blk_unit);
                                    }
                                }
                                begin = next;
                            }
                        }
                    }
                    stats[ti] = local_stat;
                }
            });
        };

        auto finalize_gls_band = [&](int nr_band) {
            const int b_tiles = nr_band * nc;
            const std::size_t sub_base_all = std::size_t(nr_band) * nc * heraw_m5a::kM5aTileStatsStride;
            for (int t = 0; t < b_tiles; ++t) {
                uint32_t* tp = band_tstats.data() + std::size_t(t) * heraw_m5a::kM5aTileStatsStride;
                const uint32_t* sp_tile = band_tstats.data() + sub_base_all + std::size_t(t) * heraw_m5a::kM5aSubAccPerTile;
                float a_tot = 0.0f, b_tot = 0.0f;
                uint32_t cnt_tot = 0u;
                for (int sb = 0; sb < heraw_m5a::kM5aSubBlocks; ++sb) {
                    const uint32_t* sb_acc = sp_tile + std::size_t(sb) * heraw_m5a::kM5aSubAccStride;
                    const uint32_t cnt = sb_acc[8];
                    if (cnt == 0u) continue;
                    const float s_vv = heraw_m5a::decode_u64_q16_f32(sb_acc[0], sb_acc[1]);
                    const float s_vr = heraw_m5a::decode_i64_q16_f32(sb_acc[2], sb_acc[3]);
                    const float s_uv = heraw_m5a::decode_i64_q16_f32(sb_acc[4], sb_acc[5]);
                    const float s_ur = heraw_m5a::decode_i64_q16_f32(sb_acc[6], sb_acc[7]);
                    float a_sb = 0.0f, b_sb = 0.0f;
                    heraw_m5a::eval_woodbury_rank1_inner<float>(s_vv, s_vr, s_uv, s_ur, float(cnt), t_shared, a_sb, b_sb);
                    a_tot += a_sb;
                    b_tot += b_sb;
                    cnt_tot += cnt;
                }
                a_tot = std::max(0.0f, a_tot);
                heraw_m5a::encode_i64_q16(double(b_tot), tp[136], tp[137]);
                heraw_m5a::encode_u64_q16(double(a_tot), tp[138], tp[139]);
                tp[140] = cnt_tot;
                const float b_dec = heraw_m5a::decode_i64_q16_f32(tp[136], tp[137]);
                const float a_dec = heraw_m5a::decode_u64_q16_f32(tp[138], tp[139]);
                const float alpha_g = heraw_m5a::eval_gls_gate_alpha<float>(b_dec, a_dec, k_gls);
                tp[141] = uint32_t(std::lround(alpha_g * 65536.0f));
                tp[142] = 0u;
                tp[143] = 0u;
            }
        };

        auto run_update_band = [&](int band_y0, int band_h, int /*tr_b0*/, int nr_band,
                                   int rgb_in_y0, bool propose_only,
                                   float* dst_buf, std::size_t& out_chg, double& out_rms_sq) {
            const float inv_g = 1.0f / (262144.0f * v_scale * q_scale);
            const float inv_m = 1.0f / (16384.0f * v_scale * q_scale);
            const float wbr = std::max(0.25f, opts.wb_r), wbb = std::max(0.25f, opts.wb_b);
            const float inv_wbr = 1.0f / wbr, inv_wbb = 1.0f / wbb;
            const float inv_wbr2 = inv_wbr * inv_wbr, inv_wbb2 = inv_wbb * inv_wbb;
            const float reg_mul = propose_only ? prop_ratio : 1.0f;
            const float k_pi_g = k_pi_g_base * reg_mul;
            const float k_pi_c_coarse = k_pi_c_coarse_base * reg_mul;
            const float k_pi_c = k_pi_c_base * reg_mul;
            const int nr_loc = std::max(1, (band_h + tile - 1) / tile);

            auto eval_tile_chi2 = [&](int tr_i, int tc_i) -> float {
                const uint32_t* tp = band_tstats.data() + std::size_t(tr_i * nc + tc_i) * heraw_m5a::kM5aTileStatsStride;
                const uint32_t t_cnt = tp[2];
                float t_chi2 = 0.0f;
                if (t_cnt > 0u) {
                    const float tot = float(tp[1]) * 4294967296.0f + float(tp[0]);
                    t_chi2 = (tot / 256.0f) / float(t_cnt);
                }
                float max_sub = 0.0f;
                for (int sb = 0; sb < 64; ++sb) {
                    const uint32_t sc = tp[70 + sb];
                    if (sc >= 32u) max_sub = std::max(max_sub, (float(tp[6 + sb]) / 16.0f) / float(sc));
                }
                return std::max(t_chi2, 0.80f * max_sub);
            };
            auto eval_tile_alpha = [&](int tr_i, int tc_i) -> float {
                const uint32_t* tp = band_tstats.data() + std::size_t(tr_i * nc + tc_i) * heraw_m5a::kM5aTileStatsStride;
                const float b_q = heraw_m5a::decode_i64_q16_f32(tp[136], tp[137]);
                const float a_q = heraw_m5a::decode_u64_q16_f32(tp[138], tp[139]);
                return heraw_m5a::eval_gls_gate_alpha<float>(b_q, a_q, k_gls);
            };

            const int b_tiles = nr_band * nc;
            std::vector<float> chi_field,alpha_field;
            if(!propose_only){
                chi_field.resize(b_tiles);alpha_field.resize(b_tiles);bool active=false;
                for(int k=0;k<b_tiles;++k){
                    chi_field[k]=eval_tile_chi2(k/nc,k%nc);
                    alpha_field[k]=chi_field[k]>0.5f*tau_morozov ? eval_tile_alpha(k/nc,k%nc) : 0.f;
                    active|=alpha_field[k]!=0.f;
                }
                // All interpolation weights are nonnegative and all four original alphas are 0.
                // Copy this band; the Jacobian and diagnostic pass still run normally.
                if(!active){
                    std::copy_n(rgb_band_in.data()+std::size_t(band_y0-rgb_in_y0)*row_floats,
                                std::size_t(band_h)*row_floats,dst_buf);
                    out_chg=0;out_rms_sq=0.;return;
                }
            }
            std::vector<double> t_rms(b_tiles, 0.0);
            std::vector<std::size_t> t_chg(b_tiles, 0);
            detail::run(b_tiles, execution, [&](int f, int l) {
                for (int bi = f; bi < l; ++bi) {
                    const int tr_loc = bi / nc;
                    const int tc = bi % nc;
                    const int y0_loc = tr_loc * tile;
                    const int y1_loc = std::min(band_h, y0_loc + tile);
                    const int x0_loc = tc * tile;
                    const int x1_loc = std::min(w_out, x0_loc + tile);
                    double loc_rms = 0.0;
                    std::size_t loc_chg = 0;
                    const float wy3[3] = {1.0f, 2.0f, 1.0f};
                    const float wy5[5] = {1.0f, 2.0f, 2.0f, 2.0f, 1.0f};

                    for (int gy = y0_loc; gy < y1_loc; ++gy) {
                        const int in_y = gy + band_y0 - rgb_in_y0;
                        const int gy_m1 = std::max(0, gy - 1), gy_p1 = std::min(band_h - 1, gy + 1);
                        const int gy_m2 = std::max(0, gy - 2), gy_p2 = std::min(band_h - 1, gy + 2);
                        const int ys3[3] = {gy_m1, gy, gy_p1};
                        const int ys5[5] = {gy_m2, gy_m1, gy, gy_p1, gy_p2};

                        const float tfy = (float(gy) + 0.5f) / float(tile) - 0.5f;
                        const int tr0 = std::clamp(int(std::floor(tfy)), 0, nr_loc - 1);
                        const int tr1 = std::clamp(tr0 + 1, 0, nr_loc - 1);
                        const float wy_t = detail::clamp01(tfy - float(tr0));

                        for (int gx = x0_loc; gx < x1_loc; ++gx) {
                            const std::size_t in_off = (std::size_t(in_y) * w_out + gx) * 3;
                            const std::size_t out_off = (std::size_t(gy) * w_out + gx) * 3;
                            const float cur_r = rgb_band_in[in_off + 0];
                            const float cur_g = rgb_band_in[in_off + 1];
                            const float cur_b = rgb_band_in[in_off + 2];
                            const std::size_t p6 = (std::size_t(gy) * w_out + gx) * 6;
                            const float g0 = float(gm_i32[p6 + 0]) * inv_g * inv_wbr;
                            const float g1 = float(gm_i32[p6 + 1]) * inv_g;
                            const float g2 = float(gm_i32[p6 + 2]) * inv_g * inv_wbb;
                            const float m0 = float(gm_i32[p6 + 3]) * inv_m * inv_wbr2;
                            const float m1 = float(gm_i32[p6 + 4]) * inv_m;
                            const float m2 = float(gm_i32[p6 + 5]) * inv_m * inv_wbb2;

                            float tile_gain = 1.0f;
                            if (!propose_only) {
                                const float tfx = (float(gx) + 0.5f) / float(tile) - 0.5f;
                                const int tc0 = std::clamp(int(std::floor(tfx)), 0, nc - 1);
                                const int tc1 = std::clamp(tc0 + 1, 0, nc - 1);
                                const float wx_t = detail::clamp01(tfx - float(tc0));
                                const float c_ref = chi_field[tr_loc*nc+tc];
                                const int trs[4] = {tr0, tr0, tr1, tr1};
                                const int tcs[4] = {tc0, tc1, tc0, tc1};
                                const float wbs[4] = {(1.0f - wy_t) * (1.0f - wx_t), (1.0f - wy_t) * wx_t,
                                                      wy_t * (1.0f - wx_t), wy_t * wx_t};
                                float num_a = 0.0f, den_a = 0.0f;
                                for (int q = 0; q < 4; ++q) {
                                    if (wbs[q] <= 0.0f) continue;
                                    const float c_q = chi_field[trs[q]*nc+tcs[q]];
                                    const float dc_q = c_q - c_ref;
                                    const float w_compat = 1.0f / (1.0f + (dc_q * dc_q) / std::max(1.0f, c_ref * c_ref));
                                    const float a_q = alpha_field[trs[q]*nc+tcs[q]];
                                    num_a += wbs[q] * w_compat * a_q;
                                    den_a += wbs[q] * w_compat;
                                }
                                const float alpha_interp = (den_a > 1e-12f) ? (num_a / den_a) : 0.0f;
                                tile_gain = std::clamp(n_eff_mod * alpha_interp, 0.0f, 1.0f);
                            }

                            if (tile_gain <= 0.0f || (m0 + m1 + m2) <= 0.0f) {
                                if (propose_only) {
                                    dst_buf[out_off + 0] = 0.0f;
                                    dst_buf[out_off + 1] = 0.0f;
                                    dst_buf[out_off + 2] = 0.0f;
                                } else {
                                    dst_buf[out_off + 0] = cur_r;
                                    dst_buf[out_off + 1] = cur_g;
                                    dst_buf[out_off + 2] = cur_b;
                                }
                                continue;
                            }

                            const float nv = std::max(1e-10f, noise.variance(cur_g));
                            const float thr9 = 9.0f * nv;
                            const int gx_m1 = std::max(0, gx - 1), gx_p1 = std::min(w_out - 1, gx + 1);
                            const int xs3[3] = {gx_m1, gx, gx_p1};

                            float mr_wb = 0.0f, mg_3 = 0.0f, mb_wb = 0.0f;
                            float vr_3[9], vg_3[9], vb_3[9];
                            int k9 = 0;
                            for (int dy = 0; dy < 3; ++dy) {
                                const int ny_in = ys3[dy] + band_y0 - rgb_in_y0;
                                const float* n_rgb = rgb_band_in.data() + std::size_t(ny_in) * row_floats;
                                for (int dx = 0; dx < 3; ++dx) {
                                    const float* px3 = n_rgb + std::size_t(xs3[dx]) * 3;
                                    const float rv_w = wbr * px3[0], gv_w = px3[1], bv_w = wbb * px3[2];
                                    vr_3[k9] = rv_w; vg_3[k9] = gv_w; vb_3[k9] = bv_w;
                                    mr_wb += rv_w; mg_3 += gv_w; mb_wb += bv_w;
                                    ++k9;
                                }
                            }
                            mr_wb *= (1.0f / 9.0f); mg_3 *= (1.0f / 9.0f); mb_wb *= (1.0f / 9.0f);
                            float cov_rg = 0.0f, cov_bg = 0.0f, var_g3 = 0.0f;
                            for (int q = 0; q < 9; ++q) {
                                const float dg_q = vg_3[q] - mg_3;
                                var_g3 += dg_q * dg_q;
                                cov_rg += (vr_3[q] - mr_wb) * dg_q;
                                cov_bg += (vb_3[q] - mb_wb) * dg_q;
                            }
                            var_g3 *= (1.0f / 9.0f); cov_rg *= (1.0f / 9.0f); cov_bg *= (1.0f / 9.0f);
                            const float vg_sig = std::max(0.0f, var_g3 - 0.5f * nv);
                            const float vg_gate = std::max(6.0f * nv, 1.5e-4f);
                            float beta_r = 1.0f, beta_b = 1.0f;
                            if (vg_sig > vg_gate) {
                                const float t_g = detail::clamp01((vg_sig - vg_gate) / vg_gate);
                                const float g_s = t_g * t_g * (3.0f - 2.0f * t_g);
                                if (cov_rg < 0.45f * vg_sig) {
                                    const float raw_r = detail::clamp01(std::max(0.0f, cov_rg) / vg_sig);
                                    const float t_c = detail::clamp01((0.45f * vg_sig - cov_rg) / (0.30f * vg_sig));
                                    beta_r = 1.0f - (g_s * t_c * t_c * (3.0f - 2.0f * t_c)) * (1.0f - raw_r);
                                }
                                if (cov_bg < 0.45f * vg_sig) {
                                    const float raw_b = detail::clamp01(std::max(0.0f, cov_bg) / vg_sig);
                                    const float t_c = detail::clamp01((0.45f * vg_sig - cov_bg) / (0.30f * vg_sig));
                                    beta_b = 1.0f - (g_s * t_c * t_c * (3.0f - 2.0f * t_c)) * (1.0f - raw_b);
                                }
                            }

                            const float c_rg = wbr * cur_r - beta_r * cur_g;
                            const float c_bg = wbb * cur_b - beta_b * cur_g;
                            float srn = 0.0f, srm = 0.0f, sbn = 0.0f, sbm = 0.0f;
                            for (int dy = 0; dy < 3; ++dy) {
                                const int ny = ys3[dy];
                                const int ny_in = ny + band_y0 - rgb_in_y0;
                                const float* n_rgb = rgb_band_in.data() + std::size_t(ny_in) * row_floats;
                                const std::size_t gm_ro = std::size_t(ny) * w_out;
                                for (int dx = 0; dx < 3; ++dx) {
                                    const int nx = xs3[dx];
                                    const float kw = wy3[dy] * wy3[dx];
                                    const float n_r_wb = wbr * n_rgb[std::size_t(nx) * 3 + 0];
                                    const float n_g = n_rgb[std::size_t(nx) * 3 + 1];
                                    const float n_b_wb = wbb * n_rgb[std::size_t(nx) * 3 + 2];
                                    const std::size_t np6 = (gm_ro + std::size_t(nx)) * 6;
                                    const float ng0 = float(gm_i32[np6 + 0]) * inv_g * inv_wbr;
                                    const float ng1 = float(gm_i32[np6 + 1]) * inv_g;
                                    const float ng2 = float(gm_i32[np6 + 2]) * inv_g * inv_wbb;
                                    const float nm0 = float(gm_i32[np6 + 3]) * inv_m * inv_wbr2;
                                    const float nm1 = float(gm_i32[np6 + 4]) * inv_m;
                                    const float nm2 = float(gm_i32[np6 + 5]) * inv_m * inv_wbb2;
                                    if (nm0 + nm1 + nm2 > 0.0f) {
                                        const float pi_gn = k_pi_g / std::max(1e-10f, noise.variance(n_g));
                                        const float dg0_n = (beta_r * ng0 + ng1 + beta_b * ng2) /
                                                            (beta_r * beta_r * nm0 + nm1 + beta_b * beta_b * nm2 + pi_gn);
                                        const float dcr = (n_r_wb - beta_r * n_g) - c_rg;
                                        const float dcb = (n_b_wb - beta_b * n_g) - c_bg;
                                        const float wcr = kw * ((dcr * dcr < thr9) ? 1.0f : (thr9 / (dcr * dcr + 1e-12f)));
                                        const float wcb = kw * ((dcb * dcb < thr9) ? 1.0f : (thr9 / (dcb * dcb + 1e-12f)));
                                        srn += wcr * (ng0 - beta_r * nm0 * dg0_n); srm += wcr * nm0;
                                        sbn += wcb * (ng2 - beta_b * nm2 * dg0_n); sbm += wcb * nm2;
                                    }
                                }
                            }
                            float g1_eff = g1, m1_eff = m1, dg_parity = 0.0f, coh_m5 = 0.0f, peak_g = cur_g, edge_g2 = 0.0f;
                            if (scale > 1) {
                                const int gx_m2 = std::max(0, gx - 2), gx_p2 = std::min(w_out - 1, gx + 2);
                                const int xs5[5] = {gx_m2, gx_m1, gx, gx_p1, gx_p2};
                                float g5[5][5];
                                float row_bar[5] = {}, col_bar[5] = {};
                                for (int dy5 = 0; dy5 < 5; ++dy5) {
                                    const int ny_in = ys5[dy5] + band_y0 - rgb_in_y0;
                                    const float* n_rgb5 = rgb_band_in.data() + std::size_t(ny_in) * row_floats;
                                    for (int dx5 = 0; dx5 < 5; ++dx5) {
                                        const float v5 = n_rgb5[std::size_t(xs5[dx5]) * 3 + 1];
                                        g5[dy5][dx5] = v5;
                                        peak_g = std::max(peak_g, v5);
                                        row_bar[dy5] += wy5[dx5] * v5;
                                        col_bar[dx5] += wy5[dy5] * v5;
                                    }
                                    row_bar[dy5] *= 0.125f;
                                }
                                for (int dx5 = 0; dx5 < 5; ++dx5) col_bar[dx5] *= 0.125f;
                                const float gx1 = 0.5f * (col_bar[3] - col_bar[1]);
                                const float gy1 = 0.5f * (row_bar[3] - row_bar[1]);
                                const float gxx = col_bar[1] - 2.0f * col_bar[2] + col_bar[3];
                                const float gyy = row_bar[1] - 2.0f * row_bar[2] + row_bar[3];
                                const float gxy = 0.25f * (g5[3][3] - g5[3][1] - g5[1][3] + g5[1][1]);
                                const float Txx = gx1 * gx1 + 0.5f * (gxx * gxx + gxy * gxy);
                                const float Tyy = gy1 * gy1 + 0.5f * (gxy * gxy + gyy * gyy);
                                const float Txy = gx1 * gy1 + 0.5f * (gxx + gyy) * gxy;
                                const float tr_T = Txx + Tyy, df_T = Txx - Tyy;
                                const float disc_T = std::sqrt(std::max(0.0f, df_T * df_T + 4.0f * Txy * Txy));
                                const float lam1 = 0.5f * (tr_T + disc_T);
                                edge_g2 = gx1 * gx1 + gy1 * gy1;
                                const float rc0 = 0.5f * (row_bar[0] + row_bar[2]), rc1 = 0.5f * (row_bar[1] + row_bar[3]), rc2 = 0.5f * (row_bar[2] + row_bar[4]);
                                const float cc0 = 0.5f * (col_bar[0] + col_bar[2]), cc1 = 0.5f * (col_bar[1] + col_bar[3]), cc2 = 0.5f * (col_bar[2] + col_bar[4]);
                                const float gx_c = 0.5f * (cc2 - cc0), gy_c = 0.5f * (rc2 - rc0);
                                const float gxx_c = cc0 - 2.0f * cc1 + cc2, gyy_c = rc0 - 2.0f * rc1 + rc2;
                                const float Txx_c = gx_c * gx_c + 0.5f * gxx_c * gxx_c;
                                const float Tyy_c = gy_c * gy_c + 0.5f * gyy_c * gyy_c;
                                const float Txy_c = gx_c * gy_c;
                                const float disc_c = std::sqrt(std::max(0.0f, (Txx_c - Tyy_c) * (Txx_c - Tyy_c) + 4.0f * Txy_c * Txy_c));
                                const float lam2 = std::max(0.0f, 0.5f * ((Txx_c + Tyy_c) - disc_c));
                                float nx_m = 1.0f, ny_m = 0.0f;
                                if (disc_T > 1e-12f) {
                                    const float vx = (df_T >= 0.0f) ? (0.5f * (df_T + disc_T)) : Txy;
                                    const float vy = (df_T >= 0.0f) ? Txy : (0.5f * (-df_T + disc_T));
                                    const float vn = std::sqrt(std::max(1e-18f, vx * vx + vy * vy));
                                    nx_m = vx / vn; ny_m = vy / vn;
                                }
                                coh_m5 = detail::clamp01((lam1 - lam2) / (lam1 + lam2 + 0.025f * nv + 1e-12f));
                                const float aniso_pen = 14.0f * std::max(0.0f, lam1 - lam2);
                                const float iso_pen = 10.0f * lam2;
                                const float thr_lg = 0.25f * nv + 0.40f * lam1 + 1e-12f;
                                const float dg_w = 1.0f - 0.94f * coh_m5;
                                float sg1 = 0.0f, sm1 = 0.0f, sg_bar = 0.0f, swlg = 0.0f;
                                for (int dy5 = 0; dy5 < 5; ++dy5) {
                                    const float oy = float(dy5 - 2);
                                    const std::size_t gm_ro5 = std::size_t(ys5[dy5]) * w_out;
                                    for (int dx5 = 0; dx5 < 5; ++dx5) {
                                        const float ox = float(dx5 - 2);
                                        const float kw5 = wy5[dy5] * wy5[dx5];
                                        const std::size_t np6 = (gm_ro5 + std::size_t(xs5[dx5])) * 6;
                                        const float n_gv = g5[dy5][dx5];
                                        const float dg_l = n_gv - cur_g;
                                        const float un_m = ox * nx_m + oy * ny_m;
                                        const float d2_s = un_m * un_m * aniso_pen + (ox * ox + oy * oy) * iso_pen + dg_w * dg_l * dg_l;
                                        const float wlg = kw5 * ((d2_s < thr_lg) ? 1.0f : (thr_lg / (d2_s + 1e-12f)));
                                        sg1 += wlg * (float(gm_i32[np6 + 1]) * inv_g);
                                        sm1 += wlg * (float(gm_i32[np6 + 4]) * inv_m);
                                        sg_bar += wlg * n_gv;
                                        swlg += wlg;
                                    }
                                }
                                const float inv_swlg = 1.0f / std::max(1e-6f, swlg);
                                g1_eff = sg1 * inv_swlg;
                                m1_eff = sm1 * inv_swlg;
                                dg_parity = 0.98f * coh_m5 * ((sg_bar * inv_swlg) - cur_g);
                            } else {
                                for (int q = 0; q < 9; ++q) peak_g = std::max(peak_g, vg_3[q]);
                                const float gx1 = 0.5f * (vg_3[5] - vg_3[3]);
                                const float gy1 = 0.5f * (vg_3[7] - vg_3[1]);
                                edge_g2 = gx1 * gx1 + gy1 * gy1;
                            }
                            const float edge_k = (scale > 1) ? 0.35f : 0.12f;
                            const float edge_reg_r = 1.0f + beta_r * beta_r * edge_k * (edge_g2 / nv);
                            const float edge_reg_b = 1.0f + beta_b * beta_b * edge_k * (edge_g2 / nv);
                            const float dCr_bar = srn / (srm + (k_pi_c_coarse * edge_reg_r) / nv);
                            const float dCb_bar = sbn / (sbm + (k_pi_c_coarse * edge_reg_b) / nv);
                            const float pi_g = k_pi_g / nv;
                            const float pi_cr = (k_pi_c * edge_reg_r) / nv;
                            const float pi_cb = (k_pi_c * edge_reg_b) / nv;
                            const float alpha_r = pi_cr / (m0 + pi_cr);
                            const float alpha_b = pi_cb / (m2 + pi_cb);
                            const float gr_til = g0 - m0 * dCr_bar;
                            const float gb_til = g2 - m2 * dCb_bar;
                            const float dG = (g1_eff + alpha_r * beta_r * gr_til + alpha_b * beta_b * gb_til) /
                                             (m1_eff + pi_g + alpha_r * beta_r * beta_r * m0 + alpha_b * beta_b * beta_b * m2);
                            float dCr = dCr_bar + (gr_til - m0 * beta_r * dG) / (m0 + pi_cr);
                            float dCb = dCb_bar + (gb_til - m2 * beta_b * dG) / (m2 + pi_cb);
                            if (sat0_eff < 1.0e5f && peak_g > 0.94f * sat0_eff) {
                                const float th_s = detail::clamp01((peak_g - 0.94f * sat0_eff) / std::max(1e-5f, 0.055f * sat0_eff));
                                const float freeze = 1.0f - th_s * th_s * (3.0f - 2.0f * th_s);
                                const float f2 = freeze * freeze;
                                dCr *= f2;
                                dCb *= f2;
                                dg_parity *= f2;
                            }
                            const float dg_tot = tile_gain * dG + std::min(1.0f, 2.5f * tile_gain) * dg_parity;
                            const float dr = (beta_r * dg_tot + tile_gain * dCr) * inv_wbr;
                            const float dg = dg_tot;
                            const float db = (beta_b * dg_tot + tile_gain * dCb) * inv_wbb;
                            if (propose_only) {
                                dst_buf[out_off + 0] = dr;
                                dst_buf[out_off + 1] = dg;
                                dst_buf[out_off + 2] = db;
                            } else {
                                dst_buf[out_off + 0] = cur_r + dr;
                                dst_buf[out_off + 1] = cur_g + dg;
                                dst_buf[out_off + 2] = cur_b + db;
                                loc_rms += double(dr) * dr + double(dg) * dg + double(db) * db;
                                if (dr != 0.0f) ++loc_chg;
                                if (dg != 0.0f) ++loc_chg;
                                if (db != 0.0f) ++loc_chg;
                            }
                        }
                    }
                    t_rms[bi] = loc_rms;
                    t_chg[bi] = loc_chg;
                }
            });
            out_rms_sq = 0.0;
            out_chg = 0;
            for (int bi = 0; bi < b_tiles; ++bi) {
                out_rms_sq += t_rms[bi];
                out_chg += t_chg[bi];
            }
        };

        for (int it = 0; it < iterations; ++it) {
            int seam_rows = 0;
            std::size_t iter_chg = 0;
            double before_chi2 = 0.0;
            std::size_t before_cnt = 0;
            for (int b = 0; b < n_batches; ++b) {
                const int tr_b0 = b * nr_band_cap, tr_b1 = std::min(nr, tr_b0 + nr_band_cap);
                const int nr_band = tr_b1 - tr_b0;
                const int band_y0 = tr_b0 * tile;
                const int band_h = std::min(h_out - band_y0, nr_band * tile);
                const int rgb_in_y0 = std::max(0, band_y0 - 6);
                const int rgb_in_h = std::min(h_out, band_y0 + band_h + 6) - rgb_in_y0;

                const int seam_copy = band_y0 - rgb_in_y0;
                if (seam_copy > 0) {
                    const int src_row = std::max(0, seam_rows - seam_copy);
                    std::memcpy(rgb_band_in.data(), seam_prev6.data() + std::size_t(src_row) * row_floats,
                                std::size_t(seam_copy) * row_floats * sizeof(float));
                }
                const int tail_rows = rgb_in_h - seam_copy;
                if (tail_rows > 0) {
                    std::memcpy(rgb_band_in.data() + std::size_t(seam_copy) * row_floats,
                                rgb + std::size_t(band_y0) * row_floats,
                                std::size_t(tail_rows) * row_floats * sizeof(float));
                }

                std::fill_n(band_tstats.data(), std::size_t(nr_band) * nc * heraw_m5a::kM5aTotalU32PerTile, 0u);
                if (N >= 2) {
                    std::fill_n(gm_i32.data(), std::size_t(band_h) * w_out * 6, 0);
                    scatter_parity(band_y0, band_h, tr_b0, nr_band, rgb_in_y0, rgb_in_h,
                                   0, it == 0, false, false);
                    std::size_t dummy_chg = 0;
                    double dummy_rms = 0.0;
                    run_update_band(band_y0, band_h, tr_b0, nr_band, rgb_in_y0, true,
                                    cand_delta.data(), dummy_chg, dummy_rms);
                    scatter_parity(band_y0, band_h, tr_b0, nr_band, rgb_in_y0, rgb_in_h,
                                   1, it == 0, false, true);
                    finalize_gls_band(nr_band);
                } else {
                    scatter_parity(band_y0, band_h, tr_b0, nr_band, rgb_in_y0, rgb_in_h,
                                   -1, it == 0, true, false);
                }

                if (it == 0) {
                    for (int t = 0; t < nr_band * nc; ++t) {
                        const uint32_t* tp = band_tstats.data() + std::size_t(t) * heraw_m5a::kM5aTileStatsStride;
                        if (tp[5] > 0u) {
                            before_chi2 += (double(tp[4]) * 4294967296.0 + double(tp[3])) / 256.0;
                            before_cnt += tp[5];
                        }
                        if (tp[140] > 0u) {
                            ++out.gls_total_tiles;
                            if (tp[141] > 0u) ++out.gls_active_tiles;
                        }
                        if (opts.retain_tile_stats) {
                            std::memcpy(out.m5a_tile_stats_it0.data() + std::size_t(tr_b0 * nc + t) * heraw_m5a::kM5aTileStatsStride,
                                        tp, heraw_m5a::kM5aTileStatsStride * sizeof(uint32_t));
                        }
                    }
                }

                if (N >= 2) {
                    std::size_t b_chg = 0;
                    double b_rms_sq = 0.0;
                    run_update_band(band_y0, band_h, tr_b0, nr_band, rgb_in_y0, false,
                                    rgb_band_out.data(), b_chg, b_rms_sq);
                    const int next_seam = std::min(6, band_h);
                    std::memcpy(seam_prev6.data(),
                                rgb + std::size_t(band_y0 + band_h - next_seam) * row_floats,
                                std::size_t(next_seam) * row_floats * sizeof(float));
                    seam_rows = next_seam;
                    std::memcpy(rgb + std::size_t(band_y0) * row_floats,
                                rgb_band_out.data(),
                                std::size_t(band_h) * row_floats * sizeof(float));
                    out.rms_update += b_rms_sq;
                    out.changed += b_chg;
                    iter_chg += b_chg;
                }
            }

            if (it == 0) {
                out.before = before_chi2;
                out.samples = before_cnt;
                out.peak_scratch_bytes = (rgb_band_in.size() + cand_delta.size() + rgb_band_out.size()) * sizeof(float) +
                                         gm_i32.size() * sizeof(int32_t) + band_tstats.size() * sizeof(uint32_t);
            }
            if (iter_chg == 0) break;
            ++actual_iters;
        }
    }

    // Fisher-complement (1 - phi_Fisher) closed-form 3x3 Color-Jacobian sigma_2(J_x) proximal shrinkage.
    // Operates strictly on non-collinear opponent (R-G, B-G) deviations while keeping G 100% untouched.
    if (opts.jacobian_prox_strength > 0.0f && h_out >= 3 && w_out >= 3) {
        const int band_h = 128;
        const int n_bands = (h_out + band_h - 1) / band_h;
        std::vector<std::vector<float>> seam_above(n_bands), seam_below(n_bands);
        for (int b = 0; b < n_bands; ++b) {
            const int r0 = b * band_h, r1 = std::min(h_out, r0 + band_h);
            const int ra = std::max(0, r0 - 1);
            const int rb = std::min(h_out - 1, r1);
            seam_above[b].assign(rgb + std::size_t(ra) * w_out * 3, rgb + (std::size_t(ra) + 1) * w_out * 3);
            seam_below[b].assign(rgb + std::size_t(rb) * w_out * 3, rgb + (std::size_t(rb) + 1) * w_out * 3);
        }
        std::vector<double> band_rms(n_bands, 0.0);
        std::vector<std::size_t> band_chg(n_bands, 0);
        detail::run(n_bands, execution, [&](int b0, int b1) {
            std::vector<float> buf_m, buf_c, buf_p,drs(w_out),dbs(w_out);
            buf_m.resize(std::size_t(w_out) * 3);
            buf_c.resize(std::size_t(w_out) * 3);
            buf_p.resize(std::size_t(w_out) * 3);
            const std::size_t row_floats = std::size_t(w_out) * 3;
            for (int b = b0; b < b1; ++b) {
                const int r0 = b * band_h, r1 = std::min(h_out, r0 + band_h);
                std::copy_n(seam_above[b].data(), row_floats, buf_m.data());
                std::copy_n(rgb + std::size_t(r0) * row_floats, row_floats, buf_c.data());
                double l_rms = 0.0;
                std::size_t l_chg = 0;
                for (int r = r0; r < r1; ++r) {
                    if (r + 1 < r1) {
                        std::copy_n(rgb + std::size_t(r + 1) * row_floats, row_floats, buf_p.data());
                    } else {
                        std::copy_n(seam_below[b].data(), row_floats, buf_p.data());
                    }
                    float* dst_row = rgb + std::size_t(r) * row_floats;
                    const float* fc_row = opts.fisher_comp ? (opts.fisher_comp + std::size_t(r) * w_out) : nullptr;
                    std::fill_n(drs.data(),w_out,0.f);std::fill_n(dbs.data(),w_out,0.f);
                    for (int c = 0; c < w_out; ++c) {
#if defined(__aarch64__)
// Four independent neighbouring Jacobians. All 9 samples and colour components
// are added in the reference order. The final double sums are scalar and ordered.
if(c>=1&&c+4<w_out){
    using V=float32x4_t;auto spl=[](float a){return vdupq_n_f32(a);};
    auto vmax=[](V a,V b){return vbslq_f32(vcgtq_f32(b,a),b,a);};
    auto vmin=[](V a,V b){return vbslq_f32(vcltq_f32(b,a),b,a);};
    const V z{},one=spl(1.f);V fc=fc_row?vmin(one,vmax(z,vld1q_f32(fc_row+c))):spl(.5f);
    uint32x4_t valid=vcgtq_f32(fc,spl(.02f));
    if(vmaxvq_u32(valid)==0){c+=3;continue;}
    const float* rw[]={buf_m.data(),buf_c.data(),buf_p.data()};float32x4x3_t pix[9];V mr{},mg{},mb{};
    int id=0;for(int j=0;j<3;j++)for(int k=-1;k<=1;k++){
        auto p=vld3q_f32(rw[j]+3*(c+k));pix[id++]=p;
        mr+=p.val[0];mg+=p.val[1];mb+=p.val[2];
    }
    mr*=(1.f/9.f);mg*=(1.f/9.f);mb*=(1.f/9.f);
    V vg{},vr_s{},vb_s{},crg{},cbg{};
    for(int j=0;j<9;j++){V dr=pix[j].val[0]-mr,dg=pix[j].val[1]-mg,db=pix[j].val[2]-mb;
        vg+=dg*dg;vr_s+=dr*dr;vb_s+=db*db;crg+=dr*dg;cbg+=db*dg;}
    V xx{},xy{},yy{};for(int k=0;k<3;k++){V gx=.5f*(pix[5].val[k]-pix[3].val[k]),gy=.5f*(pix[7].val[k]-pix[1].val[k]);
        xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;}
    V df=xx-yy,ds=vsqrtq_f32(vmax(z,df*df+4.f*xy*xy));
    V sig=vmax(z,.5f*((xx+yy)-ds)),m=vmax(z,mg);
    V nv=vmax(spl(1e-12f),noise.read_variance+noise.shot*m+noise.quad*m*m);
    valid=vandq_u32(valid,vorrq_u32(vcgtq_f32(sig,spl(1e-18f)),vcgtq_f32(vg,spl(1e-18f))));
    const V sr=crg/(vg+.5f*nv+1e-18f),sb=cbg/(vg+.5f*nv+1e-18f);
    const V vr=vmax(z,(vr_s-sr*crg)*(1.f/8.f)),vb=vmax(z,(vb_s-sb*cbg)*(1.f/8.f));
    const V iso=vbslq_f32(vcleq_f32(vg,3.f*nv),spl(1.5f),spl(3.f)),wnr=(iso*nv)/(vr+iso*nv+1e-20f),wnb=(iso*nv)/(vb+iso*nv+1e-20f);
    const V dg0=pix[4].val[1]-mg,rr=pix[4].val[0]-(mr+sr*dg0),rb=pix[4].val[2]-(mb+sb*dg0);
    const V ratio=sig/(sig+vmax(spl(1e-18f),2.f*nv)),t=vmin(one,vmax(z,(fc-.12f)*(1.f/.38f)));
    const V eff=fc*t*t*(3.f-2.f*t),pull=eff*opts.jacobian_prox_strength*ratio;
    const V dr=-(pull*wnr)*rr,db=-(pull*wnb)*rb;
    float32x4x3_t out=pix[4];out.val[0]=vbslq_f32(valid,pix[4].val[0]+dr,out.val[0]);
    out.val[2]=vbslq_f32(valid,pix[4].val[2]+db,out.val[2]);vst3q_f32(dst_row+3*c,out);
    vst1q_f32(drs.data()+c,vbslq_f32(valid,dr,z));vst1q_f32(dbs.data()+c,vbslq_f32(valid,db,z));
    c+=3;continue;
}

#endif
                        const float fc = fc_row ? detail::clamp01(fc_row[c]) : 0.5f;
                        if (fc <= 0.02f) continue;
                        const int xm = std::max(0, c - 1), xp = std::min(w_out - 1, c + 1);
                        const int xs[3] = {xm, c, xp};
                        const float* rows3[3] = {buf_m.data(), buf_c.data(), buf_p.data()};

                        float mg = 0.0f, mr = 0.0f, mb = 0.0f;
                        for (int dy = 0; dy < 3; ++dy) {
                            for (int dx = 0; dx < 3; ++dx) {
                                const float* p = rows3[dy] + xs[dx] * 3;
                                mr += p[0]; mg += p[1]; mb += p[2];
                            }
                        }
                        mr *= (1.0f / 9.0f); mg *= (1.0f / 9.0f); mb *= (1.0f / 9.0f);

                        float vg = 0.0f, vr_s = 0.0f, vb_s = 0.0f, crg = 0.0f, cbg = 0.0f;
                        for (int dy = 0; dy < 3; ++dy) {
                            for (int dx = 0; dx < 3; ++dx) {
                                const float* p = rows3[dy] + xs[dx] * 3;
                                const float dr = p[0] - mr, dg = p[1] - mg, db = p[2] - mb;
                                vg += dg * dg; vr_s += dr * dr; vb_s += db * db;
                                crg += dr * dg; cbg += db * dg;
                            }
                        }
                        const float* pc_m = buf_c.data() + xm * 3;
                        const float* pc_p = buf_c.data() + xp * 3;
                        const float* pm_c = buf_m.data() + c * 3;
                        const float* pp_c = buf_p.data() + c * 3;
                        float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;
                        for (int k = 0; k < 3; ++k) {
                            const float gx = 0.5f * (pc_p[k] - pc_m[k]);
                            const float gy = 0.5f * (pp_c[k] - pm_c[k]);
                            gxx += gx * gx; gxy += gx * gy; gyy += gy * gy;
                        }
                        const float df = gxx - gyy;
                        const float disc = std::sqrt(std::max(0.0f, df * df + 4.0f * gxy * gxy));
                        const float sig2_sq = std::max(0.0f, 0.5f * ((gxx + gyy) - disc));
                        const float nv = noise.variance(mg);
                        if (sig2_sq <= 1e-18f && vg <= 1e-18f) continue;

                        const float slp_r = crg / (vg + 0.5f * nv + 1e-18f);
                        const float slp_b = cbg / (vg + 0.5f * nv + 1e-18f);
                        const float vr_perp = std::max(0.0f, (vr_s - slp_r * crg) * (1.0f / 8.0f));
                        const float vb_perp = std::max(0.0f, (vb_s - slp_b * cbg) * (1.0f / 8.0f));
                        const float iso_k = (vg <= 3.0f * nv) ? 1.5f : 3.0f;
                        const float w_nr = (iso_k * nv) / (vr_perp + iso_k * nv + 1e-20f);
                        const float w_nb = (iso_k * nv) / (vb_perp + iso_k * nv + 1e-20f);
                        const float* p0 = buf_c.data() + c * 3;
                        const float dg0 = p0[1] - mg;
                        const float res_r = p0[0] - (mr + slp_r * dg0);
                        const float res_b = p0[2] - (mb + slp_b * dg0);
                        const float ratio = sig2_sq / (sig2_sq + std::max(1e-18f, 2.0f * nv));
                        const float t_fc = detail::clamp01((fc - 0.12f) * (1.0f / 0.38f));
                        const float fc_eff = fc * t_fc * t_fc * (3.0f - 2.0f * t_fc);
                        const float pull = fc_eff * opts.jacobian_prox_strength * ratio;
                        const float dr = -(pull * w_nr) * res_r;
                        const float db = -(pull * w_nb) * res_b;
                        dst_row[c * 3 + 0] = p0[0] + dr;
                        dst_row[c * 3 + 2] = p0[2] + db;
                        drs[c]=dr;dbs[c]=db;
                    }
                    for(int c=0;c<w_out;c++){
                        const float dr=drs[c],db=dbs[c];l_rms+=double(dr)*dr+double(db)*db;
                        l_chg+=dr!=0.f||db!=0.f;
                    }
                    std::swap(buf_m, buf_c);
                    std::swap(buf_c, buf_p);
                }
                band_rms[b] = l_rms;
                band_chg[b] = l_chg;
            }
        });
        for (int b = 0; b < n_bands; ++b) {
            out.rms_update += band_rms[b];
            out.changed += band_chg[b];
        }
    }

    for (const auto& s : stats) detail::add_stats(out, s);
    const auto after_start = std::chrono::steady_clock::now();
    out.worker_seconds[2] = std::chrono::duration<double>(after_start - update_start).count();
    if (actual_iters == 0 && !(opts.jacobian_prox_strength > 0.0f && out.changed > 0)) {
        out.after = out.before;
    } else {
        std::size_t count = 0;
        Execution diag_exec = execution;
        if (diag_exec.diagnostic_stride <= 1 && std::size_t(h) * std::size_t(w) >= 262144) {
            diag_exec.diagnostic_stride = 4;
        }
        const double raw_after = detail::eval_forward_gls_chi2(
            raw, h, w, cfa, fy, fx, mw, noise, rgb, opts, diag_exec, &mapping, frame_all_valid, frame_unit_mw, soft_mul, count);
        out.after = (count > 0 && count != out.samples)
            ? raw_after * (double(out.samples) / double(count))
            : raw_after;
        out.worker_seconds[1] += std::chrono::duration<double>(std::chrono::steady_clock::now() - after_start).count();
    }
    out.rms_update = std::sqrt(out.rms_update / std::max<std::size_t>(1, out.changed));
    out.iterations = actual_iters;
    return out;
}

inline StageStats terminal_optical_deconvolve(
    float* rgb, int h, int w, const std::vector<OpticalZone3Ch>& input_zones,
    const Noise& noise, const TerminalDeconvOptions& opts,
    const Execution& execution = {}
) {
    detail::shape(h, w);
    if (!rgb) throw std::invalid_argument("RGB required");
    if (!std::isfinite(opts.strength) || !std::isfinite(noise.read_variance) ||
        !std::isfinite(noise.shot) || noise.read_variance < 0 || noise.shot < 0)
        throw std::invalid_argument("finite nonnegative noise and strength required");

    StageStats result;
    std::vector<OpticalZone3Ch> zones, fb_zones;
    for (const auto& z : input_zones) {
        const bool ok = z.valid && std::isfinite(z.cx) && std::isfinite(z.cy) &&
                        std::isfinite(z.sigma_major_px) && std::isfinite(z.sigma_minor_px) &&
                        std::isfinite(z.angle_rad) && z.sigma_major_px > 0.0f && z.sigma_minor_px > 0.0f;
        if (ok) zones.push_back(z);
        else ++result.rejected;
    }
    if (opts.fallback_zones) {
        for (const auto& z : *opts.fallback_zones) {
            const bool ok = z.valid && std::isfinite(z.cx) && std::isfinite(z.cy) &&
                            std::isfinite(z.sigma_major_px) && std::isfinite(z.sigma_minor_px) &&
                            std::isfinite(z.angle_rad) && z.sigma_major_px > 0.0f && z.sigma_minor_px > 0.0f;
            if (ok) fb_zones.push_back(z);
        }
    }
    const float str = detail::clamp01(opts.strength);
    if (opts.psf_iters <= 0 || str <= 0.0f || h < 8 || w < 8) return result;
    if (!input_zones.empty() && zones.empty() && opts.olpf_mode == 0) return result;
    if (input_zones.empty() && opts.olpf_mode == 0 && opts.psf_sigma_2x <= 0.0f) return result;

    constexpr int STEP = heraw_m5b::kPouStep;
    constexpr int FFT_N = heraw_m5b::kPouFftN;
    const int n_strips = (h + STEP - 1) / STEP;
    const int nc_pou = (w + STEP - 1) / STEP + 1;
    const int nc_40 = (w + 39) / 40;
    const int max_in_rows = std::max(64, int((128ULL << 20) / std::size_t(std::max(1, w * 12))));
    const int nq_band_cap = std::max(1, std::min({n_strips, (w <= 4096 ? 64 : 16), std::max(1, (max_in_rows - 64) / STEP)}));
    const int max_band_h = std::min(h, nq_band_cap * STEP);
    const int max_in_h = std::min(h, std::max(64, max_band_h + 64));
    const std::size_t row_floats = std::size_t(w) * 3;
    const int n_batches = (n_strips + nq_band_cap - 1) / nq_band_cap;

    const float sig_tgt = (opts.out_scale == 2) ? 0.50f : 0.36f;
    const float psf_sigma_tile = (opts.out_scale == 2) ? opts.psf_sigma_2x : (0.5f * opts.psf_sigma_2x);
    const float max_boost = 1.0f + 0.24f * std::sqrt(float(opts.psf_iters)) * str;
    const double two_pi_over_n = 2.0 * std::numbers::pi_v<double> / double(FFT_N);
    float pou_w[FFT_N];
    for (int i = 0; i < FFT_N; ++i) pou_w[i] = heraw_m5b::pou_hann64(i);

    struct alignas(64) TileWork {
        float rr[4096]{}, rg[4096]{}, rb[4096]{};
        float fr_re[4096]{}, fr_im[4096]{};
        float fg_re[4096]{}, fg_im[4096]{};
        float fb_re[4096]{}, fb_im[4096]{};
        float col_re[64]{}, col_im[64]{};
    };

    std::vector<float> band_in(std::size_t(max_in_h) * row_floats, 0.0f);
    std::vector<float> band_dec(std::size_t(max_band_h) * row_floats, 0.0f);
    std::vector<float> band_tact(std::size_t(nq_band_cap + 1) * nc_pou, 0.0f);
    std::vector<float> seam_prev64(64 * row_floats, 0.0f);
    int seam_rows = 0;

    for (int b = 0; b < n_batches; ++b) {
        const int qb0 = b * nq_band_cap;
        const int nq_band = std::min(n_strips - qb0, nq_band_cap);
        const int nr_band = nq_band + 1;
        const int band_y0 = qb0 * STEP;
        const int band_h = std::min(h - band_y0, nq_band * STEP);
        int min_gy = std::max(0, band_y0 - 32);
        int max_gy = std::min(h - 1, band_y0 + band_h - 1);
        for (int y = band_y0 - 32; y <= band_y0 + nq_band * STEP + 31; ++y) {
            const int ry = detail::reflect_clamp(y, h);
            min_gy = std::min(min_gy, ry);
            max_gy = std::max(max_gy, ry);
        }
        const int in_y0 = min_gy;
        const int in_h = max_gy - min_gy + 1;
        if (int(band_in.size()) < int(std::size_t(in_h) * row_floats)) {
            band_in.resize(std::size_t(in_h) * row_floats, 0.0f);
        }

        const int seam_copy = std::min(seam_rows, std::max(0, band_y0 - in_y0));
        if (seam_copy > 0) {
            const int src_row = std::max(0, seam_rows - seam_copy);
            std::memcpy(band_in.data(), seam_prev64.data() + std::size_t(src_row) * row_floats,
                        std::size_t(seam_copy) * row_floats * sizeof(float));
        }
        const int tail_rows = in_h - seam_copy;
        if (tail_rows > 0) {
            std::memcpy(band_in.data() + std::size_t(seam_copy) * row_floats,
                        rgb + std::size_t(in_y0 + seam_copy) * row_floats,
                        std::size_t(tail_rows) * row_floats * sizeof(float));
        }

        std::fill_n(band_dec.data(), std::size_t(band_h) * row_floats, 0.0f);
        std::fill_n(band_tact.data(), std::size_t(nr_band) * nc_pou, 0.0f);

        auto accum_pou_orig = [&](int tile_y0, int tile_x0) {
            for (int r = 0; r < FFT_N; ++r) {
                const int gy = tile_y0 + r;
                if (gy < band_y0 || gy >= band_y0 + band_h) continue;
                const float wy = pou_w[r];
                const int sy = std::clamp(gy - in_y0, 0, in_h - 1);
                const float* srow = band_in.data() + std::size_t(sy) * row_floats;
                float* drow = band_dec.data() + std::size_t(gy - band_y0) * row_floats;
                for (int c = 0; c < FFT_N; ++c) {
                    const int gx = tile_x0 + c;
                    if (gx < 0 || gx >= w) continue;
                    const float wgt = wy * pou_w[c];
                    drow[gx * 3 + 0] += wgt * srow[gx * 3 + 0];
                    drow[gx * 3 + 1] += wgt * srow[gx * 3 + 1];
                    drow[gx * 3 + 2] += wgt * srow[gx * 3 + 2];
                }
            }
        };

        for (int py = 0; py < 2; ++py) {
            for (int px = 0; px < 2; ++px) {
                const int pr_cnt = (nr_band - py + 1) / 2;
                const int pc_cnt = (nc_pou - px + 1) / 2;
                const int p_tot = pr_cnt * pc_cnt;
                if (p_tot <= 0) continue;
                detail::run(p_tot, execution, [&](int f, int l) {
                    auto tw_ptr = std::make_unique<TileWork>();
                    TileWork& tw = *tw_ptr;
                    for (int idx_p = f; idx_p < l; ++idx_p) {
                        const int tr_loc = py + 2 * (idx_p / pc_cnt);
                        const int tc = px + 2 * (idx_p % pc_cnt);
                        const int tr = qb0 + tr_loc;
                        const int tile_y0 = tr * STEP - STEP;
                        const int tile_x0 = tc * STEP - STEP;
                        const int box_top = std::clamp(tile_y0 + 12, 0, h - 1);
                        const int box_bot = std::clamp(tile_y0 + 52, box_top + 1, h);
                        const int box_left = std::clamp(tile_x0 + 12, 0, w - 1);
                        const int box_right = std::clamp(tile_x0 + 52, box_left + 1, w);
                        const int eff_full_h = (opts.full_h > 0) ? opts.full_h : h;
                        const float norm_cy = (float(opts.origin_y) + float(box_top + box_bot) * 0.5f) / float(eff_full_h);
                        const float norm_cx = float(box_left + box_right) * 0.5f / float(w);

                        double g_mean = 0.0;
                        for (int r = 0; r < FFT_N; ++r) {
                            const int gy = detail::reflect_clamp(tile_y0 + r, h);
                            const int sy = std::clamp(gy - in_y0, 0, in_h - 1);
                            const float* srow = band_in.data() + std::size_t(sy) * row_floats;
                            const std::size_t roff = std::size_t(r) * FFT_N;
                            for (int c = 0; c < FFT_N; ++c) {
                                const int gx = detail::reflect_clamp(tile_x0 + c, w);
                                const float gv = srow[gx * 3 + 1];
                                tw.rg[roff + c] = gv;
                                g_mean += double(gv);
                            }
                        }
                        g_mean /= double(FFT_N * FFT_N);

                        for (int r = 0; r < FFT_N; ++r) {
                            float reg[64], img[64]{};
                            const std::size_t roff = std::size_t(r) * FFT_N;
                            std::copy_n(tw.rg + roff, FFT_N, reg);
                            detail::fft64_complex(reg, img, false);
                            std::copy_n(reg, FFT_N, tw.fg_re + roff);
                            std::copy_n(img, FFT_N, tw.fg_im + roff);
                        }
                        auto col_fft = [&](float* f_re, float* f_im, bool inv) {
                            for (int kx = 0; kx < FFT_N; ++kx) {
                                for (int ky = 0; ky < FFT_N; ++ky) {
                                    tw.col_re[ky] = f_re[std::size_t(ky) * FFT_N + kx];
                                    tw.col_im[ky] = f_im[std::size_t(ky) * FFT_N + kx];
                                }
                                detail::fft64_complex(tw.col_re, tw.col_im, inv);
                                for (int ky = 0; ky < FFT_N; ++ky) {
                                    f_re[std::size_t(ky) * FFT_N + kx] = tw.col_re[ky];
                                    f_im[std::size_t(ky) * FFT_N + kx] = tw.col_im[ky];
                                }
                            }
                        };
                        col_fft(tw.fg_re, tw.fg_im, false);

                        double hf_sum = 0.0, b_sum[3]{};
                        int hf_cnt = 0, b_cnt[3]{};
                        for (int ky = 0; ky < FFT_N; ++ky) {
                            const int sy = (ky <= 32) ? ky : (ky - 64);
                            for (int kx = 0; kx < FFT_N; ++kx) {
                                const int sx = (kx <= 32) ? kx : (kx - 64);
                                const int r2 = sy * sy + sx * sx;
                                if (r2 == 0) continue;
                                const std::size_t idx = std::size_t(ky) * FFT_N + kx;
                                const double p = double(tw.fg_re[idx]) * tw.fg_re[idx] + double(tw.fg_im[idx]) * tw.fg_im[idx];
                                if (r2 >= 36 && r2 <= 400) { hf_sum += p; ++hf_cnt; }
                                const int bb = (r2 <= 36) ? 0 : ((r2 <= 196) ? 1 : 2);
                                b_sum[bb] += p;
                                ++b_cnt[bb];
                            }
                        }
                        const float var_g = noise.variance(float(g_mean));
                        const float p_hf = hf_cnt > 0 ? float(hf_sum / double(hf_cnt)) : 0.0f;
                        const float p_nse = float(FFT_N * FFT_N) * var_g;
                        const float g_bokeh_spec = opts.is_astro ? 1.0f : detail::clamp01((p_hf - 2.0f * p_nse) / (2.0f * p_nse + 1e-12f));
                        const float alpha = str * g_bokeh_spec;

                        float focus_gate_max = 1.0f;
                        float tile_n_eff = opts.n_eff_burst;
                        float tile_phi = 1.0f;
                        const bool has_half_grid = (opts.focus_h > 0 && opts.focus_w > 0);
                        const bool has_focus = (opts.focus_half != nullptr && has_half_grid && !opts.is_astro);
                        const float f_scale_y = has_half_grid ? (float(opts.focus_h) / float(h)) : 0.0f;
                        const float f_scale_x = has_half_grid ? (float(opts.focus_w) / float(w)) : 0.0f;
                        if (has_half_grid && (has_focus || opts.n_eff_half != nullptr || opts.phi_half != nullptr)) {
                            if (has_focus) focus_gate_max = 0.0f;
                            double ne_sum = 0.0, ph_sum = 0.0;
                            int hm_cnt = 0;
                            const int fy0 = std::max(0, int(std::floor((float(box_top) + 0.5f) * f_scale_y - 0.5f)));
                            const int fy1 = std::min(opts.focus_h - 1, int(std::floor((float(box_bot - 1) + 0.5f) * f_scale_y - 0.5f)) + 1);
                            const int fx0 = std::max(0, int(std::floor((float(box_left) + 0.5f) * f_scale_x - 0.5f)));
                            const int fx1 = std::min(opts.focus_w - 1, int(std::floor((float(box_right - 1) + 0.5f) * f_scale_x - 0.5f)) + 1);
                            for (int fy_i = fy0; fy_i <= fy1; ++fy_i) {
                                const std::size_t h_roff = std::size_t(fy_i) * opts.focus_w;
                                for (int fx_i = fx0; fx_i <= fx1; ++fx_i) {
                                    if (has_focus) focus_gate_max = std::max(focus_gate_max, detail::clamp01((opts.focus_half[h_roff + fx_i] - 0.02f) / 0.12f));
                                    if (opts.n_eff_half) ne_sum += double(opts.n_eff_half[h_roff + fx_i]);
                                    if (opts.phi_half) ph_sum += double(opts.phi_half[h_roff + fx_i]);
                                    ++hm_cnt;
                                }
                            }
                            if (hm_cnt > 0) {
                                if (opts.n_eff_half) tile_n_eff = float(ne_sum / double(hm_cnt));
                                if (opts.phi_half) tile_phi = float(ph_sum / double(hm_cnt));
                            }
                        }
                        const float mf_snr_gate = detail::clamp01((tile_n_eff - 1.05f) * (1.0f / 2.95f)) *
                            ((opts.out_scale == 2 && opts.phi_half != nullptr) ? detail::clamp01(tile_phi * (1.0f / 0.35f)) : 1.0f);
                        const float eff_shelf_k = opts.photo_shelf_k * mf_snr_gate;
                        if (str * focus_gate_max <= 1e-4f) {
                            band_tact[std::size_t(tr_loc) * nc_pou + tc] = 0.0f;
                            accum_pou_orig(tile_y0, tile_x0);
                            continue;
                        }

                        double r_acc = 0.0, b_acc = 0.0;
                        for (int r = 0; r < FFT_N; ++r) {
                            const int gy = detail::reflect_clamp(tile_y0 + r, h);
                            const int sy = std::clamp(gy - in_y0, 0, in_h - 1);
                            const float* srow = band_in.data() + std::size_t(sy) * row_floats;
                            const std::size_t roff = std::size_t(r) * FFT_N;
                            float re1[64], im1[64];
                            for (int c = 0; c < FFT_N; ++c) {
                                const int gx = detail::reflect_clamp(tile_x0 + c, w);
                                const float rv = srow[gx * 3 + 0], bv = srow[gx * 3 + 2];
                                tw.rr[roff + c] = rv;
                                tw.rb[roff + c] = bv;
                                r_acc += double(rv);
                                b_acc += double(bv);
                                re1[c] = rv;
                                im1[c] = bv;
                            }
                            detail::fft64_complex(re1, im1, false);
                            tw.fr_re[roff] = re1[0]; tw.fr_im[roff] = 0.0f;
                            tw.fb_re[roff] = im1[0]; tw.fb_im[roff] = 0.0f;
                            for (int k = 1; k < FFT_N; ++k) {
                                const int kc = FFT_N - k;
                                tw.fr_re[roff + k] = 0.5f * (re1[k] + re1[kc]);
                                tw.fr_im[roff + k] = 0.5f * (im1[k] - im1[kc]);
                                tw.fb_re[roff + k] = 0.5f * (im1[k] + im1[kc]);
                                tw.fb_im[roff + k] = 0.5f * (re1[kc] - re1[k]);
                            }
                        }
                        col_fft(tw.fr_re, tw.fr_im, false);
                        col_fft(tw.fb_re, tw.fb_im, false);

                        double hf_sum_c[3] = {0.0, hf_sum, 0.0};
                        double b_sum_c[3][3] = {{0, 0, 0}, {b_sum[0], b_sum[1], b_sum[2]}, {0, 0, 0}};
                        for (int ky = 0; ky < FFT_N; ++ky) {
                            const int sy = (ky <= 32) ? ky : (ky - 64);
                            for (int kx = 0; kx < FFT_N; ++kx) {
                                const int sx = (kx <= 32) ? kx : (kx - 64);
                                const int r2 = sy * sy + sx * sx;
                                if (r2 == 0) continue;
                                const std::size_t idx = std::size_t(ky) * FFT_N + kx;
                                const double pr = double(tw.fr_re[idx]) * tw.fr_re[idx] + double(tw.fr_im[idx]) * tw.fr_im[idx];
                                const double pb = double(tw.fb_re[idx]) * tw.fb_re[idx] + double(tw.fb_im[idx]) * tw.fb_im[idx];
                                if (r2 >= 36 && r2 <= 400) { hf_sum_c[0] += pr; hf_sum_c[2] += pb; }
                                const int bb = (r2 <= 36) ? 0 : ((r2 <= 196) ? 1 : 2);
                                b_sum_c[0][bb] += pr;
                                b_sum_c[2][bb] += pb;
                            }
                        }
                        const float wb_r_snr = std::max(0.25f, opts.wb_r);
                        const float wb_b_snr = std::max(0.25f, opts.wb_b);
                        const double wbr2_d = double(wb_r_snr) * double(wb_r_snr);
                        const double wbb2_d = double(wb_b_snr) * double(wb_b_snr);
                        hf_sum_c[0] *= wbr2_d;
                        hf_sum_c[2] *= wbb2_d;
                        for (int bb = 0; bb < 3; ++bb) {
                            b_sum_c[0][bb] *= wbr2_d;
                            b_sum_c[2][bb] *= wbb2_d;
                        }
                        const float r_mean = float(r_acc * (1.0 / 4096.0));
                        const float b_mean = float(b_acc * (1.0 / 4096.0));
                        const float p_nse_c[3] = {
                            float(FFT_N * FFT_N) * noise.variance(r_mean * wb_r_snr),
                            p_nse,
                            float(FFT_N * FFT_N) * noise.variance(b_mean * wb_b_snr)
                        };
                        float alpha_c[3] = {0.0f, alpha, 0.0f};
                        if (alpha_c[1] * focus_gate_max <= 1e-4f) alpha_c[1] = 0.0f;
                        for (int ch = 0; ch < 3; ch += 2) {
                            const float phf_c = hf_cnt > 0 ? float(hf_sum_c[ch] / double(hf_cnt)) : 0.0f;
                            const float bok_c = opts.is_astro ? 1.0f : detail::clamp01((phf_c - 2.0f * p_nse_c[ch]) / (2.0f * p_nse_c[ch] + 1e-12f));
                            alpha_c[ch] = str * bok_c;
                            if (alpha_c[ch] * focus_gate_max <= 1e-4f) alpha_c[ch] = 0.0f;
                        }
                        const float alpha_max = std::max(alpha_c[1], std::max(alpha_c[0], alpha_c[2]));
                        if (alpha_max * focus_gate_max <= 1e-4f) {
                            band_tact[std::size_t(tr_loc) * nc_pou + tc] = 0.0f;
                            accum_pou_orig(tile_y0, tile_x0);
                            continue;
                        }

                        const int tr40 = std::clamp(opts.origin_y + (box_top + box_bot) / 2, 0, eff_full_h - 1) / 40;
                        const int tc40 = std::clamp((box_left + box_right) / 2, 0, w - 1) / 40;
                        const bool tile_use_primary = (opts.nlens_tile_mask == nullptr) ||
                                                      (opts.nlens_tile_mask[std::size_t(tr40) * nc_40 + tc40] != 0);
                        const std::vector<OpticalZone3Ch>& active_zones = tile_use_primary ? zones : fb_zones;
                        float sig_maj = psf_sigma_tile, sig_min = sig_maj, ang = 0.0f;
                        float sig_rgb[3] = {sig_maj, sig_maj, sig_maj};
                        std::vector<float> z_wgt(active_zones.size(), 0.0f);
                        bool use_complex_otf = tile_use_primary && !active_zones.empty();
                        if (!active_zones.empty()) {
                            double sw = 0.0, smaj = 0.0, smin = 0.0, sc2 = 0.0, ss2 = 0.0;
                            double sc_ch[3] = {};
                            for (std::size_t zi = 0; zi < active_zones.size(); ++zi) {
                                const auto& z = active_zones[zi];
                                if (!z.otf_re64 || !z.otf_im64) use_complex_otf = false;
                                const float dx = norm_cx - z.cx, dy = norm_cy - z.cy;
                                const double wz = 1.0 / (double(dx * dx + dy * dy) + 0.04);
                                z_wgt[zi] = float(wz);
                                sw += wz;
                                smaj += wz * double(z.sigma_major_px);
                                smin += wz * double(z.sigma_minor_px);
                                sc2 += wz * std::cos(2.0 * double(z.angle_rad));
                                ss2 += wz * std::sin(2.0 * double(z.angle_rad));
                                for (int k = 0; k < 3; ++k) {
                                    const float scv = (z.sigma_rgb_px[k] > 0.0f) ? z.sigma_rgb_px[k] : z.sigma_major_px;
                                    sc_ch[k] += wz * double(scv);
                                }
                            }
                            const double invw = 1.0 / sw;
                            for (float& zw : z_wgt) zw *= float(invw);
                            sig_maj = float(smaj * invw);
                            sig_min = float(smin * invw);
                            ang = 0.5f * float(std::atan2(ss2, sc2));
                            for (int k = 0; k < 3; ++k) sig_rgb[k] = float(sc_ch[k] * invw);
                        } else if (!tile_use_primary && opts.olpf_mode == 0 && opts.psf_sigma_2x <= 0.0f) {
                            band_tact[std::size_t(tr_loc) * nc_pou + tc] = 0.0f;
                            accum_pou_orig(tile_y0, tile_x0);
                            continue;
                        }
                        const float s_g_ref = std::max(0.01f, sig_rgb[1]);
                        const float ratio_r = sig_rgb[0] / s_g_ref, ratio_b = sig_rgb[2] / s_g_ref;
                        auto eff_var = [&](float sc) -> std::pair<float, float> {
                            const float sr_maj = sig_maj * sc, sr_min = sig_min * sc;
                            return {std::max(0.0f, sr_maj * sr_maj - sig_tgt * sig_tgt),
                                    std::max(0.0f, sr_min * sr_min - sig_tgt * sig_tgt)};
                        };
                        const auto [vg_maj2, vg_min2] = eff_var(1.0f);
                        const auto [vr_maj2, vr_min2] = eff_var(ratio_r);
                        const auto [vb_maj2, vb_min2] = eff_var(ratio_b);

                        const float reg_mul = std::max(0.25f, opts.m5a_gamma);
                        float lambda_bc[3][3]{};
                        for (int ch = 0; ch < 3; ++ch) {
                            const float phf_ch = (hf_cnt > 0) ? float(hf_sum_c[ch] / double(hf_cnt)) : 0.0f;
                            for (int bb = 0; bb < 3; ++bb) {
                                const float pb = (b_cnt[bb] > 0) ? float(b_sum_c[ch][bb] / double(b_cnt[bb])) : phf_ch;
                                const float snr_b = detail::clamp01((pb - p_nse_c[ch]) / (10.0f * p_nse_c[ch] + 1e-12f));
                                lambda_bc[ch][bb] = (0.045f + (0.065f + 0.025f * float(bb)) * (1.0f - snr_b)) * reg_mul;
                            }
                        }
                        const float cs = std::cos(ang), sn = std::sin(ang);
                        const float olpf_c0 = (opts.olpf_mode == 1) ? 0.45f : ((opts.olpf_mode == 2) ? 0.15f : 1.0f);
                        const float olpf_d = (opts.olpf_mode == 1 ? 0.48f : 0.55f) * float(opts.out_scale);
                        const bool eff_inc_pix_ap = tile_use_primary && opts.includes_pix_ap;
                        const bool apply_pix_sinc = !eff_inc_pix_ap &&
                            (use_complex_otf || (active_zones.empty() && (opts.photo_shelf_k > 0.0f || opts.m5a_alpha > 0.0f)));
                        if (!use_complex_otf && !apply_pix_sinc && eff_shelf_k <= 1e-5f && opts.olpf_mode == 0 &&
                            vg_maj2 <= 1e-6f && vr_maj2 <= 1e-6f && vb_maj2 <= 1e-6f) {
                            band_tact[std::size_t(tr_loc) * nc_pou + tc] = 0.0f;
                            accum_pou_orig(tile_y0, tile_x0);
                            continue;
                        }
                        const float pix_scale = (use_complex_otf ? 0.50f : 0.41f) * float(opts.out_scale);
                        const float r_disk_c[3] = {
                            alpha_c[0] * std::max(0.0f, max_boost - 1.0f),
                            alpha_c[1] * std::max(0.0f, max_boost - 1.0f),
                            alpha_c[2] * std::max(0.0f, max_boost - 1.0f)
                        };
                        auto sinc_1 = [](float t) noexcept -> float {
                            const float at = std::fabs(t);
                            return (at > 1e-4f) ? (std::sin(at) / at) : (1.0f - (1.0f / 6.0f) * at * at);
                        };
                        auto apply_a9_complex = [&](int ch, float& f_re, float& f_im, float h_re, float h_im, float lam, float biharm, float t_shelf) noexcept {
                            if (alpha_c[ch] <= 1e-5f) return;
                            float wr = 1.0f, wi = 0.0f;
                            heraw_m5b::eval_bounded_dc_wiener(alpha_c[ch], r_disk_c[ch], h_re, h_im, lam, 0.02f * lam, biharm, 1.0f, wr, wi);
                            if (t_shelf > 1.00001f) {
                                float w1_r = 1.0f, w1_i = 0.0f;
                                heraw_m5b::eval_bounded_dc_wiener(alpha_c[ch], r_disk_c[ch], h_re, h_im, lam, 0.02f * lam, biharm, t_shelf, w1_r, w1_i);
                                const float dr = w1_r - wr, di = w1_i - wi;
                                const float w0_sq = std::max(1e-12f, wr * wr + wi * wi);
                                const float rel_r = (dr * wr + di * wi) / w0_sq;
                                const float rel_i = (di * wr - dr * wi) / w0_sq;
                                const float a_sq = rel_r * rel_r + rel_i * rel_i;
                                float g_step = 1.0f;
                                if (a_sq > 1e-12f && (2.0f * rel_r + a_sq) > 0.1995f) {
                                    const float disc = std::max(0.0f, rel_r * rel_r + 0.1995f * a_sq);
                                    g_step = std::clamp((-rel_r + std::sqrt(disc)) / a_sq, 0.0f, 1.0f);
                                }
                                wr += g_step * dr;
                                wi += g_step * di;
                                const float w_mag = std::sqrt(wr * wr + wi * wi);
                                if (w_mag > heraw_m5b::kWienerMaxGain) {
                                    const float sc = heraw_m5b::kWienerMaxGain / w_mag;
                                    wr *= sc; wi *= sc;
                                }
                            }
                            const float nr_v = f_re * wr - f_im * wi;
                            const float ni_v = f_re * wi + f_im * wr;
                            f_re = nr_v;
                            f_im = ni_v;
                        };
                        auto interp_lam = [&](int ch, float lr) noexcept -> float {
                            if (lr <= 4.615121f) {
                                const float tl = detail::clamp01((lr - 2.833213f) * (1.0f / 1.781908f));
                                return lambda_bc[ch][0] + (tl * tl * (3.0f - 2.0f * tl)) * (lambda_bc[ch][1] - lambda_bc[ch][0]);
                            }
                            const float tl = detail::clamp01((lr - 4.615121f) * (1.0f / 1.378840f));
                            return lambda_bc[ch][1] + (tl * tl * (3.0f - 2.0f * tl)) * (lambda_bc[ch][2] - lambda_bc[ch][1]);
                        };

                        for (int ky = 0; ky < FFT_N; ++ky) {
                            const int sy = (ky <= 32) ? ky : (ky - 64);
                            const float u = float(double(sy) * two_pi_over_n);
                            for (int kx = 0; kx < FFT_N; ++kx) {
                                const int sx = (kx <= 32) ? kx : (kx - 64);
                                const int r2 = sy * sy + sx * sx;
                                if (r2 == 0) continue;
                                const float lr = std::log(1.0f + float(r2));
                                const float lam_r = interp_lam(0, lr), lam_g = interp_lam(1, lr), lam_b = interp_lam(2, lr);
                                const float v = float(double(sx) * two_pi_over_n);
                                const float w2_rad = u * u + v * v;
                                const float w_rad = std::sqrt(w2_rad);
                                const float biharm = w2_rad * w2_rad * (1.0f / 64.0f);
                                float t_shelf = 1.0f;
                                if (eff_shelf_k > 0.0f) {
                                    float dir_g = 1.0f;
                                    if (opts.out_scale == 2 && w_rad > 1.5707963f) {
                                        float ang_f = std::atan2(std::fabs(u), std::fabs(v));
                                        if (u * v < 0.0f) ang_f = 3.14159265f - ang_f;
                                        const int sec = int(std::floor((ang_f + 0.3926991f) * (1.0f / 0.7853982f))) & 3;
                                        dir_g = detail::clamp01(opts.dir_ident_gate[sec]);
                                    }
                                    const float ts = detail::clamp01((w_rad - 0.376991f) * (1.0f / 1.822124f));
                                    const float sb = std::sin(3.14159265f * ts);
                                    t_shelf = 1.0f + (eff_shelf_k * dir_g) * sb * sb;
                                }
                                const float h_olpf = (opts.olpf_mode == 0) ? 1.0f
                                    : (olpf_c0 + (1.0f - olpf_c0) * 0.5f * (std::cos(u * olpf_d) + std::cos(v * olpf_d)));
                                const float h_pix_raw = std::max(0.0f, sinc_1(u * pix_scale) * sinc_1(v * pix_scale));
                                const float h_pix = apply_pix_sinc ? heraw_m5b::eval_remaining_pix_aperture(h_pix_raw, opts.m5a_alpha) : 1.0f;
                                const std::size_t idx = std::size_t(ky) * FFT_N + kx;

                                float hr_re = 0.0f, hr_im = 0.0f, hg_re = 0.0f, hg_im = 0.0f, hb_re = 0.0f, hb_im = 0.0f;
                                if (use_complex_otf) {
                                    for (std::size_t zi = 0; zi < active_zones.size(); ++zi) {
                                        const float zw = z_wgt[zi];
                                        const float* zre = active_zones[zi].otf_re64;
                                        const float* zim = active_zones[zi].otf_im64;
                                        hr_re += zw * zre[0 * 4096 + idx]; hr_im += zw * zim[0 * 4096 + idx];
                                        hg_re += zw * zre[1 * 4096 + idx]; hg_im += zw * zim[1 * 4096 + idx];
                                        hb_re += zw * zre[2 * 4096 + idx]; hb_im += zw * zim[2 * 4096 + idx];
                                    }
                                    if (eff_inc_pix_ap && opts.m5a_alpha > 0.0f) {
                                        const float hp_emp = std::max(0.0f, sinc_1(u * 0.50f * float(opts.out_scale)) * sinc_1(v * 0.50f * float(opts.out_scale)));
                                        heraw_m5b::eval_empirical_rem_transfer(hr_re, hr_im, hp_emp, opts.m5a_alpha, hr_re, hr_im);
                                        heraw_m5b::eval_empirical_rem_transfer(hg_re, hg_im, hp_emp, opts.m5a_alpha, hg_re, hg_im);
                                        heraw_m5b::eval_empirical_rem_transfer(hb_re, hb_im, hp_emp, opts.m5a_alpha, hb_re, hb_im);
                                    }
                                    const float mod_ap = h_olpf * h_pix;
                                    const float tgt_inv = std::exp(0.5f * w2_rad * sig_tgt * sig_tgt);
                                    auto scale_rel = [&](float& re_c, float& im_c) {
                                        re_c *= mod_ap; im_c *= mod_ap;
                                        const float mag = std::sqrt(re_c * re_c + im_c * im_c);
                                        const float s_rel = (mag > 1e-5f) ? std::min(tgt_inv, 1.0f / mag) : tgt_inv;
                                        re_c *= s_rel; im_c *= s_rel;
                                    };
                                    scale_rel(hr_re, hr_im);
                                    scale_rel(hg_re, hg_im);
                                    scale_rel(hb_re, hb_im);
                                } else {
                                    const float ur = cs * v + sn * u, vr = -sn * v + cs * u;
                                    const float ur2 = ur * ur, vr2 = vr * vr;
                                    const float mod_ap = h_olpf * h_pix;
                                    hg_re = std::exp(-0.5f * (ur2 * vg_maj2 + vr2 * vg_min2)) * mod_ap;
                                    hr_re = std::exp(-0.5f * (ur2 * vr_maj2 + vr2 * vr_min2)) * mod_ap;
                                    hb_re = std::exp(-0.5f * (ur2 * vb_maj2 + vr2 * vb_min2)) * mod_ap;
                                }
                                apply_a9_complex(0, tw.fr_re[idx], tw.fr_im[idx], hr_re, hr_im, lam_r, biharm, t_shelf);
                                apply_a9_complex(1, tw.fg_re[idx], tw.fg_im[idx], hg_re, hg_im, lam_g, biharm, t_shelf);
                                apply_a9_complex(2, tw.fb_re[idx], tw.fb_im[idx], hb_re, hb_im, lam_b, biharm, t_shelf);
                            }
                        }

                        col_fft(tw.fr_re, tw.fr_im, true);
                        col_fft(tw.fg_re, tw.fg_im, true);
                        col_fft(tw.fb_re, tw.fb_im, true);

                        constexpr float inv_n2 = 1.0f / float(FFT_N * FFT_N);
                        for (int r = 0; r < FFT_N; ++r) {
                            const int gy = tile_y0 + r;
                            if (gy < band_y0 || gy >= band_y0 + band_h) continue;
                            const float wy = pou_w[r];
                            const std::size_t roff = std::size_t(r) * FFT_N;
                            float re1[64], im1[64], re2[64], im2[64];
                            for (int k = 0; k < FFT_N; ++k) {
                                re1[k] = tw.fr_re[roff + k] - tw.fb_im[roff + k];
                                im1[k] = tw.fr_im[roff + k] + tw.fb_re[roff + k];
                                re2[k] = tw.fg_re[roff + k];
                                im2[k] = tw.fg_im[roff + k];
                            }
                            detail::fft64_complex(re1, im1, true);
                            detail::fft64_complex(re2, im2, true);
                            float* drow = band_dec.data() + std::size_t(gy - band_y0) * row_floats;
                            for (int c = 0; c < FFT_N; ++c) {
                                const int gx = tile_x0 + c;
                                if (gx < 0 || gx >= w) continue;
                                const float wgt = wy * pou_w[c];
                                drow[gx * 3 + 0] += wgt * (re1[c] * inv_n2);
                                drow[gx * 3 + 1] += wgt * (re2[c] * inv_n2);
                                drow[gx * 3 + 2] += wgt * (im1[c] * inv_n2);
                            }
                        }
                        band_tact[std::size_t(tr_loc) * nc_pou + tc] = alpha_max;
                    }
                });
            }
        }

        // Stage B2: Observation-domain normal-ray Hermite CERT_BS + A10 clamp on continuous PoU Wiener field
        const float wb_r_eff = std::max(1e-4f, opts.wb_r);
        const float wb_b_eff = std::max(1e-4f, opts.wb_b);
        const float wb3[3] = {wb_r_eff, 1.0f, wb_b_eff};
        const float inv_wb3[3] = {1.0f / wb_r_eff, 1.0f, 1.0f / wb_b_eff};
        const bool has_half_grid = (opts.focus_h > 0 && opts.focus_w > 0);
        const bool has_focus = (opts.focus_half != nullptr && has_half_grid && !opts.is_astro);
        const float f_scale_y = has_half_grid ? (float(opts.focus_h) / float(h)) : 0.0f;
        const float f_scale_x = has_half_grid ? (float(opts.focus_w) / float(w)) : 0.0f;

        auto read_in = [&](int gy_g, int gx_g, int ch) noexcept -> float {
            const int ry = detail::reflect_clamp(gy_g, h);
            const int rx = detail::reflect_clamp(gx_g, w);
            const int sy = std::clamp(ry - in_y0, 0, in_h - 1);
            return band_in[(std::size_t(sy) * w + rx) * 3 + ch];
        };
        auto sample_lum_in = [&](int gy_base, int gx_base, float dy_f, float dx_f) noexcept -> float {
            const float fy_fl = std::floor(dy_f), fx_fl = std::floor(dx_f);
            int y0 = gy_base + int(fy_fl), x0 = gx_base + int(fx_fl);
            float ty = dy_f - fy_fl, tx = dx_f - fx_fl;
            int y1 = y0 + 1, x1 = x0 + 1;
            if (y0 < 0) { y0 = 0; y1 = 0; ty = 0.0f; }
            else if (y0 >= h - 1) { y0 = h - 1; y1 = h - 1; ty = 0.0f; }
            if (x0 < 0) { x0 = 0; x1 = 0; tx = 0.0f; }
            else if (x0 >= w - 1) { x0 = w - 1; x1 = w - 1; tx = 0.0f; }
            auto yw_at = [&](int ry, int rx) noexcept -> float {
                const int sy = std::clamp(ry - in_y0, 0, in_h - 1);
                const float* p = band_in.data() + (std::size_t(sy) * w + rx) * 3;
                return 0.25f * (p[0] * wb_r_eff + 2.0f * p[1] + p[2] * wb_b_eff);
            };
            return (1.0f - ty) * ((1.0f - tx) * yw_at(y0, x0) + tx * yw_at(y0, x1)) +
                   ty * ((1.0f - tx) * yw_at(y1, x0) + tx * yw_at(y1, x1));
        };
        auto eval_prom_ch = [&](int ch, float wbk, int gy_g, int gx_g, float& out_p, float& out_v) noexcept {
            const float y0 = read_in(gy_g, gx_g, ch) * wbk;
            const float yh0 = read_in(gy_g, gx_g - 1, ch) * wbk, yh1 = read_in(gy_g, gx_g + 1, ch) * wbk;
            const float yv0 = read_in(gy_g - 1, gx_g, ch) * wbk, yv1 = read_in(gy_g + 1, gx_g, ch) * wbk;
            const float yd0 = read_in(gy_g - 1, gx_g - 1, ch) * wbk, yd1 = read_in(gy_g + 1, gx_g + 1, ch) * wbk;
            const float ya0 = read_in(gy_g - 1, gx_g + 1, ch) * wbk, ya1 = read_in(gy_g + 1, gx_g - 1, ch) * wbk;
            const float p_h = std::min(y0 - yh0, y0 - yh1), v_h = std::min(yh0 - y0, yh1 - y0);
            const float p_v = std::min(y0 - yv0, y0 - yv1), v_v = std::min(yv0 - y0, yv1 - y0);
            const float p_d = std::min(y0 - yd0, y0 - yd1), v_d = std::min(yd0 - y0, yd1 - y0);
            const float p_a = std::min(y0 - ya0, y0 - ya1), v_a = std::min(ya0 - y0, ya1 - y0);
            out_p = std::max(0.0f, std::max(std::max(p_h, p_v), std::max(p_d, p_a)));
            out_v = std::max(0.0f, std::max(std::max(v_h, v_v), std::max(v_d, v_a)));
        };
        auto eval_prom_ch_r12 = [&](int ch, float wbk, int gy_g, int gx_g, float& out_p, float& out_v) noexcept {
            const float y0 = read_in(gy_g, gx_g, ch) * wbk;
            const float yh0_1 = read_in(gy_g, gx_g - 1, ch) * wbk, yh1_1 = read_in(gy_g, gx_g + 1, ch) * wbk;
            const float yv0_1 = read_in(gy_g - 1, gx_g, ch) * wbk, yv1_1 = read_in(gy_g + 1, gx_g, ch) * wbk;
            const float yd0_1 = read_in(gy_g - 1, gx_g - 1, ch) * wbk, yd1_1 = read_in(gy_g + 1, gx_g + 1, ch) * wbk;
            const float ya0_1 = read_in(gy_g - 1, gx_g + 1, ch) * wbk, ya1_1 = read_in(gy_g + 1, gx_g - 1, ch) * wbk;
            const float p_h1 = std::min(y0 - yh0_1, y0 - yh1_1), v_h1 = std::min(yh0_1 - y0, yh1_1 - y0);
            const float p_v1 = std::min(y0 - yv0_1, y0 - yv1_1), v_v1 = std::min(yv0_1 - y0, yv1_1 - y0);
            const float p_d1 = std::min(y0 - yd0_1, y0 - yd1_1), v_d1 = std::min(yd0_1 - y0, yd1_1 - y0);
            const float p_a1 = std::min(y0 - ya0_1, y0 - ya1_1), v_a1 = std::min(ya0_1 - y0, ya1_1 - y0);
            out_p = std::max(0.0f, std::max(std::max(p_h1, p_v1), std::max(p_d1, p_a1)));
            out_v = std::max(0.0f, std::max(std::max(v_h1, v_v1), std::max(v_d1, v_a1)));

            const float yh0_2 = read_in(gy_g, gx_g - 2, ch) * wbk, yh1_2 = read_in(gy_g, gx_g + 2, ch) * wbk;
            const float yv0_2 = read_in(gy_g - 2, gx_g, ch) * wbk, yv1_2 = read_in(gy_g + 2, gx_g, ch) * wbk;
            const float yd0_2 = read_in(gy_g - 2, gx_g - 2, ch) * wbk, yd1_2 = read_in(gy_g + 2, gx_g + 2, ch) * wbk;
            const float ya0_2 = read_in(gy_g - 2, gx_g + 2, ch) * wbk, ya1_2 = read_in(gy_g + 2, gx_g - 2, ch) * wbk;
            const float p_h2 = (p_h1 > 0.0f) ? std::min(4.0f * p_h1, std::max(0.0f, std::min(y0 - yh0_2, y0 - yh1_2))) : 0.0f;
            const float p_v2 = (p_v1 > 0.0f) ? std::min(4.0f * p_v1, std::max(0.0f, std::min(y0 - yv0_2, y0 - yv1_2))) : 0.0f;
            const float p_d2 = (p_d1 > 0.0f) ? std::min(4.0f * p_d1, std::max(0.0f, std::min(y0 - yd0_2, y0 - yd1_2))) : 0.0f;
            const float p_a2 = (p_a1 > 0.0f) ? std::min(4.0f * p_a1, std::max(0.0f, std::min(y0 - ya0_2, y0 - ya1_2))) : 0.0f;
            const float v_h2 = (v_h1 > 0.0f) ? std::min(4.0f * v_h1, std::max(0.0f, std::min(yh0_2 - y0, yh1_2 - y0))) : 0.0f;
            const float v_v2 = (v_v1 > 0.0f) ? std::min(4.0f * v_v1, std::max(0.0f, std::min(yv0_2 - y0, yv1_2 - y0))) : 0.0f;
            const float v_d2 = (v_d1 > 0.0f) ? std::min(4.0f * v_d1, std::max(0.0f, std::min(yd0_2 - y0, yd1_2 - y0))) : 0.0f;
            const float v_a2 = (v_a1 > 0.0f) ? std::min(4.0f * v_a1, std::max(0.0f, std::min(ya0_2 - y0, ya1_2 - y0))) : 0.0f;
            out_p = std::max(out_p, std::max(std::max(p_h2, p_v2), std::max(p_d2, p_a2)));
            out_v = std::max(out_v, std::max(std::max(v_h2, v_v2), std::max(v_d2, v_a2)));
        };
        auto sstep_c1 = [](float a, float b, float x) noexcept -> float {
            if (b <= a) return (x >= b) ? 1.0f : 0.0f;
            const float t = detail::clamp01((x - a) / (b - a));
            return t * t * (3.0f - 2.0f * t);
        };

        std::vector<StageStats> row_stats(band_h);
        detail::run(band_h, execution, [&](int r0, int r1) {
            for (int gy_loc = r0; gy_loc < r1; ++gy_loc) {
                auto& stat = row_stats[gy_loc];
                const int gy = band_y0 + gy_loc;
                const int qy = gy_loc / STEP;
                const float* frow0 = nullptr, *frow1 = nullptr;
                float fy_t = 0.0f;
                if (has_focus) {
                    const float fy_c = std::clamp((float(gy) + 0.5f) * f_scale_y - 0.5f, 0.0f, float(opts.focus_h - 1));
                    const int fy0 = int(fy_c), fy1 = std::min(opts.focus_h - 1, fy0 + 1);
                    fy_t = fy_c - float(fy0);
                    frow0 = opts.focus_half + std::size_t(fy0) * opts.focus_w;
                    frow1 = opts.focus_half + std::size_t(fy1) * opts.focus_w;
                }
                const float* in_row = band_in.data() + std::size_t(std::clamp(gy - in_y0, 0, in_h - 1)) * row_floats;
                const float* dec_row = band_dec.data() + std::size_t(gy_loc) * row_floats;
                for (int gx = 0; gx < w; ++gx) {
                    const int qx = gx / STEP;
                    const bool any_act =
                        (band_tact[std::size_t(qy) * nc_pou + qx] > 1e-4f) ||
                        (band_tact[std::size_t(qy) * nc_pou + std::min(nc_pou - 1, qx + 1)] > 1e-4f) ||
                        (band_tact[std::size_t(std::min(nr_band - 1, qy + 1)) * nc_pou + qx] > 1e-4f) ||
                        (band_tact[std::size_t(std::min(nr_band - 1, qy + 1)) * nc_pou + std::min(nc_pou - 1, qx + 1)] > 1e-4f);
                    const float o[3] = {in_row[gx * 3 + 0], in_row[gx * 3 + 1], in_row[gx * 3 + 2]};
                    if (!any_act) {
                        stat.samples += 3;
                        continue;
                    }
                    float d[3] = {dec_row[gx * 3 + 0], dec_row[gx * 3 + 1], dec_row[gx * 3 + 2]};

                    if (!opts.is_astro && psf_sigma_tile >= 0.40f && h >= 36 && w >= 36) {
                        auto lum_nb = [&](int yy, int xx) noexcept -> float {
                            return 0.25f * (read_in(yy, xx, 0) * wb_r_eff + 2.0f * read_in(yy, xx, 1) + read_in(yy, xx, 2) * wb_b_eff);
                        };
                        const float y_c0 = 0.25f * (o[0] * wb_r_eff + 2.0f * o[1] + o[2] * wb_b_eff);
                        const float y_l = lum_nb(gy, gx - 1), y_r = lum_nb(gy, gx + 1);
                        const float y_u = lum_nb(gy - 1, gx), y_d = lum_nb(gy + 1, gx);
                        const float y_ul = lum_nb(gy - 1, gx - 1), y_ur = lum_nb(gy - 1, gx + 1);
                        const float y_dl = lum_nb(gy + 1, gx - 1), y_dr = lum_nb(gy + 1, gx + 1);
                        const float gx_y = 0.5f * (y_r - y_l), gy_y = 0.5f * (y_d - y_u);
                        const float hxx = 0.5f * (y_r - 2.0f * y_c0 + y_l);
                        const float hyy = 0.5f * (y_d - 2.0f * y_c0 + y_u);
                        const float hxy = 0.125f * (y_dr - y_dl - y_ur + y_ul);
                        const float txx = gx_y * gx_y + hxx * hxx + hxy * hxy;
                        const float txy = gx_y * gy_y + (hxx + hyy) * hxy;
                        const float tyy = gy_y * gy_y + hxy * hxy + hyy * hyy;
                        const float df_t = txx - tyy;
                        const float disc_t = std::sqrt(std::max(0.0f, df_t * df_t + 4.0f * txy * txy));
                        const float feat2 = 0.5f * (txx + tyy + disc_t);
                        const float yp_c0 = std::max(0.0f, y_c0);
                        const float var_y = std::max(1e-12f, noise.variance(yp_c0) * 0.375f);
                        const float g2_thr = std::max(25.0f * var_y, 1e-4f * yp_c0 * yp_c0 + 1e-12f);
                        if (feat2 > g2_thr) {
                            const float vx_t = (df_t >= 0.0f) ? (df_t + disc_t) : (2.0f * txy);
                            const float vy_t = (df_t >= 0.0f) ? (2.0f * txy) : (disc_t - df_t);
                            const float inv_vn = 1.0f / std::sqrt(std::max(1e-20f, vx_t * vx_t + vy_t * vy_t));
                            const float nx = vx_t * inv_vn, ny = vy_t * inv_vn;
                            float y_ray[heraw_m5b::kRayLen];
                            for (int k_r = 0; k_r < heraw_m5b::kRayLen; ++k_r) {
                                const float t_r = float(k_r - 16);
                                y_ray[k_r] = sample_lum_in(gy, gx, t_r * ny, t_r * nx);
                            }
                            float g_qual_b2 = 0.0f;
                            const float dy_cert = heraw_m5b::eval_stage_b2_ray_delta_f32(
                                y_ray, std::sqrt(var_y), psf_sigma_tile, opts.out_scale, str, &g_qual_b2);
                            if (g_qual_b2 > 0.0f) {
                                const float t_g2 = detail::clamp01((feat2 - g2_thr) / g2_thr);
                                const float w_b2 = std::min(0.95f, 0.38f * g_qual_b2) * (t_g2 * t_g2 * (3.0f - 2.0f * t_g2));
                                const float dy_w = 0.25f * ((d[0] - o[0]) * wb_r_eff + 2.0f * (d[1] - o[1]) + (d[2] - o[2]) * wb_b_eff);
                                const float adj_wb = w_b2 * (dy_cert - dy_w);
                                d[0] += adj_wb * inv_wb3[0];
                                d[1] += adj_wb;
                                d[2] += adj_wb * inv_wb3[2];
                            }
                        }
                    }

                    float g_focus = 1.0f;
                    if (has_focus) {
                        const float fx_c = std::clamp((float(gx) + 0.5f) * f_scale_x - 0.5f, 0.0f, float(opts.focus_w - 1));
                        const int fx0 = int(fx_c), fx1 = std::min(opts.focus_w - 1, fx0 + 1);
                        const float fx_t = fx_c - float(fx0);
                        const float fv = (1.0f - fy_t) * ((1.0f - fx_t) * frow0[fx0] + fx_t * frow0[fx1]) +
                                           fy_t * ((1.0f - fx_t) * frow1[fx0] + fx_t * frow1[fx1]);
                        g_focus = detail::clamp01((fv - 0.02f) / 0.12f);
                    }

                    float t_hl = 1.0f;
                    if (opts.sat0 < 1.0e5f) {
                        const float pk = std::max(o[1], std::max(o[0] * wb_r_eff, o[2] * wb_b_eff));
                        if (pk > 0.88f * opts.sat0) {
                            const float th = detail::clamp01((pk - 0.88f * opts.sat0) / std::max(1e-5f, 0.10f * opts.sat0));
                            t_hl = 1.0f - th * th * (3.0f - 2.0f * th);
                        }
                    }

                    const float hl_mul = t_hl * t_hl;
                    float delta_wb[3] = {}, lo_wb[3] = {}, hi_wb[3] = {}, sig_wb[3] = {};
                    for (int k = 0; k < 3; ++k) {
                        const float wbk = wb3[k];
                        const float vc = o[k];
                        const float v0_wb = vc * wbk;
                        float p0 = 0.0f, v0 = 0.0f;
                        eval_prom_ch_r12(k, wbk, gy, gx, p0, v0);
                        const float vm_x = read_in(gy, gx - 1, k), vp_x = read_in(gy, gx + 1, k);
                        const float vm_y = read_in(gy - 1, gx, k), vp_y = read_in(gy + 1, gx, k);
                        const float gx_d = 0.5f * (vp_x - vm_x) * wbk;
                        const float gy_d = 0.5f * (vp_y - vm_y) * wbk;
                        const float lx_d = 0.5f * (vp_x - 2.0f * vc + vm_x) * wbk;
                        const float ly_d = 0.5f * (vp_y - 2.0f * vc + vm_y) * wbk;
                        const float energy_wb = gx_d * gx_d + gy_d * gy_d + 0.5f * (lx_d * lx_d + ly_d * ly_d + p0 * p0 + v0 * v0);
                        const float var_wb = noise.variance(v0_wb);
                        const float gate_k = g_focus * (std::max(0.0f, energy_wb - 2.4f * var_wb) / (energy_wb + 5.5f * var_wb + 1e-12f));
                        const float sig_k = std::sqrt(var_wb);
                        const float sig_dk = std::max(1.2247449f * sig_k, 1e-4f * std::max(1e-3f, std::fabs(v0_wb)));
                        sig_wb[k] = sig_k;

                        float mn3 = v0_wb, mx3 = v0_wb, nb_p = 0.0f, nb_v = 0.0f;
                        for (int dy = -1; dy <= 1; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dy == 0 && dx == 0) continue;
                                const float nv_wb = read_in(gy + dy, gx + dx, k) * wbk;
                                mn3 = std::min(mn3, nv_wb);
                                mx3 = std::max(mx3, nv_wb);
                                float pn = 0.0f, vn = 0.0f;
                                eval_prom_ch(k, wbk, gy + dy, gx + dx, pn, vn);
                                nb_p = std::max(nb_p, pn);
                                nb_v = std::max(nb_v, vn);
                            }
                        }
                        const float w_pk = sstep_c1(1.8f * sig_dk, 3.0f * sig_dk, p0) * (1.0f - sstep_c1(1.0f * sig_dk, 2.0f * sig_dk, v0));
                        const float w_vl = sstep_c1(1.8f * sig_dk, 3.0f * sig_dk, v0) * (1.0f - sstep_c1(1.0f * sig_dk, 2.0f * sig_dk, p0));
                        const float w_nb_p = sstep_c1(2.2f * sig_dk, 3.6f * sig_dk, nb_p) * (1.0f - sstep_c1(1.8f * sig_dk, 3.0f * sig_dk, v0));
                        const float w_nb_v = sstep_c1(2.2f * sig_dk, 3.6f * sig_dk, nb_v) * (1.0f - sstep_c1(1.8f * sig_dk, 3.0f * sig_dk, p0));
                        const float lk_base = (1.0f - w_nb_v) * (mn3 - v0_wb) - (1.0f - 0.85f * (w_nb_p + w_nb_v - w_nb_p * w_nb_v)) * 0.5f * sig_k;
                        const float hk_base = (1.0f - w_nb_p) * (mx3 - v0_wb) + (1.0f - 0.85f * (w_nb_p + w_nb_v - w_nb_p * w_nb_v)) * 0.5f * sig_k;
                        const float hk_pk = 1.65f * p0 + 1.5f * sig_k;
                        const float lk_vl = -std::min(1.65f * v0, std::max(0.0f, v0_wb)) - 1.5f * sig_k;
                        const float w_sum = std::max(1.0f, w_pk + w_vl);
                        const float a_pk = w_pk / w_sum, a_vl = w_vl / w_sum;
                        const float a_bs = std::max(0.0f, 1.0f - a_pk - a_vl);
                        const float lk = a_bs * lk_base + a_vl * lk_vl;
                        const float hk = a_bs * hk_base + a_pk * hk_pk;
                        lo_wb[k] = lk;
                        hi_wb[k] = hk;
                        delta_wb[k] = std::clamp(gate_k * hl_mul * ((d[k] - vc) * wbk), lk, hk);
                    }

                    float mr = 0.0f, mg = 0.0f, mb = 0.0f, mn3_y = 1e30f, mx3_y = -1e30f;
                    float p_rw[9], p_gw[9], p_bw[9];
                    int p_idx = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const float rw = read_in(gy + dy, gx + dx, 0) * wb3[0];
                            const float gw = read_in(gy + dy, gx + dx, 1);
                            const float bw = read_in(gy + dy, gx + dx, 2) * wb3[2];
                            const float yw = 0.25f * (rw + 2.0f * gw + bw);
                            p_rw[p_idx] = rw; p_gw[p_idx] = gw; p_bw[p_idx] = bw; ++p_idx;
                            mr += rw; mg += gw; mb += bw;
                            mn3_y = std::min(mn3_y, yw);
                            mx3_y = std::max(mx3_y, yw);
                        }
                    }
                    constexpr float inv9 = 1.0f / 9.0f;
                    mr *= inv9; mg *= inv9; mb *= inv9;
                    float vr = 0.0f, vg = 0.0f, vb = 0.0f, crg = 0.0f, cbg = 0.0f;
                    for (int q = 0; q < 9; ++q) {
                        const float drq = p_rw[q] - mr, dgq = p_gw[q] - mg, dbq = p_bw[q] - mb;
                        vr += drq * drq; vg += dgq * dgq; vb += dbq * dbq;
                        crg += drq * dgq; cbg += dbq * dgq;
                    }
                    vr *= inv9; vg *= inv9; vb *= inv9; crg *= inv9; cbg *= inv9;
                    const float var_g_nse = sig_wb[1] * sig_wb[1];
                    const float corr_min = std::min(crg, cbg) / std::max(1e-12f, vg);
                    const float ratio_max = std::max(vr, vb) / std::max(1e-12f, vg);
                    const float w_neut_edge = detail::clamp01((corr_min - 0.50f) * 4.0f) *
                                              detail::clamp01((2.20f - ratio_max) * (1.0f / 0.60f));
                    const float base_v = vg + var_g_nse;
                    const float w_neut_flat = detail::clamp01((3.5f * base_v - std::max(vr, vb)) / std::max(1e-12f, 1.5f * base_v));
                    const float t_vg = sstep_c1(1.8f * var_g_nse, 3.6f * var_g_nse, vg);
                    const float w_neut = w_neut_flat + t_vg * (w_neut_edge - w_neut_flat);
                    if (w_neut > 1e-5f) {
                        const float c_lim = (0.08f * std::max(0.0f, mx3_y - mn3_y) + 0.75f * sig_wb[1]) * hl_mul;
                        const float dcr_n = std::clamp(delta_wb[0] - delta_wb[1], -c_lim, c_lim);
                        const float dcb_n = std::clamp(delta_wb[2] - delta_wb[1], -c_lim, c_lim);
                        const float dr_n = (lo_wb[0] <= hi_wb[0]) ? std::clamp(delta_wb[1] + dcr_n, lo_wb[0], hi_wb[0]) : delta_wb[0];
                        const float db_n = (lo_wb[2] <= hi_wb[2]) ? std::clamp(delta_wb[1] + dcb_n, lo_wb[2], hi_wb[2]) : delta_wb[2];
                        delta_wb[0] += w_neut * (dr_n - delta_wb[0]);
                        delta_wb[2] += w_neut * (db_n - delta_wb[2]);
                    }

                    const float out_rgb[3] = {
                        o[0] + delta_wb[0] * inv_wb3[0],
                        o[1] + delta_wb[1],
                        o[2] + delta_wb[2] * inv_wb3[2]
                    };
                    float* dst_row = rgb + std::size_t(gy) * row_floats;
                    for (int k = 0; k < 3; ++k) {
                        dst_row[gx * 3 + k] = out_rgb[k];
                        const double upd = double(out_rgb[k]) - double(o[k]);
                        stat.rms_update += upd * upd;
                        if (upd != 0.0) ++stat.changed;
                        ++stat.samples;
                    }
                }
            }
        });

        const int keep_old = std::max(0, std::min(seam_rows, 64 - band_h));
        if (keep_old > 0) {
            std::memmove(seam_prev64.data(),
                         seam_prev64.data() + std::size_t(seam_rows - keep_old) * row_floats,
                         std::size_t(keep_old) * row_floats * sizeof(float));
        }
        const int copy_cur = std::min(64 - keep_old, band_h);
        const int src_in_y = std::clamp(band_y0 + band_h - copy_cur - in_y0, 0, in_h - copy_cur);
        std::memcpy(seam_prev64.data() + std::size_t(keep_old) * row_floats,
                    band_in.data() + std::size_t(src_in_y) * row_floats,
                    std::size_t(copy_cur) * row_floats * sizeof(float));
        seam_rows = keep_old + copy_cur;

        for (const auto& s : row_stats) detail::add_stats(result, s);
    }

    // Optional astro bright-star pedestal-shifted damped Poisson ML refinement (2 passes)
    if (opts.is_astro && h >= 12 && w >= 12) {
        double sky_acc = 0.0;
        std::size_t sky_n = 0;
        for (int y = 0; y < h; y += 8) {
            for (int x = 0; x < w; x += 8) {
                sky_acc += double(rgb[(std::size_t(y) * w + x) * 3 + 1]);
                ++sky_n;
            }
        }
        const float sky = float(sky_acc / std::max<std::size_t>(1, sky_n));
        const float sig_sky = std::sqrt(noise.variance(sky));
        const float star_thr = sky + 6.0f * sig_sky;
        const float star_sig = std::max(0.45f, 0.5f * (opts.out_scale == 2 ? opts.psf_sigma_2x : 0.5f * opts.psf_sigma_2x));
        float k5[5][5];
        float ksum = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx) {
            k5[dy + 2][dx + 2] = std::exp(-0.5f * float(dy * dy + dx * dx) / (star_sig * star_sig));
            ksum += k5[dy + 2][dx + 2];
        }
        for (int dy = 0; dy < 5; ++dy) for (int dx = 0; dx < 5; ++dx) k5[dy][dx] /= ksum;
        std::vector<float> orig(rgb, rgb + std::size_t(h) * w * 3), cur = orig, next = orig;
        std::vector<float> rel_ratio(std::size_t(h) * w * 3, 1.0f);
        for (int pass = 0; pass < 2; ++pass) {
            detail::run(h - 4, execution, [&](int r0, int r1) {
                for (int y = r0 + 2; y < r1 + 2; ++y) {
                    for (int x = 2; x < w - 2; ++x) {
                        const std::size_t p = (std::size_t(y) * w + x) * 3;
                        if (orig[p + 1] <= sky + 3.0f * sig_sky) {
                            rel_ratio[p + 0] = rel_ratio[p + 1] = rel_ratio[p + 2] = 1.0f;
                            continue;
                        }
                        for (int ch = 0; ch < 3; ++ch) {
                            float blur = 0.0f;
                            for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx)
                                blur += k5[dy + 2][dx + 2] * cur[(std::size_t(y + dy) * w + x + dx) * 3 + ch];
                            const float ratio = (orig[p + ch] - sky + 1e-4f) / std::max(1e-4f, blur - sky + 1e-4f);
                            rel_ratio[p + ch] = std::max(0.25f, std::min(4.0f, ratio));
                        }
                    }
                }
            });
            detail::run(h - 4, execution, [&](int r0, int r1) {
                for (int y = r0 + 2; y < r1 + 2; ++y) {
                    for (int x = 2; x < w - 2; ++x) {
                        const std::size_t p = (std::size_t(y) * w + x) * 3;
                        if (orig[p + 1] <= star_thr) continue;
                        for (int ch = 0; ch < 3; ++ch) {
                            float adj = 0.0f;
                            for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx)
                                adj += k5[dy + 2][dx + 2] * rel_ratio[(std::size_t(y + dy) * w + x + dx) * 3 + ch];
                            next[p + ch] = std::max(sky, sky + (cur[p + ch] - sky) * (1.0f + 0.35f * str * (adj - 1.0f)));
                        }
                    }
                }
            });
            std::swap(cur, next);
        }
        std::copy_n(cur.data(), std::size_t(h) * w * 3, rgb);
    }

    result.rms_update = std::sqrt(result.rms_update / std::max<std::size_t>(1, result.samples));
    result.peak_scratch_bytes = (band_in.size() + band_dec.size() + band_tact.size() + seam_prev64.size()) * sizeof(float) + sizeof(TileWork);
    result.iterations = 1;
    return result;
}

} // namespace heraw_core
