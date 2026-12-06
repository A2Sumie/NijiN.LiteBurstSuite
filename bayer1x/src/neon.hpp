#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <array>
namespace edge_fast {
using Inverse = std::array<std::array<float, 128>, 4>;
struct Pull { int16_t a, b, c, d; int ex, dy; bool mixed; };
struct Pixel8 { int16x8_t v; uint16x8_t delta, clip; };

inline uint16x8_t alternate(uint16_t a, uint16_t b) {
    return vreinterpretq_u16_u32(vdupq_n_u32(uint32_t(a) + (uint32_t(b) << 16)));
}
inline float32x4_t altf(float a, float b) {
    return vcombine_f32(vset_lane_f32(b, vdup_n_f32(a), 1), vset_lane_f32(b, vdup_n_f32(a), 1));
}

inline Pixel8 sample8(const int16_t *p, int16x8_t ref, const Pull &k) {
    int16x8_t a = vld1q_s16(p);
    if (!k.mixed) return {a, vreinterpretq_u16_s16(vabdq_s16(ref, a)), vdupq_n_u16(0)};
    if (k.ex == 0 || k.dy == 0) {
        const bool horizontal = k.dy == 0;
        const auto adjacent = vld1q_s16(p + (horizontal ? k.ex : k.dy));
        const int16_t second = horizontal ? k.b : k.c;
        auto lo = vmull_n_s16(vget_low_s16(a), k.a), hi = vmull_high_n_s16(a, k.a);
        lo = vmlal_n_s16(lo, vget_low_s16(adjacent), second);
        hi = vmlal_high_n_s16(hi, adjacent, second);
        const auto v = vcombine_s16(vrshrn_n_s32(lo, 10), vrshrn_n_s32(hi, 10));
        const auto clip = vceqq_s16(vmaxq_s16(a, adjacent), vdupq_n_s16(30000));
        return {v, vreinterpretq_u16_s16(vabdq_s16(v, ref)), clip};
    }

    int16x8_t b = vld1q_s16(p + k.ex), c = vld1q_s16(p + k.dy), d = vld1q_s16(p + k.dy + k.ex);
    auto lo = vmull_n_s16(vget_low_s16(a), k.a);
    auto hi = vmull_high_n_s16(a, k.a);
    lo = vmlal_n_s16(lo, vget_low_s16(b), k.b);
    hi = vmlal_high_n_s16(hi, b, k.b);
    lo = vmlal_n_s16(lo, vget_low_s16(c), k.c);
    hi = vmlal_high_n_s16(hi, c, k.c);
    lo = vmlal_n_s16(lo, vget_low_s16(d), k.d);
    hi = vmlal_high_n_s16(hi, d, k.d);
    int16x8_t v = vcombine_s16(vrshrn_n_s32(lo, 10), vrshrn_n_s32(hi, 10));
    auto clip = vceqq_s16(vmaxq_s16(vmaxq_s16(a, b), vmaxq_s16(c, d)), vdupq_n_s16(30000));
    return {v, vreinterpretq_u16_s16(vabdq_s16(v, ref)), clip};
}

inline float32x4_t z4(uint16x4_t delta, int16x4_t v, uint16x4_t clip, float32x4_t iv, bool saturated) {
    auto z = vmulq_f32(vcvtq_f32_u32(vmovl_u16(delta)), iv);
    if (saturated) [[unlikely]] {
        auto gap = vsubq_s32(vdupq_n_s32(30000), vmovl_s16(v));
        auto sat = vandq_u32(vcgtq_f32(vmulq_f32(vcvtq_f32_s32(gap), iv), vdupq_n_f32(3)),
                             vcgtq_u32(vmovl_u16(clip), vdupq_n_u32(0)));
        z = vbslq_f32(sat, vdupq_n_f32(9.f), z);
    }
    return z;
}

inline void rowcost(const Pixel8 &p, int16x8_t a, const Inverse &inv, int q, bool sat,
                    float32x4_t &lo, float32x4_t &hi) {
    // 100% bit-exact float inverse-sigma gather in registers (eliminates stack spill).
    const uint16x8_t bin = vminq_u16(
        vshrq_n_u16(vreinterpretq_u16_s16(vmaxq_s16(vhaddq_s16(a, p.v), vdupq_n_s16(0))), 8),
        vdupq_n_u16(127));
    float32x4_t i0, i1;
    const unsigned maxbin = vmaxvq_u16(bin);
    if (vminvq_u16(bin) == maxbin) [[likely]] {
        i0 = i1 = altf(inv[q][maxbin], inv[q + 1][maxbin]);
    } else {
        const float *t0 = inv[q].data();
        const float *t1 = inv[q + 1].data();
        i0 = vdupq_n_f32(t0[vgetq_lane_u16(bin, 0)]);
        i0 = vsetq_lane_f32(t1[vgetq_lane_u16(bin, 1)], i0, 1);
        i0 = vsetq_lane_f32(t0[vgetq_lane_u16(bin, 2)], i0, 2);
        i0 = vsetq_lane_f32(t1[vgetq_lane_u16(bin, 3)], i0, 3);
        i1 = vdupq_n_f32(t0[vgetq_lane_u16(bin, 4)]);
        i1 = vsetq_lane_f32(t1[vgetq_lane_u16(bin, 5)], i1, 1);
        i1 = vsetq_lane_f32(t0[vgetq_lane_u16(bin, 6)], i1, 2);
        i1 = vsetq_lane_f32(t1[vgetq_lane_u16(bin, 7)], i1, 3);
    }
    lo = z4(vget_low_u16(p.delta), vget_low_s16(p.v), vget_low_u16(p.clip), i0, sat);
    hi = z4(vget_high_u16(p.delta), vget_high_s16(p.v), vget_high_u16(p.clip), i1, sat);
}

inline void accum8(int32_t *s, int16x8_t v, int16x8_t wt) {
    vst1q_s32(s, vmlal_s16(vld1q_s32(s), vget_low_s16(v), vget_low_s16(wt)));
    vst1q_s32(s + 4, vmlal_high_s16(vld1q_s32(s + 4), v, wt));
}

inline unsigned eight(const int16_t *ref, const int16_t *p, int w, int32_t *s, uint16_t *ws,
                      const Pull &k, const Inverse &inv, uint16x8_t full0, uint16x8_t full1) {
    auto a = vld1q_s16(ref), b = vld1q_s16(ref + w);
    Pixel8 t = sample8(p, a, k), u = sample8(p + w, b, k);
    bool sat = vmaxvq_u16(vorrq_u16(t.clip, u.clip)) != 0;
    int16x4_t cells;
    unsigned contribution;
    if (!sat && !vmaxvq_u16(vorrq_u16(vcgtq_u16(t.delta, full0), vcgtq_u16(u.delta, full1)))) {
        cells = vdup_n_s16(16);
        contribution = 256;
    } else {
        float32x4_t t0, t1, u0, u1;
        rowcost(t, a, inv, 0, sat, t0, t1);
        rowcost(u, b, inv, 2, sat, u0, u1);
        auto z = vpmaxq_f32(vmaxq_f32(t0, u0), vmaxq_f32(t1, u1));
        auto d = vsubq_f32(vdupq_n_f32(6.f), vminq_f32(z, vdupq_n_f32(6.f)));
        auto k4 = vminq_s32(vdupq_n_s32(16), vcvtq_s32_f32(vaddq_f32(vmulq_n_f32(d, 16.f / 3.f), vdupq_n_f32(.5f))));
        contribution = 4 * unsigned(vaddvq_s32(k4));
        if (!contribution) return 0;
        cells = vmovn_s32(k4);
    }
    const auto q = vcombine_s16(cells, cells);
    const auto wt = vzip1q_s16(q, q);
    vst1_u16(ws, vadd_u16(vld1_u16(ws), vreinterpret_u16_s16(cells)));
    accum8(s, t.v, wt);
    accum8(s + w, u.v, wt);
    return contribution;
}
}  // namespace edge_fast
