#pragma once
#if defined(__aarch64__)
#include <arm_neon.h>
namespace exact_colour {
using I = int32x4_t;

struct FloorLut {
    int32_t v[3][128];
    explicit FloorLut(const edge::Noise &noise) {
        for (int c = 0; c < 3; ++c)
            for (int j = 0; j < 128; ++j)
                v[c][j] = std::max(4, int(2 * noise.sigma[c][j]));
    }
};

template <int shift>
static inline I divzero(I v) {
    const I sign = vshrq_n_s32(v, 31);
    return vshrq_n_s32(vaddq_s32(v, vandq_s32(sign, vdupq_n_s32((1 << shift) - 1))), shift);
}

static inline I floor4(const FloorLut &fl, int c, I v) {
    // 100% bit-exact equivalent of std::max(4, int(2 * noise.at(c, x[i]))) with zero stack spill.
    const I bin = vminq_s32(vshrq_n_s32(vmaxq_s32(v, vdupq_n_s32(0)), 8), vdupq_n_s32(127));
    const int32_t hi = vmaxvq_s32(bin);
    const int32_t *t = fl.v[c];
    if (vminvq_s32(bin) == hi) [[likely]] return vdupq_n_s32(t[hi]);
    I res = vdupq_n_s32(t[vgetq_lane_s32(bin, 0)]);
    res = vsetq_lane_s32(t[vgetq_lane_s32(bin, 1)], res, 1);
    res = vsetq_lane_s32(t[vgetq_lane_s32(bin, 2)], res, 2);
    res = vsetq_lane_s32(t[vgetq_lane_s32(bin, 3)], res, 3);
    return res;
}

static inline I mix4(I a, I b, I ga, I gb) {
#ifdef BAYER1X_STRICT_EXACT
    // Strict Tier-A bit-exact mode: mirrors scalar float operations including left-associative a*t*t.
    auto t = vdivq_f32(vcvtq_f32_s32(gb), vcvtq_f32_s32(vaddq_s32(ga, gb)));
    auto u = vsubq_f32(vdupq_n_f32(1.f), t);
    auto sum = vaddq_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(a), t), t),
                         vmulq_f32(vmulq_f32(vcvtq_f32_s32(b), u), u));
    return vcvtq_s32_f32(vrndiq_f32(vdivq_f32(sum, vaddq_f32(vmulq_f32(t, t), vmulq_f32(u, u)))));
#else
    // Tier-B algebraic identity: (a*t^2 + b*u^2)/(t^2 + u^2) == b + (a - b) * (gb^2 / (ga^2 + gb^2)).
    // Halves divisions (1 IEEE-exact vdivq_f32 instead of 2) and replaces vrndiq+vcvt with single FCVTNS.
    // ga, gb in [4, ~230000] => ga^2 + gb^2 in [32, ~1.1e11] (zero FP32 overflow/underflow).
    const float32x4_t fga = vcvtq_f32_s32(ga);
    const float32x4_t fgb = vcvtq_f32_s32(gb);
    const float32x4_t gb2 = vmulq_f32(fgb, fgb);
    const float32x4_t den = vfmaq_f32(gb2, fga, fga);
    const float32x4_t w = vdivq_f32(gb2, den);
    const float32x4_t fa = vcvtq_f32_s32(a);
    const float32x4_t fb = vcvtq_f32_s32(b);
    return vcvtnq_s32_f32(vfmaq_f32(fb, vsubq_f32(fa, fb), w));
#endif
}

template <int k>
static inline void gblock_k(int *out, int x, int c, const int16_t *r, const int16_t *p, const int16_t *n,
                            const int16_t *pp, const int16_t *nn, const FloorLut &fl) {
    constexpr int j = 1 - k;
    const int16x4x2_t rc = vld2_s16(r + x);
    const int16x4_t v16 = rc.val[k];
    const int16x4_t g16 = rc.val[j];
    const int16x4_t l16 = (k == 0) ? vext_s16(vdup_n_s16(r[x - 1]), g16, 3) : g16;
    const int16x4_t rt16 = (k == 0) ? g16 : vext_s16(g16, vdup_n_s16(r[x + 8]), 1);
    const int16x4_t rm2_16 = vext_s16(vdup_n_s16(r[x - 2 + k]), v16, 3);
    const int16x4_t rp2_16 = vext_s16(v16, vdup_n_s16(r[x + 8 + k]), 1);

    const I v = vmovl_s16(v16), l = vmovl_s16(l16), rt = vmovl_s16(rt16);
    const I u = vmovl_s16(vld2_s16(p + x).val[k]);
    const I d = vmovl_s16(vld2_s16(n + x).val[k]);
    const I pu = vmovl_s16(vld2_s16(pp + x).val[k]);
    const I nd = vmovl_s16(vld2_s16(nn + x).val[k]);
    const I v2 = vaddq_s32(v, v);
    const I ch = vsubq_s32(vsubq_s32(v2, vmovl_s16(rm2_16)), vmovl_s16(rp2_16));
    const I cv = vsubq_s32(vsubq_s32(v2, pu), nd);
    const I floor = floor4(fl, c, v);
    const I span = vshrq_n_s32(vaddq_s32(floor, vsubq_s32(vmaxq_s32(vmaxq_s32(l, rt), vmaxq_s32(u, d)),
                                                          vminq_s32(vminq_s32(l, rt), vminq_s32(u, d)))), 1);
    const auto dir = [&](I a, I b, I z) {
        return vaddq_s32(divzero<1>(vaddq_s32(a, b)),
                         vmaxq_s32(vnegq_s32(span), vminq_s32(span, divzero<2>(z))));
    };
    const I gh = vaddq_s32(floor, vaddq_s32(vabdq_s32(l, rt), vabsq_s32(ch)));
    const I gv = vaddq_s32(floor, vaddq_s32(vabdq_s32(u, d), vabsq_s32(cv)));
    int32x4x2_t pair;
    pair.val[k] = mix4(dir(l, rt, ch), dir(u, d, cv), gh, gv);
    pair.val[j] = vmovl_s16(g16);
    vst2q_s32(out + x, pair);
}

static inline void gblock(int *out, int x, int k, int c, const int16_t *r, const int16_t *p, const int16_t *n,
                          const int16_t *pp, const int16_t *nn, const FloorLut &fl) {
    if (k == 0) gblock_k<0>(out, x, c, r, p, n, pp, nn, fl);
    else gblock_k<1>(out, x, c, r, p, n, pp, nn, fl);
}

static inline uint16x4_t encode(I v) {
    // [0,30000] * 65535 / 30000 rounded = (v*4369+1000)/2000.
    // ceil(2^39/2000) overshoots by < 1/2000 over this entire numerator range.
    const uint32_t inv = 274877907u;
    auto z = vreinterpretq_u32_s32(vmaxq_s32(vdupq_n_s32(0), vminq_s32(v, vdupq_n_s32(30000))));
    auto a = vmlaq_n_u32(vdupq_n_u32(1000), z, 4369);
    auto h = vcombine_u32(vshrn_n_u64(vmull_n_u32(vget_low_u32(a), inv), 32),
                          vshrn_n_u64(vmull_n_u32(vget_high_u32(a), inv), 32));
    return vmovn_u32(vshrq_n_u32(h, 7));
}

template <int k>
static inline void rgbblock_k(uint16_t *dest, int x, int c, const int16_t *r, const int16_t *p, const int16_t *n,
                              const int *gp, const int *gc, const int *gn, const FloorLut &fl) {
    constexpr int j = 1 - k;
    const int16x4x2_t rc = vld2_s16(r + x);
    const int16x4x2_t rp = vld2_s16(p + x);
    const int16x4x2_t rn = vld2_s16(n + x);
    const int32x4x2_t gcc = vld2q_s32(gc + x);
    const int32x4x2_t gpp = vld2q_s32(gp + x);
    const int32x4x2_t gnn = vld2q_s32(gn + x);

    I all[2][3];
    const I g = gcc.val[k], gj = gcc.val[j];
    all[k][1] = g;
    all[j][1] = gj;

    // Diagonal neighbors around phase k live on phase j of rows p and n.
    const I lu = vmovl_s16((k == 0) ? vext_s16(vdup_n_s16(p[x - 1]), rp.val[1], 3) : rp.val[0]);
    const I ru = vmovl_s16((k == 0) ? rp.val[1] : vext_s16(rp.val[0], vdup_n_s16(p[x + 8]), 1));
    const I ld = vmovl_s16((k == 0) ? vext_s16(vdup_n_s16(n[x - 1]), rn.val[1], 3) : rn.val[0]);
    const I rd = vmovl_s16((k == 0) ? rn.val[1] : vext_s16(rn.val[0], vdup_n_s16(n[x + 8]), 1));

    const I glu = (k == 0) ? vextq_s32(vdupq_n_s32(gp[x - 1]), gpp.val[1], 3) : gpp.val[0];
    const I gru = (k == 0) ? gpp.val[1] : vextq_s32(gpp.val[0], vdupq_n_s32(gp[x + 8]), 1);
    const I gld = (k == 0) ? vextq_s32(vdupq_n_s32(gn[x - 1]), gnn.val[1], 3) : gnn.val[0];
    const I grd = (k == 0) ? gnn.val[1] : vextq_s32(gnn.val[0], vdupq_n_s32(gn[x + 8]), 1);

    const I a = vaddq_s32(vsubq_s32(lu, glu), vsubq_s32(rd, grd));
    const I b = vaddq_s32(vsubq_s32(ru, gru), vsubq_s32(ld, gld));
    const I f = floor4(fl, 2 - c, g);
    const I ga = vaddq_s32(f, vaddq_s32(vabdq_s32(lu, rd), vabdq_s32(glu, grd)));
    const I gb = vaddq_s32(f, vaddq_s32(vabdq_s32(ru, ld), vabdq_s32(gru, gld)));
    all[k][c] = vmovl_s16(rc.val[k]);
    all[k][2 - c] = vaddq_s32(g, mix4(divzero<1>(a), divzero<1>(b), ga, gb));

    // Horizontal neighbors around phase j live on phase k of row r / gc.
    const I rl = vmovl_s16((k == 0) ? rc.val[0] : vext_s16(vdup_n_s16(r[x - 1]), rc.val[1], 3));
    const I rr = vmovl_s16((k == 0) ? vext_s16(rc.val[0], vdup_n_s16(r[x + 8]), 1) : rc.val[1]);
    const I gl = (k == 0) ? gcc.val[0] : vextq_s32(vdupq_n_s32(gc[x - 1]), gcc.val[1], 3);
    const I gr = (k == 0) ? vextq_s32(gcc.val[0], vdupq_n_s32(gc[x + 8]), 1) : gcc.val[1];
    const I hor = vaddq_s32(vsubq_s32(rl, gl), vsubq_s32(rr, gr));
    const I vert = vaddq_s32(vsubq_s32(vmovl_s16(rp.val[j]), gpp.val[j]),
                             vsubq_s32(vmovl_s16(rn.val[j]), gnn.val[j]));
    all[j][c] = vaddq_s32(gj, divzero<1>(hor));
    all[j][2 - c] = vaddq_s32(gj, divzero<1>(vert));

    uint16x8x3_t packed;
    for (int ch = 0; ch < 3; ++ch) {
        const auto z = vzip_u16(encode(all[0][ch]), encode(all[1][ch]));
        packed.val[ch] = vcombine_u16(z.val[0], z.val[1]);
    }
    vst3q_u16(dest + size_t(x) * 3, packed);
}

static inline void rgbblock(uint16_t *dest, int x, int k, int c, const int16_t *r, const int16_t *p, const int16_t *n,
                            const int *gp, const int *gc, const int *gn, const FloorLut &fl) {
    if (k == 0) rgbblock_k<0>(dest, x, c, r, p, n, gp, gc, gn, fl);
    else rgbblock_k<1>(dest, x, c, r, p, n, gp, gc, gn, fl);
}
}  // namespace exact_colour
#endif
