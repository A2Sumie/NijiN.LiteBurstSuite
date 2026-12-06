#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include "nj_native_colour.hpp"

namespace heraw_photo_flux {

struct RestoreStats {
    size_t tiles = 0;
    size_t proposals = 0;
    size_t step1_fits = 0;
    size_t ridge_fits = 0;
    size_t colour_fits = 0;
    size_t changed_over_1dn = 0;
    size_t total_samples = 0;
    double rms_update = 0.0;
    double max_abs_mean_drift = 0.0;
    double elapsed_s = 0.0;
};

namespace detail {

constexpr double kPi = 3.14159265358979323846264338327950288;

template <typename T>
constexpr T clamp_v(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

constexpr int kQ = 4;
constexpr int kStepWidths = 13;
constexpr int kStepShifts = 21;
constexpr int kStepAtoms = kStepWidths * kStepShifts; // 273
constexpr int kStepBins = 49;                         // [-6.0 .. +6.0] step 0.25
constexpr int kStepBinsPad = 52;                      // 4-double SIMD multiple

constexpr int kColSigmas = 11;
constexpr int kColMus = 17;
constexpr int kColAtoms = kColSigmas * kColMus;       // 187
constexpr int kColBins = 65;                          // [-8.0 .. +8.0] step 0.25
constexpr int kColBinsPad = 68;                       // 4-double SIMD multiple

inline double norm_cdf(double x) noexcept {
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

// Exact double-precision cos(z)^2 for |z| <= pi/2 (6 FMAs, error < 1.1e-16, zero libm call)
inline double cos2_half_pi_d(double z) noexcept {
    const double s = z * z;
    const double c = 1.0 - s * (0.5 - s * (4.1666666666666664e-2 - s * (1.3888888888888889e-3 -
                     s * (2.4801587301587302e-5 - s * (2.7557319223985893e-7 - s * 2.0876756987868099e-9)))));
    return c * c;
}

inline int idx_reflect_scipy(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * n;
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - 1 - m);
}

inline int idx_reflect101_cv(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * (n - 1);
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - m);
}

struct Dictionaries {
    double axis49[kStepBinsPad]{};
    double scales273[kStepAtoms]{};
    double centres273[kStepAtoms]{};
    double dic[kStepAtoms][kStepBinsPad]{};
    double dic2[kStepAtoms][kStepBinsPad]{};
    double ridge[kStepAtoms][kStepBinsPad]{};
    double ridge2[kStepAtoms][kStepBinsPad]{};

    double grid65[kColBinsPad]{};
    double mu187[kColAtoms]{};
    double sigma187[kColAtoms]{};
    double shapes[kColAtoms][kColBinsPad]{};
    double shapes2[kColAtoms][kColBinsPad]{};

    float lanczos_s1[4][8]{}; // Q=4, scale=1 -> step 0.25 (phases 0, 0.25, 0.5, 0.75)
    float lanczos_s2[2][8]{}; // Q=4, scale=2 -> step 0.50 (phases 0, 0.50)

    Dictionaries() noexcept {
        static constexpr double kWidths[kStepWidths] = {
            0.36, 0.44, 0.54, 0.66, 0.80, 0.98, 1.18, 1.42, 1.70, 2.03, 2.43, 2.90, 3.50
        };
        for (int b = 0; b < kStepBins; ++b) axis49[b] = -6.0 + 0.25 * double(b);
        for (int wi = 0; wi < kStepWidths; ++wi) {
            for (int si = 0; si < kStepShifts; ++si) {
                const int ix = wi * kStepShifts + si;
                const double w = kWidths[wi];
                const double c = -2.5 + 0.25 * double(si);
                scales273[ix] = w;
                centres273[ix] = c;
                for (int b = 0; b < kStepBins; ++b) {
                    const double u = (axis49[b] - c) / w;
                    const double d = norm_cdf(u);
                    const double r = std::exp(-0.5 * u * u);
                    dic[ix][b] = d;
                    dic2[ix][b] = d * d;
                    ridge[ix][b] = r;
                    ridge2[ix][b] = r * r;
                }
            }
        }

        static constexpr double kColSigList[kColSigmas] = {
            0.38, 0.50, 0.65, 0.82, 1.00, 1.25, 1.53, 1.90, 2.30, 2.80, 3.40
        };
        for (int b = 0; b < kColBins; ++b) grid65[b] = -8.0 + 0.25 * double(b);
        // np.meshgrid(mu_17, sigma_11) uses default indexing="xy": outer=sigma (11), inner=mu (17)
        for (int si = 0; si < kColSigmas; ++si) {
            for (int mi = 0; mi < kColMus; ++mi) {
                const int ix = si * kColMus + mi;
                const double mu = -2.0 + 0.25 * double(mi);
                const double sg = kColSigList[si];
                mu187[ix] = mu;
                sigma187[ix] = sg;
                for (int b = 0; b < kColBins; ++b) {
                    const double s = norm_cdf((grid65[b] - mu) / sg);
                    shapes[ix][b] = s;
                    shapes2[ix][b] = s * s;
                }
            }
        }

        auto fill_lanczos = [](double frac, float out[8]) noexcept {
            if (frac <= 1e-12) {
                for (int k = 0; k < 8; ++k) out[k] = (k == 3) ? 1.0f : 0.0f;
                return;
            }
            double sum = 0.0;
            double w[8]{};
            for (int k = 0; k < 8; ++k) {
                const double d = frac - double(k - 3);
                if (std::fabs(d) < 1e-12) {
                    w[k] = 1.0;
                } else if (std::fabs(d) >= 4.0) {
                    w[k] = 0.0;
                } else {
                    const double pd = kPi * d;
                    const double pd4 = 0.25 * pd;
                    w[k] = (std::sin(pd) * std::sin(pd4)) / (pd * pd4);
                }
                sum += w[k];
            }
            const double inv = 1.0 / sum;
            for (int k = 0; k < 8; ++k) out[k] = float(w[k] * inv);
        };
        for (int p = 0; p < 4; ++p) fill_lanczos(0.25 * double(p), lanczos_s1[p]);
        for (int p = 0; p < 2; ++p) fill_lanczos(0.50 * double(p), lanczos_s2[p]);
    }
};

inline const Dictionaries& dicts() noexcept {
    static const Dictionaries d{};
    return d;
}

// Separable 2D Gaussian filter on HWC3 float array with scipy mode="reflect" (d c b a | a b c d)
inline void gaussian_filter_hwc3_reflect(
    const float* src, float* dst, int H, int W, double sigma, double truncate,
    std::vector<float>& tmp_buf, std::vector<float>& ker_buf
) {
    const size_t n3 = size_t(H) * size_t(W) * 3u;
    if (sigma <= 1e-6 || H <= 0 || W <= 0) {
        if (src != dst) std::memcpy(dst, src, n3 * sizeof(float));
        return;
    }
    const int rad = int(truncate * sigma + 0.5);
    if (rad <= 0) {
        if (src != dst) std::memcpy(dst, src, n3 * sizeof(float));
        return;
    }
    const int klen = 2 * rad + 1;
    ker_buf.resize(size_t(klen));
    double ksum = 0.0;
    for (int k = -rad; k <= rad; ++k) {
        const double w = std::exp(-0.5 * (double(k) / sigma) * (double(k) / sigma));
        ker_buf[size_t(k + rad)] = float(w);
        ksum += w;
    }
    const float inv_ksum = float(1.0 / ksum);
    for (int k = 0; k < klen; ++k) ker_buf[size_t(k)] *= inv_ksum;

    tmp_buf.resize(n3);
    const float* __restrict kw = ker_buf.data();

    // Horizontal pass
    for (int y = 0; y < H; ++y) {
        const float* __restrict srow = src + size_t(y) * size_t(W) * 3u;
        float* __restrict drow = tmp_buf.data() + size_t(y) * size_t(W) * 3u;
        const int x_in0 = std::min(W, rad);
        const int x_in1 = std::max(x_in0, W - rad);
        for (int x = 0; x < x_in0; ++x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                const float w = kw[k + rad];
                const float* p = srow + size_t(idx_reflect_scipy(x + k, W)) * 3u;
                a0 += w * p[0]; a1 += w * p[1]; a2 += w * p[2];
            }
            drow[x * 3 + 0] = a0; drow[x * 3 + 1] = a1; drow[x * 3 + 2] = a2;
        }
        for (int x = x_in0; x < x_in1; ++x) {
            float a0 = kw[rad] * srow[x * 3 + 0];
            float a1 = kw[rad] * srow[x * 3 + 1];
            float a2 = kw[rad] * srow[x * 3 + 2];
            for (int k = 1; k <= rad; ++k) {
                const float w = kw[rad + k];
                const float* pm = srow + size_t(x - k) * 3u;
                const float* pp = srow + size_t(x + k) * 3u;
                a0 += w * (pm[0] + pp[0]);
                a1 += w * (pm[1] + pp[1]);
                a2 += w * (pm[2] + pp[2]);
            }
            drow[x * 3 + 0] = a0; drow[x * 3 + 1] = a1; drow[x * 3 + 2] = a2;
        }
        for (int x = x_in1; x < W; ++x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                const float w = kw[k + rad];
                const float* p = srow + size_t(idx_reflect_scipy(x + k, W)) * 3u;
                a0 += w * p[0]; a1 += w * p[1]; a2 += w * p[2];
            }
            drow[x * 3 + 0] = a0; drow[x * 3 + 1] = a1; drow[x * 3 + 2] = a2;
        }
    }

    // Vertical pass (blocked in 256-float L1 chunks for wide-sigma cache locality)
    const size_t stride = size_t(W) * 3u;
    for (int y = 0; y < H; ++y) {
        float* __restrict drow = dst + size_t(y) * stride;
        const float w0 = kw[rad];
        const float* __restrict r_cen = tmp_buf.data() + size_t(y) * stride;
        for (size_t i0 = 0; i0 < stride; i0 += 256u) {
            const size_t ie = std::min(stride, i0 + 256u);
            for (size_t i = i0; i < ie; ++i) drow[i] = w0 * r_cen[i];
            for (int k = 1; k <= rad; ++k) {
                const float w = kw[rad + k];
                const float* __restrict rm = tmp_buf.data() + size_t(idx_reflect_scipy(y - k, H)) * stride;
                const float* __restrict rp = tmp_buf.data() + size_t(idx_reflect_scipy(y + k, H)) * stride;
                for (size_t i = i0; i < ie; ++i) {
                    drow[i] += w * (rm[i] + rp[i]);
                }
            }
        }
    }
}

// Separable 2D Gaussian filter on scalar HW float array with scipy mode="reflect"
inline void gaussian_filter_hw1_reflect(
    const float* src, float* dst, int H, int W, double sigma, double truncate,
    std::vector<float>& tmp_buf, std::vector<float>& ker_buf
) {
    const size_t n = size_t(H) * size_t(W);
    const int rad = int(truncate * sigma + 0.5);
    if (rad <= 0 || H <= 0 || W <= 0) {
        if (src != dst) std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    const int klen = 2 * rad + 1;
    ker_buf.resize(size_t(klen));
    double ksum = 0.0;
    for (int k = -rad; k <= rad; ++k) {
        const double w = std::exp(-0.5 * (double(k) / sigma) * (double(k) / sigma));
        ker_buf[size_t(k + rad)] = float(w);
        ksum += w;
    }
    const float inv_ksum = float(1.0 / ksum);
    for (int k = 0; k < klen; ++k) ker_buf[size_t(k)] *= inv_ksum;

    tmp_buf.resize(n);
    const float* __restrict kw = ker_buf.data();
    for (int y = 0; y < H; ++y) {
        const float* __restrict srow = src + size_t(y) * size_t(W);
        float* __restrict drow = tmp_buf.data() + size_t(y) * size_t(W);
        const int x_in0 = std::min(W, rad);
        const int x_in1 = std::max(x_in0, W - rad);
        for (int x = 0; x < x_in0; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) acc += kw[k + rad] * srow[idx_reflect_scipy(x + k, W)];
            drow[x] = acc;
        }
        for (int x = x_in0; x < x_in1; ++x) {
            float acc = kw[rad] * srow[x];
            for (int k = 1; k <= rad; ++k) acc += kw[rad + k] * (srow[x - k] + srow[x + k]);
            drow[x] = acc;
        }
        for (int x = x_in1; x < W; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) acc += kw[k + rad] * srow[idx_reflect_scipy(x + k, W)];
            drow[x] = acc;
        }
    }
    for (int y = 0; y < H; ++y) {
        float* __restrict drow = dst + size_t(y) * size_t(W);
        const float w0 = kw[rad];
        const float* __restrict r0 = tmp_buf.data() + size_t(y) * size_t(W);
        for (int x = 0; x < W; ++x) drow[x] = w0 * r0[x];
        for (int k = 1; k <= rad; ++k) {
            const float w = kw[rad + k];
            const float* __restrict rm = tmp_buf.data() + size_t(idx_reflect_scipy(y - k, H)) * size_t(W);
            const float* __restrict rp = tmp_buf.data() + size_t(idx_reflect_scipy(y + k, H)) * size_t(W);
            for (int x = 0; x < W; ++x) drow[x] += w * (rm[x] + rp[x]);
        }
    }
}

struct LatticeScratch {
    std::vector<float> kg, kt, ku;
    std::vector<float> h_mg, h_mt, h_mu, h_zg, h_zt;
    std::vector<float> v_acc;
};

// Exact C++ port of sharp_physical.lattice(m, z, sigma, scale, linear)
// m, z are Hq x Wq x 3 (Hq = H1 * 4, Wq = W1 * 4). Output is (H1 * scale) x (W1 * scale) x 3.
inline void lattice_hwc3(
    const float* __restrict m, const float* __restrict z,
    int Hq, int Wq, double sigma, int scale, bool linear,
    float* __restrict out, LatticeScratch& sc
) {
    const int rad = int(std::ceil(3.5 * sigma * double(kQ)));
    const int step = kQ / scale;
    const int Ho = Hq / step;
    const int Wo = Wq / step;
    const int klen = 2 * rad + 1;
    sc.kg.resize(size_t(klen));
    sc.kt.resize(size_t(klen));
    sc.ku.resize(size_t(klen));
    for (int k = -rad; k <= rad; ++k) {
        const double pos = double(k) / double(kQ);
        const double g = std::exp(-0.5 * (pos / sigma) * (pos / sigma));
        sc.kg[size_t(k + rad)] = float(g);
        sc.kt[size_t(k + rad)] = float(g * pos);
        sc.ku[size_t(k + rad)] = float(g * pos * pos);
    }

    const size_t h_sz = size_t(Hq) * size_t(Wo) * 3u;
    sc.h_mg.resize(h_sz);
    sc.h_zg.resize(h_sz);
    if (linear) {
        sc.h_mt.resize(h_sz);
        sc.h_mu.resize(h_sz);
        sc.h_zt.resize(h_sz);
    }

    const float* __restrict kg = sc.kg.data();
    const float* __restrict kt = sc.kt.data();
    const float* __restrict ku = sc.ku.data();

    // Horizontal correlation evaluated only at subsampled columns xq = xo * step (BORDER_REFLECT_101)
    for (int yq = 0; yq < Hq; ++yq) {
        const float* __restrict mrow = m + size_t(yq) * size_t(Wq) * 3u;
        const float* __restrict zrow = z + size_t(yq) * size_t(Wq) * 3u;
        const size_t dbase = size_t(yq) * size_t(Wo) * 3u;
        float* __restrict dmg = sc.h_mg.data() + dbase;
        float* __restrict dzg = sc.h_zg.data() + dbase;
        if (!linear) {
            for (int xo = 0; xo < Wo; ++xo) {
                const int xq = xo * step;
                float mg0 = 0.0f, mg1 = 0.0f, mg2 = 0.0f;
                float zg0 = 0.0f, zg1 = 0.0f, zg2 = 0.0f;
                if (xq >= rad && xq + rad < Wq) {
                    const float g0 = kg[rad];
                    const float* mp0 = mrow + size_t(xq) * 3u;
                    const float* zp0 = zrow + size_t(xq) * 3u;
                    mg0 = g0 * mp0[0]; mg1 = g0 * mp0[1]; mg2 = g0 * mp0[2];
                    zg0 = g0 * zp0[0]; zg1 = g0 * zp0[1]; zg2 = g0 * zp0[2];
                    for (int k = 1; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const float* mm = mrow + size_t(xq - k) * 3u;
                        const float* mp = mrow + size_t(xq + k) * 3u;
                        const float* zm = zrow + size_t(xq - k) * 3u;
                        const float* zp = zrow + size_t(xq + k) * 3u;
                        mg0 += gk * (mm[0] + mp[0]); mg1 += gk * (mm[1] + mp[1]); mg2 += gk * (mm[2] + mp[2]);
                        zg0 += gk * (zm[0] + zp[0]); zg1 += gk * (zm[1] + zp[1]); zg2 += gk * (zm[2] + zp[2]);
                    }
                } else {
                    for (int k = -rad; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const int xi = idx_reflect101_cv(xq + k, Wq);
                        const float* mp = mrow + size_t(xi) * 3u;
                        const float* zp = zrow + size_t(xi) * 3u;
                        mg0 += gk * mp[0]; mg1 += gk * mp[1]; mg2 += gk * mp[2];
                        zg0 += gk * zp[0]; zg1 += gk * zp[1]; zg2 += gk * zp[2];
                    }
                }
                dmg[xo * 3 + 0] = mg0; dmg[xo * 3 + 1] = mg1; dmg[xo * 3 + 2] = mg2;
                dzg[xo * 3 + 0] = zg0; dzg[xo * 3 + 1] = zg1; dzg[xo * 3 + 2] = zg2;
            }
        } else {
            float* __restrict dmt = sc.h_mt.data() + dbase;
            float* __restrict dmu = sc.h_mu.data() + dbase;
            float* __restrict dzt = sc.h_zt.data() + dbase;
            for (int xo = 0; xo < Wo; ++xo) {
                const int xq = xo * step;
                float mg0 = 0.0f, mg1 = 0.0f, mg2 = 0.0f;
                float mt0 = 0.0f, mt1 = 0.0f, mt2 = 0.0f;
                float mu0 = 0.0f, mu1 = 0.0f, mu2 = 0.0f;
                float zg0 = 0.0f, zg1 = 0.0f, zg2 = 0.0f;
                float zt0 = 0.0f, zt1 = 0.0f, zt2 = 0.0f;
                if (xq >= rad && xq + rad < Wq) {
                    const float g0 = kg[rad];
                    const float* mp0 = mrow + size_t(xq) * 3u;
                    const float* zp0 = zrow + size_t(xq) * 3u;
                    mg0 = g0 * mp0[0]; mg1 = g0 * mp0[1]; mg2 = g0 * mp0[2];
                    zg0 = g0 * zp0[0]; zg1 = g0 * zp0[1]; zg2 = g0 * zp0[2];
                    for (int k = 1; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const float tk = kt[rad + k]; // note kt[rad - k] == -tk
                        const float uk = ku[rad + k];
                        const float* mm = mrow + size_t(xq - k) * 3u;
                        const float* mp = mrow + size_t(xq + k) * 3u;
                        const float* zm = zrow + size_t(xq - k) * 3u;
                        const float* zp = zrow + size_t(xq + k) * 3u;
                        const float ms0 = mp[0] + mm[0], ms1 = mp[1] + mm[1], ms2 = mp[2] + mm[2];
                        const float md0 = mp[0] - mm[0], md1 = mp[1] - mm[1], md2 = mp[2] - mm[2];
                        const float zs0 = zp[0] + zm[0], zs1 = zp[1] + zm[1], zs2 = zp[2] + zm[2];
                        const float zd0 = zp[0] - zm[0], zd1 = zp[1] - zm[1], zd2 = zp[2] - zm[2];
                        mg0 += gk * ms0; mg1 += gk * ms1; mg2 += gk * ms2;
                        mt0 += tk * md0; mt1 += tk * md1; mt2 += tk * md2;
                        mu0 += uk * ms0; mu1 += uk * ms1; mu2 += uk * ms2;
                        zg0 += gk * zs0; zg1 += gk * zs1; zg2 += gk * zs2;
                        zt0 += tk * zd0; zt1 += tk * zd1; zt2 += tk * zd2;
                    }
                } else {
                    for (int k = -rad; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const float tk = kt[rad + k];
                        const float uk = ku[rad + k];
                        const int xi = idx_reflect101_cv(xq + k, Wq);
                        const float* mp = mrow + size_t(xi) * 3u;
                        const float* zp = zrow + size_t(xi) * 3u;
                        mg0 += gk * mp[0]; mg1 += gk * mp[1]; mg2 += gk * mp[2];
                        mt0 += tk * mp[0]; mt1 += tk * mp[1]; mt2 += tk * mp[2];
                        mu0 += uk * mp[0]; mu1 += uk * mp[1]; mu2 += uk * mp[2];
                        zg0 += gk * zp[0]; zg1 += gk * zp[1]; zg2 += gk * zp[2];
                        zt0 += tk * zp[0]; zt1 += tk * zp[1]; zt2 += tk * zp[2];
                    }
                }
                dmg[xo * 3 + 0] = mg0; dmg[xo * 3 + 1] = mg1; dmg[xo * 3 + 2] = mg2;
                dmt[xo * 3 + 0] = mt0; dmt[xo * 3 + 1] = mt1; dmt[xo * 3 + 2] = mt2;
                dmu[xo * 3 + 0] = mu0; dmu[xo * 3 + 1] = mu1; dmu[xo * 3 + 2] = mu2;
                dzg[xo * 3 + 0] = zg0; dzg[xo * 3 + 1] = zg1; dzg[xo * 3 + 2] = zg2;
                dzt[xo * 3 + 0] = zt0; dzt[xo * 3 + 1] = zt1; dzt[xo * 3 + 2] = zt2;
            }
        }
    }

    // Vertical correlation evaluated only at yq = yo * step (contiguous row-wise SIMD across w3)
    const size_t w3 = size_t(Wo) * 3u;
    const float reg = float(0.035 * sigma * sigma);
    sc.v_acc.resize((linear ? 9u : 2u) * w3);
    for (int yo = 0; yo < Ho; ++yo) {
        const int yq = yo * step;
        float* __restrict drow = out + size_t(yo) * w3;
        const float g0 = kg[rad];
        if (!linear) {
            float* __restrict s_row = sc.v_acc.data();
            float* __restrict v_row = s_row + w3;
            const float* __restrict mg0 = sc.h_mg.data() + size_t(yq) * w3;
            const float* __restrict zg0 = sc.h_zg.data() + size_t(yq) * w3;
            for (size_t i = 0; i < w3; ++i) {
                s_row[i] = g0 * mg0[i];
                v_row[i] = g0 * zg0[i];
            }
            for (int k = 1; k <= rad; ++k) {
                const float gk = kg[rad + k];
                const size_t rm = size_t(idx_reflect101_cv(yq - k, Hq)) * w3;
                const size_t rp = size_t(idx_reflect101_cv(yq + k, Hq)) * w3;
                const float* __restrict mgm = sc.h_mg.data() + rm;
                const float* __restrict mgp = sc.h_mg.data() + rp;
                const float* __restrict zgm = sc.h_zg.data() + rm;
                const float* __restrict zgp = sc.h_zg.data() + rp;
                for (size_t i = 0; i < w3; ++i) {
                    s_row[i] += gk * (mgp[i] + mgm[i]);
                    v_row[i] += gk * (zgp[i] + zgm[i]);
                }
            }
            for (size_t i = 0; i < w3; ++i) {
                drow[i] = v_row[i] / std::max(1e-8f, s_row[i]);
            }
        } else {
            float* __restrict s_row = sc.v_acc.data();
            float* __restrict v_row = s_row + 1u * w3;
            float* __restrict mx_row = s_row + 2u * w3;
            float* __restrict my_row = s_row + 3u * w3;
            float* __restrict ztx_row = s_row + 4u * w3;
            float* __restrict zty_row = s_row + 5u * w3;
            float* __restrict mug_row = s_row + 6u * w3;
            float* __restrict mgu_row = s_row + 7u * w3;
            float* __restrict mtt_row = s_row + 8u * w3;
            const size_t r0 = size_t(yq) * w3;
            const float* __restrict mg0 = sc.h_mg.data() + r0;
            const float* __restrict mt0 = sc.h_mt.data() + r0;
            const float* __restrict mu0 = sc.h_mu.data() + r0;
            const float* __restrict zg0 = sc.h_zg.data() + r0;
            const float* __restrict zt0 = sc.h_zt.data() + r0;
            for (size_t i = 0; i < w3; ++i) {
                s_row[i] = g0 * mg0[i];
                v_row[i] = g0 * zg0[i];
                mx_row[i] = g0 * mt0[i];
                my_row[i] = 0.0f;
                ztx_row[i] = g0 * zt0[i];
                zty_row[i] = 0.0f;
                mug_row[i] = g0 * mu0[i];
                mgu_row[i] = 0.0f;
                mtt_row[i] = 0.0f;
            }
            for (int k = 1; k <= rad; ++k) {
                const float gk = kg[rad + k];
                const float tk = kt[rad + k];
                const float uk = ku[rad + k];
                const size_t rm = size_t(idx_reflect101_cv(yq - k, Hq)) * w3;
                const size_t rp = size_t(idx_reflect101_cv(yq + k, Hq)) * w3;
                const float* __restrict mgm = sc.h_mg.data() + rm, * __restrict mgp = sc.h_mg.data() + rp;
                const float* __restrict mtm = sc.h_mt.data() + rm, * __restrict mtp = sc.h_mt.data() + rp;
                const float* __restrict mum = sc.h_mu.data() + rm, * __restrict mup = sc.h_mu.data() + rp;
                const float* __restrict zgm = sc.h_zg.data() + rm, * __restrict zgp = sc.h_zg.data() + rp;
                const float* __restrict ztm = sc.h_zt.data() + rm, * __restrict ztp = sc.h_zt.data() + rp;
                for (size_t i = 0; i < w3; ++i) {
                    const float mgs = mgp[i] + mgm[i];
                    const float mgd = mgp[i] - mgm[i];
                    const float mts = mtp[i] + mtm[i];
                    const float mtd = mtp[i] - mtm[i];
                    const float zgs = zgp[i] + zgm[i];
                    const float zgd = zgp[i] - zgm[i];
                    s_row[i] += gk * mgs;
                    v_row[i] += gk * zgs;
                    mx_row[i] += gk * mts;
                    my_row[i] += tk * mgd;
                    ztx_row[i] += gk * (ztp[i] + ztm[i]);
                    zty_row[i] += tk * zgd;
                    mug_row[i] += gk * (mup[i] + mum[i]);
                    mgu_row[i] += uk * mgs;
                    mtt_row[i] += tk * mtd;
                }
            }
            for (size_t i = 0; i < w3; ++i) {
                const float s = s_row[i];
                const float den = std::max(1e-8f, s);
                const float inv_den = 1.0f / den;
                const float mean = v_row[i] * inv_den;
                if (s > 0.025f) {
                    const float mx = mx_row[i] * inv_den;
                    const float my = my_row[i] * inv_den;
                    const float cx = ztx_row[i] * inv_den - mean * mx;
                    const float cy = zty_row[i] * inv_den - mean * my;
                    const float vx = mug_row[i] * inv_den - mx * mx + reg;
                    const float vy = mgu_row[i] * inv_den - my * my + reg;
                    const float xy = mtt_row[i] * inv_den - mx * my;
                    const float det = std::max(1e-10f, vx * vy - xy * xy);
                    drow[i] = mean - (mx * (vy * cx - xy * cy) + my * (vx * cy - xy * cx)) / det;
                } else {
                    drow[i] = mean;
                }
            }
        }
    }
}

// Exact C++ port of joint_sharp.scatter(resolution, weights, values, sigma, scale)
// Separable 8-tap Lanczos-4 upsample onto Q=4 grid (BORDER_REFLECT_101) + sparse residual + lattice
inline void scatter_hwc3(
    const float* __restrict resolution, int Ho, int Wo,
    const float* __restrict weights, const float* __restrict values,
    const uint8_t* __restrict nz_q, uint8_t mask_bits,
    int Hq, int Wq, double sigma, int scale,
    float* __restrict out,
    std::vector<float>& up_h_buf, std::vector<float>& res_q_buf, LatticeScratch& lsc
) {
    const auto& D = dicts();
    const int step = kQ / scale; // 4 for 1x, 2 for 2x
    up_h_buf.resize(size_t(Ho) * size_t(Wq) * 3u);

    // 1. Horizontal Lanczos-4 upsample: Ho x Wo -> Ho x Wq
    for (int yr = 0; yr < Ho; ++yr) {
        const float* __restrict srow = resolution + size_t(yr) * size_t(Wo) * 3u;
        float* __restrict drow = up_h_buf.data() + size_t(yr) * size_t(Wq) * 3u;
        for (int xq = 0; xq < Wq; ++xq) {
            const int i0 = xq / step;
            const int ph = xq % step;
            if (ph == 0) {
                const int xi = std::min(i0, Wo - 1);
                drow[xq * 3 + 0] = srow[xi * 3 + 0];
                drow[xq * 3 + 1] = srow[xi * 3 + 1];
                drow[xq * 3 + 2] = srow[xi * 3 + 2];
            } else {
                const float* __restrict lw = (scale == 1) ? D.lanczos_s1[ph] : D.lanczos_s2[ph];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                if (i0 >= 3 && i0 + 4 < Wo) {
                    for (int k = 0; k < 8; ++k) {
                        const float wk = lw[k];
                        const float* p = srow + size_t(i0 + k - 3) * 3u;
                        a0 += wk * p[0]; a1 += wk * p[1]; a2 += wk * p[2];
                    }
                } else {
                    for (int k = 0; k < 8; ++k) {
                        const float wk = lw[k];
                        const float* p = srow + size_t(idx_reflect101_cv(i0 + k - 3, Wo)) * 3u;
                        a0 += wk * p[0]; a1 += wk * p[1]; a2 += wk * p[2];
                    }
                }
                drow[xq * 3 + 0] = a0; drow[xq * 3 + 1] = a1; drow[xq * 3 + 2] = a2;
            }
        }
    }

    // 2. Vertical Lanczos-4 upsample + sparse residual: values - weights * measured
    const size_t wq3 = size_t(Wq) * 3u;
    res_q_buf.resize(size_t(Hq) * wq3);
    for (int yq = 0; yq < Hq; ++yq) {
        const int i0 = yq / step;
        const int ph = yq % step;
        const float* __restrict wrow = weights + size_t(yq) * wq3;
        const float* __restrict vrow = values + size_t(yq) * wq3;
        const uint8_t* __restrict nz_row = nz_q + size_t(yq) * size_t(Wq);
        float* __restrict rrow = res_q_buf.data() + size_t(yq) * wq3;
        if (ph == 0) {
            const float* __restrict mrow = up_h_buf.data() + size_t(std::min(i0, Ho - 1)) * wq3;
            for (int xq = 0; xq < Wq; ++xq) {
                const size_t i = size_t(xq) * 3u;
                if ((nz_row[xq] & mask_bits) == 0u) {
                    rrow[i] = 0.0f; rrow[i + 1] = 0.0f; rrow[i + 2] = 0.0f;
                    continue;
                }
                rrow[i]     = (wrow[i]     > 0.0f) ? (vrow[i]     - wrow[i]     * mrow[i])     : 0.0f;
                rrow[i + 1] = (wrow[i + 1] > 0.0f) ? (vrow[i + 1] - wrow[i + 1] * mrow[i + 1]) : 0.0f;
                rrow[i + 2] = (wrow[i + 2] > 0.0f) ? (vrow[i + 2] - wrow[i + 2] * mrow[i + 2]) : 0.0f;
            }
        } else {
            const float* __restrict lw = (scale == 1) ? D.lanczos_s1[ph] : D.lanczos_s2[ph];
            const float* rows[8];
            for (int k = 0; k < 8; ++k) {
                rows[k] = up_h_buf.data() + size_t(idx_reflect101_cv(i0 + k - 3, Ho)) * wq3;
            }
            for (int xq = 0; xq < Wq; ++xq) {
                const size_t i = size_t(xq) * 3u;
                if ((nz_row[xq] & mask_bits) == 0u) {
                    rrow[i] = 0.0f; rrow[i + 1] = 0.0f; rrow[i + 2] = 0.0f;
                    continue;
                }
                for (size_t c = 0; c < 3u; ++c) {
                    const size_t ic = i + c;
                    const float w = wrow[ic];
                    if (w > 0.0f) {
                        const float meas = lw[0] * rows[0][ic] + lw[1] * rows[1][ic] + lw[2] * rows[2][ic] + lw[3] * rows[3][ic] +
                                           lw[4] * rows[4][ic] + lw[5] * rows[5][ic] + lw[6] * rows[6][ic] + lw[7] * rows[7][ic];
                        rrow[ic] = vrow[ic] - w * meas;
                    } else {
                        rrow[ic] = 0.0f;
                    }
                }
            }
        }
    }

    // 3. Local-linear MLS lattice projection back to output grid
    lattice_hwc3(weights, res_q_buf.data(), Hq, Wq, sigma, scale, true, out, lsc);
}

struct Proposal {
    int y = 0;
    int x = 0;
    float nx = 1.0f;
    float ny = 0.0f;
    float coh = 0.0f;
};

// Exact C++ port of sharp_physical.proposals(pilot) with optional global cell alignment
inline std::vector<Proposal> find_proposals(
    const float* __restrict pilot, int H1, int W1,
    int global_y0, int global_x0, int full_H1, int full_W1,
    std::vector<float>& scratch_a, std::vector<float>& scratch_b
) {
    std::vector<Proposal> centres;
    if (H1 < 19 || W1 < 19) return centres;

    const size_t n1 = size_t(H1) * size_t(W1);
    std::vector<float> sm(n1 * 3u);
    gaussian_filter_hwc3_reflect(pilot, sm.data(), H1, W1, 0.95, 4.0, scratch_a, scratch_b);

    std::vector<float> gxx(n1, 0.0f), gxy(n1, 0.0f), gyy(n1, 0.0f), mag(n1, 0.0f);
    for (int y = 0; y < H1; ++y) {
        const int ym = std::max(0, y - 1), yp = std::min(H1 - 1, y + 1);
        const float wy = (y > 0 && y + 1 < H1) ? 0.5f : 1.0f;
        for (int x = 0; x < W1; ++x) {
            const int xm = std::max(0, x - 1), xp = std::min(W1 - 1, x + 1);
            const float wx = (x > 0 && x + 1 < W1) ? 0.5f : 1.0f;
            float xx = 0.0f, xy = 0.0f, yy = 0.0f;
            for (int c = 0; c < 3; ++c) {
                const float gx = wx * (sm[(size_t(y) * W1 + xp) * 3u + c] - sm[(size_t(y) * W1 + xm) * 3u + c]);
                const float gy = wy * (sm[(size_t(yp) * W1 + x) * 3u + c] - sm[(size_t(ym) * W1 + x) * 3u + c]);
                xx += gx * gx;
                xy += gx * gy;
                yy += gy * gy;
            }
            const size_t i = size_t(y) * W1 + x;
            gxx[i] = xx;
            gxy[i] = xy;
            gyy[i] = yy;
            mag[i] = std::sqrt(xx + yy);
        }
    }

    std::vector<float> aa(n1), ab(n1), bb(n1);
    gaussian_filter_hw1_reflect(gxx.data(), aa.data(), H1, W1, 2.5, 4.0, scratch_a, scratch_b);
    gaussian_filter_hw1_reflect(gxy.data(), ab.data(), H1, W1, 2.5, 4.0, scratch_a, scratch_b);
    gaussian_filter_hw1_reflect(gyy.data(), bb.data(), H1, W1, 2.5, 4.0, scratch_a, scratch_b);

    std::vector<float> coh(n1), phi(n1), loc(n1);
    auto bilerp_r101 = [&](float fx, float fy) -> float {
        const int x0 = int(std::floor(fx));
        const int y0 = int(std::floor(fy));
        const float tx = fx - float(x0);
        const float ty = fy - float(y0);
        const int rx0 = idx_reflect101_cv(x0, W1);
        const int rx1 = idx_reflect101_cv(x0 + 1, W1);
        const int ry0 = idx_reflect101_cv(y0, H1);
        const int ry1 = idx_reflect101_cv(y0 + 1, H1);
        const float v00 = mag[size_t(ry0) * W1 + rx0];
        const float v01 = mag[size_t(ry0) * W1 + rx1];
        const float v10 = mag[size_t(ry1) * W1 + rx0];
        const float v11 = mag[size_t(ry1) * W1 + rx1];
        return (1.0f - ty) * ((1.0f - tx) * v00 + tx * v01) +
               ty * ((1.0f - tx) * v10 + tx * v11);
    };

    for (int y = 0; y < H1; ++y) {
        for (int x = 0; x < W1; ++x) {
            const size_t i = size_t(y) * W1 + x;
            const double d_a = double(aa[i]) - double(bb[i]);
            const double d_b = 2.0 * double(ab[i]);
            const double disc = std::hypot(d_a, d_b);
            coh[i] = float(disc / std::max(1e-15, double(aa[i]) + double(bb[i])));
            const double ph = 0.5 * std::atan2(d_b, d_a);
            phi[i] = float(ph);
            const float nx = float(1.2 * std::cos(ph));
            const float ny = float(1.2 * std::sin(ph));
            const float up = bilerp_r101(float(x) + nx, float(y) + ny);
            const float dn = bilerp_r101(float(x) - nx, float(y) - ny);
            loc[i] = std::max(up, dn);
        }
    }

    // Align 7x7 cell origins to global coordinates (9 + 7*k) so multi-tile & stripe halos agree
    int y_start = 9;
    if (global_y0 > 0) {
        const int gy_min = std::max(9, global_y0 + 9);
        const int rem = (gy_min - 9) % 7;
        const int gy_aligned = rem == 0 ? gy_min : (gy_min + (7 - rem));
        y_start = gy_aligned - global_y0;
    }
    int x_start = 9;
    if (global_x0 > 0) {
        const int gx_min = std::max(9, global_x0 + 9);
        const int rem = (gx_min - 9) % 7;
        const int gx_aligned = rem == 0 ? gx_min : (gx_min + (7 - rem));
        x_start = gx_aligned - global_x0;
    }

    for (int y = y_start; y < H1 - 9; y += 7) {
        if (full_H1 > 0 && (global_y0 + y) >= full_H1 - 9) break;
        const int je = std::min(7, H1 - y);
        for (int x = x_start; x < W1 - 9; x += 7) {
            if (full_W1 > 0 && (global_x0 + x) >= full_W1 - 9) break;
            const int ie = std::min(7, W1 - x);
            float best_z = -1.0f;
            int best_j = 0, best_i = 0;
            for (int jj = 0; jj < je; ++jj) {
                for (int ii = 0; ii < ie; ++ii) {
                    const size_t idx = size_t(y + jj) * W1 + (x + ii);
                    const float z = (mag[idx] >= loc[idx] * (1.0f - 1e-7f)) ? (mag[idx] * coh[idx]) : 0.0f;
                    if (z > best_z) {
                        best_z = z;
                        best_j = jj;
                        best_i = ii;
                    }
                }
            }
            const int iy = y + best_j;
            const int ix = x + best_i;
            const size_t cidx = size_t(iy) * W1 + ix;
            if (best_z > 1e-6f && coh[cidx] > 0.28f) {
                centres.push_back({iy, ix, std::cos(phi[cidx]), std::sin(phi[cidx]), coh[cidx]});
            }
        }
    }
    return centres;
}

struct Fit1D {
    bool valid = false;
    double width = 0.0;
    double centre = 0.0;
    double amplitude = 0.0;
    double low = 0.0;
    double explained = 0.0;
    double shape = 0.0;
    double err = 0.0;
};

inline Fit1D fit_1d_profile(const double prof[kStepBins], const double wt[kStepBins], bool is_line) noexcept {
    Fit1D res;
    double total = 0.0, left12 = 0.0, right12 = 0.0;
    for (int b = 0; b < kStepBins; ++b) total += wt[b];
    if (total <= 1e-8) return res;
    for (int b = 0; b < 12; ++b) {
        left12 += wt[b];
        right12 += wt[kStepBins - 12 + b];
    }
    if (std::min(left12, right12) < 0.02 * total) return res;

    const auto& D = dicts();
    double weight[kStepBinsPad]{};
    double w_prof[kStepBinsPad]{};
    const double inv_tot = 1.0 / total;
    double avg = 0.0;
    for (int b = 0; b < kStepBins; ++b) {
        weight[b] = wt[b] * inv_tot;
        avg += weight[b] * prof[b];
    }
    double den = 0.0;
    for (int b = 0; b < kStepBins; ++b) {
        const double dp = prof[b] - avg;
        w_prof[b] = weight[b] * dp;
        den += w_prof[b] * dp;
    }
    den = std::max(1e-13, den);

    const auto& dic = is_line ? D.ridge : D.dic;
    const auto& sq = is_line ? D.ridge2 : D.dic2;
    int best_ix = 0;
    double best_score = -1.0;
    double best_cov = 0.0, best_var = 1.0, best_df = 0.0;
    for (int ix = 0; ix < kStepAtoms; ++ix) {
        const double* __restrict d_row = dic[ix];
        const double* __restrict s_row = sq[ix];
        double df = 0.0, sqw = 0.0, cov = 0.0;
        for (int b = 0; b < kStepBinsPad; ++b) {
            df += d_row[b] * weight[b];
            sqw += s_row[b] * weight[b];
            cov += d_row[b] * w_prof[b];
        }
        const double var = std::max(1e-10, sqw - df * df);
        const double score = (cov * cov) / var;
        if (score > best_score) {
            best_score = score;
            best_ix = ix;
            best_cov = cov;
            best_var = var;
            best_df = df;
        }
    }

    const double delta = best_cov / best_var;
    const double err = std::max(0.0, den - best_score);
    double x_bar = 0.0;
    for (int b = 0; b < kStepBins; ++b) x_bar += weight[b] * D.axis49[b];
    double ramp = 0.0, vx = 0.0;
    for (int b = 0; b < kStepBins; ++b) {
        const double xc = D.axis49[b] - x_bar;
        ramp += w_prof[b] * xc;
        vx += weight[b] * xc * xc;
    }
    const double ramp_err = std::max(0.0, den - (ramp * ramp) / std::max(1e-10, vx));

    res.valid = true;
    res.width = D.scales273[best_ix];
    res.centre = D.centres273[best_ix];
    res.amplitude = delta;
    res.low = avg - delta * best_df;
    res.explained = best_score / den;
    res.shape = detail::clamp_v((ramp_err - err) / std::max(1e-12, ramp_err), 0.0, 1.0);
    res.err = err;
    return res;
}

inline double fit_quality(const Fit1D& ctx) noexcept {
    return detail::clamp_v(ctx.explained, 0.0, 1.0) * std::sqrt(ctx.shape);
}

inline bool compute_width_target(
    const Fit1D& anchor, const Fit1D& part1, const Fit1D& part2,
    double local_noise2, double anchor_mass_sum,
    double part1_mass_sum, double part2_mass_sum,
    double& out_target, double& out_strength
) noexcept {
    if (std::min(part1.amplitude * part2.amplitude, anchor.amplitude * part1.amplitude) <= 0.0) {
        return false;
    }
    const double width = std::sqrt(part1.width * part2.width);
    const double dc = (part1.centre - part2.centre) / 0.85;
    const double agreement = std::exp(-0.5 * dc * dc);
    const double agree_amp = (2.0 * std::fabs(part1.amplitude * part2.amplitude)) /
                             (part1.amplitude * part1.amplitude + part2.amplitude * part2.amplitude + 1e-12);
    const double denom_n = std::max(1e-9, local_noise2) * 40.0;
    const double fisher = std::max(0.0, anchor_mass_sum * anchor.amplitude * anchor.amplitude / denom_n);
    const double part_fisher = std::max(0.0, 0.5 * (
        part1_mass_sum * part1.amplitude * part1.amplitude +
        part2_mass_sum * part2.amplitude * part2.amplitude) / denom_n);
    const double lw = std::log(part1.width / part2.width);
    const double prior = 1.0 / (0.23 * 0.23 + lw * lw);
    const double anchor_fraction = fisher / (fisher + prior);
    out_target = std::exp(anchor_fraction * std::log(anchor.width) + (1.0 - anchor_fraction) * std::log(width));
    out_strength = agreement * agree_amp * std::sqrt(fit_quality(part1) * fit_quality(part2)) *
                   (0.5 + 0.5 * fit_quality(anchor)) *
                   (part_fisher / (part_fisher + 1.0));
    return true;
}

struct PatchFlow {
    int ys = 0, ye = 0, xs = 0, xe = 0;
    int ch = 0;
    std::vector<float> flux;
};

// Step 1: sharp_physical.sharpen(..., ridges=True)
inline void run_step1_sharp_physical(
    const float* __restrict base, int Ho, int Wo, int scale,
    const float* __restrict m0, const float* __restrict m1, const float* __restrict m2,
    const float* __restrict z0, const float* __restrict z1, const float* __restrict z2,
    const uint64_t* __restrict nz_bits_all, int qwords,
    int Hq, int Wq, const double noise2[3], const std::vector<Proposal>& centres,
    float* __restrict sharp_out, float* __restrict shape_conf_out,
    size_t& out_fits, size_t& out_ridges, int inner_threads = 1,
    double read_var = 0.0, double shot_gain = 0.0
) {
    const size_t no3 = size_t(Ho) * size_t(Wo) * 3u;
    std::vector<float> weight(no3, 0.0f);

    const int r_q = 12 * kQ;    // 48
    const int r_o = 12 * scale; // 12 or 24

    const size_t n_prop = centres.size();
    std::vector<std::array<PatchFlow, 3>> prop_flows(n_prop);
    std::vector<uint8_t> prop_mask(n_prop, 0u);
    std::vector<uint8_t> prop_ridge_cnt(n_prop, 0u);

    auto eval_prop_range = [&](size_t p0, size_t p1) {
        std::vector<float> do_patch, field_patch;
        for (size_t pi = p0; pi < p1; ++pi) {
            const auto& pr = centres[pi];
            // 1. Single-pass Q=4 patch histogramming scanning only non-empty sites via 64-bit bitset
            const int iy_q = pr.y * kQ;
            const int ix_q = pr.x * kQ;
            const int ysq = std::max(0, iy_q - r_q), yeq = std::min(Hq, iy_q + r_q + 1);
            const int xsq = std::max(0, ix_q - r_q), xeq = std::min(Wq, ix_q + r_q + 1);
            const int w_beg = xsq >> 6;
            const int w_end = (xeq - 1) >> 6;
            const uint64_t lo_mask = ~uint64_t(0) << (xsq & 63);
            const uint64_t hi_mask = (xeq & 63) ? ((uint64_t(1) << (xeq & 63)) - 1u) : ~uint64_t(0);

            double f_mass[3][3][kStepBins]{};
            double f_vals[3][3][kStepBins]{};
            const float inv_q = 1.0f / float(kQ);
            for (int py = ysq; py < yeq; ++py) {
                const float dy = float(py - iy_q) * inv_q;
                const uint64_t* __restrict rbits = nz_bits_all + size_t(py) * size_t(qwords);
                const size_t row_q3 = size_t(py) * size_t(Wq) * 3u;
                for (int wi = w_beg; wi <= w_end; ++wi) {
                    uint64_t word = rbits[wi];
                    if (wi == w_beg) word &= lo_mask;
                    if (wi == w_end) word &= hi_mask;
                    while (word != 0u) {
                        const int bit = __builtin_ctzll(word);
                        word &= (word - 1u);
                        const int px = (wi << 6) + bit;
                        const float dx = float(px - ix_q) * inv_q;
                        const float t = -dx * pr.ny + dy * pr.nx;
                        if (std::fabs(t) >= 10.5f) continue;
                        const float d = dx * pr.nx + dy * pr.ny;
                        const int loc = int(std::rint((d + 6.0f) * 4.0f));
                        if (unsigned(loc) >= unsigned(kStepBins)) continue;
                        const double wt = double( float(cos2_half_pi_d(double(float(kPi / 21.0) * t))) );
                        const size_t idx = row_q3 + size_t(px) * 3u;
                        for (int c = 0; c < 3; ++c) {
                            const float mk0 = m0[idx + c], mk1 = m1[idx + c], mk2 = m2[idx + c];
                            if (mk0 > 0.0f) { f_mass[0][c][loc] += wt * double(mk0); f_vals[0][c][loc] += wt * double(z0[idx + c]); }
                            if (mk1 > 0.0f) { f_mass[1][c][loc] += wt * double(mk1); f_vals[1][c][loc] += wt * double(z1[idx + c]); }
                            if (mk2 > 0.0f) { f_mass[2][c][loc] += wt * double(mk2); f_vals[2][c][loc] += wt * double(z2[idx + c]); }
                        }
                    }
                }
            }

            // 2. Output-grid patch geometry & base histogramming
            const int iy_o = pr.y * scale;
            const int ix_o = pr.x * scale;
            const int yso = std::max(0, iy_o - r_o), yeo = std::min(Ho, iy_o + r_o + 1);
            const int xso = std::max(0, ix_o - r_o), xeo = std::min(Wo, ix_o + r_o + 1);
            const int ph = yeo - yso, pw = xeo - xso;
            const size_t psz = size_t(ph) * size_t(pw);
            do_patch.resize(psz);
            field_patch.resize(psz);

            double b_mass[kStepBins]{};
            double b_vals[3][kStepBins]{};
            const float inv_s = 1.0f / float(scale);
            for (int ry = 0; ry < ph; ++ry) {
                const float dy = float((yso + ry) - iy_o) * inv_s;
                const float* __restrict brow = base + size_t(yso + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float dx = float((xso + rx) - ix_o) * inv_s;
                    const float d = dx * pr.nx + dy * pr.ny;
                    const float t = -dx * pr.ny + dy * pr.nx;
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    do_patch[p] = d;
                    const bool in_t = (std::fabs(t) < 10.5f);
                    const float ct2 = in_t ? float(cos2_half_pi_d(double(float(kPi / 21.0) * t))) : 0.0f;
                    if (in_t && std::fabs(d) < 6.0f) {
                        field_patch[p] = ct2 * float(cos2_half_pi_d(double(float(kPi / 12.0) * d)));
                    } else {
                        field_patch[p] = 0.0f;
                    }
                    const int loc = int(std::rint((d + 6.0f) * 4.0f));
                    if (in_t && unsigned(loc) < unsigned(kStepBins)) {
                        const double w = double(ct2);
                        b_mass[loc] += w;
                        const float* bp = brow + size_t(xso + rx) * 3u;
                        b_vals[0][loc] += w * double(bp[0]);
                        b_vals[1][loc] += w * double(bp[1]);
                        b_vals[2][loc] += w * double(bp[2]);
                    }
                }
            }

            // 3. Per-channel model fit, line/step selection, and two-reservoir transport
            uint8_t mask_c = 0u, ridges_c = 0u;
            for (int c = 0; c < 3; ++c) {
                double b_prof[kStepBins];
                for (int b = 0; b < kStepBins; ++b) b_prof[b] = b_vals[c][b] / std::max(b_mass[b], 1e-10);
                const Fit1D b_step = fit_1d_profile(b_prof, b_mass, false);
                if (!b_step.valid) continue;

                Fit1D f_step[3], f_line[3];
                double f_prof[3][kStepBins];
                bool ok_folds = true;
                for (int k = 0; k < 3; ++k) {
                    for (int b = 0; b < kStepBins; ++b) f_prof[k][b] = f_vals[k][c][b] / std::max(f_mass[k][c][b], 1e-10);
                    f_step[k] = fit_1d_profile(f_prof[k], f_mass[k][c], false);
                    if (!f_step[k].valid) { ok_folds = false; break; }
                }
                if (!ok_folds) continue;

                bool use_line = false;
                Fit1D b_line{};
                bool folds_prefer_line = true;
                for (int k = 0; k < 3; ++k) {
                    f_line[k] = fit_1d_profile(f_prof[k], f_mass[k][c], true);
                    if (!(f_line[k].explained - f_step[k].explained > (k == 2 ? 0.0 : 0.07))) {
                        folds_prefer_line = false;
                        break;
                    }
                }
                if (folds_prefer_line) {
                    b_line = fit_1d_profile(b_prof, b_mass, true);
                    use_line = (b_line.explained > b_step.explained);
                }

                const Fit1D& bv = use_line ? b_line : b_step;
                const Fit1D& u = use_line ? f_line[0] : f_step[0];
                const Fit1D& v = use_line ? f_line[1] : f_step[1];
                const Fit1D& a = use_line ? f_line[2] : f_step[2];

                if (std::fabs(bv.amplitude) < 1e-5 || bv.amplitude * a.amplitude <= 0.0) continue;

                double mass0_sum = 0.0, mass1_sum = 0.0, mass2_sum = 0.0, val_all_sum = 0.0;
                for (int b = 0; b < kStepBins; ++b) {
                    mass0_sum += f_mass[0][c][b];
                    mass1_sum += f_mass[1][c][b];
                    mass2_sum += f_mass[2][c][b];
                    val_all_sum += f_vals[0][c][b] + f_vals[1][c][b] + f_vals[2][c][b];
                }
                const double local_mean = std::max(0.0, val_all_sum / std::max(1e-10, mass0_sum + mass1_sum + mass2_sum));
                const double local_noise2 = std::max(noise2[c], read_var + shot_gain * local_mean);

                double target_w = 0.0, prob = 0.0;
                if (!compute_width_target(a, u, v, local_noise2, mass2_sum, mass0_sum, mass1_sum, target_w, prob)) continue;
                prob *= fit_quality(bv) * double(pr.coh);
                if (prob <= 0.01) continue;

                mask_c |= uint8_t(1u << c);
                if (use_line) ++ridges_c;

                PatchFlow& pf = prop_flows[pi][size_t(c)];
                pf.ys = yso; pf.ye = yeo; pf.xs = xso; pf.xe = xeo; pf.ch = c;
                pf.flux.assign(2u * psz, 0.0f);

                const double centre = bv.centre;
                const double bw = bv.width;
                const double ratio = use_line ? (bw / target_w) : 1.0;
                const double cap = use_line ? std::max(1.0, ratio) : 1.0;
                const double amp = bv.amplitude;
                const double inv_amp = 1.0 / amp;
                const double low = bv.low;
                const float prob_f = float(prob);

                for (int ry = 0; ry < ph; ++ry) {
                    const float* __restrict brow = base + size_t(yso + ry) * size_t(Wo) * 3u;
                    for (int rx = 0; rx < pw; ++rx) {
                        const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                        const float pw_f = field_patch[p] * prob_f;
                        pf.flux[psz + p] = pw_f;
                        if (pw_f <= 0.0f) continue;
                        const double d_val = double(do_patch[p]) - centre;
                        double fb = 0.0, ft = 0.0;
                        if (use_line) {
                            const double ub = d_val / bw;
                            const double ut = d_val / target_w;
                            fb = std::exp(-0.5 * ub * ub);
                            ft = ratio * std::exp(-0.5 * ut * ut);
                        } else {
                            fb = norm_cdf(d_val / bw);
                            ft = norm_cdf(d_val / target_w);
                        }
                        const double val = double(brow[(xso + rx) * 3 + c]);
                        const double inside = detail::clamp_v((val - low) * inv_amp, 0.0, cap);
                        const double df = ft - fb;
                        const double dz = ((df >= 0.0)
                            ? ((cap - inside) * df / std::max(1e-8, cap - fb))
                            : (inside * df / std::max(1e-8, fb))) * amp;
                        pf.flux[p] = float(double(pw_f) * dz);
                    }
                }
            }
            // A reflectance edge between two proportional RGB plateaus changes
            // brightness along one material direction. Different channel PSFs
            // already present in the base are not new coloured sharpening signal.
            if (mask_c && ridges_c == 0) {
                double chroma[2][3]{}, axis[3]{}, material[3]{}, var_chi=0;
                bool supported=true;
                for (int k=0;k<2;++k) {
                    for (int side=0;side<2;++side) {
                        double level[3]{}, mass[3]{};
                        for (int j=0;j<12;++j) {
                            const int b=side ? kStepBins-1-j : j;
                            for (int c=0;c<3;++c) {
                                level[c]+=f_vals[k][c][b];
                                mass[c]+=f_mass[k][c][b];
                            }
                        }
                        for (int c=0;c<3;++c) {
                            if (mass[c]<=0.0) supported=false;
                            level[c]/=std::max(1e-12,mass[c]);
                        }
                        const double total=level[0]+level[1]+level[2];
                        if (total<=1e-8) { supported=false; continue; }
                        for (int c=0;c<3;++c) {
                            const double s=side ? 1.0 : -1.0;
                            axis[c]+=s*level[c]*0.5;
                            material[c]+=level[c];
                            chroma[k][c]+=s*level[c]/total;
                            var_chi+=std::max(noise2[c],read_var+shot_gain*std::max(0.0,level[c]))/
                                     (std::max(1.0,mass[c])*total*total);
                        }
                    }
                }
                const double norm=axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2];
                if (supported && norm>1e-12) {
                    double cross=0, err=0;
                    for (int c=0;c<3;++c) {
                        cross+=chroma[0][c]*chroma[1][c];
                        const double d=chroma[0][c]-chroma[1][c]; err+=d*d*.25;
                    }
                    const double signal=std::max(0.0,cross-err);
                    const double mm=material[0]*material[0]+material[1]*material[1]+material[2]*material[2];
                    const double am=axis[0]*material[0]+axis[1]*material[1]+axis[2]*material[2];
                    const double colour_fraction=detail::clamp_v(1.0-am*am/std::max(1e-24,mm*norm),0.0,1.0);
                    const double colour=colour_fraction*signal/(signal+err+.25*var_chi+1e-18);
                    auto& pf=prop_flows[pi];
                    if (mask_c!=7u) {
                        for (int c=0;c<3;++c) if (mask_c&(1u<<c))
                            for (size_t p=0;p<psz;++p) pf[c].flux[p]*=float(colour);
                    } else {
                        float* wt[3]={pf[0].flux.data()+psz,pf[1].flux.data()+psz,pf[2].flux.data()+psz};
                        for (size_t p=0;p<psz;++p) {
                            double dot=0;
                            for (int c=0;c<3;++c) if(wt[c][p]>0) dot+=axis[c]*pf[c].flux[p]/wt[c][p];
                            const float joint=std::min({wt[0][p],wt[1][p],wt[2][p]});
                            for (int c=0;c<3;++c) {
                                pf[c].flux[p]=float(colour*pf[c].flux[p]+(1.0-colour)*joint*axis[c]*(dot/norm));
                                wt[c][p]=float(colour*wt[c][p]+(1.0-colour)*joint);
                            }
                        }
                    }
                }
            }
            prop_mask[pi] = mask_c;
            prop_ridge_cnt[pi] = ridges_c;
        }
    };

    const int eff_it = std::min<int>(std::max(1, inner_threads), int(std::max<size_t>(1u, n_prop / 16u)));
    if (eff_it <= 1) {
        eval_prop_range(0, n_prop);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(size_t(eff_it - 1));
        for (int t = 1; t < eff_it; ++t) {
            pool.emplace_back(eval_prop_range, (n_prop * size_t(t)) / size_t(eff_it), (n_prop * size_t(t + 1)) / size_t(eff_it));
        }
        eval_prop_range(0, n_prop / size_t(eff_it));
        for (auto& th : pool) th.join();
    }

    // Deterministic sequential accumulation of weight & balanced zero-sum flows
    for (size_t pi = 0; pi < n_prop; ++pi) {
        const uint8_t mc = prop_mask[pi];
        if (!mc) continue;
        out_ridges += prop_ridge_cnt[pi];
        for (int c = 0; c < 3; ++c) {
            if ((mc & (1u << c)) == 0u) continue;
            ++out_fits;
            const auto& pf = prop_flows[pi][size_t(c)];
            const int ph = pf.ye - pf.ys, pw = pf.xe - pf.xs;
            const size_t psz = size_t(ph) * size_t(pw);
            const float* __restrict pw_arr = pf.flux.data() + psz;
            for (int ry = 0; ry < ph; ++ry) {
                float* __restrict wrow = weight.data() + size_t(pf.ys + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float pw_f = pw_arr[size_t(ry) * size_t(pw) + size_t(rx)];
                    if (pw_f > 0.0f) wrow[(pf.xs + rx) * 3 + c] += pw_f;
                }
            }
        }
    }

    for (size_t i = 0; i < no3; ++i) {
        shape_conf_out[i] = std::min(1.0f, weight[i]);
        weight[i] = std::max(1.0f, weight[i]);
        sharp_out[i] = base[i];
    }

    for (size_t pi = 0; pi < n_prop; ++pi) {
        const uint8_t mc = prop_mask[pi];
        if (!mc) continue;
        for (int c = 0; c < 3; ++c) {
            if ((mc & (1u << c)) == 0u) continue;
            auto& pf = prop_flows[pi][size_t(c)];
            const int ph = pf.ye - pf.ys, pw = pf.xe - pf.xs;
            double up = 0.0, down = 0.0;
            for (int ry = 0; ry < ph; ++ry) {
                const float* __restrict wrow = weight.data() + size_t(pf.ys + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    const float f = pf.flux[p] / wrow[(pf.xs + rx) * 3 + c];
                    pf.flux[p] = f;
                    if (f > 0.0f) up += double(f);
                    else if (f < 0.0f) down += double(-f);
                }
            }
            const double amount = std::min(up, down);
            const float s_pos = float(amount / std::max(1e-15, up));
            const float s_neg = float(amount / std::max(1e-15, down));
            for (int ry = 0; ry < ph; ++ry) {
                float* __restrict srow = sharp_out + size_t(pf.ys + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float f = pf.flux[size_t(ry) * size_t(pw) + size_t(rx)];
                    srow[(pf.xs + rx) * 3 + c] += (f >= 0.0f) ? (f * s_pos) : (f * s_neg);
                }
            }
        }
    }
}

struct Step2Scratch {
    std::vector<float> dview0, dview1, dir0, dir1;
    std::vector<float> up_h_buf, res_q_buf;
    std::vector<float> prod, diff2, prod2, sign_s, noise_s, prod2_s;
    std::vector<float> node, inc, node_avg, ninc_avg;
};

// Step 2: joint_sharp 2-iteration reproducible CFA-residual AC backprojection
inline void run_step2_joint_residual(
    float* __restrict sharp, const float* __restrict shape_conf, int Ho, int Wo, int scale,
    const float* __restrict m0, const float* __restrict m1, const float* __restrict m3,
    const float* __restrict z0, const float* __restrict z1, const float* __restrict z3,
    const uint8_t* __restrict nz_q,
    int Hq, int Wq, double sigma,
    Step2Scratch& s2, LatticeScratch& lsc, std::vector<float>& scratch_a, std::vector<float>& scratch_b
) {
    const size_t no = size_t(Ho) * size_t(Wo);
    const size_t no3 = no * 3u;
    s2.dview0.resize(no3); s2.dview1.resize(no3);
    s2.dir0.resize(no3);   s2.dir1.resize(no3);
    s2.prod.resize(no3);   s2.diff2.resize(no3);   s2.prod2.resize(no3);
    s2.sign_s.resize(no3); s2.noise_s.resize(no3); s2.prod2_s.resize(no3);
    s2.node.resize(no3);   s2.inc.resize(no3);
    s2.node_avg.resize(no3); s2.ninc_avg.resize(no3);

    const double s_rep = 3.2 * double(scale);
    const double s_ac = 2.6 * double(scale);
    const double indep_side = 3.2 / std::max(0.75, 1.6 * sigma);
    const double inv_indep_area = 1.0 / (indep_side * indep_side);

    lattice_hwc3(m0, z0, Hq, Wq, sigma, scale, true, s2.dview0.data(), lsc);
    lattice_hwc3(m1, z1, Hq, Wq, sigma, scale, true, s2.dview1.data(), lsc);

    for (int iter = 0; iter < 2; ++iter) {
        scatter_hwc3(s2.dview0.data(), Ho, Wo, m0, z0, nz_q, 1u, Hq, Wq, sigma, scale, s2.dir0.data(), s2.up_h_buf, s2.res_q_buf, lsc);
        scatter_hwc3(s2.dview1.data(), Ho, Wo, m1, z1, nz_q, 2u, Hq, Wq, sigma, scale, s2.dir1.data(), s2.up_h_buf, s2.res_q_buf, lsc);

        for (size_t i = 0; i < no3; ++i) {
            const float d1 = s2.dir0[i], d2 = s2.dir1[i];
            const float p = d1 * d2;
            const float df = d1 - d2;
            s2.prod[i] = p;
            s2.diff2[i] = df * df;
            s2.prod2[i] = p * p;
        }

        gaussian_filter_hwc3_reflect(s2.prod.data(), s2.sign_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.diff2.data(), s2.noise_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.prod2.data(), s2.prod2_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);

        for (size_t i = 0; i < no3; ++i) {
            const double sg = double(s2.sign_s[i]);
            const double nz = 0.25 * double(s2.noise_s[i]);
            const double err = std::sqrt(std::max(1e-24, double(s2.prod2_s[i]) - sg * sg) * inv_indep_area);
            const double sig = std::max(0.0, sg - err);
            const float rep = float(sig / (sig + nz + 1e-12));
            s2.node[i] = std::sqrt(rep) * std::sqrt(std::max(0.0f, 1.0f - shape_conf[i]));
        }

        scatter_hwc3(sharp, Ho, Wo, m3, z3, nz_q, 7u, Hq, Wq, sigma, scale, s2.inc.data(), s2.up_h_buf, s2.res_q_buf, lsc);
        for (size_t i = 0; i < no3; ++i) s2.prod[i] = s2.node[i] * s2.inc[i];

        gaussian_filter_hwc3_reflect(s2.node.data(), s2.node_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.prod.data(), s2.ninc_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);

        for (size_t i = 0; i < no3; ++i) {
            sharp[i] += s2.node[i] * (s2.inc[i] * s2.node_avg[i] - s2.ninc_avg[i]);
        }

        if (iter == 0) {
            gaussian_filter_hwc3_reflect(s2.dir0.data(), s2.node_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
            gaussian_filter_hwc3_reflect(s2.dir1.data(), s2.ninc_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
            for (size_t i = 0; i < no3; ++i) {
                s2.dview0[i] += s2.dir0[i] - s2.node_avg[i];
                s2.dview1[i] += s2.dir1[i] - s2.ninc_avg[i];
            }
        }
    }
}

struct PathFit {
    bool valid = false;
    double lo[3]{};
    double amp[3]{};
    double norm = 0.0;
    int index = 0;
    double centre = 0.0;
    double sigma = 0.0;
    double explained = 0.0;
    double shape = 0.0;
};

inline PathFit fit_colour_path_1d(
    const double z[kColBins][3], const double w[kColBins][3], const double nvar[3]
) noexcept {
    PathFit res;
    double mass[3]{}, left16[3]{}, right16[3]{};
    double ws[3][kColBinsPad]{};
    double zs[3][kColBinsPad]{};
    for (int b = 0; b < kColBins; ++b) {
        for (int c = 0; c < 3; ++c) {
            mass[c] += w[b][c];
            ws[c][b] = w[b][c];
            zs[c][b] = z[b][c];
        }
    }
    for (int b = 0; b < 16; ++b) {
        for (int c = 0; c < 3; ++c) {
            left16[c] += w[b][c];
            right16[c] += w[kColBins - 16 + b][c];
        }
    }
    if (std::min({mass[0], mass[1], mass[2]}) < 8.0 ||
        std::min({left16[0], left16[1], left16[2]}) < 2.0 ||
        std::min({right16[0], right16[1], right16[2]}) < 2.0) {
        return res;
    }

    const auto& D = dicts();
    double means[3]{}, weights[3]{}, inv_mass[3]{}, inv_nvar[3]{};
    for (int c = 0; c < 3; ++c) {
        inv_mass[c] = 1.0 / mass[c];
        inv_nvar[c] = 1.0 / std::max(1e-9, nvar[c]);
        double zsum = 0.0;
        for (int b = 0; b < kColBins; ++b) zsum += zs[c][b];
        means[c] = zsum * inv_mass[c];
        weights[c] = mass[c] * inv_nvar[c];
    }

    int best_idx = 0;
    double best_score = -1.0;
    double best_cov[3]{}, best_vf[3]{1.0, 1.0, 1.0}, best_ef[3]{};
    const double* __restrict w0 = ws[0], * __restrict w1 = ws[1], * __restrict w2 = ws[2];
    const double* __restrict z0 = zs[0], * __restrict z1 = zs[1], * __restrict z2 = zs[2];
    for (int ix = 0; ix < kColAtoms; ++ix) {
        const double* __restrict sh = D.shapes[ix];
        const double* __restrict sq = D.shapes2[ix];
        double sw0 = 0.0, sw1 = 0.0, sw2 = 0.0;
        double qw0 = 0.0, qw1 = 0.0, qw2 = 0.0;
        double sz0 = 0.0, sz1 = 0.0, sz2 = 0.0;
        for (int b = 0; b < kColBinsPad; ++b) {
            const double s = sh[b], q = sq[b];
            sw0 += s * w0[b]; sw1 += s * w1[b]; sw2 += s * w2[b];
            qw0 += q * w0[b]; qw1 += q * w1[b]; qw2 += q * w2[b];
            sz0 += s * z0[b]; sz1 += s * z1[b]; sz2 += s * z2[b];
        }
        const double ef[3] = {sw0 * inv_mass[0], sw1 * inv_mass[1], sw2 * inv_mass[2]};
        const double vf[3] = {
            std::max(1e-10, qw0 * inv_mass[0] - ef[0] * ef[0]),
            std::max(1e-10, qw1 * inv_mass[1] - ef[1] * ef[1]),
            std::max(1e-10, qw2 * inv_mass[2] - ef[2] * ef[2])
        };
        const double cov[3] = {
            sz0 * inv_mass[0] - ef[0] * means[0],
            sz1 * inv_mass[1] - ef[1] * means[1],
            sz2 * inv_mass[2] - ef[2] * means[2]
        };
        const double score = (cov[0] * cov[0] / vf[0]) * weights[0] +
                             (cov[1] * cov[1] / vf[1]) * weights[1] +
                             (cov[2] * cov[2] / vf[2]) * weights[2];
        if (score > best_score) {
            best_score = score;
            best_idx = ix;
            for (int c = 0; c < 3; ++c) {
                best_cov[c] = cov[c];
                best_vf[c] = vf[c];
                best_ef[c] = ef[c];
            }
        }
    }

    double amp[3]{}, lo[3]{};
    for (int c = 0; c < 3; ++c) {
        amp[c] = best_cov[c] / best_vf[c];
        lo[c] = means[c] - amp[c] * best_ef[c];
    }
    const double size = std::sqrt(amp[0] * amp[0] + amp[1] * amp[1] + amp[2] * amp[2]);
    if (size < 1e-5) return res;

    double m_bin[kColBins][3]{};
    double energy[3]{}, err[3]{};
    const double* __restrict sh_best = D.shapes[best_idx];
    for (int b = 0; b < kColBins; ++b) {
        for (int c = 0; c < 3; ++c) {
            const double mv = z[b][c] / std::max(1e-10, w[b][c]);
            m_bin[b][c] = mv;
            const double dm = mv - means[c];
            const double rs = mv - lo[c] - sh_best[b] * amp[c];
            energy[c] += w[b][c] * dm * dm;
            err[c] += w[b][c] * rs * rs;
        }
    }
    const double sum_err_w = err[0] * inv_nvar[0] + err[1] * inv_nvar[1] + err[2] * inv_nvar[2];
    const double sum_eng_w = energy[0] * inv_nvar[0] + energy[1] * inv_nvar[1] + energy[2] * inv_nvar[2];
    const double explained = detail::clamp_v(1.0 - sum_err_w / std::max(1e-8, sum_eng_w), 0.0, 1.0);

    double ex[3]{}, vx[3]{}, slope[3]{};
    for (int b = 0; b < kColBins; ++b) {
        const double g = D.grid65[b];
        for (int c = 0; c < 3; ++c) ex[c] += w[b][c] * g;
    }
    for (int c = 0; c < 3; ++c) ex[c] *= inv_mass[c];
    for (int b = 0; b < kColBins; ++b) {
        const double g = D.grid65[b];
        for (int c = 0; c < 3; ++c) {
            const double dx = g - ex[c];
            vx[c] += w[b][c] * dx * dx;
            slope[c] += z[b][c] * dx;
        }
    }
    for (int c = 0; c < 3; ++c) slope[c] /= std::max(1e-8, vx[c]);

    double sse = 0.0;
    for (int b = 0; b < kColBins; ++b) {
        const double g = D.grid65[b];
        for (int c = 0; c < 3; ++c) {
            const double lin = m_bin[b][c] - (means[c] + slope[c] * (g - ex[c]));
            sse += (w[b][c] * lin * lin) * inv_nvar[c];
        }
    }
    const double shape = detail::clamp_v(1.0 - sum_err_w / std::max(1e-10, sse), 0.0, 1.0);

    res.valid = true;
    for (int c = 0; c < 3; ++c) {
        res.lo[c] = lo[c];
        res.amp[c] = amp[c];
    }
    res.norm = size;
    res.index = best_idx;
    res.centre = D.mu187[best_idx];
    res.sigma = D.sigma187[best_idx];
    res.explained = explained;
    res.shape = shape;
    return res;
}

inline void gauss1d_65(const double* src, double* dst, double sigma, bool reflect_mode) noexcept {
    const int rad = int(4.0 * sigma + 0.5);
    double kw[64];
    const int eff_r = std::min(rad, 31);
    double ksum = 0.0;
    for (int k = -eff_r; k <= eff_r; ++k) {
        const double w = std::exp(-0.5 * (double(k) / sigma) * (double(k) / sigma));
        kw[k + eff_r] = w;
        ksum += w;
    }
    const double inv = 1.0 / ksum;
    for (int k = 0; k <= 2 * eff_r; ++k) kw[k] *= inv;

    for (int i = 0; i < kColBins; ++i) {
        double acc = 0.0;
        for (int k = -eff_r; k <= eff_r; ++k) {
            const int j = reflect_mode ? idx_reflect_scipy(i + k, kColBins)
                                       : detail::clamp_v(i + k, 0, kColBins - 1);
            acc += kw[k + eff_r] * src[j];
        }
        dst[i] = acc;
    }
}

inline void smoothed_orth_residual_65(
    const double z[kColBins][3], const double w[kColBins][3],
    const double model[kColBins][3], double bw, const double axis[3],
    double out[kColBins][3]
) noexcept {
    double raw_res[3][kColBins]{};
    double w_col[3][kColBins]{};
    double sm_val[3][kColBins]{};
    double sm_mass[3][kColBins]{};
    for (int b = 0; b < kColBins; ++b) {
        for (int c = 0; c < 3; ++c) {
            raw_res[c][b] = z[b][c] - w[b][c] * model[b][c];
            w_col[c][b] = w[b][c];
        }
    }
    for (int c = 0; c < 3; ++c) {
        gauss1d_65(raw_res[c], sm_val[c], bw, false);  // mode="nearest"
        gauss1d_65(w_col[c], sm_mass[c], bw, false);   // mode="nearest"
    }
    for (int b = 0; b < kColBins; ++b) {
        const double r0 = sm_val[0][b] / std::max(1e-8, sm_mass[0][b]);
        const double r1 = sm_val[1][b] / std::max(1e-8, sm_mass[1][b]);
        const double r2 = sm_val[2][b] / std::max(1e-8, sm_mass[2][b]);
        const double proj = r0 * axis[0] + r1 * axis[1] + r2 * axis[2];
        out[b][0] = r0 - proj * axis[0];
        out[b][1] = r1 - proj * axis[1];
        out[b][2] = r2 - proj * axis[2];
    }
}

// Step 3: colour_path.correct(data, sharp, scale, mode="measured")
inline void run_step3_colour_path(
    float* __restrict sharp_io, int Ho, int Wo, int scale,
    const float* __restrict m0, const float* __restrict m1,
    const float* __restrict z0, const float* __restrict z1,
    const uint64_t* __restrict nz_bits_don, int qwords,
    int Hq, int Wq, const double noise_in[3], const std::vector<Proposal>& choices,
    std::vector<float>& scratch_a, std::vector<float>& scratch_b,
    size_t& out_accepted, int inner_threads = 1,
    double read_var = 0.0, double shot_gain = 0.0
) {
    const auto& D = dicts();
    const size_t no = size_t(Ho) * size_t(Wo);
    const size_t no3 = no * 3u;
    std::vector<float> out_acc(no3, 0.0f);
    std::vector<float> weight(no, 0.0f);

    const double noise[3] = {
        std::max(1e-8, noise_in[0]),
        std::max(1e-8, noise_in[1]),
        std::max(1e-8, noise_in[2])
    };
    const int r_q = 12 * kQ;
    const int r_o = 12 * scale;

    struct ColPatch {
        bool valid = false;
        int yso = 0, yeo = 0, xso = 0, xeo = 0;
        std::vector<float> wq;
        std::vector<float> adj3;
    };

    const size_t n_ch = choices.size();
    std::vector<ColPatch> col_patches(n_ch);

    auto eval_col_range = [&](size_t c0, size_t c1) {
        std::vector<float> do_patch, to_patch;
        for (size_t ci = c0; ci < c1; ++ci) {
            const auto& pr = choices[ci];
            const int iy_q = pr.y * kQ;
            const int ix_q = pr.x * kQ;
            const int ysq = std::max(0, iy_q - r_q), yeq = std::min(Hq, iy_q + r_q + 1);
            const int xsq = std::max(0, ix_q - r_q), xeq = std::min(Wq, ix_q + r_q + 1);
            const int w_beg = xsq >> 6;
            const int w_end = (xeq - 1) >> 6;
            const uint64_t lo_mask = ~uint64_t(0) << (xsq & 63);
            const uint64_t hi_mask = (xeq & 63) ? ((uint64_t(1) << (xeq & 63)) - 1u) : ~uint64_t(0);

            double zo0[kColBins][3]{}, wo0[kColBins][3]{};
            double zo1[kColBins][3]{}, wo1[kColBins][3]{};
            const float inv_q = 1.0f / float(kQ);

            for (int py = ysq; py < yeq; ++py) {
                const float dy = float(py - iy_q) * inv_q;
                const uint64_t* __restrict rbits = nz_bits_don + size_t(py) * size_t(qwords);
                const size_t row_q3 = size_t(py) * size_t(Wq) * 3u;
                for (int wi = w_beg; wi <= w_end; ++wi) {
                    uint64_t word = rbits[wi];
                    if (wi == w_beg) word &= lo_mask;
                    if (wi == w_end) word &= hi_mask;
                    while (word != 0u) {
                        const int bit = __builtin_ctzll(word);
                        word &= (word - 1u);
                        const int px = (wi << 6) + bit;
                        const float dx = float(px - ix_q) * inv_q;
                        const float t = -dx * pr.ny + dy * pr.nx;
                        if (std::fabs(t) >= 11.5f) continue;
                        const float d = dx * pr.nx + dy * pr.ny;
                        const int j = int(std::rint((d + 8.0f) * 4.0f));
                        if (unsigned(j) >= unsigned(kColBins)) continue;
                        const double wt = cos2_half_pi_d(double(t) * (kPi / 23.0));
                        const size_t idx = row_q3 + size_t(px) * 3u;
                        for (int c = 0; c < 3; ++c) {
                            const float mk0 = m0[idx + c], mk1 = m1[idx + c];
                            if (mk0 > 0.0f) { wo0[j][c] += wt * double(mk0); zo0[j][c] += wt * double(z0[idx + c]); }
                            if (mk1 > 0.0f) { wo1[j][c] += wt * double(mk1); zo1[j][c] += wt * double(z1[idx + c]); }
                        }
                    }
                }
            }

            double loc_noise[3] = {noise[0], noise[1], noise[2]};
            for (int c = 0; c < 3; ++c) {
                double m_sum_c = 0.0, z_sum_c = 0.0;
                for (int b = 0; b < kColBins; ++b) {
                    m_sum_c += wo0[b][c] + wo1[b][c];
                    z_sum_c += zo0[b][c] + zo1[b][c];
                }
                const double loc_mean_c = std::max(0.0, z_sum_c / std::max(1e-10, m_sum_c));
                loc_noise[c] = std::max(noise[c], read_var + shot_gain * loc_mean_c);
            }
            const double loc_mean_noise = (loc_noise[0] + loc_noise[1] + loc_noise[2]) / 3.0;

            const PathFit fa = fit_colour_path_1d(zo0, wo0, loc_noise);
            if (!fa.valid) continue;
            const PathFit fb = fit_colour_path_1d(zo1, wo1, loc_noise);
            if (!fb.valid) continue;

            const double dot = (fa.amp[0] * fb.amp[0] + fa.amp[1] * fb.amp[1] + fa.amp[2] * fb.amp[2]) /
                               (fa.norm * fb.norm);
            if (dot <= 0.55 || std::min(fa.explained, fb.explained) < 0.52) continue;

            double z_tot[kColBins][3]{}, w_tot[kColBins][3]{};
            for (int b = 0; b < kColBins; ++b) {
                for (int c = 0; c < 3; ++c) {
                    z_tot[b][c] = zo0[b][c] + zo1[b][c];
                    w_tot[b][c] = wo0[b][c] + wo1[b][c];
                }
            }
            const PathFit fit = fit_colour_path_1d(z_tot, w_tot, loc_noise);
            if (!fit.valid) continue;

            const double axis[3] = {fit.amp[0] / fit.norm, fit.amp[1] / fit.norm, fit.amp[2] / fit.norm};
            const double dc = (fa.centre - fb.centre) / 0.80;
            double q = detail::clamp_v((dot - 0.55) / 0.45, 0.0, 1.0) *
                       std::min(fa.explained, fb.explained) *
                       std::sqrt(std::min(fa.shape, fb.shape)) *
                       double(pr.coh) *
                       std::exp(-0.5 * dc * dc);
            double info = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double inv_n = 1.0 / std::max(loc_noise[c], 1e-9);
                info += (fa.amp[c] * fa.amp[c] + fb.amp[c] * fb.amp[c]) * inv_n;
            }
            q *= info / (info + 24.0);
            if (q < 0.04) continue;

            const int iy_o = pr.y * scale;
            const int ix_o = pr.x * scale;
            const int yso = std::max(0, iy_o - r_o), yeo = std::min(Ho, iy_o + r_o + 1);
            const int xso = std::max(0, ix_o - r_o), xeo = std::min(Wo, ix_o + r_o + 1);
            const int ph = yeo - yso, pw = xeo - xso;
            const size_t psz = size_t(ph) * size_t(pw);
            do_patch.resize(psz);
            to_patch.resize(psz);

            double vb[kColBins][3]{}, wb[kColBins][3]{};
            const float inv_s = 1.0f / float(scale);
            for (int ry = 0; ry < ph; ++ry) {
                const float dy = float((yso + ry) - iy_o) * inv_s;
                const float* __restrict srow = sharp_io + size_t(yso + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float dx = float((xso + rx) - ix_o) * inv_s;
                    const float d = dx * pr.nx + dy * pr.ny;
                    const float t = -dx * pr.ny + dy * pr.nx;
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    do_patch[p] = d;
                    to_patch[p] = t;
                    if (std::fabs(t) < 11.5f) {
                        const int j = int(std::rint((d + 8.0f) * 4.0f));
                        if (unsigned(j) < unsigned(kColBins)) {
                            const double wt = cos2_half_pi_d(double(t) * (kPi / 23.0));
                            const float* sp = srow + size_t(xso + rx) * 3u;
                            wb[j][0] += wt; wb[j][1] += wt; wb[j][2] += wt;
                            vb[j][0] += wt * double(sp[0]);
                            vb[j][1] += wt * double(sp[1]);
                            vb[j][2] += wt * double(sp[2]);
                        }
                    }
                }
            }

            double model[kColBins][3]{};
            const double* __restrict sh_fit = D.shapes[fit.index];
            for (int b = 0; b < kColBins; ++b) {
                for (int c = 0; c < 3; ++c) model[b][c] = fit.lo[c] + sh_fit[b] * fit.amp[c];
            }

            double ra[kColBins][3]{}, rb[kColBins][3]{}, got[kColBins][3]{};
            smoothed_orth_residual_65(zo0, wo0, model, 2.1, axis, ra);
            smoothed_orth_residual_65(zo1, wo1, model, 2.1, axis, rb);
            smoothed_orth_residual_65(vb, wb, model, 1.6, axis, got);

            double raw_pow[kColBins]{}, raw_var[kColBins]{}, power[kColBins]{}, variance[kColBins]{};
            std::array<double, kColBins> wsum_sorted{};
            for (int b = 0; b < kColBins; ++b) {
                raw_pow[b] = ra[b][0] * rb[b][0] + ra[b][1] * rb[b][1] + ra[b][2] * rb[b][2];
                const double d0 = ra[b][0] - rb[b][0];
                const double d1 = ra[b][1] - rb[b][1];
                const double d2 = ra[b][2] - rb[b][2];
                raw_var[b] = 0.25 * (d0 * d0 + d1 * d1 + d2 * d2);
                wsum_sorted[size_t(b)] = w_tot[b][0] + w_tot[b][1] + w_tot[b][2];
            }
            gauss1d_65(raw_pow, power, 2.4, true);    // mode="reflect"
            gauss1d_65(raw_var, variance, 2.4, true); // mode="reflect"
            std::nth_element(wsum_sorted.begin(), wsum_sorted.begin() + (kColBins / 2), wsum_sorted.end());
            const double med_wsum = wsum_sorted[kColBins / 2];
            const double floor_v = loc_mean_noise / std::max(4.0, med_wsum * 3.0);

            double target[kColBins][3]{};
            for (int b = 0; b < kColBins; ++b) {
                const double sig = std::max(0.0, power[b] - floor_v);
                const double rel = sig / (sig + variance[b] + floor_v);
                for (int c = 0; c < 3; ++c) target[b][c] = 0.5 * (ra[b][c] + rb[b][c]) * rel;
            }

            // Whole-edge matched-integral protection for genuine 3rd-ink & physical optical CA
            double p_g2 = 0.0, score_a = 0.0, score_b = 0.0, g2_var_sum = 0.0;
            for (int b = 0; b < kColBins; ++b) {
                if (std::fabs(D.grid65[b] - fit.centre) >= 4.5) continue;
                for (int c = 0; c < 3; ++c) {
                    const double g = got[b][c];
                    p_g2 += g * g;
                    score_a += g * ra[b][c];
                    score_b += g * rb[b][c];
                    const double var_bc = std::max(loc_noise[c], 1e-9) * 2.0 / std::max(1.0, w_tot[b][c]);
                    g2_var_sum += g * g * var_bc;
                }
            }
            const double diff_ab = score_a - score_b;
            const double se = std::sqrt(6.0 * g2_var_sum + diff_ab * diff_ab);
            const double snr = std::max(0.0, std::min(score_a, score_b)) / std::max(1e-10, se);
            const double ratio_snr = 2.0 / std::max(2.0, snr);
            const double prob_prot = detail::clamp_v(1.0 - ratio_snr * ratio_snr, 0.0, 1.0);
            const double relative = std::min(score_a, score_b) / std::max(1e-12, p_g2);
            const double protect = prob_prot * detail::clamp_v((relative - 0.18) / 0.45, 0.0, 1.0);

            double required[kColBins][3]{};
            for (int b = 0; b < kColBins; ++b) {
                for (int c = 0; c < 3; ++c) {
                    const double tgt = target[b][c] + protect * (got[b][c] - target[b][c]);
                    required[b][c] = tgt - got[b][c];
                }
            }

            ColPatch& cp = col_patches[ci];
            cp.valid = true;
            cp.yso = yso; cp.yeo = yeo; cp.xso = xso; cp.xeo = xeo;
            cp.wq.assign(psz, 0.0f);
            cp.adj3.assign(psz * 3u, 0.0f);

            const double rad = 3.0 * std::max(0.6, fit.sigma);
            const double inv_rad = 1.0 / rad;
            for (int ry = 0; ry < ph; ++ry) {
                for (int rx = 0; rx < pw; ++rx) {
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    const float d = do_patch[p];
                    const float t = to_patch[p];
                    if (std::fabs(d) >= 7.5f || std::fabs(t) >= 11.5f) continue;
                    const double field = cos2_half_pi_d(double(d) * (kPi / 15.0)) *
                                         cos2_half_pi_d(double(t) * (kPi / 23.0));
                    const double dr = double(d) * inv_rad;
                    const double dr2 = dr * dr;
                    const double shape = std::exp(-0.5 * dr2 * dr2);
                    const float wq = float(field * shape * q);
                    if (wq <= 0.0f) continue;

                    const double u = detail::clamp_v((double(d) + 8.0) * 4.0, 0.0, double(kColBins - 1));
                    const int i0 = std::min(int(u), kColBins - 2);
                    const double frac = u - double(i0);
                    cp.wq[p] = wq;
                    for (int c = 0; c < 3; ++c) {
                        const double adj = (1.0 - frac) * required[i0][c] + frac * required[i0 + 1][c];
                        cp.adj3[p * 3u + size_t(c)] = wq * float(adj);
                    }
                }
            }
        }
    };

    const int eff_it = std::min<int>(std::max(1, inner_threads), int(std::max<size_t>(1u, n_ch / 16u)));
    if (eff_it <= 1) {
        eval_col_range(0, n_ch);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(size_t(eff_it - 1));
        for (int t = 1; t < eff_it; ++t) {
            pool.emplace_back(eval_col_range, (n_ch * size_t(t)) / size_t(eff_it), (n_ch * size_t(t + 1)) / size_t(eff_it));
        }
        eval_col_range(0, n_ch / size_t(eff_it));
        for (auto& th : pool) th.join();
    }

    for (size_t ci = 0; ci < n_ch; ++ci) {
        const auto& cp = col_patches[ci];
        if (!cp.valid) continue;
        ++out_accepted;
        const int ph = cp.yeo - cp.yso, pw = cp.xeo - cp.xso;
        for (int ry = 0; ry < ph; ++ry) {
            float* __restrict orow = out_acc.data() + size_t(cp.yso + ry) * size_t(Wo) * 3u;
            float* __restrict wrow = weight.data() + size_t(cp.yso + ry) * size_t(Wo);
            for (int rx = 0; rx < pw; ++rx) {
                const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                const float wq = cp.wq[p];
                if (wq <= 0.0f) continue;
                float* __restrict op = orow + size_t(cp.xso + rx) * 3u;
                op[0] += cp.adj3[p * 3u + 0];
                op[1] += cp.adj3[p * 3u + 1];
                op[2] += cp.adj3[p * 3u + 2];
                wrow[cp.xso + rx] += wq;
            }
        }
    }

    if (out_accepted == 0) return;

    for (size_t p = 0; p < no; ++p) {
        const float inv_w = 1.0f / std::max(1.0f, weight[p]);
        out_acc[p * 3u + 0] *= inv_w;
        out_acc[p * 3u + 1] *= inv_w;
        out_acc[p * 3u + 2] *= inv_w;
    }

    // Reflected Gaussian DC subtraction (12 * scale, truncate = 3.0) -> exact zero mean drift per channel
    std::vector<float> dc_blur(no3);
    gaussian_filter_hwc3_reflect(out_acc.data(), dc_blur.data(), Ho, Wo, 12.0 * double(scale), 3.0, scratch_a, scratch_b);
    for (size_t i = 0; i < no3; ++i) {
        sharp_io[i] += out_acc[i] - dc_blur[i];
    }
}

struct TileWorkspace {
    std::vector<float> m0, m1, m2, m3;
    std::vector<float> z0, z1, z2, z3;
    std::vector<uint8_t> nz_q;
    std::vector<uint64_t> nz_bits_all, nz_bits_don;
    std::vector<float> pilot;
    std::vector<float> base_tile;
    std::vector<float> sharp_tile;
    std::vector<float> shape_conf;
    std::vector<float> scratch_a, scratch_b;
    LatticeScratch lsc;
    Step2Scratch s2;
};

// Transport a reproducible AC update along the colour direction already
// resolved at this coordinate. The channel-wise residual splats can otherwise
// dephase a shared carrier: different CFA phases have different aliasing.
// An independent colour component, or a different texture in another shutter,
// leaves the usual three-channel residual estimate active.
struct NativeResidualAxis {
    float v[3]{},weight=0.f;
};
inline bool native_residual_axes(const float* pre,int h,int w,const nj_col::TextureWitness1x& evidence,
                                 int origin_y,int origin_x,std::vector<NativeResidualAxis>& axes) {
    constexpr int B=8;
    const int ny=(h+B-1)/B,nx=(w+B-1)/B;
    axes.assign(size_t(ny)*nx,{});
    bool used=false;
    for(int gy=0;gy<ny;++gy)for(int gx=0;gx<nx;++gx){
        const float q=evidence.at(origin_y+gy*B+B/2,origin_x+gx*B+B/2);
        if(q<=0.f)continue;
        double K[3][3]{};
        for(int y=std::max(1,gy*B-3);y<std::min(h-1,gy*B+11);y+=2){
            for(int x=std::max(1,gx*B-3);x<std::min(w-1,gx*B+11);x+=2){
                const float* p=pre+(size_t(y)*w+x)*3;float u[3];
                for(int c=0;c<3;++c)u[c]=p[c]-.25f*(p[c-3]+p[c+3]+p[c-3*w]+p[c+3*w]);
                for(int c=0;c<3;++c)for(int b=0;b<3;++b)K[c][b]+=double(u[c])*u[b];
            }
        }
        const double tr=K[0][0]+K[1][1]+K[2][2];
        if(tr<=1e-18)continue;
        int k=0;for(int c=1;c<3;++c)if(K[c][c]>K[k][k])k=c;
        double v[]={K[k][0],K[k][1],K[k][2]},lambda=0.;
        for(int it=0;it<4;++it){
            double z[3];for(int c=0;c<3;++c)z[c]=K[c][0]*v[0]+K[c][1]*v[1]+K[c][2]*v[2];
            lambda=std::sqrt(z[0]*z[0]+z[1]*z[1]+z[2]*z[2]);
            for(int c=0;c<3;++c)v[c]=z[c]/std::max(1e-36,lambda);
        }
        auto& a=axes[size_t(gy)*nx+gx];
        a.weight=q*float(std::clamp((lambda/tr-.5)/.4,0.,1.));
        for(int c=0;c<3;++c)a.v[c]=float(v[c]);
        used|=a.weight>0.f;
    }
    return used;
}
inline void project_native_residual(float* post,const float* pre,int h,int w,
                                    const std::vector<NativeResidualAxis>& axes){
    constexpr int B=8;
    const int ny=(h+B-1)/B,nx=(w+B-1)/B;
    for(int y=0;y<h;++y){
        const float gy=std::clamp((y+.5f)/B-.5f,0.f,float(ny-1));
        const int iy=int(gy),iy1=std::min(iy+1,ny-1);const float fy=gy-iy;
        for(int x=0;x<w;++x){
            const float gx=std::clamp((x+.5f)/B-.5f,0.f,float(nx-1));
            const int ix=int(gx),ix1=std::min(ix+1,nx-1);const float fx=gx-ix;
            const NativeResidualAxis* nb[]={&axes[iy*nx+ix],&axes[iy*nx+ix1],&axes[iy1*nx+ix],&axes[iy1*nx+ix1]};
            const float wt[]={(1.f-fy)*(1.f-fx)*nb[0]->weight,(1.f-fy)*fx*nb[1]->weight,
                              fy*(1.f-fx)*nb[2]->weight,fy*fx*nb[3]->weight};
            if(wt[0]+wt[1]+wt[2]+wt[3]<=0.f)continue;
            const size_t i=(size_t(y)*w+x)*3;const float d[]={post[i]-pre[i],post[i+1]-pre[i+1],post[i+2]-pre[i+2]};
            for(int j=0;j<4;++j){
                const float* v=nb[j]->v;const float dot=d[0]*v[0]+d[1]*v[1]+d[2]*v[2];
                for(int c=0;c<3;++c)post[i+c]+=wt[j]*(dot*v[c]-d[c]);
            }
        }
    }
}

} // namespace detail

// Direct bank-level entry point (exact C++ port of joint_sharp.restore(data, scale, base))
inline RestoreStats restore_from_bank(
    const float* m0, const float* m1, const float* m2,
    const float* z0, const float* z1, const float* z2,
    int H1, int W1, int scale, const double noise2[3],
    const float* base_in, float* out_rgb,
    int global_y0 = 0, int global_x0 = 0, int full_H1 = 0, int full_W1 = 0,
    detail::TileWorkspace* ext_ws = nullptr,
    int inner_threads = 1,
    double read_var = 0.0, double shot_gain = 0.0,
    const nj_col::TextureWitness1x* witness=nullptr,int witness_y=0,int witness_x=0
) {
    const auto t0 = std::chrono::steady_clock::now();
    RestoreStats st{};
    if (H1 <= 0 || W1 <= 0 || (scale != 1 && scale != 2)) return st;

    detail::TileWorkspace local_ws;
    detail::TileWorkspace& ws = ext_ws ? *ext_ws : local_ws;

    const int Hq = H1 * detail::kQ;
    const int Wq = W1 * detail::kQ;
    const int Ho = H1 * scale;
    const int Wo = W1 * scale;
    const int qwords = (Wq + 63) >> 6;
    const size_t nq = size_t(Hq) * size_t(Wq);
    const size_t nq3 = nq * 3u;
    const size_t no3 = size_t(Ho) * size_t(Wo) * 3u;

    ws.m3.resize(nq3);
    ws.z3.resize(nq3);
    ws.nz_q.resize(nq);
    ws.nz_bits_all.assign(size_t(Hq) * size_t(qwords), 0u);
    ws.nz_bits_don.assign(size_t(Hq) * size_t(qwords), 0u);
    for (int yq = 0; yq < Hq; ++yq) {
        uint8_t* __restrict nzr = ws.nz_q.data() + size_t(yq) * size_t(Wq);
        uint64_t* __restrict b_all = ws.nz_bits_all.data() + size_t(yq) * size_t(qwords);
        uint64_t* __restrict b_don = ws.nz_bits_don.data() + size_t(yq) * size_t(qwords);
        const size_t row_base = size_t(yq) * size_t(Wq) * 3u;
        for (int xq = 0; xq < Wq; ++xq) {
            const size_t i = row_base + size_t(xq) * 3u;
            const float f0_0 = m0[i], f0_1 = m0[i + 1], f0_2 = m0[i + 2];
            const float f1_0 = m1[i], f1_1 = m1[i + 1], f1_2 = m1[i + 2];
            const float a0 = m2[i], a1 = m2[i + 1], a2 = m2[i + 2];
            ws.m3[i] = f0_0 + f1_0 + a0;
            ws.m3[i + 1] = f0_1 + f1_1 + a1;
            ws.m3[i + 2] = f0_2 + f1_2 + a2;
            ws.z3[i] = z0[i] + z1[i] + z2[i];
            ws.z3[i + 1] = z0[i + 1] + z1[i + 1] + z2[i + 1];
            ws.z3[i + 2] = z0[i + 2] + z1[i + 2] + z2[i + 2];
            const uint8_t m_bits = uint8_t(
                (((f0_0 + f0_1 + f0_2) > 0.0f) ? 1u : 0u) |
                (((f1_0 + f1_1 + f1_2) > 0.0f) ? 2u : 0u) |
                (((a0 + a1 + a2) > 0.0f) ? 4u : 0u));
            nzr[xq] = m_bits;
            if (m_bits != 0u) {
                const uint64_t bit = uint64_t(1) << (xq & 63);
                b_all[xq >> 6] |= bit;
                if ((m_bits & 3u) != 0u) b_don[xq >> 6] |= bit;
            }
        }
    }

    ws.pilot.resize(size_t(H1) * size_t(W1) * 3u);
    detail::lattice_hwc3(ws.m3.data(), ws.z3.data(), Hq, Wq, 1.05, 1, false, ws.pilot.data(), ws.lsc);

    const double sigma = (scale == 1) ? 0.75 : 0.63;
    const float* use_base = base_in;
    if (!use_base) {
        ws.base_tile.resize(no3);
        detail::lattice_hwc3(ws.m3.data(), ws.z3.data(), Hq, Wq, sigma, scale, true, ws.base_tile.data(), ws.lsc);
        use_base = ws.base_tile.data();
    }

    const auto proposals = detail::find_proposals(
        ws.pilot.data(), H1, W1, global_y0, global_x0,
        full_H1 > 0 ? full_H1 : H1, full_W1 > 0 ? full_W1 : W1,
        ws.scratch_a, ws.scratch_b);
    st.tiles = 1;
    st.proposals = proposals.size();

    ws.shape_conf.resize(no3);
    detail::run_step1_sharp_physical(
        use_base, Ho, Wo, scale, m0, m1, m2, z0, z1, z2, ws.nz_bits_all.data(), qwords, Hq, Wq, noise2, proposals,
        out_rgb, ws.shape_conf.data(), st.step1_fits, st.ridge_fits, inner_threads, read_var, shot_gain);

    std::vector<detail::NativeResidualAxis> native_axes;
    const bool project=scale==1 && witness && witness->n>=2 &&
        detail::native_residual_axes(out_rgb,Ho,Wo,*witness,witness_y,witness_x,native_axes);
    // After proposal generation the same-size 1x pilot is free.
    if(project)std::copy_n(out_rgb,no3,ws.pilot.data());
    detail::run_step2_joint_residual(
        out_rgb, ws.shape_conf.data(), Ho, Wo, scale,
        m0, m1, ws.m3.data(), z0, z1, ws.z3.data(), ws.nz_q.data(), Hq, Wq, sigma,
        ws.s2, ws.lsc, ws.scratch_a, ws.scratch_b);
    if(project)detail::project_native_residual(out_rgb,ws.pilot.data(),Ho,Wo,native_axes);

    detail::run_step3_colour_path(
        out_rgb, Ho, Wo, scale, m0, m1, z0, z1, ws.nz_bits_don.data(), qwords, Hq, Wq, noise2, proposals,
        ws.scratch_a, ws.scratch_b, st.colour_fits, inner_threads, read_var, shot_gain);

    double sq_sum = 0.0;
    double mean_d[3]{};
    constexpr float kOneDn = 1.0f / 15375.0f;
    for (size_t p = 0; p < size_t(Ho) * size_t(Wo); ++p) {
        for (int c = 0; c < 3; ++c) {
            const double d = double(out_rgb[p * 3u + c]) - double(use_base[p * 3u + c]);
            sq_sum += d * d;
            mean_d[c] += d;
            if (std::fabs(float(d)) > kOneDn) ++st.changed_over_1dn;
        }
    }
    st.total_samples = no3;
    st.rms_update = std::sqrt(sq_sum / double(std::max<size_t>(1, no3)));
    const double n_pix = double(std::max<size_t>(1, size_t(Ho) * size_t(Wo)));
    st.max_abs_mean_drift = std::max({std::fabs(mean_d[0]), std::fabs(mean_d[1]), std::fabs(mean_d[2])}) / n_pix;
    st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

// Compute camera-linear anchor median per CFA channel for noise2[3] = max(1e-9, read_var + shot * max(0, med_c))
inline std::array<double, 3> estimate_anchor_channel_noise2(
    const float* anchor_raw, int H1, int W1, int band_y,
    const uint8_t (&cfa6x6)[6][6], float sat0, double read_var, double shot_gain
) {
    std::array<double, 3> noise2 = {
        std::max(1e-9, read_var), std::max(1e-9, read_var), std::max(1e-9, read_var)
    };
    if (!anchor_raw || H1 <= 0 || W1 <= 0) return noise2;

    const size_t total_px = size_t(H1) * size_t(W1);
    int step = (total_px <= 300000u) ? 1 : int(std::max<size_t>(1u, size_t(std::sqrt(double(total_px) / 262144.0))));
    // Keep stride coprime to 6 so sampling visits every Bayer (2x2) and X-Trans (6x6) CFA phase uniformly.
    while (step > 1 && ((step % 2) == 0 || (step % 3) == 0)) ++step;
    std::vector<float> vals[3];
    for (int c = 0; c < 3; ++c) vals[c].reserve(total_px / size_t(2 * step * step) + 64u);

    const int by6 = ((band_y % 6) + 6) % 6;
    for (int r = 0; r < H1; r += step) {
        const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
        const float* row = anchor_raw + size_t(r) * size_t(W1);
        for (int c = 0; c < W1; c += step) {
            const float v = row[c];
            if (std::isfinite(v) && v > -0.08f && v < sat0) {
                const uint8_t ch = rcfa[c % 6];
                if (ch < 3u) vals[ch].push_back(v);
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        double med = 0.0;
        if (!vals[c].empty()) {
            const size_t n = vals[c].size();
            const size_t mid = n / 2u;
            std::nth_element(vals[c].begin(), vals[c].begin() + ptrdiff_t(mid), vals[c].end());
            med = double(vals[c][mid]);
            if ((n & 1u) == 0u && mid > 0u) {
                const float lo = *std::max_element(vals[c].begin(), vals[c].begin() + ptrdiff_t(mid));
                med = 0.5 * (double(lo) + med);
            }
        }
        noise2[size_t(c)] = std::max(1e-9, read_var + shot_gain * std::max(0.0, med));
    }
    return noise2;
}

// Tiled, strictly memory-bounded C++ photography restoration on pre-recenter point grid
inline RestoreStats restore_band(
    float* band_rgb, int sub_H1, int W1, int scale,
    int band_y, int full_H1, int full_W1,
    int core_y0_1x, int core_y1_1x, int core_x0_1x, int core_x1_1x,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& raw_frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    const std::vector<uint8_t>* dup_exposure,
    const float* sat_levels,
    const std::vector<float>* frame_rel_weights,
    const std::array<double, 3>& noise2_rgb,
    const float lca_coeffs[4],
    const std::vector<float>& frame_ois_shifts,
    float opt_cy_1x, float opt_cx_1x, float inv_opt_r_1x,
    int n_threads, double mem_budget_gb,
    float grid_offset_1x = 0.0f,
    const uint8_t* completion_mask_1x = nullptr,
    double read_var = 0.0, double shot_gain = 0.0
) {
    const auto t0 = std::chrono::steady_clock::now();
    RestoreStats out_st{};
    if (!band_rgb || sub_H1 < 19 || W1 < 19 || (scale != 1 && scale != 2) || raw_frames.size() < 3u) {
        return out_st;
    }

    const int cy0 = detail::clamp_v(core_y0_1x, 0, sub_H1);
    const int cy1 = detail::clamp_v(core_y1_1x, cy0, sub_H1);
    const int cx0 = detail::clamp_v(core_x0_1x, 0, W1);
    const int cx1 = detail::clamp_v(core_x1_1x, cx0, W1);
    if (cy1 <= cy0 || cx1 <= cx0) return out_st;

    const int sub_Hh = sub_H1 / 2;
    const int Wh = W1 / 2;
    const size_t n1_band = size_t(sub_H1) * size_t(W1);
    const size_t nh_band = size_t(sub_Hh) * size_t(Wh);
    if (raw_frames[0].size() != n1_band) return out_st;
    const nj_col::TextureWitness1x witness(scale==1?sub_H1:0,W1,cfa6x6,raw_frames,flows_fy,flows_fx,dup_exposure);

    struct FrameEntry {
        int idx = 0;
        int fold = 2;
        float sat = 0.985f;
        float rel_w = 1.0f;
        bool const_flow = true;
        float min_dy = 0.0f, max_dy = 0.0f;
        float min_dx = 0.0f, max_dx = 0.0f;
        bool unit_mw = true;
        float ois[4]{};
    };

    std::vector<FrameEntry> active_frames;
    active_frames.reserve(raw_frames.size());
    int comp_ord = 0;
    int fold_counts[3]{};

    for (size_t j = 0; j < raw_frames.size(); ++j) {
        if (j > 0 && dup_exposure && j < dup_exposure->size() && (*dup_exposure)[j]) continue;
        if (raw_frames[j].size() != n1_band) continue;
        FrameEntry fe;
        fe.idx = int(j);
        fe.fold = (j == 0) ? 2 : (comp_ord++ % 2);
        fe.sat = sat_levels ? sat_levels[j] : 0.985f;
        fe.rel_w = (frame_rel_weights && j < frame_rel_weights->size()) ? (*frame_rel_weights)[j] : 1.0f;
        if (frame_ois_shifts.size() >= (j + 1u) * 4u) {
            for (int k = 0; k < 4; ++k) fe.ois[k] = frame_ois_shifts[j * 4u + size_t(k)];
        }
        if (j > 0 && j < flows_fy.size() && j < flows_fx.size() &&
            flows_fy[j].size() == nh_band && flows_fx[j].size() == nh_band && nh_band > 0u) {
            const float fy0 = 2.0f * flows_fy[j][0];
            const float fx0 = 2.0f * flows_fx[j][0];
            fe.min_dy = fe.max_dy = fy0;
            fe.min_dx = fe.max_dx = fx0;
            for (size_t i = 1; i < nh_band; ++i) {
                const float dy = 2.0f * flows_fy[j][i];
                const float dx = 2.0f * flows_fx[j][i];
                if (!std::isfinite(dy + dx)) continue;
                fe.min_dy = std::min(fe.min_dy, dy);
                fe.max_dy = std::max(fe.max_dy, dy);
                fe.min_dx = std::min(fe.min_dx, dx);
                fe.max_dx = std::max(fe.max_dx, dx);
            }
            fe.const_flow = (std::fabs(fe.max_dy - fe.min_dy) < 1e-6f &&
                             std::fabs(fe.max_dx - fe.min_dx) < 1e-6f);
        }
        if (j > 0 && j < mw_half.size() && mw_half[j].size() == nh_band) {
            for (float v : mw_half[j]) {
                if (!(v >= 0.9999f)) { fe.unit_mw = false; break; }
            }
        }
        ++fold_counts[fe.fold];
        active_frames.push_back(fe);
    }

    if (fold_counts[0] < 1 || fold_counts[1] < 1 || fold_counts[2] < 1) {
        return out_st;
    }

    const float lca0 = lca_coeffs ? lca_coeffs[0] : 0.0f;
    const float lca1 = lca_coeffs ? lca_coeffs[1] : 0.0f;
    const float lca2 = lca_coeffs ? lca_coeffs[2] : 0.0f;
    const float lca3 = lca_coeffs ? lca_coeffs[3] : 0.0f;
    const bool has_lca = (std::fabs(lca0) + std::fabs(lca1) + std::fabs(lca2) + std::fabs(lca3)) > 1e-8f;
    const float max_lca_px = has_lca
        ? (0.5f * float(std::max(full_H1 > 0 ? full_H1 : sub_H1, full_W1 > 0 ? full_W1 : W1)) *
           std::max(std::fabs(lca0) + 2.0f * std::fabs(lca1), std::fabs(lca2) + 2.0f * std::fabs(lca3)))
        : 0.0f;

    // Strictly bounded balanced tile geometry: <= 256x256 core + 40 halo (<= 336x336 1x -> <= 1344x1344 Q=4)
    const int kTileCore = (mem_budget_gb <= 0.25) ? 128 : 256;
    constexpr int kHalo1x = 40;
    const int ny_tiles = std::max(1, (cy1 - cy0 + kTileCore - 1) / kTileCore);
    const int nx_tiles = std::max(1, (cx1 - cx0 + kTileCore - 1) / kTileCore);

    struct TileJob { int y0, y1, x0, x1, sy, ey, sx, ex; };
    std::vector<TileJob> tiles;
    tiles.reserve(size_t(ny_tiles) * size_t(nx_tiles));
    for (int tiy = 0; tiy < ny_tiles; ++tiy) {
        const int ty = cy0 + ((cy1 - cy0) * tiy) / ny_tiles;
        const int ty1 = cy0 + ((cy1 - cy0) * (tiy + 1)) / ny_tiles;
        const int sy = std::max(0, ty - kHalo1x);
        const int ey = std::min(sub_H1, ty1 + kHalo1x);
        for (int tix = 0; tix < nx_tiles; ++tix) {
            const int tx = cx0 + ((cx1 - cx0) * tix) / nx_tiles;
            const int tx1 = cx0 + ((cx1 - cx0) * (tix + 1)) / nx_tiles;
            const int sx = std::max(0, tx - kHalo1x);
            const int ex = std::min(W1, tx1 + kHalo1x);
            if (ty1 > ty && tx1 > tx && ey - sy >= 19 && ex - sx >= 19) {
                tiles.push_back({ty, ty1, tx, tx1, sy, ey, sx, ex});
            }
        }
    }
    if (tiles.empty()) return out_st;

    // Snapshot immutable pre-restore band RGB across union of tile halos so overlapping tiles read untouched base
    int snap_y0 = sub_H1, snap_y1 = 0, snap_x0 = W1, snap_x1 = 0;
    for (const auto& t : tiles) {
        snap_y0 = std::min(snap_y0, t.sy);
        snap_y1 = std::max(snap_y1, t.ey);
        snap_x0 = std::min(snap_x0, t.sx);
        snap_x1 = std::max(snap_x1, t.ex);
    }
    const int snap_ho = (snap_y1 - snap_y0) * scale;
    const int snap_wo = (snap_x1 - snap_x0) * scale;
    const int Wo_band = W1 * scale;
    std::vector<float> base_snap;
    const float* snap_ptr = band_rgb;
    int snap_stride_w = Wo_band;
    int snap_off_y = 0, snap_off_x = 0;
    if (tiles.size() > 1u) {
        base_snap.resize(size_t(snap_ho) * size_t(snap_wo) * 3u);
        for (int r = 0; r < snap_ho; ++r) {
            std::memcpy(
                base_snap.data() + size_t(r) * size_t(snap_wo) * 3u,
                band_rgb + (size_t(snap_y0 * scale + r) * size_t(Wo_band) + size_t(snap_x0 * scale)) * 3u,
                size_t(snap_wo) * 3u * sizeof(float));
        }
        snap_ptr = base_snap.data();
        snap_stride_w = snap_wo;
        snap_off_y = snap_y0 * scale;
        snap_off_x = snap_x0 * scale;
    }

    const int by6 = ((band_y % 6) + 6) % 6;
    auto bilerp_half = [&](const float* p, float hy, float hx) noexcept -> float {
        if (sub_Hh <= 0 || Wh <= 0) return 1.0f;
        const float yc = detail::clamp_v(hy, 0.0f, float(std::max(0, sub_Hh - 1)));
        const float xc = detail::clamp_v(hx, 0.0f, float(std::max(0, Wh - 1)));
        const int r0 = int(yc), c0 = int(xc);
        const int r1 = std::min(r0 + 1, std::max(0, sub_Hh - 1));
        const int c1 = std::min(c0 + 1, std::max(0, Wh - 1));
        const float ty = yc - float(r0), tx = xc - float(c0);
        return (1.0f - ty) * ((1.0f - tx) * p[size_t(r0) * Wh + c0] + tx * p[size_t(r0) * Wh + c1]) +
               ty * ((1.0f - tx) * p[size_t(r1) * Wh + c0] + tx * p[size_t(r1) * Wh + c1]);
    };

    auto invert_flow_px = [&](int fidx, float sr, float sc_x, float& yb, float& xb) noexcept {
        yb = sr; xb = sc_x;
        if (fidx <= 0 || sub_Hh <= 0 || Wh <= 0) return;
        const float* py = flows_fy[size_t(fidx)].data();
        const float* px = flows_fx[size_t(fidx)].data();
        const float h_max = float(std::max(0, sub_Hh - 1));
        const float w_max = float(std::max(0, Wh - 1));
        int prev_r = -1, prev_c = -1;
        float py00 = 0.0f, py01 = 0.0f, py10 = 0.0f, py11 = 0.0f;
        float px00 = 0.0f, px01 = 0.0f, px10 = 0.0f, px11 = 0.0f;
        for (int k = 0; k < 5; ++k) {
            const float y = detail::clamp_v(0.5f * yb, 0.0f, h_max);
            const float x = detail::clamp_v(0.5f * xb, 0.0f, w_max);
            const int r = int(y), c = int(x);
            if (r != prev_r || c != prev_c) {
                prev_r = r; prev_c = c;
                const int r1 = std::min(r + 1, std::max(0, sub_Hh - 1));
                const int c1 = std::min(c + 1, std::max(0, Wh - 1));
                const size_t i00 = size_t(r) * Wh + c, i01 = size_t(r) * Wh + c1;
                const size_t i10 = size_t(r1) * Wh + c, i11 = size_t(r1) * Wh + c1;
                py00 = py[i00]; py01 = py[i01]; py10 = py[i10]; py11 = py[i11];
                px00 = px[i00]; px01 = px[i01]; px10 = px[i10]; px11 = px[i11];
            }
            const float ty = y - float(r), tx = x - float(c);
            const float dy = (1.0f - ty) * ((1.0f - tx) * py00 + tx * py01) +
                             ty * ((1.0f - tx) * py10 + tx * py11);
            const float dx = (1.0f - ty) * ((1.0f - tx) * px00 + tx * px01) +
                             ty * ((1.0f - tx) * px10 + tx * px11);
            yb = sr - 2.0f * dy;
            xb = sc_x - 2.0f * dx;
        }
    };

    const int max_mem_workers = (mem_budget_gb <= 0.75)
        ? 1
        : std::max(1, int(std::floor((mem_budget_gb * 1024.0) / 180.0)));
    const int eff_nt = std::min({std::max(1, n_threads), max_mem_workers, int(tiles.size())});
    const int inner_nt = std::max(1, n_threads / eff_nt);

    std::atomic<size_t> next_tile{0};
    std::vector<RestoreStats> worker_stats(static_cast<size_t>(eff_nt));

    auto run_worker = [&](int wid) {
        detail::TileWorkspace ws;
        RestoreStats loc_st{};
        std::vector<float> tile_in, tile_out;

        while (true) {
            const size_t ti = next_tile.fetch_add(1u, std::memory_order_relaxed);
            if (ti >= tiles.size()) break;
            const auto& tl = tiles[ti];
            const int th = tl.ey - tl.sy;
            const int tw = tl.ex - tl.sx;
            const int Hq = th * detail::kQ;
            const int Wq = tw * detail::kQ;
            const int Ho = th * scale;
            const int Wo = tw * scale;
            const size_t nq3 = size_t(Hq) * size_t(Wq) * 3u;
            const size_t no3 = size_t(Ho) * size_t(Wo) * 3u;

            ws.m0.assign(nq3, 0.0f);
            ws.m1.assign(nq3, 0.0f);
            ws.m2.assign(nq3, 0.0f);
            ws.z0.assign(nq3, 0.0f);
            ws.z1.assign(nq3, 0.0f);
            ws.z2.assign(nq3, 0.0f);

            float* m_ptrs[3] = {ws.m0.data(), ws.m1.data(), ws.m2.data()};
            float* z_ptrs[3] = {ws.z0.data(), ws.z1.data(), ws.z2.data()};

            // Populate Q=4 same-colour splat bank from raw exposures overlapping [sy, ey) x [sx, ex)
            for (const auto& fe : active_frames) {
                const float max_ois = std::max({
                    std::fabs(fe.ois[0]), std::fabs(fe.ois[1]),
                    std::fabs(fe.ois[2]), std::fabs(fe.ois[3])
                });
                const int pad_y_lo = int(std::floor(float(tl.sy) + fe.min_dy - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2;
                const int pad_y_hi = int(std::ceil(float(tl.ey) + fe.max_dy + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2;
                const int pad_x_lo = int(std::floor(float(tl.sx) + fe.min_dx - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2;
                const int pad_x_hi = int(std::ceil(float(tl.ex) + fe.max_dx + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2;

                const int r_beg = std::max(0, pad_y_lo);
                const int r_end = std::min(sub_H1, pad_y_hi);
                const int c_beg = std::max(0, pad_x_lo);
                const int c_end = std::min(W1, pad_x_hi);
                if (r_beg >= r_end || c_beg >= c_end) continue;

                const float* __restrict rframe = raw_frames[size_t(fe.idx)].data();
                const float* __restrict mwp = (fe.idx > 0 && !fe.unit_mw) ? mw_half[size_t(fe.idx)].data() : nullptr;
                float* __restrict mf = m_ptrs[fe.fold];
                float* __restrict zf = z_ptrs[fe.fold];
                const bool has_ois_f = (max_ois > 1e-8f);

                for (int r = r_beg; r < r_end; ++r) {
                    const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
                    const float* __restrict rrow = rframe + size_t(r) * size_t(W1);
                    for (int c = c_beg; c < c_end; ++c) {
                        const float v = rrow[c];
                        if (!std::isfinite(v) || v <= -0.08f || v >= fe.sat) continue;

                        float yb = float(r), xb = float(c);
                        if (fe.idx > 0) {
                            if (fe.const_flow) {
                                yb = float(r) - fe.min_dy;
                                xb = float(c) - fe.min_dx;
                            } else {
                                invert_flow_px(fe.idx, float(r), float(c), yb, xb);
                            }
                            if (yb < -1.0f || yb > float(sub_H1) + 1.0f || xb < -1.0f || xb > float(W1) + 1.0f) continue;
                        }

                        float w = fe.rel_w;
                        if (mwp) {
                            w *= detail::clamp_v(bilerp_half(mwp, 0.5f * yb, 0.5f * xb), 0.0f, 1.0f);
                            if (w <= 0.0f) continue;
                        }

                        const uint8_t ch = rcfa[c % 6];
                        if (ch > 2u) continue;
                        float ry = yb, rx = xb;
                        if (ch != 1u && (has_lca || has_ois_f)) {
                            const int b_idx = (ch == 2u) ? 1 : 0;
                            float lca_dy = 0.0f, lca_dx = 0.0f;
                            if (has_lca) {
                                const float dyc = yb - opt_cy_1x;
                                const float dxc = xb - opt_cx_1x;
                                const float rn = (dxc * inv_opt_r_1x) * (dxc * inv_opt_r_1x) +
                                                 (dyc * inv_opt_r_1x) * (dyc * inv_opt_r_1x);
                                const float lca = (b_idx == 0) ? (lca0 + lca1 * rn) : (lca2 + lca3 * rn);
                                lca_dy = lca * dyc;
                                lca_dx = lca * dxc;
                            }
                            ry -= lca_dy + fe.ois[b_idx * 2];
                            rx -= lca_dx + fe.ois[b_idx * 2 + 1];
                        }
                        ry -= grid_offset_1x;
                        rx -= grid_offset_1x;

                        const int yy_q = int(std::rint(float(detail::kQ) * (ry - float(tl.sy))));
                        const int xx_q = int(std::rint(float(detail::kQ) * (rx - float(tl.sx))));
                        if (unsigned(yy_q) >= unsigned(Hq) || unsigned(xx_q) >= unsigned(Wq)) continue;

                        const size_t qidx = (size_t(yy_q) * size_t(Wq) + size_t(xx_q)) * 3u + size_t(ch);
                        mf[qidx] += w;
                        zf[qidx] += w * v;
                    }
                }
            }

            tile_in.resize(no3);
            tile_out.resize(no3);
            for (int r = 0; r < Ho; ++r) {
                const int src_r = tl.sy * scale + r - snap_off_y;
                const int src_c = tl.sx * scale - snap_off_x;
                std::memcpy(
                    tile_in.data() + size_t(r) * size_t(Wo) * 3u,
                    snap_ptr + (size_t(src_r) * size_t(snap_stride_w) + size_t(src_c)) * 3u,
                    size_t(Wo) * 3u * sizeof(float));
            }

            const RestoreStats tst = restore_from_bank(
                ws.m0.data(), ws.m1.data(), ws.m2.data(),
                ws.z0.data(), ws.z1.data(), ws.z2.data(),
                th, tw, scale, noise2_rgb.data(),
                tile_in.data(), tile_out.data(),
                band_y + tl.sy, tl.sx,
                full_H1 > 0 ? full_H1 : sub_H1,
                full_W1 > 0 ? full_W1 : W1,
                &ws, inner_nt, read_var, shot_gain,&witness,tl.sy,tl.sx);

            loc_st.tiles += 1u;
            loc_st.proposals += tst.proposals;
            loc_st.step1_fits += tst.step1_fits;
            loc_st.ridge_fits += tst.ridge_fits;
            loc_st.colour_fits += tst.colour_fits;

            // Write core [y0, y1) x [x0, x1) back to band_rgb, preserving completion_mask_1x if supplied
            const int wy0 = (tl.y0 - tl.sy) * scale;
            const int wy1 = (tl.y1 - tl.sy) * scale;
            const int wx0 = (tl.x0 - tl.sx) * scale;
            const int wx1 = (tl.x1 - tl.sx) * scale;
            constexpr float kOneDn = 1.0f / 15375.0f;

            for (int r = wy0; r < wy1; ++r) {
                const int band_r = tl.sy * scale + r;
                const float* __restrict srow = tile_out.data() + size_t(r) * size_t(Wo) * 3u;
                const float* __restrict brow = tile_in.data() + size_t(r) * size_t(Wo) * 3u;
                float* __restrict drow = band_rgb + size_t(band_r) * size_t(Wo_band) * 3u;
                const uint8_t* cm_row = (completion_mask_1x && scale == 1)
                    ? (completion_mask_1x + size_t(band_r) * size_t(W1))
                    : nullptr;
                for (int c = wx0; c < wx1; ++c) {
                    const int band_c = tl.sx * scale + c;
                    const uint8_t cm = cm_row ? cm_row[band_c] : 0u;
                    for (int ch = 0; ch < 3; ++ch) {
                        if (cm & (1u << ch)) continue;
                        const float nv = srow[c * 3 + ch];
                        const float ov = brow[c * 3 + ch];
                        drow[band_c * 3 + ch] = nv;
                        const double d = double(nv) - double(ov);
                        loc_st.rms_update += d * d;
                        loc_st.total_samples += 1u;
                        if (std::fabs(float(d)) > kOneDn) ++loc_st.changed_over_1dn;
                    }
                }
            }
        }
        worker_stats[size_t(wid)] = loc_st;
    };

    if (eff_nt <= 1) {
        run_worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(size_t(eff_nt - 1));
        for (int t = 1; t < eff_nt; ++t) pool.emplace_back(run_worker, t);
        run_worker(0);
        for (auto& th : pool) th.join();
    }

    double sq_tot = 0.0;
    for (const auto& ws : worker_stats) {
        out_st.tiles += ws.tiles;
        out_st.proposals += ws.proposals;
        out_st.step1_fits += ws.step1_fits;
        out_st.ridge_fits += ws.ridge_fits;
        out_st.colour_fits += ws.colour_fits;
        out_st.changed_over_1dn += ws.changed_over_1dn;
        out_st.total_samples += ws.total_samples;
        sq_tot += ws.rms_update;
    }
    out_st.rms_update = std::sqrt(sq_tot / double(std::max<size_t>(1u, out_st.total_samples)));
    out_st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out_st;
}

} // namespace heraw_photo_flux
