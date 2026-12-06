#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include "nj_native_colour.hpp"

namespace heraw_hq_manifold {

struct ManifoldScaleInfo {
    float radius = 0.0f;
    std::array<float, 3> ratio{0.0f, 0.0f, 0.0f};
    float mean_purity = 0.0f;
    std::array<float, 3> mean_gain{0.0f, 0.0f, 0.0f};
};

struct ManifoldStats {
    bool applied = false;
    int scale = 1;
    std::array<ManifoldScaleInfo, 3> scales{};
    std::array<double, 3> rms_removed{0.0, 0.0, 0.0};
    std::array<double, 3> mean_drift{0.0, 0.0, 0.0};
};

struct RawRbSample {
    float rx = 0.0f;
    float ry = 0.0f;
    float val = 0.0f;
    float wt = 0.0f;
};

struct RawRbSubgridBank {
    static constexpr int kQ = 4;
    static constexpr int kTile = 16;

    int H1 = 0;
    int W1 = 0;
    int Hq = 0;
    int Wq = 0;
    int nt_y = 0;
    int nt_x = 0;
    std::array<int, 2> fold_frame_counts{0, 0};

    // Q = 4 (0.25-px) subgrid: [half in {0,1}][Hq * Wq * 3]
    std::array<std::vector<float>, 2> signal;
    std::array<std::vector<float>, 2> mass;

    // Compact CSR raw R/B sample lists per 16x16 1x tile: [half in {0,1}][rb_idx in {0(R), 1(B)}]
    std::array<std::array<std::vector<uint32_t>, 2>, 2> tile_offsets;
    std::array<std::array<std::vector<RawRbSample>, 2>, 2> samples;

    // Per-pixel 1x minimum exposure coverage proxy [H1 * W1]
    std::vector<float> min_cov_1x;
};

struct RawPeakEvent {
    float x0 = 0.0f;
    float y0 = 0.0f;
    int kind_r = 0;
    float sign = 1.0f;
    float prob = 0.0f;
    float score = 0.0f;
    float max_null_s = 0.0f;
};

struct RbChannelPeakStats {
    size_t candidates = 0;
    size_t accepted = 0;
    double max_null_score = 0.0;
    double rms_injected = 0.0;
    double mean_drift = 0.0;
};

struct RawRbPeakStats {
    bool applied = false;
    RbChannelPeakStats r{};
    RbChannelPeakStats b{};
};

struct HqManifoldCombinedStats {
    ManifoldStats manifold{};
    RawRbPeakStats peaks{};
};

namespace detail {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr float kChi2Med = 0.4549364f;
constexpr float kNormMad = 0.67449f;
constexpr std::array<double, 3> kManifoldRadii{1.55, 3.2, 6.0};
constexpr std::array<double, 3> kPeakRadii{0.94, 1.4, 2.0};

template <typename T>
constexpr T clamp_v(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// cv2.BORDER_REFLECT: fedcba|abcdefgh|hgfedcb
inline int idx_reflect(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * n;
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - 1 - m);
}

// cv2.BORDER_REFLECT_101: gfedcb|abcdefgh|gfedcba
inline int idx_reflect101(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * (n - 1);
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - m);
}

template <typename Fn>
inline void parallel_rows(int rows, int n_threads, Fn&& fn, int min_rows_per_thread = 16) {
    if (rows <= 0) return;
    const int max_t = std::max(1, rows / std::max(1, min_rows_per_thread));
    const int nt = clamp_v(n_threads, 1, max_t);
    if (nt <= 1) {
        fn(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(size_t(nt - 1));
    for (int t = 1; t < nt; ++t) {
        const int r0 = int((int64_t(rows) * t) / nt);
        const int r1 = int((int64_t(rows) * (t + 1)) / nt);
        if (r1 > r0) {
            pool.emplace_back([r0, r1, &fn]() { fn(r0, r1); });
        }
    }
    const int r0_end = int(int64_t(rows) / nt);
    if (r0_end > 0) fn(0, r0_end);
    for (auto& th : pool) th.join();
}

inline double expit(double x) noexcept {
    const double u = clamp_v(x, -80.0, 80.0);
    return 1.0 / (1.0 + std::exp(-u));
}

inline float median_inplace(std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    const size_t n = v.size();
    const size_t mid = n / 2u;
    std::nth_element(v.begin(), v.begin() + ptrdiff_t(mid), v.end());
    const float hi = v[mid];
    if ((n & 1u) != 0u) return hi;
    const float lo = *std::max_element(v.begin(), v.begin() + ptrdiff_t(mid));
    return 0.5f * (lo + hi);
}

// Exact OpenCV CV_32F Gaussian kernel (ksize = round(sigma * 8 + 1) | 1)
inline void make_cv_gaussian_kernel(double sigma, std::vector<float>& ker) {
    if (!(sigma > 0.0)) {
        ker.assign(1u, 1.0f);
        return;
    }
    const int ksize = std::max(1, int(std::nearbyint(sigma * 8.0 + 1.0)) | 1);
    const int rad = (ksize - 1) / 2;
    ker.resize(static_cast<size_t>(ksize));
    double sum = 0.0;
    std::vector<double> kd(static_cast<size_t>(ksize));
    for (int i = -rad; i <= rad; ++i) {
        const double u = double(i) / sigma;
        const double w = std::exp(-0.5 * u * u);
        kd[static_cast<size_t>(i + rad)] = w;
        sum += w;
    }
    const double inv = (sum > 0.0) ? (1.0 / sum) : 1.0;
    for (int i = 0; i < ksize; ++i) {
        ker[static_cast<size_t>(i)] = float(kd[static_cast<size_t>(i)] * inv);
    }
}

// Quadratic-reproducing 1D Gaussian + zero-sum skirt kernels from precision_field.py:kernels(r)
inline void make_poly_kernels(double r, std::vector<float>& g, std::vector<float>& q) {
    const int rad = std::max(1, int(std::ceil(4.0 * r)));
    const int klen = 2 * rad + 1;
    std::vector<double> gd(static_cast<size_t>(klen)), qd(static_cast<size_t>(klen));
    double gsum = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        const double u = double(i) / r;
        const double w = std::exp(-0.5 * u * u);
        gd[size_t(i + rad)] = w;
        gsum += w;
    }
    const double inv_gsum = 1.0 / gsum;
    double moment = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        gd[size_t(i + rad)] *= inv_gsum;
        const double x2 = double(i) * double(i);
        moment += gd[size_t(i + rad)] * x2;
    }
    double qx2 = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        const double x2 = double(i) * double(i);
        const double v = (x2 - moment) * gd[size_t(i + rad)];
        qd[size_t(i + rad)] = v;
        qx2 += v * x2;
    }
    const double scale_q = (std::fabs(qx2) > 1e-30) ? (moment / qx2) : 0.0;
    g.resize(size_t(klen));
    q.resize(size_t(klen));
    for (int i = 0; i < klen; ++i) {
        g[size_t(i)] = float(gd[size_t(i)]);
        q[size_t(i)] = float(qd[size_t(i)] * scale_q);
    }
}

template <int C>
inline void sep_symmetric_reflect(
    const float* src, float* dst, int H, int W,
    const float* kx, int rad_x, const float* ky, int rad_y,
    std::vector<float>& tmp, int n_threads
) {
    const size_t total = size_t(H) * size_t(W) * size_t(C);
    if (H <= 0 || W <= 0) return;
    tmp.resize(total);

    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const int x_in0 = std::min(W, rad_x);
        const int x_in1 = std::max(x_in0, W - rad_x);
        const float wx0 = kx[rad_x];
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W) * size_t(C);
            float* __restrict drow = tmp.data() + size_t(y) * size_t(W) * size_t(C);
            for (int x = 0; x < x_in0; ++x) {
                double acc[C]{};
                for (int k = -rad_x; k <= rad_x; ++k) {
                    const double w = double(kx[k + rad_x]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) acc[c] += w * double(p[c]);
                }
                for (int c = 0; c < C; ++c) drow[x * C + c] = float(acc[c]);
            }
            for (int x = x_in0; x < x_in1; ++x) {
                float acc[C];
                for (int c = 0; c < C; ++c) acc[c] = wx0 * srow[x * C + c];
                for (int k = 1; k <= rad_x; ++k) {
                    const float w = kx[rad_x + k];
                    const float* pm = srow + size_t(x - k) * size_t(C);
                    const float* pp = srow + size_t(x + k) * size_t(C);
                    for (int c = 0; c < C; ++c) acc[c] += w * (pm[c] + pp[c]);
                }
                for (int c = 0; c < C; ++c) drow[x * C + c] = acc[c];
            }
            for (int x = x_in1; x < W; ++x) {
                double acc[C]{};
                for (int k = -rad_x; k <= rad_x; ++k) {
                    const double w = double(kx[k + rad_x]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) acc[c] += w * double(p[c]);
                }
                for (int c = 0; c < C; ++c) drow[x * C + c] = float(acc[c]);
            }
        }
    });

    const size_t stride = size_t(W) * size_t(C);
    const float* __restrict tptr = tmp.data();
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const float wy0 = ky[rad_y];
        for (int y = y0; y < y1; ++y) {
            float* __restrict drow = dst + size_t(y) * stride;
            const float* __restrict crow = tptr + size_t(y) * stride;
            for (size_t i = 0; i < stride; ++i) drow[i] = wy0 * crow[i];
            for (int k = 1; k <= rad_y; ++k) {
                const float w = ky[rad_y + k];
                const float* __restrict rm = tptr + size_t(idx_reflect(y - k, H)) * stride;
                const float* __restrict rp = tptr + size_t(idx_reflect(y + k, H)) * stride;
                for (size_t i = 0; i < stride; ++i) {
                    drow[i] += w * (rm[i] + rp[i]);
                }
            }
        }
    });
}

template <int C>
inline void gauss_reflect(
    const float* src, float* dst, int H, int W, double sigma,
    std::vector<float>& tmp, std::vector<float>& ker, int n_threads
) {
    make_cv_gaussian_kernel(sigma, ker);
    const int rad = int(ker.size() / 2u);
    sep_symmetric_reflect<C>(src, dst, H, W, ker.data(), rad, ker.data(), rad, tmp, n_threads);
}

// Fused 2-pass exact evaluation of poly(z, r) = sep(z, g, g) - sep(z, q, g) - sep(z, g, q)
template <int C>
inline void poly_reflect(
    const float* src, float* dst, int H, int W, double r,
    std::vector<float>& tmp_g, std::vector<float>& tmp_gmq, int n_threads
) {
    if (H <= 0 || W <= 0) return;
    std::vector<float> g, q;
    make_poly_kernels(r, g, q);
    const int rad = int(g.size() / 2u);
    std::vector<float> gmq(g.size());
    for (size_t i = 0; i < g.size(); ++i) gmq[i] = g[i] - q[i];

    const size_t total = size_t(H) * size_t(W) * size_t(C);
    tmp_g.resize(total);
    tmp_gmq.resize(total);

    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const int x_in0 = std::min(W, rad);
        const int x_in1 = std::max(x_in0, W - rad);
        const float wg0 = g[size_t(rad)];
        const float wd0 = gmq[size_t(rad)];
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W) * size_t(C);
            float* __restrict rg = tmp_g.data() + size_t(y) * size_t(W) * size_t(C);
            float* __restrict rd = tmp_gmq.data() + size_t(y) * size_t(W) * size_t(C);
            for (int x = 0; x < x_in0; ++x) {
                double ag[C]{}, ad[C]{};
                for (int k = -rad; k <= rad; ++k) {
                    const double wg = double(g[size_t(k + rad)]);
                    const double wd = double(gmq[size_t(k + rad)]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) {
                        ag[c] += wg * double(p[c]);
                        ad[c] += wd * double(p[c]);
                    }
                }
                for (int c = 0; c < C; ++c) {
                    rg[x * C + c] = float(ag[c]);
                    rd[x * C + c] = float(ad[c]);
                }
            }
            for (int x = x_in0; x < x_in1; ++x) {
                double ag[C], ad[C];
                for (int c = 0; c < C; ++c) {
                    ag[c] = double(wg0) * double(srow[x * C + c]);
                    ad[c] = double(wd0) * double(srow[x * C + c]);
                }
                for (int k = 1; k <= rad; ++k) {
                    const double wg = double(g[size_t(rad + k)]);
                    const double wd = double(gmq[size_t(rad + k)]);
                    const float* pm = srow + size_t(x - k) * size_t(C);
                    const float* pp = srow + size_t(x + k) * size_t(C);
                    for (int c = 0; c < C; ++c) {
                        const double s = double(pm[c]) + double(pp[c]);
                        ag[c] += wg * s;
                        ad[c] += wd * s;
                    }
                }
                for (int c = 0; c < C; ++c) {
                    rg[x * C + c] = float(ag[c]);
                    rd[x * C + c] = float(ad[c]);
                }
            }
            for (int x = x_in1; x < W; ++x) {
                double ag[C]{}, ad[C]{};
                for (int k = -rad; k <= rad; ++k) {
                    const double wg = double(g[size_t(k + rad)]);
                    const double wd = double(gmq[size_t(k + rad)]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) {
                        ag[c] += wg * double(p[c]);
                        ad[c] += wd * double(p[c]);
                    }
                }
                for (int c = 0; c < C; ++c) {
                    rg[x * C + c] = float(ag[c]);
                    rd[x * C + c] = float(ad[c]);
                }
            }
        }
    });

    const size_t stride = size_t(W) * size_t(C);
    const float* __restrict pg = tmp_g.data();
    const float* __restrict pd = tmp_gmq.data();
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const double wg0 = double(g[size_t(rad)]);
        const double wq0 = double(q[size_t(rad)]);
        std::vector<double> acc(stride);
        for (int y = y0; y < y1; ++y) {
            const float* __restrict cg = pg + size_t(y) * stride;
            const float* __restrict cd = pd + size_t(y) * stride;
            for (size_t i = 0; i < stride; ++i) {
                acc[i] = wg0 * double(cd[i]) - wq0 * double(cg[i]);
            }
            for (int k = 1; k <= rad; ++k) {
                const double wg = double(g[size_t(rad + k)]);
                const double wq = double(q[size_t(rad + k)]);
                const size_t ym = size_t(idx_reflect(y - k, H)) * stride;
                const size_t yp = size_t(idx_reflect(y + k, H)) * stride;
                const float* __restrict d_m = pd + ym;
                const float* __restrict d_p = pd + yp;
                const float* __restrict g_m = pg + ym;
                const float* __restrict g_p = pg + yp;
                for (size_t i = 0; i < stride; ++i) {
                    acc[i] += wg * (double(d_m[i]) + double(d_p[i]))
                            - wq * (double(g_m[i]) + double(g_p[i]));
                }
            }
            float* __restrict drow = dst + size_t(y) * stride;
            for (size_t i = 0; i < stride; ++i) drow[i] = float(acc[i]);
        }
    });
}

// Strided Gaussian blur: exact equivalent of cv2.GaussianBlur(src, (0,0), sigma, BORDER_REFLECT)[::step, ::step]
template <int C>
inline void gauss_reflect_strided(
    const float* src, float* dst, int H, int W, int step, double sigma,
    std::vector<float>& tmp_h, std::vector<float>& ker, int n_threads
) {
    const int Hs = (H + step - 1) / step;
    const int Ws = (W + step - 1) / step;
    if (Hs <= 0 || Ws <= 0) return;

    make_cv_gaussian_kernel(sigma, ker);
    const int rad = int(ker.size() / 2u);
    tmp_h.resize(size_t(H) * size_t(Ws) * size_t(C));

    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const float w0 = ker[size_t(rad)];
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W) * size_t(C);
            float* __restrict drow = tmp_h.data() + size_t(y) * size_t(Ws) * size_t(C);
            for (int xs = 0; xs < Ws; ++xs) {
                const int x = xs * step;
                if (x >= rad && x + rad < W) {
                    float acc[C];
                    for (int c = 0; c < C; ++c) acc[c] = w0 * srow[x * C + c];
                    for (int k = 1; k <= rad; ++k) {
                        const float w = ker[size_t(rad + k)];
                        const float* pm = srow + size_t(x - k) * size_t(C);
                        const float* pp = srow + size_t(x + k) * size_t(C);
                        for (int c = 0; c < C; ++c) acc[c] += w * (pm[c] + pp[c]);
                    }
                    for (int c = 0; c < C; ++c) drow[xs * C + c] = acc[c];
                } else {
                    float acc[C]{};
                    for (int k = -rad; k <= rad; ++k) {
                        const float w = ker[size_t(k + rad)];
                        const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                        for (int c = 0; c < C; ++c) acc[c] += w * p[c];
                    }
                    for (int c = 0; c < C; ++c) drow[xs * C + c] = acc[c];
                }
            }
        }
    });

    const size_t stride_s = size_t(Ws) * size_t(C);
    const float* __restrict tptr = tmp_h.data();
    parallel_rows(Hs, n_threads, [&](int ys0, int ys1) {
        const float w0 = ker[size_t(rad)];
        for (int ys = ys0; ys < ys1; ++ys) {
            const int y = ys * step;
            float* __restrict drow = dst + size_t(ys) * stride_s;
            const float* __restrict crow = tptr + size_t(y) * stride_s;
            for (size_t i = 0; i < stride_s; ++i) drow[i] = w0 * crow[i];
            for (int k = 1; k <= rad; ++k) {
                const float w = ker[size_t(rad + k)];
                const float* __restrict rm = tptr + size_t(idx_reflect(y - k, H)) * stride_s;
                const float* __restrict rp = tptr + size_t(idx_reflect(y + k, H)) * stride_s;
                for (size_t i = 0; i < stride_s; ++i) drow[i] += w * (rm[i] + rp[i]);
            }
        }
    });
}

// Cyclic Jacobi 3x3 symmetric eigensolver: eigenvalues ascending vals[0] <= vals[1] <= vals[2], top = vecs[:, 2]
inline void sym_eigen3x3(const double A_in[3][3], double vals[3], double top_vec[3]) noexcept {
    double a[3][3];
    double v[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            a[i][j] = A_in[i][j];

    for (int sweep = 0; sweep < 10; ++sweep) {
        const double off = std::fabs(a[0][1]) + std::fabs(a[0][2]) + std::fabs(a[1][2]);
        if (off <= 1e-15 * (std::fabs(a[0][0]) + std::fabs(a[1][1]) + std::fabs(a[2][2])) + 1e-30) break;
        static constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (const auto& pr : kPairs) {
            const int p = pr[0], q = pr[1];
            const double apq = a[p][q];
            if (std::fabs(apq) <= 1e-30) continue;
            const double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            const double t = (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = a[q][p] = 0.0;
            const int r = 3 - p - q;
            const double arp = a[r][p], arq = a[r][q];
            a[r][p] = a[p][r] = c * arp - s * arq;
            a[r][q] = a[q][r] = s * arp + c * arq;
            for (int k = 0; k < 3; ++k) {
                const double vkp = v[k][p], vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }

    int ord[3] = {0, 1, 2};
    if (a[ord[0]][ord[0]] > a[ord[1]][ord[1]]) std::swap(ord[0], ord[1]);
    if (a[ord[1]][ord[1]] > a[ord[2]][ord[2]]) std::swap(ord[1], ord[2]);
    if (a[ord[0]][ord[0]] > a[ord[1]][ord[1]]) std::swap(ord[0], ord[1]);

    vals[0] = a[ord[0]][ord[0]];
    vals[1] = a[ord[1]][ord[1]];
    vals[2] = a[ord[2]][ord[2]];
    const int i2 = ord[2];
    const double nrm = std::sqrt(std::max(1e-30, v[0][i2] * v[0][i2] + v[1][i2] * v[1][i2] + v[2][i2] * v[2][i2]));
    top_vec[0] = v[0][i2] / nrm;
    top_vec[1] = v[1][i2] / nrm;
    top_vec[2] = v[2][i2] / nrm;
}

template <int C>
inline void bilerp_replicate_pixel(
    const float* src, int Hs, int Ws, float sy, float sx, float out[C]
) noexcept {
    sx = clamp_v(sx, 0.0f, float(std::max(0, Ws - 1)));
    sy = clamp_v(sy, 0.0f, float(std::max(0, Hs - 1)));
    const int x0 = int(sx), y0 = int(sy);
    const int x1 = std::min(x0 + 1, std::max(0, Ws - 1));
    const int y1 = std::min(y0 + 1, std::max(0, Hs - 1));
    const float fx = sx - float(x0), fy = sy - float(y0);
    const float* p00 = src + (size_t(y0) * size_t(Ws) + size_t(x0)) * size_t(C);
    const float* p01 = src + (size_t(y0) * size_t(Ws) + size_t(x1)) * size_t(C);
    const float* p10 = src + (size_t(y1) * size_t(Ws) + size_t(x0)) * size_t(C);
    const float* p11 = src + (size_t(y1) * size_t(Ws) + size_t(x1)) * size_t(C);
    const float w00 = (1.0f - fy) * (1.0f - fx);
    const float w01 = (1.0f - fy) * fx;
    const float w10 = fy * (1.0f - fx);
    const float w11 = fy * fx;
    for (int c = 0; c < C; ++c) {
        out[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
    }
}

// Cross-exposure 3x3 colour tangent tensor on [::3, ::3] subgrid (precision_field.py:_tensor)
inline void compute_cross_colour_tensor(
    const float* a_hwc3, const float* b_hwc3, int H1, int W1, double r,
    std::vector<float>& proj6_sub, std::vector<float>& purity_sub,
    std::vector<float>& scratch1, std::vector<float>& scratch2, int n_threads
) {
    const double sm = std::max(1.7, 0.75 * r);
    const size_t n3 = size_t(H1) * size_t(W1) * 3u;
    std::vector<float> sa(n3), sb(n3), ker;
    gauss_reflect<3>(a_hwc3, sa.data(), H1, W1, sm, scratch1, ker, n_threads);
    gauss_reflect<3>(b_hwc3, sb.data(), H1, W1, sm, scratch1, ker, n_threads);

    // 6 symmetric upper-triangle components: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2)
    std::vector<float> co6(size_t(H1) * size_t(W1) * 6u);
    parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(H1 - 1, y + 1);
            const float sy = (y > 0 && y + 1 < H1) ? 0.5f : 1.0f;
            const float* a_ym = sa.data() + size_t(ym) * size_t(W1) * 3u;
            const float* a_yp = sa.data() + size_t(yp) * size_t(W1) * 3u;
            const float* a_y0 = sa.data() + size_t(y) * size_t(W1) * 3u;
            const float* b_ym = sb.data() + size_t(ym) * size_t(W1) * 3u;
            const float* b_yp = sb.data() + size_t(yp) * size_t(W1) * 3u;
            const float* b_y0 = sb.data() + size_t(y) * size_t(W1) * 3u;
            float* drow = co6.data() + size_t(y) * size_t(W1) * 6u;

            for (int x = 0; x < W1; ++x) {
                const int xm = std::max(0, x - 1);
                const int xp = std::min(W1 - 1, x + 1);
                const float sx = (x > 0 && x + 1 < W1) ? 0.5f : 1.0f;

                float gya[3], gxa[3], gyb[3], gxb[3];
                for (int c = 0; c < 3; ++c) {
                    gya[c] = sy * (a_yp[x * 3 + c] - a_ym[x * 3 + c]);
                    gxa[c] = sx * (a_y0[xp * 3 + c] - a_y0[xm * 3 + c]);
                    gyb[c] = sy * (b_yp[x * 3 + c] - b_ym[x * 3 + c]);
                    gxb[c] = sx * (b_y0[xp * 3 + c] - b_y0[xm * 3 + c]);
                }

                int idx6 = 0;
                for (int j = 0; j < 3; ++j) {
                    for (int k = j; k < 3; ++k) {
                        drow[x * 6 + idx6] = 0.5f * (
                            gya[j] * gyb[k] + gxa[j] * gxb[k] +
                            gyb[j] * gya[k] + gxb[j] * gxa[k]);
                        ++idx6;
                    }
                }
            }
        }
    });

    const int Hs = (H1 + 2) / 3;
    const int Ws = (W1 + 2) / 3;
    const size_t ns = size_t(Hs) * size_t(Ws);
    scratch2.resize(ns * 6u);
    const double tsize = std::max(4.5, 2.2 * r);
    gauss_reflect_strided<6>(co6.data(), scratch2.data(), H1, W1, 3, tsize, scratch1, ker, n_threads);

    proj6_sub.resize(ns * 6u);
    purity_sub.resize(ns);
    parallel_rows(Hs, n_threads, [&](int ys0, int ys1) {
        for (int ys = ys0; ys < ys1; ++ys) {
            for (int xs = 0; xs < Ws; ++xs) {
                const size_t si = size_t(ys) * size_t(Ws) + size_t(xs);
                const float* m6 = scratch2.data() + si * 6u;
                const double mat[3][3] = {
                    {double(m6[0]), double(m6[1]), double(m6[2])},
                    {double(m6[1]), double(m6[3]), double(m6[4])},
                    {double(m6[2]), double(m6[4]), double(m6[5])},
                };
                double vals[3]{}, top[3]{};
                sym_eigen3x3(mat, vals, top);
                const double l1 = std::max(0.0, vals[2]);
                const double l2 = std::max(0.0, vals[1]);
                purity_sub[si] = float(clamp_v((l1 - l2) / std::max(1e-11, l1), 0.0, 1.0));
                float* p6 = proj6_sub.data() + si * 6u;
                p6[0] = float(top[0] * top[0]);
                p6[1] = float(top[0] * top[1]);
                p6[2] = float(top[0] * top[2]);
                p6[3] = float(top[1] * top[1]);
                p6[4] = float(top[1] * top[2]);
                p6[5] = float(top[2] * top[2]);
            }
        }
    });
}

// Apply v_out = v_in - purity_chart * (P_chart * v_in) on grid (H, W) with scale (1 or 2)
inline void subtract_tangent_projection(
    const float* v_in, float* v_out, int H, int W, int scale,
    const float* proj6_sub, const float* purity_sub, int Hs, int Ws, int n_threads
) {
    const float inv_step = 1.0f / float(3 * scale);
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float sy = float(y) * inv_step;
            const float* __restrict srow = v_in + size_t(y) * size_t(W) * 3u;
            float* __restrict drow = v_out + size_t(y) * size_t(W) * 3u;
            for (int x = 0; x < W; ++x) {
                const float sx = float(x) * inv_step;
                float pur[1], p6[6];
                bilerp_replicate_pixel<1>(purity_sub, Hs, Ws, sy, sx, pur);
                bilerp_replicate_pixel<6>(proj6_sub, Hs, Ws, sy, sx, p6);
                const float v0 = srow[x * 3 + 0];
                const float v1 = srow[x * 3 + 1];
                const float v2 = srow[x * 3 + 2];
                const float pv0 = p6[0] * v0 + p6[1] * v1 + p6[2] * v2;
                const float pv1 = p6[1] * v0 + p6[3] * v1 + p6[4] * v2;
                const float pv2 = p6[2] * v0 + p6[4] * v1 + p6[5] * v2;
                const float pw = pur[0];
                drow[x * 3 + 0] = v0 - pw * pv0;
                drow[x * 3 + 1] = v1 - pw * pv1;
                drow[x * 3 + 2] = v2 - pw * pv2;
            }
        }
    });
}

// 4-phase 8-tap Lanczos4 weights for Q=4 upsampling (0.0, 0.25, 0.50, 0.75)
struct Lanczos4Phases {
    float w[4][8]{};
    Lanczos4Phases() noexcept {
        for (int p = 0; p < 4; ++p) {
            const double frac = 0.25 * double(p);
            if (frac <= 1e-12) {
                for (int k = 0; k < 8; ++k) w[p][k] = (k == 3) ? 1.0f : 0.0f;
                continue;
            }
            double wd[8]{}, sum = 0.0;
            for (int k = 0; k < 8; ++k) {
                const double d = frac - double(k - 3);
                if (std::fabs(d) < 1e-12) {
                    wd[k] = 1.0;
                } else if (std::fabs(d) >= 4.0) {
                    wd[k] = 0.0;
                } else {
                    const double pd = kPi * d;
                    const double pd4 = 0.25 * pd;
                    wd[k] = (std::sin(pd) * std::sin(pd4)) / (pd * pd4);
                }
                sum += wd[k];
            }
            for (int k = 0; k < 8; ++k) w[p][k] = float(wd[k] / sum);
        }
    }
};

inline const Lanczos4Phases& lanczos4_q4() noexcept {
    static const Lanczos4Phases lp{};
    return lp;
}

// Separable 4x Lanczos4 upsampling: exact match to cv2.remap(src, x*0.25, y*0.25, INTER_LANCZOS4, BORDER_REFLECT_101)
inline void upsample_lanczos4_q4_1ch(
    const float* src, int H1, int W1, std::vector<float>& dst_q,
    std::vector<float>& tmp_hwq, int n_threads
) {
    const int Hq = H1 * 4, Wq = W1 * 4;
    dst_q.resize(size_t(Hq) * size_t(Wq));
    tmp_hwq.resize(size_t(H1) * size_t(Wq));
    const auto& lp = lanczos4_q4();

    parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W1);
            float* __restrict trow = tmp_hwq.data() + size_t(y) * size_t(Wq);
            for (int xq = 0; xq < Wq; ++xq) {
                const int x0 = xq >> 2;
                const int ph = xq & 3;
                if (ph == 0) {
                    trow[xq] = srow[idx_reflect101(x0, W1)];
                } else {
                    const float* kw = lp.w[ph];
                    float acc = 0.0f;
                    if (x0 >= 3 && x0 + 4 < W1) {
                        for (int k = 0; k < 8; ++k) acc += kw[k] * srow[x0 + k - 3];
                    } else {
                        for (int k = 0; k < 8; ++k) acc += kw[k] * srow[idx_reflect101(x0 + k - 3, W1)];
                    }
                    trow[xq] = acc;
                }
            }
        }
    });

    parallel_rows(Hq, n_threads, [&](int yq0, int yq1) {
        for (int yq = yq0; yq < yq1; ++yq) {
            const int y0 = yq >> 2;
            const int ph = yq & 3;
            float* __restrict drow = dst_q.data() + size_t(yq) * size_t(Wq);
            if (ph == 0) {
                const float* __restrict srow = tmp_hwq.data() + size_t(idx_reflect101(y0, H1)) * size_t(Wq);
                std::memcpy(drow, srow, size_t(Wq) * sizeof(float));
            } else {
                const float* kw = lp.w[ph];
                const float* rows8[8];
                for (int k = 0; k < 8; ++k) {
                    rows8[k] = tmp_hwq.data() + size_t(idx_reflect101(y0 + k - 3, H1)) * size_t(Wq);
                }
                for (int xq = 0; xq < Wq; ++xq) {
                    float acc = 0.0f;
                    for (int k = 0; k < 8; ++k) acc += kw[k] * rows8[k][xq];
                    drow[xq] = acc;
                }
            }
        }
    });
}

// 9x9 morphological dilation on float map [H * W] via separable 1D max filters
inline void dilate_9x9(const float* src, float* dst, int H, int W, std::vector<float>& tmp, int n_threads) {
    tmp.resize(size_t(H) * size_t(W));
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W);
            float* __restrict trow = tmp.data() + size_t(y) * size_t(W);
            for (int x = 0; x < W; ++x) {
                const int x0 = std::max(0, x - 4);
                const int x1 = std::min(W - 1, x + 4);
                float mv = srow[x0];
                for (int xx = x0 + 1; xx <= x1; ++xx) mv = std::max(mv, srow[xx]);
                trow[x] = mv;
            }
        }
    });
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int r0 = std::max(0, y - 4);
            const int r1 = std::min(H - 1, y + 4);
            float* __restrict drow = dst + size_t(y) * size_t(W);
            std::memcpy(drow, tmp.data() + size_t(r0) * size_t(W), size_t(W) * sizeof(float));
            for (int r = r0 + 1; r <= r1; ++r) {
                const float* __restrict trow = tmp.data() + size_t(r) * size_t(W);
                for (int x = 0; x < W; ++x) drow[x] = std::max(drow[x], trow[x]);
            }
        }
    });
}

// SPD Cholesky solver for N x N system (N <= 8)
template <int N>
inline bool cholesky_factor(const double A[N][N], double L[N][N]) noexcept {
    std::memset(L, 0, sizeof(double) * N * N);
    const double diag_ref = std::max(1e-30, A[0][0]);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(s > 1e-13 * diag_ref)) return false;
                L[i][i] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    return true;
}

template <int N>
inline void cholesky_solve(const double L[N][N], const double b[N], double x[N]) noexcept {
    double y[N]{};
    for (int i = 0; i < N; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = N - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < N; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
}

struct HalfRegressionFit {
    double amp = 0.0;
    double old_amp = 0.0;
    double se = 0.0;
    int n_obs = 0;
};

// Regress [1, dx/L, dy/L, (dx/L)^2, (dy/L)^2, dx*dy/L^2, g_guide, template_r] on unbinned raw detector sites
inline bool regress_raw_rb_half(
    const RawRbSubgridBank& bank, int half_j, int ch,
    const float* master_hwc3, int Ho, int Wo, int scale,
    float x0, float y0, int kind_r, HalfRegressionFit& out_fit
) {
    if (half_j < 0 || half_j > 1 || (ch != 0 && ch != 2)) return false;
    const int rb_idx = (ch == 0) ? 0 : 1;
    const int kk = clamp_v(kind_r, 0, 2);
    const double r_w = kPeakRadii[size_t(kk)];
    const double rad = std::max(7.0, 4.5 * r_w);
    const double rad2 = rad * rad;
    const double sig_t = std::max(4.0, 2.6 * r_w);
    const double inv2_sigt2 = 0.5 / (sig_t * sig_t);
    const double inv2_rw2 = 0.5 / (r_w * r_w);
    const double L_poly = std::max(6.0, 3.5 * r_w);
    const double inv_L = 1.0 / L_poly;

    const int tx0 = clamp_v(int(std::floor((double(x0) - rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_x - 1);
    const int tx1 = clamp_v(int(std::floor((double(x0) + rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_x - 1);
    const int ty0 = clamp_v(int(std::floor((double(y0) - rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_y - 1);
    const int ty1 = clamp_v(int(std::floor((double(y0) + rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_y - 1);

    const auto& offs = bank.tile_offsets[size_t(half_j)][size_t(rb_idx)];
    const auto& samps = bank.samples[size_t(half_j)][size_t(rb_idx)];
    if (offs.empty() || samps.empty()) return false;

    struct LocalObs {
        double p[6];
        double g_raw;
        double c_prior;
        double tmpl;
        double val;
        double q;
    };

    std::vector<LocalObs> obs;
    obs.reserve(256u);

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const size_t tid = size_t(ty) * size_t(bank.nt_x) + size_t(tx);
            const uint32_t beg = offs[tid], end = offs[tid + 1u];
            for (uint32_t i = beg; i < end; ++i) {
                const RawRbSample& s = samps[i];
                const double dx = double(s.rx) - double(x0);
                const double dy = double(s.ry) - double(y0);
                const double d2 = dx * dx + dy * dy;
                if (d2 > rad2) continue;
                const double q = double(s.wt) * std::exp(-d2 * inv2_sigt2);
                if (!(q > 1e-10)) continue;

                float rgb_m[3];
                bilerp_replicate_pixel<3>(
                    master_hwc3, Ho, Wo,
                    s.ry * float(scale), s.rx * float(scale), rgb_m);

                const double ux = dx * inv_L;
                const double uy = dy * inv_L;
                LocalObs lo;
                lo.p[0] = 1.0;
                lo.p[1] = ux;
                lo.p[2] = uy;
                lo.p[3] = ux * ux;
                lo.p[4] = uy * uy;
                lo.p[5] = ux * uy;
                lo.g_raw = double(rgb_m[1]);
                lo.c_prior = double(rgb_m[ch]);
                lo.tmpl = std::exp(-d2 * inv2_rw2);
                lo.val = double(s.val);
                lo.q = q;
                obs.push_back(lo);
            }
        }
    }

    if (obs.size() < 16u) return false;

    // Step 1: Orthogonalize sampled green guide against [1, dx/L, dy/L, (dx/L)^2, (dy/L)^2, dx*dy/L^2]
    double Gp[6][6]{}, bp_g[6]{};
    double q_sum = 0.0;
    for (const auto& o : obs) {
        q_sum += o.q;
        for (int a = 0; a < 6; ++a) {
            const double qa = o.q * o.p[a];
            bp_g[a] += qa * o.g_raw;
            for (int b = a; b < 6; ++b) Gp[a][b] += qa * o.p[b];
        }
    }
    if (q_sum < 6.0) return false;
    for (int a = 0; a < 6; ++a) {
        Gp[a][a] += 1e-7 * q_sum;
        for (int b = 0; b < a; ++b) Gp[a][b] = Gp[b][a];
    }

    double Lp[6][6]{}, coeff_g[6]{};
    const bool ok6 = cholesky_factor<6>(Gp, Lp);
    if (ok6) cholesky_solve<6>(Lp, bp_g, coeff_g);

    double g_orth_sq = 0.0;
    for (auto& o : obs) {
        double gp = 0.0;
        if (ok6) {
            for (int a = 0; a < 6; ++a) gp += coeff_g[a] * o.p[a];
        }
        o.g_raw -= gp;
        g_orth_sq += o.q * o.g_raw * o.g_raw;
    }
    const double g_scale = 1.0 / std::max(2e-4, std::sqrt(g_orth_sq / q_sum));

    // Step 2: Regularized 8x8 Cholesky normal equations on [poly6, g_guide, template_r]
    double G8[8][8]{}, rhs_v[8]{}, rhs_old[8]{};
    for (const auto& o : obs) {
        const double xrow[8] = {
            o.p[0], o.p[1], o.p[2], o.p[3], o.p[4], o.p[5],
            o.g_raw * g_scale, o.tmpl
        };
        for (int a = 0; a < 8; ++a) {
            const double qa = o.q * xrow[a];
            rhs_v[a] += qa * o.val;
            rhs_old[a] += qa * o.c_prior;
            for (int b = a; b < 8; ++b) G8[a][b] += qa * xrow[b];
        }
    }
    if (G8[0][0] < 6.0) return false;

    G8[6][6] += 0.02 * G8[0][0];
    for (int a = 0; a < 8; ++a) {
        G8[a][a] += 1e-8 * G8[0][0];
        for (int b = 0; b < a; ++b) G8[a][b] = G8[b][a];
    }

    double L8[8][8]{};
    if (!cholesky_factor<8>(G8, L8)) return false;

    double beta_v[8]{}, beta_old[8]{}, e7[8]{0, 0, 0, 0, 0, 0, 0, 1.0}, inv_e7[8]{};
    cholesky_solve<8>(L8, rhs_v, beta_v);
    cholesky_solve<8>(L8, rhs_old, beta_old);
    cholesky_solve<8>(L8, e7, inv_e7);

    double sum_ell2 = 0.0, sum_ell2_e2 = 0.0, sum_q_e2 = 0.0;
    for (const auto& o : obs) {
        const double xrow[8] = {
            o.p[0], o.p[1], o.p[2], o.p[3], o.p[4], o.p[5],
            o.g_raw * g_scale, o.tmpl
        };
        double fit_v = 0.0, h_i = 0.0;
        for (int a = 0; a < 8; ++a) {
            fit_v += xrow[a] * beta_v[a];
            h_i += xrow[a] * inv_e7[a];
        }
        const double res = o.val - fit_v;
        const double ell = o.q * h_i;
        sum_ell2 += ell * ell;
        sum_ell2_e2 += (ell * res) * (ell * res);
        sum_q_e2 += o.q * res * res;
    }

    const double n_d = double(obs.size());
    const double dof_scale = n_d / std::max(4.0, n_d - 8.0);
    const double var_hc = dof_scale * sum_ell2_e2;
    const double s2_ols = sum_q_e2 / std::max(1e-12, q_sum * std::max(4.0, n_d - 8.0) / n_d);
    const double var_ols = s2_ols * sum_ell2;

    out_fit.amp = beta_v[7];
    out_fit.old_amp = beta_old[7];
    out_fit.se = std::sqrt(std::max({1e-12, var_hc, var_ols}));
    out_fit.n_obs = int(obs.size());
    return std::isfinite(out_fit.amp) && std::isfinite(out_fit.old_amp) && std::isfinite(out_fit.se);
}

// Reconstruct 1x RGB image from Q=4 subgrid (mass_q, signal_q) via normalized local-linear regression (sharp_physical::lattice)
inline void lattice_1x_from_subgrid(
    const float* mass_q, const float* sig_q, int H1, int W1, double sigma,
    std::vector<float>& out_hwc3, int n_threads
) {
    const int Hq = H1 * 4, Wq = W1 * 4;
    out_hwc3.assign(size_t(H1) * size_t(W1) * 3u, 0.0f);
    if (H1 <= 0 || W1 <= 0) return;

    const int rad = std::max(1, int(std::ceil(3.5 * sigma * 4.0)));
    const int klen = 2 * rad + 1;
    std::vector<float> kg(static_cast<size_t>(klen)), kt(static_cast<size_t>(klen)), ku(static_cast<size_t>(klen));
    for (int i = -rad; i <= rad; ++i) {
        const double pos = 0.25 * double(i);
        const double g = std::exp(-0.5 * (pos / sigma) * (pos / sigma));
        kg[size_t(i + rad)] = float(g);
        kt[size_t(i + rad)] = float(g * pos);
        ku[size_t(i + rad)] = float(g * pos * pos);
    }

    // Horizontal pass ONLY on 4x-strided columns xq = 4*x (1x native centres), storing [s, v, mx, cx, vx] per channel -> 6 scalars: s, mx, vx per ch & v, cx per ch -> 6*3 = 18? Simpler: 3 moments (g, t, u) of (m, z) -> 5 values per channel [mg, mt, mu, zg, zt] = 15 floats!
    constexpr int F = 15;
    std::vector<float> hbuf(size_t(Hq) * size_t(W1) * size_t(F), 0.0f);
    parallel_rows(Hq, n_threads, [&](int yq0, int yq1) {
        for (int yq = yq0; yq < yq1; ++yq) {
            const float* __restrict mrow = mass_q + size_t(yq) * size_t(Wq) * 3u;
            const float* __restrict zrow = sig_q + size_t(yq) * size_t(Wq) * 3u;
            float* __restrict drow = hbuf.data() + size_t(yq) * size_t(W1) * size_t(F);
            for (int x = 0; x < W1; ++x) {
                const int xq = x * 4;
                float acc[F]{};
                for (int k = -rad; k <= rad; ++k) {
                    const int xx = idx_reflect101(xq + k, Wq);
                    const float wg = kg[size_t(k + rad)];
                    const float wt = kt[size_t(k + rad)];
                    const float wu = ku[size_t(k + rad)];
                    const float* mp = mrow + size_t(xx) * 3u;
                    const float* zp = zrow + size_t(xx) * 3u;
                    for (int c = 0; c < 3; ++c) {
                        const float m = mp[c], z = zp[c];
                        acc[c * 5 + 0] += wg * m;
                        acc[c * 5 + 1] += wt * m;
                        acc[c * 5 + 2] += wu * m;
                        acc[c * 5 + 3] += wg * z;
                        acc[c * 5 + 4] += wt * z;
                    }
                }
                std::memcpy(drow + size_t(x) * size_t(F), acc, sizeof(acc));
            }
        }
    });

    const float reg_v = float(0.035 * sigma * sigma);
    parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int yq = y * 4;
            float* __restrict out_row = out_hwc3.data() + size_t(y) * size_t(W1) * 3u;
            for (int x = 0; x < W1; ++x) {
                float s_c[3]{}, mx_c[3]{}, my_c[3]{}, vx_c[3]{}, vy_c[3]{}, xy_c[3]{};
                float v_c[3]{}, zx_c[3]{}, zy_c[3]{};
                for (int k = -rad; k <= rad; ++k) {
                    const int yy = idx_reflect101(yq + k, Hq);
                    const float wg = kg[size_t(k + rad)];
                    const float wt = kt[size_t(k + rad)];
                    const float wu = ku[size_t(k + rad)];
                    const float* hp = hbuf.data() + (size_t(yy) * size_t(W1) + size_t(x)) * size_t(F);
                    for (int c = 0; c < 3; ++c) {
                        const float mg = hp[c * 5 + 0], mt = hp[c * 5 + 1], mu = hp[c * 5 + 2];
                        const float zg = hp[c * 5 + 3], zt = hp[c * 5 + 4];
                        s_c[c]  += wg * mg;
                        mx_c[c] += wg * mt;
                        my_c[c] += wt * mg;
                        vx_c[c] += wg * mu;
                        vy_c[c] += wu * mg;
                        xy_c[c] += wt * mt;
                        v_c[c]  += wg * zg;
                        zx_c[c] += wg * zt;
                        zy_c[c] += wt * zg;
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    const float den = std::max(1e-8f, s_c[c]);
                    const float mean = v_c[c] / den;
                    if (s_c[c] <= 0.025f) {
                        out_row[x * 3 + c] = mean;
                        continue;
                    }
                    const float mx = mx_c[c] / den;
                    const float my = my_c[c] / den;
                    const float cx = zx_c[c] / den - mean * mx;
                    const float cy = zy_c[c] / den - mean * my;
                    const float vx = vx_c[c] / den - mx * mx + reg_v;
                    const float vy = vy_c[c] / den - my * my + reg_v;
                    const float xy = xy_c[c] / den - mx * my;
                    const float det = std::max(1e-10f, vx * vy - xy * xy);
                    out_row[x * 3 + c] = mean - (mx * (vy * cx - xy * cy) + my * (vx * cy - xy * cx)) / det;
                }
            }
        }
    });
}

} // namespace detail

// Public access to precision_field::poly(z, r) for HWC3 or single-channel verification
inline void poly_surface_hwc3(
    const float* src_hwc3, float* dst_hwc3, int H, int W, double r, int n_threads = 1
) {
    std::vector<float> tg, td;
    detail::poly_reflect<3>(src_hwc3, dst_hwc3, H, W, r, tg, td, n_threads);
}

inline void poly_surface_hw1(
    const float* src_hw, float* dst_hw, int H, int W, double r, int n_threads = 1
) {
    std::vector<float> tg, td;
    detail::poly_reflect<1>(src_hw, dst_hw, H, W, r, tg, td, n_threads);
}

// 2-half entry point directly given (a, b). If mass_a_hw != nullptr, fold_a_hwc3 is normalized by max(1e-8, mass_a_hw).
inline ManifoldStats projected_background_twofold(
    float* master_hwc3, int Ho, int Wo, int scale,
    const float* fold_a_hwc3, const float* mass_a_hw,
    const float* fold_b_hwc3, const float* mass_b_hw,
    int H1, int W1, int n_threads = 1
) {
    ManifoldStats stats{};
    stats.scale = scale;
    if (!master_hwc3 || !fold_a_hwc3 || !fold_b_hwc3) return stats;
    if ((scale != 1 && scale != 2) || H1 < 8 || W1 < 8 || Ho != H1 * scale || Wo != W1 * scale) return stats;

    const size_t n1 = size_t(H1) * size_t(W1);
    const size_t n1_3 = n1 * 3u;
    const size_t no = size_t(Ho) * size_t(Wo);
    const size_t no_3 = no * 3u;

    std::vector<float> master_orig(master_hwc3, master_hwc3 + no_3);
    std::vector<float> a(n1_3), b(n1_3);
    detail::parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (size_t p = size_t(y0) * size_t(W1); p < size_t(y1) * size_t(W1); ++p) {
            const float inv_a = mass_a_hw ? (1.0f / std::max(1e-8f, mass_a_hw[p])) : 1.0f;
            const float inv_b = mass_b_hw ? (1.0f / std::max(1e-8f, mass_b_hw[p])) : 1.0f;
            for (int c = 0; c < 3; ++c) {
                a[p * 3u + c] = fold_a_hwc3[p * 3u + c] * inv_a;
                b[p * 3u + c] = fold_b_hwc3[p * 3u + c] * inv_b;
            }
        }
    });

    const int Hs = (H1 + 2) / 3;
    const int Ws = (W1 + 2) / 3;
    const int my = (H1 > 28) ? 12 : 0;
    const int mx = (W1 > 28) ? 12 : 0;

    std::vector<float> proj6_sub, purity_sub;
    std::vector<float> pa(n1_3), pb(n1_3), da(n1_3), db(n1_3), da0(n1_3), db0(n1_3);
    std::vector<float> diff2(n1_3), noise(n1_3), prod(n1_3), signal(n1_3), gain_1x(n1_3);
    std::vector<float> poly_x(no_3), du(no_3), orth(no_3), raw(no_3), poly_raw(no_3);
    std::vector<float> scratch1, scratch2, ker;
    std::vector<float> med_buf;

    for (size_t si = 0; si < detail::kManifoldRadii.size(); ++si) {
        const double r = detail::kManifoldRadii[si];
        detail::compute_cross_colour_tensor(
            a.data(), b.data(), H1, W1, r, proj6_sub, purity_sub, scratch1, scratch2, n_threads);

        detail::poly_reflect<3>(a.data(), pa.data(), H1, W1, r, scratch1, scratch2, n_threads);
        detail::poly_reflect<3>(b.data(), pb.data(), H1, W1, r, scratch1, scratch2, n_threads);
        for (size_t i = 0; i < n1_3; ++i) {
            da[i] = a[i] - pa[i];
            db[i] = b[i] - pb[i];
        }

        detail::subtract_tangent_projection(
            da.data(), da0.data(), H1, W1, 1, proj6_sub.data(), purity_sub.data(), Hs, Ws, n_threads);
        detail::subtract_tangent_projection(
            db.data(), db0.data(), H1, W1, 1, proj6_sub.data(), purity_sub.data(), Hs, Ws, n_threads);

        for (size_t i = 0; i < n1_3; ++i) {
            const float df = 0.5f * (da0[i] - db0[i]);
            diff2[i] = df * df;
            prod[i] = da0[i] * db0[i];
        }

        float med_diff2[3]{};
        const size_t n_int = size_t(H1 - 2 * my) * size_t(W1 - 2 * mx);
        for (int c = 0; c < 3; ++c) {
            med_buf.clear();
            med_buf.reserve(n_int);
            for (int y = my; y < H1 - my; ++y) {
                const float* row = diff2.data() + size_t(y) * size_t(W1) * 3u + c;
                for (int x = mx; x < W1 - mx; ++x) med_buf.push_back(row[x * 3]);
            }
            med_diff2[c] = detail::median_inplace(med_buf) / detail::kChi2Med;
        }

        detail::gauss_reflect<3>(diff2.data(), noise.data(), H1, W1, std::max(3.0, r), scratch1, ker, n_threads);
        for (size_t p = 0; p < n1; ++p) {
            for (int c = 0; c < 3; ++c) {
                noise[p * 3u + c] = 0.8f * noise[p * 3u + c] + 0.2f * med_diff2[c] + 1e-12f;
            }
        }

        detail::poly_reflect<3>(
            master_hwc3, poly_x.data(), Ho, Wo, r * double(scale), scratch1, scratch2, n_threads);
        for (size_t i = 0; i < no_3; ++i) du[i] = master_hwc3[i] - poly_x[i];
        detail::subtract_tangent_projection(
            du.data(), orth.data(), Ho, Wo, scale, proj6_sub.data(), purity_sub.data(), Hs, Ws, n_threads);

        detail::gauss_reflect<3>(prod.data(), signal.data(), H1, W1, std::max(1.0, 0.55 * r), scratch1, ker, n_threads);
        for (size_t i = 0; i < n1_3; ++i) signal[i] = std::max(0.0f, signal[i]);

        std::array<float, 3> rat{0.12f, 0.12f, 0.12f};
        for (int c = 0; c < 3; ++c) {
            med_buf.clear();
            med_buf.reserve(n_int);
            for (int y = my; y < H1 - my; ++y) {
                for (int x = mx; x < W1 - mx; ++x) {
                    const size_t i1 = (size_t(y) * size_t(W1) + size_t(x)) * 3u + size_t(c);
                    const float nv = noise[i1];
                    if ((signal[i1] / nv) < 0.40f) {
                        const size_t io = (size_t(y * scale) * size_t(Wo) + size_t(x * scale)) * 3u + size_t(c);
                        const float ob = orth[io];
                        med_buf.push_back((ob * ob) / nv);
                    }
                }
            }
            if (med_buf.size() > 64u) {
                rat[size_t(c)] = detail::median_inplace(med_buf) / detail::kChi2Med;
            }
            rat[size_t(c)] = detail::clamp_v(rat[size_t(c)], 0.035f, 0.90f);
        }

        for (size_t p = 0; p < n1; ++p) {
            for (int c = 0; c < 3; ++c) {
                const float rn = rat[size_t(c)] * noise[p * 3u + c];
                gain_1x[p * 3u + c] = rn / (rn + signal[p * 3u + c] + 1e-12f);
            }
        }

        double gain_sum[3]{};
        if (scale == 1) {
            for (size_t p = 0; p < no; ++p) {
                for (int c = 0; c < 3; ++c) {
                    const float g = gain_1x[p * 3u + c];
                    gain_sum[c] += double(g);
                    raw[p * 3u + c] = g * orth[p * 3u + c];
                }
            }
        } else {
            const float inv_sc = 1.0f / float(scale);
            detail::parallel_rows(Ho, n_threads, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    const float sy = float(y) * inv_sc;
                    for (int x = 0; x < Wo; ++x) {
                        const float sx = float(x) * inv_sc;
                        float g3[3];
                        detail::bilerp_replicate_pixel<3>(gain_1x.data(), H1, W1, sy, sx, g3);
                        const size_t io = (size_t(y) * size_t(Wo) + size_t(x)) * 3u;
                        raw[io + 0] = g3[0] * orth[io + 0];
                        raw[io + 1] = g3[1] * orth[io + 1];
                        raw[io + 2] = g3[2] * orth[io + 2];
                    }
                }
            });
            for (size_t p = 0; p < n1; ++p) {
                for (int c = 0; c < 3; ++c) gain_sum[c] += double(gain_1x[p * 3u + c]);
            }
        }

        // Re-project in-place via temporary du buffer and subtract DC-conserving high-pass update
        detail::subtract_tangent_projection(
            raw.data(), du.data(), Ho, Wo, scale, proj6_sub.data(), purity_sub.data(), Hs, Ws, n_threads);
        detail::poly_reflect<3>(
            du.data(), poly_raw.data(), Ho, Wo, r * double(scale), scratch1, scratch2, n_threads);

        for (size_t i = 0; i < no_3; ++i) {
            master_hwc3[i] -= (du[i] - poly_raw[i]);
        }

        double pur_sum = 0.0;
        for (float pv : purity_sub) pur_sum += double(pv);

        ManifoldScaleInfo& info = stats.scales[si];
        info.radius = float(r);
        info.ratio = rat;
        info.mean_purity = purity_sub.empty() ? 0.0f : float(pur_sum / double(purity_sub.size()));
        const double g_den = double(n1);
        info.mean_gain = {
            float(gain_sum[0] / g_den),
            float(gain_sum[1] / g_den),
            float(gain_sum[2] / g_den),
        };
    }

    double sq_d[3]{}, sum_d[3]{};
    for (size_t p = 0; p < no; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double d = double(master_hwc3[p * 3u + c]) - double(master_orig[p * 3u + c]);
            sq_d[c] += d * d;
            sum_d[c] += d;
        }
    }
    for (int c = 0; c < 3; ++c) {
        stats.rms_removed[size_t(c)] = std::sqrt(sq_d[c] / double(no));
        stats.mean_drift[size_t(c)] = sum_d[c] / double(no);
    }
    stats.applied = true;
    return stats;
}

// 4-fold entry point when >= 8 exposures are grouped into k % 4 (precision_field.py:projected_background)
inline ManifoldStats projected_background(
    float* master_hwc3, int Ho, int Wo, int scale,
    const float* folds_4_hwc3, const float* mass_4_hw,
    int H1, int W1, int n_threads = 1
) {
    ManifoldStats stats{};
    stats.scale = scale;
    if (!master_hwc3 || !folds_4_hwc3 || H1 < 8 || W1 < 8) return stats;

    const size_t n1 = size_t(H1) * size_t(W1);
    const size_t n1_3 = n1 * 3u;
    std::vector<float> sum_a(n1_3), sum_b(n1_3), mass_a(n1), mass_b(n1);

    const float* f0 = folds_4_hwc3 + 0u * n1_3;
    const float* f1 = folds_4_hwc3 + 1u * n1_3;
    const float* f2 = folds_4_hwc3 + 2u * n1_3;
    const float* f3 = folds_4_hwc3 + 3u * n1_3;

    detail::parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (size_t p = size_t(y0) * size_t(W1); p < size_t(y1) * size_t(W1); ++p) {
            for (int c = 0; c < 3; ++c) {
                sum_a[p * 3u + c] = f0[p * 3u + c] + f3[p * 3u + c];
                sum_b[p * 3u + c] = f1[p * 3u + c] + f2[p * 3u + c];
            }
            if (mass_4_hw) {
                mass_a[p] = mass_4_hw[0u * n1 + p] + mass_4_hw[3u * n1 + p];
                mass_b[p] = mass_4_hw[1u * n1 + p] + mass_4_hw[2u * n1 + p];
            } else {
                mass_a[p] = 2.0f;
                mass_b[p] = 2.0f;
            }
        }
    });

    return projected_background_twofold(
        master_hwc3, Ho, Wo, scale,
        sum_a.data(), mass_a.data(), sum_b.data(), mass_b.data(),
        H1, W1, n_threads);
}

// Build RawRbSubgridBank from rigid shifts (rx = c + shifts_dx[f], ry = r + shifts_dy[f])
inline RawRbSubgridBank build_raw_rb_subgrid_bank_rigid(
    int n_frames, const float* const* raw_frames,
    int H1, int W1, int band_origin_y,
    const uint8_t (&cfa6x6)[6][6],
    const float* shifts_dx, const float* shifts_dy,
    const float* frame_weights = nullptr,
    const float* sat_levels = nullptr,
    float default_sat = 0.985f,
    bool skip_frame0_anchor = true
) {
    RawRbSubgridBank bank{};
    if (n_frames <= 0 || !raw_frames || H1 <= 0 || W1 <= 0) return bank;

    bank.H1 = H1;
    bank.W1 = W1;
    bank.Hq = H1 * RawRbSubgridBank::kQ;
    bank.Wq = W1 * RawRbSubgridBank::kQ;
    bank.nt_y = (H1 + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    bank.nt_x = (W1 + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    const size_t n_tiles = size_t(bank.nt_y) * size_t(bank.nt_x);
    const size_t nq3 = size_t(bank.Hq) * size_t(bank.Wq) * 3u;

    for (int h = 0; h < 2; ++h) {
        bank.signal[size_t(h)].assign(nq3, 0.0f);
        bank.mass[size_t(h)].assign(nq3, 0.0f);
        for (int rb = 0; rb < 2; ++rb) {
            bank.tile_offsets[size_t(h)][size_t(rb)].assign(n_tiles + 1u, 0u);
        }
    }

    std::array<std::array<std::vector<uint32_t>, 2>, 2> counts;
    for (int h = 0; h < 2; ++h)
        for (int rb = 0; rb < 2; ++rb)
            counts[size_t(h)][size_t(rb)].assign(n_tiles, 0u);

    const int by6 = ((band_origin_y % 6) + 6) % 6;
    std::array<std::vector<float>, 2> cov_half = {
        std::vector<float>(size_t(H1) * size_t(W1), 0.0f),
        std::vector<float>(size_t(H1) * size_t(W1), 0.0f),
    };

    // Pass 1: Splat Q=4 subgrid and count per-16x16-tile R/B samples
    int comp_ord = 0;
    for (int f = 0; f < n_frames; ++f) {
        if (f == 0 && skip_frame0_anchor) continue;
        const float* rptr = raw_frames[f];
        if (!rptr) continue;
        const int half = comp_ord % 2;
        ++comp_ord;
        ++bank.fold_frame_counts[size_t(half)];

        const float dx = shifts_dx ? shifts_dx[f] : 0.0f;
        const float dy = shifts_dy ? shifts_dy[f] : 0.0f;
        const float fw = frame_weights ? frame_weights[f] : 1.0f;
        const float sat = sat_levels ? sat_levels[f] : default_sat;
        if (!(fw > 0.0f) || !std::isfinite(dx + dy)) continue;

        float* __restrict mf = bank.mass[size_t(half)].data();
        float* __restrict zf = bank.signal[size_t(half)].data();
        float* __restrict cf = cov_half[size_t(half)].data();

        for (int r = 0; r < H1; ++r) {
            const float ry = float(r) + dy;
            const int yy_q = int(std::rint(float(RawRbSubgridBank::kQ) * ry));
            if (unsigned(yy_q) >= unsigned(bank.Hq)) continue;
            const int iy1 = detail::clamp_v(int(std::rint(ry)), 0, H1 - 1);
            const int ty = detail::clamp_v(int(ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
            const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
            const float* __restrict rrow = rptr + size_t(r) * size_t(W1);

            for (int c = 0; c < W1; ++c) {
                const float v = rrow[c];
                if (!std::isfinite(v) || v <= -0.08f || v >= sat) continue;
                const float rx = float(c) + dx;
                const int xx_q = int(std::rint(float(RawRbSubgridBank::kQ) * rx));
                if (unsigned(xx_q) >= unsigned(bank.Wq)) continue;

                const uint8_t ch = rcfa[c % 6];
                if (ch > 2u) continue;

                const size_t qidx = (size_t(yy_q) * size_t(bank.Wq) + size_t(xx_q)) * 3u + size_t(ch);
                mf[qidx] += fw;
                zf[qidx] += fw * v;
                const int ix1 = detail::clamp_v(int(std::rint(rx)), 0, W1 - 1);
                cf[size_t(iy1) * size_t(W1) + size_t(ix1)] += fw;

                if (ch == 0u || ch == 2u) {
                    const int rb = (ch == 0u) ? 0 : 1;
                    const int tx = detail::clamp_v(int(rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                    ++counts[size_t(half)][size_t(rb)][size_t(ty) * size_t(bank.nt_x) + size_t(tx)];
                }
            }
        }
    }

    // Build CSR offsets and allocate compact sample vectors
    std::array<std::array<std::vector<uint32_t>, 2>, 2> cursor;
    for (int h = 0; h < 2; ++h) {
        for (int rb = 0; rb < 2; ++rb) {
            auto& off = bank.tile_offsets[size_t(h)][size_t(rb)];
            uint32_t sum = 0u;
            for (size_t t = 0; t < n_tiles; ++t) {
                off[t] = sum;
                sum += counts[size_t(h)][size_t(rb)][t];
            }
            off[n_tiles] = sum;
            bank.samples[size_t(h)][size_t(rb)].resize(size_t(sum));
            cursor[size_t(h)][size_t(rb)] = off;
        }
    }

    // Pass 2: Populate CSR R/B sample lists
    comp_ord = 0;
    for (int f = 0; f < n_frames; ++f) {
        if (f == 0 && skip_frame0_anchor) continue;
        const float* rptr = raw_frames[f];
        if (!rptr) continue;
        const int half = comp_ord % 2;
        ++comp_ord;

        const float dx = shifts_dx ? shifts_dx[f] : 0.0f;
        const float dy = shifts_dy ? shifts_dy[f] : 0.0f;
        const float fw = frame_weights ? frame_weights[f] : 1.0f;
        const float sat = sat_levels ? sat_levels[f] : default_sat;
        if (!(fw > 0.0f) || !std::isfinite(dx + dy)) continue;

        for (int r = 0; r < H1; ++r) {
            const float ry = float(r) + dy;
            const int yy_q = int(std::rint(float(RawRbSubgridBank::kQ) * ry));
            if (unsigned(yy_q) >= unsigned(bank.Hq)) continue;
            const int ty = detail::clamp_v(int(ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
            const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
            const float* __restrict rrow = rptr + size_t(r) * size_t(W1);

            for (int c = 0; c < W1; ++c) {
                const uint8_t ch = rcfa[c % 6];
                if (ch != 0u && ch != 2u) continue;
                const float v = rrow[c];
                if (!std::isfinite(v) || v <= -0.08f || v >= sat) continue;
                const float rx = float(c) + dx;
                const int xx_q = int(std::rint(float(RawRbSubgridBank::kQ) * rx));
                if (unsigned(xx_q) >= unsigned(bank.Wq)) continue;

                const int rb = (ch == 0u) ? 0 : 1;
                const int tx = detail::clamp_v(int(rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                const size_t tid = size_t(ty) * size_t(bank.nt_x) + size_t(tx);
                const uint32_t pos = cursor[size_t(half)][size_t(rb)][tid]++;
                bank.samples[size_t(half)][size_t(rb)][pos] = RawRbSample{rx, ry, v, fw};
            }
        }
    }

    bank.min_cov_1x.resize(size_t(H1) * size_t(W1));
    for (size_t i = 0; i < bank.min_cov_1x.size(); ++i) {
        bank.min_cov_1x[i] = std::min(cov_half[0][i], cov_half[1][i]);
    }
    return bank;
}

// Build RawRbSubgridBank from optical flows (band_fy, band_fx, band_mw) for nj_1x_debayer.hpp / heraw_sr2x.cpp
inline RawRbSubgridBank build_raw_rb_subgrid_bank(
    int sub_H1, int W1, int band_origin_y,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& raw_frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    const std::vector<int>* use_indices = nullptr,
    const std::vector<uint8_t>* dup_exposure = nullptr,
    const std::vector<std::vector<uint8_t>>* raw_censored = nullptr,
    const float* sat_levels = nullptr,
    float default_sat = 0.985f,
    const std::vector<float>* frame_rel_weights = nullptr,
    const float lca_coeffs[4] = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f,
    float grid_offset_1x = 0.0f,
    int win_y0 = 0, int win_h = -1, int win_x0 = 0, int win_w = -1,
    bool skip_frame0_anchor = true
) {
    RawRbSubgridBank bank{};
    if (sub_H1 <= 0 || W1 <= 0 || raw_frames.empty()) return bank;

    const int wy0 = detail::clamp_v(win_y0, 0, sub_H1);
    const int wx0 = detail::clamp_v(win_x0, 0, W1);
    const int th = (win_h < 0) ? (sub_H1 - wy0) : detail::clamp_v(win_h, 0, sub_H1 - wy0);
    const int tw = (win_w < 0) ? (W1 - wx0) : detail::clamp_v(win_w, 0, W1 - wx0);
    if (th <= 0 || tw <= 0) return bank;

    const int sub_Hh = sub_H1 / 2;
    const int Wh = W1 / 2;
    const size_t n1_band = size_t(sub_H1) * size_t(W1);
    const size_t nh_band = size_t(sub_Hh) * size_t(Wh);

    struct ActiveComp {
        int idx = 0;
        int half = 0;
        float sat = 0.985f;
        float rel_w = 1.0f;
        bool const_flow = true;
        float min_dy = 0.0f, max_dy = 0.0f;
        float min_dx = 0.0f, max_dx = 0.0f;
        bool unit_mw = true;
        float ois[4]{};
    };

    std::vector<int> frame_list;
    if (use_indices) {
        frame_list = *use_indices;
    } else {
        frame_list.resize(raw_frames.size());
        for (size_t j = 0; j < raw_frames.size(); ++j) frame_list[j] = int(j);
    }

    std::vector<ActiveComp> active;
    active.reserve(frame_list.size());
    int comp_ord = 0;
    for (int fidx : frame_list) {
        if (fidx < 0 || size_t(fidx) >= raw_frames.size()) continue;
        if (fidx == 0 && skip_frame0_anchor) continue;
        if (fidx > 0 && dup_exposure && size_t(fidx) < dup_exposure->size() && (*dup_exposure)[size_t(fidx)]) continue;
        if (raw_frames[size_t(fidx)].size() != n1_band) continue;

        ActiveComp ac{};
        ac.idx = fidx;
        ac.half = comp_ord % 2;
        ++comp_ord;
        ac.sat = sat_levels ? sat_levels[fidx] : default_sat;
        ac.rel_w = (frame_rel_weights && size_t(fidx) < frame_rel_weights->size())
            ? (*frame_rel_weights)[size_t(fidx)]
            : 1.0f;
        if (frame_ois_shifts && frame_ois_shifts->size() >= size_t(fidx + 1) * 4u) {
            for (int k = 0; k < 4; ++k) ac.ois[k] = (*frame_ois_shifts)[size_t(fidx) * 4u + size_t(k)];
        }
        if (fidx > 0 && size_t(fidx) < flows_fy.size() && size_t(fidx) < flows_fx.size() &&
            flows_fy[size_t(fidx)].size() == nh_band && flows_fx[size_t(fidx)].size() == nh_band && nh_band > 0u) {
            const float fy0 = 2.0f * flows_fy[size_t(fidx)][0];
            const float fx0 = 2.0f * flows_fx[size_t(fidx)][0];
            ac.min_dy = ac.max_dy = fy0;
            ac.min_dx = ac.max_dx = fx0;
            for (size_t i = 1; i < nh_band; ++i) {
                const float dy = 2.0f * flows_fy[size_t(fidx)][i];
                const float dx = 2.0f * flows_fx[size_t(fidx)][i];
                if (!std::isfinite(dy + dx)) continue;
                ac.min_dy = std::min(ac.min_dy, dy);
                ac.max_dy = std::max(ac.max_dy, dy);
                ac.min_dx = std::min(ac.min_dx, dx);
                ac.max_dx = std::max(ac.max_dx, dx);
            }
            ac.const_flow = (std::fabs(ac.max_dy - ac.min_dy) < 1e-6f &&
                             std::fabs(ac.max_dx - ac.min_dx) < 1e-6f);
        }
        if (fidx > 0 && size_t(fidx) < mw_half.size() && mw_half[size_t(fidx)].size() == nh_band) {
            for (float v : mw_half[size_t(fidx)]) {
                if (!(v >= 0.9999f)) { ac.unit_mw = false; break; }
            }
        }
        if (ac.rel_w > 0.0f) {
            ++bank.fold_frame_counts[size_t(ac.half)];
            active.push_back(ac);
        }
    }

    if (bank.fold_frame_counts[0] < 1 || bank.fold_frame_counts[1] < 1) return RawRbSubgridBank{};

    bank.H1 = th;
    bank.W1 = tw;
    bank.Hq = th * RawRbSubgridBank::kQ;
    bank.Wq = tw * RawRbSubgridBank::kQ;
    bank.nt_y = (th + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    bank.nt_x = (tw + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    const size_t n_tiles = size_t(bank.nt_y) * size_t(bank.nt_x);
    const size_t nq3 = size_t(bank.Hq) * size_t(bank.Wq) * 3u;

    for (int h = 0; h < 2; ++h) {
        bank.signal[size_t(h)].assign(nq3, 0.0f);
        bank.mass[size_t(h)].assign(nq3, 0.0f);
        for (int rb = 0; rb < 2; ++rb) {
            bank.tile_offsets[size_t(h)][size_t(rb)].assign(n_tiles + 1u, 0u);
        }
    }

    const float lca0 = lca_coeffs ? lca_coeffs[0] : 0.0f;
    const float lca1 = lca_coeffs ? lca_coeffs[1] : 0.0f;
    const float lca2 = lca_coeffs ? lca_coeffs[2] : 0.0f;
    const float lca3 = lca_coeffs ? lca_coeffs[3] : 0.0f;
    const bool has_lca = (std::fabs(lca0) + std::fabs(lca1) + std::fabs(lca2) + std::fabs(lca3)) > 1e-8f;
    const float opt_r_max_1x = (inv_opt_r_1x > 1e-8f)
        ? (1.0f / inv_opt_r_1x)
        : (0.5f * float(std::max(sub_H1, W1)));
    const float max_lca_px = has_lca
        ? (opt_r_max_1x *
           std::max(std::fabs(lca0) + 2.0f * std::fabs(lca1), std::fabs(lca2) + 2.0f * std::fabs(lca3)))
        : 0.0f;

    auto bilerp_half = [&](const float* p, float hy, float hx) noexcept -> float {
        if (sub_Hh <= 0 || Wh <= 0) return 1.0f;
        float out1[1];
        detail::bilerp_replicate_pixel<1>(p, sub_Hh, Wh, hy, hx, out1);
        return out1[0];
    };

    auto invert_flow_px = [&](int fidx, float sr, float sc_x, float& yb, float& xb) noexcept {
        yb = sr; xb = sc_x;
        if (fidx <= 0 || sub_Hh <= 0 || Wh <= 0) return;
        const float* py = flows_fy[size_t(fidx)].data();
        const float* px = flows_fx[size_t(fidx)].data();
        for (int k = 0; k < 5; ++k) {
            float dy1[1], dx1[1];
            detail::bilerp_replicate_pixel<1>(py, sub_Hh, Wh, 0.5f * yb, 0.5f * xb, dy1);
            detail::bilerp_replicate_pixel<1>(px, sub_Hh, Wh, 0.5f * yb, 0.5f * xb, dx1);
            yb = sr - 2.0f * dy1[0];
            xb = sc_x - 2.0f * dx1[0];
        }
    };

    std::array<std::array<std::vector<RawRbSample>, 2>, 2> temp_rb;
    for (int h = 0; h < 2; ++h)
        for (int rb = 0; rb < 2; ++rb)
            temp_rb[size_t(h)][size_t(rb)].reserve(size_t(th) * size_t(tw) * size_t(bank.fold_frame_counts[size_t(h)]) / 3u + 64u);

    std::array<std::array<std::vector<uint32_t>, 2>, 2> counts;
    for (int h = 0; h < 2; ++h)
        for (int rb = 0; rb < 2; ++rb)
            counts[size_t(h)][size_t(rb)].assign(n_tiles, 0u);

    std::array<std::vector<float>, 2> cov_half = {
        std::vector<float>(size_t(th) * size_t(tw), 0.0f),
        std::vector<float>(size_t(th) * size_t(tw), 0.0f),
    };
    const int by6 = ((band_origin_y % 6) + 6) % 6;

    for (const auto& ac : active) {
        const float max_ois = std::max({
            std::fabs(ac.ois[0]), std::fabs(ac.ois[1]),
            std::fabs(ac.ois[2]), std::fabs(ac.ois[3])
        });
        const int r_beg = std::max(0, int(std::floor(float(wy0) + ac.min_dy - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2);
        const int r_end = std::min(sub_H1, int(std::ceil(float(wy0 + th) + ac.max_dy + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2);
        const int c_beg = std::max(0, int(std::floor(float(wx0) + ac.min_dx - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2);
        const int c_end = std::min(W1, int(std::ceil(float(wx0 + tw) + ac.max_dx + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2);
        if (r_beg >= r_end || c_beg >= c_end) continue;

        const float* __restrict rframe = raw_frames[size_t(ac.idx)].data();
        const uint8_t* __restrict cptr = (raw_censored && size_t(ac.idx) < raw_censored->size() &&
                                          (*raw_censored)[size_t(ac.idx)].size() == n1_band)
            ? (*raw_censored)[size_t(ac.idx)].data()
            : nullptr;
        const float* __restrict mwp = (ac.idx > 0 && !ac.unit_mw) ? mw_half[size_t(ac.idx)].data() : nullptr;
        float* __restrict mf = bank.mass[size_t(ac.half)].data();
        float* __restrict zf = bank.signal[size_t(ac.half)].data();
        float* __restrict cf = cov_half[size_t(ac.half)].data();
        const bool has_ois_f = (max_ois > 1e-8f);

        for (int r = r_beg; r < r_end; ++r) {
            const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
            const size_t row_off = size_t(r) * size_t(W1);
            for (int c = c_beg; c < c_end; ++c) {
                const size_t pidx = row_off + size_t(c);
                if (cptr && cptr[pidx]) continue;
                const float v = rframe[pidx];
                if (!std::isfinite(v) || v <= -0.08f || v >= ac.sat) continue;

                float yb = float(r), xb = float(c);
                if (ac.idx > 0 && nh_band > 0u && size_t(ac.idx) < flows_fy.size() &&
                    flows_fy[size_t(ac.idx)].size() == nh_band) {
                    if (ac.const_flow) {
                        yb = float(r) - ac.min_dy;
                        xb = float(c) - ac.min_dx;
                    } else {
                        invert_flow_px(ac.idx, float(r), float(c), yb, xb);
                    }
                    if (yb < -1.0f || yb > float(sub_H1) + 1.0f || xb < -1.0f || xb > float(W1) + 1.0f) continue;
                }

                float w = ac.rel_w;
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
                    ry -= lca_dy + ac.ois[b_idx * 2];
                    rx -= lca_dx + ac.ois[b_idx * 2 + 1];
                }
                ry -= grid_offset_1x + float(wy0);
                rx -= grid_offset_1x + float(wx0);

                const int yy_q = int(std::rint(float(RawRbSubgridBank::kQ) * ry));
                const int xx_q = int(std::rint(float(RawRbSubgridBank::kQ) * rx));
                if (unsigned(yy_q) >= unsigned(bank.Hq) || unsigned(xx_q) >= unsigned(bank.Wq)) continue;

                const size_t qidx = (size_t(yy_q) * size_t(bank.Wq) + size_t(xx_q)) * 3u + size_t(ch);
                mf[qidx] += w;
                zf[qidx] += w * v;
                const int iy1 = detail::clamp_v(int(std::rint(ry)), 0, th - 1);
                const int ix1 = detail::clamp_v(int(std::rint(rx)), 0, tw - 1);
                cf[size_t(iy1) * size_t(tw) + size_t(ix1)] += w;

                if (ch == 0u || ch == 2u) {
                    const int rb = (ch == 0u) ? 0 : 1;
                    const int ty = detail::clamp_v(int(ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
                    const int tx = detail::clamp_v(int(rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                    ++counts[size_t(ac.half)][size_t(rb)][size_t(ty) * size_t(bank.nt_x) + size_t(tx)];
                    temp_rb[size_t(ac.half)][size_t(rb)].push_back(RawRbSample{rx, ry, v, w});
                }
            }
        }
    }

    for (int h = 0; h < 2; ++h) {
        for (int rb = 0; rb < 2; ++rb) {
            auto& off = bank.tile_offsets[size_t(h)][size_t(rb)];
            uint32_t sum = 0u;
            for (size_t t = 0; t < n_tiles; ++t) {
                off[t] = sum;
                sum += counts[size_t(h)][size_t(rb)][t];
            }
            off[n_tiles] = sum;
            auto& dst_s = bank.samples[size_t(h)][size_t(rb)];
            dst_s.resize(size_t(sum));
            std::vector<uint32_t> cur = off;
            for (const auto& s : temp_rb[size_t(h)][size_t(rb)]) {
                const int ty = detail::clamp_v(int(s.ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
                const int tx = detail::clamp_v(int(s.rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                const size_t tid = size_t(ty) * size_t(bank.nt_x) + size_t(tx);
                dst_s[cur[tid]++] = s;
            }
        }
    }

    bank.min_cov_1x.resize(size_t(th) * size_t(tw));
    for (size_t i = 0; i < bank.min_cov_1x.size(); ++i) {
        bank.min_cov_1x[i] = std::min(cov_half[0][i], cov_half[1][i]);
    }
    return bank;
}

inline void synthesize_twofold_rgb_1x_from_bank(
    const RawRbSubgridBank& bank,
    std::vector<float>& shot_a_hwc3,
    std::vector<float>& shot_b_hwc3,
    int n_threads = 1
) {
    if (bank.H1 <= 0 || bank.W1 <= 0) return;
    detail::lattice_1x_from_subgrid(
        bank.mass[0].data(), bank.signal[0].data(), bank.H1, bank.W1, 0.75, shot_a_hwc3, n_threads);
    detail::lattice_1x_from_subgrid(
        bank.mass[1].data(), bank.signal[1].data(), bank.H1, bank.W1, 0.75, shot_b_hwc3, n_threads);
}

namespace raw_peaks {

inline std::vector<RawPeakEvent> search_twofold(
    const float* shot_a_hwc3, const float* shot_b_hwc3,
    const float* valid_cov_1x,
    int scale, const float* master_hwc3,
    const RawRbSubgridBank& bank, int ch, int n_threads = 1
) {
    (void)scale;
    (void)master_hwc3;
    std::vector<RawPeakEvent> events;
    if ((ch != 0 && ch != 2) || bank.H1 < 24 || bank.W1 < 24) return events;

    const int H1 = bank.H1, W1 = bank.W1;
    const int Hq = bank.Hq, Wq = bank.Wq;
    const int Hh2 = H1 * 2, Wh2 = W1 * 2;
    if (Hh2 <= 44 || Wh2 <= 44) return events;

    std::vector<float> synth_a, synth_b;
    if (!shot_a_hwc3 || !shot_b_hwc3) {
        synthesize_twofold_rgb_1x_from_bank(bank, synth_a, synth_b, n_threads);
        if (!shot_a_hwc3) shot_a_hwc3 = synth_a.data();
        if (!shot_b_hwc3) shot_b_hwc3 = synth_b.data();
    }

    const size_t n1 = size_t(H1) * size_t(W1);
    const size_t n1_3 = n1 * 3u;
    const float* shots[2] = {shot_a_hwc3, shot_b_hwc3};

    std::vector<float> b13(n1_3), b48(n1_3), scratch, ker;
    std::array<std::vector<float>, 2> gg{std::vector<float>(n1), std::vector<float>(n1)};
    std::array<std::vector<float>, 2> cc{std::vector<float>(n1), std::vector<float>(n1)};
    for (int j = 0; j < 2; ++j) {
        detail::gauss_reflect<3>(shots[j], b13.data(), H1, W1, 1.3, scratch, ker, n_threads);
        detail::gauss_reflect<3>(shots[j], b48.data(), H1, W1, 4.8, scratch, ker, n_threads);
        for (size_t p = 0; p < n1; ++p) {
            gg[size_t(j)][p] = b13[p * 3u + 1u] - b48[p * 3u + 1u];
            cc[size_t(j)][p] = b13[p * 3u + size_t(ch)] - b48[p * 3u + size_t(ch)];
        }
    }

    std::vector<float> cross_in(n1 * 3u), cross_sm(n1 * 3u), beta_1x(n1);
    for (size_t p = 0; p < n1; ++p) {
        cross_in[p * 3u + 0u] = 0.5f * (gg[0][p] * cc[1][p] + gg[1][p] * cc[0][p]);
        cross_in[p * 3u + 1u] = gg[0][p] * gg[1][p];
        const float dg = gg[0][p] - gg[1][p];
        cross_in[p * 3u + 2u] = dg * dg;
    }
    detail::gauss_reflect<3>(cross_in.data(), cross_sm.data(), H1, W1, 8.0, scratch, ker, n_threads);
    for (size_t p = 0; p < n1; ++p) {
        const float num = cross_sm[p * 3u + 0u];
        const float den = std::max(1e-9f, cross_sm[p * 3u + 1u] + 0.15f * cross_sm[p * 3u + 2u] + 1e-7f);
        beta_1x[p] = detail::clamp_v(num / den, -2.5f, 2.5f);
    }

    // Interleaved [res, mass] per half on Q=4 grid -> single strided Gaussian pass blurs both simultaneously
    const size_t nq = size_t(Hq) * size_t(Wq);
    std::array<std::vector<float>, 2> rm_q{
        std::vector<float>(nq * 2u, 0.0f),
        std::vector<float>(nq * 2u, 0.0f)
    };
    std::vector<float> g_1x(n1), g_lp(n1), c_1x(n1), level_1x(n1), guide_q;

    for (int j = 0; j < 2; ++j) {
        for (size_t p = 0; p < n1; ++p) {
            g_1x[p] = shots[j][p * 3u + 1u];
            c_1x[p] = shots[j][p * 3u + size_t(ch)];
        }
        detail::gauss_reflect<1>(g_1x.data(), g_lp.data(), H1, W1, 5.0, scratch, ker, n_threads);
        for (size_t p = 0; p < n1; ++p) g_1x[p] -= g_lp[p];
        detail::upsample_lanczos4_q4_1ch(g_1x.data(), H1, W1, guide_q, scratch, n_threads);
        detail::gauss_reflect<1>(c_1x.data(), level_1x.data(), H1, W1, 5.0, scratch, ker, n_threads);

        const float* __restrict mq = bank.mass[size_t(j)].data();
        const float* __restrict zq = bank.signal[size_t(j)].data();
        float* __restrict dst_rm = rm_q[size_t(j)].data();

        detail::parallel_rows(Hq, n_threads, [&](int yq0, int yq1) {
            for (int yq = yq0; yq < yq1; ++yq) {
                const float sy = 0.25f * float(yq);
                for (int xq = 0; xq < Wq; ++xq) {
                    const size_t qi = size_t(yq) * size_t(Wq) + size_t(xq);
                    const float m = mq[qi * 3u + size_t(ch)];
                    if (m <= 0.0f) continue;
                    const float sx = 0.25f * float(xq);
                    float b_val[1], l_val[1];
                    detail::bilerp_replicate_pixel<1>(beta_1x.data(), H1, W1, sy, sx, b_val);
                    detail::bilerp_replicate_pixel<1>(level_1x.data(), H1, W1, sy, sx, l_val);
                    const float mu = l_val[0] + b_val[0] * guide_q[qi];
                    dst_rm[qi * 2u + 0u] = zq[qi * 3u + size_t(ch)] - m * mu;
                    dst_rm[qi * 2u + 1u] = m;
                }
            }
        });
    }

    const size_t nh2 = size_t(Hh2) * size_t(Wh2);
    std::vector<float> pwr(nh2, 0.0f), null_pwr(nh2, 0.0f), sign_map(nh2, 0.0f);
    std::vector<uint8_t> kind_map(nh2, 0u);
    std::vector<float> s1(nh2 * 2u), s2(nh2 * 2u), s3(nh2 * 2u);
    std::array<std::vector<float>, 2> resp{std::vector<float>(nh2), std::vector<float>(nh2)};
    std::array<std::vector<float>, 2> m1_half{std::vector<float>(nh2), std::vector<float>(nh2)};
    std::vector<float> inv_m(nh2), half_w2(nh2), var_sm(nh2), med_buf;

    const int my2 = (Hh2 > 56) ? 24 : 0;
    const int mx2 = (Wh2 > 56) ? 24 : 0;

    for (size_t ki = 0; ki < detail::kPeakRadii.size(); ++ki) {
        const double r = detail::kPeakRadii[ki];
        for (int j = 0; j < 2; ++j) {
            detail::gauss_reflect_strided<2>(rm_q[size_t(j)].data(), s1.data(), Hq, Wq, 2, 4.0 * r, scratch, ker, n_threads);
            detail::gauss_reflect_strided<2>(rm_q[size_t(j)].data(), s2.data(), Hq, Wq, 2, 8.0 * r, scratch, ker, n_threads);
            detail::gauss_reflect_strided<2>(rm_q[size_t(j)].data(), s3.data(), Hq, Wq, 2, 12.0 * r, scratch, ker, n_threads);
            for (size_t i = 0; i < nh2; ++i) {
                const float m_a = s1[i * 2u + 1u];
                const float m_b = s2[i * 2u + 1u];
                const float m_c = s3[i * 2u + 1u];
                m1_half[size_t(j)][i] = m_a;
                const float v1 = s1[i * 2u + 0u] / std::max(1e-5f, m_a);
                const float v2 = s2[i * 2u + 0u] / std::max(1e-5f, m_b);
                const float v3 = s3[i * 2u + 0u] / std::max(1e-5f, m_c);
                resp[size_t(j)][i] = v1 - 1.6f * v2 + 0.6f * v3;
            }
        }

        // Calibrate local inverse-mass noise scaling so sparse 2x2 CFA gaps never produce fake SNR spikes
        med_buf.clear();
        med_buf.reserve(size_t(Hh2 - 2 * my2) * size_t(Wh2 - 2 * mx2));
        for (int y = my2; y < Hh2 - my2; ++y) {
            for (int x = mx2; x < Wh2 - mx2; ++x) {
                const size_t i = size_t(y) * size_t(Wh2) + size_t(x);
                med_buf.push_back(0.5f * (m1_half[0][i] + m1_half[1][i]));
            }
        }
        const float m_typ = std::max(1e-4f, detail::median_inplace(med_buf));
        const float m_floor = 0.12f * m_typ;
        const float m_gate = 0.15f * m_typ;

        med_buf.clear();
        for (size_t i = 0; i < nh2; ++i) {
            const float im = 0.5f * m_typ * (
                1.0f / std::max(m_floor, m1_half[0][i]) +
                1.0f / std::max(m_floor, m1_half[1][i]));
            inv_m[i] = im;
            const float hf = 0.5f * (resp[0][i] - resp[1][i]);
            const float hw = hf / std::sqrt(im);
            half_w2[i] = hw * hw;
        }
        for (int y = my2; y < Hh2 - my2; ++y) {
            for (int x = mx2; x < Wh2 - mx2; ++x) {
                med_buf.push_back(std::sqrt(half_w2[size_t(y) * size_t(Wh2) + size_t(x)]));
            }
        }
        const float med_sd = detail::median_inplace(med_buf) / detail::kNormMad;
        detail::gauss_reflect<1>(half_w2.data(), var_sm.data(), Hh2, Wh2, 22.0, scratch, ker, n_threads);

        for (size_t i = 0; i < nh2; ++i) {
            if (std::min(m1_half[0][i], m1_half[1][i]) < m_gate) continue;
            const float avg = 0.5f * (resp[0][i] + resp[1][i]);
            const float hf = 0.5f * (resp[0][i] - resp[1][i]);
            const float var = (0.58f * med_sd * med_sd + 0.42f * var_sm[i]) * inv_m[i] + 1e-12f;
            const float inv_sd = 1.0f / std::sqrt(var);
            float sc = std::fabs(avg) * inv_sd;
            sc /= std::sqrt(1.0f + std::max(0.0f, (hf * hf) / var - 4.0f) * 0.20f);
            const float n_sc = std::fabs(hf) * inv_sd;
            if (n_sc > null_pwr[i]) null_pwr[i] = n_sc;
            if (sc > pwr[i]) {
                pwr[i] = sc;
                kind_map[i] = uint8_t(ki);
                sign_map[i] = (avg >= 0.0f) ? 1.0f : -1.0f;
            }
        }
    }

    const float* cov_src = valid_cov_1x ? valid_cov_1x : (bank.min_cov_1x.empty() ? nullptr : bank.min_cov_1x.data());
    std::vector<float> cov_bin(n1, 1.0f);
    if (cov_src) {
        for (size_t p = 0; p < n1; ++p) cov_bin[p] = (cov_src[p] > 0.05f) ? 1.0f : 0.0f;
    }

    std::vector<float> dil_pwr(nh2), dil_null(nh2);
    detail::dilate_9x9(pwr.data(), dil_pwr.data(), Hh2, Wh2, scratch, n_threads);
    detail::dilate_9x9(null_pwr.data(), dil_null.data(), Hh2, Wh2, scratch, n_threads);

    float max_null_s = 3.5f;
    for (int iy = 22; iy < Hh2 - 22; ++iy) {
        const float sy = 0.5f * float(iy);
        for (int ix = 22; ix < Wh2 - 22; ++ix) {
            const size_t idx = size_t(iy) * size_t(Wh2) + size_t(ix);
            if (null_pwr[idx] < dil_null[idx] || null_pwr[idx] <= 0.0f) continue;
            float cv[1];
            detail::bilerp_replicate_pixel<1>(cov_bin.data(), H1, W1, sy, 0.5f * float(ix), cv);
            if (cv[0] > 0.75f) max_null_s = std::max(max_null_s, null_pwr[idx]);
        }
    }

    auto subpx_off = [](float v0, float vm, float vp) noexcept -> float {
        const float denom = std::min(-1e-4f, vm + vp - 2.0f * v0);
        return detail::clamp_v(0.5f * (vm - vp) / denom, -0.48f, 0.48f);
    };

    for (int iy = 22; iy < Hh2 - 22; ++iy) {
        const float sy = 0.5f * float(iy);
        for (int ix = 22; ix < Wh2 - 22; ++ix) {
            const size_t idx = size_t(iy) * size_t(Wh2) + size_t(ix);
            const float s = pwr[idx];
            if (s <= 2.65f || s < dil_pwr[idx]) continue;
            float cv[1];
            detail::bilerp_replicate_pixel<1>(cov_bin.data(), H1, W1, sy, 0.5f * float(ix), cv);
            if (cv[0] <= 0.75f) continue;

            const double prob = detail::expit(0.4 * double(s) * double(s) - 5.4);
            if (prob < 0.10) continue;

            const float ox = subpx_off(s, pwr[idx - 1u], pwr[idx + 1u]);
            const float oy = subpx_off(s, pwr[idx - size_t(Wh2)], pwr[idx + size_t(Wh2)]);

            events.push_back(RawPeakEvent{
                0.5f * (float(ix) + ox),
                0.5f * (float(iy) + oy),
                int(kind_map[idx]),
                sign_map[idx],
                float(prob),
                s,
                max_null_s
            });
        }
    }
    return events;
}

inline std::vector<RawPeakEvent> search(
    const float* folds_4_hwc3, const float* mass_4_hw,
    int scale, const float* master_hwc3,
    const RawRbSubgridBank& bank, int ch, int n_threads = 1
) {
    if (!folds_4_hwc3 || bank.H1 <= 0 || bank.W1 <= 0) return {};
    const size_t n1 = size_t(bank.H1) * size_t(bank.W1);
    const size_t n1_3 = n1 * 3u;
    std::vector<float> shot_a(n1_3), shot_b(n1_3), min_cov(n1, 1.0f);

    const float* f0 = folds_4_hwc3 + 0u * n1_3;
    const float* f1 = folds_4_hwc3 + 1u * n1_3;
    const float* f2 = folds_4_hwc3 + 2u * n1_3;
    const float* f3 = folds_4_hwc3 + 3u * n1_3;

    for (size_t p = 0; p < n1; ++p) {
        float da = 2.0f, db = 2.0f;
        if (mass_4_hw) {
            const float m0 = mass_4_hw[0u * n1 + p];
            const float m1 = mass_4_hw[1u * n1 + p];
            const float m2 = mass_4_hw[2u * n1 + p];
            const float m3 = mass_4_hw[3u * n1 + p];
            da = std::max(1e-8f, m0 + m3);
            db = std::max(1e-8f, m1 + m2);
            min_cov[p] = std::min({m0, m1, m2, m3});
        }
        for (int c = 0; c < 3; ++c) {
            shot_a[p * 3u + c] = (f0[p * 3u + c] + f3[p * 3u + c]) / da;
            shot_b[p * 3u + c] = (f1[p * 3u + c] + f2[p * 3u + c]) / db;
        }
    }
    return search_twofold(
        shot_a.data(), shot_b.data(), min_cov.data(), scale, master_hwc3, bank, ch, n_threads);
}

} // namespace raw_peaks

// De-biased raw-site regression & zero-DC synthesis onto master_hwc3[..., ch] (posterior_detail.py)
inline RawRbPeakStats restore_raw_rb_peaks(
    float* master_hwc3, int Ho, int Wo, int scale,
    const RawRbSubgridBank& bank,
    const float* shot_a_hwc3 = nullptr,
    const float* shot_b_hwc3 = nullptr,
    const float* valid_cov_1x = nullptr,
    const float* pre_manifold_master_hwc3 = nullptr,
    int n_threads = 1
) {
    RawRbPeakStats stats{};
    if (!master_hwc3 || (scale != 1 && scale != 2) || bank.H1 < 24 || bank.W1 < 24) return stats;
    if (Ho != bank.H1 * scale || Wo != bank.W1 * scale) return stats;

    std::vector<float> synth_a, synth_b;
    if (!shot_a_hwc3 || !shot_b_hwc3) {
        synthesize_twofold_rgb_1x_from_bank(bank, synth_a, synth_b, n_threads);
        if (!shot_a_hwc3) shot_a_hwc3 = synth_a.data();
        if (!shot_b_hwc3) shot_b_hwc3 = synth_b.data();
    }

    const size_t no = size_t(Ho) * size_t(Wo);
    const std::vector<float> master_in(master_hwc3, master_hwc3 + no * 3u);

    std::vector<float> rem_sq, removed_var, scratch, ker;
    if (pre_manifold_master_hwc3) {
        rem_sq.resize(no * 3u);
        removed_var.resize(no * 3u);
        for (size_t i = 0; i < no * 3u; ++i) {
            const float d = pre_manifold_master_hwc3[i] - master_in[i];
            rem_sq[i] = d * d;
        }
        detail::gauss_reflect<3>(
            rem_sq.data(), removed_var.data(), Ho, Wo, 6.0 * double(scale), scratch, ker, n_threads);
    }

    const int rad_splat = 9 * scale;
    std::vector<float> field(no), norm(no), cert_map(no), delta(no), prop_sq(no), prop_var(no), pedestal(no);

    for (int ch : {0, 2}) {
        RbChannelPeakStats& cst = (ch == 0) ? stats.r : stats.b;
        const std::vector<RawPeakEvent> events = raw_peaks::search_twofold(
            shot_a_hwc3, shot_b_hwc3, valid_cov_1x, scale, master_in.data(), bank, ch, n_threads);
        cst.candidates = events.size();
        if (events.empty()) continue;
        cst.max_null_score = double(events[0].max_null_s);

        std::fill(field.begin(), field.end(), 0.0f);
        std::fill(norm.begin(), norm.end(), 0.0f);
        std::fill(cert_map.begin(), cert_map.end(), 0.0f);

        for (const auto& ev : events) {
            detail::HalfRegressionFit fit0{}, fit1{};
            if (!detail::regress_raw_rb_half(bank, 0, ch, master_in.data(), Ho, Wo, scale, ev.x0, ev.y0, ev.kind_r, fit0)) continue;
            if (!detail::regress_raw_rb_half(bank, 1, ch, master_in.data(), Ho, Wo, scale, ev.x0, ev.y0, ev.kind_r, fit1)) continue;

            const double sg = double(ev.sign);
            const double s_a0 = fit0.amp * sg;
            const double s_a1 = fit1.amp * sg;
            if (!(s_a0 > 0.0 && s_a1 > 0.0)) continue;

            const double t0 = s_a0 / fit0.se;
            const double t1 = s_a1 / fit1.se;
            const double var_sum = fit0.se * fit0.se + fit1.se * fit1.se;
            const double z_joint = (s_a0 + s_a1) / std::sqrt(var_sum);
            const double z_comb = 0.5 * (double(ev.score) + z_joint);
            const double z_thr = std::max(4.92, 1.06 * double(ev.max_null_s));

            if (std::min(t0, t1) < 2.70 || ev.score < 4.35f || z_joint < 4.65 || z_comb < z_thr) continue;

            // Winner's-curse de-biasing: sign * sqrt(max(0, a_0 * a_1 - (se_0^2 + se_1^2)))
            const double a_prod_debiased = std::max(0.0, fit0.amp * fit1.amp - var_sum);
            if (!(a_prod_debiased > 0.0)) continue;
            const double a_mag = std::sqrt(a_prod_debiased);
            const double old_signed = std::max(0.0, 0.5 * (fit0.old_amp + fit1.old_amp) * sg);
            const double missing_mag = std::max(0.0, a_mag - old_signed);
            if (!(missing_mag > 1e-7)) continue;

            const double gate_z = detail::clamp_v((z_comb - z_thr) / 1.00, 0.0, 1.0);
            const double snr_rel = a_prod_debiased / (a_prod_debiased + var_sum + 1e-18);
            const double snr_gate = gate_z * snr_rel;
            const double estimate = double(ev.prob) * snr_gate * missing_mag;
            if (!(estimate > 1e-7)) continue;

            const float cert_w = float(detail::clamp_v((z_comb - (z_thr + 0.40)) / 1.10, 0.0, 1.0));
            const double r_w = detail::kPeakRadii[size_t(detail::clamp_v(ev.kind_r, 0, 2))];
            const double inv2_rw2 = 0.5 / (r_w * r_w);

            const int ix = int(std::rint(ev.x0 * float(scale)));
            const int iy = int(std::rint(ev.y0 * float(scale)));
            const int py0 = std::max(-rad_splat, -iy);
            const int py1 = std::min(rad_splat, Ho - 1 - iy);
            const int px0 = std::max(-rad_splat, -ix);
            const int px1 = std::min(rad_splat, Wo - 1 - ix);
            const float inv_sc = 1.0f / float(scale);

            for (int py = py0; py <= py1; ++py) {
                const double dy = double(float(iy + py) * inv_sc - ev.y0);
                const size_t roff = size_t(iy + py) * size_t(Wo);
                for (int px = px0; px <= px1; ++px) {
                    const double dx = double(float(ix + px) * inv_sc - ev.x0);
                    const float atom = float(std::exp(-(dx * dx + dy * dy) * inv2_rw2));
                    const size_t pidx = roff + size_t(ix + px);
                    field[pidx] += float(sg * estimate) * atom;
                    norm[pidx] += atom;
                    cert_map[pidx] = std::max(cert_map[pidx], cert_w * atom);
                }
            }
            ++cst.accepted;
        }

        if (cst.accepted == 0u) continue;

        for (size_t i = 0; i < no; ++i) {
            delta[i] = field[i] / std::max(1.0f, norm[i]);
        }

        // Enforce local removed-energy budget on uncertified marginal components while preserving certified stars
        if (!removed_var.empty()) {
            for (size_t i = 0; i < no; ++i) prop_sq[i] = delta[i] * delta[i];
            detail::gauss_reflect<1>(
                prop_sq.data(), prop_var.data(), Ho, Wo, 6.0 * double(scale), scratch, ker, n_threads);
            for (size_t i = 0; i < no; ++i) {
                const float rem = removed_var[i * 3u + size_t(ch)];
                const float mix = std::sqrt(rem / (rem + prop_var[i] + 1e-12f));
                const float cert = detail::clamp_v(cert_map[i], 0.0f, 1.0f);
                delta[i] *= (cert + (1.0f - cert) * mix);
            }
        }

        // Subtract wide symmetric BORDER_REFLECT Gaussian pedestal (5.5 * scale) for exact DC conservation
        detail::gauss_reflect<1>(
            delta.data(), pedestal.data(), Ho, Wo, 5.5 * double(scale), scratch, ker, n_threads);

        double sq_inj = 0.0, sum_inj = 0.0;
        for (size_t i = 0; i < no; ++i) {
            const float change = delta[i] - pedestal[i];
            master_hwc3[i * 3u + size_t(ch)] += change;
            sq_inj += double(change) * double(change);
            sum_inj += double(change);
        }
        cst.rms_injected = std::sqrt(sq_inj / double(no));
        cst.mean_drift = sum_inj / double(no);
        stats.applied = true;
    }

    return stats;
}

// 4-fold overload of restore_raw_rb_peaks
inline RawRbPeakStats restore_raw_rb_peaks_fourfold(
    float* master_hwc3, int Ho, int Wo, int scale,
    const float* folds_4_hwc3, const float* mass_4_hw,
    const RawRbSubgridBank& bank,
    const float* pre_manifold_master_hwc3 = nullptr,
    int n_threads = 1
) {
    if (!folds_4_hwc3 || bank.H1 <= 0 || bank.W1 <= 0) return {};
    const size_t n1 = size_t(bank.H1) * size_t(bank.W1);
    const size_t n1_3 = n1 * 3u;
    std::vector<float> shot_a(n1_3), shot_b(n1_3), min_cov(n1, 1.0f);

    const float* f0 = folds_4_hwc3 + 0u * n1_3;
    const float* f1 = folds_4_hwc3 + 1u * n1_3;
    const float* f2 = folds_4_hwc3 + 2u * n1_3;
    const float* f3 = folds_4_hwc3 + 3u * n1_3;

    for (size_t p = 0; p < n1; ++p) {
        float da = 2.0f, db = 2.0f;
        if (mass_4_hw) {
            const float m0 = mass_4_hw[0u * n1 + p];
            const float m1 = mass_4_hw[1u * n1 + p];
            const float m2 = mass_4_hw[2u * n1 + p];
            const float m3 = mass_4_hw[3u * n1 + p];
            da = std::max(1e-8f, m0 + m3);
            db = std::max(1e-8f, m1 + m2);
            min_cov[p] = std::min({m0, m1, m2, m3});
        }
        for (int c = 0; c < 3; ++c) {
            shot_a[p * 3u + c] = (f0[p * 3u + c] + f3[p * 3u + c]) / da;
            shot_b[p * 3u + c] = (f1[p * 3u + c] + f2[p * 3u + c]) / db;
        }
    }
    return restore_raw_rb_peaks(
        master_hwc3, Ho, Wo, scale, bank,
        shot_a.data(), shot_b.data(), min_cov.data(),
        pre_manifold_master_hwc3, n_threads);
}

// End-to-end turnkey helper for nj_1x_debayer.hpp (scale=1) and heraw_sr2x.cpp (scale=1 or 2)
inline HqManifoldCombinedStats run_hq_manifold_and_rb_peaks(
    float* master_hwc3, int Ho, int Wo, int scale,
    int sub_H1, int W1, int band_origin_y,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& raw_frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    const std::vector<int>* use_indices = nullptr,
    const std::vector<uint8_t>* dup_exposure = nullptr,
    const std::vector<std::vector<uint8_t>>* raw_censored = nullptr,
    const float* sat_levels = nullptr,
    float default_sat = 0.985f,
    const std::vector<float>* frame_rel_weights = nullptr,
    const float lca_coeffs[4] = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f,
    float grid_offset_1x = 0.0f,
    int win_y0 = 0, int win_h = -1, int win_x0 = 0, int win_w = -1,
    int n_threads = 1
) {
    HqManifoldCombinedStats out{};
    if (!master_hwc3 || (scale != 1 && scale != 2)) return out;

    const RawRbSubgridBank bank = build_raw_rb_subgrid_bank(
        sub_H1, W1, band_origin_y, cfa6x6,
        raw_frames, flows_fy, flows_fx, mw_half,
        use_indices, dup_exposure, raw_censored,
        sat_levels, default_sat, frame_rel_weights,
        lca_coeffs, frame_ois_shifts,
        opt_cy_1x, opt_cx_1x, inv_opt_r_1x, grid_offset_1x,
        win_y0, win_h, win_x0, win_w, true);

    if (bank.H1 < 24 || bank.W1 < 24 || Ho != bank.H1 * scale || Wo != bank.W1 * scale) return out;
    if (bank.fold_frame_counts[0] + bank.fold_frame_counts[1] < 6) return out;

    std::vector<float> shot_a, shot_b;
    synthesize_twofold_rgb_1x_from_bank(bank, shot_a, shot_b, n_threads);

    const std::vector<float> pre_master(master_hwc3, master_hwc3 + size_t(Ho) * size_t(Wo) * 3u);
    out.manifold = projected_background_twofold(
        master_hwc3, Ho, Wo, scale,
        shot_a.data(), nullptr, shot_b.data(), nullptr,
        bank.H1, bank.W1, n_threads);

    // At native scale, test the proposed chromatic removal at the actual
    // anchor CFA taps. The two smooth fold reconstructions have a different
    // sampling transfer from the native carrier, especially across focus.
    if (scale==1 && !use_indices && !raw_frames.empty()) {
        const nj_col::TextureWitness1x witness(sub_H1,W1,cfa6x6,raw_frames,flows_fy,flows_fx,dup_exposure);
        if(witness.n>=2){
            constexpr int B=16;
            const int ny=(Ho+B-1)/B,nx=(Wo+B-1)/B;
            std::vector<float> retain(size_t(ny)*nx);
            const float sat=sat_levels?sat_levels[0]:default_sat;
            detail::parallel_rows(ny,n_threads,[&](int lo,int hi){
                for(int by=lo;by<hi;++by)for(int bx=0;bx<nx;++bx){
                    const int y0=by*B,x0=bx*B;
                    const float supported=witness.at(win_y0+y0+B/2,win_x0+x0+B/2);
                    if(supported==0.f)continue;
                    double er=0.,dd=0.,err2=0.;
                    for(int y=y0;y<std::min(y0+B,Ho);++y)for(int x=x0;x<std::min(x0+B,Wo);++x){
                        const float v=raw_frames[0][size_t(y+win_y0)*W1+x+win_x0];
                        if(!(v>0.f&&v<sat))continue;
                        const int c=cfa6x6[(band_origin_y+win_y0+y)%6][(win_x0+x)%6];
                        const size_t i=(size_t(y)*Wo+x)*3;
                        const float* a=pre_master.data()+i,*b=master_hwc3+i;
                        const double dl=.25*((b[0]-a[0])+2.*(b[1]-a[1])+(b[2]-a[2]));
                        const double d=(b[c]-a[c])-dl,e=(v-a[c]-dl)*d;
                        dd+=d*d;er+=e;err2+=e*e;
                    }
                    if(dd>1e-20)retain[size_t(by)*nx+bx]=supported*float(1.-std::clamp((er+2.*std::sqrt(err2))/dd,0.,1.));
                }
            },1);
            detail::parallel_rows(Ho,n_threads,[&](int lo,int hi){
                for(int y=lo;y<hi;++y)for(int x=0;x<Wo;++x){
                    float wt;detail::bilerp_replicate_pixel<1>(retain.data(),ny,nx,(y+.5f)/B-.5f,(x+.5f)/B-.5f,&wt);
                    if(wt<=0.f)continue;
                    const size_t i=(size_t(y)*Wo+x)*3;
                    const float* a=pre_master.data()+i;float* b=master_hwc3+i;
                    const float dl=.25f*((b[0]-a[0])+2.f*(b[1]-a[1])+(b[2]-a[2]));
                    for(int c=0;c<3;++c)b[c]+=wt*(a[c]+dl-b[c]);
                }
            });
        }
    }
    out.peaks = restore_raw_rb_peaks(
        master_hwc3, Ho, Wo, scale, bank,
        shot_a.data(), shot_b.data(), bank.min_cov_1x.data(),
        pre_master.data(), n_threads);

    return out;
}

} // namespace heraw_hq_manifold
