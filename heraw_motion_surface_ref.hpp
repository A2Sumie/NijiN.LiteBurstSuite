#ifndef HERAW_MOTION_SURFACE_REF_HPP
#define HERAW_MOTION_SURFACE_REF_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace heraw_motion_surface {

namespace detail {

constexpr double kPi = 3.141592653589793238462643383279502884;

inline int mirror_101(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

inline int mirror_sym(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

inline float sample_reflect101(const float* src, int h, int w, float x, float y) noexcept {
    if (h <= 0 || w <= 0) return 0.0f;
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const int x0 = mirror_101(ix, w);
    const int x1 = mirror_101(ix + 1, w);
    const int y0 = mirror_101(iy, h);
    const int y1 = mirror_101(iy + 1, h);
    const float v00 = src[static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x0)];
    const float v01 = src[static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x1)];
    const float v10 = src[static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x0)];
    const float v11 = src[static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x1)];
    const float v0 = v00 + fx * (v01 - v00);
    const float v1 = v10 + fx * (v11 - v10);
    return v0 + fy * (v1 - v0);
}

inline float sample_clamped(const float* src, int h, int w, float x, float y) noexcept {
    if (h <= 0 || w <= 0) return 0.0f;
    x = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(w - 1, x0 + 1);
    const int y1 = std::min(h - 1, y0 + 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    const float v00 = src[static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x0)];
    const float v01 = src[static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x1)];
    const float v10 = src[static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x0)];
    const float v11 = src[static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x1)];
    return (1.0f - fy) * (v00 + fx * (v01 - v00)) + fy * (v10 + fx * (v11 - v10));
}

inline void blur_2d_1ch(const float* src, float* dst, int h, int w, float sigma) {
    if (h <= 0 || w <= 0) return;
    if (sigma <= 1e-4f) {
        if (src != dst) std::copy_n(src, static_cast<size_t>(h) * static_cast<size_t>(w), dst);
        return;
    }
    const int rad = std::clamp(static_cast<int>(std::ceil(3.2f * sigma)), 1, 64);
    std::vector<float> kern(static_cast<size_t>(2 * rad + 1));
    double ksum = 0.0;
    const double inv2s2 = 0.5 / (static_cast<double>(sigma) * static_cast<double>(sigma));
    for (int k = -rad; k <= rad; ++k) {
        const double v = std::exp(-static_cast<double>(k * k) * inv2s2);
        kern[static_cast<size_t>(k + rad)] = static_cast<float>(v);
        ksum += v;
    }
    const float inv_ksum = static_cast<float>(1.0 / ksum);
    for (float& v : kern) v *= inv_ksum;

    std::vector<float> tmp(static_cast<size_t>(h) * static_cast<size_t>(w));
    std::vector<float> pad_row(static_cast<size_t>(w + 2 * rad));
    for (int r = 0; r < h; ++r) {
        const float* srow = src + static_cast<size_t>(r) * static_cast<size_t>(w);
        for (int k = -rad; k < 0; ++k) pad_row[static_cast<size_t>(k + rad)] = srow[mirror_101(k, w)];
        std::copy_n(srow, static_cast<size_t>(w), pad_row.data() + rad);
        for (int k = 0; k < rad; ++k) pad_row[static_cast<size_t>(rad + w + k)] = srow[mirror_101(w + k, w)];
        float* trow = tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(w);
        for (int c = 0; c < w; ++c) {
            float acc = 0.0f;
            const float* p = pad_row.data() + c;
            for (int k = 0; k <= 2 * rad; ++k) acc += kern[static_cast<size_t>(k)] * p[k];
            trow[c] = acc;
        }
    }
    for (int r = 0; r < h; ++r) {
        float* drow = dst + static_cast<size_t>(r) * static_cast<size_t>(w);
        std::fill_n(drow, w, 0.0f);
        for (int k = -rad; k <= rad; ++k) {
            const float wk = kern[static_cast<size_t>(k + rad)];
            const float* trow = tmp.data() + static_cast<size_t>(mirror_101(r + k, h)) * static_cast<size_t>(w);
            for (int c = 0; c < w; ++c) drow[c] += wk * trow[c];
        }
    }
}

inline std::vector<float> blur_vec_1ch(const std::vector<float>& src, int h, int w, float sigma) {
    std::vector<float> out(src.size());
    blur_2d_1ch(src.data(), out.data(), h, w, sigma);
    return out;
}

inline void blur_2d_3ch(const float* src, float* dst, int h, int w, float sigma) {
    const size_t np = static_cast<size_t>(h) * static_cast<size_t>(w);
    std::vector<float> ch_in(np), ch_out(np);
    for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < np; ++i) ch_in[i] = src[i * 3u + static_cast<size_t>(c)];
        blur_2d_1ch(ch_in.data(), ch_out.data(), h, w, sigma);
        for (size_t i = 0; i < np; ++i) dst[i * 3u + static_cast<size_t>(c)] = ch_out[i];
    }
}

inline float median_copy(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    const size_t mid = v.size() / 2u;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    return v[mid];
}

inline float quantile_copy(std::vector<float> v, float q) {
    if (v.empty()) return 0.0f;
    const size_t idx = std::clamp<size_t>(
        static_cast<size_t>(std::lround(std::clamp(q, 0.0f, 1.0f) * static_cast<float>(v.size() - 1u))),
        0u, v.size() - 1u);
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(idx), v.end());
    return v[idx];
}

inline int next_pow2(int n) noexcept {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

inline void fft_radix2(std::complex<double>* a, int n, bool inverse) noexcept {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const double sgn = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = sgn * 2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        const int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (int j = 0; j < half; ++j) {
                const auto u = a[i + j];
                const auto v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (int i = 0; i < n; ++i) a[i] *= inv_n;
    }
}

struct BluesteinPlan {
    int n = 0;
    int m = 0;
    std::vector<std::complex<double>> chirp;
    std::vector<std::complex<double>> b_hat;
};

inline const BluesteinPlan& get_bluestein_plan(int n) {
    thread_local std::map<int, BluesteinPlan> cache;
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;
    BluesteinPlan pl;
    pl.n = n;
    pl.m = next_pow2(2 * n - 1);
    pl.chirp.resize(static_cast<size_t>(n));
    std::vector<std::complex<double>> b(static_cast<size_t>(pl.m), {0.0, 0.0});
    for (int k = 0; k < n; ++k) {
        const double ang = kPi * static_cast<double>(static_cast<int64_t>(k) * static_cast<int64_t>(k) % (2LL * n)) / static_cast<double>(n);
        const std::complex<double> c(std::cos(ang), -std::sin(ang));
        pl.chirp[static_cast<size_t>(k)] = c;
        b[static_cast<size_t>(k)] = std::conj(c);
        if (k > 0) b[static_cast<size_t>(pl.m - k)] = std::conj(c);
    }
    fft_radix2(b.data(), pl.m, false);
    pl.b_hat = std::move(b);
    return cache.emplace(n, std::move(pl)).first->second;
}

inline void fft_any(std::complex<double>* a, int n, bool inverse) {
    if (n <= 1) return;
    if ((n & (n - 1)) == 0) {
        fft_radix2(a, n, inverse);
        return;
    }
    if (inverse) {
        for (int i = 0; i < n; ++i) a[i] = std::conj(a[i]);
    }
    const auto& pl = get_bluestein_plan(n);
    thread_local std::vector<std::complex<double>> buf;
    buf.assign(static_cast<size_t>(pl.m), {0.0, 0.0});
    for (int k = 0; k < n; ++k) buf[static_cast<size_t>(k)] = a[k] * pl.chirp[static_cast<size_t>(k)];
    fft_radix2(buf.data(), pl.m, false);
    for (int k = 0; k < pl.m; ++k) buf[static_cast<size_t>(k)] *= pl.b_hat[static_cast<size_t>(k)];
    fft_radix2(buf.data(), pl.m, true);
    for (int k = 0; k < n; ++k) a[k] = buf[static_cast<size_t>(k)] * pl.chirp[static_cast<size_t>(k)];
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (int i = 0; i < n; ++i) a[i] = std::conj(a[i]) * inv_n;
    }
}

// Orthonormal 1D DCT-II and IDCT-II via Makhoul's N-point FFT (exact for all even N >= 2)
inline void dct2_ortho_1d(const double* x, double* y, int n) {
    if (n <= 0) return;
    if (n == 1) { y[0] = x[0]; return; }
    thread_local std::vector<std::complex<double>> v;
    v.resize(static_cast<size_t>(n));
    const int half = n / 2;
    for (int k = 0; k < half; ++k) {
        v[static_cast<size_t>(k)] = {x[2 * k], 0.0};
        v[static_cast<size_t>(n - 1 - k)] = {x[2 * k + 1], 0.0};
    }
    if ((n & 1) != 0) v[static_cast<size_t>(half)] = {x[n - 1], 0.0};
    fft_any(v.data(), n, false);
    const double s0 = std::sqrt(1.0 / static_cast<double>(n));
    const double sk = std::sqrt(2.0 / static_cast<double>(n));
    y[0] = v[0].real() * s0;
    for (int k = 1; k < n; ++k) {
        const double ang = -kPi * static_cast<double>(k) / static_cast<double>(2 * n);
        const double re = v[static_cast<size_t>(k)].real() * std::cos(ang) - v[static_cast<size_t>(k)].imag() * std::sin(ang);
        y[k] = re * sk;
    }
}

inline void idct2_ortho_1d(const double* y, double* x, int n) {
    if (n <= 0) return;
    if (n == 1) { x[0] = y[0]; return; }
    thread_local std::vector<std::complex<double>> v;
    v.resize(static_cast<size_t>(n));
    const double s0 = std::sqrt(static_cast<double>(n));
    const double sk = std::sqrt(0.5 * static_cast<double>(n));
    v[0] = {y[0] * s0, 0.0};
    for (int k = 1; k < n; ++k) {
        const double ang = kPi * static_cast<double>(k) / static_cast<double>(2 * n);
        const std::complex<double> w(std::cos(ang), std::sin(ang));
        const double a = y[k] * sk;
        const double b = (k < n) ? (y[n - k] * sk) : 0.0;
        v[static_cast<size_t>(k)] = std::complex<double>(a, -b) * w;
    }
    fft_any(v.data(), n, true);
    const int half = n / 2;
    for (int k = 0; k < half; ++k) {
        x[2 * k] = v[static_cast<size_t>(k)].real();
        x[2 * k + 1] = v[static_cast<size_t>(n - 1 - k)].real();
    }
    if ((n & 1) != 0) x[n - 1] = v[static_cast<size_t>(half)].real();
}

// Precomputed 1D lowpass projection matrix P_L = C[:, :n/2+1] * C[:, :n/2+1]^T for fast exact tile projection
inline const std::vector<double>& get_dct_lowpass_proj(int n) {
    thread_local std::map<int, std::vector<double>> cache;
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;
    const int m = n / 2 + 1;
    std::vector<double> C(static_cast<size_t>(n) * static_cast<size_t>(m));
    const double s0 = std::sqrt(1.0 / static_cast<double>(n));
    const double sk = std::sqrt(2.0 / static_cast<double>(n));
    for (int i = 0; i < n; ++i) {
        C[static_cast<size_t>(i) * static_cast<size_t>(m)] = s0;
        for (int k = 1; k < m; ++k) {
            C[static_cast<size_t>(i) * static_cast<size_t>(m) + static_cast<size_t>(k)] =
                sk * std::cos(kPi * (static_cast<double>(i) + 0.5) * static_cast<double>(k) / static_cast<double>(n));
        }
    }
    std::vector<double> P(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const double* ci = C.data() + static_cast<size_t>(i) * static_cast<size_t>(m);
        for (int j = i; j < n; ++j) {
            const double* cj = C.data() + static_cast<size_t>(j) * static_cast<size_t>(m);
            double s = 0.0;
            for (int k = 0; k < m; ++k) s += ci[k] * cj[k];
            P[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = s;
            P[static_cast<size_t>(j) * static_cast<size_t>(n) + static_cast<size_t>(i)] = s;
        }
    }
    return cache.emplace(n, std::move(P)).first->second;
}

// Fast exact 2D FFT ZNCC matching cv2.matchTemplate(image, tpl, cv2.TM_CCOEFF_NORMED)
inline std::vector<float> match_template_zncc(
    const float* image, int ih, int iw,
    const float* tpl, int th, int tw
) {
    const int rh = ih - th + 1;
    const int rw = iw - tw + 1;
    if (rh <= 0 || rw <= 0 || th <= 0 || tw <= 0) return {};

    const size_t t_np = static_cast<size_t>(th) * static_cast<size_t>(tw);
    double t_sum = 0.0;
    for (size_t i = 0; i < t_np; ++i) t_sum += static_cast<double>(tpl[i]);
    const double t_mean = t_sum / static_cast<double>(t_np);
    std::vector<double> t_zero(t_np);
    double t_ss = 0.0;
    for (size_t i = 0; i < t_np; ++i) {
        const double d = static_cast<double>(tpl[i]) - t_mean;
        t_zero[i] = d;
        t_ss += d * d;
    }
    std::vector<float> resp(static_cast<size_t>(rh) * static_cast<size_t>(rw), 0.0f);
    if (t_ss <= 1e-20) return resp;
    const double t_norm = std::sqrt(t_ss);

    // Demean image by global mean so 2D integral image squared sum retains full precision
    const size_t i_np = static_cast<size_t>(ih) * static_cast<size_t>(iw);
    double i_sum = 0.0;
    for (size_t i = 0; i < i_np; ++i) i_sum += static_cast<double>(image[i]);
    const double i_mean = i_sum / static_cast<double>(i_np);

    const size_t sw = static_cast<size_t>(iw + 1);
    std::vector<double> sat1(static_cast<size_t>(ih + 1) * sw, 0.0);
    std::vector<double> sat2(static_cast<size_t>(ih + 1) * sw, 0.0);
    for (int y = 0; y < ih; ++y) {
        double rs1 = 0.0, rs2 = 0.0;
        const float* irow = image + static_cast<size_t>(y) * static_cast<size_t>(iw);
        const double* p1 = sat1.data() + static_cast<size_t>(y) * sw;
        const double* p2 = sat2.data() + static_cast<size_t>(y) * sw;
        double* c1 = sat1.data() + static_cast<size_t>(y + 1) * sw;
        double* c2 = sat2.data() + static_cast<size_t>(y + 1) * sw;
        for (int x = 0; x < iw; ++x) {
            const double v = static_cast<double>(irow[x]) - i_mean;
            rs1 += v;
            rs2 += v * v;
            c1[x + 1] = p1[x + 1] + rs1;
            c2[x + 1] = p2[x + 1] + rs2;
        }
    }

    const int fh = next_pow2(ih);
    const int fw = next_pow2(iw);
    std::vector<std::complex<double>> fa(static_cast<size_t>(fh) * static_cast<size_t>(fw), {0.0, 0.0});
    std::vector<std::complex<double>> fb(static_cast<size_t>(fh) * static_cast<size_t>(fw), {0.0, 0.0});
    for (int y = 0; y < ih; ++y) {
        for (int x = 0; x < iw; ++x) {
            fa[static_cast<size_t>(y) * static_cast<size_t>(fw) + static_cast<size_t>(x)] = {
                static_cast<double>(image[static_cast<size_t>(y) * static_cast<size_t>(iw) + static_cast<size_t>(x)]) - i_mean,
                0.0
            };
        }
    }
    for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
            fb[static_cast<size_t>(y) * static_cast<size_t>(fw) + static_cast<size_t>(x)] = {
                t_zero[static_cast<size_t>(y) * static_cast<size_t>(tw) + static_cast<size_t>(x)],
                0.0
            };
        }
    }
    for (int y = 0; y < fh; ++y) {
        fft_radix2(fa.data() + static_cast<size_t>(y) * static_cast<size_t>(fw), fw, false);
        fft_radix2(fb.data() + static_cast<size_t>(y) * static_cast<size_t>(fw), fw, false);
    }
    std::vector<std::complex<double>> col_a(static_cast<size_t>(fh)), col_b(static_cast<size_t>(fh));
    for (int x = 0; x < fw; ++x) {
        for (int y = 0; y < fh; ++y) {
            col_a[static_cast<size_t>(y)] = fa[static_cast<size_t>(y) * static_cast<size_t>(fw) + static_cast<size_t>(x)];
            col_b[static_cast<size_t>(y)] = fb[static_cast<size_t>(y) * static_cast<size_t>(fw) + static_cast<size_t>(x)];
        }
        fft_radix2(col_a.data(), fh, false);
        fft_radix2(col_b.data(), fh, false);
        for (int y = 0; y < fh; ++y) col_a[static_cast<size_t>(y)] *= std::conj(col_b[static_cast<size_t>(y)]);
        fft_radix2(col_a.data(), fh, true);
        for (int y = 0; y < fh; ++y) {
            fa[static_cast<size_t>(y) * static_cast<size_t>(fw) + static_cast<size_t>(x)] = col_a[static_cast<size_t>(y)];
        }
    }
    for (int y = 0; y < rh; ++y) {
        fft_radix2(fa.data() + static_cast<size_t>(y) * static_cast<size_t>(fw), fw, true);
        const double inv_n = 1.0 / static_cast<double>(t_np);
        for (int x = 0; x < rw; ++x) {
            const double num = fa[static_cast<size_t>(y) * static_cast<size_t>(fw) + static_cast<size_t>(x)].real();
            const double s1 = sat1[static_cast<size_t>(y + th) * sw + static_cast<size_t>(x + tw)]
                            - sat1[static_cast<size_t>(y) * sw + static_cast<size_t>(x + tw)]
                            - sat1[static_cast<size_t>(y + th) * sw + static_cast<size_t>(x)]
                            + sat1[static_cast<size_t>(y) * sw + static_cast<size_t>(x)];
            const double s2 = sat2[static_cast<size_t>(y + th) * sw + static_cast<size_t>(x + tw)]
                            - sat2[static_cast<size_t>(y) * sw + static_cast<size_t>(x + tw)]
                            - sat2[static_cast<size_t>(y + th) * sw + static_cast<size_t>(x)]
                            + sat2[static_cast<size_t>(y) * sw + static_cast<size_t>(x)];
            const double var_i = std::max(0.0, s2 - s1 * s1 * inv_n);
            const double den = t_norm * std::sqrt(var_i);
            resp[static_cast<size_t>(y) * static_cast<size_t>(rw) + static_cast<size_t>(x)] =
                (den > 1e-12) ? static_cast<float>(std::clamp(num / den, -1.0, 1.0)) : 0.0f;
        }
    }
    return resp;
}

inline bool solve3x3_d(double A[3][3], const double b[3], double x[3]) noexcept {
    double M[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];
        M[r][3] = b[r];
    }
    for (int p = 0; p < 3; ++p) {
        int piv = p;
        for (int r = p + 1; r < 3; ++r) {
            if (std::fabs(M[r][p]) > std::fabs(M[piv][p])) piv = r;
        }
        if (std::fabs(M[piv][p]) < 1e-12) return false;
        if (piv != p) {
            for (int c = p; c < 4; ++c) std::swap(M[p][c], M[piv][c]);
        }
        const double inv = 1.0 / M[p][p];
        for (int c = p; c < 4; ++c) M[p][c] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == p) continue;
            const double f = M[r][p];
            for (int c = p; c < 4; ++c) M[r][c] -= f * M[p][c];
        }
    }
    x[0] = M[0][3];
    x[1] = M[1][3];
    x[2] = M[2][3];
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

} // namespace detail

// Dynamically identify G1 (Red-row green) and G2 (Blue-row green) for any 2x2 Bayer phase:
// RGGB -> G2=(1,0); BGGR -> G2=(0,1); GRBG -> G2=(1,1); GBRG -> G2=(0,0).
inline void bayer_green_sites(
    const uint8_t cfa6x6[6][6],
    int& g1_py, int& g1_px,
    int& g2_py, int& g2_px
) noexcept {
    int by = -1, bx = -1;
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            if (cfa6x6[y][x] == 2u) { by = y; bx = x; break; }
        }
        if (by >= 0) break;
    }
    if (by >= 0 && cfa6x6[by][1 - bx] == 1u && cfa6x6[1 - by][bx] == 1u) {
        g2_py = by;
        g2_px = 1 - bx;
        g1_py = 1 - by;
        g1_px = bx;
        return;
    }
    int found = 0;
    g1_py = 0; g1_px = 1; g2_py = 1; g2_px = 0;
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            if (cfa6x6[y][x] == 1u) {
                if (found == 0) { g1_py = y; g1_px = x; }
                else if (found == 1) { g2_py = y; g2_px = x; }
                ++found;
            }
        }
    }
}

// Extract G2-only guide (sigma=0.85 blur on G2 sublattice; zero read of R, G1, or B)
inline std::vector<float> extract_g2_guide(
    const float* raw1x, int H1, int W1, const uint8_t cfa6x6[6][6], float sigma = 0.85f
) {
    const int Hh = H1 / 2, Wh = W1 / 2;
    if (!raw1x || Hh <= 0 || Wh <= 0) return {};
    int g1_py = 0, g1_px = 1, g2_py = 1, g2_px = 0;
    bayer_green_sites(cfa6x6, g1_py, g1_px, g2_py, g2_px);
    std::vector<float> sub(static_cast<size_t>(Hh) * static_cast<size_t>(Wh));
    for (int r = 0; r < Hh; ++r) {
        const float* srow = raw1x + static_cast<size_t>(2 * r + g2_py) * static_cast<size_t>(W1);
        float* drow = sub.data() + static_cast<size_t>(r) * static_cast<size_t>(Wh);
        for (int c = 0; c < Wh; ++c) drow[c] = srow[2 * c + g2_px];
    }
    if (sigma > 1e-4f) {
        std::vector<float> out(sub.size());
        detail::blur_2d_1ch(sub.data(), out.data(), Hh, Wh, sigma);
        return out;
    }
    return sub;
}

// Estimate 1-px Poisson-Gaussian noise strictly from G2 sublattice (zero R/G1/B read)
inline void estimate_g2_pg_noise(
    const float* raw1x, int H1, int W1, const uint8_t cfa6x6[6][6],
    double& out_sig0_sq, double& out_gain
) {
    out_sig0_sq = 1e-6;
    out_gain = 1e-4;
    const int Hh = H1 / 2, Wh = W1 / 2;
    if (!raw1x || Hh < 8 || Wh < 8) return;
    int g1_py = 0, g1_px = 1, g2_py = 1, g2_px = 0;
    bayer_green_sites(cfa6x6, g1_py, g1_px, g2_py, g2_px);
    std::vector<float> g2(static_cast<size_t>(Hh) * static_cast<size_t>(Wh));
    for (int r = 0; r < Hh; ++r) {
        const float* srow = raw1x + static_cast<size_t>(2 * r + g2_py) * static_cast<size_t>(W1);
        for (int c = 0; c < Wh; ++c) g2[static_cast<size_t>(r) * static_cast<size_t>(Wh) + static_cast<size_t>(c)] = srow[2 * c + g2_px];
    }
    std::vector<float> sm = detail::blur_vec_1ch(g2, Hh, Wh, 2.5f);
    struct Sample { float i; float hh; };
    std::vector<Sample> samps;
    samps.reserve(static_cast<size_t>((Hh / 2) * (Wh / 2)));
    for (int r = 1; r + 2 < Hh; r += 2) {
        for (int c = 1; c + 2 < Wh; c += 2) {
            const float v00 = g2[static_cast<size_t>(r) * static_cast<size_t>(Wh) + static_cast<size_t>(c)];
            const float v01 = g2[static_cast<size_t>(r) * static_cast<size_t>(Wh) + static_cast<size_t>(c + 1)];
            const float v10 = g2[static_cast<size_t>(r + 1) * static_cast<size_t>(Wh) + static_cast<size_t>(c)];
            const float v11 = g2[static_cast<size_t>(r + 1) * static_cast<size_t>(Wh) + static_cast<size_t>(c + 1)];
            if (std::max({v00, v01, v10, v11}) >= 0.96f) continue;
            const float iv = std::max(0.0f, sm[static_cast<size_t>(r) * static_cast<size_t>(Wh) + static_cast<size_t>(c)]);
            const float hh = std::fabs(0.5f * (v00 - v01 - v10 + v11));
            if (std::isfinite(iv) && std::isfinite(hh)) samps.push_back({iv, hh});
        }
    }
    if (samps.size() < 32u) return;
    std::sort(samps.begin(), samps.end(), [](const Sample& a, const Sample& b) { return a.i < b.i; });
    constexpr int kBins = 8;
    std::vector<double> xs, ys;
    double min_y = 1e30;
    for (int b = 0; b < kBins; ++b) {
        const size_t i0 = (static_cast<size_t>(b) * samps.size()) / kBins;
        const size_t i1 = (static_cast<size_t>(b + 1) * samps.size()) / kBins;
        if (i1 - i0 < 8u) continue;
        std::vector<float> hbin;
        hbin.reserve(i1 - i0);
        double isum = 0.0;
        for (size_t k = i0; k < i1; ++k) {
            isum += samps[k].i;
            hbin.push_back(samps[k].hh);
        }
        const double sd = static_cast<double>(detail::quantile_copy(std::move(hbin), 0.15f)) / 0.190;
        const double v = std::max(1e-10, sd * sd);
        xs.push_back(isum / static_cast<double>(i1 - i0));
        ys.push_back(v);
        min_y = std::min(min_y, v);
    }
    if (xs.empty()) return;
    if (xs.size() >= 3u && (xs.back() - xs.front()) >= 0.05) {
        double mx = 0.0, my = 0.0;
        for (size_t k = 0; k < xs.size(); ++k) { mx += xs[k]; my += ys[k]; }
        mx /= static_cast<double>(xs.size());
        my /= static_cast<double>(ys.size());
        double num = 0.0, den = 0.0;
        for (size_t k = 0; k < xs.size(); ++k) {
            num += (xs[k] - mx) * (ys[k] - my);
            den += (xs[k] - mx) * (xs[k] - mx);
        }
        const double gn = (den > 1e-16) ? std::clamp(num / den, 1e-12, 0.25) : 1e-6;
        const double s0 = std::clamp(my - gn * mx, 1e-10, std::max(1e-8, min_y * 1.5));
        out_sig0_sq = s0;
        out_gain = gn;
    } else {
        out_sig0_sq = std::max(1e-10, min_y);
        out_gain = std::clamp(0.05 * std::sqrt(out_sig0_sq), 1e-12, 0.05);
    }
}

struct LocatePeak {
    int px = 0;
    int py = 0;
    float peak = -1.0f;
    float secondary = -1.0f;
    float gap = 0.0f;
};

inline std::vector<float> highpass_green_feature(const float* sub, int h, int w) {
    std::vector<float> a(static_cast<size_t>(h) * static_cast<size_t>(w));
    std::vector<float> b(a.size());
    detail::blur_2d_1ch(sub, a.data(), h, w, 1.0f);
    detail::blur_2d_1ch(a.data(), b.data(), h, w, 8.0f);
    for (size_t i = 0; i < a.size(); ++i) a[i] -= 0.85f * b[i];
    return a;
}

inline LocatePeak locate_zncc_window(
    const float* image, int ih, int iw,
    const float* tpl, int th, int tw,
    int cx, int cy, int r_half = 320, int excl_radius = 18
) {
    LocatePeak out;
    const auto resp = detail::match_template_zncc(image, ih, iw, tpl, th, tw);
    const int ny = ih - th + 1;
    const int nx = iw - tw + 1;
    if (resp.empty() || ny <= 0 || nx <= 0) return out;
    const int x0 = std::max(0, cx - r_half);
    const int x1 = std::min(nx, cx + r_half + 1);
    const int y0 = std::max(0, cy - r_half);
    const int y1 = std::min(ny, cy + r_half + 1);
    if (x0 >= x1 || y0 >= y1) return out;

    float best_v = -2.0f;
    int best_x = x0, best_y = y0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const float v = resp[static_cast<size_t>(y) * static_cast<size_t>(nx) + static_cast<size_t>(x)];
            if (v > best_v) { best_v = v; best_x = x; best_y = y; }
        }
    }
    float sec_v = -2.0f;
    const int r2 = excl_radius * excl_radius;
    for (int y = y0; y < y1; ++y) {
        const int dy = y - best_y;
        for (int x = x0; x < x1; ++x) {
            const int dx = x - best_x;
            if (dx * dx + dy * dy <= r2) continue;
            const float v = resp[static_cast<size_t>(y) * static_cast<size_t>(nx) + static_cast<size_t>(x)];
            if (v > sec_v) sec_v = v;
        }
    }
    out.px = best_x;
    out.py = best_y;
    out.peak = best_v;
    out.secondary = sec_v;
    out.gap = best_v - sec_v;
    return out;
}

struct WideTrackResult {
    int dx_even = 0;
    int dy_even = 0;
    LocatePeak forward{};
    LocatePeak reverse{};
    float coarse_cycle_px = 999.0f;
    bool periodic_ambiguous = false;
    bool verified = false;
};

// Wide-field G1/G2 even-snapped ROI tracker (track.py:85-160).
// When g2_only == true (W12 dataset seal), both forward and reverse run strictly on G2.
inline WideTrackResult track_wide_roi_sublattices(
    const float* anc_fwd_sub, const float* anc_g2_sub, int ha, int wa, int ax, int ay,
    const float* hld_fwd_sub, const float* hld_g2_sub, int hh, int wh, int hx, int hy,
    int tpl_h, int tpl_w, int r_half = 320
) {
    WideTrackResult res;
    if (tpl_h < 8 || tpl_w < 8 || ax < 0 || ay < 0 || ax + tpl_w > wa || ay + tpl_h > ha ||
        hx < 0 || hy < 0 || hh < tpl_h || wh < tpl_w) {
        return res;
    }
    const auto a1 = highpass_green_feature(anc_fwd_sub, ha, wa);
    const auto h1 = highpass_green_feature(hld_fwd_sub, hh, wh);
    const auto a2 = (anc_g2_sub == anc_fwd_sub) ? a1 : highpass_green_feature(anc_g2_sub, ha, wa);
    const auto h2 = (hld_g2_sub == hld_fwd_sub) ? h1 : highpass_green_feature(hld_g2_sub, hh, wh);

    std::vector<float> tpl_f(static_cast<size_t>(tpl_h) * static_cast<size_t>(tpl_w));
    for (int r = 0; r < tpl_h; ++r) {
        std::copy_n(a1.data() + static_cast<size_t>(ay + r) * static_cast<size_t>(wa) + static_cast<size_t>(ax),
                    static_cast<size_t>(tpl_w), tpl_f.data() + static_cast<size_t>(r) * static_cast<size_t>(tpl_w));
    }
    res.forward = locate_zncc_window(h1.data(), hh, wh, tpl_f.data(), tpl_h, tpl_w, hx, hy, r_half, 18);
    const int fx = res.forward.px, fy = res.forward.py;
    if (fx < 0 || fy < 0 || fx + tpl_w > wh || fy + tpl_h > hh) return res;

    std::vector<float> tpl_r(static_cast<size_t>(tpl_h) * static_cast<size_t>(tpl_w));
    for (int r = 0; r < tpl_h; ++r) {
        std::copy_n(h2.data() + static_cast<size_t>(fy + r) * static_cast<size_t>(wh) + static_cast<size_t>(fx),
                    static_cast<size_t>(tpl_w), tpl_r.data() + static_cast<size_t>(r) * static_cast<size_t>(tpl_w));
    }
    res.reverse = locate_zncc_window(a2.data(), ha, wa, tpl_r.data(), tpl_h, tpl_w, ax, ay, r_half, 18);
    res.dx_even = 2 * (fx - hx);
    res.dy_even = 2 * (fy - hy);
    res.coarse_cycle_px = 2.0f * std::hypot(static_cast<float>(res.reverse.px - ax),
                                            static_cast<float>(res.reverse.py - ay));
    res.periodic_ambiguous = (res.forward.gap < 0.04f) || (res.reverse.gap < 0.04f);
    res.verified = (res.forward.peak >= 0.52f) && (res.reverse.peak >= 0.52f) &&
                   !res.periodic_ambiguous && (res.coarse_cycle_px <= 10.0f);
    return res;
}

// Detect 2D macroscopic periodic weave ambiguity (e.g. 32x32 native / 16x16 G2-lattice periodic seat pattern)
// while never falsely flagging 1D gratings/edges or super-Nyquist carriers.
inline bool detect_periodic_weave_g2(const float* g2_anc, const float* g2_comp, int h, int w) {
    if (!g2_anc || !g2_comp || h < 40 || w < 40) return false;
    const size_t np = static_cast<size_t>(h) * static_cast<size_t>(w);
    auto macro_feat = [&](const float* src) {
        std::vector<float> b1(np), b8(np);
        detail::blur_2d_1ch(src, b1.data(), h, w, 2.2f);
        detail::blur_2d_1ch(b1.data(), b8.data(), h, w, 8.0f);
        for (size_t i = 0; i < np; ++i) b1[i] -= 0.85f * b8[i];
        return b1;
    };
    const auto fa = macro_feat(g2_anc);
    const auto fb = macro_feat(g2_comp);
    double var_a = 0.0;
    for (float v : fa) var_a += static_cast<double>(v) * static_cast<double>(v);
    if (var_a < 1e-7 * static_cast<double>(np)) return false;

    const int th = std::max(16, (3 * h) / 8);
    const int tw = std::max(16, (3 * w) / 8);
    const int ay = (h - th) / 2, ax = (w - tw) / 2;
    std::vector<float> tpl(static_cast<size_t>(th) * static_cast<size_t>(tw));
    for (int r = 0; r < th; ++r) {
        std::copy_n(fa.data() + static_cast<size_t>(ay + r) * static_cast<size_t>(w) + static_cast<size_t>(ax),
                    static_cast<size_t>(tw), tpl.data() + static_cast<size_t>(r) * static_cast<size_t>(tw));
    }
    const auto resp = detail::match_template_zncc(fb.data(), h, w, tpl.data(), th, tw);
    const int ny = h - th + 1, nx = w - tw + 1;
    if (resp.empty() || ny < 20 || nx < 20) return false;

    float peak = -2.0f;
    int px = 0, py = 0;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            const float v = resp[static_cast<size_t>(y) * static_cast<size_t>(nx) + static_cast<size_t>(x)];
            if (v > peak) { peak = v; px = x; py = y; }
        }
    }
    if (peak < 0.52f) return false;
    const int excl = std::clamp(std::min(h, w) / 10, 6, 14);
    const int excl2 = excl * excl;
    float sec = -2.0f;
    struct Pt { int dx, dy; float v; };
    std::vector<Pt> near_peaks;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            const int dx = x - px, dy = y - py;
            if (dx * dx + dy * dy <= excl2) continue;
            const float v = resp[static_cast<size_t>(y) * static_cast<size_t>(nx) + static_cast<size_t>(x)];
            sec = std::max(sec, v);
            if (v >= peak - 0.04f) {
                bool loc_max = true;
                for (int oy = -1; oy <= 1 && loc_max; ++oy) {
                    const int yy = y + oy;
                    if (yy < 0 || yy >= ny) continue;
                    for (int ox = -1; ox <= 1; ++ox) {
                        const int xx = x + ox;
                        if (xx < 0 || xx >= nx) continue;
                        if (resp[static_cast<size_t>(yy) * static_cast<size_t>(nx) + static_cast<size_t>(xx)] > v + 1e-5f) {
                            loc_max = false;
                            break;
                        }
                    }
                }
                if (loc_max) near_peaks.push_back({dx, dy, v});
            }
        }
    }
    if (peak - sec >= 0.04f) return false;
    bool has_dip = false, has_2d_span = false;
    for (size_t i = 0; i < near_peaks.size(); ++i) {
        const int mx = px + near_peaks[i].dx / 2;
        const int my = py + near_peaks[i].dy / 2;
        if (mx >= 0 && mx < nx && my >= 0 && my < ny) {
            const float mid_v = resp[static_cast<size_t>(my) * static_cast<size_t>(nx) + static_cast<size_t>(mx)];
            if (mid_v < peak - 0.12f) has_dip = true;
        }
        for (size_t j = i + 1; j < near_peaks.size(); ++j) {
            const double cross = std::abs(static_cast<double>(near_peaks[i].dx) * near_peaks[j].dy -
                                          static_cast<double>(near_peaks[i].dy) * near_peaks[j].dx);
            const double nrm = std::hypot(near_peaks[i].dx, near_peaks[i].dy) * std::hypot(near_peaks[j].dx, near_peaks[j].dy);
            if (nrm > 1.0 && cross > 0.20 * nrm) has_2d_span = true;
        }
    }
    return has_dip && has_2d_span;
}

struct Affine2D {
    float m[2][3]{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
};

namespace detail {

struct Pt2f { float x = 0.0f, y = 0.0f; };

inline std::vector<Pt2f> detect_shi_tomasi_and_grid(const float* img_u8f, int h, int w) {
    std::vector<Pt2f> out;
    if (h < 16 || w < 16) return out;
    std::vector<float> ixx(static_cast<size_t>(h) * static_cast<size_t>(w), 0.0f);
    std::vector<float> iyy(ixx.size(), 0.0f), ixy(ixx.size(), 0.0f);
    for (int y = 1; y + 1 < h; ++y) {
        for (int x = 1; x + 1 < w; ++x) {
            const float gx = 0.5f * (img_u8f[static_cast<size_t>(y) * w + (x + 1)] - img_u8f[static_cast<size_t>(y) * w + (x - 1)]);
            const float gy = 0.5f * (img_u8f[static_cast<size_t>(y + 1) * w + x] - img_u8f[static_cast<size_t>(y - 1) * w + x]);
            const size_t i = static_cast<size_t>(y) * w + x;
            ixx[i] = gx * gx;
            iyy[i] = gy * gy;
            ixy[i] = gx * gy;
        }
    }
    std::vector<float> eig(ixx.size(), 0.0f);
    float max_eig = 0.0f;
    for (int y = 3; y + 3 < h; ++y) {
        for (int x = 3; x + 3 < w; ++x) {
            float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const size_t j = static_cast<size_t>(y + dy) * w + (x + dx);
                    sxx += ixx[j]; syy += iyy[j]; sxy += ixy[j];
                }
            }
            const float tr = sxx + syy;
            const float disc = std::hypot(sxx - syy, 2.0f * sxy);
            const float lmin = std::max(0.0f, 0.5f * (tr - disc));
            eig[static_cast<size_t>(y) * w + x] = lmin;
            max_eig = std::max(max_eig, lmin);
        }
    }
    if (max_eig > 1e-5f) {
        const float thr = 0.002f * max_eig;
        struct Cand { float e; int x, y; };
        std::vector<Cand> cands;
        for (int y = 4; y + 4 < h; ++y) {
            for (int x = 4; x + 4 < w; ++x) {
                const float e = eig[static_cast<size_t>(y) * w + x];
                if (e < thr) continue;
                bool mx = true;
                for (int dy = -1; dy <= 1 && mx; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (eig[static_cast<size_t>(y + dy) * w + (x + dx)] > e) { mx = false; break; }
                    }
                }
                if (mx) cands.push_back({e, x, y});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.e != b.e) return a.e > b.e;
            return (a.y != b.y) ? (a.y < b.y) : (a.x < b.x);
        });
        for (const auto& c : cands) {
            if (out.size() >= 600u) break;
            bool ok = true;
            for (const auto& p : out) {
                const float dx = static_cast<float>(c.x) - p.x;
                const float dy = static_cast<float>(c.y) - p.y;
                if (dx * dx + dy * dy < 16.0f) { ok = false; break; }
            }
            if (ok) out.push_back({static_cast<float>(c.x), static_cast<float>(c.y)});
        }
    }
    for (int y = 12; y < h - 10; y += 12) {
        for (int x = 12; x < w - 10; x += 12) {
            out.push_back({static_cast<float>(x), static_cast<float>(y)});
        }
    }
    return out;
}

struct PyrLevel {
    int h = 0, w = 0;
    std::vector<float> img;
};

inline std::vector<PyrLevel> build_lk_pyramid(const float* src, int h, int w, int max_level = 3) {
    std::vector<PyrLevel> pyr;
    PyrLevel l0{h, w, std::vector<float>(src, src + static_cast<size_t>(h) * static_cast<size_t>(w))};
    pyr.push_back(std::move(l0));
    for (int lv = 1; lv <= max_level; ++lv) {
        const int ph = pyr.back().h, pw = pyr.back().w;
        const int nh = ph / 2, nw = pw / 2;
        if (nh < 18 || nw < 18) break;
        std::vector<float> sm(static_cast<size_t>(ph) * static_cast<size_t>(pw));
        blur_2d_1ch(pyr.back().img.data(), sm.data(), ph, pw, 1.0f);
        PyrLevel nl{nh, nw, std::vector<float>(static_cast<size_t>(nh) * static_cast<size_t>(nw))};
        for (int y = 0; y < nh; ++y) {
            for (int x = 0; x < nw; ++x) {
                nl.img[static_cast<size_t>(y) * nw + x] = 0.25f * (
                    sm[static_cast<size_t>(2 * y) * pw + 2 * x] +
                    sm[static_cast<size_t>(2 * y) * pw + 2 * x + 1] +
                    sm[static_cast<size_t>(2 * y + 1) * pw + 2 * x] +
                    sm[static_cast<size_t>(2 * y + 1) * pw + 2 * x + 1]);
            }
        }
        pyr.push_back(std::move(nl));
    }
    return pyr;
}

inline void calc_pyr_lk(
    const std::vector<PyrLevel>& pa,
    const std::vector<PyrLevel>& pb,
    const std::vector<Pt2f>& pts_a,
    const std::vector<Pt2f>& init_b,
    std::vector<Pt2f>& out_b,
    std::vector<uint8_t>& status
) {
    const size_t n = pts_a.size();
    out_b = init_b;
    status.assign(n, 1u);
    if (pa.empty() || pa.size() != pb.size() || n == 0) return;
    const int top_lv = static_cast<int>(pa.size()) - 1;
    constexpr int R = 8;
    constexpr int W = 2 * R + 1;
    std::array<float, W * W> tpl_val{}, tpl_gx{}, tpl_gy{};

    for (size_t i = 0; i < n; ++i) {
        const float top_sc = std::ldexp(1.0f, -top_lv);
        float qx = init_b[i].x * top_sc;
        float qy = init_b[i].y * top_sc;
        bool ok = true;
        for (int lv = top_lv; lv >= 0; --lv) {
            const float sc = std::ldexp(1.0f, -lv);
            const float px = pts_a[i].x * sc;
            const float py = pts_a[i].y * sc;
            const auto& la = pa[static_cast<size_t>(lv)];
            const auto& lb = pb[static_cast<size_t>(lv)];
            if (px < 1.0f || py < 1.0f || px >= static_cast<float>(la.w - 1) || py >= static_cast<float>(la.h - 1)) {
                ok = false;
                break;
            }
            double gxx = 0.0, gxy = 0.0, gyy = 0.0;
            int idx = 0;
            for (int dy = -R; dy <= R; ++dy) {
                const float ay = py + static_cast<float>(dy);
                for (int dx = -R; dx <= R; ++dx, ++idx) {
                    const float ax = px + static_cast<float>(dx);
                    const float v = sample_reflect101(la.img.data(), la.h, la.w, ax, ay);
                    const float gx = 0.5f * (sample_reflect101(la.img.data(), la.h, la.w, ax + 1.0f, ay) -
                                             sample_reflect101(la.img.data(), la.h, la.w, ax - 1.0f, ay));
                    const float gy = 0.5f * (sample_reflect101(la.img.data(), la.h, la.w, ax, ay + 1.0f) -
                                             sample_reflect101(la.img.data(), la.h, la.w, ax, ay - 1.0f));
                    tpl_val[static_cast<size_t>(idx)] = v;
                    tpl_gx[static_cast<size_t>(idx)] = gx;
                    tpl_gy[static_cast<size_t>(idx)] = gy;
                    gxx += static_cast<double>(gx) * gx;
                    gxy += static_cast<double>(gx) * gy;
                    gyy += static_cast<double>(gy) * gy;
                }
            }
            const double tr = gxx + gyy;
            const double disc = std::hypot(gxx - gyy, 2.0 * gxy);
            const double lmin = 0.5 * (tr - disc);
            const double det = gxx * gyy - gxy * gxy;
            if (lmin < 1e-3 * static_cast<double>(W * W) || det < 1e-8) {
                ok = false;
                break;
            }
            const double inv_det = 1.0 / det;
            for (int it = 0; it < 25; ++it) {
                if (qx < -static_cast<float>(R) || qy < -static_cast<float>(R) ||
                    qx >= static_cast<float>(lb.w + R) || qy >= static_cast<float>(lb.h + R)) {
                    ok = false;
                    break;
                }
                double bx = 0.0, by = 0.0;
                int k = 0;
                for (int dy = -R; dy <= R; ++dy) {
                    const float sy = qy + static_cast<float>(dy);
                    for (int dx = -R; dx <= R; ++dx, ++k) {
                        const float sx = qx + static_cast<float>(dx);
                        const double err = static_cast<double>(tpl_val[static_cast<size_t>(k)]) -
                                           static_cast<double>(sample_reflect101(lb.img.data(), lb.h, lb.w, sx, sy));
                        bx += err * static_cast<double>(tpl_gx[static_cast<size_t>(k)]);
                        by += err * static_cast<double>(tpl_gy[static_cast<size_t>(k)]);
                    }
                }
                const float du = static_cast<float>((gyy * bx - gxy * by) * inv_det);
                const float dv = static_cast<float>((gxx * by - gxy * bx) * inv_det);
                qx += du;
                qy += dv;
                if (du * du + dv * dv < 1e-4f) break;
            }
            if (!ok) break;
            if (lv > 0) { qx *= 2.0f; qy *= 2.0f; }
        }
        if (!ok || !std::isfinite(qx) || !std::isfinite(qy)) {
            status[i] = 0u;
        } else {
            out_b[i] = {qx, qy};
        }
    }
}

inline bool fit_affine_lsq(
    const std::vector<Pt2f>& p, const std::vector<Pt2f>& q,
    const std::vector<uint8_t>& mask, Affine2D& out
) noexcept {
    double ATA[3][3]{}, ATbx[3]{}, ATby[3]{};
    int cnt = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (!mask[i]) continue;
        const double b[3] = {p[i].x, p[i].y, 1.0};
        for (int r = 0; r < 3; ++r) {
            ATbx[r] += b[r] * q[i].x;
            ATby[r] += b[r] * q[i].y;
            for (int c = 0; c < 3; ++c) ATA[r][c] += b[r] * b[c];
        }
        ++cnt;
    }
    if (cnt < 3) return false;
    double ATA2[3][3]{}, sx[3]{}, sy[3]{};
    std::memcpy(ATA2, ATA, sizeof(ATA));
    if (!solve3x3_d(ATA, ATbx, sx) || !solve3x3_d(ATA2, ATby, sy)) return false;
    for (int c = 0; c < 3; ++c) {
        out.m[0][c] = static_cast<float>(sx[c]);
        out.m[1][c] = static_cast<float>(sy[c]);
    }
    return true;
}

inline std::vector<Affine2D> fit_piecewise_affines(const float* a, const float* b, int h, int w) {
    const int yc = h / 2, xc = w / 2;
    const int ry = std::max(6, h / 5), rx = std::max(6, w / 5);
    std::vector<float> tpl(static_cast<size_t>(2 * ry) * static_cast<size_t>(2 * rx));
    for (int r = 0; r < 2 * ry; ++r) {
        std::copy_n(a + static_cast<size_t>(yc - ry + r) * static_cast<size_t>(w) + static_cast<size_t>(xc - rx),
                    static_cast<size_t>(2 * rx), tpl.data() + static_cast<size_t>(r) * static_cast<size_t>(2 * rx));
    }
    const auto loc = locate_zncc_window(b, h, w, tpl.data(), 2 * ry, 2 * rx, xc - rx, yc - ry, std::max(h, w), 12);
    const float dx = static_cast<float>(loc.px - (xc - rx));
    const float dy = static_cast<float>(loc.py - (yc - ry));
    Affine2D scale0;
    scale0.m[0][2] = dx;
    scale0.m[1][2] = dy;

    const size_t np = static_cast<size_t>(h) * static_cast<size_t>(w);
    std::vector<float> av(a, a + np);
    const float lo = quantile_copy(av, 0.015f);
    const float hi = quantile_copy(av, 0.985f);
    const float sc_u = 246.0f / std::max(0.002f, hi - lo);
    std::vector<float> aa(np), bb(np);
    for (size_t i = 0; i < np; ++i) {
        aa[i] = std::clamp((a[i] - lo) * sc_u + 4.0f, 0.0f, 255.0f);
        bb[i] = std::clamp((b[i] - lo) * sc_u + 4.0f, 0.0f, 255.0f);
    }

    auto p_all = detect_shi_tomasi_and_grid(aa.data(), h, w);
    if (p_all.size() < 12u) return {scale0};
    std::vector<Pt2f> init_q(p_all.size());
    for (size_t i = 0; i < p_all.size(); ++i) init_q[i] = {p_all[i].x + dx, p_all[i].y + dy};

    const auto pyr_a = build_lk_pyramid(aa.data(), h, w, 3);
    const auto pyr_b = build_lk_pyramid(bb.data(), h, w, 3);
    std::vector<Pt2f> q_all, back_all;
    std::vector<uint8_t> st_f, st_b;
    calc_pyr_lk(pyr_a, pyr_b, p_all, init_q, q_all, st_f);
    calc_pyr_lk(pyr_b, pyr_a, q_all, p_all, back_all, st_b);

    std::vector<Pt2f> p, q;
    p.reserve(p_all.size());
    q.reserve(p_all.size());
    for (size_t i = 0; i < p_all.size(); ++i) {
        if (!st_f[i] || !st_b[i]) continue;
        const float fb = std::hypot(back_all[i].x - p_all[i].x, back_all[i].y - p_all[i].y);
        if (fb < 1.25f && q_all[i].x > 3.0f && q_all[i].y > 3.0f &&
            q_all[i].x < static_cast<float>(w - 4) && q_all[i].y < static_cast<float>(h - 4)) {
            p.push_back(p_all[i]);
            q.push_back(q_all[i]);
        }
    }

    std::vector<Affine2D> result;
    uint64_t rng = 41ULL * 6364136223846793005ULL + 1442695040888963407ULL;
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32);
    };

    for (int hyp = 0; hyp < 3; ++hyp) {
        const size_t m_sz = p.size();
        if (m_sz < 12u) break;
        int best_inl = 0;
        double best_score = 1e30;
        Affine2D best_m{};
        int max_iters = 900;
        std::vector<uint8_t> tri_mask(m_sz, 0u);
        for (int it = 0; it < max_iters; ++it) {
            const size_t i0 = next_u32() % m_sz;
            size_t i1 = next_u32() % m_sz;
            size_t i2 = next_u32() % m_sz;
            if (i0 == i1 || i0 == i2 || i1 == i2) continue;
            const double area2 = std::abs(
                static_cast<double>(p[i1].x - p[i0].x) * (p[i2].y - p[i0].y) -
                static_cast<double>(p[i1].y - p[i0].y) * (p[i2].x - p[i0].x));
            if (area2 < 4.0) continue;
            tri_mask[i0] = tri_mask[i1] = tri_mask[i2] = 1u;
            Affine2D cand{};
            const bool ok = fit_affine_lsq(p, q, tri_mask, cand);
            tri_mask[i0] = tri_mask[i1] = tri_mask[i2] = 0u;
            if (!ok) continue;
            int inl = 0;
            double score = 0.0;
            for (size_t k = 0; k < m_sz; ++k) {
                const float rx_k = cand.m[0][0] * p[k].x + cand.m[0][1] * p[k].y + cand.m[0][2] - q[k].x;
                const float ry_k = cand.m[1][0] * p[k].x + cand.m[1][1] * p[k].y + cand.m[1][2] - q[k].y;
                const float r2 = rx_k * rx_k + ry_k * ry_k;
                if (r2 < 0.95f * 0.95f) {
                    ++inl;
                    score += r2;
                } else {
                    score += 0.95 * 0.95;
                }
            }
            if (inl > best_inl || (inl == best_inl && score < best_score)) {
                best_inl = inl;
                best_score = score;
                best_m = cand;
                if (inl >= 12) {
                    const double w_rat = static_cast<double>(inl) / static_cast<double>(m_sz);
                    const double p_no = std::max(1e-12, 1.0 - w_rat * w_rat * w_rat);
                    const int dyn = static_cast<int>(std::ceil(std::log(1.0 - 0.995) / std::log(p_no)));
                    max_iters = std::clamp(dyn, 64, 900);
                }
            }
        }
        if (best_inl < 12) break;
        std::vector<uint8_t> accept(m_sz, 0u);
        for (int ref_it = 0; ref_it < 10; ++ref_it) {
            int cnt = 0;
            for (size_t k = 0; k < m_sz; ++k) {
                const float rx_k = best_m.m[0][0] * p[k].x + best_m.m[0][1] * p[k].y + best_m.m[0][2] - q[k].x;
                const float ry_k = best_m.m[1][0] * p[k].x + best_m.m[1][1] * p[k].y + best_m.m[1][2] - q[k].y;
                accept[k] = (rx_k * rx_k + ry_k * ry_k < 0.95f * 0.95f) ? 1u : 0u;
                cnt += accept[k];
            }
            if (cnt < 12 || !fit_affine_lsq(p, q, accept, best_m)) break;
        }
        int final_inl = 0;
        float xmin = 1e30f, xmax = -1e30f, ymin = 1e30f, ymax = -1e30f;
        for (size_t k = 0; k < m_sz; ++k) {
            const float rx_k = best_m.m[0][0] * p[k].x + best_m.m[0][1] * p[k].y + best_m.m[0][2] - q[k].x;
            const float ry_k = best_m.m[1][0] * p[k].x + best_m.m[1][1] * p[k].y + best_m.m[1][2] - q[k].y;
            accept[k] = (rx_k * rx_k + ry_k * ry_k < 0.95f * 0.95f) ? 1u : 0u;
            if (accept[k]) {
                ++final_inl;
                xmin = std::min(xmin, p[k].x); xmax = std::max(xmax, p[k].x);
                ymin = std::min(ymin, p[k].y); ymax = std::max(ymax, p[k].y);
            }
        }
        if (final_inl < 12) break;
        const float det = best_m.m[0][0] * best_m.m[1][1] - best_m.m[0][1] * best_m.m[1][0];
        if (det > 0.83f && det < 1.20f && (xmax - xmin) > 15.0f && (ymax - ymin) > 15.0f) {
            result.push_back(best_m);
        }
        std::vector<Pt2f> np_rem, nq_rem;
        for (size_t k = 0; k < m_sz; ++k) {
            if (!accept[k]) {
                np_rem.push_back(p[k]);
                nq_rem.push_back(q[k]);
            }
        }
        p = std::move(np_rem);
        q = std::move(nq_rem);
    }
    if (result.empty()) result.push_back(scale0);
    return result;
}

struct OneWayField {
    std::vector<float> u, v, cost;
};

inline std::pair<std::array<OneWayField, 2>, std::pair<int, float>> one_way_surface(
    const float* a, const float* b, int h, int w
) {
    const size_t np = static_cast<size_t>(h) * static_cast<size_t>(w);
    const auto ms = fit_piecewise_affines(a, b, h, w);

    std::vector<float> a_blur14(np), det_v(np);
    blur_2d_1ch(a, a_blur14.data(), h, w, 1.4f);
    for (size_t i = 0; i < np; ++i) det_v[i] = a[i] - a_blur14[i];
    const float med_d = median_copy(det_v);
    for (size_t i = 0; i < np; ++i) det_v[i] = std::fabs(det_v[i] - med_d);
    const float noise = std::max(0.0005f, 1.4826f * median_copy(std::move(det_v)));

    std::vector<float> a_sq(np), a_b3(np), a_sq_b3(np), den(np);
    for (size_t i = 0; i < np; ++i) a_sq[i] = a[i] * a[i];
    blur_2d_1ch(a, a_b3.data(), h, w, 3.0f);
    blur_2d_1ch(a_sq.data(), a_sq_b3.data(), h, w, 3.0f);
    for (size_t i = 0; i < np; ++i) {
        const float var = std::max(0.0f, a_sq_b3[i] - a_b3[i] * a_b3[i]);
        den[i] = 3.0f * noise * noise + 0.065f * var + 1e-7f;
    }

    std::vector<OneWayField> cands(ms.size());
    std::vector<float> tmp_c(np);
    for (size_t k = 0; k < ms.size(); ++k) {
        auto& cf = cands[k];
        cf.u.resize(np); cf.v.resize(np); cf.cost.resize(np);
        const auto& m = ms[k].m;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                const float u = m[0][0] * static_cast<float>(x) + m[0][1] * static_cast<float>(y) + m[0][2];
                const float v = m[1][0] * static_cast<float>(x) + m[1][1] * static_cast<float>(y) + m[1][2];
                cf.u[i] = u;
                cf.v[i] = v;
                const float diff = sample_reflect101(b, h, w, u, v) - a[i];
                tmp_c[i] = std::min((diff * diff) / den[i], 40.0f);
            }
        }
        blur_2d_1ch(tmp_c.data(), cf.cost.data(), h, w, 2.0f);
    }

    OneWayField lay;
    lay.u.resize(np); lay.v.resize(np); lay.cost.resize(np);
    size_t sec_cnt = 0;
    for (size_t i = 0; i < np; ++i) {
        size_t best_k = 0;
        float best_c = cands[0].cost[i];
        for (size_t k = 1; k < cands.size(); ++k) {
            const float ck = cands[k].cost[i] + 0.12f;
            if (ck < best_c) { best_c = ck; best_k = k; }
        }
        lay.u[i] = cands[best_k].u[i];
        lay.v[i] = cands[best_k].v[i];
        if (best_k != 0u) ++sec_cnt;
    }

    std::vector<float> bb(np), d(np), wi(np);
    for (size_t i = 0; i < np; ++i) {
        bb[i] = sample_reflect101(b, h, w, lay.u[i], lay.v[i]);
        d[i] = a[i] - bb[i];
        wi[i] = 1.0f / std::sqrt(1.0f + std::min((d[i] * d[i]) / den[i], 80.0f));
    }
    std::vector<float> w_gxx(np), w_gyy(np), w_gxy(np), w_gxd(np), w_gyd(np);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
            const float gx = (x == 0) ? (bb[i + 1] - bb[i])
                           : ((x + 1 == w) ? (bb[i] - bb[i - 1]) : 0.5f * (bb[i + 1] - bb[i - 1]));
            const float gy = (y == 0) ? (bb[i + w] - bb[i])
                           : ((y + 1 == h) ? (bb[i] - bb[i - w]) : 0.5f * (bb[i + w] - bb[i - w]));
            const float w_i = wi[i];
            w_gxx[i] = w_i * gx * gx;
            w_gyy[i] = w_i * gy * gy;
            w_gxy[i] = w_i * gx * gy;
            w_gxd[i] = w_i * gx * d[i];
            w_gyd[i] = w_i * gy * d[i];
        }
    }
    std::vector<float> aa(np), cc(np), ab(np), ex(np), ey(np);
    blur_2d_1ch(w_gxx.data(), aa.data(), h, w, 2.4f);
    blur_2d_1ch(w_gyy.data(), cc.data(), h, w, 2.4f);
    blur_2d_1ch(w_gxy.data(), ab.data(), h, w, 2.4f);
    blur_2d_1ch(w_gxd.data(), ex.data(), h, w, 2.4f);
    blur_2d_1ch(w_gyd.data(), ey.data(), h, w, 2.4f);

    const float reg = 0.10f * noise * noise + 1e-8f;
    for (size_t i = 0; i < np; ++i) {
        const float a_i = aa[i] + reg;
        const float c_i = cc[i] + reg;
        const float b_i = ab[i];
        const float nrm = std::max(a_i * c_i - b_i * b_i, 1e-18f);
        const float du = (c_i * ex[i] - b_i * ey[i]) / nrm;
        const float dv = (a_i * ey[i] - b_i * ex[i]) / nrm;
        const float fac = std::max(1.0f, std::hypot(du, dv) / 1.35f);
        lay.u[i] += du / fac;
        lay.v[i] += dv / fac;
        const float df = sample_reflect101(b, h, w, lay.u[i], lay.v[i]) - a[i];
        tmp_c[i] = std::min((df * df) / den[i], 40.0f);
    }
    blur_2d_1ch(tmp_c.data(), lay.cost.data(), h, w, 2.0f);

    return {{std::move(cands[0]), std::move(lay)},
            {static_cast<int>(ms.size()), static_cast<float>(sec_cnt) / static_cast<float>(np)}};
}

} // namespace detail

struct DonorSurfaceMapping {
    int h = 0, w = 0;
    std::vector<float> u, v, wt, ex, ey; // donor G2 grid -> anchor G2 grid
};

struct BidirectionalSurfaceResult {
    DonorSurfaceMapping glob;
    DonorSurfaceMapping layered;
    // Reverse mapping on anchor G2 grid (anchor -> donor) for Stage 3 / ds_flows rescue
    std::vector<float> anc_fy;
    std::vector<float> anc_fx;
    std::vector<float> anc_wt;
    int hypotheses = 1;
    float secondary_fraction = 0.0f;
};

// Bidirectional G2-only surface closure: donor_g2 (a) <-> anc_g2 (b) (surface.py:109-125)
inline BidirectionalSurfaceResult bidirectional_g2(
    const float* donor_g2, const float* anc_g2, int h, int w, bool identity = false
) {
    BidirectionalSurfaceResult res;
    const size_t np = static_cast<size_t>(h) * static_cast<size_t>(w);
    res.glob.h = res.layered.h = h;
    res.glob.w = res.layered.w = w;
    res.anc_fy.assign(np, 0.0f);
    res.anc_fx.assign(np, 0.0f);
    res.anc_wt.assign(np, 1.0f);
    if (identity || h < 16 || w < 16) {
        auto fill_id = [&](DonorSurfaceMapping& m) {
            m.u.resize(np); m.v.resize(np);
            m.wt.assign(np, 1.0f); m.ex.assign(np, 0.0f); m.ey.assign(np, 0.0f);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    m.u[i] = static_cast<float>(x);
                    m.v[i] = static_cast<float>(y);
                }
            }
        };
        fill_id(res.glob);
        fill_id(res.layered);
        return res;
    }

    auto [fwd, audit] = detail::one_way_surface(donor_g2, anc_g2, h, w);
    auto [rev, _] = detail::one_way_surface(anc_g2, donor_g2, h, w);
    res.hypotheses = audit.first;
    res.secondary_fraction = audit.second;

    auto close_map = [&](const detail::OneWayField& f, const detail::OneWayField& r, DonorSurfaceMapping& out) {
        out.u = f.u;
        out.v = f.v;
        out.wt.resize(np);
        out.ex.resize(np);
        out.ey.resize(np);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                const float u = f.u[i], v = f.v[i];
                const float ex_i = detail::sample_reflect101(r.u.data(), h, w, u, v) - static_cast<float>(x);
                const float ey_i = detail::sample_reflect101(r.v.data(), h, w, u, v) - static_cast<float>(y);
                const float e = std::hypot(ex_i, ey_i);
                const bool good = (u > 3.0f) && (v > 3.0f) &&
                                  (u < static_cast<float>(w - 4)) && (v < static_cast<float>(h - 4));
                out.wt[i] = good ? (1.0f / (1.0f + 0.33f * f.cost[i] + (e / 0.85f) * (e / 0.85f))) : 0.0f;
                const float cap = std::max(1.0f, e / 1.5f);
                out.ex[i] = ex_i / cap;
                out.ey[i] = ey_i / cap;
            }
        }
    };
    close_map(fwd[0], rev[0], res.glob);
    close_map(fwd[1], rev[1], res.layered);

    // Reverse closure on anchor grid (anchor -> donor)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
            const float rx = rev[1].u[i], ry = rev[1].v[i];
            const float ex_r = detail::sample_reflect101(fwd[1].u.data(), h, w, rx, ry) - static_cast<float>(x);
            const float ey_r = detail::sample_reflect101(fwd[1].v.data(), h, w, rx, ry) - static_cast<float>(y);
            const float e_r = std::hypot(ex_r, ey_r);
            const bool good_r = (rx > 3.0f) && (ry > 3.0f) &&
                                (rx < static_cast<float>(w - 4)) && (ry < static_cast<float>(h - 4));
            res.anc_fx[i] = rx - static_cast<float>(x);
            res.anc_fy[i] = ry - static_cast<float>(y);
            res.anc_wt[i] = good_r ? (1.0f / (1.0f + 0.33f * rev[1].cost[i] + (e_r / 0.85f) * (e_r / 0.85f))) : 0.0f;
        }
    }
    return res;
}

// === Observation Splats, 3-Node Quadrature IRLS-CG, DCT-II Passband Lock, and Two-Fold Support ===

struct ObsGroup {
    int col = 0;       // 0=R, 1=G, 2=B
    int fold = 0;      // 0=A, 1=B
    int shutter = 0;   // companion frame index
    bool is_g2 = false;
    std::vector<float> x, y, w, z, ex, ey;
};

// Gather donor observations from DonorSurfaceMapping into tile [tile_y0..tile_y0+th, tile_x0..tile_x0+tw)
inline void append_surface_observations(
    const float* donor_raw, int H1, int W1, const uint8_t cfa6x6[6][6],
    const DonorSurfaceMapping& mapping,
    int tile_y0, int tile_x0, int th, int tw,
    int fold, int shutter, float sat_ceil,
    std::vector<ObsGroup>& out_groups
) {
    const int Hh = H1 / 2, Wh = W1 / 2;
    if (!donor_raw || mapping.h != Hh || mapping.w != Wh || th <= 0 || tw <= 0) return;
    int g1_py = 0, g1_px = 1, g2_py = 1, g2_px = 0;
    bayer_green_sites(cfa6x6, g1_py, g1_px, g2_py, g2_px);

    std::vector<float> du(static_cast<size_t>(Hh) * static_cast<size_t>(Wh));
    std::vector<float> dv(du.size());
    for (int y = 0; y < Hh; ++y) {
        for (int x = 0; x < Wh; ++x) {
            const size_t i = static_cast<size_t>(y) * static_cast<size_t>(Wh) + static_cast<size_t>(x);
            du[i] = mapping.u[i] - static_cast<float>(x);
            dv[i] = mapping.v[i] - static_cast<float>(y);
        }
    }

    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            ObsGroup grp;
            grp.col = static_cast<int>(cfa6x6[j][i]);
            grp.fold = fold;
            grp.shutter = shutter;
            grp.is_g2 = (j == g2_py && i == g2_px);
            const float da = 0.5f * static_cast<float>(i - g2_px);
            const float db = 0.5f * static_cast<float>(j - g2_py);
            for (int y = 0; y < Hh; ++y) {
                const float b_c = static_cast<float>(y) + db;
                const float* rptr = donor_raw + static_cast<size_t>(2 * y + j) * static_cast<size_t>(W1);
                for (int x = 0; x < Wh; ++x) {
                    const float w = detail::sample_reflect101(mapping.wt.data(), Hh, Wh, static_cast<float>(x) + da, b_c);
                    if (w <= 0.004f) continue;
                    const float rv = rptr[2 * x + i];
                    if (!std::isfinite(rv) || rv >= sat_ceil) continue;
                    const float a_c = static_cast<float>(x) + da;
                    const float xx = 2.0f * detail::sample_reflect101(du.data(), Hh, Wh, a_c, b_c) +
                                     static_cast<float>(2 * x + i - tile_x0);
                    const float yy = 2.0f * detail::sample_reflect101(dv.data(), Hh, Wh, a_c, b_c) +
                                     static_cast<float>(2 * y + j - tile_y0);
                    if (xx >= -0.25f && yy >= -0.25f &&
                        xx <= static_cast<float>(tw) - 0.5005f && yy <= static_cast<float>(th) - 0.5005f) {
                        grp.x.push_back(xx);
                        grp.y.push_back(yy);
                        grp.w.push_back(w);
                        grp.z.push_back(rv);
                        grp.ex.push_back(detail::sample_reflect101(mapping.ex.data(), Hh, Wh, a_c, b_c));
                        grp.ey.push_back(detail::sample_reflect101(mapping.ey.data(), Hh, Wh, a_c, b_c));
                    }
                }
            }
            if (!grp.z.empty()) out_groups.push_back(std::move(grp));
        }
    }
}

// Gather donor observations for high-coverage static/HQ companions using anchor->donor flow (fy, fx, mw)
inline void append_flow_observations(
    const float* donor_raw, int H1, int W1, const uint8_t cfa6x6[6][6],
    const float* fy_h, const float* fx_h, const float* mw_h, bool is_static_zero,
    int tile_y0, int tile_x0, int th, int tw,
    int fold, int shutter, float sat_ceil,
    std::vector<ObsGroup>& out_groups,
    const float* lca_coeffs = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f
) {
    const int Hh = H1 / 2, Wh = W1 / 2;
    if (!donor_raw || Hh <= 0 || Wh <= 0 || th <= 0 || tw <= 0) return;
    int g1_py = 0, g1_px = 1, g2_py = 1, g2_px = 0;
    bayer_green_sites(cfa6x6, g1_py, g1_px, g2_py, g2_px);
    const bool has_lca_ois = (lca_coeffs != nullptr && inv_opt_r_1x > 0.0f) ||
                             (frame_ois_shifts != nullptr && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u);

    // Estimate bounding box in donor frame from anchor tile flow
    float min_dy = 0.0f, max_dy = 0.0f, min_dx = 0.0f, max_dx = 0.0f;
    if (!is_static_zero && fy_h && fx_h) {
        min_dy = 1e9f; max_dy = -1e9f; min_dx = 1e9f; max_dx = -1e9f;
        const int hr0 = std::clamp(tile_y0 / 2, 0, Hh - 1);
        const int hr1 = std::clamp((tile_y0 + th) / 2, hr0 + 1, Hh);
        const int hc0 = std::clamp(tile_x0 / 2, 0, Wh - 1);
        const int hc1 = std::clamp((tile_x0 + tw) / 2, hc0 + 1, Wh);
        for (int r = hr0; r < hr1; ++r) {
            for (int c = hc0; c < hc1; ++c) {
                const size_t hi = static_cast<size_t>(r) * static_cast<size_t>(Wh) + static_cast<size_t>(c);
                const float dy = 2.0f * fy_h[hi];
                const float dx = 2.0f * fx_h[hi];
                min_dy = std::min(min_dy, dy); max_dy = std::max(max_dy, dy);
                min_dx = std::min(min_dx, dx); max_dx = std::max(max_dx, dx);
            }
        }
    }
    if (has_lca_ois) {
        const float ry_c = static_cast<float>(tile_y0) + 0.5f * static_cast<float>(th) - opt_cy_1x;
        const float rx_c = static_cast<float>(tile_x0) + 0.5f * static_cast<float>(tw) - opt_cx_1x;
        const float rn_c = (rx_c * inv_opt_r_1x) * (rx_c * inv_opt_r_1x) + (ry_c * inv_opt_r_1x) * (ry_c * inv_opt_r_1x);
        float max_ch_pad = 0.0f;
        for (int b = 0; b < 2; ++b) {
            const float lca = (lca_coeffs && inv_opt_r_1x > 0.0f) ? (lca_coeffs[b * 2] + lca_coeffs[b * 2 + 1] * rn_c) : 0.0f;
            const float ois_y = (frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b * 2)] : 0.0f;
            const float ois_x = (frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b * 2 + 1)] : 0.0f;
            max_ch_pad = std::max(max_ch_pad, std::max(std::fabs(lca * ry_c + ois_y), std::fabs(lca * rx_c + ois_x)) + 1.0f);
        }
        min_dy -= max_ch_pad; max_dy += max_ch_pad;
        min_dx -= max_ch_pad; max_dx += max_ch_pad;
    }
    const int dy0 = std::max(0, (static_cast<int>(std::floor(tile_y0 + min_dy)) - 4) / 2);
    const int dy1 = std::min(Hh, (static_cast<int>(std::ceil(tile_y0 + th + max_dy)) + 5) / 2);
    const int dx0 = std::max(0, (static_cast<int>(std::floor(tile_x0 + min_dx)) - 4) / 2);
    const int dx1 = std::min(Wh, (static_cast<int>(std::ceil(tile_x0 + tw + max_dx)) + 5) / 2);

    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            ObsGroup grp;
            grp.col = static_cast<int>(cfa6x6[j][i]);
            grp.fold = fold;
            grp.shutter = shutter;
            grp.is_g2 = (j == g2_py && i == g2_px);
            const bool is_rb = has_lca_ois && (grp.col == 0 || grp.col == 2);
            const int b_ch = (grp.col == 2) ? 1 : 0;
            const float k1_ch = (is_rb && lca_coeffs && inv_opt_r_1x > 0.0f) ? lca_coeffs[b_ch * 2] : 0.0f;
            const float k2_ch = (is_rb && lca_coeffs && inv_opt_r_1x > 0.0f) ? lca_coeffs[b_ch * 2 + 1] : 0.0f;
            const float ois_dy = (is_rb && frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b_ch * 2)] : 0.0f;
            const float ois_dx = (is_rb && frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b_ch * 2 + 1)] : 0.0f;
            for (int ry = dy0; ry < dy1; ++ry) {
                const int yd = 2 * ry + j;
                const float* rptr = donor_raw + static_cast<size_t>(yd) * static_cast<size_t>(W1);
                for (int rx = dx0; rx < dx1; ++rx) {
                    const int xd = 2 * rx + i;
                    const float rv = rptr[xd];
                    if (!std::isfinite(rv) || rv >= sat_ceil) continue;
                    float ax = static_cast<float>(xd);
                    float ay = static_cast<float>(yd);
                    float w = 1.0f;
                    if ((!is_static_zero && fy_h && fx_h) || is_rb) {
                        for (int it = 0; it < 2; ++it) {
                            const float xh = (ax + 0.5f) * 0.5f - 0.5f;
                            const float yh = (ay + 0.5f) * 0.5f - 0.5f;
                            const float fx_v = (!is_static_zero && fx_h) ? (2.0f * detail::sample_clamped(fx_h, Hh, Wh, xh, yh)) : 0.0f;
                            const float fy_v = (!is_static_zero && fy_h) ? (2.0f * detail::sample_clamped(fy_h, Hh, Wh, xh, yh)) : 0.0f;
                            float lca_dx = 0.0f, lca_dy = 0.0f;
                            if (is_rb) {
                                const float dy_opt = ay - opt_cy_1x, dx_opt = ax - opt_cx_1x;
                                const float rn = (dx_opt * inv_opt_r_1x) * (dx_opt * inv_opt_r_1x) +
                                                 (dy_opt * inv_opt_r_1x) * (dy_opt * inv_opt_r_1x);
                                const float lca = k1_ch + k2_ch * rn;
                                lca_dy = lca * dy_opt + ois_dy;
                                lca_dx = lca * dx_opt + ois_dx;
                            }
                            ax = static_cast<float>(xd) - fx_v - lca_dx;
                            ay = static_cast<float>(yd) - fy_v - lca_dy;
                        }
                        if (!is_static_zero && mw_h) {
                            const float xh = (ax + 0.5f) * 0.5f - 0.5f;
                            const float yh = (ay + 0.5f) * 0.5f - 0.5f;
                            w = detail::sample_clamped(mw_h, Hh, Wh, xh, yh);
                        }
                    }
                    if (w <= 0.05f) continue;
                    const float xx = ax - static_cast<float>(tile_x0);
                    const float yy = ay - static_cast<float>(tile_y0);
                    if (xx >= -0.25f && yy >= -0.25f &&
                        xx <= static_cast<float>(tw) - 0.5005f && yy <= static_cast<float>(th) - 0.5005f) {
                        grp.x.push_back(xx);
                        grp.y.push_back(yy);
                        grp.w.push_back(w);
                        grp.z.push_back(rv);
                        grp.ex.push_back(0.0f);
                        grp.ey.push_back(0.0f);
                    }
                }
            }
            if (!grp.z.empty()) out_groups.push_back(std::move(grp));
        }
    }
}

namespace detail {

struct SparseTap {
    uint32_t k[4]{};
    float w[4]{};
};

struct MatrixFreeOp {
    int h = 0, w = 0;
    size_t n_obs = 0;
    int n_nodes = 1; // 1 or 3
    std::vector<SparseTap> taps; // [n_nodes * n_obs]
};

inline MatrixFreeOp build_operator(
    const float* x, const float* y, const float* ex, const float* ey,
    size_t n_obs, int th, int tw, int sc, bool uncertain
) {
    MatrixFreeOp op;
    op.h = th * sc;
    op.w = tw * sc;
    op.n_obs = n_obs;
    bool has_spread = false;
    if (uncertain && ex && ey) {
        for (size_t i = 0; i < n_obs; ++i) {
            if (std::fabs(ex[i]) + std::fabs(ey[i]) > 1e-5f) { has_spread = true; break; }
        }
    }
    op.n_nodes = has_spread ? 3 : 1;
    op.taps.resize(static_cast<size_t>(op.n_nodes) * n_obs);
    const float nodes_d[3] = {0.0f, 1.41421356f, -1.41421356f};
    const float nodes_w[3] = {has_spread ? 0.5f : 1.0f, 0.25f, 0.25f};
    const float max_u = static_cast<float>(op.w) - 1.0005f;
    const float max_v = static_cast<float>(op.h) - 1.0005f;

    for (int nd = 0; nd < op.n_nodes; ++nd) {
        const float d = nodes_d[nd];
        const float nw = nodes_w[nd];
        SparseTap* dst = op.taps.data() + static_cast<size_t>(nd) * n_obs;
        for (size_t m = 0; m < n_obs; ++m) {
            const float ux = std::clamp(static_cast<float>(sc) * (x[m] + (ex ? d * ex[m] : 0.0f)), 0.0f, max_u);
            const float vy = std::clamp(static_cast<float>(sc) * (y[m] + (ey ? d * ey[m] : 0.0f)), 0.0f, max_v);
            const int ix = static_cast<int>(ux);
            const int iy = static_cast<int>(vy);
            const float p = ux - static_cast<float>(ix);
            const float q = vy - static_cast<float>(iy);
            const uint32_t k0 = static_cast<uint32_t>(iy * op.w + ix);
            dst[m].k[0] = k0;
            dst[m].k[1] = k0 + 1u;
            dst[m].k[2] = k0 + static_cast<uint32_t>(op.w);
            dst[m].k[3] = k0 + static_cast<uint32_t>(op.w) + 1u;
            dst[m].w[0] = nw * (1.0f - p) * (1.0f - q);
            dst[m].w[1] = nw * p * (1.0f - q);
            dst[m].w[2] = nw * (1.0f - p) * q;
            dst[m].w[3] = nw * p * q;
        }
    }
    return op;
}

inline void op_forward(const MatrixFreeOp& op, const float* img, float* out) noexcept {
    std::fill_n(out, op.n_obs, 0.0f);
    for (int nd = 0; nd < op.n_nodes; ++nd) {
        const SparseTap* tp = op.taps.data() + static_cast<size_t>(nd) * op.n_obs;
        for (size_t m = 0; m < op.n_obs; ++m) {
            out[m] += tp[m].w[0] * img[tp[m].k[0]]
                    + tp[m].w[1] * img[tp[m].k[1]]
                    + tp[m].w[2] * img[tp[m].k[2]]
                    + tp[m].w[3] * img[tp[m].k[3]];
        }
    }
}

inline void op_adjoint(const MatrixFreeOp& op, const float* vec, float* out_img) noexcept {
    const size_t np = static_cast<size_t>(op.h) * static_cast<size_t>(op.w);
    std::fill_n(out_img, np, 0.0f);
    for (int nd = 0; nd < op.n_nodes; ++nd) {
        const SparseTap* tp = op.taps.data() + static_cast<size_t>(nd) * op.n_obs;
        for (size_t m = 0; m < op.n_obs; ++m) {
            const float vm = vec[m];
            out_img[tp[m].k[0]] += vm * tp[m].w[0];
            out_img[tp[m].k[1]] += vm * tp[m].w[1];
            out_img[tp[m].k[2]] += vm * tp[m].w[2];
            out_img[tp[m].k[3]] += vm * tp[m].w[3];
        }
    }
}

inline void neumann_lap(const float* a, float* b, int h, int w) noexcept {
    std::fill_n(b, static_cast<size_t>(h) * static_cast<size_t>(w), 0.0f);
    for (int y = 1; y < h; ++y) {
        const float* r1 = a + static_cast<size_t>(y) * w;
        const float* r0 = r1 - w;
        float* b1 = b + static_cast<size_t>(y) * w;
        float* b0 = b1 - w;
        for (int x = 0; x < w; ++x) {
            const float v = r1[x] - r0[x];
            b1[x] += v;
            b0[x] -= v;
        }
    }
    for (int y = 0; y < h; ++y) {
        const float* r = a + static_cast<size_t>(y) * w;
        float* br = b + static_cast<size_t>(y) * w;
        for (int x = 1; x < w; ++x) {
            const float v = r[x] - r[x - 1];
            br[x] += v;
            br[x - 1] -= v;
        }
    }
}

inline std::vector<float> initial_splat(const MatrixFreeOp& op, const float* w, const float* z) {
    const size_t np = static_cast<size_t>(op.h) * static_cast<size_t>(op.w);
    std::vector<float> wz(op.n_obs), num(np), den(np), b_num(np), b_den(np);
    for (size_t i = 0; i < op.n_obs; ++i) wz[i] = w[i] * z[i];
    op_adjoint(op, w, den.data());
    op_adjoint(op, wz.data(), num.data());
    blur_2d_1ch(num.data(), b_num.data(), op.h, op.w, 1.25f);
    blur_2d_1ch(den.data(), b_den.data(), op.h, op.w, 1.25f);
    for (size_t i = 0; i < np; ++i) b_num[i] /= std::max(1e-7f, b_den[i]);
    return b_num;
}

inline std::vector<float> solve_one_channel(
    const std::vector<ObsGroup>& groups, int col, int filter_fold, // -1 = all folds
    int th, int tw, int sc, bool uncertain,
    const float* native_2x_ch, float sigma
) {
    std::vector<float> sx, sy, sw, sz, sex, sey;
    size_t tot = 0;
    for (const auto& g : groups) {
        if (g.col == col && (filter_fold < 0 || g.fold == filter_fold)) tot += g.z.size();
    }
    const int oh = th * sc, ow = tw * sc;
    const size_t np = static_cast<size_t>(oh) * static_cast<size_t>(ow);
    if (tot == 0u) {
        return native_2x_ch ? std::vector<float>(native_2x_ch, native_2x_ch + np)
                            : std::vector<float>(np, 0.0f);
    }
    sx.reserve(tot); sy.reserve(tot); sw.reserve(tot); sz.reserve(tot); sex.reserve(tot); sey.reserve(tot);
    for (const auto& g : groups) {
        if (g.col != col || (filter_fold >= 0 && g.fold != filter_fold)) continue;
        sx.insert(sx.end(), g.x.begin(), g.x.end());
        sy.insert(sy.end(), g.y.begin(), g.y.end());
        sw.insert(sw.end(), g.w.begin(), g.w.end());
        sz.insert(sz.end(), g.z.begin(), g.z.end());
        sex.insert(sex.end(), g.ex.begin(), g.ex.end());
        sey.insert(sey.end(), g.ey.begin(), g.ey.end());
    }

    const auto op = build_operator(sx.data(), sy.data(), sex.data(), sey.data(), tot, th, tw, sc, uncertain);
    std::vector<float> x = native_2x_ch
        ? std::vector<float>(native_2x_ch, native_2x_ch + np)
        : initial_splat(op, sw.data(), sz.data());
    std::vector<float> adj_w0(np);
    op_adjoint(op, sw.data(), adj_w0.data());
    const float density = std::max(0.03f, median_copy(adj_w0));
    const float alpha = density * std::clamp((sc == 1 ? 0.024f : 0.039f) * (0.65f + sigma / 0.004f), 0.015f, 0.30f);
    const float beta = density * (sc == 1 ? 0.0f : 0.045f);

    std::vector<float> fwd(tot), e(tot), w(tot), we(tot);
    std::vector<float> diag(np), r(np), z_cg(np), p(np), q(np), l1(np), l2(np), diff_anc(np);

    for (int it = 0; it < 2; ++it) {
        op_forward(op, x.data(), fwd.data());
        const float hub = 3.5f * sigma + 0.0006f;
        for (size_t m = 0; m < tot; ++m) {
            e[m] = sz[m] - fwd[m];
            w[m] = (it == 0) ? sw[m] : (sw[m] / std::sqrt(1.0f + (e[m] / hub) * (e[m] / hub)));
            we[m] = w[m] * e[m];
        }
        op_adjoint(op, w.data(), diag.data());
        for (size_t i = 0; i < np; ++i) {
            diag[i] += 20.0f * alpha + beta + 1e-8f;
            diff_anc[i] = native_2x_ch ? (x[i] - native_2x_ch[i]) : x[i];
        }
        neumann_lap(diff_anc.data(), l1.data(), oh, ow);
        neumann_lap(l1.data(), l2.data(), oh, ow);
        op_adjoint(op, we.data(), r.data());
        double rr = 0.0;
        for (size_t i = 0; i < np; ++i) {
            r[i] -= alpha * l2[i] + beta * diff_anc[i];
            z_cg[i] = r[i] / diag[i];
            p[i] = z_cg[i];
            rr += static_cast<double>(r[i]) * static_cast<double>(z_cg[i]);
        }
        for (int cg = 0; cg < 11; ++cg) {
            if (rr < 1e-17) break;
            op_forward(op, p.data(), fwd.data());
            for (size_t m = 0; m < tot; ++m) fwd[m] *= w[m];
            op_adjoint(op, fwd.data(), q.data());
            neumann_lap(p.data(), l1.data(), oh, ow);
            neumann_lap(l1.data(), l2.data(), oh, ow);
            double pq = 0.0;
            for (size_t i = 0; i < np; ++i) {
                q[i] += alpha * l2[i] + beta * p[i];
                pq += static_cast<double>(p[i]) * static_cast<double>(q[i]);
            }
            const float step = static_cast<float>(rr / std::max(1e-22, pq));
            double r1 = 0.0;
            for (size_t i = 0; i < np; ++i) {
                x[i] += step * p[i];
                r[i] -= step * q[i];
                z_cg[i] = r[i] / diag[i];
                r1 += static_cast<double>(r[i]) * static_cast<double>(z_cg[i]);
            }
            const float b_cg = static_cast<float>(r1 / rr);
            for (size_t i = 0; i < np; ++i) p[i] = z_cg[i] + b_cg * p[i];
            rr = r1;
        }
    }
    return x;
}

inline std::array<float, 3> estimate_obs_noise(const std::vector<ObsGroup>& groups, int th, int tw) {
    std::array<float, 3> out{0.001f, 0.001f, 0.001f};
    for (int c = 0; c < 3; ++c) {
        std::vector<float> sx, sy, sw, sz;
        for (const auto& g : groups) {
            if (g.col != c) continue;
            sx.insert(sx.end(), g.x.begin(), g.x.end());
            sy.insert(sy.end(), g.y.begin(), g.y.end());
            sw.insert(sw.end(), g.w.begin(), g.w.end());
            sz.insert(sz.end(), g.z.begin(), g.z.end());
        }
        if (sz.size() < 8u) continue;
        const auto op = build_operator(sx.data(), sy.data(), nullptr, nullptr, sz.size(), th, tw, 1, false);
        const auto init = initial_splat(op, sw.data(), sz.data());
        std::vector<float> pred(sz.size());
        op_forward(op, init.data(), pred.data());
        for (size_t i = 0; i < sz.size(); ++i) pred[i] = sz[i] - pred[i];
        const float med = median_copy(pred);
        for (float& v : pred) v = std::fabs(v - med);
        out[static_cast<size_t>(c)] = std::max(0.00035f, 1.4826f * median_copy(std::move(pred)));
    }
    return out;
}

// 1D Fourier resample by 2x (exact match to scipy.signal.resample(x, 2*n))
inline void fourier_upsample_1d(const double* x, int n, double* y2) {
    thread_local std::vector<std::complex<double>> fx, fy;
    fx.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) fx[static_cast<size_t>(i)] = {x[i], 0.0};
    fft_any(fx.data(), n, false);
    const int n2 = 2 * n;
    fy.assign(static_cast<size_t>(n2), {0.0, 0.0});
    fy[0] = fx[0] * 2.0;
    const int half = n / 2;
    for (int k = 1; k < half; ++k) {
        fy[static_cast<size_t>(k)] = fx[static_cast<size_t>(k)] * 2.0;
        fy[static_cast<size_t>(n2 - k)] = fx[static_cast<size_t>(n - k)] * 2.0;
    }
    if ((n & 1) == 0) {
        fy[static_cast<size_t>(half)] = fx[static_cast<size_t>(half)];
        fy[static_cast<size_t>(n2 - half)] = fx[static_cast<size_t>(half)];
    } else {
        fy[static_cast<size_t>(half)] = fx[static_cast<size_t>(half)] * 2.0;
        fy[static_cast<size_t>(n2 - half)] = fx[static_cast<size_t>(n - half)] * 2.0;
    }
    fft_any(fy.data(), n2, true);
    for (int i = 0; i < n2; ++i) y2[i] = fy[static_cast<size_t>(i)].real();
}

// Portable 4-row-unrolled float32 GEMM: C[M x N] = A[M x K] * B[K x N] (row-major, zero deps)
inline void sgemm_4row_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    int i = 0;
    for (; i + 3 < M; i += 4) {
        float* c0 = C + static_cast<size_t>(i + 0) * static_cast<size_t>(N);
        float* c1 = C + static_cast<size_t>(i + 1) * static_cast<size_t>(N);
        float* c2 = C + static_cast<size_t>(i + 2) * static_cast<size_t>(N);
        float* c3 = C + static_cast<size_t>(i + 3) * static_cast<size_t>(N);
        std::fill_n(c0, N, 0.0f);
        std::fill_n(c1, N, 0.0f);
        std::fill_n(c2, N, 0.0f);
        std::fill_n(c3, N, 0.0f);
        const float* a0 = A + static_cast<size_t>(i + 0) * static_cast<size_t>(K);
        const float* a1 = A + static_cast<size_t>(i + 1) * static_cast<size_t>(K);
        const float* a2 = A + static_cast<size_t>(i + 2) * static_cast<size_t>(K);
        const float* a3 = A + static_cast<size_t>(i + 3) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const float v0 = a0[k], v1 = a1[k], v2 = a2[k], v3 = a3[k];
            const float* bk = B + static_cast<size_t>(k) * static_cast<size_t>(N);
            for (int j = 0; j < N; ++j) {
                const float b = bk[j];
                c0[j] += v0 * b;
                c1[j] += v1 * b;
                c2[j] += v2 * b;
                c3[j] += v3 * b;
            }
        }
    }
    for (; i < M; ++i) {
        float* c0 = C + static_cast<size_t>(i) * static_cast<size_t>(N);
        std::fill_n(c0, N, 0.0f);
        const float* a0 = A + static_cast<size_t>(i) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const float v0 = a0[k];
            const float* bk = B + static_cast<size_t>(k) * static_cast<size_t>(N);
            for (int j = 0; j < N; ++j) c0[j] += v0 * bk[j];
        }
    }
}

struct DctFactorF32 {
    int n = 0;
    int m = 0;
    int mp = 0;
    std::vector<float> C;  // [n x mp]
    std::vector<float> CT; // [mp x n]
};

inline const DctFactorF32& get_dct_factor_f32(int n) {
    static std::mutex mu;
    static std::map<int, DctFactorF32> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;
    DctFactorF32 f;
    f.n = n;
    f.m = n / 2 + 1;
    f.mp = (f.m + 7) & ~7;
    f.C.assign(static_cast<size_t>(n) * static_cast<size_t>(f.mp), 0.0f);
    f.CT.assign(static_cast<size_t>(f.mp) * static_cast<size_t>(n), 0.0f);
    const double s0 = std::sqrt(1.0 / static_cast<double>(n));
    const double sk = std::sqrt(2.0 / static_cast<double>(n));
    for (int i = 0; i < n; ++i) {
        const double ang_base = kPi * (static_cast<double>(i) + 0.5) / static_cast<double>(n);
        f.C[static_cast<size_t>(i) * static_cast<size_t>(f.mp) + 0u] = static_cast<float>(s0);
        f.CT[static_cast<size_t>(i)] = static_cast<float>(s0);
        for (int k = 1; k < f.m; ++k) {
            const float v = static_cast<float>(sk * std::cos(ang_base * static_cast<double>(k)));
            f.C[static_cast<size_t>(i) * static_cast<size_t>(f.mp) + static_cast<size_t>(k)] = v;
            f.CT[static_cast<size_t>(k) * static_cast<size_t>(n) + static_cast<size_t>(i)] = v;
        }
    }
    return cache.emplace(n, std::move(f)).first->second;
}

struct FourierUp2OddF32 {
    int n1 = 0;
    std::vector<float> U;  // [n1 x n1]: odd_row[k] = sum_j U[k, j] * in[j]
    std::vector<float> UT; // [n1 x n1]: odd_col[k] = sum_j in[j] * UT[j, k]
};

inline const FourierUp2OddF32& get_fourier_up2_odd_f32(int n1, int pad) {
    static std::mutex mu;
    static std::map<std::pair<int, int>, FourierUp2OddF32> cache;
    std::lock_guard<std::mutex> lk(mu);
    const auto key = std::make_pair(n1, pad);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    const int p = n1 + 2 * pad;
    const int p2 = 2 * p;
    std::vector<double> delta(static_cast<size_t>(p), 0.0);
    std::vector<double> h0(static_cast<size_t>(p2), 0.0);
    delta[0] = 1.0;
    fourier_upsample_1d(delta.data(), p, h0.data());
    FourierUp2OddF32 mat;
    mat.n1 = n1;
    mat.UT.assign(static_cast<size_t>(n1) * static_cast<size_t>(n1), 0.0f);
    for (int j = 0; j < p; ++j) {
        const int src_col = mirror_101(j - pad, n1);
        float* row = mat.UT.data() + static_cast<size_t>(src_col) * static_cast<size_t>(n1);
        for (int k = 0; k < n1; ++k) {
            int idx = (2 * k + 1 + 2 * pad - 2 * j) % p2;
            if (idx < 0) idx += p2;
            row[k] += static_cast<float>(h0[static_cast<size_t>(idx)]);
        }
    }
    mat.U.resize(mat.UT.size());
    for (int r = 0; r < n1; ++r) {
        for (int c = 0; c < n1; ++c) {
            mat.U[static_cast<size_t>(r) * static_cast<size_t>(n1) + static_cast<size_t>(c)] =
                mat.UT[static_cast<size_t>(c) * static_cast<size_t>(n1) + static_cast<size_t>(r)];
        }
    }
    return cache.emplace(key, std::move(mat)).first->second;
}

} // namespace detail

// Reflect-padded Fourier 2x upsampler U(a) on native point grid: U(a)[::2, ::2] == a (inverse.py:8-13)
inline std::vector<float> upsample_2x_fourier_3ch(const float* rgb1, int h1, int w1) {
    const int h2 = 2 * h1, w2 = 2 * w1;
    std::vector<float> out(static_cast<size_t>(h2) * static_cast<size_t>(w2) * 3u, 0.0f);
    if (!rgb1 || h1 <= 0 || w1 <= 0) return out;
    const int pad = std::min(12, std::max(1, std::min(h1, w1) - 1));
    const int ph = h1 + 2 * pad, pw = w1 + 2 * pad;
    const int ph2 = 2 * ph, pw2 = 2 * pw;

    std::vector<double> mid(static_cast<size_t>(ph2) * static_cast<size_t>(pw));
    std::vector<double> col_in(static_cast<size_t>(ph)), col_out(static_cast<size_t>(ph2));
    std::vector<double> row_in(static_cast<size_t>(pw)), row_out(static_cast<size_t>(pw2));

    for (int ch = 0; ch < 3; ++ch) {
        for (int x = 0; x < pw; ++x) {
            const int sx = detail::mirror_101(x - pad, w1);
            for (int y = 0; y < ph; ++y) {
                const int sy = detail::mirror_101(y - pad, h1);
                col_in[static_cast<size_t>(y)] = static_cast<double>(
                    rgb1[(static_cast<size_t>(sy) * static_cast<size_t>(w1) + static_cast<size_t>(sx)) * 3u + static_cast<size_t>(ch)]);
            }
            detail::fourier_upsample_1d(col_in.data(), ph, col_out.data());
            for (int y2 = 0; y2 < ph2; ++y2) {
                mid[static_cast<size_t>(y2) * static_cast<size_t>(pw) + static_cast<size_t>(x)] = col_out[static_cast<size_t>(y2)];
            }
        }
        for (int y = 0; y < h2; ++y) {
            const double* mrow = mid.data() + static_cast<size_t>(y + 2 * pad) * static_cast<size_t>(pw);
            std::copy_n(mrow, static_cast<size_t>(pw), row_in.data());
            detail::fourier_upsample_1d(row_in.data(), pw, row_out.data());
            float* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(w2) * 3u;
            for (int x = 0; x < w2; ++x) {
                drow[static_cast<size_t>(x) * 3u + static_cast<size_t>(ch)] =
                    static_cast<float>(row_out[static_cast<size_t>(x + 2 * pad)]);
            }
        }
    }
    return out;
}

// Orthonormal 2D DCT-II Square-Nyquist Lowpass P_L zeroing modes ky > H2/2 || kx > W2/2 (anchored.py:11-17)
inline std::vector<float> dct2_lowpass_2x_3ch(const float* rgb2, int h2, int w2) {
    const size_t np = static_cast<size_t>(h2) * static_cast<size_t>(w2);
    std::vector<float> out(np * 3u, 0.0f);
    if (!rgb2 || h2 < 2 || w2 < 2) return out;

    if (h2 <= 768 && w2 <= 768) {
        const auto& PH = detail::get_dct_lowpass_proj(h2);
        const auto& PW = detail::get_dct_lowpass_proj(w2);
        std::vector<double> tmp(np * 3u, 0.0);
        // Horizontal: tmp[y, x, c] = sum_k rgb2[y, k, c] * PW[k, x]
        for (int y = 0; y < h2; ++y) {
            const float* srow = rgb2 + static_cast<size_t>(y) * static_cast<size_t>(w2) * 3u;
            double* trow = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(w2) * 3u;
            for (int x = 0; x < w2; ++x) {
                const double* pw = PW.data() + static_cast<size_t>(x) * static_cast<size_t>(w2);
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int k = 0; k < w2; ++k) {
                    const double w = pw[k];
                    s0 += w * static_cast<double>(srow[k * 3 + 0]);
                    s1 += w * static_cast<double>(srow[k * 3 + 1]);
                    s2 += w * static_cast<double>(srow[k * 3 + 2]);
                }
                trow[x * 3 + 0] = s0;
                trow[x * 3 + 1] = s1;
                trow[x * 3 + 2] = s2;
            }
        }
        // Vertical: out[y, x, c] = sum_k PH[y, k] * tmp[k, x, c]
        for (int y = 0; y < h2; ++y) {
            const double* ph = PH.data() + static_cast<size_t>(y) * static_cast<size_t>(h2);
            float* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(w2) * 3u;
            std::vector<double> acc(static_cast<size_t>(w2) * 3u, 0.0);
            for (int k = 0; k < h2; ++k) {
                const double w = ph[k];
                const double* trow = tmp.data() + static_cast<size_t>(k) * static_cast<size_t>(w2) * 3u;
                for (size_t j = 0; j < static_cast<size_t>(w2) * 3u; ++j) acc[j] += w * trow[j];
            }
            for (size_t j = 0; j < static_cast<size_t>(w2) * 3u; ++j) drow[j] = static_cast<float>(acc[j]);
        }
        return out;
    }

    // Large-dimension O(N log N) Makhoul+Bluestein DCT-II path
    const int ky_lim = h2 / 2, kx_lim = w2 / 2;
    std::vector<double> plane(np), r_in(static_cast<size_t>(w2)), r_out(static_cast<size_t>(w2));
    std::vector<double> c_in(static_cast<size_t>(h2)), c_out(static_cast<size_t>(h2));
    for (int ch = 0; ch < 3; ++ch) {
        for (int y = 0; y < h2; ++y) {
            for (int x = 0; x < w2; ++x) {
                r_in[static_cast<size_t>(x)] = static_cast<double>(
                    rgb2[(static_cast<size_t>(y) * static_cast<size_t>(w2) + static_cast<size_t>(x)) * 3u + static_cast<size_t>(ch)]);
            }
            detail::dct2_ortho_1d(r_in.data(), r_out.data(), w2);
            for (int x = kx_lim + 1; x < w2; ++x) r_out[static_cast<size_t>(x)] = 0.0;
            detail::idct2_ortho_1d(r_out.data(), plane.data() + static_cast<size_t>(y) * static_cast<size_t>(w2), w2);
        }
        for (int x = 0; x < w2; ++x) {
            for (int y = 0; y < h2; ++y) c_in[static_cast<size_t>(y)] = plane[static_cast<size_t>(y) * static_cast<size_t>(w2) + static_cast<size_t>(x)];
            detail::dct2_ortho_1d(c_in.data(), c_out.data(), h2);
            for (int y = ky_lim + 1; y < h2; ++y) c_out[static_cast<size_t>(y)] = 0.0;
            detail::idct2_ortho_1d(c_out.data(), c_in.data(), h2);
            for (int y = 0; y < h2; ++y) {
                out[(static_cast<size_t>(y) * static_cast<size_t>(w2) + static_cast<size_t>(x)) * 3u + static_cast<size_t>(ch)] =
                    static_cast<float>(c_in[static_cast<size_t>(y)]);
            }
        }
    }
    return out;
}

inline std::vector<float> dct2_highpass_2x_3ch(const float* rgb2, int h2, int w2) {
    auto low = dct2_lowpass_2x_3ch(rgb2, h2, w2);
    for (size_t i = 0; i < low.size(); ++i) low[i] = rgb2[i] - low[i];
    return low;
}

// Fast float32 factored DCT-II lowpass/highpass & odd-only Fourier 2x upsampler for tiled image passband locking
// (exact to <= 5.5e-7 vs double reference; double paths above stay bit-exact for paired_raw.v3 < 1e-8 leak gate).
inline std::vector<float> upsample_2x_fourier_3ch_f32(const float* rgb1, int h1, int w1) {
    if (!rgb1 || h1 < 2 || w1 < 2 || h1 > 384 || w1 > 384) {
        return upsample_2x_fourier_3ch(rgb1, h1, w1);
    }
    const int h2 = 2 * h1, w2 = 2 * w1;
    const int pad = std::min(12, std::max(1, std::min(h1, w1) - 1));
    const auto& uh = detail::get_fourier_up2_odd_f32(h1, pad);
    const auto& uw = detail::get_fourier_up2_odd_f32(w1, pad);
    const size_t np1 = static_cast<size_t>(h1) * static_cast<size_t>(w1);
    const size_t np2 = static_cast<size_t>(h2) * static_cast<size_t>(w2);
    thread_local std::vector<float> p_in, p_odd_x, mid_even, mid_odd;
    p_in.resize(3u * np1);
    p_odd_x.resize(3u * np1);
    mid_even.resize(static_cast<size_t>(h1) * static_cast<size_t>(w2));
    mid_odd.resize(static_cast<size_t>(h1) * static_cast<size_t>(w2));
    for (size_t i = 0; i < np1; ++i) {
        p_in[0u * np1 + i] = rgb1[i * 3u + 0u];
        p_in[1u * np1 + i] = rgb1[i * 3u + 1u];
        p_in[2u * np1 + i] = rgb1[i * 3u + 2u];
    }
    detail::sgemm_4row_f32(p_in.data(), uw.UT.data(), p_odd_x.data(), 3 * h1, w1, w1);
    std::vector<float> out(np2 * 3u);
    for (int c = 0; c < 3; ++c) {
        const float* pe = p_in.data() + static_cast<size_t>(c) * np1;
        const float* po = p_odd_x.data() + static_cast<size_t>(c) * np1;
        for (int y = 0; y < h1; ++y) {
            float* m = mid_even.data() + static_cast<size_t>(y) * static_cast<size_t>(w2);
            const float* re = pe + static_cast<size_t>(y) * static_cast<size_t>(w1);
            const float* ro = po + static_cast<size_t>(y) * static_cast<size_t>(w1);
            for (int x = 0; x < w1; ++x) {
                m[2 * x] = re[x];
                m[2 * x + 1] = ro[x];
            }
        }
        detail::sgemm_4row_f32(uh.U.data(), mid_even.data(), mid_odd.data(), h1, w2, h1);
        for (int y = 0; y < h1; ++y) {
            const float* re = mid_even.data() + static_cast<size_t>(y) * static_cast<size_t>(w2);
            const float* ro = mid_odd.data() + static_cast<size_t>(y) * static_cast<size_t>(w2);
            float* de = out.data() + static_cast<size_t>(2 * y) * static_cast<size_t>(w2) * 3u;
            float* do_ = out.data() + static_cast<size_t>(2 * y + 1) * static_cast<size_t>(w2) * 3u;
            for (int x = 0; x < w2; ++x) {
                de[static_cast<size_t>(x) * 3u + static_cast<size_t>(c)] = re[x];
                do_[static_cast<size_t>(x) * 3u + static_cast<size_t>(c)] = ro[x];
            }
        }
    }
    return out;
}

inline std::vector<float> dct2_lowpass_2x_3ch_f32(const float* rgb2, int h2, int w2) {
    if (!rgb2 || h2 < 2 || w2 < 2 || h2 > 768 || w2 > 768) {
        return dct2_lowpass_2x_3ch(rgb2, h2, w2);
    }
    const size_t np = static_cast<size_t>(h2) * static_cast<size_t>(w2);
    const auto& fh = detail::get_dct_factor_f32(h2);
    const auto& fw = detail::get_dct_factor_f32(w2);
    const int mh = fh.mp, mw = fw.mp;
    std::vector<float> out(np * 3u);
    thread_local std::vector<float> p_in, t1, z, t2, p_out;
    p_in.resize(3u * np);
    t1.resize(static_cast<size_t>(3 * h2) * static_cast<size_t>(mw));
    z.resize(static_cast<size_t>(mh) * static_cast<size_t>(mw));
    t2.resize(static_cast<size_t>(mh) * static_cast<size_t>(w2));
    p_out.resize(3u * np);
    for (size_t i = 0; i < np; ++i) {
        p_in[0u * np + i] = rgb2[i * 3u + 0u];
        p_in[1u * np + i] = rgb2[i * 3u + 1u];
        p_in[2u * np + i] = rgb2[i * 3u + 2u];
    }
    detail::sgemm_4row_f32(p_in.data(), fw.C.data(), t1.data(), 3 * h2, mw, w2);
    for (int c = 0; c < 3; ++c) {
        const float* t1c = t1.data() + static_cast<size_t>(c) * static_cast<size_t>(h2) * static_cast<size_t>(mw);
        detail::sgemm_4row_f32(fh.CT.data(), t1c, z.data(), mh, mw, h2);
        detail::sgemm_4row_f32(z.data(), fw.CT.data(), t2.data(), mh, w2, mw);
        detail::sgemm_4row_f32(fh.C.data(), t2.data(), p_out.data() + static_cast<size_t>(c) * np, h2, w2, mh);
    }
    for (size_t i = 0; i < np; ++i) {
        out[i * 3u + 0u] = p_out[0u * np + i];
        out[i * 3u + 1u] = p_out[1u * np + i];
        out[i * 3u + 2u] = p_out[2u * np + i];
    }
    return out;
}

inline std::vector<float> dct2_highpass_2x_3ch_f32(const float* rgb2, int h2, int w2) {
    auto low = dct2_lowpass_2x_3ch_f32(rgb2, h2, w2);
    for (size_t i = 0; i < low.size(); ++i) low[i] = rgb2[i] - low[i];
    return low;
}

// Compute cross-fold gain g1 or alias-subtracted outer gain g2 on non-G2 test observations (anchored.py:24-46)
inline std::vector<float> compute_cross_fold_gain(
    const std::array<std::vector<float>, 2>& fold_base_2x,   // [2][2*th * 2*tw * 3]
    const std::array<std::vector<float>, 2>& fold_change_2x, // [2][2*th * 2*tw * 3]
    const std::vector<ObsGroup>& test_obs,
    int th, int tw,
    const std::array<float, 3>& noise,
    bool spectral,
    bool fast_f32 = false
) {
    const size_t np1 = static_cast<size_t>(th) * static_cast<size_t>(tw);
    const size_t np2 = static_cast<size_t>(2 * th) * static_cast<size_t>(2 * tw);
    std::array<std::vector<float>, 6> moments;
    for (auto& m : moments) m.assign(np1 * 3u, 0.0f);

    for (int f = 0; f < 2; ++f) {
        const int test_fold = 1 - f;
        std::vector<float> alt_2x;
        if (spectral) {
            std::vector<float> sub1(np1 * 3u);
            for (int y = 0; y < th; ++y) {
                for (int x = 0; x < tw; ++x) {
                    const size_t i1 = (static_cast<size_t>(y) * static_cast<size_t>(tw) + static_cast<size_t>(x)) * 3u;
                    const size_t i2 = (static_cast<size_t>(2 * y) * static_cast<size_t>(2 * tw) + static_cast<size_t>(2 * x)) * 3u;
                    sub1[i1 + 0] = fold_change_2x[static_cast<size_t>(f)][i2 + 0];
                    sub1[i1 + 1] = fold_change_2x[static_cast<size_t>(f)][i2 + 1];
                    sub1[i1 + 2] = fold_change_2x[static_cast<size_t>(f)][i2 + 2];
                }
            }
            alt_2x = fast_f32
                ? upsample_2x_fourier_3ch_f32(sub1.data(), th, tw)
                : upsample_2x_fourier_3ch(sub1.data(), th, tw);
        }

        std::array<std::vector<float>, 3> base_c, chg_c, alt_c;
        for (int c = 0; c < 3; ++c) {
            base_c[static_cast<size_t>(c)].resize(np2);
            chg_c[static_cast<size_t>(c)].resize(np2);
            if (spectral) alt_c[static_cast<size_t>(c)].resize(np2);
            for (size_t i = 0; i < np2; ++i) {
                base_c[static_cast<size_t>(c)][i] = fold_base_2x[static_cast<size_t>(f)][i * 3u + static_cast<size_t>(c)];
                chg_c[static_cast<size_t>(c)][i] = fold_change_2x[static_cast<size_t>(f)][i * 3u + static_cast<size_t>(c)];
                if (spectral) alt_c[static_cast<size_t>(c)][i] = alt_2x[i * 3u + static_cast<size_t>(c)];
            }
        }

        std::vector<float> adj_tmp(np1);
        for (const auto& s : test_obs) {
            if (s.fold != test_fold || s.is_g2 || s.z.empty()) continue;
            const int c = s.col;
            const size_t m_sz = s.z.size();
            const auto op2 = detail::build_operator(s.x.data(), s.y.data(), nullptr, nullptr, m_sz, th, tw, 2, false);
            const auto cell = detail::build_operator(s.x.data(), s.y.data(), nullptr, nullptr, m_sz, th, tw, 1, false);
            std::vector<float> p(m_sz), r(m_sz), q(m_sz, 0.0f);
            detail::op_forward(op2, chg_c[static_cast<size_t>(c)].data(), p.data());
            detail::op_forward(op2, base_c[static_cast<size_t>(c)].data(), r.data());
            if (spectral) detail::op_forward(op2, alt_c[static_cast<size_t>(c)].data(), q.data());

            const float hub = 3.5f * noise[static_cast<size_t>(c)] + 0.0006f;
            std::array<std::vector<float>, 6> vals;
            for (auto& v : vals) v.resize(m_sz);
            for (size_t i = 0; i < m_sz; ++i) {
                const float ri = s.z[i] - r[i];
                const float wi = s.w[i] / std::sqrt(1.0f + (ri / hub) * (ri / hub));
                vals[0][i] = wi * p[i] * ri;
                vals[1][i] = wi * p[i] * p[i];
                vals[2][i] = wi * p[i] * q[i];
                vals[3][i] = wi * q[i] * q[i];
                vals[4][i] = wi * q[i] * ri;
                vals[5][i] = wi;
            }
            for (size_t k = 0; k < 6u; ++k) {
                detail::op_adjoint(cell, vals[k].data(), adj_tmp.data());
                for (size_t i = 0; i < np1; ++i) {
                    moments[k][i * 3u + static_cast<size_t>(c)] += adj_tmp[i];
                }
            }
        }
    }

    for (auto& arr : moments) {
        std::array<double, 3> means{0.0, 0.0, 0.0};
        for (size_t i = 0; i < np1; ++i) {
            means[0] += arr[i * 3u + 0];
            means[1] += arr[i * 3u + 1];
            means[2] += arr[i * 3u + 2];
        }
        for (double& m : means) m /= static_cast<double>(std::max<size_t>(1u, np1));
        std::vector<float> sm(arr.size());
        detail::blur_2d_3ch(arr.data(), sm.data(), th, tw, 10.0f);
        for (size_t i = 0; i < np1; ++i) {
            for (int c = 0; c < 3; ++c) {
                arr[i * 3u + static_cast<size_t>(c)] =
                    sm[i * 3u + static_cast<size_t>(c)] + static_cast<float>(0.025 * means[static_cast<size_t>(c)]);
            }
        }
    }

    std::vector<float> gain(np1 * 3u, 0.0f);
    for (size_t i = 0; i < np1; ++i) {
        for (int c = 0; c < 3; ++c) {
            const size_t o = i * 3u + static_cast<size_t>(c);
            const double pr = moments[0][o];
            const double pp = moments[1][o];
            const double pq = moments[2][o];
            const double qq = moments[3][o];
            const double qr = moments[4][o];
            const double mass = moments[5][o];
            const double ns = 0.08 * static_cast<double>(noise[static_cast<size_t>(c)]);
            const double ridge = mass * ns * ns + 1e-14;
            const double mix = spectral ? (pq / std::max(qq, 1e-14)) : 0.0;
            const double g = (pr - mix * qr) / std::max(pp - mix * pq + ridge, 1e-14);
            gain[o] = static_cast<float>(std::clamp(g, 0.0, 1.0));
        }
    }
    return gain;
}

// Synthesize passband-locked 2x: X_2 = U(X_1) + P_H[up_linear(g_2) * P_H(Y_2)] (anchored.py:49-53)
inline std::vector<float> synthesize_passband_locked_2x(
    const float* base_2x, // U(X_1) [2*th * 2*tw * 3]
    const float* cand_2x, // Y_2    [2*th * 2*tw * 3]
    const float* g2_1x,   // g_2    [th * tw * 3]
    int th, int tw,
    std::vector<float>* out_superband_obs_weight = nullptr,
    double* out_lowband_leak_rms = nullptr,
    bool fast_f32 = false
) {
    const int h2 = 2 * th, w2 = 2 * tw;
    const size_t np2 = static_cast<size_t>(h2) * static_cast<size_t>(w2);
    auto hy = fast_f32 ? dct2_highpass_2x_3ch_f32(cand_2x, h2, w2) : dct2_highpass_2x_3ch(cand_2x, h2, w2);
    std::vector<float> field(np2 * 3u);
    for (int y = 0; y < h2; ++y) {
        const float fy = static_cast<float>(y) * 0.5f;
        for (int x = 0; x < w2; ++x) {
            const float fx = static_cast<float>(x) * 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, tw - 1);
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, th - 1);
            const int x1 = std::min(tw - 1, x0 + 1);
            const int y1 = std::min(th - 1, y0 + 1);
            const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
            const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
            const size_t o2 = (static_cast<size_t>(y) * static_cast<size_t>(w2) + static_cast<size_t>(x)) * 3u;
            for (int c = 0; c < 3; ++c) {
                const float v00 = g2_1x[(static_cast<size_t>(y0) * static_cast<size_t>(tw) + static_cast<size_t>(x0)) * 3u + static_cast<size_t>(c)];
                const float v01 = g2_1x[(static_cast<size_t>(y0) * static_cast<size_t>(tw) + static_cast<size_t>(x1)) * 3u + static_cast<size_t>(c)];
                const float v10 = g2_1x[(static_cast<size_t>(y1) * static_cast<size_t>(tw) + static_cast<size_t>(x0)) * 3u + static_cast<size_t>(c)];
                const float v11 = g2_1x[(static_cast<size_t>(y1) * static_cast<size_t>(tw) + static_cast<size_t>(x1)) * 3u + static_cast<size_t>(c)];
                const float g = (1.0f - ty) * (v00 + tx * (v01 - v00)) + ty * (v10 + tx * (v11 - v10));
                field[o2 + static_cast<size_t>(c)] = g;
                hy[o2 + static_cast<size_t>(c)] *= g;
            }
        }
    }
    auto delta = fast_f32 ? dct2_highpass_2x_3ch_f32(hy.data(), h2, w2) : dct2_highpass_2x_3ch(hy.data(), h2, w2);
    if (out_lowband_leak_rms) {
        const auto leak = fast_f32 ? dct2_lowpass_2x_3ch_f32(delta.data(), h2, w2) : dct2_lowpass_2x_3ch(delta.data(), h2, w2);
        double ss = 0.0;
        for (float v : leak) ss += static_cast<double>(v) * static_cast<double>(v);
        *out_lowband_leak_rms = std::sqrt(ss / static_cast<double>(std::max<size_t>(1u, leak.size())));
    }
    if (out_superband_obs_weight) *out_superband_obs_weight = std::move(field);
    std::vector<float> out(np2 * 3u);
    for (size_t i = 0; i < np2 * 3u; ++i) out[i] = base_2x[i] + delta[i];
    return out;
}

struct ExposureSupportResult {
    std::vector<float> n_eff_rgb;          // [th * tw * 3]
    std::vector<float> n_eff_min_fold_rgb; // [th * tw * 3]
    std::vector<uint8_t> double_fold_support; // [th * tw * 3]
};

// Exposure support per shutter & fold (reference_roi.py:11-26)
inline ExposureSupportResult compute_exposure_support(
    const std::vector<ObsGroup>& obs, int th, int tw,
    size_t n_unique_comp, bool periodic_ambiguous
) {
    const size_t np = static_cast<size_t>(th) * static_cast<size_t>(tw);
    ExposureSupportResult res;
    res.n_eff_rgb.assign(np * 3u, 0.0f);
    res.n_eff_min_fold_rgb.assign(np * 3u, 0.0f);
    res.double_fold_support.assign(np * 3u, 0u);
    if (th <= 0 || tw <= 0 || obs.empty()) return res;

    std::array<std::vector<float>, 2> accum{std::vector<float>(np * 3u, 0.0f), std::vector<float>(np * 3u, 0.0f)};
    std::array<std::vector<float>, 2> squared{std::vector<float>(np * 3u, 0.0f), std::vector<float>(np * 3u, 0.0f)};

    std::vector<int> shutters;
    for (const auto& q : obs) {
        if (std::find(shutters.begin(), shutters.end(), q.shutter) == shutters.end()) {
            shutters.push_back(q.shutter);
        }
    }
    std::vector<float> splat_c(np), w_shutter(np * 3u), w_blur(np * 3u);
    for (int sh : shutters) {
        int fold = 0;
        std::fill(w_shutter.begin(), w_shutter.end(), 0.0f);
        for (const auto& q : obs) {
            if (q.shutter != sh || q.z.empty()) continue;
            fold = q.fold & 1;
            const auto cell = detail::build_operator(q.x.data(), q.y.data(), nullptr, nullptr, q.z.size(), th, tw, 1, false);
            detail::op_adjoint(cell, q.w.data(), splat_c.data());
            for (size_t i = 0; i < np; ++i) w_shutter[i * 3u + static_cast<size_t>(q.col)] += splat_c[i];
        }
        detail::blur_2d_3ch(w_shutter.data(), w_blur.data(), th, tw, 2.0f);
        for (size_t i = 0; i < np * 3u; ++i) {
            accum[static_cast<size_t>(fold)][i] += w_blur[i];
            squared[static_cast<size_t>(fold)][i] += w_blur[i] * w_blur[i];
        }
    }

    const float min_each = (n_unique_comp >= 8u)
        ? 3.0f
        : ((n_unique_comp >= 2u) ? std::min(3.0f, 0.35f * static_cast<float>(n_unique_comp)) : 999.0f);

    for (size_t i = 0; i < np * 3u; ++i) {
        const float a0 = accum[0][i], a1 = accum[1][i];
        const float s0 = squared[0][i], s1 = squared[1][i];
        const float e0 = (a0 * a0) / std::max(s0, 1e-10f);
        const float e1 = (a1 * a1) / std::max(s1, 1e-10f);
        const float tot_a = a0 + a1;
        res.n_eff_rgb[i] = (tot_a * tot_a) / std::max(s0 + s1, 1e-10f);
        res.n_eff_min_fold_rgb[i] = (n_unique_comp >= 2u) ? std::min(e0, e1) : 0.0f;
        res.double_fold_support[i] =
            (!periodic_ambiguous && n_unique_comp >= 2u &&
             e0 >= min_each && e1 >= min_each && a0 >= 0.15f && a1 >= 0.15f) ? 1u : 0u;
    }
    return res;
}

struct TileV3Evidence {
    std::vector<float> target_1x_rgb;           // [t * t * 3]
    std::vector<float> target_baseband_2x;      // [2t * 2t * 3] = U(X_1)
    std::vector<float> gt2x_rgb;                // [2t * 2t * 3]
    std::vector<float> sigma2x;                 // [2t * 2t]
    std::vector<float> n_eff_rgb;               // [t * t * 3]
    std::vector<float> n_eff_min_fold_rgb;      // [t * t * 3]
    std::vector<uint8_t> double_fold_support;   // [t * t * 3]
    std::vector<float> fold_diff_rgb;           // [t * t * 3]
    std::vector<float> local_motion_weight_rgb; // [t * t * 3]
    std::vector<float> superband_obs_weight_rgb;// [2t * 2t * 3]
    std::vector<float> fold_diff_outer_rgb;     // [2t * 2t * 3]
    std::vector<float> fold_alias_diff_rgb;     // [2t * 2t * 3]
    std::vector<uint8_t> superband_loss_mask;   // [2t * 2t * 3]
    double lowband_leak_rms = 0.0;
};

// Reconstruct 1x and/or passband-locked 2x + all paired_raw.v3 evidence planes on a [t x t] tile
// (supports haloed solving so tile boundaries have zero edge artifact).
inline TileV3Evidence reconstruct_tile_v3(
    const std::vector<ObsGroup>& glob_obs_halo,
    const std::vector<ObsGroup>& lay_obs_halo,
    int halo, int t,
    size_t n_unique_comp,
    bool periodic_ambiguous,
    bool use_motion_surface_1x,
    const float* hq_target_1x_halo, // optional [(t+2*halo) * (t+2*halo) * 3] when keeping HQ static 1x
    const uint8_t* valid_1x_tile,   // optional [t * t * 3]
    bool want_2x,
    double comp_sig0_sq, double comp_gain
) {
    TileV3Evidence out;
    const int hw = t + 2 * halo;
    const size_t np_h = static_cast<size_t>(hw) * static_cast<size_t>(hw);
    const size_t np_t = static_cast<size_t>(t) * static_cast<size_t>(t);
    const size_t np_2t = static_cast<size_t>(2 * t) * static_cast<size_t>(2 * t);

    const auto sig = detail::estimate_obs_noise(lay_obs_halo.empty() ? glob_obs_halo : lay_obs_halo, hw, hw);
    const auto& active_obs = lay_obs_halo.empty() ? glob_obs_halo : lay_obs_halo;

    auto pack_3ch = [](const std::array<std::vector<float>, 3>& ch, size_t n) {
        std::vector<float> v(n * 3u);
        for (size_t i = 0; i < n; ++i) {
            v[i * 3u + 0] = ch[0][i];
            v[i * 3u + 1] = ch[1][i];
            v[i * 3u + 2] = ch[2][i];
        }
        return v;
    };
    auto crop_1x_3ch = [&](const std::vector<float>& src) {
        std::vector<float> dst(np_t * 3u);
        for (int r = 0; r < t; ++r) {
            std::copy_n(src.data() + (static_cast<size_t>(r + halo) * static_cast<size_t>(hw) + static_cast<size_t>(halo)) * 3u,
                        static_cast<size_t>(t) * 3u,
                        dst.data() + static_cast<size_t>(r) * static_cast<size_t>(t) * 3u);
        }
        return dst;
    };
    auto crop_2x_3ch = [&](const std::vector<float>& src) {
        std::vector<float> dst(np_2t * 3u);
        const int hw2 = 2 * hw;
        for (int r = 0; r < 2 * t; ++r) {
            std::copy_n(src.data() + (static_cast<size_t>(r + 2 * halo) * static_cast<size_t>(hw2) + static_cast<size_t>(2 * halo)) * 3u,
                        static_cast<size_t>(2 * t) * 3u,
                        dst.data() + static_cast<size_t>(r) * static_cast<size_t>(2 * t) * 3u);
        }
        return dst;
    };

    const auto sup_h = compute_exposure_support(active_obs, hw, hw, n_unique_comp, periodic_ambiguous);
    out.n_eff_rgb = crop_1x_3ch(sup_h.n_eff_rgb);
    out.n_eff_min_fold_rgb = crop_1x_3ch(sup_h.n_eff_min_fold_rgb);
    out.double_fold_support.resize(np_t * 3u);
    for (int r = 0; r < t; ++r) {
        std::copy_n(sup_h.double_fold_support.data() +
                        (static_cast<size_t>(r + halo) * static_cast<size_t>(hw) + static_cast<size_t>(halo)) * 3u,
                    static_cast<size_t>(t) * 3u,
                    out.double_fold_support.data() + static_cast<size_t>(r) * static_cast<size_t>(t) * 3u);
    }

    std::vector<float> x1_halo(np_h * 3u, 0.0f);
    std::array<std::vector<float>, 2> fold_1x_halo;
    if (use_motion_surface_1x || !hq_target_1x_halo) {
        std::array<std::vector<float>, 3> n1_c, l1_c;
        for (int c = 0; c < 3; ++c) {
            n1_c[static_cast<size_t>(c)] = detail::solve_one_channel(glob_obs_halo, c, -1, hw, hw, 1, false, nullptr, sig[static_cast<size_t>(c)]);
            l1_c[static_cast<size_t>(c)] = detail::solve_one_channel(active_obs, c, -1, hw, hw, 1, true, nullptr, sig[static_cast<size_t>(c)]);
        }
        const auto n1_h = pack_3ch(n1_c, np_h);
        const auto l1_h = pack_3ch(l1_c, np_h);

        if (n_unique_comp >= 2u) {
            std::array<std::vector<float>, 2> gl_f, ly_f, up_gl, diff_up;
            for (int f = 0; f < 2; ++f) {
                std::array<std::vector<float>, 3> gf_c, lf_c;
                for (int c = 0; c < 3; ++c) {
                    gf_c[static_cast<size_t>(c)] = detail::solve_one_channel(glob_obs_halo, c, f, hw, hw, 1, false, nullptr, sig[static_cast<size_t>(c)]);
                    lf_c[static_cast<size_t>(c)] = detail::solve_one_channel(active_obs, c, f, hw, hw, 1, true, nullptr, sig[static_cast<size_t>(c)]);
                }
                gl_f[static_cast<size_t>(f)] = pack_3ch(gf_c, np_h);
                ly_f[static_cast<size_t>(f)] = pack_3ch(lf_c, np_h);
                up_gl[static_cast<size_t>(f)] = upsample_2x_fourier_3ch(gl_f[static_cast<size_t>(f)].data(), hw, hw);
                auto up_ly = upsample_2x_fourier_3ch(ly_f[static_cast<size_t>(f)].data(), hw, hw);
                diff_up[static_cast<size_t>(f)].resize(up_ly.size());
                for (size_t i = 0; i < up_ly.size(); ++i) diff_up[static_cast<size_t>(f)][i] = up_ly[i] - up_gl[static_cast<size_t>(f)][i];
            }
            const auto g1_h = compute_cross_fold_gain(up_gl, diff_up, active_obs, hw, hw, sig, false);
            for (size_t i = 0; i < np_h * 3u; ++i) x1_halo[i] = n1_h[i] + g1_h[i] * (l1_h[i] - n1_h[i]);
            for (int f = 0; f < 2; ++f) {
                fold_1x_halo[static_cast<size_t>(f)].resize(np_h * 3u);
                for (size_t i = 0; i < np_h * 3u; ++i) {
                    fold_1x_halo[static_cast<size_t>(f)][i] =
                        gl_f[static_cast<size_t>(f)][i] + g1_h[i] * (ly_f[static_cast<size_t>(f)][i] - gl_f[static_cast<size_t>(f)][i]);
                }
            }
            out.local_motion_weight_rgb = crop_1x_3ch(g1_h);
        } else {
            x1_halo = l1_h;
            fold_1x_halo[0] = l1_h;
            fold_1x_halo[1] = l1_h;
            out.local_motion_weight_rgb.assign(np_t * 3u, 0.0f);
        }
    } else {
        x1_halo.assign(hq_target_1x_halo, hq_target_1x_halo + np_h * 3u);
        out.local_motion_weight_rgb.assign(np_t * 3u, 0.0f);
        if (n_unique_comp >= 2u) {
            for (int f = 0; f < 2; ++f) {
                std::array<std::vector<float>, 3> lf_c;
                for (int c = 0; c < 3; ++c) {
                    lf_c[static_cast<size_t>(c)] = detail::solve_one_channel(active_obs, c, f, hw, hw, 1, false, nullptr, sig[static_cast<size_t>(c)]);
                }
                fold_1x_halo[static_cast<size_t>(f)] = pack_3ch(lf_c, np_h);
            }
        } else {
            fold_1x_halo[0] = x1_halo;
            fold_1x_halo[1] = x1_halo;
        }
    }

    out.target_1x_rgb = crop_1x_3ch(x1_halo);

    // 1x fold repeatability: sqrt(max(0, blur(0.25*(sides[0]-sides[1])^2, 3.0)))
    {
        std::vector<float> dsq(np_h * 3u), dsm(np_h * 3u);
        for (size_t i = 0; i < np_h * 3u; ++i) {
            const float d = fold_1x_halo[0][i] - fold_1x_halo[1][i];
            dsq[i] = 0.25f * d * d;
        }
        detail::blur_2d_3ch(dsq.data(), dsm.data(), hw, hw, 3.0f);
        for (float& v : dsm) v = std::sqrt(std::max(0.0f, v));
        out.fold_diff_rgb = crop_1x_3ch(dsm);
    }

    if (!want_2x) return out;

    // 2x baseband U(X_1) on tile: compute on haloed X_1 and crop so tile interior matches halo-continuous U(X_1),
    // while applying exact tile-domain DCT-II P_H so ||P_L(gt2x - target_baseband)||_rms < 1e-6!
    const auto up_x1_halo = upsample_2x_fourier_3ch(x1_halo.data(), hw, hw);
    out.target_baseband_2x = crop_2x_3ch(up_x1_halo);

    const size_t np_2h = static_cast<size_t>(2 * hw) * static_cast<size_t>(2 * hw);
    std::array<std::vector<float>, 3> base_2h_c, y2_all_c;
    for (int c = 0; c < 3; ++c) {
        base_2h_c[static_cast<size_t>(c)].resize(np_2h);
        for (size_t i = 0; i < np_2h; ++i) base_2h_c[static_cast<size_t>(c)][i] = up_x1_halo[i * 3u + static_cast<size_t>(c)];
        y2_all_c[static_cast<size_t>(c)] = detail::solve_one_channel(
            active_obs, c, -1, hw, hw, 2, use_motion_surface_1x, base_2h_c[static_cast<size_t>(c)].data(), sig[static_cast<size_t>(c)]);
    }
    const auto y2_all_halo = pack_3ch(y2_all_c, np_2h);
    const auto y2_tile = crop_2x_3ch(y2_all_halo);

    std::vector<float> g2_tile(np_t * 3u, 0.0f);
    std::array<std::vector<float>, 2> hi_fold_tile;
    if (n_unique_comp >= 2u && !periodic_ambiguous) {
        std::array<std::vector<float>, 2> base2_f, hi_f;
        for (int f = 0; f < 2; ++f) {
            const auto up_f = upsample_2x_fourier_3ch(fold_1x_halo[static_cast<size_t>(f)].data(), hw, hw);
            base2_f[static_cast<size_t>(f)] = up_f;
            std::array<std::vector<float>, 3> hf_c, uf_c;
            for (int c = 0; c < 3; ++c) {
                uf_c[static_cast<size_t>(c)].resize(np_2h);
                for (size_t i = 0; i < np_2h; ++i) uf_c[static_cast<size_t>(c)][i] = up_f[i * 3u + static_cast<size_t>(c)];
                hf_c[static_cast<size_t>(c)] = detail::solve_one_channel(
                    active_obs, c, f, hw, hw, 2, use_motion_surface_1x, uf_c[static_cast<size_t>(c)].data(), sig[static_cast<size_t>(c)]);
            }
            const auto hf_halo = pack_3ch(hf_c, np_2h);
            hi_f[static_cast<size_t>(f)] = dct2_highpass_2x_3ch(hf_halo.data(), 2 * hw, 2 * hw);
            hi_fold_tile[static_cast<size_t>(f)] = crop_2x_3ch(hi_f[static_cast<size_t>(f)]);
        }
        const auto g2_halo = compute_cross_fold_gain(base2_f, hi_f, active_obs, hw, hw, sig, true);
        g2_tile = crop_1x_3ch(g2_halo);
    } else {
        hi_fold_tile[0].assign(np_2t * 3u, 0.0f);
        hi_fold_tile[1].assign(np_2t * 3u, 0.0f);
    }

    out.gt2x_rgb = synthesize_passband_locked_2x(
        out.target_baseband_2x.data(), y2_tile.data(), g2_tile.data(), t, t,
        &out.superband_obs_weight_rgb, &out.lowband_leak_rms);

    // Outer-band fold repeatability: sqrt(max(0, blur(0.25*(hi_A - hi_B)^2, 6.0)))
    {
        std::vector<float> odsq(np_2t * 3u), odsm(np_2t * 3u);
        for (size_t i = 0; i < np_2t * 3u; ++i) {
            const float d = hi_fold_tile[0][i] - hi_fold_tile[1][i];
            odsq[i] = 0.25f * d * d;
        }
        detail::blur_2d_3ch(odsq.data(), odsm.data(), 2 * t, 2 * t, 6.0f);
        for (float& v : odsm) v = std::sqrt(std::max(0.0f, v));
        out.fold_diff_outer_rgb = std::move(odsm);
    }

    // Folded alias control diff: |gt2x - U(gt2x[::2, ::2])|
    {
        std::vector<float> gt_sub1(np_t * 3u);
        for (int y = 0; y < t; ++y) {
            for (int x = 0; x < t; ++x) {
                const size_t i1 = (static_cast<size_t>(y) * static_cast<size_t>(t) + static_cast<size_t>(x)) * 3u;
                const size_t i2 = (static_cast<size_t>(2 * y) * static_cast<size_t>(2 * t) + static_cast<size_t>(2 * x)) * 3u;
                gt_sub1[i1 + 0] = out.gt2x_rgb[i2 + 0];
                gt_sub1[i1 + 1] = out.gt2x_rgb[i2 + 1];
                gt_sub1[i1 + 2] = out.gt2x_rgb[i2 + 2];
            }
        }
        const auto gt_fold_up = upsample_2x_fourier_3ch(gt_sub1.data(), t, t);
        out.fold_alias_diff_rgb.resize(np_2t * 3u);
        for (size_t i = 0; i < np_2t * 3u; ++i) {
            out.fold_alias_diff_rgb[i] = std::fabs(out.gt2x_rgb[i] - gt_fold_up[i]);
        }
    }

    // Superband loss mask & 2x noise SD sigma2x
    out.superband_loss_mask.assign(np_2t * 3u, 0u);
    out.sigma2x.resize(np_2t);
    const double s0 = std::max(1e-12, comp_sig0_sq);
    const double gn = std::max(0.0, comp_gain);
    for (int y2 = 0; y2 < 2 * t; ++y2) {
        const int y1 = y2 / 2;
        for (int x2 = 0; x2 < 2 * t; ++x2) {
            const int x1 = x2 / 2;
            const size_t i1 = (static_cast<size_t>(y1) * static_cast<size_t>(t) + static_cast<size_t>(x1)) * 3u;
            const size_t i2_px = static_cast<size_t>(y2) * static_cast<size_t>(2 * t) + static_cast<size_t>(x2);
            const size_t i2 = i2_px * 3u;
            double var_sum = 0.0;
            for (int c = 0; c < 3; ++c) {
                const uint8_t v1 = valid_1x_tile ? valid_1x_tile[i1 + static_cast<size_t>(c)] : 1u;
                const uint8_t df = out.double_fold_support[i1 + static_cast<size_t>(c)];
                const float g_obs = out.superband_obs_weight_rgb[i2 + static_cast<size_t>(c)];
                out.superband_loss_mask[i2 + static_cast<size_t>(c)] =
                    (v1 != 0u && df != 0u && g_obs >= 0.20f) ? 1u : 0u;
                const double neff_c = std::max(0.5, static_cast<double>(out.n_eff_rgb[i1 + static_cast<size_t>(c)]));
                const double sig_val = std::max(0.0, static_cast<double>(out.gt2x_rgb[i2 + static_cast<size_t>(c)]));
                const double v_base = (s0 + gn * sig_val) / neff_c;
                const double v_fold = static_cast<double>(out.fold_diff_rgb[i1 + static_cast<size_t>(c)]) *
                                      static_cast<double>(out.fold_diff_rgb[i1 + static_cast<size_t>(c)]);
                var_sum += std::max(v_base, 0.25 * v_fold);
            }
            out.sigma2x[i2_px] = static_cast<float>(std::sqrt(var_sum / 3.0));
        }
    }
    return out;
}

// Fast tile-partitioned passband-locked 2x anchoring for Photography / --preset sci 2x
// (runs right after Stage 4c, BEFORE run_m5a_slice / run_m5b_stage / nj_phase::recenter):
// Preserves the clean Stage 4/5 <= 0.5 cy/px native passband B_2 = P_L(pre_s4c_rgb) while
// alias-gating Stage 4c's super-Nyquist increment via two-fold companion cross-validation!
inline void passband_lock_stage4c_band_2x(
    const float* pre_s4c_rgb2,
    float* post_s4c_rgb2,
    int sub_H1, int W1, int core_y0_1x, int core_y1_1x,
    const uint8_t cfa6x6[6][6],
    const std::vector<std::vector<float>>& band_frames,
    const std::vector<std::vector<float>>& band_fy,
    const std::vector<std::vector<float>>& band_fx,
    const std::vector<std::vector<float>>& band_mw,
    const std::vector<uint8_t>& is_dup_exposure,
    const float* sat_levels,
    double pg_sig0_sq, double pg_gain,
    const float* lca_coeffs = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f,
    int n_threads = 1,
    int pre_s4c_y0_1x = 0
) {
    if (!pre_s4c_rgb2 || !post_s4c_rgb2 || sub_H1 < 32 || W1 < 32 || band_frames.size() < 5u) return;
    std::vector<int> comps;
    for (size_t n = 1; n < band_frames.size(); ++n) {
        if (n < is_dup_exposure.size() && is_dup_exposure[n]) continue;
        comps.push_back(static_cast<int>(n));
    }
    if (comps.size() < 4u) return;

    const int cy0 = std::clamp(core_y0_1x, 0, sub_H1);
    const int cy1 = (core_y1_1x > cy0) ? std::min(sub_H1, core_y1_1x) : sub_H1;
    if (cy1 - cy0 < 16) return;

    // Process in non-overlapping 128x128 1x tiles (256x256 2x tiles) with 16-px halo where Stage 4c modified superband.
    // Race-free 2-row ping-pong Jacobi schedule: all columns of tile-row `tr` run in parallel reading untouched
    // `post_s4c_rgb2`, writing cores into `row_buf[tr & 1]`, and committing `row_buf[(tr - 1) & 1]` right after
    // tile-row `tr` finishes (when row `tr + 1` can no longer read any halo from `tr - 1`).
    constexpr int kTile1x = 128;
    constexpr int kHalo1x = 16;
    const int W2 = W1 * 2;
    const float base_noise = static_cast<float>(std::sqrt(std::max(1e-10, pg_sig0_sq + 0.15 * pg_gain)));
    const std::array<float, 3> noise_arr{base_noise, base_noise, base_noise};

    struct TileRowDesc { int ty0, th_core, wy0, wh; };
    struct TileColDesc { int tx0, tw_core, wx0, ww; };
    std::vector<TileRowDesc> ty_rows;
    for (int ty0 = cy0; ty0 < cy1; ty0 += kTile1x) {
        const int th_core = std::min(kTile1x, cy1 - ty0);
        if (th_core < 8) continue;
        const int wy0 = std::max(0, ty0 - kHalo1x);
        if (wy0 < pre_s4c_y0_1x) continue;
        int wy1 = std::min(sub_H1, ty0 + th_core + kHalo1x);
        if ((wy1 - wy0) & 1) --wy1;
        const int wh = wy1 - wy0;
        if (wh < 16) continue;
        ty_rows.push_back({ty0, th_core, wy0, wh});
    }
    std::vector<TileColDesc> tx_cols;
    for (int tx0 = 0; tx0 < W1; tx0 += kTile1x) {
        const int tw_core = std::min(kTile1x, W1 - tx0);
        if (tw_core < 8) continue;
        const int wx0 = std::max(0, tx0 - kHalo1x);
        int wx1 = std::min(W1, tx0 + tw_core + kHalo1x);
        if ((wx1 - wx0) & 1) --wx1;
        const int ww = wx1 - wx0;
        if (ww < 16) continue;
        tx_cols.push_back({tx0, tw_core, wx0, ww});
    }
    if (ty_rows.empty() || tx_cols.empty()) return;

    // Pre-populate cached DCT2 & Fourier-up2 float32 factor tables on main thread so parallel workers hit read-only caches
    for (const auto& rd : ty_rows) {
        if (2 * rd.wh <= 768) (void)detail::get_dct_factor_f32(2 * rd.wh);
        for (const auto& cd : tx_cols) {
            if (2 * cd.ww <= 768) (void)detail::get_dct_factor_f32(2 * cd.ww);
            if (rd.wh >= 2 && cd.ww >= 2 && rd.wh <= 384 && cd.ww <= 384) {
                const int pad = std::min(12, std::max(1, std::min(rd.wh, cd.ww) - 1));
                (void)detail::get_fourier_up2_odd_f32(rd.wh, pad);
                (void)detail::get_fourier_up2_odd_f32(cd.ww, pad);
            }
        }
    }

    int max_th_core = 0;
    for (const auto& rd : ty_rows) max_th_core = std::max(max_th_core, rd.th_core);
    const size_t row_buf_sz = static_cast<size_t>(2 * max_th_core) * static_cast<size_t>(W2) * 3u;
    std::array<std::vector<float>, 2> row_buf;
    row_buf[0].resize(row_buf_sz);
    if (ty_rows.size() > 1u) row_buf[1].resize(row_buf_sz);
    std::array<std::vector<uint8_t>, 2> row_written;
    row_written[0].assign(tx_cols.size(), 0u);
    row_written[1].assign(tx_cols.size(), 0u);

    auto commit_tile_row = [&](size_t tr_idx) {
        const size_t slot = tr_idx & 1u;
        const auto& rd = ty_rows[tr_idx];
        const int copy_h = 2 * rd.th_core;
        for (size_t ci = 0; ci < tx_cols.size(); ++ci) {
            if (!row_written[slot][ci]) continue;
            const auto& cd = tx_cols[ci];
            const int copy_w = 2 * cd.tw_core;
            for (int r = 0; r < copy_h; ++r) {
                std::copy_n(
                    row_buf[slot].data() + (static_cast<size_t>(r) * static_cast<size_t>(W2) + static_cast<size_t>(2 * cd.tx0)) * 3u,
                    static_cast<size_t>(copy_w) * 3u,
                    post_s4c_rgb2 + (static_cast<size_t>(2 * rd.ty0 + r) * static_cast<size_t>(W2) + static_cast<size_t>(2 * cd.tx0)) * 3u);
            }
        }
    };

    const int eff_threads = std::max(1, std::min<int>(n_threads, static_cast<int>(tx_cols.size())));

    for (size_t tr = 0; tr < ty_rows.size(); ++tr) {
        const size_t slot = tr & 1u;
        const auto& rd = ty_rows[tr];
        std::fill(row_written[slot].begin(), row_written[slot].end(), static_cast<uint8_t>(0));

        auto run_col = [&](size_t ci) {
            const auto& cd = tx_cols[ci];
            const int wh = rd.wh, ww = cd.ww;
            const int wh2 = 2 * wh, ww2 = 2 * ww;
            double max_d2 = 0.0;
            std::vector<float> pre_t(static_cast<size_t>(wh2) * static_cast<size_t>(ww2) * 3u);
            std::vector<float> post_t(pre_t.size());
            const int pre_row0 = 2 * (rd.wy0 - pre_s4c_y0_1x);
            for (int r = 0; r < wh2; ++r) {
                const float* p0 = pre_s4c_rgb2 + (static_cast<size_t>(pre_row0 + r) * static_cast<size_t>(W2) + static_cast<size_t>(2 * cd.wx0)) * 3u;
                const float* p1 = post_s4c_rgb2 + (static_cast<size_t>(2 * rd.wy0 + r) * static_cast<size_t>(W2) + static_cast<size_t>(2 * cd.wx0)) * 3u;
                float* d0 = pre_t.data() + static_cast<size_t>(r) * static_cast<size_t>(ww2) * 3u;
                float* d1 = post_t.data() + static_cast<size_t>(r) * static_cast<size_t>(ww2) * 3u;
                for (int k = 0; k < ww2 * 3; ++k) {
                    d0[k] = p0[k];
                    d1[k] = p1[k];
                    const double df = static_cast<double>(p1[k]) - static_cast<double>(p0[k]);
                    max_d2 = std::max(max_d2, df * df);
                }
            }
            if (max_d2 < 1e-12) return;

            const auto base_low = dct2_lowpass_2x_3ch_f32(pre_t.data(), wh2, ww2);

            std::vector<ObsGroup> obs;
            obs.reserve(comps.size() * 4u);
            for (size_t k = 0; k < comps.size(); ++k) {
                const int n = comps[k];
                const float sat_n = sat_levels ? (0.96f * sat_levels[n]) : 0.96f;
                append_flow_observations(
                    band_frames[static_cast<size_t>(n)].data(), sub_H1, W1, cfa6x6,
                    band_fy[static_cast<size_t>(n)].empty() ? nullptr : band_fy[static_cast<size_t>(n)].data(),
                    band_fx[static_cast<size_t>(n)].empty() ? nullptr : band_fx[static_cast<size_t>(n)].data(),
                    band_mw[static_cast<size_t>(n)].empty() ? nullptr : band_mw[static_cast<size_t>(n)].data(),
                    false, rd.wy0, cd.wx0, wh, ww, static_cast<int>(k & 1u), n, sat_n, obs,
                    lca_coeffs, frame_ois_shifts, opt_cy_1x, opt_cx_1x, inv_opt_r_1x);
            }
            const size_t np2_w = static_cast<size_t>(wh2) * static_cast<size_t>(ww2);
            std::array<std::vector<float>, 2> f_base{base_low, base_low};
            std::array<std::vector<float>, 2> f_chg;
            std::vector<float> num_c(np2_w), den_c(np2_w), base_c(np2_w), t_num(np2_w), t_den(np2_w);
            for (int f = 0; f < 2; ++f) {
                std::vector<float> fold_est = base_low;
                for (int c = 0; c < 3; ++c) {
                    std::fill(num_c.begin(), num_c.end(), 0.0f);
                    std::fill(den_c.begin(), den_c.end(), 0.0f);
                    for (size_t i = 0; i < np2_w; ++i) base_c[i] = base_low[i * 3u + static_cast<size_t>(c)];
                    for (const auto& g : obs) {
                        if (g.fold != f || g.col != c || g.z.empty()) continue;
                        const auto op2 = detail::build_operator(g.x.data(), g.y.data(), nullptr, nullptr, g.z.size(), wh, ww, 2, false);
                        std::vector<float> pred(g.z.size()), wdz(g.z.size());
                        detail::op_forward(op2, base_c.data(), pred.data());
                        for (size_t m = 0; m < g.z.size(); ++m) wdz[m] = g.w[m] * (g.z[m] - pred[m]);
                        detail::op_adjoint(op2, wdz.data(), t_num.data());
                        detail::op_adjoint(op2, g.w.data(), t_den.data());
                        for (size_t i = 0; i < np2_w; ++i) { num_c[i] += t_num[i]; den_c[i] += t_den[i]; }
                    }
                    for (size_t i = 0; i < np2_w; ++i) {
                        fold_est[i * 3u + static_cast<size_t>(c)] += num_c[i] / std::max(0.25f, den_c[i]);
                    }
                }
                f_chg[static_cast<size_t>(f)] = dct2_highpass_2x_3ch_f32(fold_est.data(), wh2, ww2);
            }
            const auto g2 = compute_cross_fold_gain(f_base, f_chg, obs, wh, ww, noise_arr, true, true);
            const auto locked = synthesize_passband_locked_2x(base_low.data(), post_t.data(), g2.data(), wh, ww, nullptr, nullptr, true);

            const int copy_y0 = 2 * (rd.ty0 - rd.wy0);
            const int copy_x0 = 2 * (cd.tx0 - cd.wx0);
            const int copy_h = 2 * rd.th_core;
            const int copy_w = 2 * cd.tw_core;
            for (int r = 0; r < copy_h; ++r) {
                std::copy_n(
                    locked.data() + (static_cast<size_t>(copy_y0 + r) * static_cast<size_t>(ww2) + static_cast<size_t>(copy_x0)) * 3u,
                    static_cast<size_t>(copy_w) * 3u,
                    row_buf[slot].data() + (static_cast<size_t>(r) * static_cast<size_t>(W2) + static_cast<size_t>(2 * cd.tx0)) * 3u);
            }
            row_written[slot][ci] = 1u;
        };

        if (eff_threads <= 1) {
            for (size_t ci = 0; ci < tx_cols.size(); ++ci) run_col(ci);
        } else {
            std::atomic<size_t> next_col{0};
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(eff_threads));
            for (int tid = 0; tid < eff_threads; ++tid) {
                pool.emplace_back([&]() {
                    while (true) {
                        const size_t ci = next_col.fetch_add(1u, std::memory_order_relaxed);
                        if (ci >= tx_cols.size()) break;
                        run_col(ci);
                    }
                });
            }
            for (auto& th : pool) th.join();
        }

        if (tr >= 1u) {
            commit_tile_row(tr - 1u);
        }
    }
    commit_tile_row(ty_rows.size() - 1u);
}

} // namespace heraw_motion_surface

#endif
