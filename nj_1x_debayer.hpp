#pragma once
// Native 1x physical observation & gold-label reconstruction engine:
// 1. Exposure deduplication (quarantines renamed/re-wrapped anchor or companion copies) & uncleaned input provenance.
// 2. Multi-channel SNR-weighted integer-lattice + subpixel shift confirmation (fixes R/B-only & PixelShift registration).
// 3. Direct co-located 1x CFA fusion (zero spatial smoothing when r_sub <= 0.08 px) + step-guided / ridge-quadratic
//    companion-only subpixel solver + certified narrowband 1x carrier completion.
// 4. Unified native 1x dataset exporter (1x-rgb debayer/joint & 1x-cfa pure denoise).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "heraw_fs_utf8.hpp"
#include "heraw_hq_manifold.hpp"
#include "heraw_suite_optics.hpp"
#include "nj_native_colour.hpp"
#include "nj_phase_refine.hpp"

namespace nj_1x {

enum class DatasetMode { AUTO = 0, RGB_1X = 1, CFA_1X = 2, RGB_2X = 3 };

struct FormatFlags {
    bool npz = true;
    bool npy = false;
    bool tiff = false;
    bool png = false;
};

inline bool parse_dataset_mode(const std::string& s, DatasetMode& out) {
    if (s == "auto") { out = DatasetMode::AUTO; return true; }
    if (s == "1x-rgb" || s == "1x-debayer" || s == "1x") { out = DatasetMode::RGB_1X; return true; }
    if (s == "1x-cfa" || s == "1x-denoise") { out = DatasetMode::CFA_1X; return true; }
    if (s == "2x-rgb" || s == "2x") { out = DatasetMode::RGB_2X; return true; }
    return false;
}

inline bool parse_dataset_formats(const std::string& s, FormatFlags& out, bool is_1x) {
    if (s.empty() || s == "auto") {
        out.npz = true;
        out.npy = !is_1x;
        out.tiff = !is_1x;
        out.png = !is_1x;
        return true;
    }
    if (s == "all") {
        out = {true, true, true, true};
        return true;
    }
    if (s == "npz") {
        out = {true, false, false, false};
        return true;
    }
    FormatFlags f{false, false, false, false};
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        if (tok == "npz") f.npz = true;
        else if (tok == "npy") f.npy = true;
        else if (tok == "tiff" || tok == "tif") f.tiff = true;
        else if (tok == "png") f.png = true;
        else return false;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (!f.npz && !f.npy && !f.tiff && !f.png) return false;
    out = f;
    return true;
}

namespace detail {

inline std::vector<uint8_t> npy_u8(const std::vector<uint8_t>& v, std::initializer_list<size_t> shape) {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    size_t n = 1;
    s << "{'descr': '|u1', 'fortran_order': False, 'shape': (";
    for (size_t d : shape) {
        n *= d;
        s << d << ", ";
    }
    s << "), }";
    if (n != v.size()) throw std::invalid_argument("NPY u8 shape");
    std::string h = s.str();
    h.append((64 - (10 + h.size() + 1) % 64) % 64, ' ');
    h += '\n';
    std::vector<uint8_t> b;
    b.reserve(10 + h.size() + v.size());
    b.insert(b.end(), {147, 'N', 'U', 'M', 'P', 'Y', 1, 0});
    heraw_optics::detail::le16(b, static_cast<uint16_t>(h.size()));
    b.insert(b.end(), h.begin(), h.end());
    b.insert(b.end(), v.begin(), v.end());
    return b;
}

struct Digest128State {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL ^ 0x9e3779b97f4a7c15ULL;
    size_t total_bytes = 0;
    size_t step = 1;
    size_t cursor = 0;

    void init(size_t total_floats) noexcept {
        total_bytes = total_floats * sizeof(float);
        step = (total_bytes > (1ULL << 22)) ? 16 : 1;
        cursor = 0;
    }

    void feed_floats(const float* p, size_t n_floats) noexcept {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(p);
        const size_t nb = n_floats * sizeof(float);
        size_t i = (cursor % step == 0) ? 0 : (step - (cursor % step));
        for (; i < nb; i += step) {
            h1 ^= bytes[i];
            h1 *= 1099511628211ULL;
            h2 ^= static_cast<uint64_t>(bytes[i]) + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
        }
        cursor += nb;
    }

    std::string finish() const {
        const uint64_t f1 = h1 ^ total_bytes;
        std::ostringstream ss;
        ss << std::hex << std::setfill('0') << std::setw(16) << f1 << std::setw(16) << h2;
        return ss.str();
    }
};

inline std::string digest_f32_plane(const float* p, size_t n) {
    Digest128State st;
    st.init(n);
    st.feed_floats(p, n);
    return st.finish();
}

inline bool planes_are_duplicate_exposure(
    const float* a, const float* b, int H, int W, double sig0_sq, double gain
) {
    if (!a || !b || H < 8 || W < 8) return false;
    const size_t Np = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t step = std::max<size_t>(1, Np / 16384);
    double max_abs = 0.0, sum_d2 = 0.0, sum_exp_var = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < Np; i += step) {
        const double va = a[i], vb = b[i];
        if (!std::isfinite(va) || !std::isfinite(vb)) continue;
        const double d = std::abs(va - vb);
        max_abs = std::max(max_abs, d);
        if (va > 0.001 && va < 0.95 && vb > 0.001 && vb < 0.95) {
            sum_d2 += d * d;
            sum_exp_var += 2.0 * std::max(0.0, sig0_sq + gain * 0.5 * (va + vb));
            ++cnt;
        }
    }
    if (max_abs <= 1e-7) return true;
    // Catch re-wrapped / lossless-reencoded copies of the identical noisy RAW capture when calibrated noise > 0.
    if (cnt >= 256 && sum_exp_var > 1e-9 * static_cast<double>(cnt)) {
        if (sum_d2 < 0.02 * sum_exp_var && max_abs < 2.0 / 16383.0) return true;
    }
    return false;
}

inline bool planes_are_duplicate_exposure_g2(
    const float* a, const float* b, int H, int W, int g2_py, int g2_px, double sig0_sq, double gain
) {
    if (!a || !b || H < 8 || W < 8) return false;
    const int Hh = H / 2, Wh = W / 2;
    const size_t Nh = static_cast<size_t>(Hh) * static_cast<size_t>(Wh);
    const size_t step = std::max<size_t>(1, Nh / 16384);
    double max_abs = 0.0, sum_d2 = 0.0, sum_exp_var = 0.0;
    size_t cnt = 0;
    for (size_t hi = 0; hi < Nh; hi += step) {
        const size_t ry = 2u * (hi / static_cast<size_t>(Wh)) + static_cast<size_t>(g2_py);
        const size_t rx = 2u * (hi % static_cast<size_t>(Wh)) + static_cast<size_t>(g2_px);
        const size_t idx = ry * static_cast<size_t>(W) + rx;
        const double va = a[idx], vb = b[idx];
        if (!std::isfinite(va) || !std::isfinite(vb)) continue;
        const double d = std::abs(va - vb);
        max_abs = std::max(max_abs, d);
        if (va > 0.001 && va < 0.95 && vb > 0.001 && vb < 0.95) {
            sum_d2 += d * d;
            sum_exp_var += 2.0 * std::max(0.0, sig0_sq + gain * 0.5 * (va + vb));
            ++cnt;
        }
    }
    if (max_abs <= 1e-7) return true;
    if (cnt >= 128 && sum_exp_var > 1e-9 * static_cast<double>(cnt)) {
        if (sum_d2 < 0.02 * sum_exp_var && max_abs < 2.0 / 16383.0) return true;
    }
    return false;
}

inline int mirror_idx(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        i = (i < 0) ? -i : (2 * n - 2 - i);
    }
    return i;
}

inline float bilerp_clamp(const float* p, int h, int w, float y, float x) noexcept {
    if (h <= 0 || w <= 0) return 0.0f;
    x = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(w - 1, x0 + 1), y1 = std::min(h - 1, y0 + 1);
    const float fx = x - static_cast<float>(x0), fy = y - static_cast<float>(y0);
    const float v00 = p[static_cast<size_t>(y0) * w + x0];
    const float v01 = p[static_cast<size_t>(y0) * w + x1];
    const float v10 = p[static_cast<size_t>(y1) * w + x0];
    const float v11 = p[static_cast<size_t>(y1) * w + x1];
    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) + fy * ((1.0f - fx) * v10 + fx * v11);
}

inline bool solve3x3(double A[3][3], const double b[3], double out[3]) noexcept {
    const double scale = std::max({std::abs(A[0][0]), std::abs(A[1][1]), std::abs(A[2][2])});
    if (!(scale > 1e-24)) return false;
    double m[3][4] = {
        {A[0][0], A[0][1], A[0][2], b[0]},
        {A[1][0], A[1][1], A[1][2], b[1]},
        {A[2][0], A[2][1], A[2][2], b[2]},
    };
    for (int i = 0; i < 3; ++i) {
        int piv = i;
        for (int r = i + 1; r < 3; ++r) {
            if (std::abs(m[r][i]) > std::abs(m[piv][i])) piv = r;
        }
        if (std::abs(m[piv][i]) < 1e-10 * scale) return false;
        if (piv != i) {
            for (int k = i; k < 4; ++k) std::swap(m[i][k], m[piv][k]);
        }
        const double inv = 1.0 / m[i][i];
        for (int r = i + 1; r < 3; ++r) {
            const double f = m[r][i] * inv;
            for (int k = i; k < 4; ++k) m[r][k] -= f * m[i][k];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double v = m[i][3];
        for (int k = i + 1; k < 3; ++k) v -= m[i][k] * out[k];
        out[i] = v / m[i][i];
        if (!std::isfinite(out[i])) return false;
    }
    return true;
}

inline bool solve4x4(double A[4][4], const double b[4], double out[4]) noexcept {
    const double scale = std::max({std::abs(A[0][0]), std::abs(A[1][1]), std::abs(A[2][2]), std::abs(A[3][3])});
    if (!(scale > 1e-24)) return false;
    double m[4][5];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) m[r][c] = A[r][c];
        m[r][4] = b[r];
    }
    for (int i = 0; i < 4; ++i) {
        int piv = i;
        for (int r = i + 1; r < 4; ++r) {
            if (std::abs(m[r][i]) > std::abs(m[piv][i])) piv = r;
        }
        if (std::abs(m[piv][i]) < 1e-9 * scale) return false;
        if (piv != i) {
            for (int k = i; k < 5; ++k) std::swap(m[i][k], m[piv][k]);
        }
        const double inv = 1.0 / m[i][i];
        for (int r = i + 1; r < 4; ++r) {
            const double f = m[r][i] * inv;
            for (int k = i; k < 5; ++k) m[r][k] -= f * m[i][k];
        }
    }
    for (int i = 3; i >= 0; --i) {
        double v = m[i][4];
        for (int k = i + 1; k < 4; ++k) v -= m[i][k] * out[k];
        out[i] = v / m[i][i];
        if (!std::isfinite(out[i])) return false;
    }
    return true;
}

// Compute static single-frame distance from pixel (y, x) to nearest c-colored site in cfa6x6.
inline float static_cfa_dist(const uint8_t (&cfa6x6)[6][6], int y, int x, int c) noexcept {
    float best_d2 = 100.0f;
    for (int dy = -3; dy <= 3; ++dy) {
        for (int dx = -3; dx <= 3; ++dx) {
            const int yy = ((y + dy) % 6 + 6) % 6;
            const int xx = ((x + dx) % 6 + 6) % 6;
            if (cfa6x6[yy][xx] == static_cast<uint8_t>(c)) {
                best_d2 = std::min(best_d2, static_cast<float>(dy * dy + dx * dx));
            }
        }
    }
    return std::sqrt(best_d2);
}

// Minimum Euclidean distance in native pixels from continuous position (sy, sx) in frame n to an uncensored c-colored site.
// If the nearest c-colored sensor site in frame n is right-censored, distant flank sites in that same clipped frame do not
// constitute valid local subpixel sampling for (sy, sx).
inline float companion_cfa_dist(
    const uint8_t (&cfa6x6)[6][6], int band_origin_y, int H, int W,
    const float* raw_n, const uint8_t* raw_censored_n, float sat_lim,
    float sy, float sx, int c
) noexcept {
    const int iy = static_cast<int>(std::lround(sy));
    const int ix = static_cast<int>(std::lround(sx));
    float best_uncens_d2 = 100.0f;
    float best_cens_d2 = 100.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        const int yy = iy + dy;
        if (yy < 0 || yy >= H) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            const int xx = ix + dx;
            if (xx < 0 || xx >= W) continue;
            if (cfa6x6[(band_origin_y + yy) % 6][xx % 6] != static_cast<uint8_t>(c)) continue;
            const float ry = static_cast<float>(yy) - sy;
            const float rx = static_cast<float>(xx) - sx;
            const float d2 = ry * ry + rx * rx;
            const size_t idx = static_cast<size_t>(yy) * W + xx;
            bool censored = (raw_censored_n && raw_censored_n[idx]);
            if (!censored && raw_n) {
                const float v = raw_n[idx];
                if (!std::isfinite(v) || v >= sat_lim) censored = true;
            }
            if (censored) {
                best_cens_d2 = std::min(best_cens_d2, d2);
            } else {
                best_uncens_d2 = std::min(best_uncens_d2, d2);
            }
        }
    }
    if (best_cens_d2 < best_uncens_d2) return 10.0f;
    return std::sqrt(best_uncens_d2);
}

// Robust single-plane noise scale from median 2D minimum 2nd-difference (for single-frame hot-pixel guard only;
// strict positivity bound 0 <= gain <= var/mu prevents bright textured regions from ever inflating gain!).
inline void estimate_plane_pg_noise(
    const float* raw, int H, int W, int cfa_per, double& out_sig0_sq, double& out_gain
) noexcept {
    out_sig0_sq = 1e-8;
    out_gain = 0.0;
    if (!raw || H < 2 * cfa_per + 8 || W < 2 * cfa_per + 8) return;
    std::vector<double> d2s;
    const int step_y = std::max(2, (H - 2 * cfa_per) / 96);
    const int step_x = std::max(2, (W - 2 * cfa_per) / 96);
    d2s.reserve(10000);
    for (int y = cfa_per; y < H - cfa_per; y += step_y) {
        for (int x = cfa_per; x < W - cfa_per; x += step_x) {
            const size_t i = static_cast<size_t>(y) * W + x;
            const float v = raw[i];
            if (!std::isfinite(v) || v <= -0.05f || v >= 0.95f) continue;
            const double dh = v - 0.5 * (raw[i - cfa_per] + raw[i + cfa_per]);
            const double dv = v - 0.5 * (raw[i - static_cast<size_t>(cfa_per) * W] + raw[i + static_cast<size_t>(cfa_per) * W]);
            d2s.push_back(std::min(dh * dh, dv * dv) / 1.5);
        }
    }
    if (d2s.size() < 32) return;
    const size_t q20 = (d2s.size() * 20) / 100;
    std::nth_element(d2s.begin(), d2s.begin() + static_cast<std::ptrdiff_t>(q20), d2s.end());
    out_sig0_sq = std::clamp(d2s[q20] * 53.7, 1e-10, 2e-3);
    out_gain = 0.0;
}

inline float median3_f(float a, float b, float c) noexcept {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

inline int clamp_same_parity(int idx, int n) noexcept {
    if (n <= 2) return std::clamp(idx, 0, std::max(0, n - 1));
    const int par = idx & 1;
    if (idx < 0) return par;
    if (idx >= n) {
        int hi = n - 1;
        if ((hi & 1) != par) --hi;
        return std::max(0, hi);
    }
    return idx;
}

template <typename SampleVFn, typename SampleHFn>
inline bool bayer_has_chroma_free_psf_skirt(
    SampleVFn&& sample_v, SampleHFn&& sample_h,
    int y, int x, int H, int W,
    float wb_v, float wb_h, float diff, float eff_sd, bool is_astro = false
) noexcept {
    if (H < 4 || W < 4 || !(diff > 0.0f)) return false;
    const int ym1 = clamp_same_parity(y - 1, H);
    const int yp1 = clamp_same_parity(y + 1, H);
    const int xm1 = clamp_same_parity(x - 1, W);
    const int xp1 = clamp_same_parity(x + 1, W);
    const int y_out_up = (y >= 3) ? (y - 3) : clamp_same_parity(y + 3, H);
    const int y_out_dn = (y + 3 < H) ? (y + 3) : clamp_same_parity(y - 3, H);
    const int x_out_lt = (x >= 3) ? (x - 3) : clamp_same_parity(x + 3, W);
    const int x_out_rt = (x + 3 < W) ? (x + 3) : clamp_same_parity(x - 3, W);
    const int ym2 = (y >= 2) ? (y - 2) : clamp_same_parity(y + 2, H);
    const int yp2 = (y + 2 < H) ? (y + 2) : clamp_same_parity(y - 2, H);
    const int xm2 = (x >= 2) ? (x - 2) : clamp_same_parity(x + 2, W);
    const int xp2 = (x + 2 < W) ? (x + 2) : clamp_same_parity(x - 2, W);
    const float bg_up = median3_f(sample_v(y_out_up, x), sample_v(ym1, xm2), sample_v(ym1, xp2));
    const float bg_dn = median3_f(sample_v(y_out_dn, x), sample_v(yp1, xm2), sample_v(yp1, xp2));
    const float bg_lt = median3_f(sample_h(y, x_out_lt), sample_h(ym2, xm1), sample_h(yp2, xm1));
    const float bg_rt = median3_f(sample_h(y, x_out_rt), sample_h(ym2, xp1), sample_h(yp2, xp1));
    struct DirSkirt { float wb_ex; float raw_snr; };
    const float raw_sd = std::max(1e-8f, 1.225f * eff_sd);
    const float rv0 = sample_v(ym1, x) - bg_up;
    const float rv1 = sample_v(yp1, x) - bg_dn;
    const float rh0 = sample_h(y, xm1) - bg_lt;
    const float rh1 = sample_h(y, xp1) - bg_rt;
    DirSkirt ds[4] = {
        {rv0 * wb_v, rv0 / raw_sd},
        {rv1 * wb_v, rv1 / raw_sd},
        {rh0 * wb_h, rh0 / raw_sd},
        {rh1 * wb_h, rh1 / raw_sd}
    };
    std::sort(ds, ds + 4, [](const DirSkirt& a, const DirSkirt& b) { return a.wb_ex < b.wb_ex; });
    const float skirt_thr = (is_astro ? 0.14f : 0.22f) * diff;
    return (ds[3].wb_ex > skirt_thr) && (ds[3].raw_snr > 3.8f) &&
           (ds[2].wb_ex > 0.07f * diff) && (ds[2].raw_snr > 3.2f);
}

inline bool sublattice_has_radial_psf_skirt(
    const float* pl, int Hh, int Wh, int r, int c, float diff, float eff_sd
) noexcept {
    if (!pl || r < 1 || r + 1 >= Hh || c < 1 || c + 1 >= Wh || !(diff > 0.0f)) return false;
    float dg[4] = {
        pl[static_cast<size_t>(r - 1) * Wh + (c - 1)],
        pl[static_cast<size_t>(r - 1) * Wh + (c + 1)],
        pl[static_cast<size_t>(r + 1) * Wh + (c - 1)],
        pl[static_cast<size_t>(r + 1) * Wh + (c + 1)]
    };
    std::sort(dg, dg + 4);
    const float bg_ref = dg[2];
    const float thr = std::max(3.8f * eff_sd, 0.007f * diff);
    int card_hi = 0;
    if (pl[static_cast<size_t>(r - 1) * Wh + c] - bg_ref > thr) ++card_hi;
    if (pl[static_cast<size_t>(r + 1) * Wh + c] - bg_ref > thr) ++card_hi;
    if (pl[static_cast<size_t>(r) * Wh + (c - 1)] - bg_ref > thr) ++card_hi;
    if (pl[static_cast<size_t>(r) * Wh + (c + 1)] - bg_ref > thr) ++card_hi;
    return card_hi >= 3;
}

template <typename SampleFn>
inline bool xtrans_has_chroma_free_psf_skirt(
    SampleFn&& sample_lin, int y, int x, int H, int W, int oy, int ox,
    const uint8_t (&cfa6x6)[6][6], const float wb_rgb[3], float diff, float eff_sd, bool is_astro = false
) noexcept {
    if (H < 6 || W < 6 || !(diff > 0.0f)) return false;
    const int cs = cfa6x6[(oy + y) % 6][(ox + x) % 6];
    const float w_self = std::max(0.25f, wb_rgb ? wb_rgb[cs] : 1.0f);
    float outer_ch[3][24];
    int outer_cnt[3] = {0, 0, 0};
    for (int dy = -3; dy <= 3; ++dy) {
        const int yy = std::clamp(y + dy, 0, H - 1);
        for (int dx = -3; dx <= 3; ++dx) {
            if (std::abs(dy) <= 1 && std::abs(dx) <= 1) continue;
            const int xx = std::clamp(x + dx, 0, W - 1);
            const int ch = cfa6x6[(oy + yy) % 6][(ox + xx) % 6];
            if (outer_cnt[ch] < 24) outer_ch[ch][outer_cnt[ch]++] = sample_lin(yy, xx);
        }
    }
    float bg_ch[3] = {0.0f, 0.0f, 0.0f};
    for (int ch = 0; ch < 3; ++ch) {
        if (outer_cnt[ch] > 0) {
            std::nth_element(outer_ch[ch], outer_ch[ch] + outer_cnt[ch] / 2, outer_ch[ch] + outer_cnt[ch]);
            bg_ch[ch] = outer_ch[ch][outer_cnt[ch] / 2];
        }
    }
    struct XDirSkirt { float wb_ex; float raw_snr; };
    XDirSkirt ds[8];
    const float raw_sd = std::max(1e-8f, 1.225f * eff_sd);
    int ec = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = std::clamp(y + dy, 0, H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            const int xx = std::clamp(x + dx, 0, W - 1);
            const int ch = cfa6x6[(oy + yy) % 6][(ox + xx) % 6];
            const float w_nb = std::max(0.25f, wb_rgb ? wb_rgb[ch] : 1.0f);
            const float raw_ex = sample_lin(yy, xx) - bg_ch[ch];
            if (ec < 8) ds[ec++] = {raw_ex * (w_nb / w_self), raw_ex / raw_sd};
        }
    }
    for (int i = 1; i < ec; ++i) {
        const XDirSkirt kv = ds[i];
        int j = i - 1;
        while (j >= 0 && kv.wb_ex < ds[j].wb_ex) {
            ds[j + 1] = ds[j];
            --j;
        }
        ds[j + 1] = kv;
    }
    const float skirt_thr = (is_astro ? 0.14f : 0.22f) * diff;
    return ec >= 2 && ds[ec - 1].wb_ex > skirt_thr && ds[ec - 1].raw_snr > 3.8f &&
           ds[ec - 2].wb_ex > 0.07f * diff && ds[ec - 2].raw_snr > 3.2f;
}

// Pure single-frame hot-pixel despike on a calibrated companion plane (used ONLY when a single companion exists).
inline void despike_single_companion_plane(
    float* plane, int H, int W, const uint8_t (&cfa6x6)[6][6], int n_threads = 1,
    const float* wb_rgb = nullptr, float sat_ceil = 0.985f, int origin_y = 0, int origin_x = 0
) {
    if (!plane || H < 8 || W < 8) return;
    int cfa_per = 2;
    for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) if (cfa6x6[r][c] != cfa6x6[r & 1][c & 1]) cfa_per = 6;
    double s0 = 1e-8, gn = 0.0;
    estimate_plane_pg_noise(plane, H, W, cfa_per, s0, gn);
    const float wb_def[3] = {1.0f, 1.0f, 1.0f};
    const float* wb_use = wb_rgb ? wb_rgb : wb_def;
    const std::vector<float> src(plane, plane + static_cast<size_t>(H) * static_cast<size_t>(W));
    auto sample_src = [&](int yy, int xx) noexcept -> float {
        return src[static_cast<size_t>(yy) * W + xx];
    };
    const int rows = H - 4;
    const int nt = std::max(1, std::min(n_threads, rows / 32));
    auto worker = [&](int r0, int r1) {
        for (int y = 2 + r0; y < 2 + r1; ++y) {
            for (int x = 2; x < W - 2; ++x) {
                const size_t i = static_cast<size_t>(y) * W + x;
                const float v = src[i];
                if (!std::isfinite(v) || v >= sat_ceil) continue;
                const int cs = cfa6x6[(origin_y + y) % 6][(origin_x + x) % 6];
                float sub3[9];
                for (int k = 0; k < 9; ++k) sub3[k] = v;
                float same_vals[8];
                int sc = 0;
                if (cfa_per == 2) {
                    for (int jr = -1; jr <= 1; ++jr) {
                        for (int jc = -1; jc <= 1; ++jc) {
                            if (jr == 0 && jc == 0) continue;
                            const float nv = src[static_cast<size_t>(y + 2 * jr) * W + (x + 2 * jc)];
                            sub3[(jr + 1) * 3 + (jc + 1)] = nv;
                            same_vals[sc++] = nv;
                        }
                    }
                } else {
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            if (dy == 0 && dx == 0) continue;
                            const float nv = src[static_cast<size_t>(y + dy) * W + (x + dx)];
                            if (cfa6x6[(origin_y + y + dy) % 6][(origin_x + x + dx) % 6] == static_cast<uint8_t>(cs) && sc < 8) {
                                same_vals[sc++] = nv;
                            }
                        }
                    }
                }
                if (sc < 3) continue;
                std::nth_element(same_vals, same_vals + sc / 2, same_vals + sc);
                const float med_same = same_vals[sc / 2];
                const float diff = v - med_same;
                const float sd = static_cast<float>(std::sqrt(std::max(1e-10, s0 + gn * std::max(0.0f, med_same))));
                if (diff <= std::max(0.008f, 8.5f * sd)) continue;
                if (cfa_per == 2) {
                    sub3[4] = v;
                    if (nj_col::ridge_witness(sub3, 3, 3, 1, 1, v, med_same, sd, sat_ceil)) continue;
                    if (sublattice_has_radial_psf_skirt(sub3, 3, 3, 1, 1, diff, sd)) continue;
                    const int ch_v = cfa6x6[(origin_y + y + 1) % 6][(origin_x + x) % 6];
                    const int ch_h = cfa6x6[(origin_y + y) % 6][(origin_x + x + 1) % 6];
                    const float w_self = std::max(0.25f, wb_use[cs]);
                    const float wb_v = std::max(0.25f, wb_use[ch_v]) / w_self;
                    const float wb_h = std::max(0.25f, wb_use[ch_h]) / w_self;
                    if (bayer_has_chroma_free_psf_skirt(sample_src, sample_src, y, x, H, W, wb_v, wb_h, diff, sd, false)) continue;
                } else {
                    if (xtrans_has_chroma_free_psf_skirt(sample_src, y, x, H, W, origin_y, origin_x, cfa6x6, wb_use, diff, sd, false)) continue;
                }
                plane[i] = med_same;
            }
        }
    };
    if (nt <= 1) {
        worker(0, rows);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) {
            ths.emplace_back([t, nt, rows, &worker]() { worker((rows * t) / nt, (rows * (t + 1)) / nt); });
        }
        worker(0, rows / nt);
        for (auto& th : ths) th.join();
    }
}

inline int static_rao_block_size(int H1, int W1, int cfa_per) noexcept {
    const int base_b = (cfa_per == 6) ? 6 : 4;
    const int mult = std::max(1, (std::max(H1, W1) + 256 * base_b - 1) / (256 * base_b));
    return base_b * mult;
}

inline void fill_static_rao_block_rows(
    const float* plane, int W1, int bsz, int Wb, int br_beg, int br_cnt, float* dst_rows
) noexcept {
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const bool use_phase_trim = (bsz >= 4 && (bsz & 1) == 0);
    std::vector<float> ph_vals;
    if (use_phase_trim) ph_vals.reserve(static_cast<size_t>((bsz / 2) * (bsz / 2)));
    const float inv_area = 1.0f / static_cast<float>(bsz * bsz);
    for (int r = 0; r < br_cnt; ++r) {
        const int y_base = r * bsz;
        float* drow = dst_rows + static_cast<size_t>(br_beg + r) * static_cast<size_t>(Wb);
        for (int bc = 0; bc < Wb; ++bc) {
            const int x_base = bc * bsz;
            if (use_phase_trim) {
                double ph_sum = 0.0;
                bool ok = true;
                for (int py = 0; py < 2 && ok; ++py) {
                    for (int px = 0; px < 2; ++px) {
                        ph_vals.clear();
                        int hi_cnt = 0;
                        for (int dy = py; dy < bsz; dy += 2) {
                            const float* srow = plane + static_cast<size_t>(y_base + dy) * static_cast<size_t>(W1) + x_base;
                            for (int dx = px; dx < bsz; dx += 2) {
                                const float v = srow[dx];
                                if (!std::isfinite(v) || v <= -0.05f) { ok = false; break; }
                                if (v >= 0.92f) ++hi_cnt;
                                ph_vals.push_back(v);
                            }
                            if (!ok) break;
                        }
                        if (!ok || hi_cnt >= 2 || ph_vals.size() < 4) { ok = false; break; }
                        std::sort(ph_vals.begin(), ph_vals.end());
                        double s_mid = 0.0;
                        for (size_t k = 1; k + 1 < ph_vals.size(); ++k) s_mid += static_cast<double>(ph_vals[k]);
                        ph_sum += s_mid / static_cast<double>(ph_vals.size() - 2);
                    }
                }
                drow[bc] = ok ? static_cast<float>(0.25 * ph_sum) : nan_f;
            } else {
                double sum = 0.0;
                bool ok = true;
                for (int dy = 0; dy < bsz && ok; ++dy) {
                    const float* srow = plane + static_cast<size_t>(y_base + dy) * static_cast<size_t>(W1) + x_base;
                    for (int dx = 0; dx < bsz; ++dx) {
                        const float v = srow[dx];
                        if (!(v > -0.05f && v < 0.92f)) { ok = false; break; }
                        sum += static_cast<double>(v);
                    }
                }
                drow[bc] = ok ? static_cast<float>(sum * inv_area) : nan_f;
            }
        }
    }
}

// White heteroskedastic-consistent sandwich Rao score test for H_0: (dy, dx) == (0, 0)
// on disjoint CFA-unit blocks using an independent third exposure `bg` for spatial derivatives.
inline bool eval_rao_box_static(
    const float* ba, const float* bb, const float* bg, int Hb, int Wb, double chi2_2_lim = 22.0
) noexcept {
    if (Hb < 8 || Wb < 8) return true;
    double ux = 0.0, uy = 0.0, vxx = 0.0, vyy = 0.0, vxy = 0.0;
    size_t cnt = 0;
    for (int br = 2; br < Hb - 2; ++br) {
        const size_t roff = static_cast<size_t>(br) * static_cast<size_t>(Wb);
        for (int bc = 2; bc < Wb - 2; ++bc) {
            const size_t i = roff + static_cast<size_t>(bc);
            const float va = ba[i], vb = bb[i];
            const float gxp = bg[i + 1], gxm = bg[i - 1];
            const float gyp = bg[i + static_cast<size_t>(Wb)], gym = bg[i - static_cast<size_t>(Wb)];
            if (!(std::isfinite(va) && std::isfinite(vb) &&
                  std::isfinite(gxp) && std::isfinite(gxm) &&
                  std::isfinite(gyp) && std::isfinite(gym))) continue;
            const double d = static_cast<double>(va) - vb;
            const double gx = 0.5 * (static_cast<double>(gxp) - gxm);
            const double gy = 0.5 * (static_cast<double>(gyp) - gym);
            const double xd = gx * d, yd = gy * d;
            ux += xd; uy += yd;
            vxx += xd * xd; vyy += yd * yd; vxy += xd * yd;
            ++cnt;
        }
    }
    if (cnt < 32) return true;
    vxx += 1e-30;
    vyy += 1e-30;
    const double det = vxx * vyy - vxy * vxy;
    if (det <= 1e-60) return true;
    const double t_rao = (vyy * ux * ux - 2.0 * vxy * ux * uy + vxx * uy * uy) / det;
    return t_rao <= chi2_2_lim;
}

} // namespace detail

struct ExposureRoster {
    std::vector<std::string> digests;
    std::vector<int> comp_indices;
    std::vector<int> dropped_anchor_duplicates;
    std::vector<int> dropped_companion_duplicates;
    std::vector<uint8_t> is_static_zero; // 1 if companion n is verified static (0,0) relative to companions
    std::vector<uint8_t> anchor_c13_defect_mask;
    size_t c13_modified_count = 0;
    size_t c13_defect_masked_count = 0;
    double c13_modified_rms = 0.0;
    double comp_sig0_sq = 1e-8;
    double comp_gain = 0.0;
    bool reference_excluded = false;
};

namespace detail {

struct GridStencilSample {
    float v0;
    float vxp;
    float vxm;
    float vyp;
    float vym;
};

inline void estimate_grid_frame_pg(
    const std::vector<GridStencilSample>& st, double& out_s0_sq, double& out_gain
) noexcept {
    out_s0_sq = 1e-8;
    out_gain = 0.0;
    if (st.size() < 32) return;
    struct GridVarObs { double i; double u2; double sad2; };
    std::vector<GridVarObs> iu;
    iu.reserve(st.size());
    for (const auto& s : st) {
        const float nmin = std::min({s.vxp, s.vxm, s.vyp, s.vym});
        const float nmax = std::max({s.vxp, s.vxm, s.vyp, s.vym});
        if (!(s.v0 > -0.05f && s.v0 < 0.92f && nmin > -0.05f && nmax < 0.94f)) continue;
        const double dh = static_cast<double>(s.v0) - 0.5 * (static_cast<double>(s.vxp) + static_cast<double>(s.vxm));
        const double dv = static_cast<double>(s.v0) - 0.5 * (static_cast<double>(s.vyp) + static_cast<double>(s.vym));
        const double dsad = 0.5 * ((static_cast<double>(s.vxp) + s.vxm) - (static_cast<double>(s.vyp) + s.vym));
        const double u2 = std::min(dh * dh, dv * dv) / 1.5;
        const double sad2 = dsad * dsad;
        if (std::isfinite(u2) && std::isfinite(sad2)) {
            iu.push_back({std::max(0.0, static_cast<double>(s.v0)), u2, sad2});
        }
    }
    if (iu.size() < 32) return;
    if (iu.size() < 128) {
        std::vector<double> u2s, s2s;
        u2s.reserve(iu.size());
        s2s.reserve(iu.size());
        for (const auto& p : iu) { u2s.push_back(p.u2); s2s.push_back(p.sad2); }
        const size_t q20 = (u2s.size() * 20) / 100;
        const size_t q25 = (s2s.size() * 25) / 100;
        std::nth_element(u2s.begin(), u2s.begin() + static_cast<std::ptrdiff_t>(q20), u2s.end());
        std::nth_element(s2s.begin(), s2s.begin() + static_cast<std::ptrdiff_t>(q25), s2s.end());
        out_s0_sq = std::clamp(std::min(u2s[q20] * 53.7, s2s[q25] * 9.849), 1e-10, 2e-2);
        return;
    }
    std::sort(iu.begin(), iu.end(), [](const auto& a, const auto& b) { return a.i < b.i; });
    constexpr size_t kBins = 8;
    std::vector<double> xs, ys;
    xs.reserve(kBins);
    ys.reserve(kBins);
    double min_y = 1e30, sum_x = 0.0, sum_y = 0.0;
    for (size_t b = 0; b < kBins; ++b) {
        const size_t i0 = (b * iu.size()) / kBins;
        const size_t i1 = ((b + 1) * iu.size()) / kBins;
        if (i1 <= i0) continue;
        std::vector<double> u_bin, s_bin;
        u_bin.reserve(i1 - i0);
        s_bin.reserve(i1 - i0);
        double sx_b = 0.0;
        for (size_t k = i0; k < i1; ++k) {
            sx_b += iu[k].i;
            u_bin.push_back(iu[k].u2);
            s_bin.push_back(iu[k].sad2);
        }
        const size_t q15 = (u_bin.size() * 15) / 100;
        const size_t q25 = (s_bin.size() * 25) / 100;
        std::nth_element(u_bin.begin(), u_bin.begin() + static_cast<std::ptrdiff_t>(q15), u_bin.end());
        std::nth_element(s_bin.begin(), s_bin.begin() + static_cast<std::ptrdiff_t>(q25), s_bin.end());
        const double x_b = sx_b / static_cast<double>(i1 - i0);
        const double y_b = std::max(1e-11, std::min(u_bin[q15] * 97.5, s_bin[q25] * 9.849));
        xs.push_back(x_b);
        ys.push_back(y_b);
        min_y = std::min(min_y, y_b);
        sum_x += x_b;
        sum_y += y_b;
    }
    if (xs.empty()) return;
    const double mean_x = sum_x / static_cast<double>(xs.size());
    const double mean_y = sum_y / static_cast<double>(ys.size());
    double gn = 0.0;
    if (xs.size() >= 2 && (xs.back() - xs.front()) >= 0.04) {
        double num = 0.0, den = 0.0;
        for (size_t k = 0; k < xs.size(); ++k) {
            const double dx = xs[k] - mean_x;
            num += dx * (ys[k] - mean_y);
            den += dx * dx;
        }
        if (den > 1e-16) gn = std::clamp(num / den, 0.0, 2e-2);
    }
    out_gain = gn;
    out_s0_sq = std::clamp(std::max({1e-10, 0.25 * min_y, mean_y - gn * mean_x}), 1e-10, 2e-2);
}

inline void resolve_static_roster_from_grid(
    ExposureRoster& r,
    const std::vector<std::vector<GridStencilSample>>& stencils,
    const std::vector<std::vector<float>>& rao_blks,
    int Hb, int Wb,
    double anc_sig0_sq, double anc_gain
) {
    (void)anc_sig0_sq;
    (void)anc_gain;
    if (r.comp_indices.empty() || stencils.empty()) return;
    const int ref_c = r.comp_indices[0];
    if (static_cast<size_t>(ref_c) < stencils.size() && stencils[static_cast<size_t>(ref_c)].size() >= 32) {
        double ref_s0_init = 1e-8, ref_gn_init = 0.0;
        estimate_grid_frame_pg(stencils[static_cast<size_t>(ref_c)], ref_s0_init, ref_gn_init);
        r.comp_sig0_sq = std::max(1e-10, ref_s0_init);
        r.comp_gain = std::max(0.0, ref_gn_init);
    }
    if (r.comp_indices.size() < 2 || stencils[0].size() < 64) return;
    const int sec_c = r.comp_indices[1];

    auto check_pair_grid = [&](int ia, int ib, int ig_opt, double alpha_mid,
                               double prior_s0_sq, double prior_gain,
                               double chi_q50_lim, double chi_q99_lim, double edge_q90_lim,
                               double* out_s0_sq, double* out_gain) -> bool {
        const auto& sa_vec = stencils[static_cast<size_t>(ia)];
        const auto& sb_vec = stencils[static_cast<size_t>(ib)];
        size_t ns = std::min(sa_vec.size(), sb_vec.size());
        if (ig_opt >= 0) ns = std::min(ns, stencils[static_cast<size_t>(ig_opt)].size());
        if (ns < 64) return false;
        struct SubPairSample { float a; float b; double grad; };
        std::vector<SubPairSample> samples;
        samples.reserve(ns);
        std::vector<double> gs;
        gs.reserve(ns);
        const double w_a = std::clamp(alpha_mid, 0.0, 1.0);
        const double w_b = 1.0 - w_a;
        const double s0_pr = std::max(1e-10, prior_s0_sq);
        const double gn_pr = std::max(0.0, prior_gain);
        for (size_t i = 0; i < ns; ++i) {
            const auto& sa = sa_vec[i];
            const auto& sb = sb_vec[i];
            if (ia == 0) {
                const double sd_p = std::sqrt(2.0 * (s0_pr + gn_pr * std::max(0.0, static_cast<double>(sb.v0))));
                if (std::abs(static_cast<double>(sa.v0) - sb.v0) > std::max(0.008, 6.0 * sd_p)) {
                    const double nb_d = std::max({
                        std::abs(static_cast<double>(sa.vxp) - sb.vxp),
                        std::abs(static_cast<double>(sa.vxm) - sb.vxm),
                        std::abs(static_cast<double>(sa.vyp) - sb.vyp),
                        std::abs(static_cast<double>(sa.vym) - sb.vym)
                    });
                    if (nb_d <= std::max(0.006, 4.5 * sd_p)) continue;
                }
            }
            float g0, gxp, gxm, gyp, gym;
            if (ig_opt >= 0) {
                const auto& sg = stencils[static_cast<size_t>(ig_opt)][i];
                g0 = sg.v0; gxp = sg.vxp; gxm = sg.vxm; gyp = sg.vyp; gym = sg.vym;
            } else {
                g0  = static_cast<float>(w_a * sa.v0  + w_b * sb.v0);
                gxp = static_cast<float>(w_a * sa.vxp + w_b * sb.vxp);
                gxm = static_cast<float>(w_a * sa.vxm + w_b * sb.vxm);
                gyp = static_cast<float>(w_a * sa.vyp + w_b * sb.vyp);
                gym = static_cast<float>(w_a * sa.vym + w_b * sb.vym);
            }
            const float nmin = std::min({gxp, gxm, gyp, gym});
            const float nmax = std::max({gxp, gxm, gyp, gym});
            if (!(sa.v0 > -0.05f && sa.v0 < 0.92f && sb.v0 > -0.05f && sb.v0 < 0.92f &&
                  g0 > -0.05f && g0 < 0.92f && nmin > -0.05f && nmax < 0.94f)) {
                continue;
            }
            const double gh = std::max(std::abs(static_cast<double>(gxp) - g0), std::abs(static_cast<double>(g0) - gxm));
            const double gv = std::max(std::abs(static_cast<double>(gyp) - g0), std::abs(static_cast<double>(g0) - gym));
            const double g = std::hypot(gh, gv);
            if (!std::isfinite(g)) continue;
            samples.push_back({sa.v0, sb.v0, g});
            gs.push_back(g);
        }
        if (samples.size() < 64) return false;
        const size_t i35 = (gs.size() * 35) / 100;
        std::nth_element(gs.begin(), gs.begin() + static_cast<std::ptrdiff_t>(i35), gs.end());
        const double grad_q35 = gs[i35];
        const size_t i75 = (gs.size() * 75) / 100;
        std::nth_element(gs.begin(), gs.begin() + static_cast<std::ptrdiff_t>(i75), gs.end());
        const double grad_q75 = gs[i75];

        std::vector<double> flat_d2;
        flat_d2.reserve(samples.size() / 2 + 16);
        double sum_i_flat = 0.0;
        for (const auto& s : samples) {
            if (s.grad > grad_q35 + 1e-12) continue;
            const double d = static_cast<double>(s.a) - s.b;
            flat_d2.push_back(d * d);
            sum_i_flat += std::max(0.0, 0.5 * (static_cast<double>(s.a) + s.b));
        }
        if (flat_d2.size() < 24) return false;
        const size_t mf = flat_d2.size() / 2;
        std::nth_element(flat_d2.begin(), flat_d2.begin() + static_cast<std::ptrdiff_t>(mf), flat_d2.end());
        const double v_pair_flat = std::max(1e-12, flat_d2[mf] / 0.4549364);
        const double mean_i_flat = sum_i_flat / static_cast<double>(flat_d2.size());
        const double s0_prior = std::max(1e-10, prior_s0_sq);
        const double gn_eff = std::max(0.0, prior_gain);
        const double v_prior_flat = 2.0 * (s0_prior + gn_eff * mean_i_flat);
        if (v_pair_flat > 3.5 * v_prior_flat + 4e-8) return false;

        const double s0_eff = std::max(1e-11, std::clamp(
            0.5 * v_pair_flat - gn_eff * mean_i_flat, 0.35 * s0_prior, 3.0 * s0_prior));
        std::vector<double> z_all, z_edge;
        std::vector<std::pair<double, double>> iv_d2;
        z_all.reserve(samples.size());
        z_edge.reserve(samples.size() / 3 + 16);
        iv_d2.reserve(samples.size());
        for (const auto& s : samples) {
            const double iv = std::max(0.0, 0.5 * (static_cast<double>(s.a) + s.b));
            const double d2 = (static_cast<double>(s.a) - s.b) * (static_cast<double>(s.a) - s.b);
            const double v_exp = std::max(2e-11, 2.0 * (s0_eff + gn_eff * iv));
            const double z = d2 / v_exp;
            z_all.push_back(z);
            if (s.grad >= grad_q75) z_edge.push_back(z);
            iv_d2.emplace_back(iv, 0.5 * d2);
        }
        if (z_all.size() < 64 || z_edge.size() < 16) return false;
        const size_t a50 = z_all.size() / 2, a98 = (z_all.size() * 98) / 100;
        std::nth_element(z_all.begin(), z_all.begin() + static_cast<std::ptrdiff_t>(a50), z_all.end());
        const double q50_all = z_all[a50];
        std::nth_element(z_all.begin(), z_all.begin() + static_cast<std::ptrdiff_t>(a98), z_all.end());
        const double q98_all = z_all[a98];
        const size_t e90 = (z_edge.size() * 90) / 100, e98 = (z_edge.size() * 98) / 100;
        std::nth_element(z_edge.begin(), z_edge.begin() + static_cast<std::ptrdiff_t>(e90), z_edge.end());
        const double q90_edge = z_edge[e90];
        std::nth_element(z_edge.begin(), z_edge.begin() + static_cast<std::ptrdiff_t>(e98), z_edge.end());
        const double q98_edge = z_edge[e98];
        if (!(q50_all <= chi_q50_lim && q98_all <= chi_q99_lim &&
              q90_edge <= edge_q90_lim && q98_edge <= chi_q99_lim * 1.10)) {
            return false;
        }
        if (out_s0_sq && out_gain && iv_d2.size() >= 64) {
            std::sort(iv_d2.begin(), iv_d2.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            const size_t half = iv_d2.size() / 2;
            auto half_stats = [&](size_t b, size_t e, double& mu_i, double& var_1f) {
                std::vector<double> vs;
                vs.reserve(e - b);
                double si = 0.0;
                for (size_t k = b; k < e; ++k) { si += iv_d2[k].first; vs.push_back(iv_d2[k].second); }
                mu_i = si / static_cast<double>(std::max<size_t>(1, e - b));
                const size_t p50 = vs.size() / 2;
                std::nth_element(vs.begin(), vs.begin() + static_cast<std::ptrdiff_t>(p50), vs.end());
                var_1f = std::max(1e-11, vs[p50] / 0.4549364);
            };
            double i_lo = 0.0, v_lo = 0.0, i_hi = 0.0, v_hi = 0.0;
            half_stats(0, half, i_lo, v_lo);
            half_stats(half, iv_d2.size(), i_hi, v_hi);
            if (i_hi - i_lo >= 0.04) {
                const double g_est = std::clamp((v_hi - v_lo) / (i_hi - i_lo), 0.0, 2e-2);
                *out_gain = g_est;
                *out_s0_sq = std::max(1e-10, v_lo - g_est * i_lo);
            } else {
                *out_gain = 0.0;
                *out_s0_sq = std::max(1e-10, 0.5 * (v_lo + v_hi));
            }
        }
        return true;
    };

    double ref_s0 = 1e-8, ref_gn = 0.0;
    estimate_grid_frame_pg(stencils[static_cast<size_t>(ref_c)], ref_s0, ref_gn);
    double sec_s0 = 1e-8, sec_gn = 0.0;
    estimate_grid_frame_pg(stencils[static_cast<size_t>(sec_c)], sec_s0, sec_gn);
    const double comp_pair_s0 = std::max(1e-10, 0.5 * (ref_s0 + sec_s0));
    const double comp_pair_gn = std::max(0.0, 0.5 * (ref_gn + sec_gn));
    r.comp_sig0_sq = comp_pair_s0;
    r.comp_gain = comp_pair_gn;

    // Companion-only PG calibration & inter-companion stationarity (100% independent of Anchor Frame 0)
    int static_partner = -1;
    double s0_sum = 0.0, gn_sum = 0.0;
    int pair_var_cnt = 0;
    std::vector<uint8_t> comp_static_cand(r.is_static_zero.size(), 0u);
    std::vector<float> rao_mid;
    const bool have_rao = !rao_blks.empty() && Hb >= 8 && Wb >= 8;
    for (size_t idx = 1; idx < r.comp_indices.size(); ++idx) {
        const int n = r.comp_indices[idx];
        double n_s0 = 1e-8, n_gn = 0.0;
        estimate_grid_frame_pg(stencils[static_cast<size_t>(n)], n_s0, n_gn);
        const double cp_s0 = 0.5 * (ref_s0 + n_s0);
        const double cp_gn = 0.5 * (ref_gn + n_gn);
        const double alpha_mid = n_s0 / std::max(1e-20, ref_s0 + n_s0);
        const int alt_c = (r.comp_indices.size() >= 3)
            ? ((idx == 1) ? r.comp_indices[2] : r.comp_indices[1])
            : -1;
        bool rao_n_ok = true;
        if (have_rao) {
            const float* bg_ptr = nullptr;
            if (alt_c >= 0) {
                bg_ptr = rao_blks[static_cast<size_t>(alt_c)].data();
            } else {
                const size_t nb = static_cast<size_t>(Hb) * static_cast<size_t>(Wb);
                rao_mid.resize(nb);
                const float* bra = rao_blks[static_cast<size_t>(ref_c)].data();
                const float* brb = rao_blks[static_cast<size_t>(n)].data();
                for (size_t k = 0; k < nb; ++k) {
                    rao_mid[k] = static_cast<float>(alpha_mid * bra[k] + (1.0 - alpha_mid) * brb[k]);
                }
                bg_ptr = rao_mid.data();
            }
            rao_n_ok = eval_rao_box_static(
                rao_blks[static_cast<size_t>(ref_c)].data(),
                rao_blks[static_cast<size_t>(n)].data(),
                bg_ptr, Hb, Wb, 20.0);
        }
        double ps0 = 0.0, pgn = 0.0;
        if (rao_n_ok && check_pair_grid(ref_c, n, alt_c, alpha_mid, cp_s0, cp_gn, 1.25, 10.5, 4.0, &ps0, &pgn)) {
            comp_static_cand[static_cast<size_t>(n)] = 1u;
            if (static_partner < 0) static_partner = n;
            s0_sum += ps0;
            gn_sum += pgn;
            ++pair_var_cnt;
        }
    }
    if (pair_var_cnt > 0) {
        r.comp_sig0_sq = std::max(1e-10, s0_sum / pair_var_cnt);
        r.comp_gain = std::max(0.0, gn_sum / pair_var_cnt);
    }
    if (static_partner < 0) return;

    double anc_s0_est = r.comp_sig0_sq, anc_gn_est = r.comp_gain;
    estimate_grid_frame_pg(stencils[0], anc_s0_est, anc_gn_est);
    const double anc_pair_s0 = 0.5 * (std::max(r.comp_sig0_sq, anc_s0_est) + r.comp_sig0_sq);
    const double anc_pair_gn = 0.5 * (anc_gn_est + r.comp_gain);
    const bool rao_anc_ok = !have_rao || eval_rao_box_static(
        rao_blks[0].data(), rao_blks[static_cast<size_t>(ref_c)].data(),
        rao_blks[static_cast<size_t>(sec_c)].data(), Hb, Wb, 22.0);
    if (!rao_anc_ok || !check_pair_grid(0, ref_c, sec_c, 0.5, anc_pair_s0, anc_pair_gn, 1.35, 11.5, 4.4, nullptr, nullptr)) {
        return;
    }
    r.is_static_zero[static_cast<size_t>(ref_c)] = 1u;
    for (size_t idx = 1; idx < r.comp_indices.size(); ++idx) {
        const int n = r.comp_indices[idx];
        if (comp_static_cand[static_cast<size_t>(n)]) r.is_static_zero[static_cast<size_t>(n)] = 1u;
    }
}

} // namespace detail

inline bool is_anchor_silicon_defect_site(
    const float* anc_raw, const float* anc_cln, int H, int W, int r, int c,
    const uint8_t cfa6x6[6][6], double pg_sig0_sq, double pg_gain, float censor_limit_0,
    int origin_y = 0, int origin_x = 0
) noexcept {
    if (!anc_raw || !anc_cln || r < 0 || r >= H || c < 0 || c >= W) return false;
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(W) + static_cast<size_t>(c);
    const float center = anc_raw[idx];
    const float bg = anc_cln[idx];
    if (!std::isfinite(center) || !std::isfinite(bg)) return false;
    const float d = std::fabs(center - bg);
    const double dup_s0 = std::clamp(pg_sig0_sq, 1e-10, 1e-4);
    const double dup_gn = std::clamp(pg_gain, 0.0, 2e-3);
    const float noise_sd = std::sqrt(std::max(1e-10f,
        static_cast<float>(dup_s0 + dup_gn * std::max(0.0f, bg))));
    if (d <= std::max(0.002f, 5.0f * noise_sd)) return false;
    const float sat_ceil = 0.985f * std::max(1.0f, censor_limit_0);
    bool is_bayer = true;
    for (int ry = 0; ry < 6 && is_bayer; ++ry)
        for (int rx = 0; rx < 6; ++rx)
            if (cfa6x6[ry][rx] != cfa6x6[ry & 1][rx & 1]) { is_bayer = false; break; }
    float sub3[9];
    for (int k = 0; k < 9; ++k) sub3[k] = bg;
    sub3[4] = center;
    if (is_bayer) {
        for (int jr = -1; jr <= 1; ++jr) {
            for (int jc = -1; jc <= 1; ++jc) {
                if ((jr | jc) == 0) continue;
                const int rr = r + 2 * jr, cc = c + 2 * jc;
                if (rr >= 0 && rr < H && cc >= 0 && cc < W) {
                    sub3[(jr + 1) * 3 + (jc + 1)] = anc_raw[static_cast<size_t>(rr) * static_cast<size_t>(W) + static_cast<size_t>(cc)];
                }
            }
        }
    } else {
        const uint8_t ch0 = cfa6x6[(origin_y + r) % 6][(origin_x + c) % 6];
        for (int dy = -3; dy <= 3; ++dy) {
            const int rr = r + dy;
            if (rr < 0 || rr >= H) continue;
            for (int dx = -3; dx <= 3; ++dx) {
                if ((dy | dx) == 0) continue;
                const int cc = c + dx;
                if (cc < 0 || cc >= W) continue;
                if (cfa6x6[(origin_y + rr) % 6][(origin_x + cc) % 6] != ch0) continue;
                const int jr = (dy < 0) ? -1 : (dy > 0 ? 1 : 0);
                const int jc = (dx < 0) ? -1 : (dx > 0 ? 1 : 0);
                const float v = anc_raw[static_cast<size_t>(rr) * static_cast<size_t>(W) + static_cast<size_t>(cc)];
                sub3[(jr + 1) * 3 + (jc + 1)] = std::max(sub3[(jr + 1) * 3 + (jc + 1)], v);
            }
        }
    }
    return !nj_col::ridge_witness(sub3, 3, 3, 1, 1, center, bg, noise_sd, sat_ceil);
}

inline ExposureRoster analyze_exposures(
    const std::vector<std::vector<float>>& target_frames,
    const std::vector<float>& anchor_cleaned,
    const std::vector<float>& anchor_raw_orig,
    int H1, int W1,
    const uint8_t (&cfa6x6)[6][6],
    double sig0_sq, double gain,
    const std::vector<std::string>* pre_despike_digests = nullptr,
    float censor_limit_0 = 1.0f,
    bool g2_only_anchor_geom = false
) {
    ExposureRoster r;
    const int N = static_cast<int>(target_frames.size());
    if (N <= 0 || H1 <= 0 || W1 <= 0) return r;
    const size_t Np = static_cast<size_t>(H1) * static_cast<size_t>(W1);
    const float* anc_ptr = (!anchor_raw_orig.empty() && anchor_raw_orig.size() == Np)
        ? anchor_raw_orig.data() : target_frames[0].data();
    const float* anc_cln = (!anchor_cleaned.empty() && anchor_cleaned.size() == Np)
        ? anchor_cleaned.data() : target_frames[0].data();

    int cfa_per = 2;
    for (int ry = 0; ry < 6; ++ry) for (int rx = 0; rx < 6; ++rx) if (cfa6x6[ry][rx] != cfa6x6[ry & 1][rx & 1]) cfa_per = 6;
    int g2_py = 1, g2_px = 0;
    if (cfa_per == 2) {
        bool found_b = false;
        for (int py = 0; py < 2 && !found_b; ++py) {
            for (int px = 0; px < 2 && !found_b; ++px) {
                if (cfa6x6[py][px] == 2u) { g2_py = py; g2_px = 1 - px; found_b = true; }
            }
        }
    }
    const bool seal_g2 = g2_only_anchor_geom && (cfa_per == 2);

    // Duplicate check uses calibrated noise floor (clamped conservatively so duplicates are always caught, never false-triggered).
    const double dup_s0 = std::clamp(sig0_sq, 1e-10, 1e-4);
    const double dup_gn = std::clamp(gain, 0.0, 2e-3);

    if (pre_despike_digests && static_cast<int>(pre_despike_digests->size()) == N) {
        r.digests = *pre_despike_digests;
    } else {
        r.digests.resize(static_cast<size_t>(N));
        r.digests[0] = detail::digest_f32_plane(anc_ptr, Np);
        for (int n = 1; n < N; ++n) {
            r.digests[static_cast<size_t>(n)] = detail::digest_f32_plane(target_frames[static_cast<size_t>(n)].data(), Np);
        }
    }

    if (!anchor_raw_orig.empty() && anchor_raw_orig.size() == Np && !anchor_cleaned.empty() && anchor_cleaned.size() == Np) {
        r.anchor_c13_defect_mask.assign(Np, 0u);
        double ss = 0.0;
        for (int row = 0; row < H1; ++row) {
            for (int col = 0; col < W1; ++col) {
                const size_t i = static_cast<size_t>(row) * static_cast<size_t>(W1) + static_cast<size_t>(col);
                const float d = std::abs(anc_cln[i] - anchor_raw_orig[i]);
                if (d > 1.0f / 65535.0f) {
                    ++r.c13_modified_count;
                    ss += static_cast<double>(d) * static_cast<double>(d);
                    if (is_anchor_silicon_defect_site(
                            anchor_raw_orig.data(), anc_cln, H1, W1, row, col, cfa6x6, sig0_sq, gain, censor_limit_0)) {
                        r.anchor_c13_defect_mask[i] = 1u;
                        ++r.c13_defect_masked_count;
                    }
                }
            }
        }
        if (r.c13_modified_count > 0) {
            r.c13_modified_rms = std::sqrt(ss / static_cast<double>(Np));
        }
    }

    for (int n = 1; n < N; ++n) {
        const float* fn = target_frames[static_cast<size_t>(n)].data();
        const bool is_anc_dup = seal_g2
            ? detail::planes_are_duplicate_exposure_g2(anc_ptr, fn, H1, W1, g2_py, g2_px, dup_s0, dup_gn)
            : (r.digests[static_cast<size_t>(n)] == r.digests[0] ||
               detail::planes_are_duplicate_exposure(anc_ptr, fn, H1, W1, dup_s0, dup_gn) ||
               detail::planes_are_duplicate_exposure(anc_cln, fn, H1, W1, dup_s0, dup_gn));
        if (is_anc_dup) {
            r.dropped_anchor_duplicates.push_back(n);
            continue;
        }
        bool dup_comp = false;
        for (int m : r.comp_indices) {
            if (r.digests[static_cast<size_t>(n)] == r.digests[static_cast<size_t>(m)] ||
                detail::planes_are_duplicate_exposure(target_frames[static_cast<size_t>(m)].data(), fn, H1, W1, dup_s0, dup_gn)) {
                dup_comp = true;
                break;
            }
        }
        if (dup_comp) {
            r.dropped_companion_duplicates.push_back(n);
            continue;
        }
        r.comp_indices.push_back(n);
    }
    r.reference_excluded = !r.comp_indices.empty();

    // Noise-calibrated chi^2_1 + high-gradient edge stationarity test for exact (0,0) bursts (textured OR flat)
    // plus anchor-free inter-companion Poisson-Gaussian noise calibration!
    r.is_static_zero.assign(static_cast<size_t>(N), 0u);
    r.comp_sig0_sq = std::max(1e-10, sig0_sq);
    r.comp_gain = std::max(0.0, gain);
    const int stat_margin = std::max(6, cfa_per + 2);
    if (!r.comp_indices.empty() && H1 > 2 * stat_margin + 4 && W1 > 2 * stat_margin + 4) {
        int sy = std::max(1, (H1 - 2 * stat_margin) / 96);
        int sx = std::max(1, (W1 - 2 * stat_margin) / 96);
        if (seal_g2) {
            sy = std::max(2, (sy + 1) & ~1);
            sx = std::max(2, (sx + 1) & ~1);
        }
        const int bsz = detail::static_rao_block_size(H1, W1, cfa_per);
        const int Hb = H1 / bsz, Wb = W1 / bsz;
        const int strip_h = bsz * std::max(1, 256 / bsz);
        const int y_start = seal_g2 ? ((stat_margin & ~1) + g2_py) : stat_margin;
        const int x_start = seal_g2 ? ((stat_margin & ~1) + g2_px) : stat_margin;

        std::vector<std::vector<detail::GridStencilSample>> stencils(static_cast<size_t>(N));
        for (int y0 = 0; y0 < H1; y0 += strip_h) {
            const int sh = std::min(strip_h, H1 - y0);
            for (int lr = cfa_per; lr + cfa_per < sh; ++lr) {
                const int gy = y0 + lr;
                if (gy < y_start || gy >= H1 - stat_margin || ((gy - y_start) % sy) != 0) continue;
                auto push_row = [&](int fidx, const float* base) {
                    const float* pn = base + static_cast<size_t>(gy) * static_cast<size_t>(W1);
                    const float* pn_vp = pn + static_cast<size_t>(cfa_per) * static_cast<size_t>(W1);
                    const float* pn_vm = pn - static_cast<size_t>(cfa_per) * static_cast<size_t>(W1);
                    auto& dst = stencils[static_cast<size_t>(fidx)];
                    for (int x = x_start; x < W1 - stat_margin; x += sx) {
                        dst.push_back({pn[x], pn[x + cfa_per], pn[x - cfa_per], pn_vp[x], pn_vm[x]});
                    }
                };
                push_row(0, anc_ptr);
                for (int cidx : r.comp_indices) {
                    push_row(cidx, target_frames[static_cast<size_t>(cidx)].data());
                }
            }
        }

        std::vector<std::vector<float>> rao_blks;
        if (Hb >= 8 && Wb >= 8) {
            const size_t nb = static_cast<size_t>(Hb) * static_cast<size_t>(Wb);
            rao_blks.resize(static_cast<size_t>(N));
            auto fill_rao = [&](int fidx, const float* plane) {
                rao_blks[static_cast<size_t>(fidx)].resize(nb);
                if (!seal_g2) {
                    detail::fill_static_rao_block_rows(plane, W1, bsz, Wb, 0, Hb, rao_blks[static_cast<size_t>(fidx)].data());
                    return;
                }
                const float nan_f = std::numeric_limits<float>::quiet_NaN();
                for (int br = 0; br < Hb; ++br) {
                    float* drow = rao_blks[static_cast<size_t>(fidx)].data() + static_cast<size_t>(br) * static_cast<size_t>(Wb);
                    const int y_base = br * bsz;
                    for (int bc = 0; bc < Wb; ++bc) {
                        const int x_base = bc * bsz;
                        std::vector<float> ph_vals;
                        int hi_cnt = 0;
                        bool ok = true;
                        for (int dy = g2_py; dy < bsz && ok; dy += 2) {
                            const float* srow = plane + static_cast<size_t>(y_base + dy) * static_cast<size_t>(W1) + x_base;
                            for (int dx = g2_px; dx < bsz; dx += 2) {
                                const float v = srow[dx];
                                if (!std::isfinite(v) || v <= -0.05f) { ok = false; break; }
                                if (v >= 0.92f) { ++hi_cnt; continue; }
                                ph_vals.push_back(v);
                            }
                        }
                        if (!ok || hi_cnt >= 2 || ph_vals.size() < 4) {
                            drow[bc] = nan_f;
                        } else {
                            std::sort(ph_vals.begin(), ph_vals.end());
                            double s_mid = 0.0;
                            for (size_t k = 1; k + 1 < ph_vals.size(); ++k) s_mid += static_cast<double>(ph_vals[k]);
                            drow[bc] = static_cast<float>(s_mid / static_cast<double>(ph_vals.size() - 2));
                        }
                    }
                }
            };
            fill_rao(0, anc_ptr);
            for (int cidx : r.comp_indices) {
                fill_rao(cidx, target_frames[static_cast<size_t>(cidx)].data());
            }
        }
        detail::resolve_static_roster_from_grid(r, stencils, rao_blks, Hb, Wb, sig0_sq, gain);
    }
    return r;
}

struct FrameShiftCert {
    bool int_basin_locked = false;
    bool subpixel_rigid_updated = false;
    bool affine_updated = false;
    bool coloc_certified = false;
    float dy = 0.0f;       // continuous shift at (yc, xc) in native 1x pixels
    float dx = 0.0f;
    float yc = 0.0f;       // reference center (native 1x coordinates in full frame)
    float xc = 0.0f;
    float ayx = 0.0f, ayy = 0.0f; // dy(y,x) = dy + ayx*(x - xc) + ayy*(y - yc)
    float axx = 0.0f, axy = 0.0f; // dx(y,x) = dx + axx*(x - xc) + axy*(y - yc)
    float r_sub = 99.0f;   // measured continuous distance to nearest integer shift (native px)
    float se_rad = 99.0f;  // spatial standard error of shift (native px)
    float max_corner_diff = 0.0f;
    float r_upper = 99.0f; // worst-case upper bound across frame
    float eval_dy(float gy, float gx) const noexcept { return dy + ayx * (gx - xc) + ayy * (gy - yc); }
    float eval_dx(float gy, float gx) const noexcept { return dx + axx * (gx - xc) + axy * (gy - yc); }
};

// Multi-channel SNR-weighted integer-PixelShift & R/B-stroke rigid/affine confirmation with full-frame corner certification.
inline size_t confirm_integer_or_colour_burst(
    const std::vector<std::vector<float>>& frames_lin,
    int H1, int W1,
    const uint8_t (&cfa6x6)[6][6],
    double sig0_sq, double gain,
    std::vector<std::vector<float>>& flows_fy,
    std::vector<std::vector<float>>& flows_fx,
    bool allow_subpixel_rigid = true,
    std::vector<FrameShiftCert>* out_certs = nullptr,
    int full_H1 = -1,
    int win_origin_y = 0,
    const std::vector<std::vector<float>>* ext_top_band = nullptr,
    int ext_top_y0 = 0, int ext_top_h = 0,
    const std::vector<std::vector<float>>* ext_bot_band = nullptr,
    int ext_bot_y0 = 0, int ext_bot_h = 0
) {
    using namespace nj_col;
    const int N = static_cast<int>(frames_lin.size());
    const int Wh = W1 / 2;
    const int eff_full_H1 = (full_H1 > 0) ? full_H1 : H1;
    if (N < 2 || H1 < 48 || W1 < 48 || static_cast<int>(flows_fy.size()) != N || static_cast<int>(flows_fx.size()) != N) return 0;

    // Extract bounded central window (<= 256x256) aligned to 6x6 period so runtime is < 5 ms even on 45MP.
    const int wh = std::min(H1, 256) - (std::min(H1, 256) % 6);
    const int ww = std::min(W1, 256) - (std::min(W1, 256) % 6);
    if (wh < 42 || ww < 42) return 0;
    const int y0 = (((H1 - wh) / 2) / 6) * 6;
    const int x0 = (((W1 - ww) / 2) / 6) * 6;
    const size_t np = static_cast<size_t>(wh) * static_cast<size_t>(ww);

    int cfa_per = 2;
    for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) if (cfa6x6[r][c] != cfa6x6[r & 1][c & 1]) cfa_per = 6;

    std::vector<uint8_t> ch(np);
    P anchor_win(np);
    double mean_val = 0.0;
    for (int y = 0; y < wh; ++y) {
        for (int x = 0; x < ww; ++x) {
            const size_t i = static_cast<size_t>(y) * ww + x;
            ch[i] = cfa6x6[(y0 + y) % 6][(x0 + x) % 6];
            anchor_win[i] = frames_lin[0][static_cast<size_t>(y0 + y) * W1 + (x0 + x)];
            mean_val += std::max(0.0f, anchor_win[i]);
        }
    }
    mean_val = std::max(1e-6, mean_val / static_cast<double>(np));

    const double base_sd = std::sqrt(std::clamp(sig0_sq + gain * mean_val, 1e-10, 4e-4));
    const double hub_k = std::max(0.0025, 3.0 * base_sd);

    const RGB norm1 = coverage(ch, wh, ww, 1.05);
    const RGB ap1 = planes(anchor_win, ch, norm1, wh, ww, 1.05);
    const RGB norm2 = coverage(ch, wh, ww, 1.85);
    const RGB ap2 = planes(anchor_win, ch, norm2, wh, ww, 1.85);

    std::array<double, 3> grad_e{0.0, 0.0, 0.0};
    std::array<P, 3> agx, agy;
    for (int c = 0; c < 3; ++c) {
        gradients(ap1[c], wh, ww, agx[c], agy[c]);
        for (int y = 8; y < wh - 8; y += 2) {
            for (int x = 8; x < ww - 8; x += 2) {
                const size_t i = static_cast<size_t>(y) * ww + x;
                grad_e[c] += static_cast<double>(agx[c][i]) * agx[c][i] + static_cast<double>(agy[c][i]) * agy[c][i];
            }
        }
    }
    const double g_tot = grad_e[0] + grad_e[1] + grad_e[2] + 1e-20;
    std::array<double, 3> cwt = {
        std::clamp(0.20 + 0.80 * (grad_e[0] / g_tot), 0.20, 1.0),
        std::clamp(0.35 + 0.65 * (grad_e[1] / g_tot), 0.35, 1.0),
        std::clamp(0.20 + 0.80 * (grad_e[2] / g_tot), 0.20, 1.0),
    };
    std::vector<float> pix_gw(np, 0.02f);
    const double g_nf = std::max(1e-12, 0.6 * base_sd * base_sd);
    double st_xx = 0.0, st_xy = 0.0, st_yy = 0.0;
    for (int y = 4; y < wh - 4; ++y) {
        for (int x = 4; x < ww - 4; ++x) {
            const size_t i = static_cast<size_t>(y) * ww + x;
            double gs = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double gx = agx[c][i], gy = agy[c][i];
                gs += cwt[c] * (gx * gx + gy * gy);
                st_xx += cwt[c] * gx * gx;
                st_xy += cwt[c] * gx * gy;
                st_yy += cwt[c] * gy * gy;
            }
            pix_gw[i] = static_cast<float>(std::clamp((gs - 1.5 * g_nf) / (10.0 * g_nf), 0.015, 1.0));
        }
    }
    const double st_tr = st_xx + st_yy;
    const double st_disc = std::hypot(st_xx - st_yy, 2.0 * st_xy);
    const double st_lam_max = 0.5 * (st_tr + st_disc);
    const double st_lam_min = std::max(0.0, 0.5 * (st_tr - st_disc));
    const bool well_posed_2d = (st_lam_max > 1e-12) &&
        (st_lam_min >= 0.08 * st_lam_max ||
         (st_lam_min >= 25.0 * static_cast<double>(np) * g_nf && st_lam_min >= 0.004 * st_lam_max));

    std::vector<P> cur_wins(static_cast<size_t>(N));
    for (int n = 1; n < N; ++n) {
        cur_wins[static_cast<size_t>(n)].resize(np);
        for (int y = 0; y < wh; ++y) {
            std::copy_n(frames_lin[static_cast<size_t>(n)].data() + static_cast<size_t>(y0 + y) * W1 + x0,
                        ww, cur_wins[static_cast<size_t>(n)].data() + static_cast<size_t>(y) * ww);
        }
    }

    // Scale-free same-CFA exact integer lock helper: returns true & (out_ky, out_kx) when a single integer shift
    // reduces raw same-CFA MSE by >40x over runner-up AND exhibits pure Gaussian noise tail (q99/q50 <= 19.5).
    auto exact_same_cfa_shift = [&](const P& wa, const P& wb, int max_r, int& out_ky, int& out_kx) -> bool {
// H4 accepts only MSE(best) < .025 * MSE(second). Two complete admissible
// candidates upper-bound the second. A positive partial sum / maximum count
// lower-bounds every possible winner, independent of the Gaussian-tail test.
if (cfa_per==2 && max_r>=2) {
    auto range = [&](int ky, int kx) {
        return std::array<int,4>{std::max(6,6-ky),std::min(wh-6,wh-6-ky),
                                 std::max(6,6-kx),std::min(ww-6,ww-6-kx)};
    };
    auto mse = [&](int kx) -> double {
        const auto p=range(0,kx);
        double sum=0.;int cnt=0;
        for(int y=p[0];y<p[1];++y){
            const float* a=wa.data()+size_t(y)*ww;const float* b=wb.data()+size_t(y)*ww+kx;
            for(int x=p[2];x<p[3];++x){
                const double a0=a[x],b0=b[x];
                if(a0>-.05 && a0<.95 && b0>-.05 && b0<.95){
                    const double e=a0-b0;sum+=e*e;++cnt;
                }
            }
        }
        return cnt>=128 ? sum/double(cnt) : -1.;
    };
    const double m0=mse(0),m1=mse(2);
    if(m0>=0. && m1>=0.) {
        // At most 256^2 binary64 additions of nonnegative squares, each < 1.
        // The 1/32 cutoff leaves >20% slack around the frozen 1/40 decision.
        const double cut=std::max(m0,m1)*(1./32.);
        bool rejected=true;
        for(int ky=-max_r;ky<=max_r && rejected;++ky)for(int kx=-max_r;kx<=max_r && rejected;++kx){
            if(ky==0 && (kx==0 || kx==2)){
                if(!((kx==0?m0:m1)>cut))rejected=false;
                continue;
            }
            int bits[2]{};
            for(int y=0;y<2;++y)for(int x=0;x<2;++x)
                if(cfa6x6[y][x]==cfa6x6[(y+ky+16)&1][(x+kx+16)&1])bits[y]|=1<<x;
            if((bits[0]|bits[1])==0)continue;
            const auto p=range(ky,kx);
            const int maxcnt=(p[1]-p[0])*(p[3]-p[2]);
            const double limit=cut*maxcnt;
            double sum=0.;int cnt=0;
            for(int y=p[0];y<p[1] && sum<=limit;++y){
                const int rowmask=bits[y&1];
                if(!rowmask)continue;
                const int begin=p[2]+(!(rowmask&(1<<(p[2]&1)))?1:0);
                const int step=(rowmask==3)?1:2;
                const float* a=wa.data()+size_t(y)*ww;
                const float* b=wb.data()+ptrdiff_t(y+ky)*ww+kx;
                for(int x=begin;x<p[3];x+=step){
                    const double a0=a[x],b0=b[x];
                    if(a0>-.05 && a0<.95 && b0>-.05 && b0<.95){
                        const double e=a0-b0;sum+=e*e;++cnt;
                    }
                }
            }
            if(sum<=limit && cnt>=128)rejected=false;
        }
        if(rejected)return false;
    }
}

        struct Cand { double mse; double tail; int ky, kx; };
        std::vector<Cand> cs;
        std::vector<double> d2v;
        d2v.reserve(np / 2);
        for (int ky = -max_r; ky <= max_r; ++ky) {
            for (int kx = -max_r; kx <= max_r; ++kx) {
                d2v.clear();
                double sum = 0.0;
                const int ry0 = std::max(6, 6 - ky), ry1 = std::min(wh - 6, wh - 6 - ky);
                const int rx0 = std::max(6, 6 - kx), rx1 = std::min(ww - 6, ww - 6 - kx);
                for (int y = ry0; y < ry1; ++y) {
                    for (int x = rx0; x < rx1; ++x) {
                        const size_t i0 = static_cast<size_t>(y) * ww + x;
                        const size_t i1 = static_cast<size_t>(y + ky) * ww + (x + kx);
                        if (ch[i0] != ch[i1]) continue;
                        const double v0 = wa[i0], v1 = wb[i1];
                        if (v0 > -0.05 && v0 < 0.95 && v1 > -0.05 && v1 < 0.95) {
                            const double d2 = (v0 - v1) * (v0 - v1);
                            d2v.push_back(d2);
                            sum += d2;
                        }
                    }
                }
                if (d2v.size() >= 128) {
                    const size_t m50 = d2v.size() / 2, m99 = (d2v.size() * 99) / 100;
                    std::nth_element(d2v.begin(), d2v.begin() + static_cast<std::ptrdiff_t>(m50), d2v.end());
                    const double q50 = d2v[m50];
                    std::nth_element(d2v.begin(), d2v.begin() + static_cast<std::ptrdiff_t>(m99), d2v.end());
                    const double q99 = d2v[m99];
                    cs.push_back({sum / static_cast<double>(d2v.size()), q99 / std::max(1e-15, q50), ky, kx});
                }
            }
        }
        std::sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) { return a.mse < b.mse; });
        if (cs.size() >= 2 && cs[0].mse < 0.025 * cs[1].mse && cs[0].tail <= 19.5) {
            out_ky = cs[0].ky;
            out_kx = cs[0].kx;
            return true;
        }
        return false;
    };

    std::vector<uint8_t> int_locked(static_cast<size_t>(N), 0u);
    std::vector<int> lock_ky(static_cast<size_t>(N), 0), lock_kx(static_cast<size_t>(N), 0);
    {
        // Phase A1: Direct same-CFA lock against Anchor (40x MSE margin + Gaussian tail <= 19.5 self-certifies discrete 2D uniqueness)
        for (int n = 1; n < N; ++n) {
            int ky = 0, kx = 0;
            if (exact_same_cfa_shift(anchor_win, cur_wins[static_cast<size_t>(n)], 3, ky, kx)) {
                int_locked[static_cast<size_t>(n)] = 1u;
                lock_ky[static_cast<size_t>(n)] = ky;
                lock_kx[static_cast<size_t>(n)] = kx;
            }
        }
        // Phase A2: Cross-companion exact G==G lock for odd Bayer shifts (e.g. (0,+-1) paired with (+-1,0))!
        if (cfa_per == 2) {
            for (int m = 1; m < N; ++m) {
                if (int_locked[static_cast<size_t>(m)]) continue;
                for (int n = m + 1; n < N; ++n) {
                    if (int_locked[static_cast<size_t>(n)] || int_locked[static_cast<size_t>(m)]) continue;
                    int ry = 0, rx = 0;
                    if (!exact_same_cfa_shift(cur_wins[static_cast<size_t>(m)], cur_wins[static_cast<size_t>(n)], 4, ry, rx)) continue;
                    const RGB mp2_m = planes(cur_wins[static_cast<size_t>(m)], ch, norm2, wh, ww, 1.85);
                    const RGB mp2_n = planes(cur_wins[static_cast<size_t>(n)], ch, norm2, wh, ww, 1.85);
                    struct OddPair { double err; int kym, kxm, kyn, kxn; };
                    std::vector<OddPair> ops;
                    for (int ky = -3; ky <= 3; ++ky) {
                        for (int kx = -3; kx <= 3; ++kx) {
                            if (((ky + kx) & 1) == 0) continue;
                            const int kyn = ky + ry, kxn = kx + rx;
                            if (std::abs(kyn) > 3 || std::abs(kxn) > 3) continue;
                            const int y_lo = std::max({8, 8 - ky, 8 - kyn}), y_hi = std::min({wh - 8, wh - 8 - ky, wh - 8 - kyn});
                            const int x_lo = std::max({8, 8 - kx, 8 - kxn}), x_hi = std::min({ww - 8, ww - 8 - kx, ww - 8 - kxn});
                            double esum = 0.0;
                            int cnt = 0;
                            for (int y = y_lo; y < y_hi; ++y) {
                                for (int x = x_lo; x < x_hi; ++x) {
                                    const double ga = ap2[1][static_cast<size_t>(y) * ww + x];
                                    const double gm = mp2_m[1][static_cast<size_t>(y + ky) * ww + (x + kx)];
                                    const double gn = mp2_n[1][static_cast<size_t>(y + kyn) * ww + (x + kxn)];
                                    esum += 0.5 * ((ga - gm) * (ga - gm) + (ga - gn) * (ga - gn));
                                    ++cnt;
                                }
                            }
                            if (cnt >= 128) ops.push_back({esum / cnt, ky, kx, kyn, kxn});
                        }
                    }
                    std::sort(ops.begin(), ops.end(), [](const OddPair& a, const OddPair& b) { return a.err < b.err; });
                    if (ops.size() >= 2 && ops[0].err < 0.05 * ops[1].err) {
                        int_locked[static_cast<size_t>(m)] = 1u;
                        lock_ky[static_cast<size_t>(m)] = ops[0].kym;
                        lock_kx[static_cast<size_t>(m)] = ops[0].kxm;
                        int_locked[static_cast<size_t>(n)] = 1u;
                        lock_ky[static_cast<size_t>(n)] = ops[0].kyn;
                        lock_kx[static_cast<size_t>(n)] = ops[0].kxn;
                    }
                }
            }
        }
    }

    if (out_certs) out_certs->assign(static_cast<size_t>(N), FrameShiftCert{});
    const bool green_dominant = (grad_e[1] >= 0.20 * g_tot);
    // Scale Gaussian anti-aliasing bandwidth proportionally to the Green sublattice period (2 px Bayer -> 1.85, 3 px X-Trans -> 2.80)
    // so fundamental CFA sampling-phase alias exp(-0.5 * (2*pi/T)^2 * sigma^2) < 2e-8 on both Bayer and X-Trans.
    const double cert_sigma = (cfa_per == 6) ? 2.80 : 1.85;
    const RGB norm_cert = (cfa_per == 6) ? coverage(ch, wh, ww, cert_sigma) : norm2;
    const RGB ap_cert = (cfa_per == 6) ? planes(anchor_win, ch, norm_cert, wh, ww, cert_sigma) : ap2;

    auto sample_cubic = [](const P& p, int h, int w, double xf, double yf) noexcept -> double {
        const int ix = static_cast<int>(std::floor(xf));
        const int iy = static_cast<int>(std::floor(yf));
        const double tx = xf - ix;
        const double ty = yf - iy;
        auto cr_w = [](double t, double (&w4)[4]) noexcept {
            const double t2 = t * t, t3 = t2 * t;
            w4[0] = -0.5 * t + t2 - 0.5 * t3;
            w4[1] = 1.0 - 2.5 * t2 + 1.5 * t3;
            w4[2] = 0.5 * t + 2.0 * t2 - 1.5 * t3;
            w4[3] = -0.5 * t2 + 0.5 * t3;
        };
        double wx[4], wy[4];
        cr_w(tx, wx);
        cr_w(ty, wy);
        double acc = 0.0;
        for (int j = 0; j < 4; ++j) {
            const int yy = std::clamp(iy + j - 1, 0, h - 1);
            const float* row = p.data() + static_cast<size_t>(yy) * w;
            double rx = 0.0;
            for (int i = 0; i < 4; ++i) {
                const int xx = std::clamp(ix + i - 1, 0, w - 1);
                rx += wx[i] * static_cast<double>(row[xx]);
            }
            acc += wy[j] * rx;
        }
        return acc;
    };

    RGB gxa1, gya1, gxa2, gya2;
    for (int c = 0; c < 3; ++c) {
        if (green_dominant && c != 1) continue;
        gradients(ap1[c], wh, ww, gxa1[c], gya1[c]);
        gradients(ap_cert[c], wh, ww, gxa2[c], gya2[c]);
    }
    auto refine_and_certify_int_basin = [&](const P& cur_win, int ky, int kx, bool from_exact_int_lock) -> FrameShiftCert {
        FrameShiftCert fc;
        fc.int_basin_locked = from_exact_int_lock;
        // When cfa_per == 2 and (ky, kx) has even parity (e.g. (0, 0)), anchor and companion share identical CFA sites
        // everywhere, so zero cross-CFA sampling-phase alias exists and sharp sigma=1.05 preserves full gradient SNR.
        const bool same_cfa_bayer = (cfa_per == 2) && ((ky & 1) == 0) && ((kx & 1) == 0);
        const double use_sig = same_cfa_bayer ? 1.05 : cert_sigma;
        const RGB& ap_use = same_cfa_bayer ? ap1 : ap_cert;
        const RGB& gxa_use = same_cfa_bayer ? gxa1 : gxa2;
        const RGB& gya_use = same_cfa_bayer ? gya1 : gya2;
        const RGB mp_g = planes(cur_win, ch, same_cfa_bayer ? norm1 : norm_cert, wh, ww, use_sig);
        RGB gxb, gyb;
        for (int c = 0; c < 3; ++c) {
            if (green_dominant && c != 1) continue;
            gradients(mp_g[c], wh, ww, gxb[c], gyb[c]);
        }
        struct RectFit {
            double dy = 0.0, dx = 0.0;
            double h00 = 0.0, h01 = 0.0, h11 = 0.0;
            double lmin = 0.0, lmax = 0.0, sig_r2 = 1.0;
            int cnt = 0;
        };
        auto solve_rect = [&](int ry0, int ry1, int rx0, int rx1) -> RectFit {
            RectFit rf;
            double dx_r = 0.0, dy_r = 0.0;
            double h00 = 0.0, h01 = 0.0, h11 = 0.0, sum_er2 = 0.0;
            int cnt = 0;
            for (int it = 0; it < 10; ++it) {
                h00 = 0.0; h01 = 0.0; h11 = 0.0; sum_er2 = 0.0; cnt = 0;
                double b0 = 0.0, b1 = 0.0;
                for (int y = ry0; y < ry1; ++y) {
                    const double v = y + ky + dy_r;
                    if (v < 3.0 || v > wh - 4.0) continue;
                    for (int x = rx0; x < rx1; ++x) {
                        const double u = x + kx + dx_r;
                        if (u < 3.0 || u > ww - 4.0) continue;
                        const size_t i = static_cast<size_t>(y) * ww + x;
                        for (int c = 0; c < 3; ++c) {
                            if (green_dominant && c != 1) continue;
                            const double cw = green_dominant ? 1.0 : cwt[c];
                            const double er = ap_use[c][i] - sample_cubic(mp_g[c], wh, ww, u, v);
                            const double gx = 0.5 * (gxa_use[c][i] + sample(gxb[c], wh, ww, u, v));
                            const double gy = 0.5 * (gya_use[c][i] + sample(gyb[c], wh, ww, u, v));
                            h00 += cw * gx * gx;
                            h01 += cw * gx * gy;
                            h11 += cw * gy * gy;
                            b0 += cw * er * gx;
                            b1 += cw * er * gy;
                            sum_er2 += cw * er * er;
                            ++cnt;
                        }
                    }
                }
                const double tr = h00 + h11;
                const double disc = std::hypot(h00 - h11, 2.0 * h01);
                const double lmax = 0.5 * (tr + disc);
                const double lmin = std::max(0.0, 0.5 * (tr - disc));
                if (lmax < 1e-12) break;
                // Spectral subspace projection: zero step along unobservable 1D tangent nullspace!
                const double ang = 0.5 * std::atan2(2.0 * h01, h00 - h11);
                const double ca = std::cos(ang), sa = std::sin(ang);
                const double g1 = ca * b0 + sa * b1;
                const double g2 = -sa * b0 + ca * b1;
                const double s1 = g1 / (lmax + 1e-5 * lmax);
                const bool rect_2d = (lmin >= 0.025 * lmax) || (lmin >= 25.0 * static_cast<double>(std::max(1, cnt)) * g_nf && lmin >= 0.004 * lmax);
                const double s2 = rect_2d ? (g2 / (lmin + 1e-5 * lmax)) : 0.0;
                const double sdx = std::clamp(ca * s1 - sa * s2, -0.35, 0.35);
                const double sdy = std::clamp(sa * s1 + ca * s2, -0.35, 0.35);
                dx_r += sdx;
                dy_r += sdy;
                if (std::hypot(sdx, sdy) < 1e-6) break;
            }
            const double tr = h00 + h11;
            const double disc = std::hypot(h00 - h11, 2.0 * h01);
            rf.h00 = h00; rf.h01 = h01; rf.h11 = h11;
            rf.lmax = 0.5 * (tr + disc);
            rf.lmin = std::max(0.0, 0.5 * (tr - disc));
            rf.sig_r2 = sum_er2 / static_cast<double>(std::max(1, cnt - 2));
            rf.cnt = cnt;
            rf.dy = static_cast<double>(ky) + dy_r;
            rf.dx = static_cast<double>(kx) + dx_r;
            return rf;
        };

        const int pad = 10;
        const RectFit full = solve_rect(pad, wh - pad, pad, ww - pad);
        const int my = wh / 2, mx = ww / 2;
        const int qy0[4] = {pad, pad, my, my}, qy1[4] = {my, my, wh - pad, wh - pad};
        const int qx0[4] = {pad, mx, pad, mx}, qx1[4] = {mx, ww - pad, mx, ww - pad};
        double quad_mahal_num = 0.0, quad_tr_sum = 0.0;
        int valid_q = 0;
        for (int q = 0; q < 4; ++q) {
            if (qy1[q] - qy0[q] < 12 || qx1[q] - qx0[q] < 12) continue;
            const RectFit qf = solve_rect(qy0[q], qy1[q], qx0[q], qx1[q]);
            const double qtr = qf.h00 + qf.h11;
            if (qf.lmax > 1e-12 && qf.cnt >= 64) {
                const double ddx = qf.dx - full.dx;
                const double ddy = qf.dy - full.dy;
                const double q_e = std::max(0.0, qf.h00 * ddx * ddx + 2.0 * qf.h01 * ddx * ddy + qf.h11 * ddy * ddy);
                quad_mahal_num += q_e;
                quad_tr_sum += qtr;
                ++valid_q;
            }
        }
        const bool is_2d = (full.lmax > 1e-10) &&
            (full.lmin >= 0.03 * full.lmax ||
             (full.lmin >= 25.0 * static_cast<double>(std::max(1, full.cnt)) * g_nf && full.lmin >= 0.004 * full.lmax));
        const bool obs_ok = (is_2d || (from_exact_int_lock && full.lmax > 1e-9)) && (valid_q >= 2);
        const double inv_h_trace = is_2d
            ? ((1.0 / full.lmax) + (1.0 / std::max(1e-20, full.lmin)))
            : (1.0 / std::max(1e-20, full.lmax));
        const double var_gn = obs_ok ? (full.sig_r2 * inv_h_trace) : 1e4;
        const double var_spat = (obs_ok && quad_tr_sum > 1e-16) ? (quad_mahal_num / quad_tr_sum) : 1e4;
        const float r_sub = static_cast<float>(std::hypot(full.dy - std::round(full.dy), full.dx - std::round(full.dx)));
        const float se_rad = obs_ok
            ? static_cast<float>(std::max(std::sqrt(std::max(0.0, var_gn)), 0.5 * std::sqrt(std::max(0.0, var_spat))))
            : 99.0f;
        fc.dy = static_cast<float>(full.dy);
        fc.dx = static_cast<float>(full.dx);
        fc.r_sub = r_sub;
        fc.se_rad = se_rad;
        fc.r_upper = r_sub + 1.2f * se_rad;
        fc.coloc_certified = obs_ok && (fc.r_upper <= 0.015f);
        return fc;
    };

    // Full-frame 4-outer-corner bicubic subpixel solver: certifies global translational co-location AND fits 6-DOF affine micro-roll
    const bool has_outer_frame = (eff_full_H1 > wh + 12 || W1 > ww + 12);
    struct CornerPatchSpec {
        int gy0 = 0, gx0 = 0, ph = 0, pw = 0;
        double yc = 0.0, xc = 0.0;
        std::vector<uint8_t> ch;
        P anc;
        RGB norm1, ap1, gxa1, gya1;
        RGB normc, apc, gxac, gyac;
        bool g_well_2d = false;
        bool ready = false;
    };
    std::array<CornerPatchSpec, 4> cspecs{};
    auto read_global_patch = [&](int fn, int gy0, int gx0, int ph, int pw, P& dst) -> bool {
        dst.resize(static_cast<size_t>(ph) * static_cast<size_t>(pw));
        if (gy0 >= win_origin_y && gy0 + ph <= win_origin_y + H1) {
            const float* src = frames_lin[static_cast<size_t>(fn)].data();
            for (int r = 0; r < ph; ++r) {
                std::copy_n(src + static_cast<size_t>(gy0 - win_origin_y + r) * W1 + gx0, pw, dst.data() + static_cast<size_t>(r) * pw);
            }
            return true;
        }
        if (ext_top_band && static_cast<int>(ext_top_band->size()) == N && gy0 >= ext_top_y0 && gy0 + ph <= ext_top_y0 + ext_top_h) {
            const float* src = (*ext_top_band)[static_cast<size_t>(fn)].data();
            for (int r = 0; r < ph; ++r) {
                std::copy_n(src + static_cast<size_t>(gy0 - ext_top_y0 + r) * W1 + gx0, pw, dst.data() + static_cast<size_t>(r) * pw);
            }
            return true;
        }
        if (ext_bot_band && static_cast<int>(ext_bot_band->size()) == N && gy0 >= ext_bot_y0 && gy0 + ph <= ext_bot_y0 + ext_bot_h) {
            const float* src = (*ext_bot_band)[static_cast<size_t>(fn)].data();
            for (int r = 0; r < ph; ++r) {
                std::copy_n(src + static_cast<size_t>(gy0 - ext_bot_y0 + r) * W1 + gx0, pw, dst.data() + static_cast<size_t>(r) * pw);
            }
            return true;
        }
        return false;
    };
    if (has_outer_frame) {
        int max_ch = std::min(144, eff_full_H1 / 2);
        if (ext_top_band && ext_top_h > 0) max_ch = std::min(max_ch, ext_top_h);
        if (ext_bot_band && ext_bot_h > 0) max_ch = std::min(max_ch, ext_bot_h);
        const int ch_p = max_ch - (max_ch % 6);
        const int max_cw = std::min(144, W1 / 2);
        const int cw_p = max_cw - (max_cw % 6);
        if (ch_p >= 42 && cw_p >= 42) {
            const int ty_top = ext_top_band ? (((ext_top_y0 + 5) / 6) * 6) : 0;
            const int ty_bot = ((eff_full_H1 - ch_p) / 6) * 6;
            const int tx_lft = 0;
            const int tx_rgt = ((W1 - cw_p) / 6) * 6;
            const int c_gy[4] = {ty_top, ty_top, ty_bot, ty_bot};
            const int c_gx[4] = {tx_lft, tx_rgt, tx_lft, tx_rgt};
            for (int k = 0; k < 4; ++k) {
                auto& cs = cspecs[static_cast<size_t>(k)];
                cs.gy0 = c_gy[k]; cs.gx0 = c_gx[k]; cs.ph = ch_p; cs.pw = cw_p;
                cs.yc = cs.gy0 + 0.5 * ch_p;
                cs.xc = cs.gx0 + 0.5 * cw_p;
                if (!read_global_patch(0, cs.gy0, cs.gx0, ch_p, cw_p, cs.anc)) continue;
                cs.ch.resize(static_cast<size_t>(ch_p) * static_cast<size_t>(cw_p));
                for (int r = 0; r < ch_p; ++r) {
                    const int r6 = (cs.gy0 - win_origin_y + r + 60000) % 6;
                    for (int c = 0; c < cw_p; ++c) {
                        cs.ch[static_cast<size_t>(r) * cw_p + c] = cfa6x6[r6][(cs.gx0 + c) % 6];
                    }
                }
                const double crn_rb_sig = (cfa_per == 6) ? cert_sigma : 2.25;
                cs.norm1 = coverage(cs.ch, ch_p, cw_p, 1.05);
                cs.ap1 = planes(cs.anc, cs.ch, cs.norm1, ch_p, cw_p, 1.05);
                cs.normc = coverage(cs.ch, ch_p, cw_p, crn_rb_sig);
                cs.apc = planes(cs.anc, cs.ch, cs.normc, ch_p, cw_p, crn_rb_sig);
                for (int c = 0; c < 3; ++c) {
                    gradients(cs.ap1[c], ch_p, cw_p, cs.gxa1[c], cs.gya1[c]);
                    gradients(cs.apc[c], ch_p, cw_p, cs.gxac[c], cs.gyac[c]);
                }
                double gxx_c = 0.0, gxy_c = 0.0, gyy_c = 0.0;
                for (int y = 8; y < ch_p - 8; y += 2) {
                    for (int x = 8; x < cw_p - 8; x += 2) {
                        const size_t idx_c = static_cast<size_t>(y) * cw_p + x;
                        const double gx = cs.gxa1[1][idx_c], gy = cs.gya1[1][idx_c];
                        gxx_c += gx * gx; gxy_c += gx * gy; gyy_c += gy * gy;
                    }
                }
                const double gtr_c = gxx_c + gyy_c, gdisc_c = std::hypot(gxx_c - gyy_c, 2.0 * gxy_c);
                cs.g_well_2d = green_dominant && ((0.5 * (gtr_c - gdisc_c)) >= 0.08 * (0.5 * (gtr_c + gdisc_c)));
                cs.ready = true;
            }
        }
    }

    struct CornerFit {
        bool valid = false;
        double dy = 0.0, dx = 0.0, se = 99.0, yc = 0.0, xc = 0.0, w = 0.0;
    };
    auto solve_corner_patch = [&](const CornerPatchSpec& cs, int fn, double init_dy, double init_dx) -> CornerFit {
        CornerFit out;
        if (!cs.ready) return out;
        P p_cur;
        if (!read_global_patch(fn, cs.gy0, cs.gx0, cs.ph, cs.pw, p_cur)) return out;
        const int ky = static_cast<int>(std::lround(init_dy));
        const int kx = static_cast<int>(std::lround(init_dx));
        const bool g_only_c = cs.g_well_2d;
        const bool same_cfa_bayer = (cfa_per == 2) && ((ky & 1) == 0) && ((kx & 1) == 0);
        const double crn_rb_sig = (cfa_per == 6) ? cert_sigma : (g_only_c ? cert_sigma : 2.25);
        const double use_sig = same_cfa_bayer ? 1.05 : crn_rb_sig;
        const RGB& ap_u = same_cfa_bayer ? cs.ap1 : cs.apc;
        const RGB& gxa_u = same_cfa_bayer ? cs.gxa1 : cs.gxac;
        const RGB& gya_u = same_cfa_bayer ? cs.gya1 : cs.gyac;
        const RGB mp_u = planes(p_cur, cs.ch, same_cfa_bayer ? cs.norm1 : cs.normc, cs.ph, cs.pw, use_sig);
        RGB gxb, gyb;
        for (int c = 0; c < 3; ++c) {
            if (g_only_c && c != 1) continue;
            gradients(mp_u[c], cs.ph, cs.pw, gxb[c], gyb[c]);
        }
        double dx_r = init_dx - kx, dy_r = init_dy - ky;
        double h00 = 0.0, h01 = 0.0, h11 = 0.0, sum_er2 = 0.0;
        int cnt = 0;
        for (int it = 0; it < 10; ++it) {
            h00 = 0.0; h01 = 0.0; h11 = 0.0; sum_er2 = 0.0; cnt = 0;
            double b0 = 0.0, b1 = 0.0;
            for (int y = 8; y < cs.ph - 8; ++y) {
                const double v = y + ky + dy_r;
                if (v < 3.0 || v > cs.ph - 4.0) continue;
                for (int x = 8; x < cs.pw - 8; ++x) {
                    const double u = x + kx + dx_r;
                    if (u < 3.0 || u > cs.pw - 4.0) continue;
                    const size_t i = static_cast<size_t>(y) * cs.pw + x;
                    for (int c = 0; c < 3; ++c) {
                        if (g_only_c && c != 1) continue;
                        const double cw = g_only_c ? 1.0 : cwt[c];
                        const double er = ap_u[c][i] - sample_cubic(mp_u[c], cs.ph, cs.pw, u, v);
                        const double w = cw / std::hypot(hub_k, er);
                        const double gx = 0.5 * (gxa_u[c][i] + sample(gxb[c], cs.ph, cs.pw, u, v));
                        const double gy = 0.5 * (gya_u[c][i] + sample(gyb[c], cs.ph, cs.pw, u, v));
                        h00 += w * gx * gx; h01 += w * gx * gy; h11 += w * gy * gy;
                        b0 += w * er * gx; b1 += w * er * gy;
                        sum_er2 += w * er * er;
                        ++cnt;
                    }
                }
            }
            const double tr = h00 + h11, disc = std::hypot(h00 - h11, 2.0 * h01);
            const double lmax = 0.5 * (tr + disc), lmin = std::max(0.0, 0.5 * (tr - disc));
            if (lmax < 1e-12) break;
            const double ang = 0.5 * std::atan2(2.0 * h01, h00 - h11);
            const double ca = std::cos(ang), sa = std::sin(ang);
            const double g1 = ca * b0 + sa * b1, g2 = -sa * b0 + ca * b1;
            const double s1 = g1 / (lmax + 1e-5 * lmax);
            const bool crn_2d = (lmin >= 0.025 * lmax) || (lmin >= 25.0 * static_cast<double>(std::max(1, cnt)) * g_nf && lmin >= 0.004 * lmax);
            const double s2 = crn_2d ? (g2 / (lmin + 1e-5 * lmax)) : 0.0;
            const double sdx = std::clamp(ca * s1 - sa * s2, -0.35, 0.35);
            const double sdy = std::clamp(sa * s1 + ca * s2, -0.35, 0.35);
            dx_r = std::clamp(dx_r + sdx, -1.75, 1.75);
            dy_r = std::clamp(dy_r + sdy, -1.75, 1.75);
            if (std::hypot(sdx, sdy) < 1e-6) break;
        }
        const double tr = h00 + h11, disc = std::hypot(h00 - h11, 2.0 * h01);
        const double lmax = 0.5 * (tr + disc), lmin = std::max(0.0, 0.5 * (tr - disc));
        const bool crn_ok_2d = (lmin >= 0.025 * lmax) || (lmin >= 25.0 * static_cast<double>(std::max(1, cnt)) * g_nf && lmin >= 0.004 * lmax);
        if (cnt >= 64 && lmax > 1e-10 && crn_ok_2d) {
            const double sig_r2 = sum_er2 / static_cast<double>(std::max(1, cnt - 2));
            const double var_gn = sig_r2 * ((1.0 / lmax) + (1.0 / std::max(1e-20, lmin)));
            out.valid = true;
            out.dy = ky + dy_r;
            out.dx = kx + dx_r;
            out.se = std::sqrt(std::max(0.0, var_gn));
            out.yc = cs.yc;
            out.xc = cs.xc;
            out.w = std::clamp(lmin, 1e-6, 1e6);
        }
        return out;
    };

    const float frame_yc = 0.5f * static_cast<float>(eff_full_H1);
    const float frame_xc = 0.5f * static_cast<float>(W1);
    const double center_patch_yc = win_origin_y + y0 + 0.5 * wh;
    const double center_patch_xc = x0 + 0.5 * ww;

    auto validate_outer_and_apply_flow = [&](int n, FrameShiftCert& fc) -> bool {
        fc.yc = frame_yc;
        fc.xc = frame_xc;
        if (!has_outer_frame) {
            std::fill(flows_fx[static_cast<size_t>(n)].begin(), flows_fx[static_cast<size_t>(n)].end(), 0.5f * fc.dx);
            std::fill(flows_fy[static_cast<size_t>(n)].begin(), flows_fy[static_cast<size_t>(n)].end(), 0.5f * fc.dy);
            return true;
        }
        std::array<CornerFit, 4> cfs{};
        int n_valid_c = 0, n_agree_c = 0;
        double max_cdiff = 0.0, agree_max_cdiff = 0.0, max_cr_upper = 0.0;
        const double r_int_y = std::round(static_cast<double>(fc.dy));
        const double r_int_x = std::round(static_cast<double>(fc.dx));
        std::vector<double> cdiffs;
        for (int k = 0; k < 4; ++k) {
            cfs[static_cast<size_t>(k)] = solve_corner_patch(cspecs[static_cast<size_t>(k)], n, fc.dy, fc.dx);
            if (cfs[static_cast<size_t>(k)].valid) {
                ++n_valid_c;
                const double cd = std::hypot(cfs[static_cast<size_t>(k)].dx - fc.dx, cfs[static_cast<size_t>(k)].dy - fc.dy);
                cdiffs.push_back(cd);
                max_cdiff = std::max(max_cdiff, cd);
                if (cd <= 0.020) {
                    ++n_agree_c;
                    agree_max_cdiff = std::max(agree_max_cdiff, cd);
                    const double cr_sub = std::hypot(cfs[static_cast<size_t>(k)].dy - r_int_y, cfs[static_cast<size_t>(k)].dx - r_int_x);
                    max_cr_upper = std::max(max_cr_upper, cr_sub + 1.2 * cfs[static_cast<size_t>(k)].se);
                }
            }
        }
        double third_cdiff = max_cdiff;
        if (cdiffs.size() == 4u) {
            std::sort(cdiffs.begin(), cdiffs.end());
            third_cdiff = cdiffs[2];
        }
        const int Hh_cur = H1 / 2;
        double s3_corner_span = 0.0;
        if (n_valid_c < 3 && Hh_cur >= 32 && Wh >= 32 &&
            flows_fy[static_cast<size_t>(n)].size() == static_cast<size_t>(Hh_cur) * static_cast<size_t>(Wh)) {
            const int cy0[4] = {4, 4, Hh_cur - 20, Hh_cur - 20};
            const int cx0[4] = {4, Wh - 20, 4, Wh - 20};
            double cmx[4]{}, cmy[4]{};
            for (int c = 0; c < 4; ++c) {
                std::vector<double> vx, vy;
                for (int r = cy0[c]; r < cy0[c] + 16; r += 2) {
                    for (int k = cx0[c]; k < cx0[c] + 16; k += 2) {
                        const size_t hi = static_cast<size_t>(r) * Wh + k;
                        vx.push_back(2.0 * flows_fx[static_cast<size_t>(n)][hi]);
                        vy.push_back(2.0 * flows_fy[static_cast<size_t>(n)][hi]);
                    }
                }
                std::nth_element(vx.begin(), vx.begin() + vx.size() / 2, vx.end());
                std::nth_element(vy.begin(), vy.begin() + vy.size() / 2, vy.end());
                cmx[c] = vx[vx.size() / 2];
                cmy[c] = vy[vy.size() / 2];
            }
            for (int a = 0; a < 4; ++a)
                for (int b = a + 1; b < 4; ++b)
                    s3_corner_span = std::max(s3_corner_span, std::hypot(cmx[a] - cmx[b], cmy[a] - cmy[b]));
        }
        fc.max_corner_diff = static_cast<float>(std::max(third_cdiff, 0.5 * s3_corner_span));
        if (n_valid_c >= 3) {
            fc.r_upper = std::max(fc.r_upper, static_cast<float>(max_cr_upper));
            fc.coloc_certified = fc.coloc_certified && (n_agree_c >= 3) && (agree_max_cdiff <= 0.015) && (max_cr_upper <= 0.015);
        } else {
            fc.coloc_certified = fc.coloc_certified && (s3_corner_span <= 0.025);
        }

        if ((n_agree_c >= 3) || (n_valid_c < 3 && s3_corner_span <= 0.14)) {
            std::fill(flows_fx[static_cast<size_t>(n)].begin(), flows_fx[static_cast<size_t>(n)].end(), 0.5f * fc.dx);
            std::fill(flows_fy[static_cast<size_t>(n)].begin(), flows_fy[static_cast<size_t>(n)].end(), 0.5f * fc.dy);
            return true;
        }
        if (n_valid_c >= 3) {
            double M[3][3]{}, bx_v[3]{}, by_v[3]{};
            auto accum_pt = [&](double py, double px, double vy, double vx, double w) {
                const double u = px - frame_xc, v = py - frame_yc;
                const double basis[3] = {1.0, u, v};
                for (int i = 0; i < 3; ++i) {
                    bx_v[i] += w * basis[i] * vx;
                    by_v[i] += w * basis[i] * vy;
                    for (int j = 0; j < 3; ++j) M[i][j] += w * basis[i] * basis[j];
                }
            };
            accum_pt(center_patch_yc, center_patch_xc, fc.dy, fc.dx, 2.0);
            for (int k = 0; k < 4; ++k) {
                if (cfs[static_cast<size_t>(k)].valid) {
                    accum_pt(cfs[static_cast<size_t>(k)].yc, cfs[static_cast<size_t>(k)].xc,
                             cfs[static_cast<size_t>(k)].dy, cfs[static_cast<size_t>(k)].dx, 1.0);
                }
            }
            double sx_sol[3]{}, sy_sol[3]{};
            double M2[3][3]{};
            std::memcpy(M2, M, sizeof(M));
            if (detail::solve3x3(M, bx_v, sx_sol) && detail::solve3x3(M2, by_v, sy_sol)) {
                auto ev_dx = [&](double py, double px) { return sx_sol[0] + sx_sol[1] * (px - frame_xc) + sx_sol[2] * (py - frame_yc); };
                auto ev_dy = [&](double py, double px) { return sy_sol[0] + sy_sol[1] * (px - frame_xc) + sy_sol[2] * (py - frame_yc); };
                double max_aff_res = std::hypot(fc.dx - ev_dx(center_patch_yc, center_patch_xc),
                                                fc.dy - ev_dy(center_patch_yc, center_patch_xc));
                for (int k = 0; k < 4; ++k) {
                    if (cfs[static_cast<size_t>(k)].valid) {
                        max_aff_res = std::max(max_aff_res, std::hypot(
                            cfs[static_cast<size_t>(k)].dx - ev_dx(cfs[static_cast<size_t>(k)].yc, cfs[static_cast<size_t>(k)].xc),
                            cfs[static_cast<size_t>(k)].dy - ev_dy(cfs[static_cast<size_t>(k)].yc, cfs[static_cast<size_t>(k)].xc)));
                    }
                }
                if (max_aff_res <= 0.045) {
                    fc.dy = static_cast<float>(sy_sol[0]);
                    fc.dx = static_cast<float>(sx_sol[0]);
                    fc.ayx = static_cast<float>(sy_sol[1]);
                    fc.ayy = static_cast<float>(sy_sol[2]);
                    fc.axx = static_cast<float>(sx_sol[1]);
                    fc.axy = static_cast<float>(sx_sol[2]);
                    fc.affine_updated = true;
                    fc.coloc_certified = false;
                    if (flows_fy[static_cast<size_t>(n)].size() == static_cast<size_t>(Hh_cur) * static_cast<size_t>(Wh)) {
                        for (int rh = 0; rh < Hh_cur; ++rh) {
                            const float gy = static_cast<float>(win_origin_y + 2 * rh) + 0.5f;
                            for (int ch_i = 0; ch_i < Wh; ++ch_i) {
                                const float gx = static_cast<float>(2 * ch_i) + 0.5f;
                                const size_t hi = static_cast<size_t>(rh) * Wh + ch_i;
                                flows_fy[static_cast<size_t>(n)][hi] = 0.5f * fc.eval_dy(gy, gx);
                                flows_fx[static_cast<size_t>(n)][hi] = 0.5f * fc.eval_dx(gy, gx);
                            }
                        }
                    }
                    return true;
                }
            }
        }
        fc.int_basin_locked = false;
        fc.subpixel_rigid_updated = false;
        fc.affine_updated = false;
        fc.coloc_certified = false;
        return false;
    };

    size_t updated = 0;
    for (int n = 1; n < N; ++n) {
        if (int_locked[static_cast<size_t>(n)]) {
            FrameShiftCert fc = refine_and_certify_int_basin(
                cur_wins[static_cast<size_t>(n)], lock_ky[static_cast<size_t>(n)], lock_kx[static_cast<size_t>(n)], true);
            const bool flow_upd = validate_outer_and_apply_flow(n, fc);
            if (out_certs) (*out_certs)[static_cast<size_t>(n)] = fc;
            if (flow_upd) ++updated;
            continue;
        }
        if (!allow_subpixel_rigid || !well_posed_2d) continue;
        const P& cur_win = cur_wins[static_cast<size_t>(n)];

        const RGB mp1 = planes(cur_win, ch, norm1, wh, ww, 1.05);
        const RGB mp2 = planes(cur_win, ch, norm2, wh, ww, 1.85);

        // Median Stage 3 shift in native pixels
        std::vector<double> s3x, s3y;
        for (int y = 8; y < wh - 8; y += 6) {
            for (int x = 8; x < ww - 8; x += 6) {
                const size_t hi = static_cast<size_t>((y0 + y) / 2) * Wh + ((x0 + x) / 2);
                s3y.push_back(2.0 * flows_fy[static_cast<size_t>(n)][hi]);
                s3x.push_back(2.0 * flows_fx[static_cast<size_t>(n)][hi]);
            }
        }
        auto med_fn = [](std::vector<double>& v) {
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        const double med_dx = med_fn(s3x), med_dy = med_fn(s3y);

        auto eval_cost_rect = [&](const RGB& a, const RGB& m, double dx, double dy, int ry0, int ry1, int rx0, int rx1, int st) {
            double cost = 0.0, wsum = 0.0;
            for (int y = ry0; y < ry1; y += st) {
                for (int x = rx0; x < rx1; x += st) {
                    const double u = x + dx, v = y + dy;
                    if (u < 2.0 || u > ww - 3.0 || v < 2.0 || v > wh - 3.0) return 1e30;
                    const size_t i = static_cast<size_t>(y) * ww + x;
                    const double pw = pix_gw[i];
                    for (int c = 0; c < 3; ++c) {
                        const double r = (a[c][i] - sample(m[c], wh, ww, u, v)) / hub_k;
                        cost += pw * cwt[c] * (std::hypot(1.0, r) - 1.0);
                    }
                    wsum += pw;
                }
            }
            return wsum > 1e-9 ? (cost / wsum) : 1e30;
        };

        // Evaluate Stage 3 per-pixel flow cost across 4 quadrants (structure-weighted)
        double e_s3_q[4] = {0, 0, 0, 0}, w_q[4] = {0, 0, 0, 0};
        const int my = wh / 2, mx = ww / 2;
        const int qy0[4] = {8, 8, my, my}, qy1[4] = {my, my, wh - 8, wh - 8};
        const int qx0[4] = {8, mx, 8, mx}, qx1[4] = {mx, ww - 8, mx, ww - 8};
        double e_s3_num = 0.0, e_s3_den = 0.0;
        for (int q = 0; q < 4; ++q) {
            double cq = 0.0, wq = 0.0;
            for (int y = qy0[q]; y < qy1[q]; y += 2) {
                for (int x = qx0[q]; x < qx1[q]; x += 2) {
                    const size_t hi = static_cast<size_t>((y0 + y) / 2) * Wh + ((x0 + x) / 2);
                    const double u = x + 2.0 * flows_fx[static_cast<size_t>(n)][hi];
                    const double v = y + 2.0 * flows_fy[static_cast<size_t>(n)][hi];
                    const size_t i = static_cast<size_t>(y) * ww + x;
                    const double pw = pix_gw[i];
                    if (u < 2.0 || u > ww - 3.0 || v < 2.0 || v > wh - 3.0) { cq += 10.0 * pw; wq += pw; continue; }
                    for (int c = 0; c < 3; ++c) {
                        const double r = (ap1[c][i] - sample(mp1[c], wh, ww, u, v)) / hub_k;
                        cq += pw * cwt[c] * (std::hypot(1.0, r) - 1.0);
                    }
                    wq += pw;
                }
            }
            w_q[q] = wq;
            e_s3_q[q] = wq > 1e-9 ? (cq / wq) : 1e30;
            e_s3_num += cq;
            e_s3_den += wq;
        }
        const double e_s3_tot = e_s3_den > 1e-9 ? (e_s3_num / e_s3_den) : 1e30;

        // Multi-scale 3-channel colour_flow + basin search for subpixel rigid confirmation
        std::vector<std::pair<double, Shift>> cands;
        cands.push_back({eval_cost_rect(ap1, mp1, med_dx, med_dy, 8, wh - 8, 8, ww - 8, 4), {med_dx, med_dy}});
        for (int ky = -2; ky <= 2; ++ky) {
            for (int kx = -2; kx <= 2; ++kx) {
                const double c = eval_cost_rect(ap1, mp1, static_cast<double>(kx), static_cast<double>(ky), 8, wh - 8, 8, ww - 8, 4);
                cands.push_back({c, {static_cast<double>(kx), static_cast<double>(ky)}});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        auto polish_on_rect = [&](Shift d, int ry0, int ry1, int rx0, int rx1) {
            for (int pass = 0; pass < 2; ++pass) {
                const RGB& a = (pass == 0) ? ap2 : ap1;
                const RGB& m = (pass == 0) ? mp2 : mp1;
                const RGB& gax = (pass == 0) ? gxa2 : agx;
                const RGB& gay = (pass == 0) ? gya2 : agy;
                RGB gx, gy;
                for (int c = 0; c < 3; ++c) gradients(m[c], wh, ww, gx[c], gy[c]);
                for (int it = 0; it < 8; ++it) {
                    double xx = 0, xy = 0, yy = 0, ex = 0, ey = 0;
                    for (int y = ry0; y < ry1; y += 2) {
                        for (int x = rx0; x < rx1; x += 2) {
                            const double u = x + d[0], v = y + d[1];
                            if (u < 3.0 || u > ww - 4.0 || v < 3.0 || v > wh - 4.0) continue;
                            const size_t i = static_cast<size_t>(y) * ww + x;
                            for (int c = 0; c < 3; ++c) {
                                if (pass == 0 && green_dominant && c != 1) continue;
                                const double er = a[c][i] - sample_cubic(m[c], wh, ww, u, v);
                                const double dx_g = (pass == 0 && (!green_dominant || c == 1))
                                    ? 0.5 * (gax[c][i] + sample(gx[c], wh, ww, u, v))
                                    : sample(gx[c], wh, ww, u, v);
                                const double dy_g = (pass == 0 && (!green_dominant || c == 1))
                                    ? 0.5 * (gay[c][i] + sample(gy[c], wh, ww, u, v))
                                    : sample(gy[c], wh, ww, u, v);
                                const double w = cwt[c] / std::hypot(hub_k, er);
                                xx += w * dx_g * dx_g;
                                xy += w * dx_g * dy_g;
                                yy += w * dy_g * dy_g;
                                ex += w * er * dx_g;
                                ey += w * er * dy_g;
                            }
                        }
                    }
                    const double tr = xx + yy, reg = 1e-6 * tr + 1e-20;
                    const double det = (xx + reg) * (yy + reg) - xy * xy;
                    if (!(det > 1e-24)) break;
                    const double sdx = std::clamp(((yy + reg) * ex - xy * ey) / det, -0.55, 0.55);
                    const double sdy = std::clamp(((xx + reg) * ey - xy * ex) / det, -0.55, 0.55);
                    d[0] = std::clamp(d[0] + sdx, -5.0, 5.0);
                    d[1] = std::clamp(d[1] + sdy, -5.0, 5.0);
                    if (sdx * sdx + sdy * sdy <= 1e-8) break;
                }
            }
            return d;
        };

        Shift best_d = polish_on_rect(cands[0].second, 8, wh - 8, 8, ww - 8);
        double best_e = eval_cost_rect(ap1, mp1, best_d[0], best_d[1], 8, wh - 8, 8, ww - 8, 2);
        if (cands.size() > 1) {
            Shift d2 = polish_on_rect(cands[1].second, 8, wh - 8, 8, ww - 8);
            const double e2 = eval_cost_rect(ap1, mp1, d2[0], d2[1], 8, wh - 8, 8, ww - 8, 2);
            if (e2 < best_e) { best_e = e2; best_d = d2; }
        }

        // Measure 90th-percentile deviation of Stage 3's dense patch flow from best_d:
        std::vector<double> devs;
        devs.reserve(256);
        for (int y = 6; y < wh - 6; y += 6) {
            for (int x = 6; x < ww - 6; x += 6) {
                const size_t hi = static_cast<size_t>((y0 + y) / 2) * Wh + ((x0 + x) / 2);
                devs.push_back(std::hypot(2.0 * flows_fx[static_cast<size_t>(n)][hi] - best_d[0],
                                          2.0 * flows_fy[static_cast<size_t>(n)][hi] - best_d[1]));
            }
        }
        double p90_dev = 0.0, max_dev = 0.0;
        if (!devs.empty()) {
            const size_t qi = (devs.size() * 90) / 100;
            std::nth_element(devs.begin(), devs.begin() + static_cast<std::ptrdiff_t>(qi), devs.end());
            p90_dev = devs[qi];
            max_dev = *std::max_element(devs.begin(), devs.end());
        }
        double outer_max_dev = max_dev;
        const int Hh_cur_chk = H1 / 2;
        if (has_outer_frame && flows_fy[static_cast<size_t>(n)].size() == static_cast<size_t>(Hh_cur_chk) * static_cast<size_t>(Wh)) {
            for (int rh = 2; rh < Hh_cur_chk - 2; rh += 3) {
                for (int ch_i = 2; ch_i < Wh - 2; ch_i += 3) {
                    const size_t hi = static_cast<size_t>(rh) * static_cast<size_t>(Wh) + static_cast<size_t>(ch_i);
                    outer_max_dev = std::max(outer_max_dev, std::hypot(
                        2.0 * flows_fx[static_cast<size_t>(n)][hi] - best_d[0],
                        2.0 * flows_fy[static_cast<size_t>(n)][hi] - best_d[1]));
                }
            }
        }
        const bool center_improved = !(p90_dev <= 0.025 && max_dev <= 0.14) && (best_e <= 0.99 * e_s3_tot);
        const bool outer_needs_check = has_outer_frame &&
            (outer_max_dev > 0.14 || H1 < eff_full_H1) &&
            (p90_dev <= 0.08 && best_e <= 1.005 * e_s3_tot);
        if (!center_improved && !outer_needs_check) continue;

        // Verify spatial holdout across all 4 quadrants (strictly vetoes real localized foreground or non-rigid motion!)
        const double mean_wq = 0.25 * e_s3_den;
        int active_q = 0, q_agree = 0, q_better = 0;
        for (int q = 0; q < 4; ++q) {
            const double eq = eval_cost_rect(ap1, mp1, best_d[0], best_d[1], qy0[q], qy1[q], qx0[q], qx1[q], 2);
            if (eq <= 1.02 * e_s3_q[q] + 0.01) ++q_better;
            if (w_q[q] >= 0.30 * mean_wq) {
                ++active_q;
                const Shift dq = polish_on_rect(best_d, qy0[q], qy1[q], qx0[q], qx1[q]);
                if (std::hypot(dq[0] - best_d[0], dq[1] - best_d[1]) <= 0.16) ++q_agree;
            }
        }
        if (q_better < 4 || (active_q >= 2 && q_agree < active_q - 1)) continue;

        FrameShiftCert fc = refine_and_certify_int_basin(
            cur_win, static_cast<int>(std::lround(best_d[1])), static_cast<int>(std::lround(best_d[0])), false);
        const float r_sub_best = static_cast<float>(std::hypot(best_d[1] - std::round(best_d[1]), best_d[0] - std::round(best_d[0])));
        fc.int_basin_locked = false;
        fc.subpixel_rigid_updated = true;
        fc.dy = static_cast<float>(best_d[1]);
        fc.dx = static_cast<float>(best_d[0]);
        fc.r_sub = std::max(fc.r_sub, r_sub_best);
        fc.r_upper = fc.r_sub + 1.2f * fc.se_rad;
        fc.coloc_certified = (fc.se_rad < 10.0f) && (fc.r_upper <= 0.015f);
        const bool flow_upd = validate_outer_and_apply_flow(n, fc);
        if (out_certs) (*out_certs)[static_cast<size_t>(n)] = fc;
        if (flow_upd) ++updated;
    }
    return updated;
}

// Direct co-located 1x multi-exposure fusion for normal 1x imaging when certified integer PixelShift companions exist.
// Zero-op (<0.01 ms) on fractional handheld bursts; achieves physical co-located sample mean on verified PixelShift bursts.
inline size_t apply_colocated_1x_imaging(
    float* rgb1, int H1, int W1,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& frames_lin,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    double sig0_sq, double gain, float sat_lim,
    const std::vector<FrameShiftCert>* shift_certs = nullptr,
    const float* frame_sat_lims = nullptr,
    int origin_y = 0, int origin_x = 0,
    int core_y0 = 0, int core_x0 = 0, int core_y1 = -1, int core_x1 = -1,
    int n_threads = 1
) {
    const int N = static_cast<int>(frames_lin.size());
    const int Hh = H1 / 2, Wh = W1 / 2;
    if (!rgb1 || N < 2 || H1 < 16 || W1 < 16 || static_cast<int>(flows_fy.size()) != N) return 0;
    const int cy0 = std::max(0, core_y0), cx0 = std::max(0, core_x0);
    const int cy1 = (core_y1 < 0) ? H1 : std::min(H1, core_y1);
    const int cx1 = (core_x1 < 0) ? W1 : std::min(W1, core_x1);
    if (cy0 >= cy1 || cx0 >= cx1) return 0;

    // Fast summary guard: activate ONLY when >= 1 companion has a certified non-zero integer PixelShift.
    bool has_nonzero_int_shift = false;
    for (int n = 1; n < N; ++n) {
        const size_t mid = static_cast<size_t>(Hh / 2) * Wh + (Wh / 2);
        const double dy = 2.0 * flows_fy[static_cast<size_t>(n)][mid];
        const double dx = 2.0 * flows_fx[static_cast<size_t>(n)][mid];
        const int ky = static_cast<int>(std::lround(dy));
        const int kx = static_cast<int>(std::lround(dx));
        const bool cert_ok = shift_certs
            ? (n < static_cast<int>(shift_certs->size()) && (*shift_certs)[static_cast<size_t>(n)].coloc_certified)
            : (std::hypot(dy - ky, dx - kx) <= 1e-3);
        if ((ky != 0 || kx != 0) && std::abs(ky) <= 4 && std::abs(kx) <= 4 && cert_ok) {
            has_nonzero_int_shift = true;
            break;
        }
    }
    if (!has_nonzero_int_shift) return 0;

    const float sat0 = frame_sat_lims ? frame_sat_lims[0] : sat_lim;
    const int n_rows = cy1 - cy0;
    const int eff_nt = std::max(1, std::min(n_threads, n_rows / 16));
    std::vector<size_t> t_counts(static_cast<size_t>(eff_nt), 0u);
    auto run_rows = [&](int tid, int r0, int r1) {
        size_t loc_cnt = 0;
        for (int y = r0; y < r1; ++y) {
            const float yh = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
            for (int x = cx0; x < cx1; ++x) {
                const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                double sum[3] = {0, 0, 0}, wsum[3] = {0, 0, 0};

                const int c0 = cfa6x6[(origin_y + y) % 6][(origin_x + x) % 6];
                const float v0 = frames_lin[0][static_cast<size_t>(y) * W1 + x];
                if (std::isfinite(v0) && v0 < sat0) {
                    const double iv0 = 1.0 / std::max(1e-10, sig0_sq + gain * std::max(0.0, static_cast<double>(v0)));
                    sum[c0] += iv0 * v0;
                    wsum[c0] += iv0;
                }

                bool all_consistent = true;
                for (int n = 1; n < N; ++n) {
                    const bool cert_ok = shift_certs
                        ? (n < static_cast<int>(shift_certs->size()) && (*shift_certs)[static_cast<size_t>(n)].coloc_certified)
                        : true;
                    if (!cert_ok) continue;
                    const float mw = detail::bilerp_clamp(mw_half[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                    if (mw < 0.75f) { all_consistent = false; continue; }
                    const float dy = 2.0f * detail::bilerp_clamp(flows_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                    const float dx = 2.0f * detail::bilerp_clamp(flows_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                    const float sy = static_cast<float>(y) + dy;
                    const float sx = static_cast<float>(x) + dx;
                    const int iy = static_cast<int>(std::lround(sy));
                    const int ix = static_cast<int>(std::lround(sx));
                    if (iy < 0 || iy >= H1 || ix < 0 || ix >= W1) continue;
                    const float r_sub = std::hypot(sy - static_cast<float>(iy), sx - static_cast<float>(ix));
                    if (r_sub > (shift_certs ? 0.015f : 1e-3f)) continue;
                    const float sat_n = frame_sat_lims ? frame_sat_lims[static_cast<size_t>(n)] : sat_lim;
                    const float vn = frames_lin[static_cast<size_t>(n)][static_cast<size_t>(iy) * W1 + ix];
                    if (!std::isfinite(vn) || vn >= sat_n) continue;
                    const int cn = cfa6x6[(origin_y + iy) % 6][(origin_x + ix) % 6];
                    const float ref_c = rgb1[(static_cast<size_t>(y) * W1 + x) * 3 + cn];
                    const double sd = std::sqrt(std::max(1e-10, sig0_sq + gain * std::max(0.0, static_cast<double>(vn))));
                    if (mw < 0.94f && std::abs(vn - ref_c) > std::max(0.24f, static_cast<float>(10.0 * sd))) {
                        all_consistent = false;
                        continue;
                    }
                    const double iv = static_cast<double>(mw) / (sd * sd);
                    sum[cn] += iv * vn;
                    wsum[cn] += iv;
                }
                if (!all_consistent || !(wsum[0] > 0.0 && wsum[1] > 0.0 && wsum[2] > 0.0)) continue;
                for (int c = 0; c < 3; ++c) {
                    rgb1[(static_cast<size_t>(y) * W1 + x) * 3 + c] = static_cast<float>(sum[c] / wsum[c]);
                }
                ++loc_cnt;
            }
        }
        t_counts[static_cast<size_t>(tid)] = loc_cnt;
    };
    if (eff_nt <= 1) {
        run_rows(0, cy0, cy1);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(eff_nt - 1));
        for (int t = 1; t < eff_nt; ++t) {
            const int r0 = cy0 + (n_rows * t) / eff_nt;
            const int r1 = cy0 + (n_rows * (t + 1)) / eff_nt;
            pool.emplace_back(run_rows, t, r0, r1);
        }
        run_rows(0, cy0, cy0 + n_rows / eff_nt);
        for (auto& th : pool) th.join();
    }
    size_t coloc_pixels = 0;
    for (size_t v : t_counts) coloc_pixels += v;
    return coloc_pixels;
}

// Post-PSF missing-channel co-polar coloured-stroke completion for multi-frame 1x imaging (N >= 2):
// Strictly touches ONLY missing R/B channels (c != 1 && c != ch[i]) where colour_only[i] > 0.01,
// leaving all measured sites (c == ch[i]) and M5-B PSF outputs 100% bit-identical to R19!
inline void complete_missing_colour_strokes_1x(
    float* dst, int H, int W, const uint8_t (&cf)[6][6],
    const std::vector<std::vector<float>>& raw,
    int origin_y = 0, int origin_x = 0,
    double sig0_sq = 0.0, double gain = 0.0,
    int core_y0 = 0, int core_x0 = 0, int core_y1 = -1, int core_x1 = -1,
    int n_threads = 1,
    const uint8_t* completion_mask = nullptr,
    size_t out_idx3_offset = 0,
    std::vector<std::pair<size_t, float>>* out_sparse = nullptr,
    const std::vector<std::vector<float>>* band_fy = nullptr,
    const std::vector<std::vector<float>>* band_fx = nullptr,
    const std::vector<std::vector<float>>* band_mw = nullptr,
    const std::vector<uint8_t>* duplicate = nullptr
) {
    using namespace nj_col;
    if (!dst || H < 16 || W < 16 || raw.size() < 2) return;
    std::vector<int> uniq;
    uniq.reserve(raw.size());
    for (size_t f = 0; f < raw.size(); ++f) {
        if (f > 0 && duplicate && f < duplicate->size() && (*duplicate)[f]) continue;
        if (raw[f].size() != static_cast<size_t>(H) * static_cast<size_t>(W)) return;
        uniq.push_back(static_cast<int>(f));
    }
    if (uniq.size() < 2) return;
    const int cy0 = std::max(0, core_y0);
    const int cx0 = std::max(0, core_x0);
    const int cy1 = (core_y1 < 0) ? H : std::min(H, core_y1);
    const int cx1 = (core_x1 < 0) ? W : std::min(W, core_x1);
    if (cy0 >= cy1 || cx0 >= cx1) return;

    const int nf = std::min<int>(9, static_cast<int>(uniq.size()));
    std::vector<int> f_idx(static_cast<size_t>(nf));
    for (int f = 0; f < nf; ++f) {
        const int sel = (nf == 1) ? 0 : static_cast<int>(std::lround(double(f) * (uniq.size() - 1) / (nf - 1)));
        f_idx[static_cast<size_t>(f)] = uniq[static_cast<size_t>(sel)];
    }
    const double cfa_sc = cfa_sigma_scale(&cf[0][0]);
    const int per = cfa_period(&cf[0][0]);
    const int block = 256, halo = 22;
    std::vector<std::pair<int, int>> ys, xs;
    for (int y0 = 0; y0 < H;) {
        const int y1 = std::min(H, y0 + block - ((origin_y + y0) % block));
        if (y1 > cy0 && y0 < cy1) ys.emplace_back(y0, y1);
        y0 = y1;
    }
    for (int x0 = 0; x0 < W;) {
        const int x1 = std::min(W, x0 + block - ((origin_x + x0) % block));
        if (x1 > cx0 && x0 < cx1) xs.emplace_back(x0, x1);
        x0 = x1;
    }
    if (ys.empty() || xs.empty()) return;

    const int snap_y0 = std::max(0, ys.front().first - halo);
    const int snap_y1 = std::min(H, ys.back().second + halo);
    const int snap_x0 = std::max(0, xs.front().first - halo);
    const int snap_x1 = std::min(W, xs.back().second + halo);
    const int snap_h = snap_y1 - snap_y0;
    const int snap_w = snap_x1 - snap_x0;
    std::vector<float> snap;
    if (!out_sparse) {
        snap.resize(static_cast<size_t>(snap_h) * static_cast<size_t>(snap_w) * 3u);
        for (int r = 0; r < snap_h; ++r) {
            std::copy_n(
                dst + (static_cast<size_t>(snap_y0 + r) * static_cast<size_t>(W) + static_cast<size_t>(snap_x0)) * 3u,
                static_cast<size_t>(snap_w) * 3u,
                snap.data() + static_cast<size_t>(r) * static_cast<size_t>(snap_w) * 3u);
        }
    }

    struct TileSpec { int y0, y1, x0, x1; };
    std::vector<TileSpec> tiles;
    tiles.reserve(ys.size() * xs.size());
    for (const auto& yp : ys)
        for (const auto& xp : xs)
            tiles.push_back({yp.first, yp.second, xp.first, xp.second});

    std::vector<std::vector<std::pair<size_t, float>>> tile_sparse(out_sparse ? tiles.size() : 0u);
    std::atomic<size_t> next_tile{0};
    auto worker = [&]() {
        WorkerWorkspace ws;
        std::vector<Frame> frames(static_cast<size_t>(nf));
        while (true) {
            const size_t ti = next_tile.fetch_add(1, std::memory_order_relaxed);
            if (ti >= tiles.size()) break;
            const auto& tl = tiles[ti];
            const int y0 = tl.y0, y1 = tl.y1, x0 = tl.x0, x1 = tl.x1;
            const int top = std::max(0, y0 - halo), bot = std::min(H, y1 + halo);
            const int left = std::max(0, x0 - halo), right = std::min(W, x1 + halo);
            const int h = bot - top, w = right - left;
            const size_t n = static_cast<size_t>(h) * static_cast<size_t>(w);
            if (h < 12 || w < 12) continue;

            const int phy = ((top + origin_y) % 6 + 6) % 6;
            const int phx = ((left + origin_x) % 6 + 6) % 6;
            frames.resize(static_cast<size_t>(nf));
            frames[0].raw.resize(n);
            RGB ref{P(n), P(n), P(n)};
            std::vector<uint8_t> ch(n);
            double mag = 0.0;
            for (int y = 0; y < h; ++y) {
                const size_t p_row = static_cast<size_t>(y + top) * static_cast<size_t>(W) + static_cast<size_t>(left);
                const float* src_rgb = out_sparse
                    ? (dst + p_row * 3u)
                    : (snap.data() + (static_cast<size_t>(y + top - snap_y0) * static_cast<size_t>(snap_w) +
                                      static_cast<size_t>(left - snap_x0)) * 3u);
                for (int x = 0; x < w; ++x) {
                    const size_t p = p_row + static_cast<size_t>(x);
                    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    ch[i] = cf[(y + phy) % 6][(x + phx) % 6];
                    const float r0v = raw[0][p];
                    frames[0].raw[i] = r0v;
                    mag += std::abs(r0v);
                    const size_t sj = static_cast<size_t>(x) * 3u;
                    ref[0][i] = src_rgb[sj + 0u];
                    ref[1][i] = src_rgb[sj + 1u];
                    ref[2][i] = src_rgb[sj + 2u];
                }
            }
            const double mean = std::max(1e-8, mag / static_cast<double>(n));
            const double n_sd = std::sqrt(std::max(1e-12, sig0_sq + gain * mean));
            if (quiet_opponents(raw[0], W, h, w, top, left, &cf[0][0], origin_y, origin_x, mean)) continue;

            const double s_den = 2.3 * cfa_sc, s_sig = 4.5 * cfa_sc, s_ax = 1.0 * cfa_sc;
            const auto density = coverage_cached(ch, phy, phx, h, w, s_den, ws);
            const auto mu = planes(frames[0].raw, ch, *density, h, w, s_den, ws);
            P resid(n);
            for (size_t i = 0; i < n; ++i) resid[i] = frames[0].raw[i] - mu[ch[i]][i];
            auto sig = planes(resid, ch, *coverage_cached(ch, phy, phx, h, w, s_sig, ws), h, w, s_sig, ws, true);
            for (size_t i = 0; i < n; ++i)
                for (int c = 0; c < 3; ++c) sig[c][i] = std::sqrt(std::max(1e-18f, sig[c][i]));

            const int wy0 = std::max(y0, cy0), wy1 = std::min(y1, cy1);
            const int wx0 = std::max(x0, cx0), wx1 = std::min(x1, cx1);
            bool any_cand = false;
            for (int Y = wy0; Y < wy1 && !any_cand; ++Y) {
                const int y = Y - top;
                if (y < 3 || y >= h - 3) continue;
                for (int X = wx0; X < wx1; ++X) {
                    const int x = X - left;
                    if (x < 3 || x >= w - 3) continue;
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const double cm = std::max(sig[0][i], sig[2][i]), rel = sig[1][i] / (cm + 1e-12);
                    const double snr_gate = ramp((cm - 3.0 * n_sd) / (2.5 * n_sd + 1e-6));
                    if (static_cast<float>(snr_gate * ramp((0.48 - rel) / 0.10)) > 0.01f) {
                        any_cand = true;
                        break;
                    }
                }
            }
            if (!any_cand) continue;

            P r(n), b(n), rr(n), bb(n), rb(n), co(n, 0.0f);
            for (size_t i = 0; i < n; ++i) { r[i] = mu[0][i] - mu[1][i]; b[i] = mu[2][i] - mu[1][i]; }
            const auto mr = smooth(r, h, w, 6.0, ws), mb = smooth(b, h, w, 6.0, ws);
            for (size_t i = 0; i < n; ++i) {
                r[i] -= mr[i]; b[i] -= mb[i];
                rr[i] = r[i] * r[i]; bb[i] = b[i] * b[i]; rb[i] = r[i] * b[i];
            }
            rr = smooth(rr, h, w, 3.0, ws); bb = smooth(bb, h, w, 3.0, ws); rb = smooth(rb, h, w, 3.0, ws);
            bool any_co = false;
            for (size_t i = 0; i < n; ++i) {
                const double cm = std::max(sig[0][i], sig[2][i]), rel = sig[1][i] / (cm + 1e-12);
                const double corr = rb[i] / std::sqrt(1e-20 + static_cast<double>(rr[i]) * bb[i]);
                const double snr_gate = ramp((cm - 3.0 * n_sd) / (2.5 * n_sd + 1e-6));
                co[i] = static_cast<float>(snr_gate * ramp((0.48 - rel) / 0.10) * ramp((corr - 0.15) / 0.45));
            }
            for (int Y = wy0; Y < wy1 && !any_co; ++Y) {
                const int y = Y - top;
                if (y < 3 || y >= h - 3) continue;
                for (int X = wx0; X < wx1; ++X) {
                    const int x = X - left;
                    if (x >= 3 && x < w - 3 && co[static_cast<size_t>(y) * w + x] > 0.01f) {
                        any_co = true;
                        break;
                    }
                }
            }
            if (any_co) {
                frames.resize(1);
                const int core_yr0 = std::max(0, wy0 - top), core_yr1 = std::min(h, wy1 - top);
                const int core_xr0 = std::max(0, wx0 - left), core_xr1 = std::min(w, wx1 - left);
                for (int f = 1; f < nf; ++f) {
                    const size_t fi = static_cast<size_t>(f_idx[static_cast<size_t>(f)]);
                    const P* p_fy = (band_fy && fi < band_fy->size()) ? &(*band_fy)[fi] : nullptr;
                    const P* p_fx = (band_fx && fi < band_fx->size()) ? &(*band_fx)[fi] : nullptr;
                    const P* p_mw = (band_mw && fi < band_mw->size()) ? &(*band_mw)[fi] : nullptr;
                    Frame cf_m;
                    if (extract_warped_tile_frame(cf_m, frames[0].raw, raw[fi], H, W, p_fy, p_fx, p_mw,
                                                  top, left, h, w, core_yr0, core_xr0, core_yr1, core_xr1, per)) {
                        frames.push_back(std::move(cf_m));
                    }
                }
                filter_registered_frames(frames, ch, phy, phx, h, w, mean, sig0_sq + gain * mean, ws, cfa_sc);
                if (frames.size() < 2) continue;
                const auto cshift = colour_flow(frames, ch, phy, phx, h, w, mean, ws, cfa_sc);
                const Axes ax_raw = axes(planes(frames[0].raw, ch, *coverage_cached(ch, phy, phx, h, w, s_ax, ws), h, w, s_ax, ws), h, w, mean, ws);
                for (int Y = wy0; Y < wy1; ++Y) {
                    for (int X = wx0; X < wx1; ++X) {
                        const int y = Y - top, x = X - left, i = y * w + x;
                        if (y < 3 || x < 3 || y >= h - 3 || x >= w - 3 || co[i] <= 0.01f) continue;
                        double max_mw = 0.0;
                        for (size_t f = 1; f < frames.size(); ++f) {
                            const double mwf = frames[f].mw.empty() ? 1.0 : bil(frames[f].mw, h, w, x + cshift[f][0], y + cshift[f][1]);
                            max_mw = std::max(max_mw, mwf);
                        }
                        if (max_mw < 0.50) continue;
                        double out_co[3] = {ref[0][i], ref[1][i], ref[2][i]};
                        line_at(frames, cshift, ch, ax_raw, ref, h, w, x, y, out_co);
                        const size_t pix_local = static_cast<size_t>(Y) * W + X;
                        const size_t jp = pix_local * 3u;
                        for (int c : {0, 2}) {
                            if (c != static_cast<int>(ch[i])) {
                                if (completion_mask && (completion_mask[pix_local] & (1u << c))) continue;
                                const float nv = static_cast<float>(ref[c][i] + co[i] * (out_co[c] - ref[c][i]));
                                if (out_sparse) {
                                    if (std::abs(nv - ref[c][i]) > 1e-7f) {
                                        tile_sparse[ti].emplace_back(out_idx3_offset + jp + static_cast<size_t>(c), nv);
                                    }
                                } else {
                                    dst[jp + static_cast<size_t>(c)] = nv;
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    const int eff_nt = std::min<int>(std::max(1, n_threads), static_cast<int>(tiles.size()));
    if (eff_nt <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(eff_nt - 1));
        for (int t = 1; t < eff_nt; ++t) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }
    if (out_sparse) {
        for (const auto& ts : tile_sparse) {
            if (!ts.empty()) out_sparse->insert(out_sparse->end(), ts.begin(), ts.end());
        }
    }
}

struct ReconstructedBand1x {
    int core_h = 0, W = 0;
    std::vector<float> target_rgb;     // [core_h * W * 3]
    std::vector<float> sigma_rgb;      // [core_h * W * 3]
    std::vector<uint8_t> valid_rgb;    // [core_h * W * 3]
    std::vector<uint8_t> source_rgb;   // [core_h * W * 3]: 3=direct_colocated, 2=subpixel_local_fit, 1=teacher_prior, 0=invalid_or_censored
    std::vector<float> neff_rgb;       // [core_h * W * 3] Kish effective independent companion exposures (<= M_companions)
    std::vector<float> tap_neff_rgb;   // [core_h * W * 3] spatial-temporal kernel tap effective count
    std::vector<float> mindist_rgb;    // [core_h * W * 3]
    std::vector<float> cfa_cov_1x;     // [core_h * W] missing-channel CFA coverage in [0, 1]
    std::vector<uint8_t> anchor_uncens_1x; // [core_h * W] 1 iff anchor input is defect-free and uncensored in [0, sat0)
    std::vector<float> target_cfa;     // [core_h * W] for 1x-cfa pure denoise mode
    std::vector<float> sigma_cfa;      // [core_h * W]
    std::vector<uint8_t> valid_cfa;    // [core_h * W]
    std::vector<float> neff_cfa;       // [core_h * W]
    std::vector<float> n_eff_min_fold_rgb;      // [core_h * W * 3]
    std::vector<uint8_t> double_fold_support;   // [core_h * W * 3]
    std::vector<float> fold_diff_rgb;           // [core_h * W * 3]
    std::vector<float> local_motion_weight_rgb; // [core_h * W * 3]
};

// Reconstruct native 1x targets for rows [core_y0, core_y1) within a band buffer of height `band_H`
// (where row 0 of `band_frames[k]` corresponds to global sensor row `band_origin_y`).
// Uses ONLY frames in `use_indices` (strictly excluding anchor frame 0 when `use_indices` is non-empty!).
inline void despike_companion_frames_temporally(
    std::vector<std::vector<float>>& frames,
    const std::vector<std::vector<float>>& band_fy,
    const std::vector<std::vector<float>>& band_fx,
    const std::vector<std::vector<float>>& band_mw,
    const std::vector<int>& comp_indices,
    const std::vector<uint8_t>& is_static_zero,
    const uint8_t (&cfa6x6)[6][6],
    int H, int W, int origin_y,
    const float wb_rgb[3],
    double comp_sig0_sq, double comp_gain,
    const float* censor_limits = nullptr,
    int n_threads = 1
) {
    if (H < 8 || W < 8 || comp_indices.empty()) return;
    std::vector<int> c_list;
    c_list.reserve(comp_indices.size());
    for (int idx : comp_indices) {
        if (idx > 0 && idx < static_cast<int>(frames.size()) &&
            frames[static_cast<size_t>(idx)].size() == static_cast<size_t>(H) * static_cast<size_t>(W)) {
            c_list.push_back(idx);
        }
    }
    if (c_list.empty()) return;
    if (c_list.size() == 1) {
        const int idx = c_list[0];
        const float sat_c = 0.985f * std::max(1.0f, censor_limits ? censor_limits[idx] : 1.0f);
        detail::despike_single_companion_plane(
            frames[static_cast<size_t>(idx)].data(), H, W, cfa6x6, n_threads, wb_rgb, sat_c, origin_y, 0);
        return;
    }

    int cfa_per = 2;
    for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) if (cfa6x6[r][c] != cfa6x6[r & 1][c & 1]) cfa_per = 6;
    const int Hh = H / 2, Wh = W / 2;
    const float wb_def[3] = {1.0f, 1.0f, 1.0f};
    const float* wb_use = wb_rgb ? wb_rgb : wb_def;
    const double s0 = std::max(1e-10, comp_sig0_sq);
    const double gn = std::max(0.0, comp_gain);

    std::vector<std::vector<float>> orig(frames.size());
    for (int idx : c_list) orig[static_cast<size_t>(idx)] = frames[static_cast<size_t>(idx)];

    auto local_med_same = [&](const float* pl, int y, int x, int ch_req) noexcept -> float {
        float nb[8];
        int cnt = 0;
        if (cfa_per == 2) {
            for (int jr = -1; jr <= 1; ++jr) {
                const int yy = y + 2 * jr;
                if (yy < 0 || yy >= H) continue;
                for (int jc = -1; jc <= 1; ++jc) {
                    if (jr == 0 && jc == 0) continue;
                    const int xx = x + 2 * jc;
                    if (xx < 0 || xx >= W) continue;
                    nb[cnt++] = pl[static_cast<size_t>(yy) * W + xx];
                }
            }
        } else {
            for (int dy = -2; dy <= 2; ++dy) {
                const int yy = y + dy;
                if (yy < 0 || yy >= H) continue;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    const int xx = x + dx;
                    if (xx < 0 || xx >= W) continue;
                    if (cfa6x6[(origin_y + yy) % 6][xx % 6] == static_cast<uint8_t>(ch_req) && cnt < 8) {
                        nb[cnt++] = pl[static_cast<size_t>(yy) * W + xx];
                    }
                }
            }
        }
        if (cnt == 0) return pl[static_cast<size_t>(y) * W + x];
        std::nth_element(nb, nb + cnt / 2, nb + cnt);
        return nb[cnt / 2];
    };

    const int rows = H - 4;
    const int nt = std::max(1, std::min(n_threads, rows / 32));
    for (int n : c_list) {
        const float sat_ceil_n = 0.985f * std::max(1.0f, censor_limits ? censor_limits[n] : 1.0f);
        const float* src_n = orig[static_cast<size_t>(n)].data();
        float* dst_n = frames[static_cast<size_t>(n)].data();
        const bool st_n = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)] != 0u);
        auto sample_n = [&](int yy, int xx) noexcept -> float { return src_n[static_cast<size_t>(yy) * W + xx]; };

        auto worker = [&](int r0, int r1) {
            for (int y = 2 + r0; y < 2 + r1; ++y) {
                for (int x = 2; x < W - 2; ++x) {
                    const size_t i = static_cast<size_t>(y) * W + x;
                    const float v = src_n[i];
                    if (!std::isfinite(v) || v >= sat_ceil_n) continue;
                    const int cs = cfa6x6[(origin_y + y) % 6][x % 6];
                    float sub3[9];
                    for (int k = 0; k < 9; ++k) sub3[k] = v;
                    float same_vals[8];
                    int sc = 0;
                    if (cfa_per == 2) {
                        for (int jr = -1; jr <= 1; ++jr) {
                            for (int jc = -1; jc <= 1; ++jc) {
                                if (jr == 0 && jc == 0) continue;
                                const float nv = src_n[static_cast<size_t>(y + 2 * jr) * W + (x + 2 * jc)];
                                sub3[(jr + 1) * 3 + (jc + 1)] = nv;
                                same_vals[sc++] = nv;
                            }
                        }
                    } else {
                        for (int dy = -2; dy <= 2; ++dy) {
                            for (int dx = -2; dx <= 2; ++dx) {
                                if (dy == 0 && dx == 0) continue;
                                const float nv = src_n[static_cast<size_t>(y + dy) * W + (x + dx)];
                                if (cfa6x6[(origin_y + y + dy) % 6][(x + dx) % 6] == static_cast<uint8_t>(cs) && sc < 8) {
                                    same_vals[sc++] = nv;
                                }
                            }
                        }
                    }
                    if (sc < 3) continue;
                    std::nth_element(same_vals, same_vals + sc / 2, same_vals + sc);
                    const float med_same = same_vals[sc / 2];
                    const float diff = v - med_same;
                    const float sd = static_cast<float>(std::sqrt(std::max(1e-10, s0 + gn * std::max(0.0f, med_same))));
                    if (diff <= std::max(0.008f, 8.5f * sd)) continue;
                    if (cfa_per == 2) {
                        sub3[4] = v;
                        if (nj_col::ridge_witness(sub3, 3, 3, 1, 1, v, med_same, sd, sat_ceil_n)) continue;
                        if (detail::sublattice_has_radial_psf_skirt(sub3, 3, 3, 1, 1, diff, sd)) continue;
                        const int ch_v = cfa6x6[(origin_y + y + 1) % 6][x % 6];
                        const int ch_h = cfa6x6[(origin_y + y) % 6][(x + 1) % 6];
                        const float w_self = std::max(0.25f, wb_use[cs]);
                        const float wb_v = std::max(0.25f, wb_use[ch_v]) / w_self;
                        const float wb_h = std::max(0.25f, wb_use[ch_h]) / w_self;
                        if (detail::bayer_has_chroma_free_psf_skirt(sample_n, sample_n, y, x, H, W, wb_v, wb_h, diff, sd, false)) continue;
                    } else {
                        if (detail::xtrans_has_chroma_free_psf_skirt(sample_n, y, x, H, W, origin_y, 0, cfa6x6, wb_use, diff, sd, false)) continue;
                    }

                    // Anchor-free inter-companion temporal corroboration (preserves persistent narrowband scene point sources!)
                    bool corrob = false;
                    float dy_n = 0.0f, dx_n = 0.0f, mw_n = 1.0f;
                    const float yh = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
                    const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                    if (!st_n && Hh > 0 && Wh > 0 &&
                        static_cast<size_t>(n) < band_fy.size() && !band_fy[static_cast<size_t>(n)].empty()) {
                        mw_n = detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                        dy_n = 2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                        dx_n = 2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                    }
                    const float by_est = static_cast<float>(y) - dy_n;
                    const float bx_est = static_cast<float>(x) - dx_n;
                    const float by_h = (by_est + 0.5f) * 0.5f - 0.5f;
                    const float bx_h = (bx_est + 0.5f) * 0.5f - 0.5f;
                    for (int m : c_list) {
                        if (m == n) continue;
                        const bool st_m = (m < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(m)] != 0u);
                        float sy_m = static_cast<float>(y), sx_m = static_cast<float>(x), mw_m = 1.0f;
                        if (!(st_n && st_m)) {
                            if (mw_n < 0.35f) continue;
                            if (!st_m && Hh > 0 && Wh > 0 &&
                                static_cast<size_t>(m) < band_fy.size() && !band_fy[static_cast<size_t>(m)].empty()) {
                                mw_m = detail::bilerp_clamp(band_mw[static_cast<size_t>(m)].data(), Hh, Wh, by_h, bx_h);
                                sy_m = by_est + 2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(m)].data(), Hh, Wh, by_h, bx_h);
                                sx_m = bx_est + 2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(m)].data(), Hh, Wh, by_h, bx_h);
                            } else {
                                sy_m = by_est;
                                sx_m = bx_est;
                            }
                            if (mw_m < 0.35f) continue;
                        }
                        const int iy_m = static_cast<int>(std::lround(sy_m));
                        const int ix_m = static_cast<int>(std::lround(sx_m));
                        const float* src_m = orig[static_cast<size_t>(m)].data();
                        for (int oy = -2; oy <= 2 && !corrob; ++oy) {
                            const int yy = iy_m + oy;
                            if (yy < 0 || yy >= H) continue;
                            for (int ox = -2; ox <= 2; ++ox) {
                                const int xx = ix_m + ox;
                                if (xx < 0 || xx >= W) continue;
                                if (cfa6x6[(origin_y + yy) % 6][xx % 6] != static_cast<uint8_t>(cs)) continue;
                                const float d2 = (static_cast<float>(yy) - sy_m) * (static_cast<float>(yy) - sy_m) +
                                                 (static_cast<float>(xx) - sx_m) * (static_cast<float>(xx) - sx_m);
                                if (d2 > 2.25f) continue;
                                const float vm = src_m[static_cast<size_t>(yy) * W + xx];
                                if (!std::isfinite(vm)) continue;
                                const float bg_m = local_med_same(src_m, yy, xx, cs);
                                const float sd_m = static_cast<float>(std::sqrt(std::max(1e-10, s0 + gn * std::max(0.0f, bg_m))));
                                if ((vm - bg_m) >= std::max(4.5f * sd_m, 0.15f * std::exp(-0.85f * d2) * diff)) {
                                    corrob = true;
                                    break;
                                }
                            }
                        }
                        if (corrob) break;
                    }
                    if (!corrob) dst_n[i] = med_same;
                }
            }
        };
        if (nt <= 1) {
            worker(0, rows);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(nt - 1));
            for (int t = 1; t < nt; ++t) {
                ths.emplace_back([t, nt, rows, &worker]() { worker((rows * t) / nt, (rows * (t + 1)) / nt); });
            }
            worker(0, rows / nt);
            for (auto& th : ths) th.join();
        }
    }
}

inline ReconstructedBand1x reconstruct_band_1x(
    const std::vector<std::vector<float>>& band_frames,
    const std::vector<std::vector<float>>& band_fy,
    const std::vector<std::vector<float>>& band_fx,
    const std::vector<std::vector<float>>& band_mw,
    const std::vector<int>& use_indices,
    const std::vector<uint8_t>& is_static_zero,
    const uint8_t (&cfa6x6)[6][6],
    int band_H, int W1, int band_origin_y,
    int core_y0, int core_y1,
    double sig0_sq, double gain, float sat_lim,
    float motion_limit,
    const float* band_motion_half, // [(band_H/2) * (W1/2)]
    const uint8_t* band_anchor_defect, // [band_H * W1] optional C13 defect mask
    const float* band_anchor_raw,      // [band_H * W1] for saturation check on input
    DatasetMode mode,
    const nj_phase::Plan* spectral_plan_1x,
    int n_threads = 1,
    const float* frame_sat_lims = nullptr,
    const std::vector<std::vector<uint8_t>>* band_raw_censored = nullptr,
    const std::vector<FrameShiftCert>* shift_certs = nullptr,
    double anc_sig0_sq = -1.0, double anc_gain = -1.0
) {
    ReconstructedBand1x out;
    const int core_h = core_y1 - core_y0;
    out.core_h = core_h;
    out.W = W1;
    if (core_h <= 0 || W1 <= 0 || use_indices.empty()) return out;
    const double anc_read_var = anc_sig0_sq >= 0.0 ? anc_sig0_sq : sig0_sq;
    const double anc_shot_gain = anc_gain >= 0.0 ? anc_gain : gain;

    const float sat0 = frame_sat_lims ? frame_sat_lims[0] : sat_lim;
    auto frame_sat = [&](int n) noexcept -> float {
        return frame_sat_lims ? frame_sat_lims[static_cast<size_t>(n)] : sat_lim;
    };
    const bool anchor_only_fallback = (use_indices.size() == 1 && use_indices[0] == 0);
    float max_target_ceil = std::max(1.0f, sat0);
    float max_comp_sat = 0.0f;
    for (int n : use_indices) {
        max_target_ceil = std::max(max_target_ceil, frame_sat(n));
        max_comp_sat = std::max(max_comp_sat, frame_sat(n));
    }
    auto raw_cens_ptr = [&](int n) noexcept -> const uint8_t* {
        if (!band_raw_censored || n < 0 || n >= static_cast<int>(band_raw_censored->size())) return nullptr;
        const auto& v = (*band_raw_censored)[static_cast<size_t>(n)];
        return v.empty() ? nullptr : v.data();
    };
    auto is_uncensored = [&](int n, size_t pix_idx, float v) noexcept -> bool {
        if (!std::isfinite(v)) return false;
        const uint8_t* cp = raw_cens_ptr(n);
        if (cp && cp[pix_idx]) return false;
        return v < frame_sat(n);
    };
    auto is_frame_coloc_cert = [&](int n) noexcept -> bool {
        if (n >= 0 && n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]) return true;
        return shift_certs && n >= 0 && n < static_cast<int>(shift_certs->size()) && (*shift_certs)[static_cast<size_t>(n)].coloc_certified;
    };

    const int halo = 12;
    const int wy0 = std::max(0, core_y0 - halo);
    const int wy1 = std::min(band_H, core_y1 + halo);
    const int wh = wy1 - wy0;
    const int Hh = band_H / 2, Wh = W1 / 2;
    const size_t wn = static_cast<size_t>(wh) * static_cast<size_t>(W1);
    const size_t cn = static_cast<size_t>(core_h) * static_cast<size_t>(W1);

    auto run_rows = [&](int rows, auto&& fn) {
        const int nt = std::max(1, std::min(n_threads, rows / 16));
        if (nt <= 1) { fn(0, rows); return; }
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) {
            const int r0 = (rows * t) / nt, r1 = (rows * (t + 1)) / nt;
            ths.emplace_back([r0, r1, &fn]() { fn(r0, r1); });
        }
        fn(0, rows / nt);
        for (auto& th : ths) th.join();
    };
    auto local_same_color_median = [&](const float* pl, int r_loc, int x_loc, int ch_req) noexcept -> float {
        float nb[8];
        int cnt = 0;
        bool is_bayer_loc = true;
        for (int ry = 0; ry < 6 && is_bayer_loc; ++ry)
            for (int rx = 0; rx < 6; ++rx)
                if (cfa6x6[ry][rx] != cfa6x6[ry & 1][rx & 1]) { is_bayer_loc = false; break; }
        if (is_bayer_loc) {
            for (int jr = -1; jr <= 1; ++jr) {
                const int yy = r_loc + 2 * jr;
                if (yy < 0 || yy >= band_H) continue;
                for (int jc = -1; jc <= 1; ++jc) {
                    if (jr == 0 && jc == 0) continue;
                    const int xx = x_loc + 2 * jc;
                    if (xx < 0 || xx >= W1) continue;
                    nb[cnt++] = pl[static_cast<size_t>(yy) * W1 + xx];
                }
            }
        } else {
            for (int dy = -2; dy <= 2; ++dy) {
                const int yy = r_loc + dy;
                if (yy < 0 || yy >= band_H) continue;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    const int xx = x_loc + dx;
                    if (xx < 0 || xx >= W1) continue;
                    if (cfa6x6[(band_origin_y + yy) % 6][xx % 6] == static_cast<uint8_t>(ch_req) && cnt < 8) {
                        nb[cnt++] = pl[static_cast<size_t>(yy) * W1 + xx];
                    }
                }
            }
        }
        if (cnt == 0) return pl[static_cast<size_t>(r_loc) * W1 + x_loc];
        std::nth_element(nb, nb + cnt / 2, nb + cnt);
        return nb[cnt / 2];
    };
    auto is_corroborated_by_companion = [&](int by, int x, int c_site, float raw0, float yh, float xh) noexcept -> bool {
        if (anchor_only_fallback || !std::isfinite(raw0)) return false;
        const float tol = std::max(0.005f, 5.0f * 1.41421356f * std::sqrt(std::max(1e-10f,
            static_cast<float>(sig0_sq + gain * std::max(0.0f, raw0)))));
        const float bg0 = band_anchor_raw ? local_same_color_median(band_anchor_raw, by, x, c_site) : raw0;
        const float delta0 = raw0 - bg0;
        for (int n : use_indices) {
            if (n <= 0 || n >= static_cast<int>(band_frames.size())) continue;
            const bool st_zero = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]);
            const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
            if (mw < 0.35f) continue;
            const float dy = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
            const float dx = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
            const float sy = static_cast<float>(by) + dy, sx = static_cast<float>(x) + dx;
            const int iy = static_cast<int>(std::lround(sy)), ix = static_cast<int>(std::lround(sx));
            const float* raw_n = band_frames[static_cast<size_t>(n)].data();
            for (int oy = -2; oy <= 2; ++oy) {
                const int yy = iy + oy;
                if (yy < 0 || yy >= band_H) continue;
                for (int ox = -2; ox <= 2; ++ox) {
                    const int xx = ix + ox;
                    if (xx < 0 || xx >= W1) continue;
                    if (cfa6x6[(band_origin_y + yy) % 6][xx % 6] != static_cast<uint8_t>(c_site)) continue;
                    const float d2 = (static_cast<float>(yy) - sy) * (static_cast<float>(yy) - sy) +
                                     (static_cast<float>(xx) - sx) * (static_cast<float>(xx) - sx);
                    if (d2 > 2.25f) continue;
                    const size_t npix = static_cast<size_t>(yy) * static_cast<size_t>(W1) + static_cast<size_t>(xx);
                    const float vn = raw_n[npix];
                    if (!is_uncensored(n, npix, vn)) continue;
                    const float bg_n = local_same_color_median(raw_n, yy, xx, c_site);
                    const float sd_n = std::sqrt(std::max(1e-10f,
                        static_cast<float>(sig0_sq + gain * std::max(0.0f, bg_n))));
                    if (delta0 > 0.0f) {
                        if (d2 <= 2.10f) {
                            const float atten = (d2 <= 0.06f) ? 0.35f : (0.16f * std::exp(-0.85f * d2));
                            const float req_ex = std::max(4.5f * sd_n, atten * delta0);
                            if ((vn - bg_n) >= req_ex && vn <= raw0 * 1.35f + tol) return true;
                        }
                    } else if (std::fabs(vn - raw0) <= tol) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    if (mode == DatasetMode::CFA_1X) {
        bool all_comp_static = !use_indices.empty();
        for (int n : use_indices) {
            if (n >= static_cast<int>(is_static_zero.size()) || !is_static_zero[static_cast<size_t>(n)]) {
                all_comp_static = false;
                break;
            }
        }
        out.target_cfa.assign(cn, 0.0f);
        out.sigma_cfa.assign(cn, 0.0f);
        out.valid_cfa.assign(cn, 0u);
        out.neff_cfa.assign(cn, 0.0f);
        out.cfa_cov_1x.assign(cn, 0.0f);
        out.anchor_uncens_1x.assign(cn, 0u);
        run_rows(core_h, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const int by = core_y0 + r;
                const int gy = band_origin_y + by;
                for (int x = 0; x < W1; ++x) {
                    const size_t ci = static_cast<size_t>(r) * W1 + x;
                    const size_t bi = static_cast<size_t>(by) * W1 + x;
                    const int c_site = cfa6x6[gy % 6][x % 6];
                    const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
                    const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                    const bool anc_is_defect = (band_anchor_defect && band_anchor_defect[bi]) &&
                        !(band_anchor_raw && is_corroborated_by_companion(by, x, c_site, band_anchor_raw[bi], yh, xh));
                    const bool anc_uncens = !anc_is_defect && (!band_anchor_raw || is_uncensored(0, bi, band_anchor_raw[bi]));
                    out.anchor_uncens_1x[ci] = static_cast<uint8_t>(anc_uncens);
                    const float anc_cens_lb = (!anc_is_defect && !anc_uncens && band_anchor_raw && std::isfinite(band_anchor_raw[bi]))
                        ? std::min(band_anchor_raw[bi], frame_sat(0)) : -1.0f;
                    const float mot = (!all_comp_static && band_motion_half)
                        ? detail::bilerp_clamp(band_motion_half, Hh, Wh, yh, xh) : 0.0f;
                    double sum = 0.0, w1 = 0.0, w2 = 0.0, vsum = 0.0;
                    double nw_sum = 0.0, nw_w = 0.0;
                    double split_s[2] = {0, 0}, split_w[2] = {0, 0};
                    float max_cens_cfa = anc_cens_lb, max_uncens_sat = -1.0f;
                    int cens_cfa_cnt = 0;
                    bool coloc_censored = (!anc_is_defect && !anc_uncens);
                    int k_ord = 0;
                    for (int n : use_indices) {
                        const bool st_zero = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]);
                        const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                        if (mw < 0.35f) continue;
                        const float dy = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                        const float dx = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                        const float sy = static_cast<float>(by) + dy, sx = static_cast<float>(x) + dx;
                        const int iy = static_cast<int>(std::lround(sy)), ix = static_cast<int>(std::lround(sx));
                        {
                            float best_d2 = 1e30f;
                            int ny_best = -1, nx_best = -1;
                            for (int oy = -2; oy <= 2; ++oy) {
                                const int yy = iy + oy;
                                if (yy < 0 || yy >= band_H) continue;
                                for (int ox = -2; ox <= 2; ++ox) {
                                    const int xx = ix + ox;
                                    if (xx < 0 || xx >= W1) continue;
                                    if (cfa6x6[(band_origin_y + yy) % 6][xx % 6] != static_cast<uint8_t>(c_site)) continue;
                                    const float d2 = (static_cast<float>(yy) - sy) * (static_cast<float>(yy) - sy) +
                                                     (static_cast<float>(xx) - sx) * (static_cast<float>(xx) - sx);
                                    if (d2 < best_d2) { best_d2 = d2; ny_best = yy; nx_best = xx; }
                                }
                            }
                            if (ny_best >= 0 && best_d2 <= 2.6f) {
                                const size_t np_near = static_cast<size_t>(ny_best) * W1 + nx_best;
                                const float v_near = band_frames[static_cast<size_t>(n)][np_near];
                                if (is_uncensored(n, np_near, v_near)) {
                                    const double wn = static_cast<double>(mw) * std::exp(-0.5 * static_cast<double>(best_d2) / (0.60 * 0.60));
                                    nw_sum += wn * static_cast<double>(v_near);
                                    nw_w += wn;
                                    max_uncens_sat = std::max(max_uncens_sat, frame_sat(n));
                                } else if (std::isfinite(v_near)) {
                                    max_cens_cfa = std::max(max_cens_cfa, std::min(v_near, frame_sat(n)));
                                    ++cens_cfa_cnt;
                                    if (best_d2 <= 0.007f) coloc_censored = true;
                                }
                            }
                        }
                        if (iy < 0 || iy >= band_H || ix < 0 || ix >= W1) continue;
                        if (std::hypot(sy - static_cast<float>(iy), sx - static_cast<float>(ix)) > 0.08f) continue;
                        if (cfa6x6[(band_origin_y + iy) % 6][ix % 6] != static_cast<uint8_t>(c_site)) continue;
                        const size_t n_pix = static_cast<size_t>(iy) * W1 + ix;
                        const float v = band_frames[static_cast<size_t>(n)][n_pix];
                        if (!is_uncensored(n, n_pix, v)) continue;
                        max_uncens_sat = std::max(max_uncens_sat, frame_sat(n));
                        const double fv = std::max(1e-10, sig0_sq + gain * std::max(0.0, static_cast<double>(v)));
                        const double w = static_cast<double>(mw) / fv;
                        sum += w * v;
                        w1 += w;
                        w2 += w * w;
                        vsum += w * w * fv;
                        const int hidx = (k_ord++) & 1;
                        split_s[hidx] += w * v;
                        split_w[hidx] += w;
                    }
                    if (anchor_only_fallback) {
                        out.target_cfa[ci] = (w1 > 0.0) ? static_cast<float>(sum / w1) : 0.0f;
                    } else if (w1 > 0.0) {
                        const float mean = static_cast<float>(sum / w1);
                        double var_est = vsum / (w1 * w1);
                        if (split_w[0] > 0.0 && split_w[1] > 0.0) {
                            const double diff_h = (split_s[0] / split_w[0]) - (split_s[1] / split_w[1]);
                            var_est = std::max(var_est, 0.25 * diff_h * diff_h * 0.25);
                        }
                        const float sd = static_cast<float>(std::sqrt(std::max(0.0, var_est)));
                        const bool cens_majority = coloc_censored || (cens_cfa_cnt * 2 >= static_cast<int>(use_indices.size()));
                        if (max_cens_cfa >= 0.0f && cens_majority && (max_uncens_sat <= 1.15f * max_cens_cfa || mean < max_cens_cfa - 3.0f * sd)) {
                            out.target_cfa[ci] = std::max(mean, max_cens_cfa);
                            out.sigma_cfa[ci] = sd;
                        } else {
                            const float neff = static_cast<float>((w1 * w1) / std::max(1e-24, w2));
                            out.target_cfa[ci] = mean;
                            out.sigma_cfa[ci] = sd;
                            out.neff_cfa[ci] = neff;
                            const bool mot_ok = (motion_limit == 0.0f) ? (mot <= 0.0f) : (mot < motion_limit);
                            out.valid_cfa[ci] = static_cast<uint8_t>(mot_ok && neff >= 0.95f);
                            out.cfa_cov_1x[ci] = std::clamp(neff / std::max(1.0f, std::min(4.0f, static_cast<float>(use_indices.size()))), 0.0f, 1.0f);
                        }
                    } else if (nw_w > 0.0 && (max_cens_cfa < 0.0f || max_uncens_sat > 1.15f * max_cens_cfa)) {
                        out.target_cfa[ci] = std::max(static_cast<float>(nw_sum / nw_w), max_cens_cfa);
                    } else if (max_cens_cfa >= 0.0f) {
                        out.target_cfa[ci] = max_cens_cfa;
                    }
                }
            }
        });
        if (!anchor_only_fallback && band_anchor_raw) {
            bool is_bayer_cfa = true;
            for (int ry = 0; ry < 6 && is_bayer_cfa; ++ry)
                for (int rx = 0; rx < 6; ++rx)
                    if (cfa6x6[ry][rx] != cfa6x6[ry & 1][rx & 1]) { is_bayer_cfa = false; break; }
            std::vector<float> cfa_res(cn, 0.0f);
            std::vector<uint8_t> cfa_res_ok(cn, 0u);
            for (int r = 0; r < core_h; ++r) {
                const int by = core_y0 + r;
                for (int x = 0; x < W1; ++x) {
                    const size_t ci = static_cast<size_t>(r) * W1 + x;
                    const size_t bi = static_cast<size_t>(by) * W1 + x;
                    const float raw0 = band_anchor_raw[bi];
                    if (std::isfinite(raw0) && out.valid_cfa[ci] != 0u) {
                        cfa_res[ci] = raw0 - out.target_cfa[ci];
                        cfa_res_ok[ci] = 1u;
                    }
                }
            }
            run_rows(core_h, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const int by = core_y0 + r;
                    const int gy = band_origin_y + by;
                    for (int x = 0; x < W1; ++x) {
                        const size_t ci = static_cast<size_t>(r) * W1 + x;
                        if (out.anchor_uncens_1x[ci] == 0u || !cfa_res_ok[ci]) continue;
                        const size_t bi = static_cast<size_t>(by) * W1 + x;
                        const int c_site = cfa6x6[gy % 6][x % 6];
                        const float raw0 = band_anchor_raw[bi];
                        const float pred0 = out.target_cfa[ci];
                        const float sd_comp = out.sigma_cfa[ci];
                        const float sd0 = std::sqrt(std::max(1e-10f,
                            static_cast<float>(sig0_sq + gain * std::max(0.0f, pred0))));
                        const float anc_var = static_cast<float>(anc_read_var + anc_shot_gain * std::max(0.0f, pred0));
                        const float sd_innov = std::sqrt(std::max(1e-10f, anc_var + sd_comp * sd_comp));
                        const float res0 = cfa_res[ci];
                        if (!(res0 > 4.05f * sd_innov)) continue;
                        const float med0 = local_same_color_median(band_anchor_raw, by, x, c_site);
                        if (!(raw0 - med0 > 3.70f * sd0)) continue;
                        float nb_res[8];
                        int nbc = 0;
                        if (is_bayer_cfa) {
                            for (int jr = -1; jr <= 1; ++jr) {
                                const int rr = r + 2 * jr;
                                if (rr < 0 || rr >= core_h) continue;
                                for (int jc = -1; jc <= 1; ++jc) {
                                    if (jr == 0 && jc == 0) continue;
                                    const int xx = x + 2 * jc;
                                    if (xx < 0 || xx >= W1) continue;
                                    const size_t nci = static_cast<size_t>(rr) * W1 + xx;
                                    if (cfa_res_ok[nci] && nbc < 8) nb_res[nbc++] = cfa_res[nci];
                                }
                            }
                        } else {
                            for (int dy = -2; dy <= 2; ++dy) {
                                const int rr = r + dy;
                                if (rr < 0 || rr >= core_h) continue;
                                for (int dx = -2; dx <= 2; ++dx) {
                                    if (dy == 0 && dx == 0) continue;
                                    const int xx = x + dx;
                                    if (xx < 0 || xx >= W1) continue;
                                    if (cfa6x6[(band_origin_y + core_y0 + rr) % 6][xx % 6] != static_cast<uint8_t>(c_site)) continue;
                                    const size_t nci = static_cast<size_t>(rr) * W1 + xx;
                                    if (cfa_res_ok[nci] && nbc < 8) nb_res[nbc++] = cfa_res[nci];
                                }
                            }
                        }
                        if (nbc >= 3) {
                            for (int i = 1; i < nbc; ++i) {
                                const float kv = nb_res[i];
                                int j = i - 1;
                                while (j >= 0 && kv < nb_res[j]) {
                                    nb_res[j + 1] = nb_res[j];
                                    --j;
                                }
                                nb_res[j + 1] = kv;
                            }
                            const float med_nb_res = nb_res[nbc / 2];
                            const float sec_nb_res = nb_res[nbc - 2];
                            if (!(res0 - med_nb_res > 3.90f * sd0 && sec_nb_res < 0.48f * res0)) continue;
                        }
                        const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
                        const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                        if (is_corroborated_by_companion(by, x, c_site, raw0, yh, xh)) continue;
                        out.anchor_uncens_1x[ci] = 0u;
                    }
                }
            });
        }
        return out;
    }

    // === Mode: RGB_1X (Native 1x Demosaicing / Joint Denoise+Demosaic Gold-Label Reconstructor) ===
    out.target_rgb.assign(cn * 3, 0.0f);
    out.sigma_rgb.assign(cn * 3, 0.0f);
    out.valid_rgb.assign(cn * 3, 0u);
    out.source_rgb.assign(cn * 3, 0u);
    out.neff_rgb.assign(cn * 3, 0.0f);
    out.tap_neff_rgb.assign(cn * 3, 0.0f);
    out.mindist_rgb.assign(cn * 3, 99.0f);
    out.cfa_cov_1x.assign(cn, 0.0f);
    out.anchor_uncens_1x.assign(cn, 0u);

    // Working buffers on haloed window [wy0, wy1) x W1
    std::array<std::vector<float>, 3> init_c = {
        std::vector<float>(wn, 0.0f), std::vector<float>(wn, 0.0f), std::vector<float>(wn, 0.0f)
    };
    std::vector<float> coloc_val(wn * 3, 0.0f), coloc_sd(wn * 3, 0.0f), coloc_neff(wn * 3, 0.0f), coloc_usat(wn * 3, -1.0f), min_dist_w(wn * 3, 99.0f);
    std::vector<uint8_t> has_coloc(wn * 3, 0u);

    // Pass 1: Co-located direct detection + tight local-linear (1, px, py) initial 3-channel fields on [wy0, wy1)
    run_rows(wh, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int by = wy0 + r;
            const int gy = band_origin_y + by;
            for (int x = 0; x < W1; ++x) {
                const size_t wi = static_cast<size_t>(r) * W1 + x;
                const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
                const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;

                double c_sum[3] = {0, 0, 0}, c_w1[3] = {0, 0, 0}, c_w2[3] = {0, 0, 0}, c_v[3] = {0, 0, 0};
                float c_cens_lb[3] = {-1.0f, -1.0f, -1.0f}, c_uncens_sat[3] = {-1.0f, -1.0f, -1.0f};
                double A[3][3][3]{}, B[3][3]{};
                double nw_sum[3] = {0, 0, 0}, nw_w[3] = {0, 0, 0};
                float vmin[3] = {1e30f, 1e30f, 1e30f}, vmax[3] = {-1e30f, -1e30f, -1e30f};

                // Step 1a: Certified co-located CFA detection & min-distance scan across uncensored companions
                for (int n : use_indices) {
                    const bool st_zero = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]);
                    const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                    if (mw < 0.35f) continue;
                    const float dy = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                    const float dx = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                    const float sy = static_cast<float>(by) + dy;
                    const float sx = static_cast<float>(x) + dx;
                    const int iy = static_cast<int>(std::lround(sy));
                    const int ix = static_cast<int>(std::lround(sx));
                    const float* raw_n = band_frames[static_cast<size_t>(n)].data();
                    const uint8_t* cens_n = raw_cens_ptr(n);
                    const float sat_n = frame_sat(n);
                    for (int c = 0; c < 3; ++c) {
                        const float dc = detail::companion_cfa_dist(cfa6x6, band_origin_y, band_H, W1, raw_n, cens_n, sat_n, sy, sx, c);
                        min_dist_w[wi * 3 + c] = std::min(min_dist_w[wi * 3 + c], dc);
                    }
                    if (!anchor_only_fallback && is_frame_coloc_cert(n) && mw >= 0.75f && iy >= 0 && iy < band_H && ix >= 0 && ix < W1) {
                        const float r_sub = std::hypot(sy - static_cast<float>(iy), sx - static_cast<float>(ix));
                        if (r_sub <= 0.015f) {
                            const size_t n_pix = static_cast<size_t>(iy) * W1 + ix;
                            const float v = raw_n[n_pix];
                            const int cn_ch = cfa6x6[(band_origin_y + iy) % 6][ix % 6];
                            if (is_uncensored(n, n_pix, v)) {
                                c_uncens_sat[cn_ch] = std::max(c_uncens_sat[cn_ch], sat_n);
                                const double fv = std::max(1e-10, sig0_sq + gain * std::max(0.0, static_cast<double>(v)));
                                const double w = static_cast<double>(mw) / fv;
                                c_sum[cn_ch] += w * v;
                                c_w1[cn_ch] += w;
                                c_w2[cn_ch] += w * w;
                                c_v[cn_ch] += w * w * fv;
                            } else if (std::isfinite(v)) {
                                c_cens_lb[cn_ch] = std::max(c_cens_lb[cn_ch], std::min(v, sat_n));
                            }
                        }
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    if (c_w1[c] > 0.0 && c_cens_lb[c] >= 0.0f) {
                        const float mean_c = static_cast<float>(c_sum[c] / c_w1[c]);
                        const float sd_c = static_cast<float>(std::sqrt(c_v[c]) / c_w1[c]);
                        if (c_uncens_sat[c] <= 1.15f * c_cens_lb[c] || mean_c < c_cens_lb[c] - 3.0f * sd_c) {
                            c_w1[c] = 0.0;
                        }
                    }
                }

                // Step 1b: Local-linear (1, px, py) initial fit ONLY for channels without a direct co-located sample
                if (c_w1[0] == 0.0 || c_w1[1] == 0.0 || c_w1[2] == 0.0) {
                    for (int pass = 0; pass < 2; ++pass) {
                        const int rad = (pass == 0) ? 2 : 3;
                        const double sig = (pass == 0) ? 0.45 : 0.85;
                        const double inv2s2 = 0.5 / (sig * sig);
                        const bool need_more = (pass == 1) &&
                            ((c_w1[0] == 0.0 && nw_w[0] < 1e-3) ||
                             (c_w1[1] == 0.0 && nw_w[1] < 1e-3) ||
                             (c_w1[2] == 0.0 && nw_w[2] < 1e-3));
                        if (pass == 1 && !need_more) break;

                        for (int n : use_indices) {
                            const bool st_zero = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]);
                            const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                            if (mw < 0.15f) continue;
                            const float dy = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                            const float dx = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                            const float sy = static_cast<float>(by) + dy;
                            const float sx = static_cast<float>(x) + dx;
                            const int iy = static_cast<int>(std::lround(sy));
                            const int ix = static_cast<int>(std::lround(sx));
                            const float* raw_n = band_frames[static_cast<size_t>(n)].data();

                            for (int oy = -rad; oy <= rad; ++oy) {
                                const int yy = iy + oy;
                                if (yy < 0 || yy >= band_H) continue;
                                for (int ox = -rad; ox <= rad; ++ox) {
                                    const int xx = ix + ox;
                                    if (xx < 0 || xx >= W1) continue;
                                    const int c = cfa6x6[(band_origin_y + yy) % 6][xx % 6];
                                    if (c_w1[c] > 0.0) continue;
                                    if (pass == 1 && nw_w[c] >= 1e-3) continue;
                                    const size_t n_pix = static_cast<size_t>(yy) * W1 + xx;
                                    const float v = raw_n[n_pix];
                                    if (!is_uncensored(n, n_pix, v)) continue;
                                    const double py = static_cast<double>(yy) - sy;
                                    const double px = static_cast<double>(xx) - sx;
                                    const double d2 = px * px + py * py;
                                    if (d2 > static_cast<double>((rad + 1) * (rad + 1))) continue;
                                    const double w = static_cast<double>(mw) * std::exp(-d2 * inv2s2);
                                    A[c][0][0] += w; A[c][0][1] += w * px; A[c][0][2] += w * py;
                                    A[c][1][1] += w * px * px; A[c][1][2] += w * px * py;
                                    A[c][2][2] += w * py * py;
                                    B[c][0] += w * v; B[c][1] += w * px * v; B[c][2] += w * py * v;
                                    nw_sum[c] += w * v; nw_w[c] += w;
                                    vmin[c] = std::min(vmin[c], v);
                                    vmax[c] = std::max(vmax[c], v);
                                }
                            }
                        }
                    }
                }
                (void)gy;

                for (int c = 0; c < 3; ++c) {
                    if (c_w1[c] > 0.0) {
                        has_coloc[wi * 3 + c] = 1u;
                        coloc_val[wi * 3 + c] = static_cast<float>(c_sum[c] / c_w1[c]);
                        coloc_sd[wi * 3 + c] = static_cast<float>(std::sqrt(c_v[c]) / c_w1[c]);
                        coloc_neff[wi * 3 + c] = static_cast<float>((c_w1[c] * c_w1[c]) / std::max(1e-24, c_w2[c]));
                        coloc_usat[wi * 3 + c] = c_uncens_sat[c];
                        init_c[c][wi] = coloc_val[wi * 3 + c];
                    } else if (nw_w[c] > 1e-12) {
                        const double reg = 0.025 * A[c][0][0];
                        A[c][1][0] = A[c][0][1]; A[c][2][0] = A[c][0][2]; A[c][2][1] = A[c][1][2];
                        A[c][1][1] += reg; A[c][2][2] += reg;
                        double sol[3]{};
                        float est = static_cast<float>(nw_sum[c] / nw_w[c]);
                        if (detail::solve3x3(A[c], B[c], sol)) {
                            const float span = std::max(0.0f, vmax[c] - vmin[c]);
                            est = std::clamp(static_cast<float>(sol[0]), vmin[c] - 0.12f * span, vmax[c] + 0.12f * span);
                        }
                        init_c[c][wi] = est;
                    }
                }
            }
        }
    });

    // Build multi-channel structure tensor & nj_col::Axes on [wy0, wy1) so BOTH neutral edges AND R/B colored strokes orient accurately
    double mean_init = 0.0;
    size_t missing_coloc_ch = 0;
    for (int r = 0; r < wh; ++r) {
        const int gy = band_origin_y + wy0 + r;
        for (int x = 0; x < W1; ++x) {
            const size_t i = static_cast<size_t>(r) * W1 + x;
            const int c_anc = cfa6x6[gy % 6][x % 6];
            mean_init += std::max(0.0f, init_c[1][i]);
            for (int c = 0; c < 3; ++c) {
                if (c != c_anc) missing_coloc_ch += has_coloc[i * 3 + c];
            }
        }
    }
    mean_init = std::max(1e-6, mean_init / static_cast<double>(wn));
    const nj_col::Axes ax_comp = nj_col::axes(init_c, wh, W1, mean_init);

    std::vector<float> t_xx(wn, 0.0f), t_yy(wn, 0.0f), t_xy(wn, 0.0f);
    run_rows(wh, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int rm = detail::mirror_idx(r - 1, wh), rp = detail::mirror_idx(r + 1, wh);
            for (int x = 0; x < W1; ++x) {
                const int xm = detail::mirror_idx(x - 1, W1), xp = detail::mirror_idx(x + 1, W1);
                const size_t i = static_cast<size_t>(r) * W1 + x;
                double sxx = 0.0, syy = 0.0, sxy = 0.0;
                double gx_g = 0.0, gy_g = 0.0;
                for (int c = 0; c < 3; ++c) {
                    const auto& p = init_c[c];
                    const double gx = 0.125 * ((p[static_cast<size_t>(rm) * W1 + xp] - p[static_cast<size_t>(rm) * W1 + xm]) +
                                               2.0 * (p[static_cast<size_t>(r) * W1 + xp] - p[static_cast<size_t>(r) * W1 + xm]) +
                                               (p[static_cast<size_t>(rp) * W1 + xp] - p[static_cast<size_t>(rp) * W1 + xm]));
                    const double gy = 0.125 * ((p[static_cast<size_t>(rp) * W1 + xm] - p[static_cast<size_t>(rm) * W1 + xm]) +
                                               2.0 * (p[static_cast<size_t>(rp) * W1 + x] - p[static_cast<size_t>(rm) * W1 + x]) +
                                               (p[static_cast<size_t>(rp) * W1 + xp] - p[static_cast<size_t>(rm) * W1 + xp]));
                    if (c == 1) { gx_g = gx; gy_g = gy; }
                    const double w = (c == 1) ? 1.0 : 0.85;
                    sxx += w * gx * gx; syy += w * gy * gy; sxy += w * gx * gy;
                    if (c != 1) {
                        const double ox = gx - gx_g, oy = gy - gy_g;
                        sxx += 1.50 * ox * ox; syy += 1.50 * oy * oy; sxy += 1.50 * ox * oy;
                    }
                }
                t_xx[i] = static_cast<float>(sxx);
                t_yy[i] = static_cast<float>(syy);
                t_xy[i] = static_cast<float>(sxy);
            }
        }
    });
    t_xx = nj_col::smooth(t_xx, wh, W1, 1.65);
    t_yy = nj_col::smooth(t_yy, wh, W1, 1.65);
    t_xy = nj_col::smooth(t_xy, wh, W1, 1.65);

    std::vector<float> nx_map(wn, 1.0f), ny_map(wn, 0.0f), anis_map(wn, 0.0f);
    run_rows(wh, [&](int r0, int r1) {
        for (size_t i = static_cast<size_t>(r0) * W1; i < static_cast<size_t>(r1) * W1; ++i) {
            const double tr = static_cast<double>(t_xx[i]) + t_yy[i];
            const double d = std::hypot(static_cast<double>(t_xx[i]) - t_yy[i], 2.0 * t_xy[i]);
            const double ang = 0.5 * std::atan2(2.0 * t_xy[i], static_cast<double>(t_xx[i]) - t_yy[i]);
            nx_map[i] = static_cast<float>(std::cos(ang));
            ny_map[i] = static_cast<float>(std::sin(ang));
            const double n_floor = 0.12 * std::max(1e-10, sig0_sq + gain * std::max(0.0f, init_c[1][i]));
            const double an_t = std::clamp((d / (tr + n_floor + 1e-18) - 0.20) / 0.50, 0.0, 1.0);
            anis_map[i] = static_cast<float>(std::max(an_t, static_cast<double>(ax_comp.conf[i])));
            if (ax_comp.conf[i] > an_t) {
                nx_map[i] = ax_comp.xx[i];
                ny_map[i] = ax_comp.yy[i];
            }
        }
    });

    // Companion-only nj_col opponent-carrier reconstruction (strictly 0% anchor Frame 0) for sub-lattice
    // opponent chromatic gratings (e.g. f=(0.42, 0.33) with N=3 where single-channel R/B is Nyquist-aliased
    // on individual frames, while each companion's 3-channel union lattice has full 1x Nyquist = 0.50).
    bool any_companion_censored = false;
    for (int n : use_indices) {
        if (frame_sat(n) < 0.90f) { any_companion_censored = true; break; }
        const uint8_t* cp = raw_cens_ptr(n);
        if (cp) {
            for (size_t i = static_cast<size_t>(wy0) * W1; i < static_cast<size_t>(wy1) * W1; i += 16) {
                if (cp[i]) { any_companion_censored = true; break; }
            }
            if (any_companion_censored) break;
        }
    }
    std::vector<float> comp_opp_rgb;
    std::vector<float> comp_opp_conf;
    if (!any_companion_censored && use_indices.size() >= 2 && wh >= 40 && W1 >= 40 && missing_coloc_ch < (wn * 2 * 3) / 4) {
        const size_t K = std::min<size_t>(2, use_indices.size());
        comp_opp_rgb.assign(wn * 3, 0.0f);
        comp_opp_conf.assign(wn, 0.0f);
        std::vector<float> w_acc(wn, 0.0f);

        auto sinc_w8 = [](double f, double (&w)[8]) {
            constexpr double pi = 3.14159265358979323846;
            double sum = 0.0;
            for (int k = 0; k < 8; ++k) {
                const double u = (k - 3) - f;
                if (std::abs(u) < 1e-8) {
                    w[k] = 1.0;
                } else if (std::abs(u) >= 4.0) {
                    w[k] = 0.0;
                } else {
                    w[k] = (std::sin(pi * u) / (pi * u)) * (std::sin(pi * u * 0.25) / (pi * u * 0.25));
                }
                sum += w[k];
            }
            const double inv = (std::abs(sum) > 1e-12) ? (1.0 / sum) : 0.0;
            for (int k = 0; k < 8; ++k) w[k] *= inv;
        };

        for (size_t m = 0; m < K; ++m) {
            const int idx_m = use_indices[m];
            std::vector<std::vector<float>> craw;
            craw.reserve(std::min<size_t>(9, use_indices.size()));
            auto slice_frame = [&](int fidx) {
                std::vector<float> sub(wn);
                std::copy_n(band_frames[static_cast<size_t>(fidx)].data() + static_cast<size_t>(wy0) * W1, wn, sub.data());
                return sub;
            };
            craw.push_back(slice_frame(idx_m));
            for (size_t j = 0; j < use_indices.size() && craw.size() < 9; ++j) {
                if (j != m) craw.push_back(slice_frame(use_indices[j]));
            }

            // Directional Hamilton-Adams / bilinear baseline of craw[0] on its own native 1x grid
            std::vector<float> rgb_m(wn * 3, 0.0f);
            const auto& r0 = craw[0];
            for (int r = 0; r < wh; ++r) {
                const int gy = band_origin_y + wy0 + r;
                const int rm1 = detail::mirror_idx(r - 1, wh), rp1 = detail::mirror_idx(r + 1, wh);
                const int rm2 = detail::mirror_idx(r - 2, wh), rp2 = detail::mirror_idx(r + 2, wh);
                for (int x = 0; x < W1; ++x) {
                    const int xm1 = detail::mirror_idx(x - 1, W1), xp1 = detail::mirror_idx(x + 1, W1);
                    const int xm2 = detail::mirror_idx(x - 2, W1), xp2 = detail::mirror_idx(x + 2, W1);
                    const int cs = cfa6x6[gy % 6][x % 6];
                    const float vc = r0[static_cast<size_t>(r) * W1 + x];
                    if (cs == 1) {
                        rgb_m[(static_cast<size_t>(r) * W1 + x) * 3 + 1] = vc;
                    } else {
                        const float gh = std::abs(r0[static_cast<size_t>(r) * W1 + xp1] - r0[static_cast<size_t>(r) * W1 + xm1]) +
                                         std::abs(2.0f * vc - r0[static_cast<size_t>(r) * W1 + xp2] - r0[static_cast<size_t>(r) * W1 + xm2]);
                        const float gv = std::abs(r0[static_cast<size_t>(rp1) * W1 + x] - r0[static_cast<size_t>(rm1) * W1 + x]) +
                                         std::abs(2.0f * vc - r0[static_cast<size_t>(rp2) * W1 + x] - r0[static_cast<size_t>(rm2) * W1 + x]);
                        const float eh = 0.5f * (r0[static_cast<size_t>(r) * W1 + xp1] + r0[static_cast<size_t>(r) * W1 + xm1]) +
                                         0.25f * (2.0f * vc - r0[static_cast<size_t>(r) * W1 + xp2] - r0[static_cast<size_t>(r) * W1 + xm2]);
                        const float ev = 0.5f * (r0[static_cast<size_t>(rp1) * W1 + x] + r0[static_cast<size_t>(rm1) * W1 + x]) +
                                         0.25f * (2.0f * vc - r0[static_cast<size_t>(rp2) * W1 + x] - r0[static_cast<size_t>(rm2) * W1 + x]);
                        const float wt_h = gv / (gh + gv + 1e-5f);
                        rgb_m[(static_cast<size_t>(r) * W1 + x) * 3 + 1] = wt_h * eh + (1.0f - wt_h) * ev;
                    }
                }
            }
            for (int r = 0; r < wh; ++r) {
                const int gy = band_origin_y + wy0 + r;
                for (int x = 0; x < W1; ++x) {
                    const size_t i = static_cast<size_t>(r) * W1 + x;
                    const int cs = cfa6x6[gy % 6][x % 6];
                    for (int c : {0, 2}) {
                        if (cs == c) {
                            rgb_m[i * 3 + c] = r0[i];
                        } else {
                            double ds = 0.0, dw = 0.0;
                            for (int dy = -2; dy <= 2; ++dy) {
                                const int yy = detail::mirror_idx(r + dy, wh);
                                for (int dx = -2; dx <= 2; ++dx) {
                                    const int xx = detail::mirror_idx(x + dx, W1);
                                    if (cfa6x6[(band_origin_y + wy0 + yy) % 6][xx % 6] != static_cast<uint8_t>(c)) continue;
                                    const double w = std::exp(-0.5 * (dx * dx + dy * dy));
                                    const size_t j = static_cast<size_t>(yy) * W1 + xx;
                                    ds += w * (r0[j] - rgb_m[j * 3 + 1]);
                                    dw += w;
                                }
                            }
                            rgb_m[i * 3 + c] = rgb_m[i * 3 + 1] + static_cast<float>(dw > 0.0 ? (ds / dw) : 0.0);
                        }
                    }
                }
            }
            const std::vector<float> rgb_m_before = rgb_m;
            nj_col::refine(rgb_m.data(), wh, W1, cfa6x6, craw, sig0_sq, gain, band_origin_y + wy0, 0);

            std::vector<float> diff_mag(wn, 0.0f);
            bool any_diff = false;
            for (size_t i = 0; i < wn; ++i) {
                const float dm = std::max({
                    std::abs(rgb_m[i * 3] - rgb_m_before[i * 3]),
                    std::abs(rgb_m[i * 3 + 1] - rgb_m_before[i * 3 + 1]),
                    std::abs(rgb_m[i * 3 + 2] - rgb_m_before[i * 3 + 2])
                });
                diff_mag[i] = dm;
                if (dm > 1e-4f) any_diff = true;
            }
            if (!any_diff) continue;
            diff_mag = nj_col::smooth(diff_mag, wh, W1, 2.5);

            // Warp rgb_m onto anchor window coordinates (wr, x) via 8-tap windowed sinc
            const bool st_zero = (idx_m < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(idx_m)]);
            for (int r = 0; r < wh; ++r) {
                const int by = wy0 + r;
                const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
                for (int x = 0; x < W1; ++x) {
                    const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                    const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(idx_m)].data(), Hh, Wh, yh, xh);
                    if (mw < 0.35f) continue;
                    const double dy = st_zero ? 0.0 : (2.0 * detail::bilerp_clamp(band_fy[static_cast<size_t>(idx_m)].data(), Hh, Wh, yh, xh));
                    const double dx = st_zero ? 0.0 : (2.0 * detail::bilerp_clamp(band_fx[static_cast<size_t>(idx_m)].data(), Hh, Wh, yh, xh));
                    const double sy = r + dy, sx = x + dx;
                    if (sy < 1.0 || sy > wh - 2.0 || sx < 1.0 || sx > W1 - 2.0) continue;
                    const float dm = detail::bilerp_clamp(diff_mag.data(), wh, W1, static_cast<float>(sy), static_cast<float>(sx));
                    if (dm <= 1e-4f) continue;
                    const int iy0 = static_cast<int>(std::floor(sy)), ix0 = static_cast<int>(std::floor(sx));
                    double wy_k[8], wx_k[8];
                    sinc_w8(sy - iy0, wy_k);
                    sinc_w8(sx - ix0, wx_k);
                    double val[3] = {0, 0, 0};
                    for (int ky = 0; ky < 8; ++ky) {
                        const int yy = detail::mirror_idx(iy0 + ky - 3, wh);
                        for (int kx = 0; kx < 8; ++kx) {
                            const int xx = detail::mirror_idx(ix0 + kx - 3, W1);
                            const double wk = wy_k[ky] * wx_k[kx];
                            const float* p = rgb_m.data() + (static_cast<size_t>(yy) * W1 + xx) * 3;
                            val[0] += wk * p[0]; val[1] += wk * p[1]; val[2] += wk * p[2];
                        }
                    }
                    const size_t wi = static_cast<size_t>(r) * W1 + x;
                    for (int c = 0; c < 3; ++c) comp_opp_rgb[wi * 3 + c] += mw * static_cast<float>(val[c]);
                    comp_opp_conf[wi] += mw * dm;
                    w_acc[wi] += mw;
                }
            }
        }
        for (size_t i = 0; i < wn; ++i) {
            if (w_acc[i] > 1e-6f) {
                const float inv = 1.0f / w_acc[i];
                for (int c = 0; c < 3; ++c) comp_opp_rgb[i * 3 + c] *= inv;
                comp_opp_conf[i] *= inv;
            }
        }
    }

    // Pass 2A: Sharp step- & ridge-preserving Green reconstruction G_sharp on [wy0, wy1)
    std::vector<float> g_sharp = init_c[1];
    run_rows(wh, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int by = wy0 + r;
            for (int x = 0; x < W1; ++x) {
                const size_t wi = static_cast<size_t>(r) * W1 + x;
                if (has_coloc[wi * 3 + 1]) {
                    g_sharp[wi] = coloc_val[wi * 3 + 1];
                    continue;
                }
                const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
                const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                const double nxi = nx_map[wi], nyi = ny_map[wi], an = anis_map[wi];
                const float g0 = init_c[1][wi];
                const float gm = detail::bilerp_clamp(init_c[1].data(), wh, W1, static_cast<float>(r - 1.2 * nyi), static_cast<float>(x - 1.2 * nxi));
                const float gp = detail::bilerp_clamp(init_c[1].data(), wh, W1, static_cast<float>(r + 1.2 * nyi), static_cast<float>(x + 1.2 * nxi));
                const double step_jump = std::abs(gp - gm);
                const double curv = std::abs(gp + gm - 2.0 * g0);
                const double loc_sd = std::sqrt(std::max(1e-10, sig0_sq + gain * std::max(0.0f, g0)));
                const bool is_step = (an > 0.25 && step_jump > std::max(4.0 * loc_sd, 1.35 * curv));
                const double sig_n = is_step ? 0.40 : 0.46;
                const double sig_t = 0.48 + 0.72 * an;
                const double tau_bil = std::max(4.0 * loc_sd, 0.25 * step_jump + 1e-5);

                double A[3][3]{}, B[3]{}, nw_s = 0.0, nw_w = 0.0;
                float vmin = 1e30f, vmax = -1e30f;
                for (int n : use_indices) {
                    const bool st_zero = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]);
                    const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                    if (mw < 0.15f) continue;
                    const float dy = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                    const float dx = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                    const float sy = static_cast<float>(by) + dy, sx = static_cast<float>(x) + dx;
                    const int iy = static_cast<int>(std::lround(sy)), ix = static_cast<int>(std::lround(sx));
                    const float* raw_n = band_frames[static_cast<size_t>(n)].data();
                    for (int oy = -2; oy <= 2; ++oy) {
                        const int yy = iy + oy;
                        if (yy < 0 || yy >= band_H) continue;
                        for (int ox = -2; ox <= 2; ++ox) {
                            const int xx = ix + ox;
                            if (xx < 0 || xx >= W1) continue;
                            if (cfa6x6[(band_origin_y + yy) % 6][xx % 6] != 1u) continue;
                            const size_t n_pix = static_cast<size_t>(yy) * W1 + xx;
                            const float v = raw_n[n_pix];
                            if (!is_uncensored(n, n_pix, v)) continue;
                            const double py = static_cast<double>(yy) - sy;
                            const double px = static_cast<double>(xx) - sx;
                            const double dn = nxi * px + nyi * py;
                            const double dt = -nyi * px + nxi * py;
                            double w = static_cast<double>(mw) * std::exp(-0.5 * ((dn * dn) / (sig_n * sig_n) + (dt * dt) / (sig_t * sig_t)));
                            if (is_step) {
                                const double dr = (v - g0) / tau_bil;
                                w /= (1.0 + dr * dr * dr * dr);
                            }
                            A[0][0] += w; A[0][1] += w * dn; A[0][2] += w * dt;
                            A[1][1] += w * dn * dn; A[1][2] += w * dn * dt;
                            A[2][2] += w * dt * dt;
                            B[0] += w * v; B[1] += w * dn * v; B[2] += w * dt * v;
                            nw_s += w * v; nw_w += w;
                            vmin = std::min(vmin, v); vmax = std::max(vmax, v);
                        }
                    }
                }
                if (nw_w > 1e-12) {
                    const double reg = (is_step ? 0.012 : 0.025) * A[0][0];
                    A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];
                    A[1][1] += reg; A[2][2] += reg;
                    double sol[3]{};
                    float est = static_cast<float>(nw_s / nw_w);
                    if (detail::solve3x3(A, B, sol)) {
                        const float span = std::max(0.0f, vmax - vmin);
                        est = std::clamp(static_cast<float>(sol[0]), vmin - 0.08f * span, vmax + 0.08f * span);
                    }
                    g_sharp[wi] = est;
                }
            }
        }
    });

    // Pass 2B: Reconstruct core rows [core_y0, core_y1) across R, G, B with guided step + tangent-quadratic ridge solver
    std::vector<uint8_t> right_cens_rgb(cn * 3, 0u);
    run_rows(core_h, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int by = core_y0 + r;
            const int wr = by - wy0;
            const int gy = band_origin_y + by;
            for (int x = 0; x < W1; ++x) {
                const size_t ci = static_cast<size_t>(r) * W1 + x;
                const size_t wi = static_cast<size_t>(wr) * W1 + x;
                const size_t bi = static_cast<size_t>(by) * W1 + x;
                const int c_anc = cfa6x6[gy % 6][x % 6];

                const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
                const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                const float mot = band_motion_half ? detail::bilerp_clamp(band_motion_half, Hh, Wh, yh, xh) : 0.0f;
                const bool mot_ok = (motion_limit == 0.0f) ? (mot <= 0.0f) : (mot < motion_limit);
                const bool anc_no_defect = (!band_anchor_defect || !band_anchor_defect[bi]) ||
                    (band_anchor_raw && is_corroborated_by_companion(by, x, c_anc, band_anchor_raw[bi], yh, xh));
                const bool anc_uncens = (!band_anchor_raw || is_uncensored(0, bi, band_anchor_raw[bi]));
                const float anc_cens_lb = (!anc_uncens && band_anchor_raw && std::isfinite(band_anchor_raw[bi]))
                    ? std::min(band_anchor_raw[bi], sat0) : -1.0f;
                out.anchor_uncens_1x[ci] = static_cast<uint8_t>(anc_no_defect && anc_uncens);
                const bool has_hdr_headroom = (max_comp_sat > 1.15f * sat0);
                auto target_anc_ok = [&](int ch, float pred_v, float sd_v, float uncens_sat_ch) noexcept -> bool {
                    if (!anc_no_defect) return false;
                    if (anc_uncens) return true;
                    if (!has_hdr_headroom || uncens_sat_ch <= 1.15f * sat0) return false;
                    if (ch == c_anc && anc_cens_lb >= 0.0f && pred_v < anc_cens_lb - 3.0f * sd_v) return false;
                    return true;
                };

                // Missing-channel CFA proximity coverage score:
                // 0.0 when companions sit at identical CFA phase (d_obs == d_stat) or are right-censored,
                // 1.0 when near-colocated (d_obs <= 0.08), and monotonic in (d_stat - d_obs) / (0.38 * d_stat).
                double s_miss = 0.0;
                for (int c = 0; c < 3; ++c) {
                    out.mindist_rgb[ci * 3 + c] = min_dist_w[wi * 3 + c];
                    if (anchor_only_fallback || c == c_anc) continue;
                    const float d_stat = detail::static_cfa_dist(cfa6x6, gy, x, c);
                    const float d_obs = min_dist_w[wi * 3 + c];
                    if (d_obs <= 0.08f) {
                        s_miss += 0.5;
                    } else if (d_obs < d_stat - 0.025f) {
                        s_miss += 0.5 * std::clamp((d_stat - d_obs) / (0.38 * d_stat), 0.0, 1.0);
                    }
                }
                const float cov_px = (anchor_only_fallback || s_miss <= 0.015) ? 0.0f : static_cast<float>(std::clamp(s_miss, 0.0, 1.0));
                out.cfa_cov_1x[ci] = cov_px;

                const double nxi = nx_map[wi], nyi = ny_map[wi], an = anis_map[wi];
                const float g_here = g_sharp[wi];
                const float gm = detail::bilerp_clamp(g_sharp.data(), wh, W1, static_cast<float>(wr - 1.2 * nyi), static_cast<float>(x - 1.2 * nxi));
                const float gp = detail::bilerp_clamp(g_sharp.data(), wh, W1, static_cast<float>(wr + 1.2 * nyi), static_cast<float>(x + 1.2 * nxi));
                const double g_step = std::abs(gp - gm);
                const double g_curv = std::abs(gp + gm - 2.0 * g_here);
                const double g_sd = std::sqrt(std::max(1e-10, sig0_sq + gain * std::max(0.0f, g_here)));
                const bool is_luma_step = (an > 0.25 && g_step > std::max(4.0 * g_sd, 1.35 * g_curv));

                bool is_2d_point_peak[3] = {false, false, false};
                bool comp_only_ok[3] = {false, false, false};
                for (int c = 0; c < 3; ++c) {
                    const size_t o3 = ci * 3 + c;
                    if (has_coloc[wi * 3 + c]) {
                        out.target_rgb[o3] = coloc_val[wi * 3 + c];
                        out.sigma_rgb[o3] = coloc_sd[wi * 3 + c];
                        out.neff_rgb[o3] = anchor_only_fallback ? 0.0f : coloc_neff[wi * 3 + c];
                        out.tap_neff_rgb[o3] = out.neff_rgb[o3];
                        comp_only_ok[c] = !anchor_only_fallback && mot_ok;
                        const bool a_ok = target_anc_ok(c, coloc_val[wi * 3 + c], coloc_sd[wi * 3 + c], coloc_usat[wi * 3 + c]);
                        out.valid_rgb[o3] = static_cast<uint8_t>(comp_only_ok[c] && a_ok);
                        out.source_rgb[o3] = out.valid_rgb[o3] ? 3u : 0u;
                        continue;
                    }

                    if (c == 1) {
                        // Green already solved in g_sharp; compute exposure-level & tap-level effective counts, SD, and right-censoring bound
                        double w1 = 0.0, w2 = 0.0, vsum = 0.0, exp_w1 = 0.0, exp_w2 = 0.0;
                        float max_cens_lb_g = -1.0f, local_cens_lb_g = -1.0f, max_local_uncens_sat_g = -1.0f, maj_cens_lb_g = -1.0f;
                        size_t cens_frames_g = 0;
                        for (int n : use_indices) {
                            const bool st_zero = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]);
                            const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                            const float dy = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                            const float dx = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                            const float sy = static_cast<float>(by) + dy, sx = static_cast<float>(x) + dx;
                            const int iy = static_cast<int>(std::lround(sy)), ix = static_cast<int>(std::lround(sx));
                            const float* raw_n = band_frames[static_cast<size_t>(n)].data();
                            const float sat_n = frame_sat(n);
                            double fn_w = 0.0;
                            bool frame_cens_here = false;
                            for (int oy = -2; oy <= 2; ++oy) {
                                const int yy = iy + oy;
                                if (yy < 0 || yy >= band_H) continue;
                                for (int ox = -2; ox <= 2; ++ox) {
                                    const int xx = ix + ox;
                                    if (xx < 0 || xx >= W1) continue;
                                    if (cfa6x6[(band_origin_y + yy) % 6][xx % 6] != 1u) continue;
                                    const double d2 = (yy - sy) * (yy - sy) + (xx - sx) * (xx - sx);
                                    if (d2 > 2.65) continue;
                                    const size_t n_pix = static_cast<size_t>(yy) * W1 + xx;
                                    const float v = raw_n[n_pix];
                                    if (!is_uncensored(n, n_pix, v)) {
                                        if (std::isfinite(v)) {
                                            const float lb = std::min(v, sat_n);
                                            frame_cens_here = true;
                                            maj_cens_lb_g = std::max(maj_cens_lb_g, lb);
                                            if (mw >= 0.15f) {
                                                max_cens_lb_g = std::max(max_cens_lb_g, lb);
                                                local_cens_lb_g = std::max(local_cens_lb_g, lb);
                                            }
                                        }
                                        continue;
                                    }
                                    if (mw < 0.15f) continue;
                                    max_local_uncens_sat_g = std::max(max_local_uncens_sat_g, sat_n);
                                    if (std::abs(oy) <= 1 && std::abs(ox) <= 1) {
                                        const double w = static_cast<double>(mw) * std::exp(-d2 / (2.0 * 0.45 * 0.45));
                                        const double fv = std::max(1e-10, sig0_sq + gain * std::max(0.0, static_cast<double>(v)));
                                        w1 += w; w2 += w * w; vsum += w * w * fv;
                                        fn_w += w;
                                    }
                                }
                            }
                            if (frame_cens_here) ++cens_frames_g;
                            if (fn_w > 0.0) { exp_w1 += fn_w; exp_w2 += fn_w * fn_w; }
                        }
                        if (cens_frames_g * 2 >= use_indices.size() && maj_cens_lb_g >= 0.0f && max_comp_sat <= 1.15f * maj_cens_lb_g) {
                            local_cens_lb_g = std::max(local_cens_lb_g, maj_cens_lb_g);
                        }
                        const float sd_g = (w1 > 1e-12) ? static_cast<float>(std::sqrt(vsum) / w1) : static_cast<float>(g_sd);
                        const float g_clamped = std::clamp(g_here, 0.0f, max_target_ceil);
                        const bool right_cens_g = (local_cens_lb_g >= 0.0f) &&
                            (max_local_uncens_sat_g <= 1.15f * local_cens_lb_g || g_clamped < local_cens_lb_g - 3.0f * sd_g);
                        if (w1 <= 1e-12 || right_cens_g) {
                            const float lb_g = (local_cens_lb_g >= 0.0f) ? local_cens_lb_g : max_cens_lb_g;
                            out.target_rgb[o3] = (lb_g >= 0.0f) ? std::max(g_clamped, lb_g) : g_clamped;
                            if (lb_g >= 0.0f) right_cens_rgb[o3] = 1u;
                            out.sigma_rgb[o3] = sd_g;
                            out.source_rgb[o3] = 0u;
                            out.valid_rgb[o3] = 0u;
                            continue;
                        }
                        out.target_rgb[o3] = g_clamped;
                        out.sigma_rgb[o3] = sd_g;
                        out.neff_rgb[o3] = anchor_only_fallback ? 0.0f : ((exp_w2 > 1e-24) ? static_cast<float>((exp_w1 * exp_w1) / exp_w2) : 0.0f);
                        out.tap_neff_rgb[o3] = anchor_only_fallback ? 0.0f : ((w2 > 1e-24) ? static_cast<float>((w1 * w1) / w2) : 0.0f);
                        const bool has_sub = (min_dist_w[wi * 3 + 1] <= 0.85f && cov_px > 0.05f && out.neff_rgb[o3] >= 0.80f);
                        comp_only_ok[1] = !anchor_only_fallback && mot_ok && has_sub;
                        const bool a_ok = target_anc_ok(1, g_clamped, sd_g, max_local_uncens_sat_g);
                        out.valid_rgb[o3] = static_cast<uint8_t>(comp_only_ok[1] && a_ok);
                        out.source_rgb[o3] = out.valid_rgb[o3] ? 2u : 0u;
                        continue;
                    }

                    // Channel c in {0 (R), 2 (B)}:
                    // Step A: Fit local guided affine predictor I_c ~ a_c * G_sharp + b_c over uncensored companion c-sites.
                    struct SampleC { float px, py, v, gs, w_m, sat_n; size_t f_ord; };
                    std::vector<SampleC> samps;
                    samps.reserve(48);
                    const float d_stat_c = detail::static_cfa_dist(cfa6x6, gy, x, c);
                    const float r_loc_cens = std::max(1.65f, 1.35f * d_stat_c);
                    const float r2_loc_cens = r_loc_cens * r_loc_cens;
                    float max_cens_lb = -1.0f, local_cens_lb = -1.0f, max_local_uncens_sat = -1.0f, maj_cens_lb = -1.0f;
                    size_t cens_frames_c = 0;
                    for (size_t fi = 0; fi < use_indices.size(); ++fi) {
                        const int n = use_indices[fi];
                        const bool st_zero = (n < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(n)]);
                        const float mw = st_zero ? 1.0f : detail::bilerp_clamp(band_mw[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh);
                        const float dy = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fy[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                        const float dx = st_zero ? 0.0f : (2.0f * detail::bilerp_clamp(band_fx[static_cast<size_t>(n)].data(), Hh, Wh, yh, xh));
                        const float sy = static_cast<float>(by) + dy, sx = static_cast<float>(x) + dx;
                        const int iy = static_cast<int>(std::lround(sy)), ix = static_cast<int>(std::lround(sx));
                        const float* raw_n = band_frames[static_cast<size_t>(n)].data();
                        const float sat_n = frame_sat(n);
                        bool frame_cens_here = false;
                        for (int oy = -3; oy <= 3; ++oy) {
                            const int yy = iy + oy;
                            if (yy < 0 || yy >= band_H) continue;
                            for (int ox = -3; ox <= 3; ++ox) {
                                const int xx = ix + ox;
                                if (xx < 0 || xx >= W1) continue;
                                if (cfa6x6[(band_origin_y + yy) % 6][xx % 6] != static_cast<uint8_t>(c)) continue;
                                const size_t n_pix = static_cast<size_t>(yy) * W1 + xx;
                                const float v = raw_n[n_pix];
                                const float py = static_cast<float>(yy) - sy;
                                const float px = static_cast<float>(xx) - sx;
                                const float d2 = px * px + py * py;
                                if (d2 > 10.5f) continue;
                                if (!is_uncensored(n, n_pix, v)) {
                                    if (std::isfinite(v)) {
                                        const float lb = std::min(v, sat_n);
                                        if (d2 <= r2_loc_cens) {
                                            frame_cens_here = true;
                                            maj_cens_lb = std::max(maj_cens_lb, lb);
                                        }
                                        if (mw >= 0.15f) {
                                            max_cens_lb = std::max(max_cens_lb, lb);
                                            if (d2 <= r2_loc_cens) local_cens_lb = std::max(local_cens_lb, lb);
                                        }
                                    }
                                    continue;
                                }
                                if (mw < 0.15f) continue;
                                if (d2 <= r2_loc_cens) max_local_uncens_sat = std::max(max_local_uncens_sat, sat_n);
                                const float g_at = detail::bilerp_clamp(g_sharp.data(), wh, W1, static_cast<float>(wr) + py, static_cast<float>(x) + px);
                                samps.push_back({px, py, v, g_at, mw, sat_n, fi});
                            }
                        }
                        if (frame_cens_here) ++cens_frames_c;
                    }
                    if (cens_frames_c * 2 >= use_indices.size() && maj_cens_lb >= 0.0f && max_comp_sat <= 1.15f * maj_cens_lb) {
                        local_cens_lb = std::max(local_cens_lb, maj_cens_lb);
                    }

                    // When a longer-exposure bracket clips locally while a shorter-exposure bracket remains unclipped,
                    // drop truncated flank samples from the clipped bracket so they cannot bias the HDR reconstruction downward.
                    if (local_cens_lb >= 0.0f && max_local_uncens_sat > 1.15f * local_cens_lb) {
                        std::erase_if(samps, [&](const SampleC& s) { return s.sat_n <= 1.05f * local_cens_lb; });
                    }

                    if (samps.empty()) {
                        const float lb_c = (local_cens_lb >= 0.0f) ? local_cens_lb : max_cens_lb;
                        out.target_rgb[o3] = (lb_c >= 0.0f) ? std::max(init_c[c][wi], lb_c) : init_c[c][wi];
                        if (lb_c >= 0.0f) right_cens_rgb[o3] = 1u;
                        out.sigma_rgb[o3] = static_cast<float>(g_sd);
                        out.source_rgb[o3] = 0u;
                        out.valid_rgb[o3] = 0u;
                        continue;
                    }

                    double sw = 0.0, sg = 0.0, sv = 0.0, sgg = 0.0, sgv = 0.0;
                    double gs_min_loc = 1e30, gs_max_loc = -1e30;
                    for (const auto& s : samps) {
                        const double d2 = static_cast<double>(s.px) * s.px + static_cast<double>(s.py) * s.py;
                        const double w = static_cast<double>(s.w_m) * std::exp(-0.5 * d2 / (1.35 * 1.35));
                        sw += w; sg += w * s.gs; sv += w * s.v;
                        sgg += w * s.gs * s.gs; sgv += w * s.gs * s.v;
                        gs_min_loc = std::min(gs_min_loc, static_cast<double>(s.gs));
                        gs_max_loc = std::max(gs_max_loc, static_cast<double>(s.gs));
                    }
                    double a_c = 0.0, b_c = (sw > 0.0) ? (sv / sw) : init_c[c][wi];
                    if (sw > 1e-12) {
                        const double mg = sg / sw, mv = sv / sw;
                        const double cov_gg = std::max(0.0, sgg / sw - mg * mg);
                        const double cov_gv = sgv / sw - mg * mv;
                        const double reg_g = 6.0 * std::max(1e-10, sig0_sq + gain * std::max(0.0, mg));
                        a_c = std::clamp(cov_gv / (cov_gg + reg_g), -0.5, 2.5);
                        b_c = mv - a_c * mg;
                    }
                    const double g_eval = (gs_min_loc <= gs_max_loc)
                        ? std::clamp(static_cast<double>(g_here), gs_min_loc, gs_max_loc)
                        : static_cast<double>(g_here);
                    const double guided_base = a_c * g_eval + b_c;

                    // Step B: Reconstruct residual r_s = v_s - (a_c * gs_s + b_c).
                    // - On luma step edges: bilateral step-guarded local linear keeps the exact ~1.90 px G_sharp transition width.
                    // - On thin colored ridges / strokes (e.g. R/B ink over quiet G): wide-tangent (sig_t=1.60) normal-parabola
                    //   (1, dn, dn^2) recovers the full unclipped ridge crest without Gaussian peak attenuation!
                    const double tau_bil = std::max(4.0 * g_sd, 0.25 * g_step + 1e-5);
                    double Mq[8]{}; // moments of dn^0..dn^4 and dn^0..dn^2 * res with wide-tangent ridge kernel
                    double L[3][3]{}, R3[3]{};
                    double w1 = 0.0, w2 = 0.0, vsum = 0.0, nw_res = 0.0;
                    std::vector<double> fw(use_indices.size(), 0.0);
                    float rmin = 1e30f, rmax = -1e30f;

                    for (const auto& s : samps) {
                        const double res = static_cast<double>(s.v) - (a_c * s.gs + b_c);
                        const double dn = nxi * s.px + nyi * s.py;
                        const double dt = -nyi * s.px + nxi * s.py;
                        const double sig_n = is_luma_step ? 0.46 : 0.56;
                        const double sig_t = is_luma_step ? (0.55 + 0.65 * an) : (0.55 + 1.05 * an);
                        double w = static_cast<double>(s.w_m) * std::exp(-0.5 * ((dn * dn) / (sig_n * sig_n) + (dt * dt) / (sig_t * sig_t)));
                        if (is_luma_step) {
                            const double dg = (s.gs - g_here) / tau_bil;
                            w /= (1.0 + dg * dg * dg * dg);
                        }
                        const double fv = std::max(1e-10, sig0_sq + gain * std::max(0.0, static_cast<double>(s.v)));
                        w1 += w; w2 += w * w; vsum += w * w * fv; nw_res += w * res;
                        fw[s.f_ord] += w;
                        if (dn * dn + dt * dt <= 6.5) {
                            rmin = std::min(rmin, static_cast<float>(res));
                            rmax = std::max(rmax, static_cast<float>(res));
                        }

                        L[0][0] += w; L[0][1] += w * dn; L[0][2] += w * dt;
                        L[1][1] += w * dn * dn; L[1][2] += w * dn * dt;
                        L[2][2] += w * dt * dt;
                        R3[0] += w * res; R3[1] += w * dn * res; R3[2] += w * dt * res;

                        double wr = static_cast<double>(s.w_m) * std::exp(-0.5 * ((dn * dn) / (0.57 * 0.57) + (dt * dt) / (1.60 * 1.60)));
                        for (int m = 0; m < 5; ++m) {
                            Mq[m] += wr;
                            if (m < 3) Mq[5 + m] += wr * res;
                            wr *= dn;
                        }
                    }

                    double res_est = (w1 > 1e-12) ? (nw_res / w1) : 0.0;
                    if (w1 > 1e-12) {
                        L[1][0] = L[0][1]; L[2][0] = L[0][2]; L[2][1] = L[1][2];
                        L[1][1] += 0.03 * L[0][0]; L[2][2] += 0.03 * L[0][0];
                        double sol3[3]{};
                        double lin_est = res_est;
                        if (detail::solve3x3(L, R3, sol3)) lin_est = sol3[0];

                        if (!is_luma_step && an > 0.12 && Mq[0] > 1e-6) {
                            const double a11 = Mq[2] + 0.003 * Mq[0], a22 = Mq[4] + 0.009 * Mq[0];
                            const double v0 = a11 * a22 - Mq[3] * Mq[3];
                            const double v1 = Mq[2] * Mq[3] - Mq[1] * a22;
                            const double v2 = Mq[1] * Mq[3] - Mq[2] * a11;
                            const double det = Mq[0] * v0 + Mq[1] * v1 + Mq[2] * v2;
                            if (det > 1e-15) {
                                const double val_q = (v0 * Mq[5] + v1 * Mq[6] + v2 * Mq[7]) / det;
                                const double span = (rmin <= rmax) ? static_cast<double>(rmax - rmin) : 0.05;
                                // Allow full quadratic crest recovery (up to +0.85 * span above flank samples!)
                                const double quad_est = std::clamp(val_q, static_cast<double>(rmin) - 0.85 * span, static_cast<double>(rmax) + 0.85 * span);
                                const double q_conf = std::clamp((det / (Mq[0] * Mq[0] * Mq[0]) - 0.0004) / 0.0035, 0.0, 1.0) *
                                                      std::clamp((an - 0.12) / 0.35, 0.0, 1.0);
                                res_est = lin_est + q_conf * (quad_est - lin_est);
                            } else {
                                res_est = lin_est;
                            }
                        } else {
                            double est_iso = lin_est;
                            if (!is_luma_step && samps.size() >= 6) {
                                double A4[4][4]{}, B4[4]{}, sum_wp = 0.0, sum_r2 = 0.0, sum_r4 = 0.0;
                                double in_s = 0.0, in_w = 0.0, out_s = 0.0, out_w = 0.0;
                                for (const auto& s : samps) {
                                    const double res = static_cast<double>(s.v) - (a_c * s.gs + b_c);
                                    const double r2 = static_cast<double>(s.px) * s.px + static_cast<double>(s.py) * s.py;
                                    if (r2 > 6.5) continue;
                                    const double wp = static_cast<double>(s.w_m) * std::exp(-0.5 * r2 / (0.90 * 0.90));
                                    const double phi[4] = {1.0, static_cast<double>(s.px), static_cast<double>(s.py), r2};
                                    for (int j = 0; j < 4; ++j) {
                                        B4[j] += wp * phi[j] * res;
                                        for (int k = j; k < 4; ++k) A4[j][k] += wp * phi[j] * phi[k];
                                    }
                                    sum_wp += wp; sum_r2 += wp * r2; sum_r4 += wp * r2 * r2;
                                    if (r2 <= 0.85) { in_s += wp * res; in_w += wp; }
                                    else if (r2 >= 1.50) { out_s += wp * res; out_w += wp; }
                                }
                                if (sum_wp > 1e-8 && in_w > 1e-6 && out_w > 1e-6) {
                                    const double mean_r2 = sum_r2 / sum_wp;
                                    const double var_r2 = sum_r4 / sum_wp - mean_r2 * mean_r2;
                                    const double rad_drop = (in_s / in_w) - (out_s / out_w);
                                    if (var_r2 > 0.06 && std::abs(rad_drop) > 4.0 * g_sd) {
                                        for (int j = 0; j < 4; ++j)
                                            for (int k = 0; k < j; ++k) A4[j][k] = A4[k][j];
                                        A4[1][1] += 0.025 * A4[0][0];
                                        A4[2][2] += 0.025 * A4[0][0];
                                        A4[3][3] += 0.045 * A4[0][0];
                                        double M[4][5]{};
                                        for (int j = 0; j < 4; ++j) {
                                            for (int k = 0; k < 4; ++k) M[j][k] = A4[j][k];
                                            M[j][4] = B4[j];
                                        }
                                        bool ok4 = true;
                                        for (int p = 0; p < 4; ++p) {
                                            int piv = p;
                                            for (int j = p + 1; j < 4; ++j)
                                                if (std::abs(M[j][p]) > std::abs(M[piv][p])) piv = j;
                                            if (std::abs(M[piv][p]) < 1e-14) { ok4 = false; break; }
                                            if (piv != p) for (int k = p; k < 5; ++k) std::swap(M[p][k], M[piv][k]);
                                            const double inv_p = 1.0 / M[p][p];
                                            for (int k = p; k < 5; ++k) M[p][k] *= inv_p;
                                            for (int j = 0; j < 4; ++j) {
                                                if (j == p) continue;
                                                const double f = M[j][p];
                                                for (int k = p; k < 5; ++k) M[j][k] -= f * M[p][k];
                                            }
                                        }
                                        if (ok4 && rad_drop * M[3][4] < 0.0) {
                                            est_iso = M[0][4];
                                            is_2d_point_peak[c] = true;
                                        }
                                    }
                                }
                            }
                            if (rmin <= rmax) {
                                const double span = static_cast<double>(rmax - rmin);
                                const double pad = is_2d_point_peak[c] ? 0.55 : 0.08;
                                res_est = std::clamp(est_iso, static_cast<double>(rmin) - pad * span, static_cast<double>(rmax) + pad * span);
                            } else {
                                res_est = est_iso;
                            }
                        }
                    }

                    double exp_w1 = 0.0, exp_w2 = 0.0;
                    for (double u : fw) { exp_w1 += u; exp_w2 += u * u; }
                    const float pred_c = static_cast<float>(std::clamp(guided_base + res_est, 0.0, static_cast<double>(max_target_ceil)));
                    const float sd_c = (w1 > 1e-12) ? static_cast<float>(std::sqrt(vsum) / w1) : static_cast<float>(g_sd);
                    const bool right_cens_c = (local_cens_lb >= 0.0f) &&
                        (max_local_uncens_sat <= 1.15f * local_cens_lb || pred_c < local_cens_lb - 3.0f * sd_c);
                    if (right_cens_c) {
                        out.target_rgb[o3] = std::max(pred_c, local_cens_lb);
                        right_cens_rgb[o3] = 1u;
                        out.sigma_rgb[o3] = sd_c;
                        out.source_rgb[o3] = 0u;
                        out.valid_rgb[o3] = 0u;
                    } else {
                        out.target_rgb[o3] = pred_c;
                        out.sigma_rgb[o3] = sd_c;
                        out.neff_rgb[o3] = anchor_only_fallback ? 0.0f : ((exp_w2 > 1e-24) ? static_cast<float>((exp_w1 * exp_w1) / exp_w2) : 0.0f);
                        out.tap_neff_rgb[o3] = anchor_only_fallback ? 0.0f : ((w2 > 1e-24) ? static_cast<float>((w1 * w1) / w2) : 0.0f);
                        const bool has_sub = (min_dist_w[wi * 3 + c] <= std::max(0.98f, 0.88f * d_stat_c) && cov_px > 0.05f && out.neff_rgb[o3] >= 0.80f);
                        comp_only_ok[c] = !anchor_only_fallback && mot_ok && has_sub;
                        const bool a_ok = target_anc_ok(c, pred_c, sd_c, max_local_uncens_sat);
                        out.valid_rgb[o3] = static_cast<uint8_t>(comp_only_ok[c] && a_ok);
                        out.source_rgb[o3] = out.valid_rgb[o3] ? 2u : 0u;
                    }
                }

                // Blend companion-only nj_col opponent-carrier solution on non-step, non-colocated oscillatory chromatic textures
                if (!comp_opp_conf.empty() && !is_luma_step &&
                    !(is_2d_point_peak[0] || is_2d_point_peak[1] || is_2d_point_peak[2]) &&
                    !(has_coloc[wi * 3] && has_coloc[wi * 3 + 1] && has_coloc[wi * 3 + 2])) {
                    const double dm = comp_opp_conf[wi];
                    const double w_opp = std::clamp((dm - 2.2 * g_sd) / (5.5 * g_sd + 0.004), 0.0, 1.0) *
                                         (1.0 - 0.85 * std::clamp((static_cast<double>(ax_comp.conf[wi]) - 0.45) / 0.35, 0.0, 1.0));
                    if (w_opp > 0.01) {
                        for (int c = 0; c < 3; ++c) {
                            const size_t o3 = ci * 3 + c;
                            if (!has_coloc[wi * 3 + c] && comp_only_ok[c]) {
                                out.target_rgb[o3] = static_cast<float>((1.0 - w_opp) * out.target_rgb[o3] + w_opp * comp_opp_rgb[wi * 3 + c]);
                            }
                        }
                    }
                }
            }
        }
    });

    // Pass 3: Certified narrowband 1x neutral carrier completion (supports both full-frame and striped bands)
    if (spectral_plan_1x && (spectral_plan_1x->certified() || spectral_plan_1x->directional()) &&
        W1 == spectral_plan_1x->w && band_origin_y + core_y0 >= 0 && band_origin_y + core_y0 + core_h <= spectral_plan_1x->h) {
        nj_phase::apply_1x(out.target_rgb.data(), *spectral_plan_1x, band_origin_y + core_y0, core_h);
    }

    // Pass 4: Companion-only quadratic-reproducing camera-colour manifold + raw R/B detector-site peak recovery
    if (use_indices.size() >= 8 && core_h >= 24 && W1 >= 24) {
        bool is_bayer_hq = true;
        for (int ry = 0; ry < 6 && is_bayer_hq; ++ry)
            for (int rx = 0; rx < 6; ++rx)
                if (cfa6x6[ry][rx] != cfa6x6[ry & 1][rx & 1]) { is_bayer_hq = false; break; }
        std::vector<int> comp_only_indices;
        comp_only_indices.reserve(use_indices.size());
        bool any_st_zero_comp = false;
        for (int idx : use_indices) {
            if (idx > 0 && idx < static_cast<int>(band_frames.size())) {
                comp_only_indices.push_back(idx);
                if (idx < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(idx)] != 0u) {
                    any_st_zero_comp = true;
                }
            }
        }
        if (is_bayer_hq && comp_only_indices.size() >= 8) {
            std::vector<std::pair<size_t, float>> saved_cens;
            for (size_t i = 0; i < right_cens_rgb.size(); ++i) {
                if (right_cens_rgb[i]) saved_cens.emplace_back(i, out.target_rgb[i]);
            }
            std::vector<std::vector<float>> st_fy, st_fx, st_mw;
            if (any_st_zero_comp) {
                st_fy.resize(band_frames.size());
                st_fx.resize(band_frames.size());
                st_mw.resize(band_frames.size());
                for (int idx : comp_only_indices) {
                    const bool stz = (idx < static_cast<int>(is_static_zero.size()) && is_static_zero[static_cast<size_t>(idx)] != 0u);
                    if (!stz) {
                        if (static_cast<size_t>(idx) < band_fy.size()) st_fy[static_cast<size_t>(idx)] = band_fy[static_cast<size_t>(idx)];
                        if (static_cast<size_t>(idx) < band_fx.size()) st_fx[static_cast<size_t>(idx)] = band_fx[static_cast<size_t>(idx)];
                        if (static_cast<size_t>(idx) < band_mw.size()) st_mw[static_cast<size_t>(idx)] = band_mw[static_cast<size_t>(idx)];
                    }
                }
            }
            (void)heraw_hq_manifold::run_hq_manifold_and_rb_peaks(
                out.target_rgb.data(), core_h, W1, 1,
                band_H, W1, band_origin_y, cfa6x6,
                band_frames,
                any_st_zero_comp ? st_fy : band_fy,
                any_st_zero_comp ? st_fx : band_fx,
                any_st_zero_comp ? st_mw : band_mw,
                &comp_only_indices, nullptr, band_raw_censored,
                frame_sat_lims, sat_lim, nullptr,
                nullptr, nullptr,
                0.0f, 0.0f, 0.0f, 0.0f,
                core_y0, core_h, 0, W1, n_threads);
            for (const auto& [idx3, v_cens] : saved_cens) {
                out.target_rgb[idx3] = std::max(out.target_rgb[idx3], v_cens);
            }
        }
    }

    if (!anchor_only_fallback && band_anchor_raw) {
        bool is_bayer_rgb = true;
        for (int ry = 0; ry < 6 && is_bayer_rgb; ++ry)
            for (int rx = 0; rx < 6; ++rx)
                if (cfa6x6[ry][rx] != cfa6x6[ry & 1][rx & 1]) { is_bayer_rgb = false; break; }
        std::vector<float> rgb_res(cn, 0.0f);
        std::vector<uint8_t> rgb_res_ok(cn, 0u);
        for (int r = 0; r < core_h; ++r) {
            const int by = core_y0 + r;
            const int gy = band_origin_y + by;
            const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
            for (int x = 0; x < W1; ++x) {
                const size_t ci = static_cast<size_t>(r) * W1 + x;
                const size_t bi = static_cast<size_t>(by) * W1 + x;
                const int c_site = cfa6x6[gy % 6][x % 6];
                const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                const float mot = band_motion_half ? detail::bilerp_clamp(band_motion_half, Hh, Wh, yh, xh) : 0.0f;
                const bool mot_ok = (motion_limit == 0.0f) ? (mot <= 0.0f) : (mot < motion_limit);
                const float raw0 = band_anchor_raw[bi];
                const float pred0 = out.target_rgb[ci * 3 + c_site];
                if (mot_ok && std::isfinite(raw0) && std::isfinite(pred0) && out.neff_rgb[ci * 3 + c_site] >= 0.80f) {
                    rgb_res[ci] = raw0 - pred0;
                    rgb_res_ok[ci] = 1u;
                }
            }
        }
        run_rows(core_h, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const int by = core_y0 + r;
                const int gy = band_origin_y + by;
                for (int x = 0; x < W1; ++x) {
                    const size_t ci = static_cast<size_t>(r) * W1 + x;
                    if (out.anchor_uncens_1x[ci] == 0u || !rgb_res_ok[ci]) continue;
                    const size_t bi = static_cast<size_t>(by) * W1 + x;
                    const int c_site = cfa6x6[gy % 6][x % 6];
                    const float raw0 = band_anchor_raw[bi];
                    const float pred0 = out.target_rgb[ci * 3 + c_site];
                    const float sd_comp = out.sigma_rgb[ci * 3 + c_site];
                    const float sd0 = std::sqrt(std::max(1e-10f,
                        static_cast<float>(sig0_sq + gain * std::max(0.0f, pred0))));
                    const float anc_var = static_cast<float>(anc_read_var + anc_shot_gain * std::max(0.0f, pred0));
                    const float sd_innov = std::sqrt(std::max(1e-10f, anc_var + sd_comp * sd_comp));
                    const float res0 = rgb_res[ci];
                    if (!(res0 > 4.05f * sd_innov)) continue;
                    const float med0 = local_same_color_median(band_anchor_raw, by, x, c_site);
                    if (!(raw0 - med0 > 3.70f * sd0)) continue;
                    float nb_res[8];
                    int nbc = 0;
                    if (is_bayer_rgb) {
                        for (int jr = -1; jr <= 1; ++jr) {
                            const int rr = r + 2 * jr;
                            if (rr < 0 || rr >= core_h) continue;
                            for (int jc = -1; jc <= 1; ++jc) {
                                if (jr == 0 && jc == 0) continue;
                                const int xx = x + 2 * jc;
                                if (xx < 0 || xx >= W1) continue;
                                const size_t nci = static_cast<size_t>(rr) * W1 + xx;
                                if (rgb_res_ok[nci] && nbc < 8) nb_res[nbc++] = rgb_res[nci];
                            }
                        }
                    } else {
                        for (int dy = -2; dy <= 2; ++dy) {
                            const int rr = r + dy;
                            if (rr < 0 || rr >= core_h) continue;
                            for (int dx = -2; dx <= 2; ++dx) {
                                if (dy == 0 && dx == 0) continue;
                                const int xx = x + dx;
                                if (xx < 0 || xx >= W1) continue;
                                if (cfa6x6[(band_origin_y + core_y0 + rr) % 6][xx % 6] != static_cast<uint8_t>(c_site)) continue;
                                const size_t nci = static_cast<size_t>(rr) * W1 + xx;
                                if (rgb_res_ok[nci] && nbc < 8) nb_res[nbc++] = rgb_res[nci];
                            }
                        }
                    }
                    if (nbc >= 3) {
                        for (int i = 1; i < nbc; ++i) {
                            const float kv = nb_res[i];
                            int j = i - 1;
                            while (j >= 0 && kv < nb_res[j]) {
                                nb_res[j + 1] = nb_res[j];
                                --j;
                            }
                            nb_res[j + 1] = kv;
                        }
                        const float med_nb_res = nb_res[nbc / 2];
                        const float sec_nb_res = nb_res[nbc - 2];
                        if (!(res0 - med_nb_res > 3.90f * sd0 && sec_nb_res < 0.48f * res0)) continue;
                    }
                    const float yh = (static_cast<float>(by) + 0.5f) * 0.5f - 0.5f;
                    const float xh = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                    if (is_corroborated_by_companion(by, x, c_site, raw0, yh, xh)) continue;
                    out.anchor_uncens_1x[ci] = 0u;
                    for (int c = 0; c < 3; ++c) {
                        out.valid_rgb[ci * 3 + c] = 0u;
                        out.source_rgb[ci * 3 + c] = 0u;
                    }
                }
            }
        });
    }

    return out;
}

struct Dataset1xConfig {
    DatasetMode mode = DatasetMode::RGB_1X;
    FormatFlags formats{true, false, false, false};
    int tile_raw_size = 128;
    size_t max_tiles = 128;
    float min_conf = 0.75f;
    float motion_threshold = 0.04f;
    int roi_y0 = 0;
    int roi_x0 = 0;
    int roi_h = -1;
    int roi_w = -1;
    int crop_origin_y = 0;
    int crop_origin_x = 0;
    int sensor_origin_y = -1;
    int sensor_origin_x = -1;
    int active_area_top = 0;
    int active_area_left = 0;
    int cfa_shift_y = 0;
    int cfa_shift_x = 0;
    int anchor_input_index = 0;
    std::string anchor_source_file;
    std::vector<float> exposure_ratios;
    int sample_format = 1;
    float nominal_white_level = 1.0f;
    std::string saturation_status = "bounded_sensor_integer";
    std::string camera;
    std::vector<std::string> frame_paths;
    std::vector<FrameShiftCert> shift_certs;
    bool is_bayer_g2_sealed = false;
    bool periodic_ambiguous = false;
    bool motion_rescued = false;
};

struct TileCandidate1x {
    int x = 0, y = 0;
    double cfa_cov_mean = 0.0;
    double direct_frac = 0.0;
    double subpixel_quad_mean = 0.0;
    double max_motion = 0.0;
    double texture_score = 0.0;
    std::array<double, 3> double_fold_inner_fraction_rgb{0.0, 0.0, 0.0};
    std::vector<float> raw1x;
    std::vector<uint8_t> anchor_uncens_1x;
    std::vector<float> clean_raw1x;
    std::vector<float> target_rgb;
    std::vector<float> sigma_rgb;
    std::vector<uint8_t> valid_rgb;
    std::vector<uint8_t> source_rgb;
    std::vector<float> neff_rgb;
    std::vector<float> tap_neff_rgb;
    std::vector<float> mindist_rgb;
    std::vector<float> n_eff_min_fold_rgb;
    std::vector<uint8_t> double_fold_support;
    std::vector<float> fold_diff_rgb;
    std::vector<float> local_motion_weight_rgb;
    std::vector<float> target_cfa;
    std::vector<float> sigma_cfa;
    std::vector<uint8_t> valid_cfa;
    std::vector<float> neff_cfa;
};

class Dataset1xSession {
public:
    Dataset1xConfig cfg;
    ExposureRoster roster;
    uint8_t cfa6x6[6][6]{};
    int H1 = 0, W1 = 0;
    size_t rej_motion = 0, rej_coverage = 0, rej_periodic_or_twofold = 0, rej_nonfinite = 0, rej_duplicates = 0, rej_cap = 0;
    std::vector<TileCandidate1x> eligible_tiles;
    bool use_spatial_bins = false;
    int grid_ny = 1, grid_nx = 1, bin_ny = 1, bin_nx = 1;
    std::vector<uint8_t> bin_has;
    std::vector<TileCandidate1x> spatial_bins;
    std::vector<TileCandidate1x> backfill_pool;

    void init(const Dataset1xConfig& c, const ExposureRoster& r, const uint8_t (&cfa)[6][6], int h1, int w1) {
        cfg = c;
        roster = r;
        std::memcpy(cfa6x6, cfa, sizeof(cfa6x6));
        H1 = h1;
        W1 = w1;
        const int t = std::max(2, cfg.tile_raw_size);
        const int eff_H = (cfg.roi_h > 0) ? cfg.roi_h : H1;
        const int eff_W = (cfg.roi_w > 0) ? cfg.roi_w : W1;
        grid_ny = std::max(1, eff_H / t);
        grid_nx = std::max(1, eff_W / t);
        const size_t total_grid = static_cast<size_t>(grid_ny) * static_cast<size_t>(grid_nx);
        if (cfg.max_tiles > 0 && total_grid > cfg.max_tiles) {
            use_spatial_bins = true;
            const double target_ar = static_cast<double>(grid_ny) / static_cast<double>(grid_nx);
            const int base_ny = std::clamp(
                static_cast<int>(std::lround(std::sqrt(static_cast<double>(cfg.max_tiles) * target_ar))),
                1, std::min(grid_ny, static_cast<int>(cfg.max_tiles)));
            int best_ny = base_ny, best_nx = std::clamp(static_cast<int>(cfg.max_tiles / static_cast<size_t>(base_ny)), 1, grid_nx);
            for (int cy = std::max(1, base_ny - 3); cy <= std::min(grid_ny, base_ny + 3); ++cy) {
                const int cx = std::clamp(static_cast<int>(cfg.max_tiles / static_cast<size_t>(cy)), 1, grid_nx);
                if (static_cast<size_t>(cy) * static_cast<size_t>(cx) <= cfg.max_tiles &&
                    static_cast<size_t>(cy) * static_cast<size_t>(cx) > static_cast<size_t>(best_ny) * static_cast<size_t>(best_nx)) {
                    best_ny = cy;
                    best_nx = cx;
                }
            }
            bin_ny = best_ny;
            bin_nx = best_nx;
            const size_t nb = static_cast<size_t>(bin_ny) * static_cast<size_t>(bin_nx);
            bin_has.assign(nb, 0u);
            spatial_bins.resize(nb);
            backfill_pool.clear();
        } else {
            use_spatial_bins = false;
        }
    }

    void record_candidate_tile(TileCandidate1x&& tc) {
        if (!use_spatial_bins) {
            eligible_tiles.push_back(std::move(tc));
            return;
        }
        const int t = std::max(2, cfg.tile_raw_size);
        const int gy_idx = std::clamp(tc.y / t, 0, grid_ny - 1);
        const int gx_idx = std::clamp(tc.x / t, 0, grid_nx - 1);
        const int bi_y = std::min(bin_ny - 1, (gy_idx * bin_ny) / grid_ny);
        const int bi_x = std::min(bin_nx - 1, (gx_idx * bin_nx) / grid_nx);
        const size_t bidx = static_cast<size_t>(bi_y) * static_cast<size_t>(bin_nx) + static_cast<size_t>(bi_x);
        if (!bin_has[bidx]) {
            spatial_bins[bidx] = std::move(tc);
            bin_has[bidx] = 1u;
            return;
        }
        if (tc.texture_score > spatial_bins[bidx].texture_score) {
            std::swap(tc, spatial_bins[bidx]);
        }
        const size_t bf_cap = std::max<size_t>(16, cfg.max_tiles / 2);
        if (backfill_pool.size() < bf_cap) {
            backfill_pool.push_back(std::move(tc));
        } else {
            size_t min_i = 0;
            for (size_t i = 1; i < backfill_pool.size(); ++i) {
                if (backfill_pool[i].texture_score < backfill_pool[min_i].texture_score) min_i = i;
            }
            if (tc.texture_score > backfill_pool[min_i].texture_score) {
                backfill_pool[min_i] = std::move(tc);
            }
            ++rej_cap;
        }
    }

    void ingest_band(
        int core_y0, int core_y1,
        const float* band_anchor_raw, // [core_h * W1] pure uncleaned black/white-calibrated anchor RAW
        const float* band_quad_phase_half, // [(core_h/2) * (W1/2)] optional legacy quad phase for telemetry
        const float* band_motion_half,     // [(core_h/2) * (W1/2)]
        int band_W_half,
        const ReconstructedBand1x& rec
    ) {
        const int t = cfg.tile_raw_size;
        const int core_h = core_y1 - core_y0;
        if (t < 2 || core_h < t || W1 < t) return;

        const int ry_beg = std::max(0, cfg.roi_y0);
        const int ry_end = (cfg.roi_h > 0) ? std::min(H1, ry_beg + cfg.roi_h) : H1;
        const int rx_beg = std::max(0, cfg.roi_x0);
        const int rx_end = (cfg.roi_w > 0) ? std::min(W1, rx_beg + cfg.roi_w) : W1;
        int first_gy = ry_beg;
        if (first_gy < core_y0) first_gy += ((core_y0 - first_gy + t - 1) / t) * t;
        if (first_gy + t > core_y1 || first_gy + t > ry_end || rx_beg + t > rx_end) return;

        // Duplicate-only bursts: reject at any positive confidence threshold
        if (!roster.reference_excluded && cfg.min_conf > 0.0f) {
            for (int gy = first_gy; gy + t <= core_y1 && gy + t <= ry_end; gy += t) {
                for (int tx = rx_beg; tx + t <= rx_end; tx += t) ++rej_duplicates;
            }
            return;
        }

        bool ignore_anchor_mot = (cfg.mode == DatasetMode::CFA_1X && !roster.comp_indices.empty());
        if (ignore_anchor_mot) {
            for (int idx : roster.comp_indices) {
                if (idx >= static_cast<int>(roster.is_static_zero.size()) || !roster.is_static_zero[static_cast<size_t>(idx)]) {
                    ignore_anchor_mot = false;
                    break;
                }
            }
        }

        for (int gy = first_gy; gy + t <= core_y1 && gy + t <= ry_end; gy += t) {
            const int ty = gy - core_y0;
            for (int tx = rx_beg; tx + t <= rx_end; tx += t) {
                double max_mot = 0.0, max_mot_all = 0.0, quad_sum = 0.0;
                size_t h_cnt = 0, mot_in_cnt = 0;
                bool finite_ok = true;
                const int Hh_full = H1 / 2, Wh_full = W1 / 2;
                const int b_rim = (std::min(Hh_full, Wh_full) >= 48) ? std::min(5, std::min(Hh_full, Wh_full) / 16) : 0;
                const int hy_off = core_y0 / 2;
                const int hy_end = std::min(core_h / 2, (ty + t + 1) / 2);
                const int hx_end = std::min(band_W_half, (tx + t + 1) / 2);
                for (int hy = ty / 2; hy < hy_end && finite_ok; ++hy) {
                    const int full_hy = hy_off + hy;
                    for (int hx = tx / 2; hx < hx_end; ++hx) {
                        const size_t hi = static_cast<size_t>(hy) * band_W_half + hx;
                        const double m = (!ignore_anchor_mot && band_motion_half) ? band_motion_half[hi] : 0.0;
                        const double q = band_quad_phase_half ? band_quad_phase_half[hi] : 0.0;
                        if (!std::isfinite(m) || m < 0.0 || !std::isfinite(q)) { finite_ok = false; break; }
                        max_mot_all = std::max(max_mot_all, m);
                        if (full_hy >= b_rim && full_hy < Hh_full - b_rim && hx >= b_rim && hx < Wh_full - b_rim) {
                            max_mot = std::max(max_mot, m);
                            ++mot_in_cnt;
                        }
                        quad_sum += q;
                        ++h_cnt;
                    }
                }
                if (mot_in_cnt == 0) max_mot = max_mot_all;
                if (!finite_ok) { ++rej_nonfinite; continue; }

                const bool has_v3_folds = (cfg.mode == DatasetMode::RGB_1X &&
                    rec.double_fold_support.size() == static_cast<size_t>(core_h) * static_cast<size_t>(W1) * 3u);
                std::array<double, 3> df_inner_frac{0.0, 0.0, 0.0};
                if (has_v3_folds) {
                    const int b_in = std::min(4, t / 8);
                    const size_t in_cnt = static_cast<size_t>(std::max(1, t - 2 * b_in)) * static_cast<size_t>(std::max(1, t - 2 * b_in));
                    for (int r = b_in; r < t - b_in; ++r) {
                        const size_t roff = (static_cast<size_t>(ty + r) * static_cast<size_t>(W1) + static_cast<size_t>(tx)) * 3u;
                        for (int c = b_in; c < t - b_in; ++c) {
                            for (int k = 0; k < 3; ++k) {
                                df_inner_frac[static_cast<size_t>(k)] += static_cast<double>(rec.double_fold_support[roff + static_cast<size_t>(c) * 3u + static_cast<size_t>(k)] != 0u);
                            }
                        }
                    }
                    for (int k = 0; k < 3; ++k) df_inner_frac[static_cast<size_t>(k)] /= static_cast<double>(in_cnt);
                }
                const double min_df_frac = std::min({df_inner_frac[0], df_inner_frac[1], df_inner_frac[2]});
                const bool mot_pass = (cfg.motion_threshold == 0.0f) ? (max_mot <= 0.0) : (max_mot < cfg.motion_threshold);
                if (cfg.motion_threshold == 0.0f && !mot_pass) { ++rej_motion; continue; }
                if (cfg.mode == DatasetMode::RGB_1X && cfg.min_conf > 0.0f && cfg.periodic_ambiguous) {
                    ++rej_periodic_or_twofold;
                    continue;
                }
                const bool rescued_tile_ok = (cfg.mode == DatasetMode::RGB_1X &&
                    cfg.motion_threshold > 0.0f && !cfg.periodic_ambiguous && has_v3_folds &&
                    roster.comp_indices.size() >= 4u && min_df_frac >= static_cast<double>(cfg.min_conf));
                if (!mot_pass && !rescued_tile_ok) {
                    if (cfg.motion_rescued && has_v3_folds && cfg.min_conf > 0.0f) ++rej_periodic_or_twofold;
                    else ++rej_motion;
                    continue;
                }
                if (has_v3_folds && cfg.min_conf > 0.0f && roster.comp_indices.size() >= 4u) {
                    if (cfg.motion_rescued && min_df_frac < static_cast<double>(cfg.min_conf)) {
                        ++rej_periodic_or_twofold;
                        continue;
                    }
                    if (min_df_frac <= 0.0) {
                        ++rej_periodic_or_twofold;
                        continue;
                    }
                }

                double cov_sum = 0.0, direct_cnt = 0.0, tex_sum = 0.0;
                const size_t t_pix = static_cast<size_t>(t) * static_cast<size_t>(t);
                for (int r = 0; r < t; ++r) {
                    const size_t row_off = static_cast<size_t>(ty + r) * W1 + tx;
                    for (int c = 0; c < t; ++c) {
                        const float rv = band_anchor_raw[row_off + c];
                        if (!std::isfinite(rv)) { finite_ok = false; break; }
                        cov_sum += rec.cfa_cov_1x[row_off + c];
                        if (c >= 2) {
                            const double dv = rv - band_anchor_raw[row_off + c - 2];
                            tex_sum += dv * dv;
                        }
                        if (cfg.mode == DatasetMode::RGB_1X) {
                            int d3 = 0;
                            for (int k = 0; k < 3; ++k) {
                                const float tv = rec.target_rgb[(row_off + c) * 3 + k];
                                const float sv = rec.sigma_rgb[(row_off + c) * 3 + k];
                                if (!std::isfinite(tv) || !std::isfinite(sv) || sv < 0.0f) finite_ok = false;
                                if (rec.source_rgb[(row_off + c) * 3 + k] == 3u) ++d3;
                            }
                            if (d3 == 3) direct_cnt += 1.0;
                        } else {
                            const float tv = rec.target_cfa[row_off + c];
                            const float sv = rec.sigma_cfa[row_off + c];
                            if (!std::isfinite(tv) || !std::isfinite(sv) || sv < 0.0f) finite_ok = false;
                            if (rec.valid_cfa[row_off + c]) direct_cnt += 1.0;
                        }
                    }
                    if (!finite_ok) break;
                }
                if (!finite_ok) { ++rej_nonfinite; continue; }

                const double cov_mean = cov_sum / static_cast<double>(t_pix);
                if (!rescued_tile_ok && cov_mean < static_cast<double>(cfg.min_conf)) {
                    ++rej_coverage;
                    continue;
                }

                TileCandidate1x tc;
                tc.x = tx - rx_beg;
                tc.y = gy - ry_beg;
                tc.cfa_cov_mean = cov_mean;
                tc.direct_frac = direct_cnt / static_cast<double>(t_pix);
                tc.subpixel_quad_mean = h_cnt ? (quad_sum / h_cnt) : 0.0;
                tc.max_motion = max_mot;
                tc.texture_score = tex_sum / static_cast<double>(t_pix);
                tc.double_fold_inner_fraction_rgb = df_inner_frac;

                tc.raw1x.resize(t_pix);
                tc.anchor_uncens_1x.assign(t_pix, 1u);
                for (int r = 0; r < t; ++r) {
                    std::copy_n(band_anchor_raw + static_cast<size_t>(ty + r) * W1 + tx, t,
                                tc.raw1x.data() + static_cast<size_t>(r) * t);
                    if (!rec.anchor_uncens_1x.empty()) {
                        std::copy_n(rec.anchor_uncens_1x.data() + static_cast<size_t>(ty + r) * W1 + tx, t,
                                    tc.anchor_uncens_1x.data() + static_cast<size_t>(r) * t);
                    }
                }

                if (cfg.mode == DatasetMode::RGB_1X) {
                    tc.clean_raw1x.resize(t_pix);
                    tc.target_rgb.resize(t_pix * 3);
                    tc.sigma_rgb.resize(t_pix * 3);
                    tc.valid_rgb.resize(t_pix * 3);
                    tc.source_rgb.resize(t_pix * 3);
                    tc.neff_rgb.resize(t_pix * 3);
                    tc.tap_neff_rgb.resize(t_pix * 3);
                    tc.mindist_rgb.resize(t_pix * 3);
                    tc.n_eff_min_fold_rgb.assign(t_pix * 3, 0.0f);
                    tc.double_fold_support.assign(t_pix * 3, cfg.periodic_ambiguous ? 0u : 1u);
                    tc.fold_diff_rgb.assign(t_pix * 3, 0.0f);
                    tc.local_motion_weight_rgb.assign(t_pix * 3, 0.0f);
                    const size_t full_3 = static_cast<size_t>(core_h) * static_cast<size_t>(W1) * 3u;
                    for (int r = 0; r < t; ++r) {
                        const size_t s_off = (static_cast<size_t>(ty + r) * W1 + tx) * 3;
                        const size_t d_off = static_cast<size_t>(r) * t * 3;
                        std::copy_n(rec.target_rgb.data() + s_off, t * 3, tc.target_rgb.data() + d_off);
                        std::copy_n(rec.sigma_rgb.data() + s_off, t * 3, tc.sigma_rgb.data() + d_off);
                        std::copy_n(rec.valid_rgb.data() + s_off, t * 3, tc.valid_rgb.data() + d_off);
                        std::copy_n(rec.source_rgb.data() + s_off, t * 3, tc.source_rgb.data() + d_off);
                        std::copy_n(rec.neff_rgb.data() + s_off, t * 3, tc.neff_rgb.data() + d_off);
                        std::copy_n(rec.tap_neff_rgb.data() + s_off, t * 3, tc.tap_neff_rgb.data() + d_off);
                        std::copy_n(rec.mindist_rgb.data() + s_off, t * 3, tc.mindist_rgb.data() + d_off);
                        if (rec.n_eff_min_fold_rgb.size() == full_3) {
                            std::copy_n(rec.n_eff_min_fold_rgb.data() + s_off, t * 3, tc.n_eff_min_fold_rgb.data() + d_off);
                        }
                        if (rec.double_fold_support.size() == full_3) {
                            std::copy_n(rec.double_fold_support.data() + s_off, t * 3, tc.double_fold_support.data() + d_off);
                        }
                        if (rec.fold_diff_rgb.size() == full_3) {
                            std::copy_n(rec.fold_diff_rgb.data() + s_off, t * 3, tc.fold_diff_rgb.data() + d_off);
                        }
                        if (rec.local_motion_weight_rgb.size() == full_3) {
                            std::copy_n(rec.local_motion_weight_rgb.data() + s_off, t * 3, tc.local_motion_weight_rgb.data() + d_off);
                        }
                        for (int c = 0; c < t; ++c) {
                            const int ch_site = cfa6x6[(gy + r) % 6][(tx + c) % 6];
                            tc.clean_raw1x[static_cast<size_t>(r) * t + c] = tc.target_rgb[d_off + c * 3 + ch_site];
                        }
                    }
                    if (cfg.min_conf > 0.0f && roster.comp_indices.size() >= 4u && has_v3_folds) {
                        for (size_t k = 0; k < t_pix * 3; ++k) {
                            if (!tc.double_fold_support[k]) tc.valid_rgb[k] = 0u;
                        }
                    }
                } else {
                    tc.target_cfa.resize(t_pix);
                    tc.sigma_cfa.resize(t_pix);
                    tc.valid_cfa.resize(t_pix);
                    tc.neff_cfa.resize(t_pix);
                    for (int r = 0; r < t; ++r) {
                        const size_t s_off = static_cast<size_t>(ty + r) * W1 + tx;
                        const size_t d_off = static_cast<size_t>(r) * t;
                        std::copy_n(rec.target_cfa.data() + s_off, t, tc.target_cfa.data() + d_off);
                        std::copy_n(rec.sigma_cfa.data() + s_off, t, tc.sigma_cfa.data() + d_off);
                        std::copy_n(rec.valid_cfa.data() + s_off, t, tc.valid_cfa.data() + d_off);
                        std::copy_n(rec.neff_cfa.data() + s_off, t, tc.neff_cfa.data() + d_off);
                    }
                }

                record_candidate_tile(std::move(tc));
            }
        }
    }

    heraw_optics::DatasetReport finalize(const std::string& directory) {
        namespace od = heraw_optics::detail;
        heraw_optics::DatasetReport report;
        const auto dir_p = heraw_fs::from_utf8(directory);
        std::filesystem::create_directories(dir_p);
        const auto dir_own = od::prepare_dataset_dir_ownership(dir_p);
        std::vector<std::string> owned_files;
        auto path = [&](std::string_view s) { return heraw_fs::join_utf8(directory, s); };
        auto reg_file = [&](const std::string& fn) {
            od::ensure_writable_dataset_target(dir_p, dir_own, fn);
            owned_files.push_back(fn);
            return path(fn);
        };
        report.manifest_path = path("dataset_manifest.json");

        if (use_spatial_bins) {
            eligible_tiles.clear();
            eligible_tiles.reserve(cfg.max_tiles);
            for (size_t b = 0; b < spatial_bins.size(); ++b) {
                if (bin_has[b]) eligible_tiles.push_back(std::move(spatial_bins[b]));
            }
            if (eligible_tiles.size() < cfg.max_tiles && !backfill_pool.empty()) {
                std::sort(backfill_pool.begin(), backfill_pool.end(),
                          [](const TileCandidate1x& a, const TileCandidate1x& b) { return a.texture_score > b.texture_score; });
                const size_t need = std::min(cfg.max_tiles - eligible_tiles.size(), backfill_pool.size());
                for (size_t k = 0; k < need; ++k) eligible_tiles.push_back(std::move(backfill_pool[k]));
                rej_cap += (backfill_pool.size() - need);
            } else {
                rej_cap += backfill_pool.size();
            }
            std::sort(eligible_tiles.begin(), eligible_tiles.end(),
                      [](const TileCandidate1x& a, const TileCandidate1x& b) { return (a.y != b.y) ? (a.y < b.y) : (a.x < b.x); });
            spatial_bins.clear();
            spatial_bins.shrink_to_fit();
            backfill_pool.clear();
            backfill_pool.shrink_to_fit();
        } else if (cfg.max_tiles > 0 && eligible_tiles.size() > cfg.max_tiles) {
            rej_cap += (eligible_tiles.size() - cfg.max_tiles);
            eligible_tiles.resize(cfg.max_tiles);
        }

        const int t = cfg.tile_raw_size;
        const bool is_rgb = (cfg.mode == DatasetMode::RGB_1X);
        report.accepted = eligible_tiles.size();
        report.rejected = rej_motion + rej_coverage + rej_periodic_or_twofold + rej_nonfinite + rej_duplicates + rej_cap;
        if (report.accepted > 0) {
            report.status = "exported";
        } else if (!roster.reference_excluded && rej_duplicates > 0) {
            report.status = "duplicate_exposures_rejected";
        } else {
            report.status = "no_eligible_tiles";
        }

        std::vector<std::vector<std::pair<std::string, std::string>>> per_tile_files(eligible_tiles.size());
        for (size_t i = 0; i < eligible_tiles.size(); ++i) {
            const auto& tc = eligible_tiles[i];
            const std::string stem = "tile_" + std::to_string(i);
            auto& tfiles = per_tile_files[i];
            auto write_png = [&](const std::vector<float>& v, int ch, const std::string& sfx, const char* role) {
                std::vector<uint8_t> b;
                b.reserve(v.size() * 2);
                for (float f : v) {
                    const uint16_t u = static_cast<uint16_t>(std::lround(std::clamp(static_cast<double>(f), 0.0, 1.0) * 65535.0));
                    b.push_back(static_cast<uint8_t>(u >> 8));
                    b.push_back(static_cast<uint8_t>(u));
                }
                const std::string fn = stem + sfx;
                od::save(reg_file(fn), od::png(t, t, ch, 16, b));
                tfiles.emplace_back(role, fn);
            };
            if (is_rgb) {
                if (cfg.formats.npz || cfg.formats.npy) {
                    const auto rn = od::npy(tc.raw1x, {static_cast<size_t>(t), static_cast<size_t>(t)});
                    const auto aun = detail::npy_u8(tc.anchor_uncens_1x, {static_cast<size_t>(t), static_cast<size_t>(t)});
                    const auto tn = od::npy(tc.target_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                    const auto sn = od::npy(tc.sigma_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                    const auto vn = detail::npy_u8(tc.valid_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                    if (cfg.formats.npz) {
                        const auto crn = od::npy(tc.clean_raw1x, {static_cast<size_t>(t), static_cast<size_t>(t)});
                        const auto on = detail::npy_u8(tc.source_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        const auto nn = od::npy(tc.neff_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        const auto tnn = od::npy(tc.tap_neff_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        const auto dn = od::npy(tc.mindist_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        const auto nmn = od::npy(tc.n_eff_min_fold_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        const auto dfsn = detail::npy_u8(tc.double_fold_support, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        const auto fdn = od::npy(tc.fold_diff_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        const auto lmwn = od::npy(tc.local_motion_weight_rgb, {static_cast<size_t>(t), static_cast<size_t>(t), 3});
                        od::save(reg_file(stem + ".npz"), od::npz({
                            {"raw1x.npy", rn},
                            {"anchor_uncensored_1x.npy", aun},
                            {"clean_raw1x.npy", crn},
                            {"target1x_rgb.npy", tn},
                            {"sigma1x_rgb.npy", sn},
                            {"valid_rgb.npy", vn},
                            {"obs_source_rgb.npy", on},
                            {"n_eff_rgb.npy", nn},
                            {"tap_n_eff_rgb.npy", tnn},
                            {"min_dist_rgb.npy", dn},
                            {"n_eff_min_fold_rgb.npy", nmn},
                            {"double_fold_support.npy", dfsn},
                            {"fold_diff_rgb.npy", fdn},
                            {"local_motion_weight_rgb.npy", lmwn},
                        }));
                        tfiles.emplace_back("npz", stem + ".npz");
                    }
                    if (cfg.formats.npy) {
                        od::save(reg_file(stem + "_raw.npy"), rn);
                        tfiles.emplace_back("raw_npy", stem + "_raw.npy");
                        od::save(reg_file(stem + "_target.npy"), tn);
                        tfiles.emplace_back("target_npy", stem + "_target.npy");
                        od::save(reg_file(stem + "_sigma.npy"), sn);
                        tfiles.emplace_back("sigma_npy", stem + "_sigma.npy");
                        od::save(reg_file(stem + "_valid.npy"), vn);
                        tfiles.emplace_back("valid_npy", stem + "_valid.npy");
                        od::save(reg_file(stem + "_anchor_valid.npy"), aun);
                        tfiles.emplace_back("anchor_valid_npy", stem + "_anchor_valid.npy");
                    }
                }
                if (cfg.formats.tiff) {
                    od::save(reg_file(stem + "_raw.tif"), od::tiff16(t, t, 1, tc.raw1x));
                    tfiles.emplace_back("raw_tiff", stem + "_raw.tif");
                    od::save(reg_file(stem + "_target.tif"), od::tiff16(t, t, 3, tc.target_rgb));
                    tfiles.emplace_back("target_tiff", stem + "_target.tif");
                }
                if (cfg.formats.png) {
                    write_png(tc.raw1x, 1, "_raw.png", "raw_png");
                    write_png(tc.target_rgb, 3, "_target.png", "target_png");
                }
            } else {
                if (cfg.formats.npz || cfg.formats.npy) {
                    const auto rn = od::npy(tc.raw1x, {static_cast<size_t>(t), static_cast<size_t>(t)});
                    const auto aun = detail::npy_u8(tc.anchor_uncens_1x, {static_cast<size_t>(t), static_cast<size_t>(t)});
                    const auto tn = od::npy(tc.target_cfa, {static_cast<size_t>(t), static_cast<size_t>(t)});
                    const auto sn = od::npy(tc.sigma_cfa, {static_cast<size_t>(t), static_cast<size_t>(t)});
                    const auto vn = detail::npy_u8(tc.valid_cfa, {static_cast<size_t>(t), static_cast<size_t>(t)});
                    if (cfg.formats.npz) {
                        const auto nn = od::npy(tc.neff_cfa, {static_cast<size_t>(t), static_cast<size_t>(t)});
                        od::save(reg_file(stem + ".npz"), od::npz({
                            {"raw1x.npy", rn},
                            {"anchor_uncensored_1x.npy", aun},
                            {"target1x_cfa.npy", tn},
                            {"sigma1x_cfa.npy", sn},
                            {"valid_cfa.npy", vn},
                            {"n_eff_cfa.npy", nn},
                        }));
                        tfiles.emplace_back("npz", stem + ".npz");
                    }
                    if (cfg.formats.npy) {
                        od::save(reg_file(stem + "_raw.npy"), rn);
                        tfiles.emplace_back("raw_npy", stem + "_raw.npy");
                        od::save(reg_file(stem + "_target.npy"), tn);
                        tfiles.emplace_back("target_npy", stem + "_target.npy");
                        od::save(reg_file(stem + "_sigma.npy"), sn);
                        tfiles.emplace_back("sigma_npy", stem + "_sigma.npy");
                        od::save(reg_file(stem + "_valid.npy"), vn);
                        tfiles.emplace_back("valid_npy", stem + "_valid.npy");
                        od::save(reg_file(stem + "_anchor_valid.npy"), aun);
                        tfiles.emplace_back("anchor_valid_npy", stem + "_anchor_valid.npy");
                    }
                }
                if (cfg.formats.tiff) {
                    od::save(reg_file(stem + "_raw.tif"), od::tiff16(t, t, 1, tc.raw1x));
                    tfiles.emplace_back("raw_tiff", stem + "_raw.tif");
                    od::save(reg_file(stem + "_target.tif"), od::tiff16(t, t, 1, tc.target_cfa));
                    tfiles.emplace_back("target_tiff", stem + "_target.tif");
                }
                if (cfg.formats.png) {
                    write_png(tc.raw1x, 1, "_raw.png", "raw_png");
                    write_png(tc.target_cfa, 1, "_target.png", "target_png");
                }
            }
        }

        bool reg_uses_anchor_geom = is_rgb;
        if (!reg_uses_anchor_geom) {
            for (int cidx : roster.comp_indices) {
                if (cidx < 0 || static_cast<size_t>(cidx) >= roster.is_static_zero.size() ||
                    roster.is_static_zero[static_cast<size_t>(cidx)] == 0u) {
                    reg_uses_anchor_geom = true;
                    break;
                }
            }
        }
        std::vector<std::string> emitted_fmts;
        if (cfg.formats.npz) emitted_fmts.push_back("npz");
        if (cfg.formats.npy) emitted_fmts.push_back("npy");
        if (cfg.formats.tiff) emitted_fmts.push_back("tiff");
        if (cfg.formats.png) emitted_fmts.push_back("png");

        const int eff_sensor_y0 = (cfg.sensor_origin_y >= 0) ? cfg.sensor_origin_y : cfg.crop_origin_y;
        const int eff_sensor_x0 = (cfg.sensor_origin_x >= 0) ? cfg.sensor_origin_x : cfg.crop_origin_x;
        std::ostringstream m;
        m.imbue(std::locale::classic());
        m << "{\"schema\":\"org.nijin.paired_raw.v3\",\"version\":\"" NIJIN_VERSION "\","
          << "\"domain\":\"unWB_camera_linear\",\"target_domain\":\"unWB_camera_linear\","
          << "\"dataset_mode\":\"" << (is_rgb ? "1x-rgb" : "1x-cfa") << "\","
          << "\"supervision_task\":\"" << (is_rgb ? "joint_denoise_demosaic" : "native_cfa_denoise") << "\","
          << "\"pure_demosaic_input_key\":" << (is_rgb ? "\"clean_raw1x\"" : "null") << ","
          << "\"raw_provenance\":\"single_frame_black_white_calibrated_uncleaned_anchor\","
          << "\"raw_dtype\":\"float32\",\"target_dtype\":\"float32\",\"target_scale\":1,"
          << "\"target_grid\":\"native_sensor_points_x_plus_0.5_y_plus_0.5\","
          << "\"sigma_unit\":\"absolute_linear_standard_deviation\","
          << "\"n_eff_definition\":\"kish_effective_independent_companion_exposures\",";
        if (cfg.is_bayer_g2_sealed) {
            m << "\"registration_geometry_source\":\"frozen_lowpass_G2_only\",";
        }
        m << "\"obs_source_codes\":{\"0\":\"invalid_or_censored\",\"1\":\"teacher_prior\",\"2\":\"subpixel_local_fit\",\"3\":\"direct_colocated\"},"
          << "\"array_keys\":"
          << (is_rgb
              ? "{\"raw\":\"raw1x\",\"anchor_valid\":\"anchor_uncensored_1x\",\"clean_raw\":\"clean_raw1x\",\"target\":\"target1x_rgb\",\"sigma\":\"sigma1x_rgb\",\"valid\":\"valid_rgb\",\"obs_source\":\"obs_source_rgb\",\"n_eff\":\"n_eff_rgb\",\"tap_n_eff\":\"tap_n_eff_rgb\",\"min_dist\":\"min_dist_rgb\",\"n_eff_min_fold\":\"n_eff_min_fold_rgb\",\"double_fold_support\":\"double_fold_support\",\"fold_diff\":\"fold_diff_rgb\",\"local_motion_weight\":\"local_motion_weight_rgb\"}"
              : "{\"raw\":\"raw1x\",\"anchor_valid\":\"anchor_uncensored_1x\",\"target\":\"target1x_cfa\",\"sigma\":\"sigma1x_cfa\",\"valid\":\"valid_cfa\",\"n_eff\":\"n_eff_cfa\"}")
          << ",\"supervision_masks\":{\"target_valid\":\"" << (is_rgb ? "valid_rgb" : "valid_cfa")
          << "\",\"anchor_single_exposure_uncensored\":\"anchor_uncensored_1x\"}"
          << ",\"emitted_formats\":[";
        for (size_t fi = 0; fi < emitted_fmts.size(); ++fi) m << (fi ? "," : "") << "\"" << emitted_fmts[fi] << "\"";
        m << "],\"encoding_by_format\":{\"npz\":\"float32_linear_unclipped\",\"npy\":\"float32_linear_unclipped\","
          << "\"tiff\":\"uint16_linear_clamped_0_1\",\"png\":\"uint16_linear_clamped_0_1\"}"
          << ",\"phase_threshold\":" << od::number(cfg.min_conf)
          << ",\"phase_gate\":\"" << (is_rgb ? "missing_channels_cfa_coverage_mean_greater_equal" : "same_site_independent_exposure_coverage_greater_equal") << "\""
          << ",\"motion_threshold\":" << od::number(cfg.motion_threshold)
          << ",\"motion_gate\":\"" << (cfg.motion_threshold == 0.0f ? "tile_max_less_equal" : "tile_max_less") << "\""
          << ",\"tile_size_unit\":\"raw_pixels\""
          << ",\"camera\":\"" << od::escape(cfg.camera) << "\""
          << ",\"target_provenance\":\"" << (is_rgb
              ? "Direct sum excludes anchor; registration, motion weights, and carrier phase align to anchor geometry"
              : (reg_uses_anchor_geom
                  ? "Direct sum excludes anchor; same-CFA companion shifts and motion weights align to anchor geometry"
                  : "Anchor-excluded static zero-shift native 1x co-located same-CFA inverse-variance fusion")) << "\""
          << ",\"reference_excluded\":" << (roster.reference_excluded ? "true" : "false")
          << ",\"registration_uses_anchor_geometry\":" << (reg_uses_anchor_geom ? "true" : "false")
          << ",\"anchor_input_index\":" << cfg.anchor_input_index
          << ",\"anchor_source_file\":\"" << od::escape(!cfg.anchor_source_file.empty() ? cfg.anchor_source_file : (cfg.frame_paths.empty() ? std::string() : cfg.frame_paths[0])) << "\""
          << ",\"exposure_ratios\":[";
        for (size_t ei = 0; ei < cfg.exposure_ratios.size(); ++ei) m << (ei ? "," : "") << od::number(cfg.exposure_ratios[ei]);
        m << "]"
          << ",\"carrier_contract\":{\"sample_format\":" << cfg.sample_format
          << ",\"nominal_white_level\":" << od::number(cfg.nominal_white_level)
          << ",\"saturation_status\":\"" << od::escape(cfg.saturation_status) << "\"}"
          << ",\"anchor_c13_defect_pixels_masked\":" << roster.c13_defect_masked_count
          << ",\"anchor_c13_modified_pixels\":" << roster.c13_modified_count
          << ",\"active_area_origin_yx\":[" << cfg.active_area_top << "," << cfg.active_area_left << "]"
          << ",\"active_crop_origin_yx\":[" << cfg.crop_origin_y << "," << cfg.crop_origin_x << "]"
          << ",\"sensor_canonical_origin_yx\":[" << eff_sensor_y0 << "," << eff_sensor_x0 << "]"
          << ",\"coordinate_transform\":{\"canonical_cfa_origin_yx\":[" << eff_sensor_y0 << "," << eff_sensor_x0
          << "],\"sensor_canonical_origin_yx\":[" << eff_sensor_y0 << "," << eff_sensor_x0
          << "],\"active_crop_origin_yx\":[" << cfg.crop_origin_y << "," << cfg.crop_origin_x
          << "],\"crop_box_origin_yx\":[" << cfg.crop_origin_y << "," << cfg.crop_origin_x
          << "],\"active_area_origin_yx\":[" << cfg.active_area_top << "," << cfg.active_area_left
          << "],\"canonical_shift_from_active_yx\":[" << cfg.cfa_shift_y << "," << cfg.cfa_shift_x << "]}"
          << ",\"exposure_roster\":{\"anchor_index\":0,\"anchor_digest\":\""
          << (roster.digests.empty() ? "" : roster.digests[0]) << "\",\"unique_companion_indices\":[";
        for (size_t i = 0; i < roster.comp_indices.size(); ++i) m << (i ? "," : "") << roster.comp_indices[i];
        m << "],\"dropped_anchor_duplicates\":[";
        for (size_t i = 0; i < roster.dropped_anchor_duplicates.size(); ++i) m << (i ? "," : "") << roster.dropped_anchor_duplicates[i];
        m << "],\"dropped_companion_duplicates\":[";
        for (size_t i = 0; i < roster.dropped_companion_duplicates.size(); ++i) m << (i ? "," : "") << roster.dropped_companion_duplicates[i];
        m << "],\"frame_digests\":[";
        for (size_t i = 0; i < roster.digests.size(); ++i) m << (i ? "," : "") << "\"" << roster.digests[i] << "\"";
        m << "]},\"rejected_by_reason\":{\"motion\":" << rej_motion
          << ",\"cfa_coverage\":" << rej_coverage
          << ",\"periodic_or_twofold_support\":" << rej_periodic_or_twofold
          << ",\"duplicate_exposure\":" << rej_duplicates
          << ",\"nonfinite\":" << rej_nonfinite
          << ",\"max_tiles_stratified_cap\":" << rej_cap << "},\"tiles\":[";

        auto chan_med_1x = [&](const std::vector<float>& arr, int ch) -> double {
            if (arr.empty()) return 0.0;
            std::vector<float> tmp;
            tmp.reserve(static_cast<size_t>(t) * static_cast<size_t>(t));
            for (size_t k = 0; k < static_cast<size_t>(t) * static_cast<size_t>(t); ++k) {
                tmp.push_back(arr[k * 3u + static_cast<size_t>(ch)]);
            }
            const size_t mid = tmp.size() / 2u;
            std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid), tmp.end());
            return static_cast<double>(tmp[mid]);
        };
        auto chan_mean_1x = [&](const std::vector<float>& arr, int ch) -> double {
            if (arr.empty()) return 0.0;
            double s = 0.0;
            const size_t np = static_cast<size_t>(t) * static_cast<size_t>(t);
            for (size_t k = 0; k < np; ++k) s += static_cast<double>(arr[k * 3u + static_cast<size_t>(ch)]);
            return np ? (s / static_cast<double>(np)) : 0.0;
        };

        for (size_t i = 0; i < eligible_tiles.size(); ++i) {
            const auto& tc = eligible_tiles[i];
            const std::string stem = "tile_" + std::to_string(i);
            const auto& tfiles = per_tile_files[i];
            m << (i ? "," : "")
              << "{\"id\":\"" << stem << "\",\"x\":" << tc.x << ",\"y\":" << tc.y
              << ",\"sensor_x\":" << (eff_sensor_x0 + tc.x) << ",\"sensor_y\":" << (eff_sensor_y0 + tc.y)
              << ",\"raw_size\":" << t << ",\"target_size\":" << t
              << ",\"phase_mean\":" << od::number(tc.cfa_cov_mean)
              << ",\"cfa_missing_cov_mean\":" << od::number(tc.cfa_cov_mean)
              << ",\"direct_colocated_fraction\":" << od::number(tc.direct_frac)
              << ",\"subpixel_quad_phase_mean\":" << od::number(tc.subpixel_quad_mean)
              << ",\"motion_max\":" << od::number(tc.max_motion);
            if (is_rgb) {
                m << ",\"double_fold_inner_fraction_rgb\":["
                  << od::number(tc.double_fold_inner_fraction_rgb[0]) << ","
                  << od::number(tc.double_fold_inner_fraction_rgb[1]) << ","
                  << od::number(tc.double_fold_inner_fraction_rgb[2]) << "]"
                  << ",\"n_eff_min_fold_median_rgb\":["
                  << od::number(chan_med_1x(tc.n_eff_min_fold_rgb, 0)) << ","
                  << od::number(chan_med_1x(tc.n_eff_min_fold_rgb, 1)) << ","
                  << od::number(chan_med_1x(tc.n_eff_min_fold_rgb, 2)) << "]"
                  << ",\"fold_diff_median_rgb\":["
                  << od::number(chan_med_1x(tc.fold_diff_rgb, 0)) << ","
                  << od::number(chan_med_1x(tc.fold_diff_rgb, 1)) << ","
                  << od::number(chan_med_1x(tc.fold_diff_rgb, 2)) << "]"
                  << ",\"local_motion_fraction_mean_rgb\":["
                  << od::number(chan_mean_1x(tc.local_motion_weight_rgb, 0)) << ","
                  << od::number(chan_mean_1x(tc.local_motion_weight_rgb, 1)) << ","
                  << od::number(chan_mean_1x(tc.local_motion_weight_rgb, 2)) << "]";
            }
            m << ",\"archive\":";
            if (cfg.formats.npz) m << "\"" << stem << ".npz\"";
            else m << "null";
            m << ",\"files\":{";
            for (size_t fi = 0; fi < tfiles.size(); ++fi) {
                m << (fi ? "," : "") << "\"" << tfiles[fi].first << "\":\"" << od::escape(tfiles[fi].second) << "\"";
            }
            m << "},\"cfa6x6\":[";
            for (int cy = 0; cy < 6; ++cy) {
                for (int cx = 0; cx < 6; ++cx) {
                    m << ((cy || cx) ? "," : "")
                      << static_cast<int>(cfa6x6[(std::max(0, cfg.roi_y0) + tc.y + cy) % 6][(std::max(0, cfg.roi_x0) + tc.x + cx) % 6]);
                }
            }
            m << "]}";
        }
        m << "],\"owned_files\":[";
        for (size_t oi = 0; oi < owned_files.size(); ++oi) {
            m << (oi ? "," : "") << "\"" << od::escape(owned_files[oi]) << "\"";
        }
        m << "],\"accepted\":" << report.accepted << ",\"rejected\":" << report.rejected
          << ",\"status\":\"" << report.status << "\"}\n";
        od::save_atomic(report.manifest_path, m.str());
        od::prune_stale_owned_dataset_files(dir_p, dir_own.prior_owned, owned_files);
        return report;
    }
};

} // namespace nj_1x
