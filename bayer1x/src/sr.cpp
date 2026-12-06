#include "sr.hpp"
#include "kernels.hpp"
#ifdef BAYER1X_WITH_NEF
#include "indexed_pull.hpp"
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include <sys/stat.h>

namespace edge {
namespace {

constexpr double kPi = 3.14159265358979323846;

double bessel_i0(double x) {
    const double t = 0.25 * x * x;
    double sum = 1.0, term = 1.0;
    for (int k = 1; k <= 30; ++k) {
        term *= t / (double(k) * double(k));
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

struct Kaiser43Table {
    static constexpr int kTaps = 20;
    static constexpr int kHalf = 10;  // offsets -9..+10
    float w[3][kTaps]{};
    Kaiser43Table() {
        constexpr double beta = 6.0;
        constexpr double fc2x = 0.335;  // 0.67 cyc/1x-px = 0.335 cyc/2x-px
        constexpr double fracs[3] = {1.0 / 6.0, 0.5, -1.0 / 6.0};
        const double inv_i0 = 1.0 / bessel_i0(beta);
        for (int p = 0; p < 3; ++p) {
            double row[kTaps]{};
            double s = 0.0;
            for (int ti = 0; ti < kTaps; ++ti) {
                const double off = double(ti - (kHalf - 1));  // -9..+10
                const double d = off - fracs[p];
                const double u = d / double(kHalf);
                double win = 0.0;
                if (std::abs(u) <= 1.0) {
                    win = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - u * u))) * inv_i0;
                }
                const double x = 2.0 * fc2x * d;
                const double sinc = (std::abs(x) < 1e-12) ? 1.0 : std::sin(kPi * x) / (kPi * x);
                row[ti] = 2.0 * fc2x * sinc * win;
                s += row[ti];
            }
            for (int ti = 0; ti < kTaps; ++ti) w[p][ti] = float(row[ti] / s);
        }
    }
};

const Kaiser43Table &kaiser43() {
    static const Kaiser43Table tbl;
    return tbl;
}

std::vector<Frame> sr_patches(Dng &d) {
    const int w = d.m.w, h = d.m.h, pw = std::min(80, w) & ~1, ph = std::min(80, h) & ~1;
    const int nx = std::clamp(w / pw, 1, 4), ny = std::clamp(h / ph, 1, 3);
    std::vector<Frame> out;
    out.reserve(size_t(nx * ny));
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++) {
            int x = (nx == 1 ? (w - pw) / 2 : (w - pw) * i / (nx - 1)) & ~1;
            int y = (ny == 1 ? (h - ph) / 2 : (h - ph) * j / (ny - 1)) & ~1;
            out.push_back(d.rect(x, y, pw, ph));
        }
    return out;
}

std::vector<std::vector<Frame>> sr_patches_batched(const std::vector<std::unique_ptr<Dng>> &dng, Times &t) {
    const size_t n = dng.size();
    const int w = dng[0]->m.w, h = dng[0]->m.h, pw = std::min(80, w) & ~1, ph = std::min(80, h) & ~1;
    const int nx = std::clamp(w / pw, 1, 4), ny = std::clamp(h / ph, 1, 3);
    std::vector<std::vector<Frame>> all(n);
    for (auto &v : all) v.reserve(size_t(nx * ny));
    constexpr size_t kRegBatch = 8u;
    for (int j = 0; j < ny; ++j) {
        const int y = (ny == 1 ? (h - ph) / 2 : (h - ph) * j / (ny - 1)) & ~1;
        for (size_t k0 = 0; k0 < n; k0 += kRegBatch) {
            const size_t k1 = std::min(n, k0 + kRegBatch);
            std::vector<Dng::BatchRect> reqs;
            reqs.reserve(k1 - k0);
            for (size_t k = k0; k < k1; ++k) reqs.push_back({dng[k].get(), 0, y, w, ph, -1});
            auto strips = Dng::rect_batch(reqs, t);
            for (size_t idx = 0; idx < strips.size(); ++idx) {
                const Frame &st = strips[idx];
                const Meta &dm = dng[k0 + idx]->m;
                for (int i = 0; i < nx; ++i) {
                    const int x = (nx == 1 ? (w - pw) / 2 : (w - pw) * i / (nx - 1)) & ~1;
                    Frame p;
                    p.m = dm;
                    p.m.w = pw;
                    p.m.h = ph;
                    p.m.left += x;
                    p.m.top += y;
                    for (int q = 0; q < 4; ++q) {
                        int kc = phase(x + (q & 1), y + (q >> 1));
                        p.m.color[q] = dm.color[kc];
                        p.m.black[q] = dm.black[kc];
                        p.m.white[q] = dm.white[kc];
                    }
                    p.raw.resize(size_t(pw) * size_t(ph));
                    for (int r = 0; r < ph; ++r) {
                        std::memcpy(p.raw.data() + size_t(r) * size_t(pw),
                                    st.raw.data() + size_t(r) * size_t(w) + size_t(x),
                                    size_t(pw) * sizeof(Sample));
                    }
                    all[k0 + idx].push_back(std::move(p));
                }
            }
        }
    }
    return all;
}

std::vector<Guide> sr_guides(const std::vector<Frame> &p) {
    std::vector<Guide> v;
    v.reserve(p.size());
    for (const auto &f : p) v.push_back(guide(f));
    return v;
}

// 4-phase native-Bayer subpixel registration seeded by guide() shift + isoluma coarse fallback.
// Operates strictly on the already-read 80x80 registration patches (<2 ms) with zero Bayer phase bias.
Shift sr_refine_shift(const std::vector<Frame> &pa, const std::vector<Frame> &pb,
                      const Noise &noise, Shift guide_init) {
    if (pa.empty() || pa.size() != pb.size()) return guide_init;
    const int pw = pa[0].m.w, ph = pa[0].m.h;
    const int w2 = pw / 2, h2 = ph / 2;
    const int r = std::min({8, (w2 - 5) / 4, (h2 - 5) / 4});
    const int m = r + 2;
    if (r <= 0 || w2 <= 2 * m + 2 || h2 <= 2 * m + 2) return guide_init;

    const float sg = noise.at(1, Q / 5);
    const float cap = std::max(Q * 0.025f, 7.f * sg);
    const size_t np = pa.size();
    const size_t plane_sz = size_t(w2) * size_t(h2);

    // Pack each patch into 4 contiguous same-phase float sub-planes (0..3).
    auto pack4 = [&](const std::vector<Frame> &fs) {
        std::vector<float> buf(np * 4u * plane_sz);
        for (size_t k = 0; k < np; ++k) {
            const Sample *raw = fs[k].raw.data();
            float *dst = buf.data() + k * 4u * plane_sz;
            for (int y = 0; y < h2; ++y) {
                const Sample *r0 = raw + size_t(2 * y) * size_t(pw);
                const Sample *r1 = r0 + pw;
                float *p0 = dst + 0u * plane_sz + size_t(y) * size_t(w2);
                float *p1 = dst + 1u * plane_sz + size_t(y) * size_t(w2);
                float *p2 = dst + 2u * plane_sz + size_t(y) * size_t(w2);
                float *p3 = dst + 3u * plane_sz + size_t(y) * size_t(w2);
                for (int x = 0; x < w2; ++x) {
                    p0[x] = float(r0[2 * x]);
                    p1[x] = float(r0[2 * x + 1]);
                    p2[x] = float(r1[2 * x]);
                    p3[x] = float(r1[2 * x + 1]);
                }
            }
        }
        return buf;
    };

    const auto A = pack4(pa);
    const auto B = pack4(pb);

    // Detect isoluma / chroma-dominated patches where luma guide gradient is weak.
    double lum_e = 0.0, all_e = 0.0;
    for (size_t k = 0; k < np; ++k) {
        const float *ak = A.data() + k * 4u * plane_sz;
        for (int y = m; y < h2 - m; ++y) {
            const size_t row = size_t(y) * size_t(w2);
            for (int x = m; x < w2 - m - 1; ++x) {
                float l0 = 0.f, l1 = 0.f;
                for (int q = 0; q < 4; ++q) {
                    const float v0 = ak[size_t(q) * plane_sz + row + x];
                    const float v1 = ak[size_t(q) * plane_sz + row + x + 1];
                    const float d = v1 - v0;
                    all_e += double(d) * double(d);
                    l0 += v0;
                    l1 += v1;
                }
                const float dl = 0.25f * (l1 - l0);
                lum_e += double(dl) * double(dl);
            }
        }
    }

    std::vector<std::pair<float, float>> starts;
    starts.emplace_back(guide_init.x * 0.5f, guide_init.y * 0.5f);
    starts.emplace_back(0.f, 0.f);

    if (lum_e < 0.25 * (all_e * 0.25) + 1e-3) {
        // Chroma-heavy / isoluma scene: run 4-phase coarse search across [-r, r] cells.
        double best_c = std::numeric_limits<double>::infinity();
        int bx = 0, by = 0;
        const int samp_c = int(np) * 4 * ((h2 - 2 * m + 1) / 2) * ((w2 - 2 * m + 1) / 2);
        const double unc_c = std::max(1.0, double(sg)) / std::sqrt(std::max(1, samp_c));
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                double cost = 0.0;
                for (size_t k = 0; k < np; ++k) {
                    for (int q = 0; q < 4; ++q) {
                        const float *ap = A.data() + (k * 4u + size_t(q)) * plane_sz;
                        const float *bp = B.data() + (k * 4u + size_t(q)) * plane_sz;
                        for (int y = m; y < h2 - m; y += 2) {
                            const float *ar = ap + size_t(y) * size_t(w2);
                            const float *br = bp + size_t(y + dy) * size_t(w2) + dx;
                            for (int x = m; x < w2 - m; x += 2) {
                                cost += std::min(cap, std::abs(ar[x] - br[x]));
                            }
                        }
                    }
                }
                const double sc = cost / double(std::max(1, samp_c)) + unc_c * std::hypot(double(dx), double(dy));
                if (sc < best_c) { best_c = sc; bx = dx; by = dy; }
            }
        }
        starts.emplace_back(float(bx), float(by));
    }

    const int samples_full = int(np) * 4 * (h2 - 2 * m) * (w2 - 2 * m);
    const double unc_full = std::max(1.0, double(sg)) / std::sqrt(std::max(1, samples_full));
    double best_score = std::numeric_limits<double>::infinity();
    Shift best_shift = guide_init;

    for (auto [fx0, fy0] : starts) {
        float fx = std::clamp(fx0, float(-r) + 0.5f, float(r) - 0.5f);
        float fy = std::clamp(fy0, float(-r) + 0.5f, float(r) - 0.5f);
        const float fx_anchor = fx, fy_anchor = fy;

        for (int step = 0; step < 8; ++step) {
            const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
            const float tx = fx - float(ix), ty = fy - float(iy);
            if (m + iy < 1 || m + ix < 1 || h2 - m + iy + 1 >= h2 || w2 - m + ix + 1 >= w2) break;
            const float w00 = (1.f - ty) * (1.f - tx);
            const float w01 = (1.f - ty) * tx;
            const float w10 = ty * (1.f - tx);
            const float w11 = ty * tx;
            const float inv_thr = 1.f / std::max(3.f * sg, 4.f);

            double xx = 0.0, xy = 0.0, yy = 0.0, xr = 0.0, yr = 0.0;
            for (size_t k = 0; k < np; ++k) {
                for (int q = 0; q < 4; ++q) {
                    const float *ap = A.data() + (k * 4u + size_t(q)) * plane_sz;
                    const float *bp = B.data() + (k * 4u + size_t(q)) * plane_sz;
                    for (int y = m; y < h2 - m; ++y) {
                        const float *ar = ap + size_t(y) * size_t(w2);
                        const float *br = bp + size_t(y + iy) * size_t(w2) + ix;
                        auto bval = [&](int idx) -> float {
                            return w00 * br[idx] + w01 * br[idx + 1] +
                                   w10 * br[idx + w2] + w11 * br[idx + w2 + 1];
                        };
                        for (int x = m; x < w2 - m; ++x) {
                            const float res = ar[x] - bval(x);
                            const float gx = 0.25f * ((bval(x + 1) - bval(x - 1)) + (ar[x + 1] - ar[x - 1]));
                            const float gy = 0.25f * ((bval(x + w2) - bval(x - w2)) + (ar[x + w2] - ar[x - w2]));
                            const float wt = 1.f / std::max(1.f, std::abs(res) * inv_thr);
                            xx += double(wt) * double(gx) * double(gx);
                            xy += double(wt) * double(gx) * double(gy);
                            yy += double(wt) * double(gy) * double(gy);
                            xr += double(wt) * double(gx) * double(res);
                            yr += double(wt) * double(gy) * double(res);
                        }
                    }
                }
            }
            const double reg = double(samples_full) * (double(sg) * double(sg) * 0.02 + 1.0);
            xx += reg;
            yy += reg;
            const double det = xx * yy - xy * xy;
            if (det <= 0.0) break;
            const float ddx = std::clamp(float((yy * xr - xy * yr) / det), -0.5f, 0.5f);
            const float ddy = std::clamp(float((xx * yr - xy * xr) / det), -0.5f, 0.5f);
            fx = std::clamp(fx + ddx, fx_anchor - 1.f, fx_anchor + 1.f);
            fy = std::clamp(fy + ddy, fy_anchor - 1.f, fy_anchor + 1.f);
            if (std::abs(ddx) + std::abs(ddy) < 0.003f) break;
        }

        // Score converged candidate with origin preference to reject periodic aliases.
        const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
        const float tx = fx - float(ix), ty = fy - float(iy);
        if (m + iy >= 0 && m + ix >= 0 && h2 - m + iy + 1 < h2 && w2 - m + ix + 1 < w2) {
            const float w00 = (1.f - ty) * (1.f - tx);
            const float w01 = (1.f - ty) * tx;
            const float w10 = ty * (1.f - tx);
            const float w11 = ty * tx;
            double cost = 0.0;
            for (size_t k = 0; k < np; ++k) {
                for (int q = 0; q < 4; ++q) {
                    const float *ap = A.data() + (k * 4u + size_t(q)) * plane_sz;
                    const float *bp = B.data() + (k * 4u + size_t(q)) * plane_sz;
                    for (int y = m; y < h2 - m; ++y) {
                        const float *ar = ap + size_t(y) * size_t(w2);
                        const float *br = bp + size_t(y + iy) * size_t(w2) + ix;
                        for (int x = m; x < w2 - m; ++x) {
                            const float bv = w00 * br[x] + w01 * br[x + 1] +
                                             w10 * br[x + w2] + w11 * br[x + w2 + 1];
                            cost += std::min(cap, std::abs(ar[x] - bv));
                        }
                    }
                }
            }
            const double sc = cost / double(std::max(1, samples_full)) +
                              unc_full * std::hypot(double(fx), double(fy));
            if (sc < best_score) {
                best_score = sc;
                best_shift.x = std::round(fx * 64.f) / 32.f;
                best_shift.y = std::round(fy * 64.f) / 32.f;
            }
        }
    }
    return best_shift;
}

// Compute separable 3x3 min/max envelope per channel on interleaved float RGB (h1 x w1 x 3).
void compute_envelope_3x3(const float *rgb, int w1, int h1,
                          std::array<std::vector<float>, 3> &lo3,
                          std::array<std::vector<float>, 3> &hi3) {
    const size_t n = size_t(w1) * size_t(h1);
    std::array<std::vector<float>, 3> hlo, hhi;
    for (int c = 0; c < 3; ++c) {
        hlo[c].resize(n);
        hhi[c].resize(n);
        lo3[c].resize(n);
        hi3[c].resize(n);
    }
    auto horiz = [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float *src = rgb + size_t(y) * size_t(w1) * 3u;
            const size_t row = size_t(y) * size_t(w1);
            for (int x = 0; x < w1; ++x) {
                const int xm = std::max(0, x - 1), xp = std::min(w1 - 1, x + 1);
                for (int c = 0; c < 3; ++c) {
                    const float a = src[size_t(xm) * 3u + c];
                    const float b = src[size_t(x) * 3u + c];
                    const float d = src[size_t(xp) * 3u + c];
                    hlo[c][row + x] = std::min({a, b, d});
                    hhi[c][row + x] = std::max({a, b, d});
                }
            }
        }
    };
    auto vert = [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const size_t rm = size_t(std::max(0, y - 1)) * size_t(w1);
            const size_t rc = size_t(y) * size_t(w1);
            const size_t rp = size_t(std::min(h1 - 1, y + 1)) * size_t(w1);
            for (int c = 0; c < 3; ++c) {
                const float *l0 = hlo[c].data() + rm, *l1 = hlo[c].data() + rc, *l2 = hlo[c].data() + rp;
                const float *u0 = hhi[c].data() + rm, *u1 = hhi[c].data() + rc, *u2 = hhi[c].data() + rp;
                float *dl = lo3[c].data() + rc, *du = hi3[c].data() + rc;
                int x = 0;
#if defined(__aarch64__)
                for (; x + 4 <= w1; x += 4) {
                    vst1q_f32(dl + x, vminq_f32(vminq_f32(vld1q_f32(l0 + x), vld1q_f32(l1 + x)), vld1q_f32(l2 + x)));
                    vst1q_f32(du + x, vmaxq_f32(vmaxq_f32(vld1q_f32(u0 + x), vld1q_f32(u1 + x)), vld1q_f32(u2 + x)));
                }
#endif
                for (; x < w1; ++x) {
                    dl[x] = std::min({l0[x], l1[x], l2[x]});
                    du[x] = std::max({u0[x], u1[x], u2[x]});
                }
            }
        }
    };
    const int nw = std::min(edge_fast::jobs, std::max(1, h1 / 8));
    if (nw >= 2) {
        edge_fast::pool().parallel_blocks(h1, nw, [&](int b, int e, int) { horiz(b, e); });
        edge_fast::pool().parallel_blocks(h1, nw, [&](int b, int e, int) { vert(b, e); });
    } else {
        horiz(0, h1);
        vert(0, h1);
    }
}

// Separable Catmull-Rom 1x -> 2x upsample onto exact 2x area grid (q -> 0.5*q - 0.25).
// Exact dyadic weights [-3, +29, +111, -9] / 128 (even q) and [-9, +111, +29, -3] / 128 (odd q).
void upsample_area_2x_catmull(const float *rgb1, int w1, int h1,
                              std::array<std::vector<float>, 3> &p2) {
    const int w2 = 2 * w1, h2 = 2 * h1;
    std::array<std::vector<float>, 3> tmp;
    for (int c = 0; c < 3; ++c) {
        tmp[c].resize(size_t(h1) * size_t(w2));
        p2[c].resize(size_t(h2) * size_t(w2));
    }
    constexpr float c0 = -3.f / 128.f, c1 = 29.f / 128.f, c2 = 111.f / 128.f, c3 = -9.f / 128.f;
    auto horiz = [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float *src = rgb1 + size_t(y) * size_t(w1) * 3u;
            for (int c = 0; c < 3; ++c) {
                float *dst = tmp[c].data() + size_t(y) * size_t(w2);
                for (int x = 0; x < w1; ++x) {
                    const float xm2 = src[size_t(std::max(0, x - 2)) * 3u + c];
                    const float xm1 = src[size_t(std::max(0, x - 1)) * 3u + c];
                    const float x0 = src[size_t(x) * 3u + c];
                    const float xp1 = src[size_t(std::min(w1 - 1, x + 1)) * 3u + c];
                    const float xp2 = src[size_t(std::min(w1 - 1, x + 2)) * 3u + c];
                    dst[2 * x] = c0 * xm2 + c1 * xm1 + c2 * x0 + c3 * xp1;
                    dst[2 * x + 1] = c3 * xm1 + c2 * x0 + c1 * xp1 + c0 * xp2;
                }
            }
        }
    };
    auto vert = [&](int y0, int y1) {
        const float qmax = float(Q);
        for (int y = y0; y < y1; ++y) {
            const int ym2 = std::max(0, y - 2), ym1 = std::max(0, y - 1);
            const int yp1 = std::min(h1 - 1, y + 1), yp2 = std::min(h1 - 1, y + 2);
            for (int c = 0; c < 3; ++c) {
                const float *r_m2 = tmp[c].data() + size_t(ym2) * size_t(w2);
                const float *r_m1 = tmp[c].data() + size_t(ym1) * size_t(w2);
                const float *r_0 = tmp[c].data() + size_t(y) * size_t(w2);
                const float *r_p1 = tmp[c].data() + size_t(yp1) * size_t(w2);
                const float *r_p2 = tmp[c].data() + size_t(yp2) * size_t(w2);
                float *de = p2[c].data() + size_t(2 * y) * size_t(w2);
                float *do_ = p2[c].data() + size_t(2 * y + 1) * size_t(w2);
                int x = 0;
#if defined(__aarch64__)
                const float32x4_t zero = vdupq_n_f32(0.f), vmax = vdupq_n_f32(qmax);
                for (; x + 4 <= w2; x += 4) {
                    const float32x4_t vm2 = vld1q_f32(r_m2 + x);
                    const float32x4_t vm1 = vld1q_f32(r_m1 + x);
                    const float32x4_t v0 = vld1q_f32(r_0 + x);
                    const float32x4_t vp1 = vld1q_f32(r_p1 + x);
                    const float32x4_t vp2 = vld1q_f32(r_p2 + x);
                    float32x4_t ve = vmulq_n_f32(vm2, c0);
                    ve = vfmaq_n_f32(ve, vm1, c1);
                    ve = vfmaq_n_f32(ve, v0, c2);
                    ve = vfmaq_n_f32(ve, vp1, c3);
                    float32x4_t vo = vmulq_n_f32(vm1, c3);
                    vo = vfmaq_n_f32(vo, v0, c2);
                    vo = vfmaq_n_f32(vo, vp1, c1);
                    vo = vfmaq_n_f32(vo, vp2, c0);
                    vst1q_f32(de + x, vminq_f32(vmax, vmaxq_f32(zero, ve)));
                    vst1q_f32(do_ + x, vminq_f32(vmax, vmaxq_f32(zero, vo)));
                }
#endif
                for (; x < w2; ++x) {
                    const float ve = c0 * r_m2[x] + c1 * r_m1[x] + c2 * r_0[x] + c3 * r_p1[x];
                    const float vo = c3 * r_m1[x] + c2 * r_0[x] + c1 * r_p1[x] + c0 * r_p2[x];
                    de[x] = std::clamp(ve, 0.f, qmax);
                    do_[x] = std::clamp(vo, 0.f, qmax);
                }
            }
        }
    };
    const int nw = std::min(edge_fast::jobs, std::max(1, h1 / 8));
    if (nw >= 2) {
        edge_fast::pool().parallel_blocks(h1, nw, [&](int b, int e, int) { horiz(b, e); });
        edge_fast::pool().parallel_blocks(h1, nw, [&](int b, int e, int) { vert(b, e); });
    } else {
        horiz(0, h1);
        vert(0, h1);
    }
}

struct StripeDonor {
    const Frame *frame = nullptr;
    int y_origin = 0;  // global sensor y of frame->raw row 0
    Shift shift{};
    bool is_anchor = false;
    const uint8_t *cell_wt = nullptr;  // 0..16 per anchor 2x2 cell on [y_lo, y_hi), width (sw+1)/2
};

inline float sample_bilinear_2x(const float *plane, int w2, int h2, float qx, float qy) {
    const float cx = std::clamp(qx, 0.f, float(w2 - 1));
    const float cy = std::clamp(qy, 0.f, float(h2 - 1));
    const int x0 = int(cx), y0 = int(cy);
    const int x1 = std::min(x0 + 1, w2 - 1), y1 = std::min(y0 + 1, h2 - 1);
    const float fx = cx - float(x0), fy = cy - float(y0);
    const float *r0 = plane + size_t(y0) * size_t(w2);
    const float *r1 = plane + size_t(y1) * size_t(w2);
    return (1.f - fy) * ((1.f - fx) * r0[x0] + fx * r0[x1]) +
           fy * ((1.f - fx) * r1[x0] + fx * r1[x1]);
}

// Row-parallel lock-free 4-wide NEON gather splat onto 2x area grid for one channel `ch`.
// If `g2_guide != nullptr`, splats colour difference (raw - G_2x) and stores G_2x + dC_2x into `out`.
void splat_2x_channel(const std::vector<StripeDonor> &donors, const Meta &meta, const Noise &noise,
                      int y_lo, int h1_s, int sw, int ch,
                      float sigma_1x, float alpha,
                      const float *prior_ch,
                      const float *lo_ch, const float *hi_ch,
                      const float *g2_guide,
                      std::vector<float> &out, std::vector<float> *cov_out) {
    const int w2 = 2 * sw, h2_s = 2 * h1_s;
    const int gqy0 = 2 * y_lo;
    out.resize(size_t(h2_s) * size_t(w2));
    if (cov_out) cov_out->resize(size_t(h2_s) * size_t(w2));

    const float inv2s2 = 1.f / (2.f * (2.f * sigma_1x) * (2.f * sigma_1x));
    constexpr float kRad = 3.0f;
    const int row_stride = (sw + 1) / 2 + 6;  // 3 zero-pad slots on each side

    // Precompute per-donor, per-relevant-row (w, wv) arrays in parallel so every 2x output row
    // gathers straight from contiguous L1-hot arrays with zero recomputation!
    struct DonorPrep {
        int d_lo = 0, d_hi = 0;
        std::vector<int> row_map;       // local donor row -> packed row index (-1 if row lacks channel ch)
        std::vector<int> row_uphase;    // packed row -> 0 or 1
        std::vector<float> w_buf;       // [packed_row * row_stride + 3 + t]
        std::vector<float> wv_buf;
    };
    std::vector<DonorPrep> prep(donors.size());
    struct RowJob {
        size_t dk;
        int lv;
        int packed;
        int uphase;
    };
    std::vector<RowJob> prep_jobs;

    for (size_t dk = 0; dk < donors.size(); ++dk) {
        const auto &dn = donors[dk];
        auto &pr = prep[dk];
        pr.d_lo = dn.y_origin;
        pr.d_hi = dn.y_origin + dn.frame->m.h;
        const int dh = dn.frame->m.h;
        pr.row_map.assign(size_t(dh), -1);
        int count = 0;
        for (int lv = 0; lv < dh; ++lv) {
            const int gv = pr.d_lo + lv;
            // Only prepare rows whose vertical footprint can touch [gqy0, gqy0 + h2_s)
            const float qy_f = 2.f * float(gv) + 0.5f - 2.f * dn.shift.y;
            if (qy_f + kRad < float(gqy0) || qy_f - kRad > float(gqy0 + h2_s - 1)) continue;
            int up = -1;
            if (meta.color[phase(0, gv)] == ch) up = 0;
            else if (meta.color[phase(1, gv)] == ch) up = 1;
            if (up < 0) continue;
            pr.row_map[size_t(lv)] = count;
            pr.row_uphase.push_back(up);
            prep_jobs.push_back({dk, lv, count, up});
            ++count;
        }
        pr.w_buf.assign(size_t(count) * size_t(row_stride), 0.f);
        pr.wv_buf.assign(size_t(count) * size_t(row_stride), 0.f);
    }

    auto build_prep_range = [&](int j0, int j1) {
        for (int ji = j0; ji < j1; ++ji) {
            const auto &jb = prep_jobs[size_t(ji)];
            const auto &dn = donors[jb.dk];
            auto &pr = prep[jb.dk];
            const int gv = pr.d_lo + jb.lv;
            const int up = jb.uphase;
            const int M = (sw - up + 1) / 2;
            const Sample *src = dn.frame->raw.data() + size_t(jb.lv) * size_t(sw);
            float *wdst = pr.w_buf.data() + size_t(jb.packed) * size_t(row_stride) + 3;
            float *wvdst = pr.wv_buf.data() + size_t(jb.packed) * size_t(row_stride) + 3;
            const float lqy_f = 2.f * float(gv) + 0.5f - 2.f * dn.shift.y - float(gqy0);
            const int ay = std::clamp(int(std::lround(float(gv) - dn.shift.y)) - y_lo, 0, h1_s - 1);
            const float *lo_row = lo_ch + size_t(ay) * size_t(sw);
            const float *hi_row = hi_ch + size_t(ay) * size_t(sw);
            const float dx = dn.shift.x;
            const int cw = (sw + 1) / 2;
            const uint8_t *cwt_row = dn.cell_wt ? (dn.cell_wt + size_t(ay >> 1) * size_t(cw)) : nullptr;

            for (int t = 0; t < M; ++t) {
                const int u = 2 * t + up;
                const float val = float(src[u]);
                const float qx_f = 2.f * float(u) + 0.5f - 2.f * dx;
                float wk = 1.f;
                if (!dn.is_anchor) {
                    const int ax = std::clamp(int(std::lround(float(u) - dx)), 0, sw - 1);
                    float w_cell = 1.f;
                    if (cwt_row) {
                        const uint8_t cw_val = cwt_row[ax >> 1];
                        if (cw_val == 0) {
                            wdst[t] = 0.f;
                            wvdst[t] = 0.f;
                            continue;
                        }
                        const float f = float(cw_val) * (1.f / 16.f);
                        w_cell = f;
                    }
                    const float lo_v = lo_row[ax], hi_v = hi_row[ax];
                    const float pv = sample_bilinear_2x(prior_ch, w2, h2_s, qx_f, lqy_f);
                    const float sig = noise.at(ch, int(pv));
                    const float out_env = std::max({0.f, lo_v - val, val - hi_v});
                    const float span = std::max(0.f, hi_v - lo_v);
                    float z = std::max(out_env / std::max(sig, 1.f),
                                       std::abs(val - pv) / std::max(sig + 0.25f * span, 1.f));
                    // Saturated-tap guard: reject clipped donor pixel where anchor is well below saturation.
                    if (src[u] >= Q && (float(Q) - pv) > 3.f * sig) z = 9.f;
                    const float r = std::clamp((4.f - std::min(z, 4.f)) * 0.5f, 0.f, 1.f);
                    wk = w_cell * r * r;
                }
                float sval = val;
                if (g2_guide) {
                    sval = val - sample_bilinear_2x(g2_guide, w2, h2_s, qx_f, lqy_f);
                }
                wdst[t] = wk;
                wvdst[t] = wk * sval;
            }
        }
    };

    const int n_jobs = int(prep_jobs.size());
    const int nw_prep = std::min(edge_fast::jobs, std::max(1, n_jobs / 4));
    if (nw_prep >= 2) {
        edge_fast::pool().parallel_blocks(n_jobs, nw_prep, [&](int b, int e, int) { build_prep_range(b, e); });
    } else if (n_jobs > 0) {
        build_prep_range(0, n_jobs);
    }

    // Precompute frame/phase-constant horizontal Gaussian weights (eliminates millions of exp() calls!).
    auto gauss = [&](float d) -> float {
        return (std::abs(d) <= kRad) ? std::exp(-d * d * inv2s2) : 0.f;
    };
    struct PhaseKernel {
        int s = 0;
        float kp[4]{}, kc[4]{}, kn[4]{};
        bool use_p = false, use_c = false, use_n = false;
    };
    std::vector<std::array<PhaseKernel, 2>> hkern(donors.size());
    for (size_t dk = 0; dk < donors.size(); ++dk) {
        const float dx = donors[dk].shift.x;
        for (int up = 0; up < 2; ++up) {
            auto &hk = hkern[dk][up];
            const float c0 = 2.f * float(up) + 0.5f - 2.f * dx;
            hk.s = int(std::floor(c0 * 0.25f));
            const float phi = c0 - 4.f * float(hk.s);
            float mp = 0.f, mc = 0.f, mn = 0.f;
            for (int p = 0; p < 4; ++p) {
                hk.kp[p] = gauss(float(p) - (phi - 4.f));
                hk.kc[p] = gauss(float(p) - phi);
                hk.kn[p] = gauss(float(p) - (phi + 4.f));
                mp = std::max(mp, hk.kp[p]);
                mc = std::max(mc, hk.kc[p]);
                mn = std::max(mn, hk.kn[p]);
            }
            hk.use_p = mp >= 1e-4f;
            hk.use_c = mc >= 1e-4f;
            hk.use_n = mn >= 1e-4f;
        }
    }

    auto gather_rows = [&](int ry0, int ry1) {
        std::vector<float> acc_row(static_cast<size_t>(w2));
        std::vector<float> wsum_row(static_cast<size_t>(w2));
        const int blocks4 = w2 / 4;
        for (int lqy = ry0; lqy < ry1; ++lqy) {
            const int gqy = gqy0 + lqy;
            const float *prow = prior_ch + size_t(lqy) * size_t(w2);
            const float *grow = g2_guide ? (g2_guide + size_t(lqy) * size_t(w2)) : nullptr;
            // Initialize accumulator with prior_ch (or prior_ch - g2_guide for chroma difference).
            if (!grow) {
                int x = 0;
#if defined(__aarch64__)
                const float32x4_t av = vdupq_n_f32(alpha);
                for (; x + 4 <= w2; x += 4) {
                    vst1q_f32(acc_row.data() + x, vmulq_f32(vld1q_f32(prow + x), av));
                    vst1q_f32(wsum_row.data() + x, av);
                }
#endif
                for (; x < w2; ++x) { acc_row[x] = prow[x] * alpha; wsum_row[x] = alpha; }
            } else {
                int x = 0;
#if defined(__aarch64__)
                const float32x4_t av = vdupq_n_f32(alpha);
                for (; x + 4 <= w2; x += 4) {
                    const float32x4_t dc = vsubq_f32(vld1q_f32(prow + x), vld1q_f32(grow + x));
                    vst1q_f32(acc_row.data() + x, vmulq_f32(dc, av));
                    vst1q_f32(wsum_row.data() + x, av);
                }
#endif
                for (; x < w2; ++x) { acc_row[x] = (prow[x] - grow[x]) * alpha; wsum_row[x] = alpha; }
            }

            for (size_t dk = 0; dk < donors.size(); ++dk) {
                const auto &dn = donors[dk];
                const auto &pr = prep[dk];
                // Donor global rows v such that |2*v + 0.5 - 2*sy - gqy| <= kRad
                const float v_center = 0.5f * (float(gqy) - 0.5f) + dn.shift.y;
                const int v_beg = std::max(pr.d_lo, int(std::ceil(v_center - 0.5f * kRad)));
                const int v_end = std::min(pr.d_hi - 1, int(std::floor(v_center + 0.5f * kRad)));
                for (int gv = v_beg; gv <= v_end; ++gv) {
                    const int packed = pr.row_map[size_t(gv - pr.d_lo)];
                    if (packed < 0) continue;
                    const float dy_2x = float(gqy) - (2.f * float(gv) + 0.5f - 2.f * dn.shift.y);
                    const float wy = gauss(dy_2x);
                    if (wy < 1e-4f) continue;

                    const int up = pr.row_uphase[size_t(packed)];
                    const int M = (sw - up + 1) / 2;
                    const auto &hk = hkern[dk][up];
                    const int s = hk.s;
                    const bool use_p = hk.use_p, use_c = hk.use_c, use_n = hk.use_n;
                    float kp[4], kc[4], kn[4];
                    for (int p = 0; p < 4; ++p) {
                        kp[p] = wy * hk.kp[p];
                        kc[p] = wy * hk.kc[p];
                        kn[p] = wy * hk.kn[p];
                    }

                    const float *w_ptr = pr.w_buf.data() + size_t(packed) * size_t(row_stride) + 3;
                    const float *wv_ptr = pr.wv_buf.data() + size_t(packed) * size_t(row_stride) + 3;
                    const int j_beg = std::max(0, s - 1);
                    const int j_end = std::min(blocks4, M + s + 1);
#if defined(__aarch64__)
                    const float32x4_t vkp = vld1q_f32(kp), vkc = vld1q_f32(kc), vkn = vld1q_f32(kn);
                    for (int j = j_beg; j < j_end; ++j) {
                        const int t = j - s;
                        float *ap = acc_row.data() + 4 * j;
                        float *wp = wsum_row.data() + 4 * j;
                        float32x4_t va = vld1q_f32(ap);
                        float32x4_t vw = vld1q_f32(wp);
                        if (use_p) {
                            va = vfmaq_n_f32(va, vkp, wv_ptr[t - 1]);
                            vw = vfmaq_n_f32(vw, vkp, w_ptr[t - 1]);
                        }
                        if (use_c) {
                            va = vfmaq_n_f32(va, vkc, wv_ptr[t]);
                            vw = vfmaq_n_f32(vw, vkc, w_ptr[t]);
                        }
                        if (use_n) {
                            va = vfmaq_n_f32(va, vkn, wv_ptr[t + 1]);
                            vw = vfmaq_n_f32(vw, vkn, w_ptr[t + 1]);
                        }
                        vst1q_f32(ap, va);
                        vst1q_f32(wp, vw);
                    }
#else
                    for (int j = j_beg; j < j_end; ++j) {
                        const int t = j - s;
                        float *ap = acc_row.data() + 4 * j;
                        float *wp = wsum_row.data() + 4 * j;
                        const float wp_m = w_ptr[t - 1], wv_m = wv_ptr[t - 1];
                        const float wp_0 = w_ptr[t],     wv_0 = wv_ptr[t];
                        const float wp_p = w_ptr[t + 1], wv_p = wv_ptr[t + 1];
                        for (int p = 0; p < 4; ++p) {
                            if (use_p) { ap[p] += kp[p] * wv_m; wp[p] += kp[p] * wp_m; }
                            if (use_c) { ap[p] += kc[p] * wv_0; wp[p] += kc[p] * wp_0; }
                            if (use_n) { ap[p] += kn[p] * wv_p; wp[p] += kn[p] * wp_p; }
                        }
                    }
#endif
                    // Odd-width tail (when w2 % 4 == 2, i.e. sw is odd).
                    for (int qx = blocks4 * 4; qx < w2; ++qx) {
                        const int j = qx >> 2, p = qx & 3, t = j - s;
                        if (t - 1 >= 0 && t - 1 < M && use_p) { acc_row[qx] += kp[p] * wv_ptr[t - 1]; wsum_row[qx] += kp[p] * w_ptr[t - 1]; }
                        if (t >= 0 && t < M && use_c)         { acc_row[qx] += kc[p] * wv_ptr[t];     wsum_row[qx] += kc[p] * w_ptr[t]; }
                        if (t + 1 >= 0 && t + 1 < M && use_n) { acc_row[qx] += kn[p] * wv_ptr[t + 1]; wsum_row[qx] += kn[p] * w_ptr[t + 1]; }
                    }
                }
            }

            float *dst = out.data() + size_t(lqy) * size_t(w2);
            float *cdst = cov_out ? (cov_out->data() + size_t(lqy) * size_t(w2)) : nullptr;
            const float qmax = float(Q);
            int x = 0;
#if defined(__aarch64__)
            const float32x4_t av = vdupq_n_f32(alpha), zero = vdupq_n_f32(0.f), vmax = vdupq_n_f32(qmax);
            for (; x + 4 <= w2; x += 4) {
                const float32x4_t vw = vld1q_f32(wsum_row.data() + x);
                float32x4_t val = vdivq_f32(vld1q_f32(acc_row.data() + x), vw);
                if (grow) val = vaddq_f32(val, vld1q_f32(grow + x));
                vst1q_f32(dst + x, vminq_f32(vmax, vmaxq_f32(zero, val)));
                if (cdst) vst1q_f32(cdst + x, vmaxq_f32(zero, vsubq_f32(vw, av)));
            }
#endif
            for (; x < w2; ++x) {
                float val = acc_row[x] / wsum_row[x];
                if (grow) val += grow[x];
                dst[x] = std::clamp(val, 0.f, qmax);
                if (cdst) cdst[x] = std::max(0.f, wsum_row[x] - alpha);
            }
        }
    };

    const int nw = std::min(edge_fast::jobs, std::max(1, h2_s / 8));
    if (nw >= 2) {
        edge_fast::pool().parallel_blocks(h2_s, nw, [&](int b, int e, int) { gather_rows(b, e); });
    } else {
        gather_rows(0, h2_s);
    }
}

// Empirical-Bayes Wiener noise-gated blend across all 3 RGB channels simultaneously.
// Precomputes shared tau * sigma_g^2 / max(w_cov, 0.35) once per pixel and runs 4-wide NEON!
void wiener_blend_rgb(std::array<std::vector<float>, 3> &s2,
                      const std::array<std::vector<float>, 3> &p2,
                      const std::vector<float> &w_cov,
                      const Noise &noise, int w2, int h2) {
    const size_t n = size_t(w2) * size_t(h2);
    constexpr float kTau = 2.0f;
    constexpr float kInv9 = 1.f / 9.f;
    float tau_sig2[128];
    for (int j = 0; j < 128; ++j) tau_sig2[j] = kTau * noise.sigma[1][j] * noise.sigma[1][j];

    std::vector<float> thr_map(n);
    std::array<std::vector<float>, 3> e_h;
    for (int c = 0; c < 3; ++c) e_h[c].resize(n);

    auto prepass = [&](int y0, int y1) {
        std::vector<float> d2_row(static_cast<size_t>(w2));
        for (int y = y0; y < y1; ++y) {
            const size_t row = size_t(y) * size_t(w2);
            const float *gp = p2[1].data() + row;
            const float *wp = w_cov.data() + row;
            float *tp = thr_map.data() + row;
            // Shared noise-threshold map: tau * sigma(G)^2 / max(w_cov, 0.35)
            int x = 0;
#if defined(__aarch64__)
            const float32x4_t wmin = vdupq_n_f32(0.35f);
            const int32x4_t zero_i = vdupq_n_s32(0), max_i = vdupq_n_s32(127);
            for (; x + 4 <= w2; x += 4) {
                const int32x4_t bi = vminq_s32(vshrq_n_s32(vmaxq_s32(vcvtq_s32_f32(vld1q_f32(gp + x)), zero_i), 8), max_i);
                float32x4_t ts;
                const int32_t hi = vmaxvq_s32(bi);
                if (vminvq_s32(bi) == hi) [[likely]] {
                    ts = vdupq_n_f32(tau_sig2[hi]);
                } else {
                    ts = vdupq_n_f32(tau_sig2[vgetq_lane_s32(bi, 0)]);
                    ts = vsetq_lane_f32(tau_sig2[vgetq_lane_s32(bi, 1)], ts, 1);
                    ts = vsetq_lane_f32(tau_sig2[vgetq_lane_s32(bi, 2)], ts, 2);
                    ts = vsetq_lane_f32(tau_sig2[vgetq_lane_s32(bi, 3)], ts, 3);
                }
                vst1q_f32(tp + x, vdivq_f32(ts, vmaxq_f32(vld1q_f32(wp + x), wmin)));
            }
#endif
            for (; x < w2; ++x) {
                const int b = std::clamp(int(gp[x]) >> 8, 0, 127);
                tp[x] = tau_sig2[b] / std::max(wp[x], 0.35f);
            }

            // Horizontal 3-tap energy per channel
            for (int c = 0; c < 3; ++c) {
                const float *sp = s2[c].data() + row, *pp = p2[c].data() + row;
                float *d2 = d2_row.data();
                int xi = 0;
#if defined(__aarch64__)
                for (; xi + 4 <= w2; xi += 4) {
                    const float32x4_t d = vsubq_f32(vld1q_f32(sp + xi), vld1q_f32(pp + xi));
                    vst1q_f32(d2 + xi, vmulq_f32(d, d));
                }
#endif
                for (; xi < w2; ++xi) { const float d = sp[xi] - pp[xi]; d2[xi] = d * d; }
                float *dst = e_h[c].data() + row;
                dst[0] = d2[0] + d2[0] + d2[std::min(1, w2 - 1)];
                int xm = 1;
#if defined(__aarch64__)
                for (; xm + 4 < w2; xm += 4) {
                    const float32x4_t a = vld1q_f32(d2 + xm - 1);
                    const float32x4_t b = vld1q_f32(d2 + xm);
                    const float32x4_t d = vld1q_f32(d2 + xm + 1);
                    vst1q_f32(dst + xm, vaddq_f32(vaddq_f32(a, b), d));
                }
#endif
                for (; xm < w2 - 1; ++xm) dst[xm] = d2[xm - 1] + d2[xm] + d2[xm + 1];
                if (w2 > 1) dst[w2 - 1] = d2[w2 - 2] + d2[w2 - 1] + d2[w2 - 1];
            }
        }
    };

    auto blend = [&](int y0, int y1) {
        const float qmax = float(Q);
        for (int y = y0; y < y1; ++y) {
            const size_t rm = size_t(std::max(0, y - 1)) * size_t(w2);
            const size_t rc = size_t(y) * size_t(w2);
            const size_t rp = size_t(std::min(h2 - 1, y + 1)) * size_t(w2);
            const float *tp = thr_map.data() + rc;
            for (int c = 0; c < 3; ++c) {
                const float *e0 = e_h[c].data() + rm, *e1 = e_h[c].data() + rc, *e2 = e_h[c].data() + rp;
                float *sp = s2[c].data() + rc;
                const float *pp = p2[c].data() + rc;
                int x = 0;
#if defined(__aarch64__)
                const float32x4_t inv9 = vdupq_n_f32(kInv9), eps = vdupq_n_f32(1e-6f);
                const float32x4_t zero = vdupq_n_f32(0.f), vmax = vdupq_n_f32(qmax);
                for (; x + 4 <= w2; x += 4) {
                    const float32x4_t e = vmulq_f32(vaddq_f32(vaddq_f32(vld1q_f32(e0 + x), vld1q_f32(e1 + x)), vld1q_f32(e2 + x)), inv9);
                    const float32x4_t g = vdivq_f32(vmaxq_f32(zero, vsubq_f32(e, vld1q_f32(tp + x))), vaddq_f32(e, eps));
                    const float32x4_t pv = vld1q_f32(pp + x);
                    const float32x4_t sv = vld1q_f32(sp + x);
                    const float32x4_t res = vfmaq_f32(pv, g, vsubq_f32(sv, pv));
                    vst1q_f32(sp + x, vminq_f32(vmax, vmaxq_f32(zero, res)));
                }
#endif
                for (; x < w2; ++x) {
                    const float e = (e0[x] + e1[x] + e2[x]) * kInv9;
                    const float g = std::max(0.f, e - tp[x]) / (e + 1e-6f);
                    sp[x] = std::clamp(pp[x] + g * (sp[x] - pp[x]), 0.f, qmax);
                }
            }
        }
    };

    const int nw = std::min(edge_fast::jobs, std::max(1, h2 / 8));
    if (nw >= 2) {
        edge_fast::pool().parallel_blocks(h2, nw, [&](int b, int e, int) { prepass(b, e); });
        edge_fast::pool().parallel_blocks(h2, nw, [&](int b, int e, int) { blend(b, e); });
    } else {
        prepass(0, h2);
        blend(0, h2);
    }
}

// Encode planar 2x RGB rows [ry_beg, ry_end) into interleaved uint16 TIFF rows and write to `out`.
void emit_2x_rows(const std::array<std::vector<float>, 3> &rgb2, int w2, int ry_beg, int ry_end,
                  Writer &out) {
    const int n_rows = ry_end - ry_beg;
    if (n_rows <= 0) return;
    std::vector<uint16_t> buf(size_t(n_rows) * size_t(w2) * 3u);
    constexpr float kScale = 65535.f / float(Q);
    auto conv = [&](int b, int e) {
        const float qmax = float(Q);
        for (int i = b; i < e; ++i) {
            const size_t srow = size_t(ry_beg + i) * size_t(w2);
            const float *r = rgb2[0].data() + srow;
            const float *g = rgb2[1].data() + srow;
            const float *bl = rgb2[2].data() + srow;
            uint16_t *dst = buf.data() + size_t(i) * size_t(w2) * 3u;
            int x = 0;
#if defined(__aarch64__)
            const float32x4_t zero = vdupq_n_f32(0.f), vmax = vdupq_n_f32(qmax), sc = vdupq_n_f32(kScale);
            for (; x + 4 <= w2; x += 4) {
                uint16x4x3_t pkt;
                pkt.val[0] = vmovn_u32(vcvtnq_u32_f32(vmulq_f32(vminq_f32(vmax, vmaxq_f32(zero, vld1q_f32(r + x))), sc)));
                pkt.val[1] = vmovn_u32(vcvtnq_u32_f32(vmulq_f32(vminq_f32(vmax, vmaxq_f32(zero, vld1q_f32(g + x))), sc)));
                pkt.val[2] = vmovn_u32(vcvtnq_u32_f32(vmulq_f32(vminq_f32(vmax, vmaxq_f32(zero, vld1q_f32(bl + x))), sc)));
                vst3_u16(dst + size_t(x) * 3u, pkt);
            }
#endif
            for (; x < w2; ++x) {
                dst[3 * x + 0] = uint16_t(std::lround(std::clamp(r[x], 0.f, qmax) * kScale));
                dst[3 * x + 1] = uint16_t(std::lround(std::clamp(g[x], 0.f, qmax) * kScale));
                dst[3 * x + 2] = uint16_t(std::lround(std::clamp(bl[x], 0.f, qmax) * kScale));
            }
        }
    };
    const int nw = std::min(edge_fast::jobs, std::max(1, n_rows / 4));
    if (nw >= 2) {
        edge_fast::pool().parallel_blocks(n_rows, nw, [&](int b, int e, int) { conv(b, e); });
    } else {
        conv(0, n_rows);
    }
    out.rows(buf.data(), n_rows);
}

// Stripe-fused 20-tap 3-phase symmetric Kaiser-Sinc 4:3 decimator onto exact 1.5x area grid.
// Emits global 1.5x rows [m_beg, m_end) from local 2x stripe starting at global 2x row `gqy0`.
void emit_15x_rows(const std::array<std::vector<float>, 3> &rgb2, int w2, int h2_s, int gqy0,
                   int global_h2, int w15, int m_beg, int m_end, Writer &out) {
    const int n_out = m_end - m_beg;
    if (n_out <= 0) return;
    const auto &kt = kaiser43();

    // Horizontal pass: only compute 2x rows actually touched by [m_beg, m_end) vertical taps!
    auto base_q = [](int m) -> int {
        const int p = m % 3;
        return 4 * (m / 3) + (p == 0 ? 0 : (p == 1 ? 1 : 3));
    };
    const int gq_min = std::max(0, base_q(m_beg) - (Kaiser43Table::kHalf - 1));
    const int gq_max = std::min(global_h2 - 1, base_q(m_end - 1) + Kaiser43Table::kHalf);
    const int lq_beg = std::clamp(gq_min - gqy0, 0, h2_s - 1);
    const int lq_end = std::clamp(gq_max - gqy0 + 1, lq_beg + 1, h2_s);
    const int h_tmp = lq_end - lq_beg;

    std::array<std::vector<float>, 3> htmp;
    for (int c = 0; c < 3; ++c) htmp[c].resize(size_t(h_tmp) * size_t(w15));

    auto horiz = [&](int r0, int r1) {
        // Interior m range where all 20 taps [base - 9, base + 10] are strictly in [0, w2).
        int m_in_beg = 0;
        while (m_in_beg < w15 && base_q(m_in_beg) - (Kaiser43Table::kHalf - 1) < 0) ++m_in_beg;
        int m_in_end = w15;
        while (m_in_end > m_in_beg && base_q(m_in_end - 1) + Kaiser43Table::kHalf >= w2) --m_in_end;
        int m_tri_beg = m_in_beg;
        while (m_tri_beg < m_in_end && (m_tri_beg % 3) != 0) ++m_tri_beg;
        const int m_tri_end =
            (m_tri_beg < m_in_end) ? (m_tri_beg + ((m_in_end - m_tri_beg) / 3) * 3) : m_tri_beg;
#if defined(__aarch64__)
        const float32x4_t w00 = vld1q_f32(kt.w[0] + 0),  w01 = vld1q_f32(kt.w[0] + 4),
                          w02 = vld1q_f32(kt.w[0] + 8),  w03 = vld1q_f32(kt.w[0] + 12),
                          w04 = vld1q_f32(kt.w[0] + 16);
        const float32x4_t w10 = vld1q_f32(kt.w[1] + 0),  w11 = vld1q_f32(kt.w[1] + 4),
                          w12 = vld1q_f32(kt.w[1] + 8),  w13 = vld1q_f32(kt.w[1] + 12),
                          w14 = vld1q_f32(kt.w[1] + 16);
        const float32x4_t w20 = vld1q_f32(kt.w[2] + 0),  w21 = vld1q_f32(kt.w[2] + 4),
                          w22 = vld1q_f32(kt.w[2] + 8),  w23 = vld1q_f32(kt.w[2] + 12),
                          w24 = vld1q_f32(kt.w[2] + 16);
#endif
        for (int ri = r0; ri < r1; ++ri) {
            const int lqy = lq_beg + ri;
            for (int c = 0; c < 3; ++c) {
                const float *src = rgb2[c].data() + size_t(lqy) * size_t(w2);
                float *dst = htmp[c].data() + size_t(ri) * size_t(w15);
                // Left edge (clamped)
                for (int m = 0; m < m_tri_beg; ++m) {
                    const int p = m % 3, bq = base_q(m);
                    float s = 0.f;
                    for (int ti = 0; ti < Kaiser43Table::kTaps; ++ti) {
                        const int idx = std::clamp(bq + ti - (Kaiser43Table::kHalf - 1), 0, w2 - 1);
                        s += kt.w[p][ti] * src[idx];
                    }
                    dst[m] = s;
                }
                // Interior in 3-phase triplets (bq advances by +4 per 3 outputs, zero div/mod).
                int bq = base_q(m_tri_beg) - (Kaiser43Table::kHalf - 1);
                for (int m = m_tri_beg; m < m_tri_end; m += 3, bq += 4) {
                    const float *sp0 = src + bq;
                    const float *sp1 = sp0 + 1;
                    const float *sp2 = sp0 + 3;
#if defined(__aarch64__)
                    float32x4_t a0 = vmulq_f32(vld1q_f32(sp0),      w00);
                    float32x4_t a1 = vmulq_f32(vld1q_f32(sp1),      w10);
                    float32x4_t a2 = vmulq_f32(vld1q_f32(sp2),      w20);
                    a0 = vfmaq_f32(a0, vld1q_f32(sp0 + 4),  w01);
                    a1 = vfmaq_f32(a1, vld1q_f32(sp1 + 4),  w11);
                    a2 = vfmaq_f32(a2, vld1q_f32(sp2 + 4),  w21);
                    a0 = vfmaq_f32(a0, vld1q_f32(sp0 + 8),  w02);
                    a1 = vfmaq_f32(a1, vld1q_f32(sp1 + 8),  w12);
                    a2 = vfmaq_f32(a2, vld1q_f32(sp2 + 8),  w22);
                    a0 = vfmaq_f32(a0, vld1q_f32(sp0 + 12), w03);
                    a1 = vfmaq_f32(a1, vld1q_f32(sp1 + 12), w13);
                    a2 = vfmaq_f32(a2, vld1q_f32(sp2 + 12), w23);
                    a0 = vfmaq_f32(a0, vld1q_f32(sp0 + 16), w04);
                    a1 = vfmaq_f32(a1, vld1q_f32(sp1 + 16), w14);
                    a2 = vfmaq_f32(a2, vld1q_f32(sp2 + 16), w24);
                    dst[m + 0] = vaddvq_f32(a0);
                    dst[m + 1] = vaddvq_f32(a1);
                    dst[m + 2] = vaddvq_f32(a2);
#else
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                    for (int ti = 0; ti < Kaiser43Table::kTaps; ++ti) {
                        s0 += kt.w[0][ti] * sp0[ti];
                        s1 += kt.w[1][ti] * sp1[ti];
                        s2 += kt.w[2][ti] * sp2[ti];
                    }
                    dst[m + 0] = s0;
                    dst[m + 1] = s1;
                    dst[m + 2] = s2;
#endif
                }
                // Right edge (clamped)
                for (int m = m_tri_end; m < w15; ++m) {
                    const int p = m % 3, bq_e = base_q(m);
                    float s = 0.f;
                    for (int ti = 0; ti < Kaiser43Table::kTaps; ++ti) {
                        const int idx = std::clamp(bq_e + ti - (Kaiser43Table::kHalf - 1), 0, w2 - 1);
                        s += kt.w[p][ti] * src[idx];
                    }
                    dst[m] = s;
                }
            }
        }
    };

    const int nw_h = std::min(edge_fast::jobs, std::max(1, h_tmp / 4));
    if (nw_h >= 2) {
        edge_fast::pool().parallel_blocks(h_tmp, nw_h, [&](int b, int e, int) { horiz(b, e); });
    } else {
        horiz(0, h_tmp);
    }

    // Vertical pass (16-float cache-line register-tiled across all 20 taps -> zero acc reload traffic)
    // + uint16 RGB encode straight into output buffer.
    std::vector<uint16_t> buf(size_t(n_out) * size_t(w15) * 3u);
    constexpr float kScale = 65535.f / float(Q);
    auto vert = [&](int o0, int o1) {
        std::array<std::vector<float>, 3> acc;
        for (int c = 0; c < 3; ++c) acc[c].resize(size_t(w15));
        const float qmax = float(Q);
        for (int oi = o0; oi < o1; ++oi) {
            const int m = m_beg + oi;
            const int p = m % 3, bq = base_q(m);
            const float *wp = kt.w[p];
            int tap_ri[Kaiser43Table::kTaps];
            for (int ti = 0; ti < Kaiser43Table::kTaps; ++ti) {
                const int gq = std::clamp(bq + ti - (Kaiser43Table::kHalf - 1), 0, global_h2 - 1);
                tap_ri[ti] = std::clamp(gq - gqy0 - lq_beg, 0, h_tmp - 1);
            }
            for (int c = 0; c < 3; ++c) {
                const float *rowp[Kaiser43Table::kTaps];
                for (int ti = 0; ti < Kaiser43Table::kTaps; ++ti) {
                    rowp[ti] = htmp[c].data() + size_t(tap_ri[ti]) * size_t(w15);
                }
                float *dp = acc[c].data();
                int x = 0;
#if defined(__aarch64__)
                for (; x + 16 <= w15; x += 16) {
                    const float w0 = wp[0];
                    float32x4_t a0 = vmulq_n_f32(vld1q_f32(rowp[0] + x),      w0);
                    float32x4_t a1 = vmulq_n_f32(vld1q_f32(rowp[0] + x + 4),  w0);
                    float32x4_t a2 = vmulq_n_f32(vld1q_f32(rowp[0] + x + 8),  w0);
                    float32x4_t a3 = vmulq_n_f32(vld1q_f32(rowp[0] + x + 12), w0);
                    for (int ti = 1; ti < Kaiser43Table::kTaps; ++ti) {
                        const float wt = wp[ti];
                        const float *sp = rowp[ti] + x;
                        a0 = vfmaq_n_f32(a0, vld1q_f32(sp),      wt);
                        a1 = vfmaq_n_f32(a1, vld1q_f32(sp + 4),  wt);
                        a2 = vfmaq_n_f32(a2, vld1q_f32(sp + 8),  wt);
                        a3 = vfmaq_n_f32(a3, vld1q_f32(sp + 12), wt);
                    }
                    vst1q_f32(dp + x,      a0);
                    vst1q_f32(dp + x + 4,  a1);
                    vst1q_f32(dp + x + 8,  a2);
                    vst1q_f32(dp + x + 12, a3);
                }
                for (; x + 4 <= w15; x += 4) {
                    float32x4_t a0 = vmulq_n_f32(vld1q_f32(rowp[0] + x), wp[0]);
                    for (int ti = 1; ti < Kaiser43Table::kTaps; ++ti) {
                        a0 = vfmaq_n_f32(a0, vld1q_f32(rowp[ti] + x), wp[ti]);
                    }
                    vst1q_f32(dp + x, a0);
                }
#endif
                for (; x < w15; ++x) {
                    float s = wp[0] * rowp[0][x];
                    for (int ti = 1; ti < Kaiser43Table::kTaps; ++ti) s += wp[ti] * rowp[ti][x];
                    dp[x] = s;
                }
            }
            uint16_t *dst = buf.data() + size_t(oi) * size_t(w15) * 3u;
            const float *r = acc[0].data(), *g = acc[1].data(), *bl = acc[2].data();
            int x = 0;
#if defined(__aarch64__)
            const float32x4_t zero = vdupq_n_f32(0.f), vmax = vdupq_n_f32(qmax), sc = vdupq_n_f32(kScale);
            for (; x + 4 <= w15; x += 4) {
                uint16x4x3_t pkt;
                pkt.val[0] = vmovn_u32(vcvtnq_u32_f32(vmulq_f32(vminq_f32(vmax, vmaxq_f32(zero, vld1q_f32(r + x))), sc)));
                pkt.val[1] = vmovn_u32(vcvtnq_u32_f32(vmulq_f32(vminq_f32(vmax, vmaxq_f32(zero, vld1q_f32(g + x))), sc)));
                pkt.val[2] = vmovn_u32(vcvtnq_u32_f32(vmulq_f32(vminq_f32(vmax, vmaxq_f32(zero, vld1q_f32(bl + x))), sc)));
                vst3_u16(dst + size_t(x) * 3u, pkt);
            }
#endif
            for (; x < w15; ++x) {
                dst[3 * x + 0] = uint16_t(std::lround(std::clamp(r[x], 0.f, qmax) * kScale));
                dst[3 * x + 1] = uint16_t(std::lround(std::clamp(g[x], 0.f, qmax) * kScale));
                dst[3 * x + 2] = uint16_t(std::lround(std::clamp(bl[x], 0.f, qmax) * kScale));
            }
        }
    };

    const int nw_v = std::min(edge_fast::jobs, std::max(1, n_out / 4));
    if (nw_v >= 2) {
        edge_fast::pool().parallel_blocks(n_out, nw_v, [&](int b, int e, int) { vert(b, e); });
    } else {
        vert(0, n_out);
    }
    out.rows(buf.data(), n_out);
}

inline float wrap_mod2(float v) {
    float r = std::fmod(v + 1.f, 2.f);
    if (r < 0.f) r += 2.f;
    return std::abs(r - 1.f);
}

}  // namespace

bayer1x::Result run_sr_pipeline(const char *dst, const std::vector<const char *> &paths,
                                int threads, bool force_nef, bool quiet, bayer1x::Scale scale) {
    auto start = Clock::now();
    Times t;
    require(threads >= 1 && threads <= 64, "threads must be in 1..64");
    require(!paths.empty() && paths.size() <= 4095, "need 1..4095 frames (16-bit weight sum)");
    edge_fast::jobs = threads;
#ifdef BAYER1X_WITH_NEF
    streamraw::nef_input = force_nef;
    streamraw::burst_inputs = paths.size();
    streamraw::decode_threads = threads;
    direct_io::stats = direct_io::Counts{};
#else
    (void)force_nef;
#endif
    struct stat output{};
    bool exists = !stat(dst, &output);
    CalibrationBank calibration(size_t(edge_fast::strip_budget()) * sizeof(Sample));
    std::vector<std::unique_ptr<Dng>> dng;
    dng.reserve(paths.size());
    for (const auto *p : paths) {
        struct stat input{};
        require(!exists || stat(p, &input) || output.st_dev != input.st_dev || output.st_ino != input.st_ino,
                "choose an output distinct from every input");
        try {
            dng.push_back(std::make_unique<Dng>(p, t, calibration));
            if (dng.size() > 1) same_burst(dng[0]->m, dng.back()->m);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string(p) + ": " + e.what());
        }
    }

    const auto &meta = dng[0]->m;
    const int sw = meta.w, sh = meta.h;
    const bool is_15x = (scale == bayer1x::Scale::X1_5);
    const int out_w = is_15x ? ((3 * sw) / 2) : (2 * sw);
    const int out_h = is_15x ? ((3 * sh) / 2) : (2 * sh);
    Meta out_meta = meta;
    out_meta.w = out_w;
    out_meta.h = out_h;

    const bool batch_compressed = (paths.size() > 1 && threads >= 4 && dng[0]->compressed());
    Noise noise;
    std::vector<Shift> shifts(paths.size());
    std::vector<bool> phase_diverse(paths.size(), false);
    if (batch_compressed && sw > 160) {
        auto all_p = sr_patches_batched(dng, t);
        noise = noise_model(all_p[0]);
        auto ref_g = sr_guides(all_p[0]);
        for (size_t k = 1; k < paths.size(); ++k) {
            auto begin = Clock::now();
            const Shift s0 = registration(ref_g, sr_guides(all_p[k]), noise);
            shifts[k] = sr_refine_shift(all_p[0], all_p[k], noise, s0);
            t.align += ms(begin);
            all_p[k].clear();
            phase_diverse[k] = std::hypot(wrap_mod2(shifts[k].x), wrap_mod2(shifts[k].y)) >= 0.12f;
        }
        all_p[0].clear();
    } else {
        auto a = sr_patches(*dng[0]);
        noise = noise_model(a);
        auto ref_g = sr_guides(a);
        for (size_t k = 1; k < paths.size(); ++k) {
            auto p = sr_patches(*dng[k]);
            auto begin = Clock::now();
            const Shift s0 = registration(ref_g, sr_guides(p), noise);
            shifts[k] = sr_refine_shift(a, p, noise, s0);
            t.align += ms(begin);
            phase_diverse[k] = std::hypot(wrap_mod2(shifts[k].x), wrap_mod2(shifts[k].y)) >= 0.12f;
        }
        a.clear();
    }

    // Thread-independent bounded stripe height (multiple of 4 native rows so 1.5x emits exact
    // integer rows per stripe and -j 1..64 produces 100% SHA-256 identical output).
    // On 45MP Z8 (sw=8256): rows=60 -> h2_s=144..160 -> ~83 MiB SR working set (A53x2 safe)
    // and 144..160 full 16K-px rows per stripe (saturates 8-10 workstation cores cleanly).
    const int rows = std::max(8, std::min(64, (524288 / std::max(1, sw)) & ~3));
    const int pad_1x = is_15x ? 10 : 6;  // 10 native = 20 2x-rows (>= 10-tap 4:3 Kaiser + Wiener + splat)
    const int bands = (sh + rows - 1) / rows;
    std::vector<double> support(paths.size(), 0.0);
    std::vector<double> support_den(paths.size(), 0.0);

    Writer out(dst, out_meta, t);
    for (int y = 0; y < sh; y += rows) {
        const int end = std::min(sh, y + rows);
        const int y_lo = std::max(0, y - pad_1x);
        const int y_hi = std::min(sh, end + pad_1x);
        const int h1_s = y_hi - y_lo;
        const int next_y_lo = (end < sh) ? std::max(0, end - pad_1x) : -1;

        // Read anchor and active donors on [y_lo, y_hi) (with adc halo carry for NEF).
        Frame anchor;
        struct LoadedDonor {
            size_t k = 0;
            int d_lo = 0;
            Frame frame;
        };
        std::vector<LoadedDonor> loaded;
        loaded.reserve(paths.size() > 1 ? paths.size() - 1 : 0);

        struct DonorPlan {
            size_t k;
            int sy, d_lo, d_hi, next_d;
        };
        std::vector<DonorPlan> plans;
        plans.reserve(paths.size() > 1 ? paths.size() - 1 : 0);
        for (size_t k = 1; k < paths.size(); ++k) {
            const int sy = 2 * int(std::floor(shifts[k].y / 2.f));
            const int ey = (shifts[k].y != float(sy)) ? 2 : 0;
            const int d_lo = std::clamp(y_lo + sy - 2, 0, sh);
            const int d_hi = std::clamp(y_hi + sy + ey + 3, d_lo, sh);
            if (d_hi <= d_lo) continue;
            int next_d = -1;
            if (next_y_lo >= 0) {
                const int nd = std::clamp(next_y_lo + sy - 2, 0, sh);
                if (nd >= d_lo && nd <= d_hi) next_d = nd;
            }
            plans.push_back({k, sy, d_lo, d_hi, next_d});
        }

        const int next_anc = (next_y_lo >= y_lo && next_y_lo <= y_hi) ? next_y_lo : -1;
        if (batch_compressed) {
            constexpr size_t kStripeBatch = 4u;
            std::vector<Dng::BatchRect> reqs;
            reqs.reserve(kStripeBatch);
            reqs.push_back({dng[0].get(), 0, y_lo, sw, h1_s, next_anc});
            const size_t first_d = std::min(plans.size(), kStripeBatch - 1u);
            for (size_t j = 0; j < first_d; ++j) {
                reqs.push_back({dng[plans[j].k].get(), 0, plans[j].d_lo, sw,
                                plans[j].d_hi - plans[j].d_lo, plans[j].next_d});
            }
            auto b0 = Dng::rect_batch(reqs, t);
            anchor = std::move(b0[0]);
            for (size_t j = 0; j < first_d; ++j) {
                loaded.push_back({plans[j].k, plans[j].d_lo, std::move(b0[j + 1])});
            }
            size_t di = first_d;
            while (di < plans.size()) {
                const size_t take = std::min(kStripeBatch, plans.size() - di);
                reqs.clear();
                for (size_t j = 0; j < take; ++j) {
                    const auto &pl = plans[di + j];
                    reqs.push_back({dng[pl.k].get(), 0, pl.d_lo, sw, pl.d_hi - pl.d_lo, pl.next_d});
                }
                auto batch = Dng::rect_batch(reqs, t);
                for (size_t j = 0; j < take; ++j) {
                    loaded.push_back({plans[di + j].k, plans[di + j].d_lo, std::move(batch[j])});
                }
                di += take;
            }
        } else {
            anchor = dng[0]->rect(0, y_lo, sw, h1_s, next_anc);
            for (const auto &pl : plans) {
                loaded.push_back({pl.k, pl.d_lo, dng[pl.k]->rect(0, pl.d_lo, sw, pl.d_hi - pl.d_lo, pl.next_d)});
            }
        }

        // Step 1: Build denoised 1x fused anchor on [y_lo, y_hi) + capture per-donor 2x2 cell weights.
        auto fb = Clock::now();
        Frame anchor_fused = anchor;
        std::vector<double> stripe_mw(loaded.size(), 1.0);
        std::vector<std::vector<uint8_t>> donor_cell_wt(loaded.size());
        if (!loaded.empty()) {
            Accumulator sums(anchor);
            std::vector<uint16_t> prev_w(sums.weight.size());
            for (size_t i = 0; i < loaded.size(); ++i) {
                const auto &ld = loaded[i];
                std::memcpy(prev_w.data(), sums.weight.data(), prev_w.size() * sizeof(uint16_t));
                const double mw = sums.accept(anchor, ld.frame, noise, shifts[ld.k], threads, y_lo - ld.d_lo, nullptr);
                donor_cell_wt[i].resize(prev_w.size());
                uint8_t *dw = donor_cell_wt[i].data();
                const uint16_t *cur_w = sums.weight.data();
                const uint16_t *old_w = prev_w.data();
                for (size_t ci = 0; ci < prev_w.size(); ++ci) {
                    dw[ci] = uint8_t(cur_w[ci] - old_w[ci]);
                }
                stripe_mw[i] = mw;
                support[ld.k] += mw * double(end - y);
                support_den[ld.k] += double(end - y);
            }
            sums.finish(anchor_fused);
        }
        t.fuse += ms(fb);

        // Step 2: Fast 1x edge-directed demosaic + exact area-grid 1x->2x Catmull-Rom prior P_2x.
        auto db = Clock::now();
        std::vector<float> rgb1(size_t(h1_s) * size_t(sw) * 3u);
        demosaic_to_float(anchor_fused, 0, h1_s, noise, rgb1.data());

        std::array<std::vector<float>, 3> p2;
        upsample_area_2x_catmull(rgb1.data(), sw, h1_s, p2);

        // Select phase-diverse, well-aligned donors for multi-frame 2x sub-pixel splatting.
        // Locked/tripod bursts (zero CFA phase diversity) or grossly misaligned rolling-shutter frames
        // fall back seamlessly to the denoised 1x Catmull-Rom prior P_2x with zero artifacts.
        std::vector<StripeDonor> sr_donors;
        sr_donors.reserve(loaded.size() + 1);
        int n_diverse_active = 0;
        for (size_t i = 0; i < loaded.size(); ++i) {
            const auto &ld = loaded[i];
            if (phase_diverse[ld.k] && stripe_mw[i] >= 0.45) {
                ++n_diverse_active;
            }
        }

        std::array<std::vector<float>, 3> out2;
        if (n_diverse_active > 0) {
            sr_donors.push_back({&anchor, y_lo, Shift{0.f, 0.f}, true, nullptr});
            for (size_t i = 0; i < loaded.size(); ++i) {
                const auto &ld = loaded[i];
                if (phase_diverse[ld.k] && stripe_mw[i] >= 0.45) {
                    sr_donors.push_back({&ld.frame, ld.d_lo, shifts[ld.k], false, donor_cell_wt[i].data()});
                }
            }
            std::array<std::vector<float>, 3> lo3, hi3;
            compute_envelope_3x3(rgb1.data(), sw, h1_s, lo3, hi3);
            rgb1.clear();
            rgb1.shrink_to_fit();

            const int w2 = 2 * sw, h2_s = 2 * h1_s;
            std::vector<float> w_cov;
            // Pass A: Super-resolve Green directly (sigma = 0.36 1x-px, alpha = 0.25).
            splat_2x_channel(sr_donors, meta, noise, y_lo, h1_s, sw, 1,
                             0.36f, 0.25f, p2[1].data(), lo3[1].data(), hi3[1].data(),
                             nullptr, out2[1], &w_cov);
            // Pass B: Green-guided colour-difference (R - G_2x, B - G_2x) splat (sigma = 0.45, alpha = 0.30).
            splat_2x_channel(sr_donors, meta, noise, y_lo, h1_s, sw, 0,
                             0.45f, 0.30f, p2[0].data(), lo3[0].data(), hi3[0].data(),
                             out2[1].data(), out2[0], nullptr);
            splat_2x_channel(sr_donors, meta, noise, y_lo, h1_s, sw, 2,
                             0.45f, 0.30f, p2[2].data(), lo3[2].data(), hi3[2].data(),
                             out2[1].data(), out2[2], nullptr);

            // Empirical-Bayes Wiener noise-gated detail blend against denoised P_2x (vectorized RGB).
            wiener_blend_rgb(out2, p2, w_cov, noise, w2, h2_s);
        } else {
            out2 = std::move(p2);
        }

        const double io_before = t.output;
        if (is_15x) {
            const int m_beg = (3 * y) / 2;
            const int m_end = (end == sh) ? out_h : (3 * end) / 2;
            emit_15x_rows(out2, 2 * sw, 2 * h1_s, 2 * y_lo, 2 * sh, out_w, m_beg, m_end, out);
        } else {
            emit_2x_rows(out2, 2 * sw, 2 * (y - y_lo), 2 * (end - y_lo), out);
        }
        t.render += ms(db) - (t.output - io_before);
    }

    for (size_t k = 1; k < paths.size(); ++k) {
        if (support_den[k] > 0.0) support[k] /= support_den[k];
    }
    out.finish();
    auto wall = ms(start);
#ifdef _WIN32
    const long rss_kib = 0;
#else
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    const long rss_kib = usage.ru_maxrss / 1024;
#else
    const long rss_kib = usage.ru_maxrss;
#endif
#endif
    if (!quiet) {
        std::fprintf(stderr,
                     "{\"calibration_tables\":%zu,\"calibration_hits\":%zu,\"calibration_peak_bytes\":%zu}\n",
                     calibration.builds, calibration.hits, calibration.peak);
#ifdef BAYER1X_WITH_NEF
        direct_io::stats.emit();
#endif
        for (size_t i = 1; i < paths.size(); i++)
            std::fprintf(stderr, "{\"frame\":%zu,\"source_dx\":%.4f,\"source_dy\":%.4f,\"mean_weight_over_stripes\":%.6f}\n",
                         i, shifts[i].x, shifts[i].y, support[i]);
        std::fprintf(stderr,
                     "{\"scale\":\"%s\",\"frames\":%zu,\"width\":%d,\"height\":%d,\"orientation\":%d,\"bands\":%d,\"threads\":%d,"
                     "\"read_bytes\":%llu,\"write_bytes\":%llu,\"read_ms\":%.3f,\"write_ms\":%.3f,"
                     "\"compute_ms\":%.3f,\"registration_ms\":%.3f,\"fusion_ms\":%.3f,\"demosaic_ms\":%.3f,"
                     "\"wall_ms\":%.3f,\"process_peak_rss_kib\":%ld}\n",
                     is_15x ? "1.5x" : "2x", paths.size(), out_w, out_h, meta.orient, bands, threads,
                     (unsigned long long)t.bytes_in, (unsigned long long)t.bytes_out,
                     t.input, t.output, wall - t.input - t.output,
                     t.align, t.fuse, t.render, wall, rss_kib);
    }

    bayer1x::Result res;
    res.frames = int(paths.size());
    res.width = out_w;
    res.height = out_h;
    res.orientation = meta.orient;
    res.bands = bands;
    res.threads = threads;
    res.read_bytes = t.bytes_in;
    res.write_bytes = t.bytes_out;
    res.read_ms = t.input;
    res.write_ms = t.output;
    res.compute_ms = wall - t.input - t.output;
    res.registration_ms = t.align;
    res.fusion_ms = t.fuse;
    res.demosaic_ms = t.render;
    res.wall_ms = wall;
    res.peak_rss_kib = rss_kib;
    res.shifts.resize(paths.size());
    for (size_t i = 1; i < paths.size(); ++i) {
        res.shifts[i] = {shifts[i].x, shifts[i].y, support[i]};
    }
    return res;
}

}  // namespace edge
