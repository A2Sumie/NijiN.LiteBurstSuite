#include "edge.hpp"
#include "kernels.hpp"
#include <limits>
#include <numeric>

namespace edge {
namespace {
// NoiseProfile is preferred. In its absence a same-colour plaquette cancels
// constant/affine texture; its standard deviation for independent noise is 2 sigma.
using Bin = std::vector<int>;
float quantile(Bin &v, float p) {
    auto k = v.begin() + size_t((v.size() - 1) * p);
    std::nth_element(v.begin(), k, v.end());
    return float(*k);
}
}  // namespace

Noise noise_model(const std::vector<Frame> &patches) {
    const auto &m = patches.front().m;
    Noise n;
    std::array<std::array<Bin, 12>, 3> bins;
    if (m.noise.empty()) {
        for (const auto &p : patches) {
            const int w = p.m.w;
            for (int y = 0; y + 2 < p.m.h; y += 3)
                for (int x = 0; x + 2 < w; x += 3) {
                    const auto *r = p.raw.data() + size_t(y) * w + x;
                    const int a = r[0], b = r[2], c = r[2 * w], d = r[2 * w + 2];
                    if (std::max({a, b, c, d}) >= Q - 2) continue;
                    const int mean = (a + b + c + d) / 4;
                    bins[p.m.color[phase(x, y)]][std::clamp(mean * 12 / Q, 0, 11)].push_back(std::abs(a - b - c + d));
                }
        }
    }
    for (int c = 0; c < 3; c++) {
        float floor = 1;
        for (int q = 0; q < 4; q++)
            if (m.color[q] == c)
                floor = std::max(floor, float(Q / (m.white[q] - m.black[q]) / std::sqrt(12.)));
        std::vector<std::pair<float, float>> refs;
        for (int b = 0; b < 12; b++)
            if (bins[c][b].size() >= 18) {
                // 35th percentile of |N(0,1)| is 0.454. A lower quantile
                // discounts detail; it is not a model fitted to an RGB target.
                refs.emplace_back((b + .5f) * Q / 12.f, std::max(floor, quantile(bins[c][b], .35f) / .908f));
            }
        for (int j = 0; j < 128; j++) {
            const float s = std::clamp((j + .5f) * 256.f, 0.f, float(Q));
            float sigma = floor;
            if (!m.noise.empty()) {
                const int k = m.noise.size() == 2 ? 0 : 2 * c;
                sigma = Q * std::sqrt(m.noise[k] * s / Q + m.noise[k + 1]);
            } else if (!refs.empty()) {
                auto it = std::lower_bound(refs.begin(), refs.end(), std::make_pair(s, 0.f));
                if (it == refs.begin()) sigma = it->second;
                else if (it == refs.end()) sigma = refs.back().second;
                else {
                    auto lo = it[-1];
                    float t = (s - lo.first) / (it->first - lo.first);
                    sigma = std::sqrt((1 - t) * lo.second * lo.second + t * it->second * it->second);
                }
            }
            n.sigma[c][j] = std::max(floor, sigma);
        }
    }
    return n;
}

Guide guide(const Frame &p) {
    const int w = p.m.w;
    Guide g{w / 2, p.m.h / 2, {}};
    g.s.resize(size_t(g.w) * g.h);
    for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++) {
            auto *r = p.raw.data() + size_t(2 * y) * w + 2 * x;
            g.s[size_t(y) * g.w + x] = Sample((r[0] + r[1] + r[w] + r[w + 1]) / 4);
        }
    return g;
}

Shift registration(const std::vector<Guide> &a, const std::vector<Guide> &b, const Noise &n) {
    int w = a[0].w, h = a[0].h;
    const int r = std::min({8, (w - 5) / 4, (h - 5) / 4}), m = r + 2;
    if (r <= 0) return {};
    const float sg = n.at(1, Q / 5), cap = std::max(Q * .025f, 7 * sg);
    float best = std::numeric_limits<float>::infinity();
    int bx = 0, by = 0;
    int samples = ((w - 2 * m + 1) / 2) * ((h - 2 * m + 1) / 2) * int(a.size());
    if (!samples) return {};
    const float uncertainty = std::max(1.f, sg) / std::sqrt(float(samples));
    for (int dy = -r; dy <= r; dy++)
        for (int dx = -r; dx <= r; dx++) {
            int64_t cost = 0;
            int lim = int(cap);
            for (size_t k = 0; k < a.size(); k++)
                for (int y = m; y < h - m; y += 2) {
                    auto *ap = &a[k].s[size_t(y) * w], *bp = &b[k].s[size_t(y + dy) * w + dx + m];
                    for (int x = m; x < w - m; x += 2) cost += std::min(lim, std::abs(ap[x] - bp[x - m]));
                }
            float score = cost / float(samples) + uncertainty * std::hypot(float(dx), float(dy));
            if (score < best) { best = score; bx = dx; by = dy; }
        }
    float fx = float(bx), fy = float(by);
    for (int step = 0; step < 5; step++) {
        const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
        const float tx = fx - ix, ty = fy - iy;
        double xx = 0, yy = 0, xy = 0, xr = 0, yr = 0;
        for (size_t k = 0; k < a.size(); k++)
            for (int y = m; y < h - m; y += 2)
                for (int x = m; x < w - m; x += 2) {
                    const int u = x + ix, v = y + iy;
                    if (u < 1 || v < 1 || u + 2 >= w || v + 2 >= h) continue;
                    const auto *p = &b[k].s[size_t(v) * w + u], *q = &a[k].s[size_t(y) * w + x];
                    auto val = [&](int i) {
                        return (1 - ty) * ((1 - tx) * p[i] + tx * p[i + 1]) +
                               ty * ((1 - tx) * p[i + w] + tx * p[i + w + 1]);
                    };
                    const float res = q[0] - val(0);
                    const float gx = (val(1) - val(-1) + q[1] - q[-1]) * .25f;
                    const float gy = (val(w) - val(-w) + q[w] - q[-w]) * .25f;
                    const float wt = 1.f / std::max(1.f, std::abs(res) / std::max(3 * sg, 4.f));
                    xx += wt * gx * gx;
                    xy += wt * gx * gy;
                    yy += wt * gy * gy;
                    xr += wt * gx * res;
                    yr += wt * gy * res;
                }
        double reg = samples * (sg * sg * .07 + 1);
        xx += reg;
        yy += reg;
        const double det = xx * yy - xy * xy;
        if (det <= 0) break;
        const float dx = std::clamp(float((yy * xr - xy * yr) / det), -.6f, .6f);
        const float dy = std::clamp(float((xx * yr - xy * xr) / det), -.6f, .6f);
        fx = std::clamp(fx + dx, bx - 1.f, bx + 1.f);
        fy = std::clamp(fy + dy, by - 1.f, by + 1.f);
        if (std::abs(dx) + std::abs(dy) < .015f) break;
    }
    auto snap = [](float x) { return std::round(x * 32.f) / 16.f; };
    return {snap(fx), snap(fy)};
}

Accumulator::Accumulator(const Frame &a)
    : sum(a.raw.size()), weight(size_t((a.m.w + 1) / 2) * ((a.m.h + 1) / 2), 16) {
    const int h = a.m.h, w = a.m.w;
    auto init_rows = [&](int r0, int r1, int) {
        const size_t beg = size_t(r0) * w, end = size_t(r1) * w;
        const Sample *src = a.raw.data();
        int32_t *dst = sum.data();
        for (size_t i = beg; i < end; ++i) dst[i] = int32_t(src[i]) * 16;
    };
    if (edge_fast::jobs >= 2 && size_t(w) * h >= 262144u)
        edge_fast::pool().parallel_blocks(h, edge_fast::jobs, init_rows);
    else
        init_rows(0, h, 0);
}

double Accumulator::accept(const Frame &a, const Frame &b, const Noise &noise, Shift shift,
                           int threads, int row_origin_delta, std::vector<uint64_t> *row_mass) {
    const int w = a.m.w, h = a.m.h;
    const int hx = int(std::floor(shift.x / 2)), hy = int(std::floor(shift.y / 2));
    const int sx = 2 * hx, sy = 2 * hy + row_origin_delta;
    const int fx = int(std::lround((shift.x - 2 * hx) * 16)), fy = int(std::lround((shift.y - 2 * hy) * 16));
    const int ex = fx ? 2 : 0, ey = fy ? 2 : 0;
    const int k00 = (32 - fx) * (32 - fy), k01 = fx * (32 - fy), k10 = (32 - fx) * fy, k11 = fx * fy;
    std::array<std::array<float, 128>, 4> inv{};
    for (int q = 0; q < 4; q++)
        for (int j = 0; j < 128; j++) inv[q][j] = 1.f / noise.sigma[a.m.color[q]][j];
#if defined(__aarch64__) && EXACT_ROUND >= 2
    const edge_fast::Pull pull{int16_t(k00), int16_t(k01), int16_t(k10), int16_t(k11), ex, ey * w, bool(fx || fy)};
    uint16_t bounds[4];
    for (int q = 0; q < 4; q++) {
        float highest = *std::max_element(inv[q].begin(), inv[q].end());
        int t = int(std::clamp(3.f / highest, 0.f, 65535.f));
        while (t > 0 && float(t) * highest > 3.f) --t;
        bounds[q] = uint16_t(t);
    }
    const uint16x8_t full0 = edge_fast::alternate(bounds[0], bounds[1]);
    const uint16x8_t full1 = edge_fast::alternate(bounds[2], bounds[3]);
#endif
    const int pairs = (h + 1) / 2;
    if (row_mass) row_mass->assign(pairs, 0);
    auto range = [&](int first, int last) {
        uint64_t accepted = 0;
        for (int y = 2 * first; y < 2 * last; y += 2) {
            const int ny = std::min(2, h - y);
            if (y + sy < 0 || y + ny + sy + ey > b.m.h) continue;
            const auto before = accepted;
            int startx = 0;
#if defined(__aarch64__) && EXACT_ROUND >= 2
            if (ny == 2) {
                startx = std::max(0, -sx);
                const int endx = std::min(w, w - sx - ex);
                const size_t off = size_t(y) * w, srcrow = size_t(y + sy) * w;
                for (; startx + 8 <= endx; startx += 8)
                    accepted += edge_fast::eight(
                        a.raw.data() + off + startx, b.raw.data() + srcrow + startx + sx, w,
                        sum.data() + off + startx, weight.data() + size_t(y / 2) * ((w + 1) / 2) + startx / 2,
                        pull, inv, full0, full1);
            }
#endif
            for (int x = startx; x < w; x += 2) {
                const int nx = std::min(2, w - x);
                if (x + sx < 0 || x + nx + sx + ex > w) continue;
                const auto i = size_t(y) * w + x;
                const Sample *src = b.raw.data() + size_t(y + sy) * w + x + sx;
                int value[4];
                float peak = 0;
                for (int py = 0; py < ny; py++)
                    for (int px = 0; px < nx; px++) {
                        const int q = 2 * py + px, o = py * w + px, anc = a.raw[i + o];
                        const auto *p = src + o;
                        int v = (k00 * p[0] + k01 * p[ex] + k10 * p[ey * w] + k11 * p[ey * w + ex] + 512) >> 10;
                        const float iv = inv[q][std::clamp((anc + v) / 512, 0, 127)];
                        float z = std::abs(v - anc) * iv;
                        if ((fx || fy) && std::max({p[0], p[ex], p[ey * w], p[ey * w + ex]}) == Q &&
                            (Q - v) * iv > 3)
                            z = 9;
                        value[q] = v;
                        peak = std::max(peak, z);
                    }
                int wt = std::clamp(int((6.f - std::min(peak, 6.f)) * (16.f / 3.f) + .5f), 0, 16);
                if (!wt) continue;
                weight[size_t(y / 2) * ((w + 1) / 2) + x / 2] += wt;
                for (int py = 0; py < ny; py++)
                    for (int px = 0; px < nx; px++) {
                        size_t j = i + py * w + px;
                        sum[j] += value[2 * py + px] * wt;
                    }
                accepted += unsigned(wt * ny * nx);
            }
            if (row_mass) (*row_mass)[y / 2] = accepted - before;
        }
        return accepted;
    };
    threads = std::clamp(threads, 1, std::max(1, pairs));
    if (threads == 1) {
        return double(range(0, pairs)) / (16. * w * h);
    }
    std::vector<uint64_t> partial(size_t(threads), 0);
    edge_fast::pool().parallel_blocks(pairs, threads, [&](int first, int last, int wid) {
        partial[size_t(wid)] += range(first, last);
    });
    uint64_t accepted = 0;
    for (uint64_t v : partial) accepted += v;
    return double(accepted) / (16. * w * h);
}

void Accumulator::finish_cells(Frame &a, int cell_first, int cell_last) {
    // All four sites in a Bayer cell share the same accepted weight, including
    // a short right/bottom cell. Compute one reciprocal for the whole cell.
    static const auto recip = [] {
        std::array<uint32_t, 65536> r{};
        for (unsigned k = 16; k < r.size(); k++) r[k] = UINT32_MAX / k + 1;
        return r;
    }();
    const int w = a.m.w, h = a.m.h, cw = (w + 1) / 2, total_cells = (h + 1) / 2;
    const int c0 = std::clamp(cell_first, 0, total_cells);
    const int c1 = std::clamp(cell_last, c0, total_cells);
    if (c1 <= c0) return;
    auto run = [&](int first, int last) {
        for (int yc = first; yc < last; ++yc) {
            const int y = 2 * yc;
            const bool second = y + 1 < h;
            const uint16_t *ww = weight.data() + size_t(yc) * cw;
            const int32_t *ss = sum.data() + size_t(y) * w;
            Sample *aa = a.raw.data() + size_t(y) * w;
            int x = 0;
#if defined(__aarch64__)
            for (; x + 8 <= w; x += 8) {
                const int xc = x >> 1;
                const unsigned k0 = ww[xc], k1 = ww[xc + 1], k2 = ww[xc + 2], k3 = ww[xc + 3];
                const uint32_t ka[4] = {k0, k0, k1, k1};
                const uint32_t kb[4] = {k2, k2, k3, k3};
                const uint32_t ma[4] = {recip[k0], recip[k0], recip[k1], recip[k1]};
                const uint32_t mb[4] = {recip[k2], recip[k2], recip[k3], recip[k3]};
                const uint32x4_t vk0 = vld1q_u32(ka), vk1 = vld1q_u32(kb);
                const uint32x4_t vm0 = vld1q_u32(ma), vm1 = vld1q_u32(mb);
                const uint32x4_t vh0 = vshrq_n_u32(vk0, 1), vh1 = vshrq_n_u32(vk1, 1);
                const bool big_k = (k0 | k1 | k2 | k3) > 256u;
                auto finish4 = [&](const int32_t *sp, uint32x4_t vk, uint32x4_t vm, uint32x4_t vh) -> int16x4_t {
                    const int32x4_t sv = vld1q_s32(sp);
                    const int32x4_t sign = vshrq_n_s32(sv, 31);
                    const uint32x4_t u = vaddq_u32(vreinterpretq_u32_s32(vabsq_s32(sv)), vh);
                    const uint32x2_t qlo = vshrn_n_u64(vmull_u32(vget_low_u32(u), vget_low_u32(vm)), 32);
                    const uint32x2_t qhi = vshrn_n_u64(vmull_high_u32(u, vm), 32);
                    uint32x4_t q = vcombine_u32(qlo, qhi);
                    if (big_k) [[unlikely]] {
                        q = vaddq_u32(q, vcgtq_u32(vmulq_u32(q, vk), u));
                    }
                    return vmovn_s32(vsubq_s32(veorq_s32(vreinterpretq_s32_u32(q), sign), sign));
                };
                vst1q_s16(aa + x, vcombine_s16(finish4(ss + x, vk0, vm0, vh0),
                                               finish4(ss + x + 4, vk1, vm1, vh1)));
                if (second) {
                    vst1q_s16(aa + w + x, vcombine_s16(finish4(ss + w + x, vk0, vm0, vh0),
                                                       finish4(ss + w + x + 4, vk1, vm1, vh1)));
                }
            }
#endif
            for (; x < w; x += 2) {
                const unsigned k = ww[x / 2], m = recip[k];
                const bool shortx = x + 1 == w;
                auto write = [&](int offset) {
                    const int32_t v = ss[offset];
                    const unsigned u = unsigned(std::abs(v)) + (k >> 1);
                    unsigned q = unsigned((uint64_t(u) * m) >> 32);
                    if (k > 256) q -= q * k > u;
                    aa[offset] = Sample(v < 0 ? -int(q) : int(q));
                };
                write(x);
                if (!shortx) write(x + 1);
                if (second) {
                    write(w + x);
                    if (!shortx) write(w + x + 1);
                }
            }
        }
    };
    const int n_cells = c1 - c0;
    if (edge_fast::jobs >= 2 && n_cells >= 4)
        edge_fast::pool().parallel_blocks(n_cells, edge_fast::jobs,
                                          [&](int first, int last, int) { run(c0 + first, c0 + last); });
    else
        run(c0, c1);
}

void Accumulator::finish(Frame &a) {
    finish_cells(a, 0, (a.m.h + 1) / 2);
}
}  // namespace edge
