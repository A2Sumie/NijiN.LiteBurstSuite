#include "edge.hpp"
#include "kernels.hpp"
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
#include "colour.hpp"
#endif
#include <cstring>
#include <unistd.h>

namespace edge {
namespace {
int mirror(int x, int n) { return x < 0 ? -x : (x >= n ? 2 * n - 2 - x : x); }

int mix(int a, int b, int ga, int gb) {
    // Weight proportional to inverse edge magnitude, squared. Normalizing the
    // magnitudes first keeps this bounded for integer sensor codes.
    float t = float(gb) / (ga + gb), u = 1.f - t;
    return int(std::nearbyint((a * t * t + b * u * u) / (t * t + u * u)));
}

void green_row(const Frame &f, const Noise &noise,
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
               const exact_colour::FloorLut &fl,
#endif
               int y, std::vector<int> &g) {
    int w = f.m.w, h = f.m.h;
    const auto *r = f.raw.data() + size_t(y) * w;
    auto line = [&](int d) { return f.raw.data() + size_t(mirror(y + d, h)) * w; };
    const auto *p = line(-1), *n = line(1), *pp = line(-2), *nn = line(2);
    for (int x = 0; x < w; x++) {
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
        if (x >= 2 && !(x & 1) && x + 10 <= w) {
            const int non_g = (f.m.color[phase(x, y)] == 1);
            exact_colour::gblock(g.data(), x, non_g, f.m.color[phase(x + non_g, y)], r, p, n, pp, nn, fl);
            x += 7;
            continue;
        }
#endif
        const int color = f.m.color[phase(x, y)], v = r[x];
        if (color == 1) { g[x] = v; continue; }
        const int l = r[mirror(x - 1, w)], rr = r[mirror(x + 1, w)], u = p[x], d = n[x];
        const int ch = 2 * v - r[mirror(x - 2, w)] - r[mirror(x + 2, w)], cv = 2 * v - pp[x] - nn[x];
        const int floor = std::max(4, int(2 * noise.at(color, v)));
        const int span = std::max({l, rr, u, d}) - std::min({l, rr, u, d}) + floor;
        auto directional = [&](int a, int b, int c) { return (a + b) / 2 + std::clamp(c / 4, -span / 2, span / 2); };
        g[x] = mix(directional(l, rr, ch), directional(u, d, cv),
                   std::abs(l - rr) + std::abs(ch) + floor, std::abs(u - d) + std::abs(cv) + floor);
    }
}
}  // namespace

template <class Emit>
static void render_span(const Frame &f, int first, int last, const Noise &noise,
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
                        const exact_colour::FloorLut &fl,
#endif
                        Emit emit, uint16_t *slab = nullptr, int base_y = 0) {
    const int w = f.m.w, h = f.m.h;
    std::array<std::vector<int>, 3> g;
    for (auto &v : g) v.resize(w);
    auto *gp = &g[0], *gc = &g[1], *gn = &g[2];
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
    green_row(f, noise, fl, mirror(first - 1, h), *gp);
    green_row(f, noise, fl, first, *gc);
#else
    green_row(f, noise, mirror(first - 1, h), *gp);
    green_row(f, noise, first, *gc);
#endif
    std::vector<uint16_t> own(slab ? 0 : size_t(w) * 3);
    for (int y = first; y < last; y++) {
        uint16_t *rgb = slab ? slab + size_t(y - base_y) * w * 3 : own.data();
        const int up = mirror(y - 1, h), dn = mirror(y + 1, h);
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
        green_row(f, noise, fl, dn, *gn);
#else
        green_row(f, noise, dn, *gn);
#endif
        const auto *p = f.raw.data() + size_t(up) * w, *r = f.raw.data() + size_t(y) * w, *n = f.raw.data() + size_t(dn) * w;
        for (int x = 0; x < w; x++) {
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
            if (x >= 2 && !(x & 1) && x + 9 <= w) {
                const int non_g = (f.m.color[phase(x, y)] == 1);
                exact_colour::rgbblock(rgb, x, non_g, f.m.color[phase(x + non_g, y)], r, p, n,
                                       gp->data(), gc->data(), gn->data(), fl);
                x += 7;
                continue;
            }
#endif
            int l = mirror(x - 1, w), d = mirror(x + 1, w), color = f.m.color[phase(x, y)], green = (*gc)[x];
            int ch[3];
            ch[1] = green;
            if (color == 1) {
                const int hc = f.m.color[phase(x + 1, y)], vc = 2 - hc;
                ch[hc] = green + (r[l] - (*gc)[l] + r[d] - (*gc)[d]) / 2;
                ch[vc] = green + (p[x] - (*gp)[x] + n[x] - (*gn)[x]) / 2;
            } else {
                ch[color] = r[x];
                const int floor = std::max(4, int(2 * noise.at(2 - color, green)));
                const int nw = p[l] - (*gp)[l], se = n[d] - (*gn)[d], ne = p[d] - (*gp)[d], sw = n[l] - (*gn)[l];
                ch[2 - color] = green + mix((nw + se) / 2, (ne + sw) / 2,
                                            std::abs(p[l] - n[d]) + std::abs((*gp)[l] - (*gn)[d]) + floor,
                                            std::abs(p[d] - n[l]) + std::abs((*gp)[d] - (*gn)[l]) + floor);
            }
            for (int c = 0; c < 3; c++) rgb[3 * x + c] = uint16_t((std::clamp(ch[c], 0, Q) * 65535u + Q / 2) / Q);
        }
        emit(y, rgb);
        std::swap(gp, gc);
        std::swap(gc, gn);
    }
}

void Writer::rows(const uint16_t *p, int count) {
    auto begin = Clock::now();
    size_t n = size_t(w) * 3 * count;
    require(fwrite(p, 2, n, f) == n, "TIFF rows write failed");
    written += count;
    t.bytes_out += 2 * n;
    t.output += ms(begin);
}

void render_fused(Frame &f, Accumulator *sums, int &finished_cells, int first, int last,
                  const Noise &noise, Writer &out, Times &t) {
    const auto start = Clock::now();
    const double io = t.output;
    const double fu = t.fuse;
    const int w = f.m.w, h = f.m.h;
    const int total_cells = (h + 1) / 2;
    const int n_rows = last - first;
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
    const exact_colour::FloorLut fl(noise);
#endif
    auto ensure_rows = [&](int end_row) {
        if (!sums) return;
        // green_row reads +/-2 rows and render_span reads green_row(y+1) => +3 halo (+4 floor for y=0 mirror).
        const int need_rows = std::min(h, std::max(4, end_row + 3));
        const int need_cells = std::min(total_cells, (need_rows + 1) / 2);
        if (need_cells > finished_cells) {
            const auto fb = Clock::now();
            sums->finish_cells(f, finished_cells, need_cells);
            t.fuse += ms(fb);
            finished_cells = need_cells;
        }
    };
    if (edge_fast::jobs >= 2 && n_rows >= 4) {
        // Keep slab fixed at 2 MiB for 2-thread low-RSS targets; scale modestly for wide thread counts
        // while keeping finished CFA rows L2-resident across finish_cells -> render_span.
        const size_t slab_bytes = edge_fast::jobs <= 2
                                      ? size_t(2u * 1024u * 1024u)
                                      : std::min<size_t>(size_t(edge_fast::jobs) * 1024u * 1024u, 8u * 1024u * 1024u);
        const int block = std::max(8, int((slab_bytes / (6u * size_t(w))) & ~size_t(1)));
        std::vector<uint16_t> data(size_t(std::min(block, n_rows)) * w * 3);
        auto emit = [](int, const uint16_t *) {};
        for (int y = first; y < last; y += block) {
            const int end = std::min(y + block, last);
            const int span = end - y;
            ensure_rows(end);
            const int nw = std::min(edge_fast::jobs, std::max(1, span / 2));
            if (nw <= 1) {
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
                render_span(f, y, end, noise, fl, emit, data.data(), y);
#else
                render_span(f, y, end, noise, emit, data.data(), y);
#endif
            } else {
                edge_fast::pool().parallel_blocks(span, nw, [&](int b, int e, int) {
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
                    render_span(f, y + b, y + e, noise, fl, emit, data.data(), y);
#else
                    render_span(f, y + b, y + e, noise, emit, data.data(), y);
#endif
                });
            }
            out.rows(data.data(), span);
        }
    } else if (sums) {
        const int block = 64;
        for (int y = first; y < last; y += block) {
            const int end = std::min(y + block, last);
            ensure_rows(end);
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
            render_span(f, y, end, noise, fl, [&](int, const uint16_t *p) { out.row(p); });
#else
            render_span(f, y, end, noise, [&](int, const uint16_t *p) { out.row(p); });
#endif
        }
    } else {
#if defined(__aarch64__) && defined(BAYER1X_USE_R4_COLOUR)
        render_span(f, first, last, noise, fl, [&](int, const uint16_t *p) { out.row(p); });
#else
        render_span(f, first, last, noise, [&](int, const uint16_t *p) { out.row(p); });
#endif
    }
    t.render += ms(start) - (t.output - io) - (t.fuse - fu);
}

void render(const Frame &f, int first, int last, const Noise &noise, Writer &out, Times &t) {
    int dummy = 0;
    render_fused(const_cast<Frame &>(f), nullptr, dummy, first, last, noise, out, t);
}

Writer::Writer(const char *dst, const Meta &m, Times &timing) : path(dst), w(m.w), h(m.h), t(timing) {
    std::string name = path + ".XXXXXX";
    int fd = mkstemp(name.data());
    require(fd >= 0, "cannot create output " + path);
    tmp = name;
    f = fdopen(fd, "wb");
    if (!f) { close(fd); remove(tmp.c_str()); throw std::runtime_error("cannot open output stream"); }
    // One raw RGB strip; TIFF does not apply a tone curve to these samples.
    const char desc[] = "Camera-linear RGB; black=0 white=65535; no WB, CCM or gamma.";
    constexpr int fields = 12;
    const uint32_t extra = 8 + 2 + 12 * fields + 4, bits = extra, text = bits + 6,
                   data = (text + sizeof(desc) + 1) & ~1u;
    std::vector<uint8_t> b;
    b.reserve(data);
    auto put16 = [&](uint16_t v) { b.push_back(uint8_t(v)); b.push_back(uint8_t(v >> 8)); };
    auto put32 = [&](uint32_t v) { put16(uint16_t(v)); put16(uint16_t(v >> 16)); };
    auto tag = [&](int id, int type, uint32_t n, uint32_t v) { put16(id); put16(type); put32(n); put32(v); };
    put16(0x4949);
    put16(42);
    put32(8);
    put16(fields);
    tag(256, 4, 1, w);
    tag(257, 4, 1, h);
    tag(258, 3, 3, bits);
    tag(259, 3, 1, 1);
    tag(262, 3, 1, 2);
    tag(270, 2, sizeof(desc), text);
    tag(273, 4, 1, data);
    tag(274, 3, 1, m.orient);
    tag(277, 3, 1, 3);
    tag(278, 4, 1, h);
    tag(279, 4, 1, uint32_t(uint64_t(w) * h * 6));
    tag(284, 3, 1, 1);
    put32(0);
    put16(16);
    put16(16);
    put16(16);
    b.insert(b.end(), desc, desc + sizeof(desc));
    b.resize(data, 0);
    auto begin = Clock::now();
    if (fwrite(b.data(), 1, b.size(), f) != b.size()) {
        fclose(f);
        f = nullptr;
        remove(tmp.c_str());
        throw std::runtime_error("TIFF header write failed");
    }
    t.bytes_out += b.size();
    t.output += ms(begin);
}

Writer::~Writer() {
    if (f) fclose(f);
    if (!tmp.empty()) remove(tmp.c_str());
}

void Writer::row(const uint16_t *p) {
    auto begin = Clock::now();
    size_t n = size_t(w) * 3;
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "TIFF writer targets little-endian CPUs");
    require(fwrite(p, sizeof(*p), n, f) == n, "TIFF row write failed");
    written++;
    t.bytes_out += n * 2;
    t.output += ms(begin);
}

void Writer::finish() {
    require(written == h, "incomplete RGB");
    auto begin = Clock::now();
    int result = fclose(f);
    f = nullptr;
    require(!result, "TIFF flush failed");
    require(!rename(tmp.c_str(), path.c_str()), "TIFF rename failed");
    tmp.clear();
    t.output += ms(begin);
}
}  // namespace edge
