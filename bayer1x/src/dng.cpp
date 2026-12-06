#include "edge.hpp"
#include "kernels.hpp"
#ifdef BAYER1X_WITH_NEF
#include "indexed_pull.hpp"
#endif
#include <cstring>
#include <map>
#include <set>
#include <sys/stat.h>
#include <utility>

namespace edge {
namespace {
using Bytes = std::vector<uint8_t>;
using Values = std::vector<double>;
struct Tag { unsigned type, count; uint64_t field; };
using Ifd = std::map<unsigned, Tag>;

struct File {
    FILE *f;
    Times &t;
    uint64_t size = 0, pos = 0;
    bool little = false;
    File(const char *path, Times &timing) : f(fopen(path, "rb")), t(timing) {
        require(f != nullptr, "cannot open DNG: " + std::string(path));
    }
    ~File() { fclose(f); }
    void start() {
#ifdef _WIN32
        require(!_fseeki64(f, 0, SEEK_END), "seek failed");
        auto n = _ftelli64(f);
#else
        require(!fseeko(f, 0, SEEK_END), "seek failed");
        auto n = ftello(f);
#endif
        require(n >= 8, "short TIFF header");
        size = pos = uint64_t(n);
    }
    void read(uint64_t at, void *dst, size_t n) {
        require(at <= size && n <= size - at, "truncated DNG");
        auto begin = Clock::now();
#ifdef _WIN32
        if (pos != at) require(!_fseeki64(f, int64_t(at), SEEK_SET), "DNG seek failed");
#else
        if (pos != at) require(!fseeko(f, off_t(at), SEEK_SET), "DNG seek failed");
#endif
        require(fread(dst, 1, n, f) == n, "short DNG read");
        pos = at + n;
        t.input += ms(begin);
        t.bytes_in += n;
    }
    unsigned u16(const uint8_t *p) const { return little ? p[0] + 256u * p[1] : 256u * p[0] + p[1]; }
    uint32_t u32(const uint8_t *p) const {
        return little ? u16(p) + (uint32_t(u16(p + 2)) << 16) : (uint32_t(u16(p)) << 16) + u16(p + 2);
    }
    std::pair<Ifd, unsigned> ifd(unsigned at) {
        uint8_t n[2];
        read(at, n, 2);
        unsigned count = u16(n);
        Bytes b(12 * count + 4);
        read(uint64_t(at) + 2, b.data(), b.size());
        Ifd d;
        for (unsigned j = 0; j < count; j++) {
            const uint8_t *v = b.data() + 12 * j;
            d[u16(v)] = {u16(v + 2), u32(v + 4), uint64_t(at) + 10 + 12 * j};
        }
        return {d, u32(b.data() + 12 * count)};
    }
    Values vals(const Ifd &d, unsigned key, size_t cap) {
        auto it = d.find(key);
        if (it == d.end()) return {};
        auto v = it->second;
        const int width = v.type == 1 ? 1 : v.type == 3 ? 2 :
            (v.type == 4 || v.type == 9 || v.type == 13) ? 4 :
            (v.type == 5 || v.type == 10 || v.type == 12) ? 8 : 0;
        require(width && v.count > 0 && v.count <= cap, "invalid TIFF tag " + std::to_string(key));
        size_t n = size_t(v.count) * width;
        uint8_t x[4];
        uint64_t at = v.field;
        if (n > 4) { read(at, x, 4); at = u32(x); }
        require(at <= size && n <= size - at, "tag outside DNG");
        Bytes b(n);
        read(at, b.data(), n);
        Values result(v.count);
        for (unsigned i = 0; i < v.count; i++) {
            const auto *q = b.data() + size_t(i) * width;
            double value;
            if (v.type == 1) value = *q;
            else if (v.type == 3) value = u16(q);
            else if (v.type == 9) value = int32_t(u32(q));
            else if (width == 4) value = u32(q);
            else if (v.type == 12) {
                uint64_t a = u32(q), z = u32(q + 4), bits = little ? (z << 32) | a : (a << 32) | z;
                memcpy(&value, &bits, 8);
            } else {
                double den = v.type == 10 ? double(int32_t(u32(q + 4))) : double(u32(q + 4));
                require(den != 0, "zero rational denominator");
                value = (v.type == 10 ? double(int32_t(u32(q))) : double(u32(q))) / den;
            }
            require(std::isfinite(value), "non-finite tag");
            result[i] = value;
        }
        return result;
    }
    unsigned one(const Ifd &d, unsigned key, unsigned fallback) {
        const auto v = vals(d, key, 1);
        if (v.empty()) return fallback;
        require(v[0] >= 0 && v[0] <= UINT32_MAX && v[0] == std::floor(v[0]), "expected integer tag");
        return unsigned(v[0]);
    }
};

unsigned dim(unsigned v) { require(v > 0 && v <= (1u << 24), "invalid raster dimension"); return v; }
int exact(double v, int hi) { require(v >= 0 && v <= hi && std::floor(v) == v, "invalid coordinate or CFA index"); return int(v); }
}  // namespace

struct Dng::Impl {
    size_t io_block = 1;
#ifdef BAYER1X_WITH_NEF
    std::unique_ptr<streamraw::Pull> compressed;
#endif
    File f;
    int sw = 0, sh = 0, bits = 0, tw = 0, th = 0, nx = 0;
    bool tiled = false;
    std::vector<uint32_t> offsets;
    std::array<double, 4> gain{};
    std::vector<uint16_t> linear;
    CalibrationBank &bank;
    Impl(const char *path, Times &t, CalibrationBank &pool) : f(path, t), bank(pool) {}
};

Dng::~Dng() = default;

bool Dng::compressed() const {
#ifdef BAYER1X_WITH_NEF
    return p->compressed != nullptr;
#else
    return false;
#endif
}

std::vector<Frame> Dng::rect_batch(const std::vector<BatchRect> &reqs, Times &t) {
    std::vector<Frame> outs;
    outs.reserve(reqs.size());
#ifdef BAYER1X_WITH_NEF
    bool all_comp = (reqs.size() > 1u && edge_fast::jobs >= 4);
    if (all_comp) {
        for (const auto &r : reqs) {
            if (!r.dng || !r.dng->p->compressed) { all_comp = false; break; }
        }
    }
    if (all_comp) {
        outs.resize(reqs.size());
        std::vector<int> extras(reqs.size(), 0);
        std::vector<streamraw::Pull::BatchReq> pull_reqs;
        pull_reqs.reserve(reqs.size());
        for (size_t i = 0; i < reqs.size(); ++i) {
            const auto &r = reqs[i];
            auto &d = *r.dng;
            auto &s = *d.p;
            require(r.x >= 0 && r.y >= 0 && r.w > 0 && r.h > 0 && r.x <= d.m.w - r.w && r.y <= d.m.h - r.h,
                    "crop outside active image");
            Frame &out = outs[i];
            out.m = d.m;
            out.m.w = r.w;
            out.m.h = r.h;
            out.m.left += r.x;
            out.m.top += r.y;
            for (int q = 0; q < 4; q++) {
                int k = phase(r.x + (q & 1), r.y + (q >> 1));
                out.m.color[q] = d.m.color[k];
                out.m.black[q] = d.m.black[k];
                out.m.white[q] = d.m.white[k];
            }
            const int extra = s.compressed->extra_rows(r.x, r.y, r.w, r.h, r.next_y);
            extras[i] = extra;
            out.raw.resize(size_t(r.w) * size_t(r.h + extra));
            const auto by_phase = s.bank.bind(d.m, s.gain, s.bits, s.linear);
            pull_reqs.push_back(streamraw::Pull::BatchReq{
                s.compressed.get(), r.x, r.y, r.w, r.h + extra, out.raw.data(), by_phase, r.next_y,
            });
        }
        const auto bytes_before = direct_io::stats.bytes;
        streamraw::Pull::rect_batch(pull_reqs.data(), pull_reqs.size(), t);
        t.bytes_in += direct_io::stats.bytes - bytes_before;
        for (size_t i = 0; i < reqs.size(); ++i) {
            if (extras[i]) outs[i].raw.resize(size_t(reqs[i].w) * size_t(reqs[i].h));
        }
        return outs;
    }
#else
    (void)t;
#endif
    for (const auto &r : reqs) {
        outs.push_back(r.dng->rect(r.x, r.y, r.w, r.h, r.next_y));
    }
    return outs;
}

Dng::Dng(const char *path, Times &t, CalibrationBank &pool) : p(std::make_unique<Impl>(path, t, pool)) {
    auto &s = *p;
    auto &f = s.f;
#ifdef BAYER1X_WITH_NEF
    if (streamraw::nef_input || streamraw::is_nef(path)) {
        s.compressed = std::make_unique<streamraw::Pull>(f.f);
        m = s.compressed->meta;
        s.bits = 16;
        for (int q = 0; q < 4; q++) s.gain[q] = Q / (m.white[q] - m.black[q]);
        return;
    }
#endif
    f.start();
#ifndef _WIN32
    struct stat sb{};
    if (fstat(fileno(f.f), &sb) == 0 && sb.st_blksize > 0) s.io_block = size_t(sb.st_blksize);
#else
    s.io_block = 65536;
#endif
    uint8_t hdr[8];
    f.read(0, hdr, 8);
    require((hdr[0] == 'I' || hdr[0] == 'M') && hdr[1] == hdr[0], "not TIFF");
    f.little = hdr[0] == 'I';
    require(f.u16(hdr + 2) == 42, "expected classic TIFF/DNG (not BigTIFF)");
    const auto root = f.u32(hdr + 4);
    Ifd base, raw, exif;
    std::vector<unsigned> pending{root};
    std::set<unsigned> seen;
    while (!pending.empty()) {
        unsigned at = pending.back();
        pending.pop_back();
        if (!at || !seen.insert(at).second) continue;
        auto directory = f.ifd(at);
        auto &d = directory.first;
        if (at == root) base = d;
        if (f.one(d, 262, 0) == 32803 && f.one(d, 254, 0) == 0) { raw = std::move(d); break; }
        if (directory.second) pending.push_back(directory.second);
        for (double n : f.vals(d, 330, 65535)) pending.push_back(unsigned(n));
    }
    require(!raw.empty(), "no full-size Bayer CFA IFD");
    const auto ex = f.one(raw, 34665, f.one(base, 34665, 0));
    if (ex) exif = f.ifd(ex).first;
    auto one = [&](unsigned k, unsigned def) { return f.one(raw, k, def); };
    auto v = [&](unsigned k, size_t cap) { return f.vals(raw, k, cap); };
    s.sw = int(dim(one(256, 0)));
    s.sh = int(dim(one(257, 0)));
    s.bits = int(one(258, 0));
    require(s.bits == 8 || s.bits == 10 || s.bits == 12 || s.bits == 14 || s.bits == 16, "unsupported CFA bit depth");
    require(one(259, 1) == 1 && one(266, 1) == 1 && one(277, 1) == 1 && one(284, 1) == 1 &&
            one(317, 1) == 1 && one(339, 1) == 1 && one(50711, 1) == 1,
            "expected uncompressed single-sample rectangular unsigned CFA, FillOrder=1");
    require(!raw.count(50715) && !raw.count(50716) && !raw.count(51008) && !raw.count(51009) &&
            !raw.count(50974) && one(50975, 1) == 1,
            "pre-apply row/column black deltas, interleaving or raw domain opcodes before input");
    require(v(33421, 2) == Values{2, 2}, "expected 2x2 Bayer");
    auto cfa = v(33422, 4), plane = v(50710, 3);
    if (plane.empty()) plane = {0, 1, 2};
    require(cfa.size() == 4 && plane.size() == 3, "invalid CFA plane count");
    auto order = plane;
    std::sort(order.begin(), order.end());
    require(order == Values{0, 1, 2}, "need RGB colour planes");
    std::array<int, 3> counts{};
    for (int q = 0; q < 4; q++) { m.color[q] = exact(cfa[q], 2); counts[m.color[q]]++; }
    require(counts == std::array<int, 3>{1, 2, 1} && ((m.color[0] == 1) == (m.color[3] == 1)),
            "expected RGGB, GRBG, GBRG or BGGR");
    auto a = v(50829, 4);
    if (a.empty()) a = {0, 0, double(s.sh), double(s.sw)};
    require(a.size() == 4, "bad ActiveArea");
    m.top = exact(a[0], s.sh);
    m.left = exact(a[1], s.sw);
    m.h = exact(a[2], s.sh) - m.top;
    m.w = exact(a[3], s.sw) - m.left;
    require(m.w >= 4 && m.h >= 4 && uint64_t(m.w) * m.h * 6 + 4096 < UINT32_MAX, "active raster outside RGB TIFF range");
    m.orient = int(f.one(raw, 274, f.one(base, 274, 1)));
    require(m.orient >= 1 && m.orient <= 8, "bad orientation");
    auto bd = v(50713, 2);
    if (bd.empty()) bd = {1, 1};
    require(bd.size() == 2 && (bd[0] == 1 || bd[0] == 2) && (bd[1] == 1 || bd[1] == 2),
            "need scalar or <=2x2 BlackLevel");
    auto bl = v(50714, 4);
    if (bl.empty()) bl.assign(size_t(bd[0] * bd[1]), 0);
    require(bl.size() == size_t(bd[0] * bd[1]), "bad BlackLevel repeat geometry");
    auto wt = v(50717, 4);
    if (wt.empty()) wt = {double((1u << s.bits) - 1)};
    require(wt.size() == 1 || wt.size() == 4, "need scalar white level (or per-site extension)");
    for (int q = 0; q < 4; q++) {
        m.black[q] = bl[(q / 2 % int(bd[0])) * int(bd[1]) + q % 2 % int(bd[1])];
        m.white[q] = wt[wt.size() == 1 ? 0 : q];
        require(m.white[q] > m.black[q], "white must exceed black");
        s.gain[q] = Q / (m.white[q] - m.black[q]);
    }
    for (double z : v(50712, 65536)) s.linear.push_back(uint16_t(exact(z, 65535)));
    m.noise = v(51041, 6);
    if (m.noise.empty()) m.noise = f.vals(base, 51041, 6);
    require(m.noise.empty() || m.noise.size() == 2 || m.noise.size() == 6, "need common or three-plane NoiseProfile");
    if (m.noise.size() == 6) {
        const auto np = m.noise;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++) m.noise[2 * exact(plane[i], 2) + j] = np[2 * i + j];
    }
    for (double z : m.noise) require(z >= 0, "negative noise model");
    auto exposure_value = [&](unsigned key) {
        auto z = f.vals(exif, key, 1);
        if (z.empty()) z = v(key, 1);
        if (z.empty()) z = f.vals(base, key, 1);
        return z;
    };
    const unsigned ekey[] = {33434, 33437, 34855};
    for (int i = 0; i < 3; i++) {
        auto z = exposure_value(ekey[i]);
        if (i < 2 && z.empty()) {
            z = exposure_value(i == 0 ? 37377 : 37378);
            if (!z.empty()) z[0] = std::exp2(i == 0 ? -z[0] : z[0] / 2);  // APEX Tv/Av
        } else if (i == 2 && (z.empty() || z[0] == 65535)) {
            bool escape = !z.empty();
            z.clear();
            for (unsigned key : {34867u, 34866u, 34865u}) {
                z = exposure_value(key);
                if (!z.empty()) break;
            }
            require(!escape || !z.empty(), "ISO sentinel without extended sensitivity");
        }
        if (!z.empty()) {
            require(z[0] > 0 && std::isfinite(z[0]), "invalid exposure tag");
            m.exposure[i] = z[0];
        }
    }
    s.tiled = raw.count(324) != 0;
    s.tw = s.tiled ? int(dim(one(322, 0))) : s.sw;
    s.th = s.tiled ? int(dim(one(323, 0))) : int(dim(std::min<unsigned>(one(278, UINT32_MAX), s.sh)));
    s.nx = (s.sw + s.tw - 1) / s.tw;
    size_t ns = size_t(s.nx) * ((s.sh + s.th - 1) / s.th);
    require(ns <= f.size / 4 + 1, "impossible strip/tile count");
    const auto off = v(s.tiled ? 324 : 273, ns), cnt = v(s.tiled ? 325 : 279, ns);
    require(off.size() == ns && cnt.size() == ns, "strip/tile count mismatch");
    for (size_t i = 0; i < ns; i++) {
        const uint64_t stride = (uint64_t(s.tw) * s.bits + 7) / 8;
        const unsigned rows = s.tiled ? s.th : std::min(s.th, s.sh - int(i / s.nx) * s.th);
        require(off[i] >= 0 && cnt[i] >= stride * rows && off[i] + cnt[i] <= f.size, "truncated strip/tile");
        s.offsets.push_back(uint32_t(off[i]));
    }
}

Frame Dng::rect(int rx, int ry, int w, int h, int next_y) {
    auto &s = *p;
    auto &f = s.f;
    require(rx >= 0 && ry >= 0 && w > 0 && h > 0 && rx <= m.w - w && ry <= m.h - h, "crop outside active image");
    Frame out;
    out.m = m;
    out.m.w = w;
    out.m.h = h;
    out.m.left += rx;
    out.m.top += ry;
    for (int q = 0; q < 4; q++) {
        int k = phase(rx + (q & 1), ry + (q >> 1));
        out.m.color[q] = m.color[k];
        out.m.black[q] = m.black[k];
        out.m.white[q] = m.white[k];
    }
    out.raw.resize(size_t(w) * h);
    Bytes buf;
    const auto by_phase = s.bank.bind(m, s.gain, s.bits, s.linear);
#ifdef BAYER1X_WITH_NEF
    if (s.compressed) {
        const int extra = s.compressed->extra_rows(rx, ry, w, h, next_y);
        if (extra) out.raw.resize(size_t(w) * (h + extra));
        const auto bytes = direct_io::stats.bytes;
        s.compressed->rect(rx, ry, w, h + extra, out.raw.data(), by_phase, f.t, next_y);
        f.t.bytes_in += direct_io::stats.bytes - bytes;
        if (extra) out.raw.resize(size_t(w) * h);
        return out;
    }
#else
    (void)next_y;
#endif
    if (s.bits == 16 && f.little && !s.tiled && w == s.sw && rx + m.left == 0) {
        // This allocation is already required by fusion. Read native words straight
        // into it and replace each ADC value with the exactly tabulated linear code.
        for (int y = 0; y < h;) {
            const int sy = m.top + ry + y, unit = sy / s.th, count = std::min(h - y, s.th - sy % s.th);
            f.read(uint64_t(s.offsets[unit]) + 2 * uint64_t(sy % s.th) * w,
                   out.raw.data() + size_t(y) * w, size_t(count) * w * 2);
            y += count;
        }
        auto convert = [&](int first, int last) {
            for (int y = first; y < last; ++y) {
                Sample *dst = out.raw.data() + size_t(y) * w;
                auto *code = reinterpret_cast<const uint16_t *>(dst);
                int q = phase(rx, ry + y);
                const Sample *l = by_phase[q];
                const Sample *r = by_phase[q ^ 1];
                int x = 0;
                for (; x + 1 < w; x += 2) {
                    const auto v = code[x], v1 = code[x + 1];
                    dst[x] = l[v];
                    dst[x + 1] = r[v1];
                }
                if (x < w) dst[x] = l[code[x]];
            }
        };
        if (edge_fast::jobs >= 2 && size_t(w) * h >= size_t(edge_fast::strip_budget()) / 2u)
            edge_fast::pool().parallel_blocks(h, edge_fast::jobs, [&](int b, int e, int) { convert(b, e); });
        else
            convert(0, h);
        return out;
    }

    const uint64_t stride = (uint64_t(s.tw) * s.bits + 7) / 8;
    const int left = m.left + rx, top = m.top + ry, bottom = top + h, right = left + w;
    const size_t window = 256u * 1024u;
    for (int sy = top; sy < bottom;) {
        const int uy = sy / s.th, within_y = sy % s.th, nrows = std::min(bottom - sy, s.th - within_y);
        for (int sx = left; sx < right;) {
            const int ux = sx / s.tw, sub = sx % s.tw, pixels = std::min(right - sx, s.tw - sub);
            const uint64_t first = uint64_t(sub) * s.bits;
            const size_t span = size_t((first + uint64_t(pixels) * s.bits + 7) / 8 - first / 8);
            const size_t gap = size_t(stride) - span;
            const int cap = gap <= std::min(span, s.io_block)
                                ? 1 + int((window - std::min(span, window)) / stride)
                                : 1;
            const uint64_t base = uint64_t(s.offsets[size_t(uy) * s.nx + ux]) + uint64_t(within_y) * stride + first / 8;
            for (int yy = 0; yy < nrows;) {
                const int count = std::min(cap, nrows - yy);
                const size_t len = size_t(count - 1) * stride + span;
                buf.resize(len + 2);
                f.read(base + uint64_t(yy) * stride, buf.data(), len);
                for (int r = 0; r < count; ++r) {
                    const int y = sy - top + yy + r;
                    const uint8_t *src = buf.data() + size_t(r) * stride;
                    auto dst = out.raw.data() + size_t(y) * w + sx - left;
                    const int q = phase(sx - m.left, ry + y);
                    auto *l = by_phase[q];
                    auto *rr = by_phase[q ^ 1];
                    if (s.bits == 16) {
                        if (f.little) {
                            int i = 0;
                            for (; i + 1 < pixels; i += 2) {
                                dst[i] = l[unsigned(src[2 * i]) + (unsigned(src[2 * i + 1]) << 8)];
                                dst[i + 1] = rr[unsigned(src[2 * i + 2]) + (unsigned(src[2 * i + 3]) << 8)];
                            }
                            if (i < pixels) dst[i] = l[unsigned(src[2 * i]) + (unsigned(src[2 * i + 1]) << 8)];
                        } else {
                            int i = 0;
                            for (; i + 1 < pixels; i += 2) {
                                dst[i] = l[(unsigned(src[2 * i]) << 8) + src[2 * i + 1]];
                                dst[i + 1] = rr[(unsigned(src[2 * i + 2]) << 8) + src[2 * i + 3]];
                            }
                            if (i < pixels) dst[i] = l[(unsigned(src[2 * i]) << 8) + src[2 * i + 1]];
                        }
                    } else if (s.bits == 8) {
                        int i = 0;
                        for (; i + 1 < pixels; i += 2) { dst[i] = l[src[i]]; dst[i + 1] = rr[src[i + 1]]; }
                        if (i < pixels) dst[i] = l[src[i]];
                    } else {
                        unsigned bit = unsigned(first & 7u);
                        const unsigned mask = (1u << s.bits) - 1u;
                        for (int i = 0; i < pixels; ++i, bit += s.bits) {
                            const uint8_t *ptr = src + (bit >> 3);
                            const unsigned v = (unsigned(ptr[0]) << 16) | (unsigned(ptr[1]) << 8) | ptr[2];
                            dst[i] = ((i & 1) ? rr : l)[(v >> (24 - s.bits - (bit & 7))) & mask];
                        }
                    }
                }
                yy += count;
            }
            sx += pixels;
        }
        sy += nrows;
    }
    return out;
}

void same_burst(const Meta &a, const Meta &b) {
    require(a.w == b.w && a.h == b.h && a.left == b.left && a.top == b.top && a.color == b.color &&
            a.orient == b.orient, "incompatible active grid, Bayer phase or orientation");
    const char *names[] = {"ExposureTime", "FNumber", "ISO"};
    for (int i = 0; i < 3; i++)
        require(std::abs(a.exposure[i] - b.exposure[i]) <= 1e-7 * std::max(a.exposure[i], b.exposure[i]),
                std::string("exposure mismatch: ") + names[i]);
}
}  // namespace edge
