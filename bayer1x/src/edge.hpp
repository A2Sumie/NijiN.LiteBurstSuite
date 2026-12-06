#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge {
constexpr int Q = 30000;  // signed camera-linear codes; 1.0 is sensor saturation.
using Sample = int16_t;
using Pixels = std::vector<Sample>;

struct Meta {
    int w = 0, h = 0, left = 0, top = 0, orient = 1;
    std::array<int, 4> color{};
    std::array<double, 4> black{}, white{};
    std::array<double, 3> exposure{};  // zero denotes absent: shutter seconds, f-number, ISO
    std::vector<double> noise;         // DNG NoiseProfile: common or RGB (slope,intercept)
};

struct Frame {
    Meta m;
    Pixels raw;
};

using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct Times {
    double input = 0, output = 0, align = 0, fuse = 0, render = 0;
    uint64_t bytes_in = 0, bytes_out = 0;
};

inline void require(bool b, const char *msg) { if (!b) throw std::runtime_error(msg); }
inline void require(bool b, const std::string &msg) { if (!b) throw std::runtime_error(msg); }
inline int phase(int x, int y) { return ((y & 1) << 1) + (x & 1); }

// Each file's transfer is immutable while the burst is open. All four table
// pointers used by a read stay pinned for that read, including duplicated phases.
struct CalibrationBank {
    struct Slot {
        int bits;
        double black, gain;
        const std::vector<uint16_t> *curve;
        std::vector<Sample> data;
    };
    std::list<Slot> slots;
    size_t limit, bytes = 0, peak = 0, builds = 0, hits = 0;
    explicit CalibrationBank(size_t max_bytes) : limit(max_bytes) {}
    std::array<const Sample *, 4> bind(const Meta &m, const std::array<double, 4> &gains,
                                       int bits, const std::vector<uint16_t> &curve) {
        const size_t len = size_t(1u) << bits, per = len * sizeof(Sample);
        std::array<const Sample *, 4> out{};
        for (int q = 0; q < 4; ++q) {
            auto it = std::find_if(slots.begin(), slots.end(), [&](const Slot &z) {
                return z.bits == bits && z.black == m.black[q] && z.gain == gains[q] &&
                       (z.curve == &curve || *z.curve == curve);
            });
            if (it == slots.end()) {
                while (bytes + per > limit && !slots.empty()) {
                    auto tail = std::prev(slots.end());
                    if (std::find(out.begin(), out.begin() + q, tail->data.data()) != out.begin() + q)
                        break;
                    bytes -= tail->data.size() * sizeof(Sample);
                    slots.erase(tail);
                }
                slots.push_front({bits, m.black[q], gains[q], &curve, std::vector<Sample>(len)});
                auto &z = slots.front();
                for (size_t i = 0; i < len; ++i) {
                    const unsigned code = curve.empty() ? unsigned(i) : curve[std::min(i, curve.size() - 1)];
                    const double v = (double(code) - z.black) * z.gain;
                    z.data[i] = Sample(std::nearbyint(std::clamp(v, -32767., double(Q))));
                }
                ++builds;
                bytes += per;
                peak = std::max(bytes, peak);
            } else {
                slots.splice(slots.begin(), slots, it);
                ++hits;
            }
            out[q] = slots.front().data.data();
        }
        return out;
    }
};

class Dng {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    struct BatchRect {
        Dng *dng = nullptr;
        int x = 0, y = 0, w = 0, h = 0, next_y = -1;
    };
    Meta m;
    Dng(const char *path, Times &, CalibrationBank &);
    ~Dng();
    bool compressed() const;
    Frame rect(int x, int y, int w, int h, int next_y = -1);
    static std::vector<Frame> rect_batch(const std::vector<BatchRect> &reqs, Times &);
};

void same_burst(const Meta &a, const Meta &b);

struct Noise {
    std::array<std::array<float, 128>, 3> sigma{};
    float at(int c, int s) const { return sigma[c][std::clamp(s / 256, 0, 127)]; }
};

Noise noise_model(const std::vector<Frame> &);

struct Guide {
    int w = 0, h = 0;
    Pixels s;
};

Guide guide(const Frame &);

struct Shift {
    float x = 0, y = 0;
};

Shift registration(const std::vector<Guide> &, const std::vector<Guide> &, const Noise &);

struct Accumulator {
    std::vector<int32_t> sum;
    std::vector<uint16_t> weight;
    explicit Accumulator(const Frame &);
    double accept(const Frame &, const Frame &, const Noise &, Shift, int threads,
                  int row_origin_delta = 0, std::vector<uint64_t> *row_mass = nullptr);
    void finish_cells(Frame &, int cell_first, int cell_last);
    void finish(Frame &);
};

class Writer {
    FILE *f = nullptr;
    std::string path, tmp;
    int w, h, written = 0;
    Times &t;
public:
    Writer(const char *path, const Meta &, Times &);
    ~Writer();
    void row(const uint16_t *);
    void rows(const uint16_t *, int);
    void finish();
};

void render(const Frame &, int first, int last, const Noise &, Writer &, Times &);
void render_fused(Frame &, Accumulator *, int &finished_cells, int first, int last,
                  const Noise &, Writer &, Times &);
// Demosaic rows [first, last) into contiguous float RGB [0..Q] (3 floats/pixel, length (last-first)*w*3).
void demosaic_to_float(const Frame &, int first, int last, const Noise &, float *dst_rgb);
}  // namespace edge
