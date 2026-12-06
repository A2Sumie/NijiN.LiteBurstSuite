#include "bayer1x.hpp"
#include "edge.hpp"
#include "kernels.hpp"
#include "sr.hpp"
#ifdef BAYER1X_WITH_NEF
#include "indexed_pull.hpp"
#endif
#include <cstring>
#include <memory>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include <sys/stat.h>

namespace edge {
namespace {
std::vector<Frame> patches(Dng &d) {
    const int w = d.m.w, h = d.m.h, pw = std::min(80, w) & ~1, ph = std::min(80, h) & ~1;
    const int nx = std::clamp(w / pw, 1, 4), ny = std::clamp(h / ph, 1, 3);
    std::vector<Frame> out;
    out.reserve(nx * ny);
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++) {
            int x = (nx == 1 ? (w - pw) / 2 : (w - pw) * i / (nx - 1)) & ~1;
            int y = (ny == 1 ? (h - ph) / 2 : (h - ph) * j / (ny - 1)) & ~1;
            out.push_back(d.rect(x, y, pw, ph));
        }
    return out;
}

std::vector<std::vector<Frame>> patches_batched(const std::vector<std::unique_ptr<Dng>> &dng, Times &t) {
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

std::vector<Guide> guides(const std::vector<Frame> &p) {
    std::vector<Guide> v;
    for (const auto &f : p) v.push_back(guide(f));
    return v;
}

bayer1x::Result run_pipeline(const char *dst, const std::vector<const char *> &paths,
                             int threads, bool force_nef, bool quiet) {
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
    const bool batch_compressed = (paths.size() > 1 && threads >= 4 && dng[0]->compressed());
    Noise noise;
    std::vector<Shift> shifts(paths.size());
    int halo = 4;
    if (batch_compressed && meta.w > 160) {
        auto all_p = patches_batched(dng, t);
        noise = noise_model(all_p[0]);
        auto ref = guides(all_p[0]);
        all_p[0].clear();
        for (size_t k = 1; k < paths.size(); ++k) {
            auto begin = Clock::now();
            shifts[k] = registration(ref, guides(all_p[k]), noise);
            t.align += ms(begin);
            all_p[k].clear();
            halo = std::max(halo, int(std::ceil(std::abs(shifts[k].y))) + 6);
        }
    } else {
        auto a = patches(*dng[0]);
        noise = noise_model(a);
        auto ref = guides(a);
        a.clear();
        for (size_t k = 1; k < paths.size(); k++) {
            auto p = patches(*dng[k]);
            auto begin = Clock::now();
            shifts[k] = registration(ref, guides(p), noise);
            t.align += ms(begin);
            halo = std::max(halo, int(std::ceil(std::abs(shifts[k].y))) + 6);
        }
    }
    halo = (halo + 1) & ~1;
    const int sw = meta.w, sh = meta.h, rows = std::max(8, (edge_fast::strip_budget() / sw) & ~1);
    std::vector<double> support(paths.size(), 0);
    // Fuse every native row once. Only the final demosaic needs previously fused
    // rows (+/-3); donor origins follow that donor's actual registered support.
    const int bands = (sh + rows - 1) / rows;
    std::vector<uint64_t> row_mass, credit(size_t(bands) * paths.size(), 0);
    Pixels tail;
    uint64_t anchor_rows = 0, donor_rows = 0, mass_rows = 0;
    const uint64_t pre_read = t.bytes_in;
    Writer out(dst, meta, t);
    for (int y = 0; y < sh; y += rows) {
        const int end = std::min(sh, y + rows), count = end - y, id = y / rows;
        Frame anchor;
        std::unique_ptr<Accumulator> sums;
        if (batch_compressed) {
            struct ActiveDonor {
                size_t k;
                int sy, ey, lo, hi, next;
            };
            std::vector<ActiveDonor> active;
            active.reserve(paths.size() - 1);
            for (size_t k = 1; k < paths.size(); ++k) {
                const int sy = 2 * int(std::floor(shifts[k].y / 2));
                const int ey = (shifts[k].y != float(sy)) ? 2 : 0;
                const int lo = std::max(0, y + sy), hi = std::min(sh, end + sy + ey);
                if (hi <= lo) continue;
                const int next = std::max(0, end + sy);
                active.push_back({k, sy, ey, lo, hi, (end < sh && next < sh) ? next : -1});
            }
            constexpr size_t kStripeBatch = 4u;
            size_t di = 0;
            std::vector<Dng::BatchRect> reqs;
            reqs.reserve(kStripeBatch);
            reqs.push_back({dng[0].get(), 0, y, sw, count, end < sh ? end : -1});
            const size_t first_donors = std::min(active.size(), kStripeBatch - 1u);
            for (size_t j = 0; j < first_donors; ++j) {
                const auto &ad = active[j];
                reqs.push_back({dng[ad.k].get(), 0, ad.lo, sw, ad.hi - ad.lo, ad.next});
            }
            auto batch0 = Dng::rect_batch(reqs, t);
            anchor = std::move(batch0[0]);
            anchor_rows += count;
            auto begin = Clock::now();
            sums = std::make_unique<Accumulator>(anchor);
            t.fuse += ms(begin);
            auto fuse_donor = [&](const ActiveDonor &ad, const Frame &donor) {
                donor_rows += ad.hi - ad.lo;
                auto fb = Clock::now();
                sums->accept(anchor, donor, noise, shifts[ad.k], threads, y - ad.lo, &row_mass);
                const int adjacent = 1 + halo / rows;
                for (int b = std::max(0, id - adjacent); b <= std::min(bands - 1, id + adjacent); ++b) {
                    const int vlo = std::max(0, b * rows - halo), vhi = std::min(sh, (b + 1) * rows + halo);
                    uint64_t total = 0;
                    for (int r = 0; r < count; r += 2) {
                        const int gy = y + r, e = gy + std::min(2, count - r);
                        if (gy >= vlo && e <= vhi && gy + ad.sy >= vlo && e + ad.sy + ad.ey <= vhi)
                            total += row_mass[r / 2];
                    }
                    credit[size_t(b) * paths.size() + ad.k] += total;
                }
                mass_rows += row_mass.size();
                t.fuse += ms(fb);
            };
            for (size_t j = 0; j < first_donors; ++j) fuse_donor(active[j], batch0[j + 1]);
            di = first_donors;
            batch0.clear();
            while (di < active.size()) {
                const size_t take = std::min(kStripeBatch, active.size() - di);
                reqs.clear();
                for (size_t j = 0; j < take; ++j) {
                    const auto &ad = active[di + j];
                    reqs.push_back({dng[ad.k].get(), 0, ad.lo, sw, ad.hi - ad.lo, ad.next});
                }
                auto batch = Dng::rect_batch(reqs, t);
                for (size_t j = 0; j < take; ++j) fuse_donor(active[di + j], batch[j]);
                di += take;
            }
        } else {
            anchor = dng[0]->rect(0, y, sw, count, end < sh ? end : -1);
            anchor_rows += count;
            if (paths.size() > 1) {
                auto begin = Clock::now();
                sums = std::make_unique<Accumulator>(anchor);
                t.fuse += ms(begin);
                for (size_t k = 1; k < paths.size(); ++k) {
                    const int sy = 2 * int(std::floor(shifts[k].y / 2));
                    const int ey = (shifts[k].y != float(sy)) ? 2 : 0;
                    const int lo = std::max(0, y + sy), hi = std::min(sh, end + sy + ey);
                    if (hi <= lo) continue;
                    const int next = std::max(0, end + sy);
                    auto donor = dng[k]->rect(0, lo, sw, hi - lo, (end < sh && next < sh) ? next : -1);
                    donor_rows += hi - lo;
                    begin = Clock::now();
                    sums->accept(anchor, donor, noise, shifts[k], threads, y - lo, &row_mass);
                    const int adjacent = 1 + halo / rows;
                    for (int b = std::max(0, id - adjacent); b <= std::min(bands - 1, id + adjacent); ++b) {
                        const int vlo = std::max(0, b * rows - halo), vhi = std::min(sh, (b + 1) * rows + halo);
                        uint64_t total = 0;
                        for (int r = 0; r < count; r += 2) {
                            const int gy = y + r, e = gy + std::min(2, count - r);
                            if (gy >= vlo && e <= vhi && gy + sy >= vlo && e + sy + ey <= vhi)
                                total += row_mass[r / 2];
                        }
                        credit[size_t(b) * paths.size() + k] += total;
                    }
                    mass_rows += row_mass.size();
                    t.fuse += ms(begin);
                }
            }
        }
        // Fuse Accumulator::finish_cells() per-slab into render_fused() so finished CFA rows
        // remain L2-resident instead of round-tripping an entire stripe through DRAM.
        int finished_cells = 0;
        const int total_cells = (count + 1) / 2;
        int first = 0;
        if (y != 0) {
            const int take = std::min(8, count);
            if (sums) {
                const int need_cells = std::min(total_cells, (take + 1) / 2);
                auto fb = Clock::now();
                sums->finish_cells(anchor, 0, need_cells);
                t.fuse += ms(fb);
                finished_cells = need_cells;
            }
            Frame seam;
            seam.m = anchor.m;
            const int prev = int(tail.size() / size_t(sw));
            seam.m.top -= prev;
            seam.m.h = prev + take;
            seam.raw.swap(tail);
            seam.raw.insert(seam.raw.end(), anchor.raw.begin(), anchor.raw.begin() + size_t(take) * sw);
            first = std::min(4, count);
            render(seam, prev - 4, prev + first, noise, out, t);
        }
        const int last = end == sh ? count : count - 4;
        if (last > first) {
            render_fused(anchor, sums.get(), finished_cells, first, last, noise, out, t);
        }
        if (end < sh) {
            if (sums && finished_cells < total_cells) {
                auto fb = Clock::now();
                sums->finish_cells(anchor, finished_cells, total_cells);
                t.fuse += ms(fb);
                finished_cells = total_cells;
            }
            const int kept = std::min(8, count);
            tail.assign(anchor.raw.end() - size_t(kept) * sw, anchor.raw.end());
        }
    }
    for (int b = 0; b < bands; ++b) {
        const int y = b * rows, end = std::min(sh, y + rows), lo = std::max(0, y - halo), hi = std::min(sh, end + halo);
        for (size_t k = 1; k < paths.size(); ++k)
            support[k] += double(credit[size_t(b) * paths.size() + k]) / (16. * sw * (hi - lo)) * (end - y) / sh;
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
                     "{\"row_schedule\":\"native_once\",\"anchor_rows\":%llu,\"donor_rows\":%llu,"
                     "\"weight_row_sums\":%llu,\"registration_bytes\":%llu}\n",
                     (unsigned long long)anchor_rows, (unsigned long long)donor_rows,
                     (unsigned long long)mass_rows, (unsigned long long)pre_read);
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
                     "{\"frames\":%zu,\"width\":%d,\"height\":%d,\"orientation\":%d,\"bands\":%d,\"threads\":%d,"
                     "\"read_bytes\":%llu,\"write_bytes\":%llu,\"read_ms\":%.3f,\"write_ms\":%.3f,"
                     "\"compute_ms\":%.3f,\"registration_ms\":%.3f,\"fusion_ms\":%.3f,\"demosaic_ms\":%.3f,"
                     "\"wall_ms\":%.3f,\"process_peak_rss_kib\":%ld}\n",
                     paths.size(), sw, sh, meta.orient, bands, threads,
                     (unsigned long long)t.bytes_in, (unsigned long long)t.bytes_out,
                     t.input, t.output, wall - t.input - t.output,
                     t.align, t.fuse, t.render, wall, rss_kib);
    }

    bayer1x::Result res;
    res.frames = int(paths.size());
    res.width = sw;
    res.height = sh;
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
}  // namespace
}  // namespace edge

namespace bayer1x {
Result fuse_burst(const std::string &output_tiff,
                  const std::vector<std::string> &input_paths,
                  const Options &opts) {
    std::vector<const char *> cpaths;
    cpaths.reserve(input_paths.size());
    for (const auto &s : input_paths) cpaths.push_back(s.c_str());
    if (opts.scale != Scale::X1) {
        return edge::run_sr_pipeline(output_tiff.c_str(), cpaths, opts.threads, opts.force_nef, opts.quiet, opts.scale);
    }
    return edge::run_pipeline(output_tiff.c_str(), cpaths, opts.threads, opts.force_nef, opts.quiet);
}
}  // namespace bayer1x
