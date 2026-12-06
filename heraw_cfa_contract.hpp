#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "heraw_types.hpp"

namespace heraw_cfa {

enum class SensorCfaFamily : uint8_t {
    Bayer2x2 = 0,
    XTrans6x6 = 1,
};

// Immutable CFA contract constructed once at unpack/metadata boundary so downstream
// pre-processing, Stage 4/5 kernels, GPU shaders, and tail refiners dispatch cleanly
// on SensorCfaFamily instead of ad-hoc inline is_xtrans branches.
struct CfaSpec {
    SensorCfaFamily family = SensorCfaFamily::Bayer2x2;
    uint8_t period = 2;
    uint8_t map[6][6] = {};
    heraw_geom::HalfCellGreenKappa kappa{};
    uint8_t channel_counts[3] = {9, 18, 9};
    int xtrans_gblock_r = -1;
    int xtrans_gblock_c = -1;
    int bayer_g_col[2] = {1, 0};
    int bayer_rb_ry[2] = {0, 1};
    int bayer_rb_rx[2] = {0, 1};

    static inline bool is_periodic_2x2(const uint8_t cfa6x6[6][6]) noexcept {
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                if (cfa6x6[r][c] != cfa6x6[r & 1][c & 1]) return false;
            }
        }
        return true;
    }

    static inline CfaSpec from_6x6(const uint8_t cfa6x6[6][6], bool force_xtrans = false) noexcept {
        CfaSpec sp;
        std::memcpy(sp.map, cfa6x6, sizeof(sp.map));
        const bool p2 = !force_xtrans && is_periodic_2x2(cfa6x6);
        sp.family = p2 ? SensorCfaFamily::Bayer2x2 : SensorCfaFamily::XTrans6x6;
        sp.period = p2 ? 2u : 6u;
        sp.kappa = heraw_geom::HalfCellGreenKappa::from_cfa6x6(sp.map);

        sp.channel_counts[0] = sp.channel_counts[1] = sp.channel_counts[2] = 0;
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                const uint8_t ch = sp.map[r][c];
                if (ch < 3u) ++sp.channel_counts[ch];
            }
        }

        if (p2) {
            sp.bayer_g_col[0] = (sp.map[0][0] == 1u) ? 0 : 1;
            sp.bayer_g_col[1] = (sp.map[1][0] == 1u) ? 0 : 1;
            sp.bayer_rb_ry[0] = sp.bayer_rb_rx[0] = -1;
            sp.bayer_rb_ry[1] = sp.bayer_rb_rx[1] = -1;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    if (sp.map[dy][dx] == 0u) {
                        sp.bayer_rb_ry[0] = dy;
                        sp.bayer_rb_rx[0] = dx;
                    } else if (sp.map[dy][dx] == 2u) {
                        sp.bayer_rb_ry[1] = dy;
                        sp.bayer_rb_rx[1] = dx;
                    }
                }
            }
        } else {
            for (int rr = 0; rr < 5 && sp.xtrans_gblock_r < 0; ++rr) {
                for (int cc = 0; cc < 5; ++cc) {
                    if (sp.map[rr][cc] == 1u && sp.map[rr][cc + 1] == 1u &&
                        sp.map[rr + 1][cc] == 1u && sp.map[rr + 1][cc + 1] == 1u) {
                        sp.xtrans_gblock_r = rr;
                        sp.xtrans_gblock_c = cc;
                        break;
                    }
                }
            }
        }
        return sp;
    }

    inline bool is_bayer() const noexcept { return family == SensorCfaFamily::Bayer2x2; }
    inline bool is_xtrans() const noexcept { return family == SensorCfaFamily::XTrans6x6; }

    inline uint8_t at(int r, int c) const noexcept {
        if (family == SensorCfaFamily::Bayer2x2) {
            return map[r & 1][c & 1];
        }
        const int rm = ((r % 6) + 6) % 6;
        const int cm = ((c % 6) + 6) % 6;
        return map[rm][cm];
    }

    inline double channel_density(int ch) const noexcept {
        if (ch < 0 || ch > 2) return 0.25;
        return double(channel_counts[ch]) / 36.0;
    }

    inline CfaSpec shifted(int oy, int ox) const noexcept {
        uint8_t s[6][6] = {};
        const int y0 = ((oy % 6) + 6) % 6;
        const int x0 = ((ox % 6) + 6) % 6;
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                s[r][c] = map[(r + y0) % 6][(c + x0) % 6];
            }
        }
        return from_6x6(s, family == SensorCfaFamily::XTrans6x6);
    }

    // Subsampling stride strictly coprime to 6 so every 2x2 Bayer and 6x6 X-Trans
    // phase is visited uniformly without CFA channel aliasing (fixes B2).
    static inline int supercell_stride(size_t total_px, size_t target_samples = 262144u) noexcept {
        if (total_px <= target_samples + (target_samples / 7u)) return 1;
        int step = int(std::max<size_t>(1u, size_t(std::sqrt(double(total_px) / double(std::max<size_t>(1u, target_samples))))));
        while (step > 1 && ((step % 2) == 0 || (step % 3) == 0)) ++step;
        return step;
    }

    static inline float sample_channel_near(
        const float* raw, int H, int W, int r, int c, uint8_t ch, const uint8_t cfa6x6[6][6]
    ) noexcept {
        if (!raw || H <= 0 || W <= 0) return 0.0f;
        const int rc = std::clamp(r, 0, H - 1);
        const int cc = std::clamp(c, 0, W - 1);
        if (cfa6x6[rc % 6][cc % 6] == ch) return raw[size_t(rc) * size_t(W) + size_t(cc)];
        for (int rad = 1; rad <= 3; ++rad) {
            double s = 0.0, sw = 0.0;
            for (int dy = -rad; dy <= rad; ++dy) {
                const int yy = rc + dy;
                if (yy < 0 || yy >= H) continue;
                const uint8_t* rcfa = cfa6x6[yy % 6];
                const float* row = raw + size_t(yy) * size_t(W);
                for (int dx = -rad; dx <= rad; ++dx) {
                    const int xx = cc + dx;
                    if (xx < 0 || xx >= W) continue;
                    if (rcfa[xx % 6] != ch) continue;
                    const double d2 = double(dy * dy + dx * dx);
                    const double w = 1.0 / std::max(1.0, d2);
                    s += w * double(row[xx]);
                    sw += w;
                }
            }
            if (sw > 0.0) return float(s / sw);
        }
        return raw[size_t(rc) * size_t(W) + size_t(cc)];
    }
};

} // namespace heraw_cfa
