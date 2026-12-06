// heraw_xtrans_refine.hpp -- Dedicated 6x6 X-Trans Post-Stage45 Refinement Helpers
//
// Owns X-Trans-specific post-Stage45 refinement operators cleanly separated from
// 2x2 Bayer-only tail passes (M5-1/M5-2 Nyquist subspace, Direct-1x, HQ Manifold):
//   1. find_stride3_green_block: locates the unique (gr0, gc0) in [0..2]^2 whose
//      stride-3 2x2 sublattices are 100% pure Green across all 36 X-Trans phases.
//   2. eval_xtrans_texture_shutter: 4-sublattice pure-Green stride-3 Laplacian
//      8-lag autocovariance texture witness (fixes B5: TextureWitness1x on X-Trans).
//      Because the four phases (gr0 + dy, gc0 + dx) with dy,dx in {0,1} mod 3 are
//      strictly disjoint pixel sets of the same Green channel and all 8 lags satisfy
//      |dy|+|dx| >= 3 on the stride-3 lattice, white shot/read noise has exact zero
//      expectation and identical null SE sqrt(8)/6 as the 2x2 Bayer witness.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace heraw_xtrans_refine {

// Find the unique (gr0, gc0) in [0..2]^2 such that every (gr0 + 3*r + dy, gc0 + 3*c + dx)
// for dy, dx in {0, 1} is Green (channel 1) on the 6x6 X-Trans supercell.
inline bool find_stride3_green_block(const uint8_t cf[6][6], int& out_gr0, int& out_gc0) noexcept {
    for (int gr0 = 0; gr0 < 3; ++gr0) {
        for (int gc0 = 0; gc0 < 3; ++gc0) {
            bool ok = true;
            for (int ry = 0; ry < 6 && ok; ry += 3) {
                for (int rx = 0; rx < 6 && ok; rx += 3) {
                    for (int dy = 0; dy < 2 && ok; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            if (cf[(gr0 + ry + dy) % 6][(gc0 + rx + dx) % 6] != 1u) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if (ok) {
                out_gr0 = gr0;
                out_gc0 = gc0;
                return true;
            }
        }
    }
    return false;
}

// Single-shutter X-Trans native texture witness at 1x coordinate (y, x).
// Requires h >= 41 + gr0 and w >= 41 + gc0 (always satisfied for h >= 44, w >= 44).
inline float eval_xtrans_texture_shutter(
    const float* raw, const float* fy, const float* fx,
    int h, int w, int gr0, int gc0, int y, int x) noexcept {
    if (!raw || h < 41 + gr0 || w < 41 + gc0) return 0.0f;
    if (fy && fx) {
        const size_t t = size_t(std::clamp(y / 2, 0, h / 2 - 1)) * size_t(w / 2) +
                         size_t(std::clamp(x / 2, 0, w / 2 - 1));
        const float yy = float(y) + 2.0f * fy[t];
        const float xx = float(x) + 2.0f * fx[t];
        if (!(yy >= 0.0f && yy < float(h) && xx >= 0.0f && xx < float(w))) return 0.0f;
        y = int(yy + 0.5f);
        x = int(xx + 0.5f);
    }
    const int y_max0 = ((h - 41 - gr0) / 3) * 3;
    const int x_max0 = ((w - 41 - gc0) / 3) * 3;
    const int y0 = std::clamp((std::max(0, y - 20 - gr0 + 1) / 3) * 3, 0, y_max0);
    const int x0 = std::clamp((std::max(0, x - 20 - gc0 + 1) / 3) * 3, 0, x_max0);

    constexpr int dy[] = {0, 3, 2, 1, 2, -2, -2, -1};
    constexpr int dx[] = {3, 0, 1, 2, 2,  2,  1,  2};
    const ptrdiff_t w3 = ptrdiff_t(w) * 3;
    float k[4][8]{};
    float q = 1.0f;

    for (int ph = 0; ph < 4; ++ph) {
        const int py = gr0 + (ph >> 1);
        const int px = gc0 + (ph & 1);
        float ac[12][12];
        for (int r = 0; r < 12; ++r) {
            const float* p = raw + size_t(y0 + 3 * (r + 1) + py) * size_t(w) + size_t(x0 + 3 + px);
            for (int c = 0; c < 12; ++c, p += 3) {
                ac[r][c] = p[0] - 0.25f * (p[-3] + p[3] + p[-w3] + p[w3]);
            }
        }
        float en = 0.0f;
        for (int r = 3; r < 9; ++r) {
            for (int c = 3; c < 9; ++c) {
                const float a = ac[r][c];
                en += a * a;
                for (int j = 0; j < 8; ++j) k[ph][j] += a * ac[r + dy[j]][c + dx[j]];
            }
        }
        float m = 0.0f;
        for (float z : k[ph]) m += z * z;
        const float amp = std::sqrt(m);
        if (!(amp > 0.0f)) return 0.0f;
        q = std::min(q, std::clamp(6.0f * amp / (std::sqrt(8.0f) * en + 1e-24f) - 1.0f, 0.0f, 1.0f));
        if (q == 0.0f) return 0.0f;
        for (float& z : k[ph]) z /= amp;
        for (int f = 0; f < ph; ++f) {
            float dot = 0.0f;
            for (int j = 0; j < 8; ++j) dot += k[ph][j] * k[f][j];
            const float common = std::max(0.0f, dot) * std::max(0.0f, dot);
            q = std::min(q, std::clamp(common / std::max(1e-6f, 1.0f - common) - 1.0f, 0.0f, 1.0f));
            if (q == 0.0f) return 0.0f;
        }
    }
    return q;
}

} // namespace heraw_xtrans_refine
