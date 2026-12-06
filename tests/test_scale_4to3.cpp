// tests/test_scale_4to3.cpp -- Unit tests for exact fused pre-recenter 2x -> 1.5x 4:3 Kaiser-Sinc decimator.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../heraw_scale_4to3.hpp"

namespace {

int g_fails = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void check_le(double got, double limit, const char* msg) {
    if (!std::isfinite(got) || got > limit) {
        std::fprintf(stderr, "FAIL: %s (got=%.7f limit=%.7f)\n", msg, got, limit);
        ++g_fails;
    }
}

void check_ge(double got, double limit, const char* msg) {
    if (!std::isfinite(got) || got < limit) {
        std::fprintf(stderr, "FAIL: %s (got=%.7f limit=%.7f)\n", msg, got, limit);
        ++g_fails;
    }
}

// 1. Verify ZERO global coordinate shift between pre-recenter 2x (u_edge = (r2+1)/2) and 1.5x area grid (u_edge = (2m+1)/3).
void test_zero_coordinate_shift() {
    const int H1 = 128, W1 = 128;
    const int H2 = 2 * H1, W2 = 2 * W1;
    const int H15 = (H1 * 3) / 2, W15 = (W1 * 3) / 2;

    // (a) Linear ramp f(u_edge, v_edge) = (0.004 * u_edge, 0.003 * v_edge, 0.25 + 0.002 * u_edge + 0.002 * v_edge)
    std::vector<float> src(static_cast<size_t>(H2) * W2 * 3);
    for (int y2 = 0; y2 < H2; ++y2) {
        const double ve = 0.5 * (y2 + 1.0);
        for (int x2 = 0; x2 < W2; ++x2) {
            const double ue = 0.5 * (x2 + 1.0);
            const size_t o = (static_cast<size_t>(y2) * W2 + x2) * 3;
            src[o + 0] = static_cast<float>(0.004 * ue);
            src[o + 1] = static_cast<float>(0.003 * ve);
            src[o + 2] = static_cast<float>(0.25 + 0.002 * ue + 0.002 * ve);
        }
    }
    std::vector<float> dst(static_cast<size_t>(H15) * W15 * 3, 0.0f);
    check_true(heraw_scale43::decimate_4to3_pre_recenter_band(
        src.data(), H2, W2, 0, H2, 0, H15, dst.data(), W15, 2, true), "ramp decimate ok");

    double max_err_ramp = 0.0;
    for (int my = 12; my < H15 - 12; ++my) {
        const double ve = (2.0 * my + 1.0) / 3.0;
        for (int mx = 12; mx < W15 - 12; ++mx) {
            const double ue = (2.0 * mx + 1.0) / 3.0;
            const size_t o = (static_cast<size_t>(my) * W15 + mx) * 3;
            max_err_ramp = std::max(max_err_ramp, std::fabs(dst[o + 0] - 0.004 * ue));
            max_err_ramp = std::max(max_err_ramp, std::fabs(dst[o + 1] - 0.003 * ve));
            max_err_ramp = std::max(max_err_ramp, std::fabs(dst[o + 2] - (0.25 + 0.002 * ue + 0.002 * ve)));
        }
    }
    std::fprintf(stdout, "[TEST] ramp max_err = %.3e (0 shift => < 1e-5)\n", max_err_ramp);
    check_le(max_err_ramp, 1e-5, "ramp zero shift error");

    // (b) Centered Gaussian blob centroid in physical 1x edge coords at (ux0, vy0) = (63.7, 51.3)
    const double ux0 = 63.7, vy0 = 51.3, sig = 2.5;
    for (int y2 = 0; y2 < H2; ++y2) {
        const double ve = 0.5 * (y2 + 1.0);
        for (int x2 = 0; x2 < W2; ++x2) {
            const double ue = 0.5 * (x2 + 1.0);
            const double g = std::exp(-0.5 * ((ue - ux0) * (ue - ux0) + (ve - vy0) * (ve - vy0)) / (sig * sig));
            const size_t o = (static_cast<size_t>(y2) * W2 + x2) * 3;
            src[o + 0] = src[o + 1] = src[o + 2] = static_cast<float>(g);
        }
    }
    check_true(heraw_scale43::decimate_4to3_pre_recenter_band(
        src.data(), H2, W2, 0, H2, 0, H15, dst.data(), W15, 2, true), "gaussian decimate ok");

    double sum_w = 0.0, sum_u = 0.0, sum_v = 0.0;
    for (int my = 0; my < H15; ++my) {
        const double ve = (2.0 * my + 1.0) / 3.0;
        for (int mx = 0; mx < W15; ++mx) {
            const double ue = (2.0 * mx + 1.0) / 3.0;
            const double v = dst[(static_cast<size_t>(my) * W15 + mx) * 3];
            sum_w += v;
            sum_u += v * ue;
            sum_v += v * ve;
        }
    }
    const double err_x = std::fabs(sum_u / sum_w - ux0);
    const double err_y = std::fabs(sum_v / sum_w - vy0);
    std::fprintf(stdout, "[TEST] Gaussian centroid shift: dx=%.3e dy=%.3e (1x-px)\n", err_x, err_y);
    check_le(err_x, 1e-4, "gaussian centroid x shift");
    check_le(err_y, 1e-4, "gaussian centroid y shift");
}

// 2. Verify passband flatness [0, 0.50] <= 0.06 dB and stopband attenuation [0.85, 1.00] >= 50 dB.
void test_frequency_response() {
    const int H1 = 64, W1 = 256;
    const int H2 = 2 * H1, W2 = 2 * W1;
    const int H15 = (H1 * 3) / 2, W15 = (W1 * 3) / 2;
    constexpr double kTau = 6.283185307179586476925286766559;
    std::vector<float> src(static_cast<size_t>(H2) * W2 * 3);
    std::vector<float> dst(static_cast<size_t>(H15) * W15 * 3);

    auto measure_gain_db = [&](double f1x) -> double {
        // Measure exact complex transfer gain |H(f)|^2 = 0.5*(E[y_cos^2] + E[y_sin^2]) / (A^2 / 2)
        // so Nyquist (0.75 cyc/1x-px) evaluates true |H(0.75)| without single-phase cancellation/boost.
        double ss_tot = 0.0;
        int cnt_tot = 0;
        for (int quad = 0; quad < 2; ++quad) {
            for (int y2 = 0; y2 < H2; ++y2) {
                for (int x2 = 0; x2 < W2; ++x2) {
                    const double ue = 0.5 * (x2 + 1.0);
                    const double wv = (quad == 0) ? std::cos(kTau * f1x * ue) : std::sin(kTau * f1x * ue);
                    const float val = static_cast<float>(0.5 + 0.4 * wv);
                    const size_t o = (static_cast<size_t>(y2) * W2 + x2) * 3;
                    src[o + 0] = src[o + 1] = src[o + 2] = val;
                }
            }
            heraw_scale43::decimate_4to3_pre_recenter_band(
                src.data(), H2, W2, 0, H2, 0, H15, dst.data(), W15, 2, true);
            for (int my = 16; my < H15 - 16; ++my) {
                for (int mx = 24; mx < W15 - 24; ++mx) {
                    const double ac = dst[(static_cast<size_t>(my) * W15 + mx) * 3] - 0.5;
                    ss_tot += ac * ac;
                    ++cnt_tot;
                }
            }
        }
        const double out_rms = std::sqrt(ss_tot / std::max(1, cnt_tot));
        const double in_rms = 0.4 / std::sqrt(2.0);
        return 20.0 * std::log10(std::max(out_rms / in_rms, 1e-12));
    };

    const double g025 = measure_gain_db(0.25);
    const double g050 = measure_gain_db(0.50);
    const double g075 = measure_gain_db(0.75);
    const double g085 = measure_gain_db(0.85);
    const double g092 = measure_gain_db(0.92);
    const double g098 = measure_gain_db(0.98);
    std::fprintf(stdout,
        "[TEST] 1D freq response (cyc/1x-px): 0.25=%.3fdB 0.50=%.3fdB 0.75=%.2fdB 0.85=%.2fdB 0.92=%.2fdB 0.98=%.2fdB\n",
        g025, g050, g075, g085, g092, g098);
    check_le(std::fabs(g025), 0.02, "passband 0.25 flatness");
    check_le(std::fabs(g050), 0.06, "passband 0.50 flatness <= 0.06 dB");
    check_le(g075, -15.0, "nyquist 0.75 attenuation <= -15 dB");
    check_le(g085, -49.5, "stopband 0.85 attenuation <= -49.5 dB");
    check_le(g092, -55.0, "stopband 0.92 attenuation <= -55 dB");
    check_le(g098, -55.0, "stopband 0.98 attenuation <= -55 dB");
}

// 3. Verify ZERO stripe seam across 384 -> 576 stripes (exact parity vs unstriped full-frame).
void test_zero_stripe_seam() {
    const int H1 = 768, W1 = 192; // 2 stripes of 384 1x-rows -> 576 1.5x-rows each!
    const int H2 = 2 * H1, W2 = 2 * W1;
    const int H15 = (H1 * 3) / 2, W15 = (W1 * 3) / 2;

    std::vector<float> full_src(static_cast<size_t>(H2) * W2 * 3);
    for (int y = 0; y < H2; ++y) {
        for (int x = 0; x < W2; ++x) {
            const size_t o = (static_cast<size_t>(y) * W2 + x) * 3;
            full_src[o + 0] = static_cast<float>(0.5 + 0.3 * std::sin(0.17 * y + 0.11 * x));
            full_src[o + 1] = static_cast<float>(0.4 + 0.25 * std::cos(0.23 * y - 0.19 * x));
            full_src[o + 2] = static_cast<float>(0.3 + 0.35 * std::sin(0.31 * y + 0.29 * x));
        }
    }

    std::vector<float> ref_15x(static_cast<size_t>(H15) * W15 * 3, 0.0f);
    check_true(heraw_scale43::decimate_4to3_pre_recenter_band(
        full_src.data(), H2, W2, 0, H2, 0, H15, ref_15x.data(), W15, 4, true), "unstriped full ok");

    // Stripe execution: stripe_step = 384 (1x rows -> 576 1.5x rows), halo = 192 1x rows
    const int stripe_step = 384;
    const int halo = 192;
    std::vector<float> striped_15x(static_cast<size_t>(H15) * W15 * 3, 0.0f);
    for (int y0 = 0; y0 < H1; y0 += stripe_step) {
        const int y1 = std::min(H1, y0 + stripe_step);
        const int sy0 = std::max(0, y0 - halo);
        const int sy1 = std::min(H1, y1 + halo);
        const int sub_H2 = (sy1 - sy0) * 2;
        std::vector<float> sub(static_cast<size_t>(sub_H2) * W2 * 3);
        std::memcpy(sub.data(),
                    full_src.data() + static_cast<size_t>(sy0 * 2) * W2 * 3,
                    sub.size() * sizeof(float));
        const int m0 = (y0 * 3) / 2;
        const int m1 = (y1 * 3) / 2;
        check_true(heraw_scale43::decimate_4to3_pre_recenter_band(
            sub.data(), sub_H2, W2, sy0 * 2, H2, m0, m1,
            striped_15x.data() + static_cast<size_t>(m0) * W15 * 3, W15, 4, true), "stripe decimate ok");
    }

    double max_diff = 0.0;
    for (size_t i = 0; i < ref_15x.size(); ++i) {
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(ref_15x[i] - striped_15x[i])));
    }
    std::fprintf(stdout, "[TEST] 384->576 stripe seam max_abs_diff = %.3e\n", max_diff);
    check_le(max_diff, 1e-6, "zero stripe seam equivalence");
}

// 4. Verify HDR glint negative-undershoot guard + preservation of low-level negative read noise.
void test_glint_guard_and_shadow_noise() {
    const int H1 = 48, W1 = 48;
    const int H2 = 2 * H1, W2 = 2 * W1;
    const int H15 = (H1 * 3) / 2, W15 = (W1 * 3) / 2;

    // 25x white glint on 0.0 background
    std::vector<float> src(static_cast<size_t>(H2) * W2 * 3, 0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const size_t o = (static_cast<size_t>(48 + dy) * W2 + (48 + dx)) * 3;
            src[o + 0] = src[o + 1] = src[o + 2] = 25.0f;
        }
    }
    std::vector<float> dst_unguarded(static_cast<size_t>(H15) * W15 * 3);
    std::vector<float> dst_guarded(static_cast<size_t>(H15) * W15 * 3);
    heraw_scale43::decimate_4to3_pre_recenter_band(src.data(), H2, W2, 0, H2, 0, H15, dst_unguarded.data(), W15, 2, false);
    heraw_scale43::decimate_4to3_pre_recenter_band(src.data(), H2, W2, 0, H2, 0, H15, dst_guarded.data(), W15, 2, true);
    float mn_u = 1e9f, mn_g = 1e9f;
    for (float v : dst_unguarded) mn_u = std::min(mn_u, v);
    for (float v : dst_guarded) mn_g = std::min(mn_g, v);
    std::fprintf(stdout, "[TEST] 25x glint min: unguarded=%.4f guarded=%.4f\n", mn_u, mn_g);
    check_true(mn_u < -0.5f, "unguarded glint has ringing undershoot");
    check_ge(mn_g, -1e-6, "guarded glint clamps negative undershoot to >= 0");

    // Low-contrast negative shadow noise floor [-0.01, +0.01] must be untouched by glint_guard!
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<float>(((i * 2654435761u) & 255u) / 255.0 * 0.02 - 0.01);
    }
    heraw_scale43::decimate_4to3_pre_recenter_band(src.data(), H2, W2, 0, H2, 0, H15, dst_unguarded.data(), W15, 2, false);
    heraw_scale43::decimate_4to3_pre_recenter_band(src.data(), H2, W2, 0, H2, 0, H15, dst_guarded.data(), W15, 2, true);
    double diff_shadow = 0.0;
    for (size_t i = 0; i < dst_guarded.size(); ++i) {
        diff_shadow = std::max(diff_shadow, static_cast<double>(std::fabs(dst_guarded[i] - dst_unguarded[i])));
    }
    check_le(diff_shadow, 0.0, "shadow read-noise floor completely untouched by glint guard");
}

// 5. Verify bound_only_rgb_mask 4:3 OR-reduce.
void test_mask_reduce() {
    const int H2 = 24, W2 = 24, H15 = 18, W15 = 18;
    std::vector<uint8_t> m2(static_cast<size_t>(H2) * W2, 0u);
    m2[static_cast<size_t>(5) * W2 + 5] = 0x05u; // maps to m=4 (4*4-1)/3 = 5.0!
    std::vector<uint8_t> m15(static_cast<size_t>(H15) * W15, 0u);
    heraw_scale43::reduce_mask_4to3_or_band(m2.data(), H2, W2, 0, H2, 0, H15, m15.data(), W15);
    check_true(m15[static_cast<size_t>(4) * W15 + 4] == 0x05u, "mask 4:3 exact tap OR");
}

} // namespace

int main() {
    test_zero_coordinate_shift();
    test_frequency_response();
    test_zero_stripe_seam();
    test_glint_guard_and_shadow_noise();
    test_mask_reduce();
    if (g_fails == 0) {
        std::fprintf(stdout, "PASS: test_scale_4to3 (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_scale_4to3 (%d failures)\n", g_fails);
    return 1;
}
