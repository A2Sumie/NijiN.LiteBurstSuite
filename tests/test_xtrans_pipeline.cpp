// tests/test_xtrans_pipeline.cpp -- Targeted regression & invariant tests for
// Preview3 live bug fixes (B1-B5, B8, B10a-e) and X-Trans pipeline separation.
// Intended to be compiled with -std=c++20 -fsanitize=address,undefined -Wall -Wextra -Werror.

#include "../heraw_cfa_contract.hpp"
#include "../heraw_types.hpp"
#include "../heraw_xtrans_preproc.hpp"
#include "../heraw_xtrans_refine.hpp"
#include "../heraw_stage4c_subspace.hpp"
#include "../heraw_photo_flux_sharp.hpp"
#include "../heraw_suite_exr_stream.hpp"
#include "../nj_native_colour.hpp"
#include "../nj_noise_band.hpp"
#include "../nj_rigid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("XTRANS_TEST_FAIL: ") + msg);
}

static constexpr uint8_t kBaseXTrans[6][6] = {
    {1, 2, 1, 1, 0, 1},
    {0, 1, 0, 2, 1, 2},
    {1, 2, 1, 1, 0, 1},
    {1, 0, 1, 1, 2, 1},
    {2, 1, 2, 0, 1, 0},
    {1, 0, 1, 1, 2, 1}
};

static constexpr uint8_t kRggb[6][6] = {
    {0, 1, 0, 1, 0, 1},
    {1, 2, 1, 2, 1, 2},
    {0, 1, 0, 1, 0, 1},
    {1, 2, 1, 2, 1, 2},
    {0, 1, 0, 1, 0, 1},
    {1, 2, 1, 2, 1, 2}
};

static void shift_cfa(const uint8_t src[6][6], int sy, int sx, uint8_t dst[6][6]) {
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c)
            dst[r][c] = src[(r + sy) % 6][(c + sx) % 6];
}

// B1: Verify BOTH plan_streaming_execution() AND the combined execute_sr_group stripe_step
// are strictly monotonically non-decreasing in budget across active_rgb_bytes (no discontinuity cliff).
static void test_b1_monotonic_stripe_step() {
    auto check_monotone = [&](int H1, int W1, int N, int out_s, int halo, int stream_pref,
                              const double* budgets, int nb) {
        const uint64_t stripe_row_b = uint64_t(W1) * (4ULL * uint64_t(N) + 16ULL * uint64_t(out_s * out_s));
        const uint64_t active_rgb_bytes = uint64_t(H1) * uint64_t(W1) * uint64_t(out_s * out_s) * 3ULL * 4ULL;
        int prev_plan = 0;
        int prev_step = 0;
        for (int i = 0; i < nb; ++i) {
            const auto splan = heraw_stream::plan_streaming_execution(N, H1, W1, out_s, stream_pref, budgets[i]);
            require(splan.stripe_h1 >= prev_plan,
                    "B1 plan_streaming_execution stripe_h1 non-monotonic inversion");
            prev_plan = splan.stripe_h1;

            const uint64_t budget_bytes = uint64_t(std::clamp(budgets[i], 0.0625, 256.0) * 1073741824.0);
            const uint64_t avail_work_b = std::max(
                budget_bytes / 4ULL,
                (budget_bytes > active_rgb_bytes)
                    ? (((budget_bytes - active_rgb_bytes) * 75ULL) / 100ULL)
                    : 0ULL);
            const uint64_t max_tot_rows = avail_work_b / std::max<uint64_t>(1ULL, stripe_row_b);
            const int budget_step = (max_tot_rows > uint64_t(2 * halo + 128))
                ? int(std::min<uint64_t>(uint64_t(H1), max_tot_rows - uint64_t(2 * halo)))
                : 128;
            const int raw_step = std::max(128, std::min(splan.stripe_h1, budget_step));
            const int step_quantum = (raw_step >= 256 && H1 >= 512) ? 256 : 64;
            const int stripe_step = std::clamp(((raw_step + step_quantum - 1) / step_quantum) * step_quantum, 128, H1);
            require(stripe_step >= 128, "B1 stripe_step below 128");
            require(stripe_step >= prev_step, "B1 combined stripe_step non-monotonic inversion");
            prev_step = stripe_step;
        }
        return prev_step;
    };
    const double b_dense[] = {
        0.10, 0.25, 0.50, 0.65, 0.80, 0.90, 0.95, 0.99, 1.00, 1.01,
        1.05, 1.10, 1.15, 1.25, 1.35, 1.50, 1.75, 2.00, 2.02, 2.05,
        2.20, 2.50, 3.00, 3.99, 4.00, 6.00, 8.00
    };
    const int nb = int(sizeof(b_dense) / sizeof(double));
    const int s_full = check_monotone(5504, 8256, 38, 2, 384, 1, b_dense, nb);
    const int s_crop1 = check_monotone(5504, 4096, 1, 2, 384, 1, b_dense, nb);
    const int s_crop3 = check_monotone(5504, 4096, 3, 2, 384, 1, b_dense, nb);
    (void)check_monotone(5504, 4096, 1, 2, 384, 0, b_dense, nb);
    (void)check_monotone(1024, 1024, 4, 1, 192, 1, b_dense, nb);
    std::printf("B1_monotonic_stripe_step=PASS (full_8G=%d crop1_8G=%d crop3_8G=%d)\n",
                s_full, s_crop1, s_crop3);
}

// B2: Verify supercell_stride is strictly coprime to 6 for all camera sizes (X-H2 40MP,
// X-H2S 26MP, A7S3 12MP, 20MP) and estimate_anchor_channel_noise2 recovers all 3 channels.
static void test_b2_xtrans_anchor_noise2() {
    const size_t cam_pixels[] = {
        size_t(7752) * 5178, // X-H2 40MP
        size_t(6264) * 4176, // X-H2S 26MP
        size_t(4240) * 2832, // 12MP Bayer
        size_t(5406) * 3604, // 20MP Bayer
        size_t(8256) * 5504, // Z8 45MP
        size_t(11648) * 8736 // GFX 102MP
    };
    for (size_t npx : cam_pixels) {
        const int st = heraw_cfa::CfaSpec::supercell_stride(npx, 262144u);
        require(st == 1 || ((st % 2) != 0 && (st % 3) != 0),
                "B2 supercell_stride not coprime to 6");
    }

    // Large enough to trigger step > 1 (> 262144 px) with 6-multiple dims (600x600 = 360000 px)
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.002f);
    {
        const int H = 600, W = 600;
        std::vector<float> raw(size_t(H) * size_t(W));
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const uint8_t ch = kBaseXTrans[r % 6][c % 6];
                const float base = (ch == 0) ? 0.30f : ((ch == 1) ? 0.20f : 0.10f);
                raw[size_t(r) * W + c] = base + nd(rng);
            }
        }
        const auto noise2 = heraw_photo_flux::estimate_anchor_channel_noise2(
            raw.data(), H, W, 0, kBaseXTrans, 0.985f, 0.0, 1e-4);
        require(std::fabs(noise2[0] - 0.30e-4) < 0.03e-4, "B2 X-Trans R channel median failed");
        require(std::fabs(noise2[1] - 0.20e-4) < 0.03e-4, "B2 X-Trans G channel median failed");
        require(std::fabs(noise2[2] - 0.10e-4) < 0.03e-4, "B2 X-Trans B channel median failed");
    }
    // Check all 36 phases on 192x192
    for (int sy = 0; sy < 6; ++sy) {
        for (int sx = 0; sx < 6; ++sx) {
            uint8_t cf[6][6];
            shift_cfa(kBaseXTrans, sy, sx, cf);
            const int H = 192, W = 192;
            std::vector<float> raw(size_t(H) * size_t(W));
            for (int r = 0; r < H; ++r)
                for (int c = 0; c < W; ++c) {
                    const uint8_t ch = cf[r % 6][c % 6];
                    raw[size_t(r) * W + c] = (ch == 0 ? 0.30f : (ch == 1 ? 0.20f : 0.10f)) + nd(rng);
                }
            const auto n2 = heraw_photo_flux::estimate_anchor_channel_noise2(
                raw.data(), H, W, 0, cf, 0.985f, 0.0, 1e-4);
            require(std::fabs(n2[0] - 0.30e-4) < 0.03e-4 &&
                    std::fabs(n2[1] - 0.20e-4) < 0.03e-4 &&
                    std::fabs(n2[2] - 0.10e-4) < 0.03e-4,
                    "B2 noise2 failed on one of 36 X-Trans phases");
        }
    }
    // Verify Bayer on 600x600 (step > 1)
    {
        const int H = 600, W = 600;
        std::vector<float> raw(size_t(H) * size_t(W));
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c) {
                const uint8_t ch = kRggb[r % 6][c % 6];
                raw[size_t(r) * W + c] = (ch == 0 ? 0.30f : (ch == 1 ? 0.20f : 0.10f)) + nd(rng);
            }
        const auto n2 = heraw_photo_flux::estimate_anchor_channel_noise2(
            raw.data(), H, W, 0, kRggb, 0.985f, 0.0, 1e-4);
        require(std::fabs(n2[0] - 0.30e-4) < 0.03e-4 &&
                std::fabs(n2[1] - 0.20e-4) < 0.03e-4 &&
                std::fabs(n2[2] - 0.10e-4) < 0.03e-4,
                "B2 Bayer noise2 failed");
    }
    std::puts("B2_anchor_noise2_36phase=PASS");
}

// B3: Verify nj_noise::refine_flow global_kr_kb removes stripe seam discontinuity
static void test_b3_noise_band_stripe_continuity() {
    const int H = 192, W = 128, N = 4;
    const int Hh = H / 2, Wh = W / 2;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.005f);

    // Two-zone sky (blue-tinted top) / warm ground (red-tinted bottom)
    std::vector<float> rgb_full(size_t(H) * W * 3, 0.0f);
    std::vector<std::vector<float>> frames(N, std::vector<float>(size_t(H) * W, 0.0f));
    std::vector<std::vector<float>> fy(N, std::vector<float>(size_t(Hh) * Wh, 0.0f));
    std::vector<std::vector<float>> fx(N, std::vector<float>(size_t(Hh) * Wh, 0.0f));
    std::vector<std::vector<float>> mw(N, std::vector<float>(size_t(Hh) * Wh, 1.0f));
    std::vector<uint8_t> dup(N, 0u);
    std::vector<float> sats(N, 0.985f);

    for (int r = 0; r < H; ++r) {
        const float t = float(r) / float(H - 1);
        const float g = 0.12f + 0.06f * t;
        const float r_ch = g * (r < H / 2 ? 0.85f : 1.25f);
        const float b_ch = g * (r < H / 2 ? 1.30f : 0.78f);
        for (int c = 0; c < W; ++c) {
            const float rg = r_ch + nd(rng);
            const float gg = g + nd(rng);
            const float bg = b_ch + nd(rng);
            rgb_full[(size_t(r) * W + c) * 3 + 0] = rg;
            rgb_full[(size_t(r) * W + c) * 3 + 1] = gg;
            rgb_full[(size_t(r) * W + c) * 3 + 2] = bg;
            const uint8_t ch = kBaseXTrans[r % 6][c % 6];
            const float clean = (ch == 0) ? r_ch : ((ch == 1) ? g : b_ch);
            for (int n = 0; n < N; ++n) {
                frames[n][size_t(r) * W + c] = clean + nd(rng);
            }
        }
    }

    const float wb[3] = {1.0f, 1.0f, 1.0f};
    const float lca[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> ois(size_t(N) * 4, 0.0f);
    const float g_krb[2] = {0.05f, 0.04f};

    std::vector<float> rgb_unstriped = rgb_full;
    nj_noise::refine_flow(
        rgb_unstriped.data(), H, W, kBaseXTrans, frames, fy, fx, mw, dup, sats.data(),
        2.5e-5, 0.0, wb, lca, ois, 0, 0.5f * H, 0.5f * W, 1.0f / std::max(H, W),
        0, H, 2, 1.0f, g_krb);

    // Striped run with generous overlap halo (same core split at H/2)
    std::vector<float> rgb_striped = rgb_full;
    const int split_y = H / 2;
    nj_noise::refine_flow(
        rgb_striped.data(), H, W, kBaseXTrans, frames, fy, fx, mw, dup, sats.data(),
        2.5e-5, 0.0, wb, lca, ois, 0, 0.5f * H, 0.5f * W, 1.0f / std::max(H, W),
        0, split_y, 2, 1.0f, g_krb);
    nj_noise::refine_flow(
        rgb_striped.data(), H, W, kBaseXTrans, frames, fy, fx, mw, dup, sats.data(),
        2.5e-5, 0.0, wb, lca, ois, 0, 0.5f * H, 0.5f * W, 1.0f / std::max(H, W),
        split_y, H, 2, 1.0f, g_krb);

    double max_diff = 0.0;
    for (int r = split_y - 2; r < split_y + 2; ++r)
        for (int c = 8; c < W - 8; ++c)
            for (int ch = 0; ch < 3; ++ch)
                max_diff = std::max(max_diff, double(std::fabs(
                    rgb_unstriped[(size_t(r) * W + c) * 3 + ch] -
                    rgb_striped[(size_t(r) * W + c) * 3 + ch])));
    require(max_diff < 1e-6, "B3 striped vs unstriped discontinuity with global_kr_kb");
    std::printf("B3_noise_band_stripe_continuity=PASS (seam_max_diff=%.3g)\n", max_diff);
}

// B4: Verify X-Trans 2x2 all-green block HH sigma is invariant to R/B color offset
// and hot pixels on strongly colored flat fields are cleanly detected & repaired.
static void test_b4_xtrans_hot_pixel_sigma() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.002f);
    const int H = 120, W = 120;
    const float wb[3] = {1.8f, 1.0f, 1.5f};

    for (int sy = 0; sy < 6; ++sy) {
        for (int sx = 0; sx < 6; ++sx) {
            uint8_t cf[6][6];
            shift_cfa(kBaseXTrans, sy, sx, cf);
            const auto spec = heraw_cfa::CfaSpec::from_6x6(cf, true);
            std::vector<float> frame(size_t(H) * W);
            // Strongly colored flat field: R=0.05, G=0.40, B=0.85
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    const uint8_t ch = cf[r % 6][c % 6];
                    const float base = (ch == 0) ? 0.05f : ((ch == 1) ? 0.40f : 0.85f);
                    frame[size_t(r) * W + c] = base + nd(rng);
                }
            }
            const float sig = heraw_xtrans_preproc::estimate_green_hh_sigma(frame.data(), H, W, spec);
            // Must track true noise sigma (~0.002), NOT R/B color offset (~0.40)!
            require(sig > 0.0008f && sig < 0.005f, "B4 estimate_green_hh_sigma inflated by R/B color offset");

            // Regression guard (#30): clean saturated Red/Blue field MUST NOT lose R/B chroma!
            {
                std::vector<float> sat_red(size_t(H) * W);
                for (int r = 0; r < H; ++r) {
                    for (int c = 0; c < W; ++c) {
                        const uint8_t ch = cf[r % 6][c % 6];
                        const bool right_half = (c >= W / 2);
                        const float base = right_half
                            ? ((ch == 0) ? 0.85f : 0.04f)
                            : ((ch == 2) ? 0.85f : 0.04f);
                        sat_red[size_t(r) * W + c] = base + 0.25f * nd(rng);
                    }
                }
                const size_t false_hot = heraw_xtrans_preproc::clean_hot_pixels_xtrans_frame(
                    sat_red, nullptr, H, W, spec, wb, true, false, true, false,
                    [](int, float, bool) { return 0.0f; }, 1,
                    [](int rows, int, auto&& fn) { fn(0, rows, 0); });
                require(false_hot == 0u, "B4 false hot-pixel deletion on saturated R/B X-Trans region");
            }

            if (sy == 0 && sx == 0) {
                // Camera-neutral field with realistic WB={1.8, 1.0, 1.5} AND saturated R/B field:
                // injected +0.12 isolated hot pixels across R/G/B sites must ALL be repaired
                // without touching clean pixels.
                for (int mode = 0; mode < 2; ++mode) {
                    std::vector<float> fld(size_t(H) * W);
                    for (int r = 0; r < H; ++r) {
                        for (int c = 0; c < W; ++c) {
                            const uint8_t ch = cf[r % 6][c % 6];
                            const float base = (mode == 0)
                                ? (0.40f / wb[ch])
                                : ((ch == 0) ? 0.70f : ((ch == 1) ? 0.05f : 0.04f));
                            fld[size_t(r) * W + c] = base + nd(rng);
                        }
                    }
                    const float sig_f = heraw_xtrans_preproc::estimate_green_hh_sigma(fld.data(), H, W, spec);
                    require(sig_f > 0.0008f && sig_f < 0.005f, "B4 field sigma out of range");

                    const std::pair<int, int> hot_pts[10] = {
                        {20, 20}, {25, 41}, {33, 55}, {44, 62}, {51, 30},
                        {60, 77}, {71, 48}, {82, 91}, {93, 27}, {101, 66}
                    };
                    std::vector<float> orig_vals(10);
                    for (int i = 0; i < 10; ++i) {
                        const size_t idx = size_t(hot_pts[i].first) * W + hot_pts[i].second;
                        orig_vals[size_t(i)] = fld[idx];
                        fld[idx] += 0.12f;
                    }
                    const size_t fixed = heraw_xtrans_preproc::clean_hot_pixels_xtrans_frame(
                        fld, nullptr, H, W, spec, wb, true, false, true, false,
                        [](int, float, bool) { return 0.0f; }, 1,
                        [](int rows, int, auto&& fn) { fn(0, rows, 0); });
                    require(fixed >= 10 && fixed <= 15, "B4 hot pixel count out of expected range");
                    for (int i = 0; i < 10; ++i) {
                        const size_t idx = size_t(hot_pts[i].first) * W + hot_pts[i].second;
                        require(std::fabs(fld[idx] - orig_vals[size_t(i)]) < 0.015f,
                                "B4 injected hot pixel was not repaired");
                    }
                }
            }
        }
    }
    std::puts("B4_xtrans_green_hh_sigma_36phase=PASS");
}

// B5: Verify TextureWitness1x activates on ALL 36 X-Trans phases for real multi-shutter
// texture and rejects pure independent white noise (and preserves Bayer behavior).
static void test_b5_xtrans_texture_witness() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    const int H = 64, W = 64;
    std::vector<std::vector<float>> fy, fx;

    // 1. All 36 X-Trans phases: real texture must score > 0.75, white noise must stay near 0
    int noise_fp = 0;
    for (int sy = 0; sy < 6; ++sy) {
        for (int sx = 0; sx < 6; ++sx) {
            uint8_t cf[6][6];
            shift_cfa(kBaseXTrans, sy, sx, cf);
            int gr0 = -1, gc0 = -1;
            require(heraw_xtrans_refine::find_stride3_green_block(cf, gr0, gc0),
                    "B5 failed to locate stride-3 2x2 Green block");

            std::vector<std::vector<float>> tex_frames(2, std::vector<float>(size_t(H) * W));
            std::vector<std::vector<float>> noise_frames(2, std::vector<float>(size_t(H) * W));
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    const float sig = 0.35f + 0.08f * std::sin(0.85f * c + 0.55f * r)
                                            + 0.05f * std::cos(0.70f * c - 1.05f * r);
                    for (int n = 0; n < 2; ++n) {
                        tex_frames[n][size_t(r) * W + c] = sig + 0.05f * nd(rng);
                        noise_frames[n][size_t(r) * W + c] = 0.35f + nd(rng);
                    }
                }
            }
            nj_col::TextureWitness1x w_tex(H, W, cf, tex_frames, fy, fx, nullptr);
            const float q_tex = w_tex.at(32, 32);
            require(q_tex > 0.75f, "B5 X-Trans TextureWitness1x missed real multi-shutter texture");

            nj_col::TextureWitness1x w_noise(H, W, cf, noise_frames, fy, fx, nullptr);
            const float q_noise = w_noise.at(32, 32);
            if (q_noise > 0.05f) ++noise_fp;
        }
    }
    require(noise_fp <= 1, "B5 X-Trans TextureWitness1x false-positive rate on white noise too high");

    // 2. Bayer zero-regression check
    {
        std::vector<std::vector<float>> tex_frames(2, std::vector<float>(size_t(H) * W));
        std::vector<std::vector<float>> noise_frames(2, std::vector<float>(size_t(H) * W));
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const float sig = 0.35f + 0.08f * std::sin(0.85f * c + 0.55f * r)
                                        + 0.05f * std::cos(0.70f * c - 1.05f * r);
                for (int n = 0; n < 2; ++n) {
                    tex_frames[n][size_t(r) * W + c] = sig + 0.05f * nd(rng);
                    noise_frames[n][size_t(r) * W + c] = 0.35f + nd(rng);
                }
            }
        }
        nj_col::TextureWitness1x w_tex(H, W, kRggb, tex_frames, fy, fx, nullptr);
        nj_col::TextureWitness1x w_noise(H, W, kRggb, noise_frames, fy, fx, nullptr);
        require(w_tex.at(32, 32) > 0.75f, "B5 Bayer TextureWitness1x regression");
        require(w_noise.at(32, 32) < 0.05f, "B5 Bayer white-noise regression");
    }
    std::printf("B5_xtrans_texture_witness_36phase=PASS (noise_fp=%d/36)\n", noise_fp);
}

// B8: Verify evaluate_c7_on_overviews certifies N = 38 frames without N > 32 early bailout
static void test_b8_c7_38_frames() {
    const int N = 38, H = 96, W = 96;
    std::mt19937 rng(3838);
    std::uniform_real_distribution<float> ud(0.05f, 0.55f);
    std::normal_distribution<float> nd(0.0f, 0.0005f);
    // Build a non-periodic textured scene (3x3 box-smoothed random field) so all 16 landmarks are unique
    std::vector<float> raw_tex(size_t(H) * W), scene(size_t(H) * W);
    for (float& v : raw_tex) v = ud(rng);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float s = 0.0f;
            int cnt = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int rr = std::clamp(r + dy, 0, H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int cc = std::clamp(c + dx, 0, W - 1);
                    s += raw_tex[size_t(rr) * W + cc];
                    ++cnt;
                }
            }
            scene[size_t(r) * W + c] = s / float(cnt);
        }
    }
    std::vector<std::vector<float>> ov(size_t(N), std::vector<float>(size_t(H) * W));
    std::vector<float> meds(size_t(N), 0.30f);
    for (int n = 0; n < N; ++n) {
        const float g_n = 1.0f + 0.002f * std::sin(float(n));
        for (size_t i = 0; i < size_t(H) * W; ++i) {
            ov[size_t(n)][i] = std::clamp(scene[i] * g_n + nd(rng), 0.02f, 0.70f);
        }
    }
    const auto res = heraw_c7::evaluate_c7_on_overviews(ov, H, W, meds);
    require(res.has_frame_rel_ev, "B8 C7 failed to certify N=38 burst");
    require(res.frame_rel_ev.size() == size_t(N), "B8 C7 frame_rel_ev size != 38");
    require(res.provenance == heraw_c7::C7Provenance::MATCHED_SAME_DOSE,
            "B8 C7 unexpected provenance on 38 matched frames");
    for (int n = 0; n < N; ++n) {
        require(std::fabs(res.frame_rel_ev[size_t(n)]) < 0.05f, "B8 C7 rel_ev drift on N=38");
    }
    std::puts("B8_c7_38_frames=PASS");
}

// B10a-e & S1 track_crop_shifts_xtrans
static void test_b10_and_s1_contracts() {
    // B10a: CfaSpec contract
    const auto bayer = heraw_cfa::CfaSpec::from_6x6(kRggb, false);
    const auto xtrans = heraw_cfa::CfaSpec::from_6x6(kBaseXTrans, true);
    require(bayer.is_bayer() && !bayer.is_xtrans() && bayer.period == 2, "B10a Bayer spec");
    require(xtrans.is_xtrans() && !xtrans.is_bayer() && xtrans.period == 6, "B10a X-Trans spec");
    require(std::fabs(bayer.channel_density(1) - 0.50) < 1e-9, "B10a Bayer G density");
    require(std::fabs(xtrans.channel_density(1) - 20.0 / 36.0) < 1e-9, "B10a X-Trans G density");
    require(std::fabs(xtrans.channel_density(0) - 8.0 / 36.0) < 1e-9, "B10a X-Trans R density");

    // B10b: build_directional_green_1x accuracy & thread determinism
    {
        const int H = 96, W = 96;
        std::vector<float> raw(size_t(H) * W);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const float g = 0.25f + 0.10f * std::sin(0.08f * c) + 0.08f * std::cos(0.07f * r);
                const uint8_t ch = kBaseXTrans[r % 6][c % 6];
                raw[size_t(r) * W + c] = (ch == 1) ? g : (ch == 0 ? 1.2f * g : 0.8f * g);
            }
        }
        std::vector<float> g1(size_t(H) * W, 0.0f), g4(size_t(H) * W, 0.0f);
        heraw_xtrans_preproc::build_directional_green_1x(
            raw.data(), g1.data(), H, W, xtrans, 1,
            [](int rows, int, auto&& fn) { fn(0, rows, 0); });
        heraw_xtrans_preproc::build_directional_green_1x(
            raw.data(), g4.data(), H, W, xtrans, 4,
            [](int rows, int nt, auto&& fn) {
                for (int t = 0; t < nt; ++t) {
                    const int r0 = (rows * t) / nt, r1 = (rows * (t + 1)) / nt;
                    if (r0 < r1) fn(r0, r1, t);
                }
            });
        double max_t = 0.0, sse = 0.0;
        int cnt = 0;
        for (int r = 4; r < H - 4; ++r) {
            for (int c = 4; c < W - 4; ++c) {
                const size_t i = size_t(r) * W + c;
                max_t = std::max(max_t, double(std::fabs(g1[i] - g4[i])));
                const float gt = 0.25f + 0.10f * std::sin(0.08f * c) + 0.08f * std::cos(0.07f * r);
                const double e = double(g1[i] - gt);
                sse += e * e; ++cnt;
            }
        }
        require(max_t == 0.0, "B10b build_directional_green_1x thread determinism");
        require(std::sqrt(sse / cnt) < 0.005, "B10b build_directional_green_1x gradient RMSE");
    }

    // B10c: FrameCensorSpec 6x6 clip_at & min_clip_level
    {
        heraw_s4c::FrameCensorSpec sp;
        sp.has_clip_6x6 = true;
        for (int i = 0; i < 36; ++i) sp.clip_level_6x6[size_t(i)] = 0.90f + 0.002f * float(i);
        require(std::fabs(sp.min_clip_level() - 0.90f) < 1e-6f, "B10c min_clip_level 6x6");
        require(std::fabs(sp.clip_at(14, 15) - sp.clip_level_6x6[2 * 6 + 3]) < 1e-6f, "B10c clip_at 6x6");
    }

    // B10d: nj_rigid::censored_points runs cleanly on X-Trans with 20/36, 8/36 density
    {
        const int H = 48, W = 48, N = 6;
        const int Hh = H / 2, Wh = W / 2;
        std::vector<float> rgb(size_t(2 * H) * size_t(2 * W) * 3, 0.25f);
        std::vector<std::vector<float>> raw(size_t(N), std::vector<float>(size_t(H) * W, 0.25f));
        std::vector<std::vector<float>> fy(size_t(N), std::vector<float>(size_t(Hh) * Wh, 0.0f));
        std::vector<std::vector<float>> fx(size_t(N), std::vector<float>(size_t(Hh) * Wh, 0.0f));
        // Insert a bright spot in frame 0 & companions so censored_points evaluates a cell
        raw[0][size_t(24) * W + 24] = 0.85f;
        for (int n = 1; n < N; ++n) raw[size_t(n)][size_t(24) * W + 24] = 0.85f;
        nj_rigid::censored_points(rgb.data(), H, W, kBaseXTrans, raw, fy, fx);
        for (float v : rgb) require(std::isfinite(v), "B10d non-finite output from nj_rigid::censored_points");
    }

    // B10e: Fuji 0x1023 AF normalization uses ExifImageWidth/Height (4416x2944), not 7728x5152
    {
        float nx = -1.0f, ny = -1.0f;
        heraw_xtrans_preproc::normalize_fuji_af_coords(2905, 1392, 4416, 2944, 7728, 5152, nx, ny);
        require(std::fabs(nx - (2905.0f / 4416.0f)) < 1e-5f, "B10e Fuji AF norm_x mismatch");
        require(std::fabs(ny - (1392.0f / 2944.0f)) < 1e-5f, "B10e Fuji AF norm_y mismatch");
    }

    // S1: track_crop_shifts_xtrans recovers exact 6-px-aligned crop shifts
    {
        struct MockXtFrame {
            std::vector<uint16_t> bayer;
            uint8_t cfa6x6[6][6] = {};
            float black_6x6[6][6] = {};
            float white = 16383.0f;
            float min_span() const noexcept { return 1.0f; }
            float raw_f32(size_t i) const noexcept { return float(bayer[i]); }
        };
        const int full_H = 240, full_W = 240;
        const int pad_r0 = 48, pad_c0 = 48, pad_r1 = 168, pad_c1 = 168;
        const std::array<int, 2> true_shifts[4] = {{0, 0}, {12, -18}, {-6, 18}, {18, 6}};
        std::vector<MockXtFrame> frames(4);
        std::vector<int> light_idx = {0, 1, 2, 3};
        for (int n = 0; n < 4; ++n) {
            auto& fr = frames[size_t(n)];
            std::memcpy(fr.cfa6x6, kBaseXTrans, sizeof(kBaseXTrans));
            fr.bayer.resize(size_t(full_H) * full_W);
            const int dy = true_shifts[n][0], dx = true_shifts[n][1];
            for (int r = 0; r < full_H; ++r) {
                for (int c = 0; c < full_W; ++c) {
                    const float sy = float(r - dy), sx = float(c - dx);
                    const float g = 0.25f
                        + 0.14f * std::exp(-((sy - 108.0f) * (sy - 108.0f) + (sx - 108.0f) * (sx - 108.0f)) / 180.0f)
                        + 0.11f * std::exp(-((sy - 84.0f) * (sy - 84.0f) + (sx - 126.0f) * (sx - 126.0f)) / 90.0f)
                        + 0.08f * std::sin(0.11f * sx + 0.07f * sy) * std::cos(0.05f * sx - 0.13f * sy);
                    fr.bayer[size_t(r) * full_W + c] = uint16_t(std::clamp(g, 0.01f, 0.95f) * 16383.0f);
                }
            }
        }
        std::vector<uint8_t> ambig(4, 0u);
        std::vector<std::array<int, 2>> est(4, {0, 0});
        const size_t moved = heraw_xtrans_preproc::track_crop_shifts_xtrans(
            frames, light_idx, full_H, full_W, pad_r0, pad_c0, pad_r1, pad_c1, ambig, est);
        require(moved == 3u, "S1 track_crop_shifts_xtrans did not detect all 3 shifted companions");
        for (int n = 0; n < 4; ++n) {
            require((est[size_t(n)][0] % 6) == 0 && (est[size_t(n)][1] % 6) == 0,
                    "S1 track_crop_shifts_xtrans returned non-multiple-of-6 shift");
            require(est[size_t(n)][0] == true_shifts[n][0] && est[size_t(n)][1] == true_shifts[n][1],
                    "S1 track_crop_shifts_xtrans did not recover exact shift");
        }
    }
    std::puts("B10_and_S1_contracts=PASS");
}

int main() {
    test_b1_monotonic_stripe_step();
    test_b2_xtrans_anchor_noise2();
    test_b3_noise_band_stripe_continuity();
    test_b4_xtrans_hot_pixel_sigma();
    test_b5_xtrans_texture_witness();
    test_b8_c7_38_frames();
    test_b10_and_s1_contracts();
    std::puts("XTRANS_PIPELINE_ALL_PASS");
    return 0;
}
