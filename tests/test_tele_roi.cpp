// tests/test_tele_roi.cpp -- Unit tests for --tele 1.5x/2x native-pixel geometry & CFA-aware full-frame priors.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../heraw_tele_roi.hpp"

namespace {

int g_fails = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void check_eq(int got, int want, const char* msg) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s (got=%d want=%d)\n", msg, got, want);
        ++g_fails;
    }
}

void test_flagship_native_dims() {
    struct Sensor { const char* name; int w; int h; };
    const Sensor sensors[] = {
        {"Nikon Z8", 8256, 5504},
        {"Sony A7RV", 9504, 6336},
        {"Canon R5", 8192, 5464},
        {"Fuji X-T5", 7728, 5152},
        {"Sony A9M3", 6000, 4000},
        {"OddHalf", 6002, 4002},
        {"Portrait Z8", 5504, 8256},
    };
    for (const auto& s : sensors) {
        for (int tm : {15, 20}) {
            const auto p = heraw_tele::compute_tele_crop_plan(s.w, s.h, tm, 0.5f, 0.5f);
            check_true(p.valid, s.name);
            check_true((p.crop_w & 1) == 0 && (p.crop_h & 1) == 0, "crop even");
            check_true(p.crop_x >= 0 && p.crop_y >= 0 && p.crop_x + p.crop_w <= s.w && p.crop_y + p.crop_h <= s.h, "crop bounds");
            check_eq(p.target_out_w, s.w, "exact native output width");
            check_eq(p.target_out_h, s.h, "exact native output height");
            check_true(p.sr_out_w - p.target_out_w <= 2 && p.sr_out_h - p.target_out_h <= 2, "overshoot <= 2px");
            std::fprintf(stdout, "[TELE %s %.1fx] sensor=%dx%d -> crop=%dx%d@(%d,%d) -> sr=%dx%d trim=(%d,%d) -> out=%dx%d\n",
                s.name, tm == 15 ? 1.5 : 2.0, s.w, s.h, p.crop_w, p.crop_h, p.crop_x, p.crop_y,
                p.sr_out_w, p.sr_out_h, p.trim_x, p.trim_y, p.target_out_w, p.target_out_h);
        }
        // Extreme off-center clamp test
        const auto p_edge = heraw_tele::compute_tele_crop_plan(s.w, s.h, 15, 0.99f, 0.01f);
        check_true(p_edge.valid && p_edge.crop_x + p_edge.crop_w <= s.w && p_edge.crop_y == 0, "edge center clamp");
    }
}

void test_cfa_aware_priors() {
    // BGGR synthetic flat gray field with R=0.20, G=0.40, B=0.30 (kr=0.50, kb=0.75) + noise
    const int H = 512, W = 512;
    uint8_t cfa_bggr[6][6]{};
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            cfa_bggr[r][c] = ((r & 1) == 0) ? ((c & 1) == 0 ? 2u : 1u) : ((c & 1) == 0 ? 1u : 0u);
        }
    }
    std::vector<float> raw(static_cast<size_t>(H) * W, 0.0f);
    const float black_c[4] = {1000.f, 1000.f, 1000.f, 1000.f};
    const float black_6[6][6]{};
    const float white = 11000.0f; // span = 10000
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const uint8_t ch = cfa_bggr[r & 1][c & 1];
            const float val = (ch == 0u) ? 0.20f : (ch == 1u ? 0.40f : 0.30f);
            raw[static_cast<size_t>(r) * W + c] = 1000.0f + val * 10000.0f;
        }
    }
    // wb_r=2.2 => (wb_r*R - G)/G = (2.2*0.20 - 0.40)/0.40 = +0.10
    // wb_b=1.2 => (wb_b*B - G)/G = (1.2*0.30 - 0.40)/0.40 = -0.10
    const auto pr = heraw_tele::extract_full_frame_priors_from_anchor(
        [&](size_t off) { return raw[off]; }, H, W, false, cfa_bggr, black_c, black_6, white, 100.0f, 2.2f, 1.2f);
    check_true(pr.valid && pr.has_stage5, "BGGR priors valid");
    check_true(std::fabs(pr.mean_g - 0.40) < 1e-3, "BGGR mean_g == 0.40");
    check_true(std::fabs(pr.raw_rg_med - 0.50f) < 1e-3f, "BGGR raw R/G == 0.50 (not RGGB swapped!)");
    check_true(std::fabs(pr.raw_bg_med - 0.75f) < 1e-3f, "BGGR raw B/G == 0.75 (not RGGB swapped!)");
    check_true(std::fabs(pr.kr_neutral - 0.10f) < 1e-3f, "BGGR Stage-5 kr_neutral == +0.10");
    check_true(std::fabs(pr.kb_neutral + 0.10f) < 1e-3f, "BGGR Stage-5 kb_neutral == -0.10");
    std::fprintf(stdout, "[PRIORS BGGR] mean_g=%.4f raw=(%.4f,%.4f) stage5_k=(%+.4f,%+.4f) samples=%zu\n",
        pr.mean_g, pr.raw_rg_med, pr.raw_bg_med, pr.kr_neutral, pr.kb_neutral, pr.anchor_rgb_samples.size());
}

} // namespace

int main() {
    test_flagship_native_dims();
    test_cfa_aware_priors();
    if (g_fails == 0) {
        std::fprintf(stdout, "PASS: test_tele_roi (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_tele_roi (%d failures)\n", g_fails);
    return 1;
}
