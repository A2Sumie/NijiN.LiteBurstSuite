// Gate G0 closed-form math, 64B ABI, CFA kappa, EXIF pitch scaling, and live Metal k_v3_odd_huber parity oracle.
#include "../heraw_types.hpp"
#include "../heraw_exif_io.hpp"
#include "../heraw_gpu_backend.hpp"
#ifndef __APPLE__
#include "../heraw_gpu_vulkan.hpp"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void require_true(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

static void require_close(double actual, double expected, double atol, double rtol, const std::string& label) {
    const double diff = std::abs(actual - expected);
    const double tol = atol + rtol * std::abs(expected);
    if (!(diff <= tol)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s mismatch: actual=%.10g expected=%.10g diff=%.10g tol=%.10g",
                      label.c_str(), actual, expected, diff, tol);
        throw std::runtime_error(buf);
    }
}

static void test_geom_and_kappa() {
    using namespace heraw_geom;
    static_assert(sizeof(heraw_stage5b::PC_V3OddHuberV2) == 64, "PC_V3OddHuberV2 must be 64 bytes");
    static_assert(alignof(heraw_stage5b::PC_V3OddHuberV2) == 16, "PC_V3OddHuberV2 must be 16-byte aligned");

    // 1. Sample center convention & 8-tap half-phase Lanczos-4 symmetry/moments
    for (int crop0 : {0, 17, 128}) {
        for (int x1 = 0; x1 < 16; ++x1) {
            const double u1 = SensorGeometryContract::sample_center_1x(crop0, x1, 1);
            const double u2a = SensorGeometryContract::sample_center_1x(crop0, 2 * x1, 2);
            const double u2b = SensorGeometryContract::sample_center_1x(crop0, 2 * x1 + 1, 2);
            require_close(u1, double(crop0) + double(x1) + 0.5, 1e-15, 0.0, "u1 center");
            require_close(0.5 * (u2a + u2b), u1, 1e-15, 0.0, "2x centroid == 1x center");
        }
    }
    const auto taps = half_phase_lanczos8_taps();
    double sum_h = 0.0, mom1 = 0.0;
    for (int k = 0; k < 8; ++k) {
        require_close(taps[size_t(k)], taps[size_t(7 - k)], 1e-15, 0.0, "Lanczos8 half-phase symmetry");
        const double off = double(k - 3) - 0.5;
        sum_h += taps[size_t(k)];
        mom1 += taps[size_t(k)] * off;
    }
    require_close(sum_h, 1.0, 1e-15, 0.0, "Lanczos8 partition of unity");
    require_close(mom1, 0.0, 1e-15, 0.0, "Lanczos8 zero phase shift");

    // 2. EXIF Orientation <-> LibRaw flip bijection
    for (uint16_t ori = 1; ori <= 8; ++ori) {
        const int fl = SensorGeometryContract::exif_orientation_to_flip(ori);
        const uint16_t back = SensorGeometryContract::flip_to_exif_orientation(fl);
        require_true(back == ori, "EXIF orientation bijection failed at " + std::to_string(ori));
    }

    // 3. Bayer HalfCellGreenKappa arithmetic self-checks (Rev.3.3 §1.1A)
    uint8_t bayer6[6][6] = {};
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c)
            bayer6[r][c] = (r & 1) ? ((c & 1) ? 2u : 1u) : ((c & 1) ? 1u : 0u);
    const auto kb = HalfCellGreenKappa::from_cfa6x6(bayer6);
    require_true(kb.total_greens_6x6 == 18, "Bayer 6x6 green count == 18");
    require_close(kb.diff_var_factor(32, 32, 8, 8, 0.0f, 0.0f), 1.0, 1e-7, 0.0, "Bayer u=v=0 diff_var_factor");
    require_close(1.0 / kb.diff_var_factor(32, 32, 8, 8, 0.5f, 0.5f), 1.6, 1e-6, 0.0, "Bayer u=v=0.5 inv factor 1.6");

    // 4. Project X-Trans 6x6 fixture (tests/test_suite_features.cpp:458-459) -> [[2,2,2],[2,4,2],[2,2,2]] = 20 greens
    static const uint8_t xtrans[6][6] = {
        {1, 2, 1, 1, 0, 1},
        {0, 1, 0, 2, 1, 2},
        {1, 2, 1, 1, 0, 1},
        {1, 0, 1, 1, 2, 1},
        {2, 1, 2, 0, 1, 0},
        {1, 0, 1, 1, 2, 1},
    };
    const auto kx = HalfCellGreenKappa::from_cfa6x6(xtrans);
    require_true(kx.total_greens_6x6 == 20, "X-Trans fixture total greens == 20");
    require_true(kx.ng[1][1] == 4 && kx.ng[0][0] == 2 && kx.ng[2][2] == 2, "X-Trans [[2,2,2],[2,4,2],[2,2,2]]");
    require_close(kx.diff_var_factor(32, 32, 1, 1, 0.0f, 0.0f), 0.5, 1e-7, 0.0, "X-Trans 4-green integer shift == 0.5");
    require_close(kx.diff_var_factor(32, 32, 0, 0, 0.0f, 0.0f), 1.0, 1e-7, 0.0, "X-Trans 2-green integer shift == 1.0");
    // Clamped corner coalescing: (-1.5, -1.5) clamps all 4 bilinear taps onto (0, 0), so merged weight == 1.0 -> kappa == 0.5
    require_close(kx.kappa_bilerp_clamped(32, 32, -1.5f, -1.5f), 0.5, 1e-7, 0.0, "Clamped border tap coalescing");
}

static void test_stage5b_identities_and_gpu_parity() {
    using namespace heraw_stage5b;

    // 1. Lowpass 5-tap variance ratio & Gram table base-band check
    const auto& gram_l3 = cached_v3_band_gram_L3();
    // At lv=3 (base lowpass), interior self-inner-product <G_3, G_3> == kLowpassVarRatio5Tap[3] == 0.0036432666
    const float g3_diag = gram_l3[3][0 * 25 + 2 * 5 + 2];
    require_close(g3_diag, kLowpassVarRatio5Tap[3], 1e-8, 1e-6, "L=3 base lowpass variance ratio");

    // 2. Shared-green cross-covariance for (beta_R=1, beta_B=0) == 0.11180340 & frozen-weight eta_post == 0.34375
    float lut_lvl0[kV3CovLutFloats] = {};
    pack_v3_cov_lut_level(0, 3, 2.0f, 1.6f, 1.0f, 1.0f, 0, 0, lut_lvl0);
    require_close(lut_lvl0[4], 0.1118033988749895, 1e-7, 0.0, "cov(G, Gm) for beta=(1,0)");
    const double p_9pt = 0.200 * 0.200 + 4.0 * (0.125 * 0.125) + 4.0 * (0.075 * 0.075);
    const double eta_post_fast = p_9pt + 0.25 * (1.0 - p_9pt);
    require_close(p_9pt, 0.125, 1e-15, 0.0, "9-tap sum(a_i^2) == 0.125");
    require_close(eta_post_fast, 0.34375, 1e-15, 0.0, "eta_post(p=0.125, rho=0.25) == 0.34375");

    // 3. Multi-level CPU FP64 vs CPU FP32 vs Live GPU k_v3_odd_huber 5-intermediate diagnostic parity
    const int H0 = 32, W0 = 32, Hh = 16, Wh = 16;
    float cov_lut_436[heraw_gpu::v3_host::kStage5bCovTableFloats] = {};
    for (int lv = 0; lv <= 3; ++lv) {
        pack_v3_cov_lut_level(lv, 3, 2.05f, 1.55f, 1.0f, 1.0f, 0, 0, cov_lut_436 + lv * 108);
    }

    std::mt19937 rng(20261124u);
    std::normal_distribution<float> ndist(0.0f, 0.012f);
    std::vector<float> guide_half(size_t(Hh * Wh * 4), 0.0f);
    for (int hr = 0; hr < Hh; ++hr) {
        for (int hc = 0; hc < Wh; ++hc) {
            const size_t hi = size_t(hr) * Wh + hc;
            const float gm = 0.18f + 0.25f * (float(hc) / float(Wh));
            const float br = (hc < Wh / 2) ? 1.0f : round_f16_to_f32(0.35f);
            const float bb = (hr < Hh / 2) ? round_f16_to_f32(0.75f) : 0.0f;
            // Include an explicit zero-variance patch at (hr < 3 && hc < 3) to exercise rank(C00)==0 passthrough!
            const float vloc = (hr < 3 && hc < 3) ? 0.0f : (1.8e-4f * (1.0f + 0.5f * gm));
            guide_half[4 * hi + 0] = gm;
            guide_half[4 * hi + 1] = br;
            guide_half[4 * hi + 2] = bb;
            guide_half[4 * hi + 3] = vloc;
        }
    }

    const auto gpu_info = heraw_gpu::probe_gpu_device();
    std::string gpu_label = "none", gpu_kernel = "none";
    double worst_rel_gpu = 0.0, worst_rel_f32 = 0.0;

    for (int lv = 0; lv <= 3; ++lv) {
        const int H = H0 >> lv, W = W0 >> lv;
        const size_t npx = size_t(H) * W;
        std::vector<float> in_drb(npx * 2), in_g(npx);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = size_t(y) * W + x;
                const float step_c = (x >= W / 2) ? 0.045f : -0.020f;
                in_drb[2 * i + 0] = step_c + ndist(rng);
                in_drb[2 * i + 1] = -0.6f * step_c + ndist(rng);
                in_g[i] = ((x >= W / 2) ? 0.42f : 0.14f) + 0.3f * ndist(rng);
            }
        }
        PC_V3OddHuberV2 pc{};
        pc.H = H; pc.W = W; pc.Hh = Hh; pc.Wh = Wh;
        pc.lv = lv;
        pc.apply_zero_shrink = (lv < 3) ? 1 : 0;
        pc.parity_mode = 1;
        pc.flags = 1;
        pc.rank_rel = 1.0e-6f;
        pc.hub1 = 1.96f;
        pc.hub2 = 2.448f;
        pc.shrink_tau_z = 1.25f;
        pc.lum_barrier_inv2s2 = 1.0f / (2.0f * 0.035f * 0.035f);

        std::vector<double> ref_out(npx * 2);
        std::vector<V3OddHuberDiag<double>> ref_diag(npx);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = size_t(y) * W + x;
                eval_v3_odd_huber_v2_pixel<double>(
                    y, x, in_drb.data(), in_g.data(), guide_half.data(), cov_lut_436, pc,
                    ref_out[2 * i + 0], ref_out[2 * i + 1], &ref_diag[i]
                );
                float f_dr = 0.0f, f_db = 0.0f;
                V3OddHuberDiag<float> f_diag{};
                eval_v3_odd_huber_v2_pixel<float>(
                    y, x, in_drb.data(), in_g.data(), guide_half.data(), cov_lut_436, pc,
                    f_dr, f_db, &f_diag
                );
                require_close(f_dr, ref_out[2 * i + 0], 2e-6, 1e-5, "CPU f32 vs f64 out_dr");
                require_close(f_db, ref_out[2 * i + 1], 2e-6, 1e-5, "CPU f32 vs f64 out_db");
                require_close(f_diag.q_var, ref_diag[i].q_var, 2e-5, 1e-5, "CPU f32 vs f64 q_var");
                require_close(f_diag.q_amp, ref_diag[i].q_amp, 2e-5, 1e-5, "CPU f32 vs f64 q_amp");
                require_true(f_diag.base_bypass == ref_diag[i].base_bypass, "CPU f32 vs f64 base_bypass");
                const double rel_f = std::abs(double(f_dr) - ref_out[2 * i + 0]) / std::max(1.0, std::abs(ref_out[2 * i + 0]));
                if (rel_f > worst_rel_f32) worst_rel_f32 = rel_f;
            }
        }
        // Verify rank==0 exact passthrough at (0, 0) on lv=0 (where guide_half vloc == 0):
        if (lv == 0) {
            require_true(ref_diag[0].base_bypass == 1, "Zero-noise rank==0 base_bypass at (0,0)");
            require_close(ref_out[0], in_drb[0], 1e-15, 0.0, "Zero-noise rank==0 passthrough dR");
            require_close(ref_out[1], in_drb[1], 1e-15, 0.0, "Zero-noise rank==0 passthrough dB");
        }
        if (lv == 3) {
            for (size_t i = 0; i < npx; ++i) {
                require_true(ref_diag[i].base_bypass == 1, "lv=3 base-band apply_zero_shrink=0 bypass");
            }
        }

        if (gpu_info.available) {
            std::vector<float> gpu_out(npx * 2, 0.0f), gpu_diag(npx * 8, 0.0f);
            heraw_gpu::V3OddHuberDiagGpuJob gj{};
            gj.pc = pc;
            gj.in_dRB_interleaved = in_drb.data();
            gj.in_G = in_g.data();
            gj.guide_half_f4 = guide_half.data();
            gj.cov_lut = cov_lut_436;
            gj.cov_lut_floats = heraw_gpu::v3_host::kStage5bCovTableFloats;
            gj.out_dRB_interleaved = gpu_out.data();
            gj.out_diag_f8 = gpu_diag.data();
            require_true(heraw_gpu::run_v3_odd_huber_v2_diag_gpu(gj), "GPU diag dispatch failed: " + gj.out_err);
            gpu_label = gj.out_device_label;
            gpu_kernel = gj.out_kernel_name;
            for (size_t i = 0; i < npx; ++i) {
                require_close(gpu_out[2 * i + 0], ref_out[2 * i + 0], 2e-6, 1e-5, "GPU vs FP64 out_dr");
                require_close(gpu_out[2 * i + 1], ref_out[2 * i + 1], 2e-6, 1e-5, "GPU vs FP64 out_db");
                require_close(gpu_diag[8 * i + 0], ref_diag[i].q_var,    2e-5, 1e-5, "GPU vs FP64 q_var");
                require_close(gpu_diag[8 * i + 1], ref_diag[i].d_diff_r, 2e-6, 1e-5, "GPU vs FP64 d_diff_r");
                require_close(gpu_diag[8 * i + 2], ref_diag[i].d_diff_b, 2e-6, 1e-5, "GPU vs FP64 d_diff_b");
                require_close(gpu_diag[8 * i + 3], ref_diag[i].q_amp,    2e-5, 1e-5, "GPU vs FP64 q_amp");
                require_close(gpu_diag[8 * i + 4], ref_diag[i].spost_rr, 2e-6, 1e-5, "GPU vs FP64 spost_rr");
                require_close(gpu_diag[8 * i + 5], ref_diag[i].spost_rb, 2e-6, 1e-5, "GPU vs FP64 spost_rb");
                require_close(gpu_diag[8 * i + 6], ref_diag[i].spost_bb, 2e-6, 1e-5, "GPU vs FP64 spost_bb");
                require_true(int(std::lround(gpu_diag[8 * i + 7])) == ref_diag[i].base_bypass, "GPU vs FP64 base_bypass");
                const double rel_g = std::abs(double(gpu_out[2 * i + 0]) - ref_out[2 * i + 0]) / std::max(1.0, std::abs(ref_out[2 * i + 0]));
                if (rel_g > worst_rel_gpu) worst_rel_gpu = rel_g;
            }
        }
    }
    std::printf("G0_STAGE5B_PARITY device=\"%s\" kernel=\"%s\" max_err_f32=%.3e max_err_gpu=%.3e=PASS\n",
                gpu_label.c_str(), gpu_kernel.c_str(), worst_rel_f32, worst_rel_gpu);
}

static void test_two_color_impulse_jacobian_and_exif() {
    // 1. Stage 5B -> Stage 6 linear RGB 2-color impulse Jacobian exact wb cancellation (Rev.3.3 §1.2A):
    const double M[3][3] = {
        { 1.685, -0.582, -0.103},
        {-0.195,  1.420, -0.225},
        { 0.042, -0.462,  1.420},
    };
    const double wb_r = 2.17, wb_b = 1.63, exp_gain = 1.35;
    const double g_den = 0.28, g_mean = 0.21, br = 0.42, bb = 0.77;
    auto eval_lin_rgb = [&](double dr, double db, double out_rgb[3]) {
        const double r_cam = (br * g_den + (1.0 - br) * g_mean + dr) / wb_r;
        const double g_cam = g_den;
        const double b_cam = (bb * g_den + (1.0 - bb) * g_mean + db) / wb_b;
        const double r_wb = wb_r * r_cam, g_wb = g_cam, b_wb = wb_b * b_cam;
        for (int c = 0; c < 3; ++c) {
            out_rgb[c] = exp_gain * (M[c][0] * r_wb + M[c][1] * g_wb + M[c][2] * b_wb);
        }
    };
    const double eps = 1e-3;
    double base[3], pr[3], mr[3], pb[3], mb[3];
    eval_lin_rgb(0.03, -0.02, base);
    eval_lin_rgb(0.03 + eps, -0.02, pr);
    eval_lin_rgb(0.03 - eps, -0.02, mr);
    eval_lin_rgb(0.03, -0.02 + eps, pb);
    eval_lin_rgb(0.03, -0.02 - eps, mb);
    double max_jac_err = 0.0;
    for (int c = 0; c < 3; ++c) {
        const double jr_fd = (pr[c] - mr[c]) / (2.0 * eps);
        const double jb_fd = (pb[c] - mb[c]) / (2.0 * eps);
        max_jac_err = std::max(max_jac_err, std::abs(jr_fd - exp_gain * M[c][0]));
        max_jac_err = std::max(max_jac_err, std::abs(jb_fd - exp_gain * M[c][2]));
    }
    require_true(max_jac_err < 1e-12, "Stage 5B->6 2-color Jacobian error >= 1e-12");

    // 2. Overflow-safe EXIF FocalPlaneResolution scaling (Rev.3.3 §4 G0-3):
    heraw_io::ExifBundle meta{};
    meta.exif_keep.push_back(heraw_io::make_rational_tag(41486, 3500000000u, 10000000u));
    meta.exif_keep.push_back(heraw_io::make_rational_tag(41487, 229885058u, 1000000u));
    const auto m1 = heraw_io::scaled_exif_for_pitch(meta, 1u, 1u);
    const auto m2 = heraw_io::scaled_exif_for_pitch(meta, 2u, 1u);
    auto read_rat = [](const heraw_io::RawTagItem& it) {
        const uint32_t n = heraw_io::rd_u32(it.data.data(), false);
        const uint32_t d = heraw_io::rd_u32(it.data.data() + 4, false);
        return double(n) / double(d);
    };
    const double r1x = read_rat(m1.exif_keep[0]);
    const double r2x = read_rat(m2.exif_keep[0]);
    const double r2y = read_rat(m2.exif_keep[1]);
    require_close(r1x, 350.0, 1e-9, 0.0, "EXIF 1x pitch preserved");
    require_close(r2x, 700.0, 1e-6, 1e-6, "EXIF 2x overflow-safe pitch doubled");
    require_close(r2y, 2.0 * 229.885058, 1e-6, 1e-6, "EXIF 2x Y pitch doubled");
    std::printf("G0_JACOBIAN_AND_EXIF jac_err=%.3e r1x=%.6f r2x=%.6f=PASS\n", max_jac_err, r1x, r2x);
}

int main() {
    try {
        test_geom_and_kappa();
        test_stage5b_identities_and_gpu_parity();
        test_two_color_impulse_jacobian_and_exif();
        std::puts("PREVIEW3_G0_UNIT_ORACLES_PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PREVIEW3_G0_UNIT_ORACLES_FAIL: %s\n", e.what());
        return 1;
    }
}
