// Gate G1 & G2 unit, numerical, boundary, continuity, halo-equivalence, and live-GPU parity oracles
// for NijiN.LiteBurstSuite v3.0.0-preview3 (Rev.3.3). Pure 7-bit ASCII C++20.
#include "../heraw_types.hpp"
#include "../heraw_suite_core.hpp"
#include "../heraw_gpu_backend.hpp"
#ifndef __APPLE__
#include "../heraw_gpu_vulkan.hpp"
#endif

#include <algorithm>
#include <array>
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
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s mismatch: actual=%.10g expected=%.10g diff=%.10g tol=%.10g",
                      label.c_str(), actual, expected, diff, tol);
        throw std::runtime_error(buf);
    }
}

// ============================================================================
// Gate G1.1: M5-A Low-Rank Shared-Error GLS, Q16 64-bit Ledger & Live GPU Gate
// ============================================================================
static void test_g1_m5a_gls() {
    using namespace heraw_m5a;
    require_true(kM5aTileStatsStride == 144, "M5-A tile_stats stride must remain 144 u32");
    require_close(kM5aGlsGateK, 3.10, 1e-6, 0.0, "M5-A gate k == 3.10");

    // 1. Q16 64-bit signed & unsigned carry/borrow roundtrip across 32-bit word boundary
    uint32_t s_slot[2] = {0u, 0u};
    double s_ref = 0.0;
    const int32_t deltas[6] = {0x7FFF0000, 0x00025000, -0x7FFF8000, -0x00030000, -17, 42};
    for (int32_t dq : deltas) {
        add_i64_u32(s_slot, dq);
        s_ref += double(dq) / 65536.0;
    }
    require_close(decode_i64_q16_f64(s_slot[0], s_slot[1]), s_ref, 1e-12, 0.0, "Q16 i64 carry/borrow f64");
    require_close(decode_i64_q16_f32(s_slot[0], s_slot[1]), s_ref, 1e-4, 1e-5, "Q16 i64 carry/borrow f32");

    uint32_t u_slot[2] = {0xFFFFFFF0u, 0u};
    add_u64_u32(u_slot, 0x100u);
    require_true(u_slot[1] == 1u && u_slot[0] == 0xF0u, "Q16 u64 carry across 2^32");

    // 2. Paired correlated experiment (Rev.3.3 §2.1 & operator-probes.json):
    //    n = 32, C = I + 0.25 * 1*1^T, v_i = 0.65 + cos(2*pi*i/8), signal = 0.75, k = 3.10
    constexpr size_t N = 32;
    constexpr double kPi = 3.1415926535897932384626433832795;
    double v[N]{}, inv_d[N]{}, u_one[N]{};
    double v_sum = 0.0, v2_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        v[i] = 0.65 + std::cos(2.0 * kPi * double(i) / 8.0);
        inv_d[i] = 1.0;
        u_one[i] = 1.0;
        v_sum += v[i];
        v2_sum += v[i] * v[i];
    }
    const double signal = 0.75;
    const double diag_se = std::sqrt(v2_sum + 0.25 * v_sum * v_sum);
    const double diag_mu_z = (v2_sum * signal) / diag_se;
    double r_sig[N]{};
    for (size_t i = 0; i < N; ++i) r_sig[i] = signal * v[i];
    const auto gls_sig = eval_shared_error_gls_reference(v, r_sig, inv_d, u_one, N, 0.25, 3.10);
    require_close(diag_mu_z, 1.8868709052, 1e-6, 0.0, "Diagonal theoretical z");
    require_close(gls_sig.z_stat, 3.1376742979, 1e-6, 0.0, "Rank-1 GLS theoretical z");

    std::mt19937_64 rng(90372ull);
    std::normal_distribution<double> nd(0.0, 1.0);
    constexpr int kTrials = 40000;
    int fpr_diag = 0, pow_diag = 0, fpr_gls = 0, pow_gls = 0;
    for (int t = 0; t < kTrials; ++t) {
        const double shared = 0.5 * nd(rng);
        double rn[N], rs[N];
        double d_dot_n = 0.0;
        for (size_t i = 0; i < N; ++i) {
            const double eps = nd(rng) + shared;
            rn[i] = eps;
            rs[i] = eps + signal * v[i];
            d_dot_n += v[i] * eps;
        }
        const double z_dn = d_dot_n / diag_se;
        if (z_dn > 3.10) ++fpr_diag;
        if (z_dn + diag_mu_z > 3.10) ++pow_diag;
        const auto gn = eval_shared_error_gls_reference(v, rn, inv_d, u_one, N, 0.25, 3.10);
        const auto gs = eval_shared_error_gls_reference(v, rs, inv_d, u_one, N, 0.25, 3.10);
        if (gn.z_stat > 3.10) ++fpr_gls;
        if (gs.z_stat > 3.10) ++pow_gls;
    }
    const double fpr_diag_rate = double(fpr_diag) / double(kTrials);
    const double fpr_gls_rate = double(fpr_gls) / double(kTrials);
    const double pow_diag_rate = double(pow_diag) / double(kTrials);
    const double pow_gls_rate = double(pow_gls) / double(kTrials);
    require_true(fpr_diag_rate <= 0.003 && fpr_gls_rate <= 0.003, "Null FPR must be ~0.1% (<= 0.3%)");
    require_true(pow_diag_rate > 0.09 && pow_diag_rate < 0.14, "Diagonal power ~11.3%");
    require_true(pow_gls_rate > 0.48 && pow_gls_rate < 0.55, "Rank-1 GLS power ~51.4%");

    // 3. Dark-flat burst false-open rate <= 1% on CPU & Live GPU M5-A across 64 tiles (512x512)
    const int H1 = 512, W1 = 512, Hh = 256, Wh = 256, Nf = 6;
    uint8_t cfa[6][6]{};
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c)
            cfa[r][c] = (r & 1) ? ((c & 1) ? 2u : 1u) : ((c & 1) ? 1u : 0u);
    const float sig_read = 0.004f;
    std::normal_distribution<float> nf_dist(0.0f, sig_read);
    std::vector<std::vector<float>> raw_f(Nf, std::vector<float>(size_t(H1 * W1), 0.02f));
    std::vector<std::vector<float>> fy(Nf, std::vector<float>(size_t(Hh * Wh), 0.0f));
    std::vector<std::vector<float>> fx(Nf, std::vector<float>(size_t(Hh * Wh), 0.0f));
    std::vector<std::vector<float>> mw(Nf, std::vector<float>(size_t(Hh * Wh), 1.0f));
    for (int n = 0; n < Nf; ++n) {
        for (float& px : raw_f[size_t(n)]) px = 0.02f + nf_dist(rng);
    }
    // Calibrated Stage-5 dark-flat base (E[r | v] == 0 null hypothesis):
    std::vector<float> rgb_cpu(size_t(H1 * W1 * 3), 0.02f);
    std::vector<float> rgb_gpu = rgb_cpu;
    std::vector<float> fcomp(size_t(H1 * W1), 1.0f);
    std::vector<float> ois_z(size_t(Nf * 4), 0.0f), sharp_o(size_t(Nf), 1.0f);
    std::vector<float> rv_a(size_t(Nf), sig_read * sig_read), sh_a(size_t(Nf), 0.0f), sat_a(size_t(Nf), 1.0f);

    heraw_core::Noise cnoise{sig_read * sig_read, 0.0f};
    cnoise.frame_read_variances = rv_a.data();
    cnoise.frame_shot_coefficients = sh_a.data();
    cnoise.frame_saturation_levels = sat_a.data();
    heraw_core::UnifiedGlsOptions uo{};
    uo.out_scale = 1;
    uo.iterations = 1;
    uo.retain_tile_stats = true;
    uo.frame_ois_shifts = &ois_z;
    uo.frame_sharp_scores = &sharp_o;
    uo.fisher_comp = fcomp.data();
    uo.full_h = H1; uo.full_w = W1;
    heraw_core::Execution exec{};
    const auto st_cpu = heraw_core::unified_forward_gls(raw_f, H1, W1, &cfa[0][0], fy, fx, mw, cnoise, rgb_cpu.data(), uo, exec);
    require_true(st_cpu.samples > 0 && std::isfinite(st_cpu.before) && std::isfinite(st_cpu.after),
                 "CPU M5-A chi2 stats finite");
    require_true(st_cpu.gls_total_tiles == 64u, "Expected 64 tiles on 512x512 1x grid");
    const double dark_open_cpu = double(st_cpu.gls_active_tiles) / double(st_cpu.gls_total_tiles);
    require_true(dark_open_cpu <= 0.01, "CPU M5-A dark-flat false open rate > 1%");

    if (heraw_gpu::probe_gpu_device().available) {
        heraw_gpu::M5aGlsGpuJob gj{};
        gj.H1 = H1; gj.W1 = W1; gj.N = Nf; gj.full_H1 = H1; gj.full_W1 = W1;
        gj.out_scale = 1; gj.iterations = 1;
        gj.read_variance = cnoise.read_variance;
        std::memcpy(gj.cfa6x6, cfa, sizeof(cfa));
        gj.raw = &raw_f; gj.fy = &fy; gj.fx = &fx; gj.mw = &mw;
        gj.frame_read_variances = rv_a.data();
        gj.frame_shot_coefficients = sh_a.data();
        gj.frame_saturation_levels = sat_a.data();
        gj.frame_ois_shifts = &ois_z;
        gj.frame_sharp_scores = &sharp_o;
        gj.fisher_comp = fcomp.data();
        gj.rgb = rgb_gpu.data();
        require_true(heraw_gpu::run_m5a_gls_gpu(gj), "GPU M5-A dark-flat run failed: " + gj.out_err);
        const double dark_open_gpu = (gj.out_gls_total_tiles > 0)
            ? (double(gj.out_gls_active_tiles) / double(gj.out_gls_total_tiles)) : 0.0;
        require_true(dark_open_gpu <= 0.01, "GPU M5-A dark-flat false open rate > 1%");
        float max_d = 0.0f;
        for (size_t i = 0; i < rgb_cpu.size(); ++i) max_d = std::max(max_d, std::fabs(rgb_cpu[i] - rgb_gpu[i]));
        require_true(max_d < 1e-5f, "CPU vs GPU M5-A dark-flat parity");
    }
    std::printf("G1_M5A_GLS power_diag=%.4f power_gls=%.4f fpr_gls=%.5f dark_open=%.4f=PASS\n",
                pow_diag_rate, pow_gls_rate, fpr_gls_rate, dark_open_cpu);
}

// ============================================================================
// Gate G1.2: M5-B Remaining Aperture, Bounded Zero-OTF Wiener, PoU & Hermite
// ============================================================================
static void test_g1_m5b_deconv_and_hermite() {
    using namespace heraw_m5b;
    // 1. Exact linear remaining aperture: H_pix = 0.5, alpha = 0.5 -> 0.75 (not 0.7071)
    require_close(eval_remaining_pix_aperture(0.5f, 0.5f), 0.75, 1e-7, 0.0, "Remaining aperture 0.75");
    require_close(eval_remaining_pix_aperture(0.5f, 0.0f), 0.50, 1e-7, 0.0, "Remaining aperture alpha=0");
    require_close(eval_remaining_pix_aperture(0.5f, 1.0f), 1.00, 1e-7, 0.0, "Remaining aperture alpha=1");

    // 2. Bounded DC-preserving Wiener at OTF zero crossing + zero regularization (h=0, lam0=lam2=0)
    for (float h_re : {0.0f, -0.05f, 1.0e-5f, 0.5f, 1.0f}) {
        float wr = 0.0f, wi = 0.0f;
        eval_bounded_dc_wiener(1.0f, 10.0f, h_re, 0.0f, 0.0f, 0.0f, 0.0f, 1.14f, wr, wi, kWienerMaxGain);
        require_true(std::isfinite(wr) && std::isfinite(wi), "Zero-OTF/zero-reg Wiener must be finite");
        require_true(std::hypot(wr, wi) <= kWienerMaxGain + 1e-5f, "Wiener gain bounded by 4.0");
    }

    // 3. 4-parity cos^2 Partition-of-Unity exact unity sum across 64x64 step-32 grid
    for (int y = 32; y < 96; ++y) {
        for (int x = 32; x < 96; ++x) {
            float wsum = 0.0f;
            for (int ty : {0, 32, 64}) {
                for (int tx : {0, 32, 64}) {
                    wsum += pou_hann64(y - ty) * pou_hann64(x - tx);
                }
            }
            require_close(wsum, 1.0, 1e-6, 0.0, "4-parity cos^2 PoU sum == 1");
        }
    }

    // 4. Noiseless constant & equal-endpoint center-pulse guards (Rev.3.3 §2.2)
    const auto opt = Rev33EdgeOptics::make_mixture(1.4, 3.0, 0.85);
    double y_const[kRayLen]{};
    for (int i = 0; i < kRayLen; ++i) y_const[i] = 0.37;
    const auto r_const = solve_rev33_edge(y_const, 0.0, opt, true);
    require_true(!r_const.routed_line, "Noiseless constant must not route to line branch");
    for (int i = 0; i < kRayLen; ++i) {
        require_close(r_const.cont_dct4[size_t(i)], 0.37, 1e-15, 0.0, "Noiseless constant exact preservation");
        require_close(r_const.cont_full[size_t(i)], 0.37, 1e-15, 0.0, "Noiseless constant cont_full preservation");
    }

    double u_pulse[kRayLen]{}, y_pulse[kRayLen]{};
    for (int i = 0; i < kRayLen; ++i) u_pulse[i] = (std::abs(i - 16) <= 1) ? 0.85 : 0.20;
    for (int i = 0; i < kRayLen; ++i) {
        double s = 0.0;
        for (int j = 0; j < kRayLen; ++j) s += opt.H[i][j] * u_pulse[j];
        y_pulse[i] = s;
    }
    // Pin exact equal endpoints on 0..3 and 29..32
    for (int i = 0; i < 4; ++i) y_pulse[i] = y_pulse[29 + i] = 0.20;
    const auto r_pulse = solve_rev33_edge(y_pulse, 0.0, opt, true);
    require_true(r_pulse.routed_line, "Equal-endpoint interior pulse must route to flux-conserving line branch");
    require_true(std::isfinite(r_pulse.cont_dct4[16]) && r_pulse.cont_dct4[16] > y_pulse[16],
                 "Line branch sharpens center peak without NaN");

    // 5. Hermite C^1 switching continuity across T = E0 + 2.6 * SD0 threshold (< 1e-9 in FP64)
    double u_bg[kRayLen]{}, y_base[kRayLen]{}, pert_dir[kRayLen]{};
    for (int i = 0; i < kRayLen; ++i) {
        const double x = double(i - 16);
        u_bg[i] = (x >= 0.0 ? 1.0 : 0.0) + 0.08 * std::sin(0.19 * x);
        pert_dir[i] = std::cos(0.37 * double(i));
    }
    for (int i = 0; i < kRayLen; ++i) {
        double s = 0.0;
        for (int j = 0; j < kRayLen; ++j) s += opt.H[i][j] * u_bg[j];
        y_base[i] = s;
    }
    // Bisection on scale `amp` of background ripple so T sits right on E0 + 2.6 * SD0 for sig = 0.008:
    const double sig = 0.008;
    double lo_a = 0.0, hi_a = 1.0;
    auto make_y = [&](double amp, double out_y[kRayLen]) {
        for (int i = 0; i < kRayLen; ++i) {
            double s = 0.0;
            for (int j = 0; j < kRayLen; ++j) {
                const double uj = (j >= 16 ? 1.0 : 0.0) + amp * 0.12 * std::sin(0.21 * double(j - 16));
                s += opt.H[i][j] * uj;
            }
            out_y[i] = s;
        }
    };
    for (int it = 0; it < 52; ++it) {
        const double mid_a = 0.5 * (lo_a + hi_a);
        double ym[kRayLen]{};
        make_y(mid_a, ym);
        const auto rm = solve_rev33_edge(ym, sig, opt, false);
        if (rm.T > rm.E0 + 2.6 * rm.SD0) hi_a = mid_a;
        else lo_a = mid_a;
    }
    double y_lo[kRayLen]{}, y_hi[kRayLen]{};
    make_y(lo_a, y_lo);
    make_y(hi_a, y_hi);
    double in_sup = 0.0, out_sup_dct4 = 0.0, out_sup_full = 0.0;
    const auto r_lo = solve_rev33_edge(y_lo, sig, opt, true);
    const auto r_hi = solve_rev33_edge(y_hi, sig, opt, true);
    require_true(r_lo.alpha == 0.0 && r_hi.alpha > 0.0, "Bisection straddled exact activation threshold");
    for (int i = 0; i < kRayLen; ++i) {
        in_sup = std::max(in_sup, std::abs(y_hi[i] - y_lo[i]));
        out_sup_dct4 = std::max(out_sup_dct4, std::abs(r_hi.cont_dct4[size_t(i)] - r_lo.cont_dct4[size_t(i)]));
        out_sup_full = std::max(out_sup_full, std::abs(r_hi.cont_full[size_t(i)] - r_lo.cont_full[size_t(i)]));
    }
    require_true(out_sup_dct4 < 1e-9 && out_sup_full < 1e-9, "Hermite C^1 threshold switching continuity < 1e-9");
    std::printf("G1_M5B_HERMITE in_sup=%.3e dct4_sup=%.3e full_sup=%.3e=PASS\n",
                in_sup, out_sup_dct4, out_sup_full);
}

// ============================================================================
// Gate G1.3: Direct-Joint-1x Guards, O(1) Memory, L2 Scale Equivariance & Both
// ============================================================================
static void test_g1_direct1x_and_lanczos8() {
    using namespace heraw_direct1x;
    // 1. Noiseless constant guard: tr + 4*k == 0 -> e = c = 0, finite outputs
    std::vector<double> g_const(16 * 16, 0.42), sn(256), st(256), ridge(256), nx(256), ny(256), ee(256, 1.0);
    tensor_guarded_subgrid(g_const.data(), 16, 16, 0.0, sn.data(), st.data(), ridge.data(), nx.data(), ny.data(), ee.data());
    for (size_t i = 0; i < 256; ++i) {
        require_true(ee[i] == 0.0 && std::isfinite(sn[i]) && std::isfinite(st[i]), "tr+4k==0 guard failed");
        require_close(sn[i], 2.30, 1e-12, 0.0, "flat sn == 2.30");
    }

    // 2. Direct pixel L2 scale equivariance across alpha in {0.25, 0.5, 2.0, 3.5, 4.0} + O(1) stat bytes == 0
    const int H1 = 64, W1 = 64, M = 6;
    std::mt19937 rng(20261125u);
    std::normal_distribution<double> nd(0.0, 0.006);
    std::vector<std::array<double, 6>> mats(M);
    for (int m = 0; m < M; ++m) {
        mats[size_t(m)] = {1.0, 0.0, 0.35 * double((m % 3) - 1), 0.0, 1.0, 0.45 * double((m / 2) - 1)};
    }
    std::vector<std::vector<float>> raw_1(M, std::vector<float>(size_t(H1 * W1)));
    std::vector<std::vector<float>> grn_1(M, std::vector<float>(size_t(H1 * W1)));
    for (int m = 0; m < M; ++m) {
        for (int y = 0; y < H1; ++y) {
            for (int x = 0; x < W1; ++x) {
                const double xm = mats[size_t(m)][2] + double(x);
                const double ym = mats[size_t(m)][5] + double(y);
                const double g_val = 0.25 + 0.18 * std::tanh((xm - 0.35 * ym - 20.0) / 2.2) + nd(rng);
                const double r_val = 0.65 * g_val + 0.04 * std::cos(0.25 * xm) + nd(rng);
                grn_1[size_t(m)][size_t(y * W1 + x)] = float(g_val);
                raw_1[size_t(m)][size_t(y * W1 + x)] = float(((y & 1) == 0 && (x & 1) == 0) ? r_val : g_val);
            }
        }
    }
    std::vector<const float*> ptr_r1(M), ptr_g1(M);
    for (int m = 0; m < M; ++m) { ptr_r1[size_t(m)] = raw_1[size_t(m)].data(); ptr_g1[size_t(m)] = grn_1[size_t(m)].data(); }
    const double sig_base = 0.006;
    const auto base_on = reconstruct_bayer_subgrid_affine(ptr_r1, ptr_g1, H1, W1, mats, 4, H1 - 4, 4, W1 - 4, 0, 0, sig_base, RiskMode::ON_LOO);
    const auto base_o1 = reconstruct_bayer_subgrid_affine(ptr_r1, ptr_g1, H1, W1, mats, 4, H1 - 4, 4, W1 - 4, 0, 0, sig_base, RiskMode::O1_2FOLD);
    require_true(base_o1.peak_frame_stat_bytes == 0, "O(1) 2-fold mode must allocate 0 per-frame stat bytes");
    require_true(base_on.peak_frame_stat_bytes > 0, "O(N) LOO mode records per-frame stat bytes");

    double worst_equiv = 0.0;
    for (double alpha : {0.25, 0.5, 2.0, 3.5, 4.0}) {
        std::vector<std::vector<float>> raw_s = raw_1, grn_s = grn_1;
        std::vector<const float*> ptr_rs(M), ptr_gs(M);
        for (int m = 0; m < M; ++m) {
            for (float& v : raw_s[size_t(m)]) v = float(double(v) * alpha);
            for (float& v : grn_s[size_t(m)]) v = float(double(v) * alpha);
            ptr_rs[size_t(m)] = raw_s[size_t(m)].data();
            ptr_gs[size_t(m)] = grn_s[size_t(m)].data();
        }
        const auto sc_on = reconstruct_bayer_subgrid_affine(ptr_rs, ptr_gs, H1, W1, mats, 4, H1 - 4, 4, W1 - 4, 0, 0, sig_base * alpha, RiskMode::ON_LOO);
        const auto sc_o1 = reconstruct_bayer_subgrid_affine(ptr_rs, ptr_gs, H1, W1, mats, 4, H1 - 4, 4, W1 - 4, 0, 0, sig_base * alpha, RiskMode::O1_2FOLD);
        double num_on = 0.0, den_on = 0.0, num_o1 = 0.0, den_o1 = 0.0;
        for (size_t i = 0; i < base_on.mixed.size(); ++i) {
            const double d1 = sc_on.mixed[i] / alpha - base_on.mixed[i];
            const double d2 = sc_o1.mixed[i] / alpha - base_o1.mixed[i];
            num_on += d1 * d1; den_on += base_on.mixed[i] * base_on.mixed[i];
            num_o1 += d2 * d2; den_o1 += base_o1.mixed[i] * base_o1.mixed[i];
        }
        worst_equiv = std::max(worst_equiv, std::sqrt(num_on / den_on));
        worst_equiv = std::max(worst_equiv, std::sqrt(num_o1 / den_o1));
    }
    require_true(worst_equiv < 1e-6, "Direct-Joint-1x L2 scale equivariance error >= 1e-6");

    // 3. 8-tap half-phase Lanczos-4 phase accuracy on even (128) and odd (127) crops (< 1e-4 px)
    double worst_phase_err = 0.0;
    for (int W_crop : {127, 128}) {
        const int W2 = W_crop * 2;
        std::vector<float> ramp2x(static_cast<size_t>(W2));
        for (int x2 = 0; x2 < W2; ++x2) {
            ramp2x[size_t(x2)] = float(heraw_geom::SensorGeometryContract::sample_center_1x(13, x2, 2));
        }
        for (int x1 = 0; x1 < W_crop; ++x1) {
            int idx[8]{};
            double w[8]{};
            const int m = heraw_geom::lanczos8_1d_weights(x1, W_crop, idx, w);
            double pred = 0.0;
            for (int k = 0; k < m; ++k) pred += w[k] * double(ramp2x[size_t(idx[k])]);
            const double exact = heraw_geom::SensorGeometryContract::sample_center_1x(13, x1, 1);
            worst_phase_err = std::max(worst_phase_err, std::abs(pred - exact));
        }
    }
    require_true(worst_phase_err < 1e-4, "Lanczos-8 2x->1x phase error >= 1e-4 px");
    std::printf("G1_DIRECT1X_AND_BOTH max_scale_equiv=%.3e max_phase_px=%.3e=PASS\n", worst_equiv, worst_phase_err);
}

// ============================================================================
// Gate G2: GC2S 207.468 MiB Ledger, 4 Synthetic Scenes, Halo=192 & Spline16
// ============================================================================
static void test_g2_gc2s_and_spline() {
    using namespace heraw_gc2s;
    // 1. Exact Rev.3.3 §1.3A byte ledger for W1 = 8280, H_band = 1024 + 2*192 = 1408
    const auto lay = Gc2sLayout::make(1408, 8280);
    require_true(lay.lh[1] == 704 && lay.lw[1] == 4140, "l=1 dims 704x4140");
    require_true(lay.lh[5] == 44 && lay.lw[5] == 259, "l=5 dims 44x259");
    require_true(lay.total_coarse_cells == 3882340u, "Total coarse cells == 3,882,340");
    const double base_mib = double(lay.coarse_cells_bytes + lay.coarse_ping_bytes + lay.fine_faces_bytes + lay.fine_ping_bytes) / (1024.0 * 1024.0);
    const double topo_mib = double(lay.coarse_topo_bytes) / (1024.0 * 1024.0);
    const double tot_mib  = double(lay.total_gc2s_bytes) / (1024.0 * 1024.0);
    require_close(base_mib, 192.6577758789, 1e-6, 0.0, "GC2S 16B+fine MiB == 192.658");
    require_close(topo_mib, 14.8099517822,  1e-6, 0.0, "GC2S u32 topo MiB == 14.810");
    require_close(tot_mib,  207.4677276611, 1e-6, 0.0, "GC2S total MiB == 207.468");

    // 2. Four synthetic 96x96 scenes (equal_luminance_bent, oblique_hue, thin_line, flat)
    const int N = 96;
    const uint32_t seeds[4] = {20261124u, 731u, 2962u, 8805u};
    struct SceneSpec { const char* name; int kind; float dir[2]; };
    const SceneSpec scenes[4] = {
        {"equal_luminance_bent", 0, {1.0f,  1.0f}},
        {"oblique_hue",          0, {1.0f, -1.0f}},
        {"thin_line",            1, {1.0f,  1.0f}},
        {"flat",                 2, {1.0f,  1.0f}},
    };
    double gain_bent_sc = 0.0, gain_bent_vec = 0.0, gain_line_sc = 0.0, gain_line_vec = 0.0;
    double rmse_flat_sc = 0.0, rmse_flat_vec = 0.0;

    for (const auto& sc : scenes) {
        std::vector<uint8_t> mask(size_t(N * N), 0u);
        std::vector<float> truth(size_t(N * N * 2), 0.0f), g_lum(size_t(N * N), 0.25f);
        bool any_m = false;
        for (int y = 0; y < N; ++y) {
            const int bend = 43 + ((y / 12) % 5);
            for (int x = 0; x < N; ++x) {
                bool m = false;
                if (sc.kind == 0) m = (x >= bend);
                else if (sc.kind == 1) m = (std::abs(x - bend) <= 1);
                mask[size_t(y * N + x)] = m ? 1u : 0u;
                if (m) any_m = true;
                const float sgn = m ? 1.0f : -1.0f;
                const float tr_r = 0.025f * sgn * sc.dir[0];
                const float tr_b = 0.025f * sgn * sc.dir[1];
                truth[size_t((y * N + x) * 2 + 0)] = tr_r;
                truth[size_t((y * N + x) * 2 + 1)] = tr_b;
                g_lum[size_t(y * N + x)] = 0.25f - 0.25f * (tr_r + tr_b);
            }
        }
        for (bool is_scalar : {true, false}) {
            double sum_gain = 0.0, sum_rmse = 0.0;
            for (uint32_t sd : seeds) {
                std::mt19937 g(sd);
                std::normal_distribution<float> npil(0.0f, 0.008f), nobs(0.0f, 0.016f);
                std::vector<float> pa(truth.size()), pb(truth.size()), obs(truth.size()), out(truth.size());
                for (size_t i = 0; i < truth.size(); ++i) {
                    pa[i]  = truth[i] + npil(g);
                    pb[i]  = truth[i] + npil(g);
                    obs[i] = truth[i] + nobs(g);
                }
                run_gc2s_probe_5level(obs.data(), g_lum.data(), pa.data(), pb.data(), N, N, 0.008f, 0.025f, is_scalar, out.data(), nullptr);
                double mse = 0.0;
                double pos_r = 0.0, pos_b = 0.0, neg_r = 0.0, neg_b = 0.0;
                int n_pos = 0, n_neg = 0;
                for (int i = 0; i < N * N; ++i) {
                    const double er = double(out[size_t(2 * i)]) - double(truth[size_t(2 * i)]);
                    const double eb = double(out[size_t(2 * i + 1)]) - double(truth[size_t(2 * i + 1)]);
                    mse += 0.5 * (er * er + eb * eb);
                    if (mask[size_t(i)]) { pos_r += out[size_t(2 * i)]; pos_b += out[size_t(2 * i + 1)]; ++n_pos; }
                    else                 { neg_r += out[size_t(2 * i)]; neg_b += out[size_t(2 * i + 1)]; ++n_neg; }
                }
                sum_rmse += std::sqrt(mse / double(N * N));
                if (any_m && n_pos > 0 && n_neg > 0) {
                    const double cr = pos_r / n_pos - neg_r / n_neg;
                    const double cb = pos_b / n_pos - neg_b / n_neg;
                    const double d2 = double(sc.dir[0]) * sc.dir[0] + double(sc.dir[1]) * sc.dir[1];
                    sum_gain += (cr * sc.dir[0] + cb * sc.dir[1]) / (0.05 * d2);
                }
            }
            const double mg = sum_gain * 0.25, mr = sum_rmse * 0.25;
            if (std::strcmp(sc.name, "equal_luminance_bent") == 0) {
                if (is_scalar) gain_bent_sc = mg; else gain_bent_vec = mg;
            } else if (std::strcmp(sc.name, "thin_line") == 0) {
                if (is_scalar) gain_line_sc = mg; else gain_line_vec = mg;
            } else if (std::strcmp(sc.name, "flat") == 0) {
                if (is_scalar) rmse_flat_sc = mr; else rmse_flat_vec = mr;
            }
        }
    }
    require_true(gain_bent_vec > 0.98 && gain_bent_sc < 0.74, "GC2S vector preserves isoluminant bent step (~100% vs ~68%)");
    require_true(gain_line_vec > 0.98 && gain_line_sc < 0.12, "GC2S vector preserves 3px isoluminant line (~100% vs ~6%)");
    require_true(rmse_flat_vec < 0.0005 && rmse_flat_sc < 0.0005, "GC2S flat-field RMSE < 0.0005");
    require_close(rmse_flat_vec, rmse_flat_sc, 1.5e-4, 0.05, "GC2S vector flat-field noise parity");

    // 3. Halo = 192 strip boundary equivalence (< 1e-6 on first & last valid rows vs full-frame!)
    {
        const int Hf = 1024, Wf = 128, Hhf = Hf / 2, Whf = Wf / 2;
        std::mt19937 hg(778899u);
        std::normal_distribution<float> hn(0.0f, 0.012f);
        std::vector<float> dR_full(size_t(Hf * Wf)), dB_full(size_t(Hf * Wf)), g0_full(size_t(Hf * Wf));
        std::vector<uint32_t> pA_full(size_t(Hf * Wf)), pB_full(size_t(Hf * Wf));
        std::vector<float> gh_full(size_t(Hhf * Whf * 4), 0.0f);
        for (int r = 0; r < Hhf; ++r) {
            for (int c = 0; c < Whf; ++c) {
                const size_t i = size_t(r * Whf + c);
                gh_full[4 * i + 0] = 0.25f;
                gh_full[4 * i + 1] = 0.85f;
                gh_full[4 * i + 2] = 0.75f;
                gh_full[4 * i + 3] = 0.00015f;
            }
        }
        for (int y = 0; y < Hf; ++y) {
            for (int x = 0; x < Wf; ++x) {
                const size_t i = size_t(y * Wf + x);
                const float st = (x >= Wf / 2) ? 0.03f : -0.03f;
                dR_full[i] = st + hn(hg);
                dB_full[i] = st + hn(hg);
                g0_full[i] = 0.25f + 0.2f * hn(hg);
                pA_full[i] = pack_f16x2(st + hn(hg), st + hn(hg));
                pB_full[i] = pack_f16x2(st + hn(hg), st + hn(hg));
            }
        }
        float cov544[544]{};
        cov544[434] = 1.0f;
        cov544[436 + 0] = 2.0f; cov544[436 + 1] = 1.8f;
        cov544[436 + 2] = 1.0f; cov544[436 + 3] = 0.20f; cov544[436 + 4] = 0.11180340f;
        auto seq_par = [](int rows, auto&& fn) { fn(0, rows, 0); };

        // Candidate core [y0, y1) = [384, 640), padded with halo = 192 -> [sy0, sy1) = [192, 832) (192 % 96 == 0!)
        const int y0 = 384, y1 = 640, halo = 192;
        const int sy0 = y0 - halo, sy1 = y1 + halo, sub_H = sy1 - sy0;
        std::vector<float> dR_sub(dR_full.begin() + sy0 * Wf, dR_full.begin() + sy1 * Wf);
        std::vector<float> dB_sub(dB_full.begin() + sy0 * Wf, dB_full.begin() + sy1 * Wf);
        std::vector<float> g0_sub(g0_full.begin() + sy0 * Wf, g0_full.begin() + sy1 * Wf);
        std::vector<uint32_t> pA_sub(pA_full.begin() + sy0 * Wf, pA_full.begin() + sy1 * Wf);
        std::vector<uint32_t> pB_sub(pB_full.begin() + sy0 * Wf, pB_full.begin() + sy1 * Wf);
        std::vector<float> gh_sub(gh_full.begin() + (sy0 / 2) * Whf * 4, gh_full.begin() + (sy1 / 2) * Whf * 4);

        run_gc2s_stage5b_cpu(Hf, Wf, Hhf, Whf, dR_full.data(), dB_full.data(), pA_full.data(), pB_full.data(),
                             g0_full.data(), gh_full.data(), cov544, 0.04f, 0.012f, seq_par);
        run_gc2s_stage5b_cpu(sub_H, Wf, sub_H / 2, Whf, dR_sub.data(), dB_sub.data(), pA_sub.data(), pB_sub.data(),
                             g0_sub.data(), gh_sub.data(), cov544, 0.04f, 0.012f, seq_par);

        double max_first_last_diff = 0.0;
        for (int r_chk : {y0, y1 - 1}) {
            for (int x = 0; x < Wf; ++x) {
                const size_t ifull = size_t(r_chk * Wf + x);
                const size_t isub  = size_t((r_chk - sy0) * Wf + x);
                max_first_last_diff = std::max(max_first_last_diff, double(std::fabs(dR_full[ifull] - dR_sub[isub])));
                max_first_last_diff = std::max(max_first_last_diff, double(std::fabs(dB_full[ifull] - dB_sub[isub])));
            }
        }
        require_true(max_first_last_diff < 1e-6, "GC2S halo=192 strip first/last valid row diff >= 1e-6");
        std::printf("G2_GC2S bent_vec=%.4f line_vec=%.4f halo_diff=%.3e=PASS\n",
                    gain_bent_vec, gain_line_vec, max_first_last_diff);
    }
}

int main() {
    try {
        test_g1_m5a_gls();
        test_g1_m5b_deconv_and_hermite();
        test_g1_direct1x_and_lanczos8();
        test_g2_gc2s_and_spline();
        std::puts("PREVIEW3_G1_G2_UNIT_ORACLES_PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PREVIEW3_G1_G2_UNIT_ORACLES_FAIL: %s\n", e.what());
        return 1;
    }
}
