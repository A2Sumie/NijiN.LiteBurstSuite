#pragma once

// Pure 2x2 Bayer V3 Stage 4A (Green) & Stage 4B (Chroma-Diff) CPU kernels.
// Included by heraw_cpu_stage45.hpp after detail_v3::V3Stage4Ctx and shared math helpers.
// Zero is_xtrans / % 6 branches in any inner loop.

namespace heraw_bayer_stage45 {

using ::clamp_f;
using ::clamp_i;
using heraw_cpu::weight_exp;
using heraw_cpu::detail_v3::HalfAxis;
using heraw_cpu::detail_v3::V3Stage4Ctx;
using heraw_cpu::detail_v3::v3_eval_ha_cell_context;
using heraw_cpu::detail_v3::v3_finalize_chroma_site;
using heraw_cpu::detail_v3::v3_finalize_green_site;
using heraw_cpu::detail_v3::v3_g_bar_cell;
using heraw_cpu::detail_v3::v3_sample_green_out;
using heraw_cpu::detail_v3::v3_sat_taper_slow;

inline void prep_glrt_cov(V3Stage4Ctx& ctx) {
    const auto& j = ctx.j;
    const int H = ctx.H, W = ctx.W, Hh = ctx.Hh, Wh = ctx.Wh, nt = ctx.nt;
    if (Hh < 1 || Wh < 1) return;
    const uint8_t (&cfa2)[2][2] = ctx.cfa2x2;
    parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const float* gm = j.g_guide + size_t(clamp_i(r - 1, 0, Hh - 1)) * Wh;
            const float* g0 = j.g_guide + size_t(r) * Wh;
            const float* gp = j.g_guide + size_t(clamp_i(r + 1, 0, Hh - 1)) * Wh;
            const float* cin = j.inv_cov + size_t(r) * Wh * 3;
            float* cout = ctx.cov_glrt.data() + size_t(r) * Wh * 3;
            for (int c = 0; c < Wh; ++c) {
                const float gx = g0[clamp_i(c + 1, 0, Wh - 1)] - g0[clamp_i(c - 1, 0, Wh - 1)];
                const float gy = gp[c] - gm[c];
                const float grad_sq = 0.25f * (gx * gx + gy * gy);
                const float anchor_g = std::max(0.0f, g0[c]);
                const float v_1px = ctx.sig0_ref + ctx.gain_ref * anchor_g;
                const float v_loc = std::max(1e-16f, 2.0f * v_1px);
                float g_mn = 1e30f, g_mx = -1e30f;
                int g_cnt = 0;
                const int y0_a = std::max(0, 2 * r - 1), y1_a = std::min(H - 1, 2 * r + 2);
                const int x0_a = std::max(0, 2 * c - 1), x1_a = std::min(W - 1, 2 * c + 2);
                for (int yy = y0_a; yy <= y1_a; ++yy) {
                    const uint8_t* rcfa = cfa2[yy & 1];
                    const float* arow = j.c_anc_1x + size_t(yy) * W;
                    for (int xx = x0_a; xx <= x1_a; ++xx) {
                        if (rcfa[xx & 1] == 1u) {
                            const float gv = arow[xx];
                            g_mn = std::min(g_mn, gv);
                            g_mx = std::max(g_mx, gv);
                            ++g_cnt;
                        }
                    }
                }
                const float span_g = (g_cnt >= 2) ? (g_mx - g_mn) : 0.0f;
                const float hf_sq = 0.25f * std::max(0.0f, span_g * span_g - 14.0f * v_1px);
                const float snr2 = std::max(grad_sq, hf_sq) / v_loc;
                const float gamma = snr2 / (1.0f + snr2);
                float axx_r = cin[c * 3 + 0];
                float axy_r = cin[c * 3 + 1];
                float ayy_r = cin[c * 3 + 2];
                if (j.tile_spec_map) {
                    heraw_gpu::eval_tile_modulated_icov(j, r, c, axx_r, axy_r, ayy_r);
                }
                const float iso = 0.5f * (axx_r + ayy_r);
                cout[c * 3 + 0] = iso + gamma * (axx_r - iso);
                cout[c * 3 + 1] = gamma * axy_r;
                cout[c * 3 + 2] = iso + gamma * (ayy_r - iso);
            }
        }
    });
}

inline void fuse_green(V3Stage4Ctx& ctx) {
    const auto& j = ctx.j;
    const int H = ctx.H, W = ctx.W, Hh = ctx.Hh, Wh = ctx.Wh;
    const int H_out = ctx.H_out, W_out = ctx.W_out, out_scale = ctx.out_scale, nt = ctx.nt;
    const auto& frames = *j.frames_lin;
    const auto& fy = *j.flows_fy;
    const auto& fx = *j.flows_fx;
    const auto& motion = *j.mw_half;
    const int g_col_par[2] = {ctx.cfa.bayer_g_col[0], ctx.cfa.bayer_g_col[1]};

    if (out_scale == 2) {
        parallel_for_rows(H, nt, [&](int y1_0, int y1_1, int) {
            const int n_loc = y1_1 - y1_0;
            double loc_s_stk[128] = {};
            int64_t loc_c_stk[128] = {};
            std::vector<double> loc_s_vec;
            std::vector<int64_t> loc_c_vec;
            double* loc_s = loc_s_stk;
            int64_t* loc_c = loc_c_stk;
            if (n_loc > 128) {
                loc_s_vec.assign(size_t(n_loc), 0.0);
                loc_c_vec.assign(size_t(n_loc), 0);
                loc_s = loc_s_vec.data();
                loc_c = loc_c_vec.data();
            }
            for (int xb = 0; xb < W; xb += ctx.s4_xtile) {
                const int xe = std::min(W, xb + ctx.s4_xtile);
                for (int Y1 = y1_0; Y1 < y1_1; ++Y1) {
                    const int yi_h = clamp_i(Y1 >> 1, 0, std::max(0, Hh - 1));
                    const size_t hrow_off = size_t(yi_h) * ctx.wh_stride;
                    const HalfAxis hay[2] = {
                        ctx.h_ge2 ? ctx.hy_axis[size_t(2 * Y1)] : HalfAxis{0, 1.0f, 0.0f},
                        ctx.h_ge2 ? ctx.hy_axis[size_t(2 * Y1 + 1)] : HalfAxis{0, 1.0f, 0.0f}
                    };
                    const bool eta_row_y = (j.N >= 1) && ((Y1 & 3) == 0);
                    float* g_row0 = ctx.green + size_t(2 * Y1) * W_out;
                    float* g_row1 = g_row0 + W_out;
                    const float yp0 = float(Y1), yp1 = float(Y1) + 0.5f;

                    for (int X1 = xb; X1 < xe; ++X1) {
                        const size_t hi = hrow_off + clamp_i(X1 >> 1, 0, std::max(0, Wh - 1));
                        const HalfAxis hax[2] = {
                            ctx.h_ge2 ? ctx.hx_axis[size_t(2 * X1)] : HalfAxis{0, 1.0f, 0.0f},
                            ctx.h_ge2 ? ctx.hx_axis[size_t(2 * X1 + 1)] : HalfAxis{0, 1.0f, 0.0f}
                        };
                        const size_t b00_p[4] = {
                            size_t(hay[0].i0) * ctx.wh_stride + hax[0].i0,
                            size_t(hay[0].i0) * ctx.wh_stride + hax[1].i0,
                            size_t(hay[1].i0) * ctx.wh_stride + hax[0].i0,
                            size_t(hay[1].i0) * ctx.wh_stride + hax[1].i0
                        };
                        auto sample_half_p = [&](const float* ptr, int p) -> float {
                            if (!ctx.h_ge2) return ptr[0];
                            const int py = p >> 1, px = p & 1;
                            const size_t idx0 = b00_p[p];
                            const size_t idx1 = idx0 + ctx.wh_stride;
                            return hay[py].f0 * (hax[px].f0 * ptr[idx0] + hax[px].f1 * ptr[idx0 + 1]) +
                                   hay[py].f1 * (hax[px].f0 * ptr[idx1] + hax[px].f1 * ptr[idx1 + 1]);
                        };

                        float ha_c = 0.0f, c_loc = 0.0f, rho_hv = 0.0f, ha_keys[4]{};
                        v3_eval_ha_cell_context(ctx, Y1, X1, ha_c, c_loc, rho_hv, ha_keys);
                        const float anchor = j.g_guide[hi];
                        const float a_pos = std::max(0.0f, ha_c);
                        const float v_ref = ctx.sig0_ref + ctx.gain_ref * a_pos;
                        const float gq_cell = sample_half_p(ctx.gamma_quad_half.data(), 0);
                        const float snr_cell = std::max(0.0f, c_loc * c_loc - 16.0f * v_ref) / std::max(1e-10f, 64.0f * v_ref);
                        const float detail_g = snr_cell / (1.0f + snr_cell);
                        const float w_2x = j.eta_only ? 0.0f : (gq_cell * detail_g);
                        const float axx = ctx.cov_glrt[hi * 3 + 0] + w_2x * (22.0f - ctx.cov_glrt[hi * 3 + 0]);
                        const float axy = ctx.cov_glrt[hi * 3 + 1] * (1.0f - w_2x);
                        const float ayy = ctx.cov_glrt[hi * 3 + 2] + w_2x * (22.0f - ctx.cov_glrt[hi * 3 + 2]);
                        const float scale_g_loc = std::max(1.0f, 0.5f * (axx + ayy) * (1.0f / 6.57f));
                        const float tr_a = axx + ayy, df_a = axx - ayy;
                        const float disc_a = std::sqrt(std::max(0.0f, df_a * df_a + 4.0f * axy * axy));
                        const float anis = disc_a / std::max(1e-6f, tr_a);
                        const bool use_curv = (j.N >= 3) && !j.is_clean_plate && !j.is_virtual_nd && (anis > 0.25f) && (rho_hv <= 0.35f) && (w_2x < 0.45f);
                        float nx_c = 1.0f, ny_c = 0.0f;
                        if (use_curv) {
                            const float vx = (df_a >= 0.0f) ? (df_a + disc_a) : (2.0f * axy);
                            const float vy = (df_a >= 0.0f) ? (2.0f * axy) : (disc_a - df_a);
                            const float inv_vn = 1.0f / std::sqrt(std::max(1e-18f, vx * vx + vy * vy));
                            nx_c = vx * inv_vn; ny_c = vy * inv_vn;
                        }
                        const float nlt_sq = (j.q_luma_var > 0.0f)
                            ? heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, a_pos) : 0.0f;
                        const float thr_base = (!ctx.is_aeb && ctx.any_rob)
                            ? (3.5f * std::sqrt(std::max(0.0f, v_ref + j.q_luma_var * nlt_sq)) + 0.025f * a_pos) : 0.0f;
                        const float osc_slack_hi = 0.65f * c_loc + 0.35f * rho_hv * std::max(0.25f * a_pos, c_loc);
                        const float osc_slack_lo = 0.15f * c_loc;

                        const float y_base[4] = {yp0, yp0, yp1, yp1};
                        const float xp0 = float(X1), xp1 = float(X1) + 0.5f;
                        const float x_base[4] = {xp0, xp1, xp0, xp1};
                        float S0[4]{}, S0_cov[4]{}, Sx[4]{}, Sy[4]{}, Sxx[4]{}, Sxy[4]{}, Syy[4]{};
                        float Sqx[4]{}, Sqy[4]{}, Sqq[4]{}, Tq[4]{};
                        float T0[4]{}, Tx[4]{}, Ty[4]{}, Sw2[4]{};
                        float vmin[4], vmax[4];
                        for (int p = 0; p < 4; ++p) {
                            vmin[p] = std::numeric_limits<float>::infinity();
                            vmax[p] = -vmin[p];
                        }

                        for (int n = 0; n < j.N; ++n) {
                            const float fw = ctx.fw_arr[n];
                            if (fw <= 0.0f) continue;
                            float sy[4], sx[4], mw_p[4];
                            uint8_t act_mask = 0;
                            float max_mw_n = 0.0f;
                            const bool unit_m = j.is_virtual_nd || (ctx.unit_mw_arr[n] != 0);
                            const bool has_fl = ctx.has_flow_arr[n] != 0;
                            for (int p = 0; p < 4; ++p) {
                                const float mw = (unit_m ? 1.0f : sample_half_p(motion[n].data(), p)) * fw;
                                mw_p[p] = mw;
                                if (mw < 0.01f) continue;
                                max_mw_n = std::max(max_mw_n, mw);
                                const float dy = has_fl ? 2.0f * sample_half_p(fy[n].data(), p) : 0.0f;
                                const float dx = has_fl ? 2.0f * sample_half_p(fx[n].data(), p) : 0.0f;
                                const float syv = (float(Y1 + j.origin_y) + (y_base[p] - float(Y1)) + dy) - float(j.origin_y);
                                const float sxv = (float(X1 + j.origin_x) + (x_base[p] - float(X1)) + dx) - float(j.origin_x);
                                sy[p] = syv; sx[p] = sxv;
                                if (syv >= -0.5f && syv <= float(H) - 0.5f && sxv >= -0.5f && sxv <= float(W) - 0.5f) {
                                    act_mask |= uint8_t(1u << p);
                                }
                            }
                            if (act_mask == 0) continue;

                            const float* f_ptr = frames[n].data();
                            const float sat_lo_n = ctx.sat_lo_arr[n], sat_ispan_n = ctx.sat_ispan_arr[n];
                            float inv_var_rel = 1.0f, inv_wvar = 1.0f;
                            const bool use_rob = ctx.rob_arr[n] != 0;
                            float thr_n = thr_base;
                            if (ctx.is_aeb && !j.is_virtual_nd) {
                                const float v_n = ctx.rv_arr[n] + ctx.sh_arr[n] * a_pos;
                                if (v_ref > 1e-12f && v_n > 1e-12f) {
                                    inv_var_rel = clamp_f(v_ref / v_n, 0.004f, 64.0f);
                                    inv_wvar = 1.0f / inv_var_rel;
                                }
                                if (use_rob) thr_n = 3.5f * std::sqrt(std::max(0.0f, v_n + j.q_luma_var * nlt_sq)) + 0.025f * a_pos;
                            }

                            float min_sy = 1e9f, max_sy = -1e9f, min_sx = 1e9f, max_sx = -1e9f;
                            for (int p = 0; p < 4; ++p) {
                                if ((act_mask & (1u << p)) == 0) continue;
                                min_sy = std::min(min_sy, sy[p]); max_sy = std::max(max_sy, sy[p]);
                                min_sx = std::min(min_sx, sx[p]); max_sx = std::max(max_sx, sx[p]);
                            }
                            const int r_lo = std::max(0, int(std::floor(min_sy)) - 2);
                            const int r_hi = std::min(H - 1, int(std::floor(max_sy)) + 3);
                            const int c_lo = std::max(0, int(std::floor(min_sx)) - 2);
                            const int c_hi = std::min(W - 1, int(std::floor(max_sx)) + 3);

                            float nyq_slack = 0.0f;
                            if (use_rob && gq_cell >= 0.25f && max_mw_n >= 0.75f * fw) {
                                float g_mn1 = 1e30f, g_mn2 = 1e30f, g_mx1 = -1e30f, g_mx2 = -1e30f;
                                int g_cnt_s = 0;
                                for (int rr = r_lo; rr <= r_hi; ++rr) {
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    int c_s = c_lo;
                                    if ((c_s & 1) != g_col_par[rr & 1]) ++c_s;
                                    for (int cc = c_s; cc <= c_hi; cc += 2) {
                                        const float gv = f_row[cc];
                                        if (gv >= sat_lo_n) continue;
                                        if (gv < g_mn1) { g_mn2 = g_mn1; g_mn1 = gv; } else if (gv < g_mn2) { g_mn2 = gv; }
                                        if (gv > g_mx1) { g_mx2 = g_mx1; g_mx1 = gv; } else if (gv > g_mx2) { g_mx2 = gv; }
                                        ++g_cnt_s;
                                    }
                                }
                                if (g_cnt_s >= 4 && g_mx2 > g_mn2) {
                                    const float stat_g = clamp_f((max_mw_n / fw - 0.75f) * (1.0f / 0.20f), 0.0f, 1.0f);
                                    nyq_slack = 0.90f * (g_mx2 - g_mn2) * stat_g * clamp_f((gq_cell - 0.25f) * 2.5f, 0.0f, 1.0f);
                                }
                            }
                            const float thr_eff = thr_n + std::max((max_mw_n >= 0.55f * fw) ? osc_slack_hi : osc_slack_lo, nyq_slack);

                            for (int rr = r_lo; rr <= r_hi; ++rr) {
                                const float* f_row = f_ptr + size_t(rr) * W;
                                int c_start = c_lo;
                                if ((c_start & 1) != g_col_par[rr & 1]) ++c_start;
                                for (int cc = c_start; cc <= c_hi; cc += 2) {
                                    const float v = f_row[cc];
                                    float st = 1.0f;
                                    if (v > sat_lo_n) [[unlikely]] st = v3_sat_taper_slow(v, sat_lo_n, sat_ispan_n);
                                    float rob = 1.0f;
                                    if (use_rob && (anchor < 0.82f * ctx.sat0 && v < 0.82f * ctx.sat0)) {
                                        const float ad = std::fabs(v - ha_c);
                                        if (ad > thr_eff) { const float q = thr_eff / ad; rob = q * q * q; }
                                    }
                                    const float w_cov_base = st * rob;
                                    const float w_base = inv_var_rel * w_cov_base;
                                    float yya[4], xxa[4], da[4], ea[4];
                                    for (int p = 0; p < 4; ++p) {
                                        const float yv = float(rr) - sy[p];
                                        const float xv = float(cc) - sx[p];
                                        yya[p] = yv; xxa[p] = xv;
                                        da[p] = axx * xv * xv + 2.0f * axy * xv * yv + ayy * yv * yv;
                                    }
#if defined(__aarch64__)
                                    vst1q_f32(ea, heraw_cpu::weight_exp4_neon(vmulq_n_f32(vld1q_f32(da), 0.5f)));
#elif defined(__AVX2__)
                                    _mm_storeu_ps(ea, heraw_cpu::weight_exp4_avx2(_mm_mul_ps(_mm_loadu_ps(da), _mm_set1_ps(0.5f))));
#else
                                    for (int p = 0; p < 4; ++p) ea[p] = (da[p] < 9.0f) ? weight_exp(0.5f * da[p]) : 0.0f;
#endif
                                    for (int p = 0; p < 4; ++p) {
                                        if ((act_mask & (1u << p)) == 0 || da[p] >= 9.0f) continue;
                                        float tap_w = 1.0f;
                                        if (da[p] > 6.0f) {
                                            const float tt = (da[p] - 6.0f) * (1.0f / 3.0f);
                                            tap_w = 1.0f - tt * tt * (3.0f - 2.0f * tt);
                                        }
                                        const float k_tap = ea[p] * tap_w;
                                        const float w = mw_p[p] * w_base * k_tap;
                                        if (w <= 1e-12f) continue;
                                        S0_cov[p] += mw_p[p] * w_cov_base * k_tap;
                                        const float xx = xxa[p], yy = yya[p];
                                        S0[p] += w; Sx[p] += w * xx; Sy[p] += w * yy;
                                        Sxx[p] += w * xx * xx; Sxy[p] += w * xx * yy; Syy[p] += w * yy * yy;
                                        if (use_curv) {
                                            const float un = nx_c * xx + ny_c * yy;
                                            const float q = 0.5f * un * un;
                                            Sqx[p] += w * q * xx; Sqy[p] += w * q * yy;
                                            Sqq[p] += w * q * q; Tq[p] += w * q * v;
                                        }
                                        T0[p] += w * v; Tx[p] += w * xx * v; Ty[p] += w * yy * v;
                                        Sw2[p] += w * w * inv_wvar;
                                        vmin[p] = std::min(vmin[p], v);
                                        vmax[p] = std::max(vmax[p], v);
                                    }
                                }
                            }
                        }

                        const float min_s0_cell = std::min(std::min(S0_cov[0], S0_cov[1]), std::min(S0_cov[2], S0_cov[3])) * scale_g_loc;
                        const float ts_cell = clamp_f((min_s0_cell - 0.20f) * (1.0f / 0.65f), 0.0f, 1.0f);
                        const float g_s0_cell = ts_cell * ts_cell * (3.0f - 2.0f * ts_cell);
                        const bool eta_site_p0 = eta_row_y && ((X1 & 3) == 0);
                        for (int p = 0; p < 4; ++p) {
                            const int Y = 2 * Y1 + (p >> 1), X = 2 * X1 + (p & 1);
                            const float gq = sample_half_p(ctx.gamma_quad_half.data(), p);
                            const float a_ha_p = 1.0f - gq * g_s0_cell;
                            float phi_fisher = 0.0f, eta_px = 1.0f;
                            const float g_val = v3_finalize_green_site(
                                ctx, S0[p], S0_cov[p], Sx[p], Sy[p], Sxx[p], Sxy[p], Syy[p], T0[p], Tx[p], Ty[p],
                                Sw2[p], vmin[p], vmax[p], use_curv, nx_c, ny_c, anis,
                                Sqx[p], Sqy[p], Sqq[p], Tq[p], ha_keys[p], a_ha_p, y_base[p], x_base[p],
                                phi_fisher, eta_px, scale_g_loc);
                            ((p >> 1) ? g_row1 : g_row0)[X] = g_val;
                            if (ctx.fc_dst && Y >= ctx.fcy0 && Y < ctx.fcy1 && X >= ctx.fcx0 && X < ctx.fcx1) {
                                ctx.fc_dst[size_t(ctx.fy_g0 + Y) * ctx.fc_W_out + size_t(ctx.fx_g0 + X)] = 1.0f - phi_fisher;
                            }
                            if (p == 0 && eta_site_p0) {
                                loc_s[Y1 - y1_0] += double(eta_px);
                                ++loc_c[Y1 - y1_0];
                                const int ey = clamp_i(Y >> ctx.eta_shift, 0, ctx.eta_h - 1);
                                const int ex = clamp_i(X >> ctx.eta_shift, 0, ctx.eta_w - 1);
                                ctx.local_eta_q[size_t(ey) * ctx.eta_w + ex] = eta_px;
                            }
                        }
                    }
                }
            }
            for (int Y1 = y1_0; Y1 < y1_1; ++Y1) {
                ctx.eta_row_sum[size_t(2 * Y1)] = loc_s[Y1 - y1_0];
                ctx.eta_row_cnt[size_t(2 * Y1)] = loc_c[Y1 - y1_0];
            }
        }, 16);
    } else {
        parallel_for_rows(H_out, nt, [&](int y0, int y1, int) {
            const int n_loc = y1 - y0;
            double loc_s_stk[128] = {};
            int64_t loc_c_stk[128] = {};
            std::vector<double> loc_s_vec;
            std::vector<int64_t> loc_c_vec;
            double* loc_s = loc_s_stk;
            int64_t* loc_c = loc_c_stk;
            if (n_loc > 128) {
                loc_s_vec.assign(size_t(n_loc), 0.0);
                loc_c_vec.assign(size_t(n_loc), 0);
                loc_s = loc_s_vec.data();
                loc_c = loc_c_vec.data();
            }
            for (int xb = 0; xb < W_out; xb += ctx.xtile_out) {
                const int xe = std::min(W_out, xb + ctx.xtile_out);
                for (int Y = y0; Y < y1; ++Y) {
                    const float y1_f = float(Y);
                    const int yi_h = clamp_i(Y >> 1, 0, std::max(0, Hh - 1));
                    const size_t hrow_off = size_t(yi_h) * ctx.wh_stride;
                    const HalfAxis hay = ctx.h_ge2 ? ctx.hy_axis[Y] : HalfAxis{0, 1.0f, 0.0f};
                    const size_t bi_row0 = size_t(hay.i0) * ctx.wh_stride;
                    const bool eta_row = (j.N >= 1) && ((Y & (ctx.eta_stride - 1)) == 0);
                    float* g_out_row = ctx.green + size_t(Y) * W_out;

                    for (int X = xb; X < xe; ++X) {
                        const float x1_f = float(X);
                        const size_t hi = hrow_off + clamp_i(X >> 1, 0, std::max(0, Wh - 1));
                        const float axx = ctx.scale_g * ctx.cov_glrt[hi * 3 + 0];
                        const float axy = ctx.scale_g * ctx.cov_glrt[hi * 3 + 1];
                        const float ayy = ctx.scale_g * ctx.cov_glrt[hi * 3 + 2];
                        const float tr_a = axx + ayy, df_a = axx - ayy;
                        const float disc_a = std::sqrt(std::max(0.0f, df_a * df_a + 4.0f * axy * axy));
                        const float anis = disc_a / std::max(1e-6f, tr_a);
                        float ha_c = 0.0f, c_loc = 0.0f, rho_hv = 0.0f, ha_keys[4]{};
                        v3_eval_ha_cell_context(ctx, Y, X, ha_c, c_loc, rho_hv, ha_keys);
                        const bool use_curv = (j.N >= 3) && !j.is_clean_plate && !j.is_virtual_nd && (anis > 0.25f) && (rho_hv <= 0.35f);
                        float nx_c = 1.0f, ny_c = 0.0f;
                        if (use_curv) {
                            const float vx = (df_a >= 0.0f) ? (df_a + disc_a) : (2.0f * axy);
                            const float vy = (df_a >= 0.0f) ? (2.0f * axy) : (disc_a - df_a);
                            const float inv_vn = 1.0f / std::sqrt(std::max(1e-18f, vx * vx + vy * vy));
                            nx_c = vx * inv_vn; ny_c = vy * inv_vn;
                        }
                        const float anchor = j.g_guide[hi];
                        const float a_pos = std::max(0.0f, ha_c);
                        const float v_ref = ctx.sig0_ref + ctx.gain_ref * a_pos;
                        const float nlt_sq = (j.q_luma_var > 0.0f)
                            ? heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, a_pos) : 0.0f;
                        const float thr_base = (!ctx.is_aeb && ctx.any_rob)
                            ? (3.5f * std::sqrt(std::max(0.0f, v_ref + j.q_luma_var * nlt_sq)) + 0.025f * a_pos) : 0.0f;
                        const float osc_slack_hi = 0.65f * c_loc + 0.35f * rho_hv * std::max(0.25f * a_pos, c_loc);
                        const float osc_slack_lo = 0.15f * c_loc;

                        const HalfAxis hax = ctx.h_ge2 ? ctx.hx_axis[X] : HalfAxis{0, 1.0f, 0.0f};
                        const size_t b00 = bi_row0 + hax.i0;
                        const size_t b10 = b00 + ctx.wh_stride;
                        auto sample_half = [&](const float* p) -> float {
                            if (!ctx.h_ge2) return p[0];
                            return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                                   hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                        };

                        const bool eta_site = eta_row && ((X & (ctx.eta_stride - 1)) == 0);
                        float S0 = 0.0f, S0_cov = 0.0f, Sx = 0.0f, Sy = 0.0f;
                        float Sxx = 0.0f, Sxy = 0.0f, Syy = 0.0f;
                        float Sqx = 0.0f, Sqy = 0.0f, Sqq = 0.0f, Tq = 0.0f;
                        float T0 = 0.0f, Tx = 0.0f, Ty = 0.0f, Sw2 = 0.0f;
                        float vmin = std::numeric_limits<float>::infinity();
                        float vmax = -vmin;

                        for (int n = 0; n < j.N; ++n) {
                            const float fw = ctx.fw_arr[n];
                            if (fw <= 0.0f) continue;
                            const float mw_raw = ctx.unit_mw_arr[n] ? 1.0f : sample_half(motion[n].data());
                            const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                            if (mw < 0.01f) continue;

                            const float dy = ctx.has_flow_arr[n] ? 2.0f * sample_half(fy[n].data()) : 0.0f;
                            const float dx = ctx.has_flow_arr[n] ? 2.0f * sample_half(fx[n].data()) : 0.0f;
                            const float sy = (float(Y + j.origin_y) + dy) - float(j.origin_y);
                            const float sx = (float(X + j.origin_x) + dx) - float(j.origin_x);
                            if (sy < -0.5f || sy > float(H) - 0.5f || sx < -0.5f || sx > float(W) - 0.5f) continue;

                            const float* f_ptr = frames[n].data();
                            const float sat_lo_n = ctx.sat_lo_arr[n], sat_ispan_n = ctx.sat_ispan_arr[n];
                            float inv_var_rel = 1.0f, inv_wvar = 1.0f;
                            const bool use_rob = ctx.rob_arr[n] != 0;
                            float thr_n = thr_base;
                            if (ctx.is_aeb && !j.is_virtual_nd) {
                                const float v_n = ctx.rv_arr[n] + ctx.sh_arr[n] * a_pos;
                                if (v_ref > 1e-12f && v_n > 1e-12f) {
                                    inv_var_rel = clamp_f(v_ref / v_n, 0.004f, 64.0f);
                                    inv_wvar = 1.0f / inv_var_rel;
                                }
                                if (use_rob) thr_n = 3.5f * std::sqrt(std::max(0.0f, v_n + j.q_luma_var * nlt_sq)) + 0.025f * a_pos;
                            }
                            const float thr_eff = thr_n + ((mw >= 0.55f * fw) ? osc_slack_hi : osc_slack_lo);

                            const int rb = int(std::floor(sy)), cb = int(std::floor(sx));
                            const int r_lo = std::max(0, rb - 2), r_hi = std::min(H - 1, rb + 3);
                            const int c_lo = std::max(0, cb - 2), c_hi = std::min(W - 1, cb + 3);
                            for (int rr = r_lo; rr <= r_hi; ++rr) {
                                const float* f_row = f_ptr + size_t(rr) * W;
                                const float yy = float(rr) - sy;
                                int c_start = c_lo;
                                if ((c_start & 1) != g_col_par[rr & 1]) ++c_start;
                                for (int cc = c_start; cc <= c_hi; cc += 2) {
                                    const float xx = float(cc) - sx;
                                    const float d = axx * xx * xx + 2.0f * axy * xx * yy + ayy * yy * yy;
                                    if (d >= 9.0f) continue;
                                    const float v = f_row[cc];
                                    float tap_w = 1.0f;
                                    if (d > 6.0f) {
                                        const float tt = (d - 6.0f) * (1.0f / 3.0f);
                                        tap_w = 1.0f - tt * tt * (3.0f - 2.0f * tt);
                                    }
                                    float st = 1.0f;
                                    if (v > sat_lo_n) [[unlikely]] st = v3_sat_taper_slow(v, sat_lo_n, sat_ispan_n);
                                    float rob = 1.0f;
                                    if (use_rob && (anchor < 0.82f * ctx.sat0 && v < 0.82f * ctx.sat0)) {
                                        const float ad = std::fabs(v - ha_c);
                                        if (ad > thr_eff) { const float q = thr_eff / ad; rob = q * q * q; }
                                    }
                                    const float k_tap = weight_exp(0.5f * d) * tap_w;
                                    const float w = mw * inv_var_rel * st * rob * k_tap;
                                    if (w <= 1e-12f) continue;
                                    S0_cov += mw * st * rob * k_tap;
                                    S0 += w; Sx += w * xx; Sy += w * yy;
                                    Sxx += w * xx * xx; Sxy += w * xx * yy; Syy += w * yy * yy;
                                    if (use_curv) {
                                        const float un = nx_c * xx + ny_c * yy;
                                        const float q = 0.5f * un * un;
                                        Sqx += w * q * xx; Sqy += w * q * yy;
                                        Sqq += w * q * q; Tq += w * q * v;
                                    }
                                    T0 += w * v; Tx += w * xx * v; Ty += w * yy * v;
                                    Sw2 += w * w * inv_wvar;
                                    vmin = std::min(vmin, v);
                                    vmax = std::max(vmax, v);
                                }
                            }
                        }

                        const float a_ha_1x = clamp_f((1.5f - S0_cov) / 1.1f, 0.0f, ctx.max_ha_blend);
                        float phi_fisher = 0.0f, eta_px = 1.0f;
                        g_out_row[X] = v3_finalize_green_site(
                            ctx, S0, S0_cov, Sx, Sy, Sxx, Sxy, Syy, T0, Tx, Ty, Sw2, vmin, vmax,
                            use_curv, nx_c, ny_c, anis, Sqx, Sqy, Sqq, Tq,
                            ha_c, a_ha_1x, y1_f, x1_f, phi_fisher, eta_px);
                        if (ctx.fc_dst && Y >= ctx.fcy0 && Y < ctx.fcy1 && X >= ctx.fcx0 && X < ctx.fcx1) {
                            ctx.fc_dst[size_t(ctx.fy_g0 + Y) * ctx.fc_W_out + size_t(ctx.fx_g0 + X)] = 1.0f - phi_fisher;
                        }
                        if (eta_site) {
                            loc_s[Y - y0] += double(eta_px);
                            ++loc_c[Y - y0];
                            const int ey = clamp_i(Y >> ctx.eta_shift, 0, ctx.eta_h - 1);
                            const int ex = clamp_i(X >> ctx.eta_shift, 0, ctx.eta_w - 1);
                            ctx.local_eta_q[size_t(ey) * ctx.eta_w + ex] = eta_px;
                        }
                    }
                }
            }
            for (int Y = y0; Y < y1; ++Y) {
                ctx.eta_row_sum[size_t(Y)] = loc_s[Y - y0];
                ctx.eta_row_cnt[size_t(Y)] = loc_c[Y - y0];
            }
        }, 16);
    }
}

inline void prep_chroma_anchors(V3Stage4Ctx& ctx) {
    const auto& j = ctx.j;
    const int H = ctx.H, W = ctx.W, Hh = ctx.Hh, Wh = ctx.Wh, nt = ctx.nt;
    if (Hh < 1 || Wh < 1) return;
    const uint8_t (&cfa2)[2][2] = ctx.cfa2x2;
    parallel_for_rows(Hh, nt, [&](int r0, int r1, int) {
        auto local_g_anc = [&](int rr, int cc, float fallback_g) -> float {
            const int rm = std::max(0, rr - 1), rp = std::min(H - 1, rr + 1);
            const int cm = std::max(0, cc - 1), cp = std::min(W - 1, cc + 1);
            float gs = 0.0f, gc = 0.0f;
            const int coords[4][2] = {{rm, cc}, {rp, cc}, {rr, cm}, {rr, cp}};
            for (int k = 0; k < 4; ++k) {
                const int yr = coords[k][0], xc = coords[k][1];
                if (cfa2[yr & 1][xc & 1] == 1u) {
                    gs += j.c_anc_1x[size_t(yr) * W + xc];
                    gc += 1.0f;
                }
            }
            return (gc > 0.0f) ? (gs / gc) : fallback_g;
        };
        auto eval_anc = [&](int yi, int xi, uint8_t tch, float wb, float fallback_g,
                            float& out_span, float& out_beta) -> float {
            const float yc = float(2 * yi) + 0.5f, xc = float(2 * xi) + 0.5f;
            const int ry0_8 = std::max(0, 2 * yi - 3), ry1_8 = std::min(H - 1, 2 * yi + 4);
            const int cx0_8 = std::max(0, 2 * xi - 3), cx1_8 = std::min(W - 1, 2 * xi + 4);
            const int ry0_6 = std::max(0, 2 * yi - 2), ry1_6 = std::min(H - 1, 2 * yi + 3);
            const int cx0_6 = std::max(0, 2 * xi - 2), cx1_6 = std::min(W - 1, 2 * xi + 3);
            const float v_1px = ctx.sig0_ref + ctx.gain_ref * std::max(0.0f, fallback_g);
            float sw_c = 0.0f, sv_c = 0.0f, sg_c = 0.0f, sgg_c = 0.0f, svg_c = 0.0f;
            float sum_v6 = 0.0f, sum_g6 = 0.0f, sum_w6 = 0.0f;
            float vv_s[16], gg_s[16];
            int d_cnt = 0;
            for (int rr = ry0_8; rr <= ry1_8; ++rr) {
                const float dy2 = (float(rr) - yc) * (float(rr) - yc);
                const bool in_r6 = (rr >= ry0_6 && rr <= ry1_6);
                const uint8_t* rcfa = cfa2[rr & 1];
                for (int cc = cx0_8; cc <= cx1_8; ++cc) {
                    if (rcfa[cc & 1] != tch) continue;
                    const float raw_c = j.c_anc_1x[size_t(rr) * W + cc];
                    const float g_loc = local_g_anc(rr, cc, fallback_g);
                    const float v_wb = raw_c * wb;
                    const float st_c = (raw_c > ctx.g_sat_lo) ? v3_sat_taper_slow(raw_c, ctx.g_sat_lo, ctx.g_sat_ispan) : 1.0f;
                    const float st_g = (g_loc > ctx.g_sat_lo) ? v3_sat_taper_slow(g_loc, ctx.g_sat_lo, ctx.g_sat_ispan) : 1.0f;
                    const float d2 = dy2 + (float(cc) - xc) * (float(cc) - xc);
                    const float wc = (st_c * st_g) / (2.0f + d2);
                    sw_c += wc;
                    sv_c += wc * v_wb;
                    sg_c += wc * g_loc;
                    sgg_c += wc * g_loc * g_loc;
                    svg_c += wc * v_wb * g_loc;
                    if (in_r6 && cc >= cx0_6 && cc <= cx1_6) {
                        const float w6 = (st_c * st_g) / (0.25f + d2);
                        sum_v6 += w6 * v_wb;
                        sum_g6 += w6 * g_loc;
                        sum_w6 += w6;
                        if (raw_c < ctx.g_sat_lo && g_loc < ctx.g_sat_lo && d_cnt < 16) {
                            vv_s[d_cnt] = v_wb;
                            gg_s[d_cnt] = g_loc;
                            ++d_cnt;
                        }
                    }
                }
            }
            float beta_c = 1.0f;
            if (sw_c > 1e-6f) {
                const float inv_sw = 1.0f / sw_c;
                const float mv = sv_c * inv_sw, mg = sg_c * inv_sw;
                const float cov_vg = svg_c * inv_sw - mv * mg;
                const float var_g_sig = std::max(0.0f, (sgg_c * inv_sw - mg * mg) - v_1px);
                const float v_gate = std::max(8.0f * v_1px, 1e-4f * mg * mg + 1e-16f);
                if (var_g_sig > v_gate && cov_vg < 0.45f * var_g_sig) {
                    const float raw_b = clamp_f(std::max(0.0f, cov_vg) / std::max(1e-18f, var_g_sig), 0.0f, 1.0f);
                    const float g_str = clamp_f((var_g_sig - v_gate) / v_gate, 0.0f, 1.0f);
                    const float c_str = clamp_f((0.45f * var_g_sig - cov_vg) / (0.30f * var_g_sig), 0.0f, 1.0f);
                    beta_c = 1.0f - (g_str * c_str) * (1.0f - raw_b);
                }
            }
            out_beta = beta_c;
            const float g_bar_h = (beta_c < 0.9999f) ? v3_g_bar_cell(j.g_guide, Hh, Wh, yi, xi) : fallback_g;
            float d_mn1 = 1e30f, d_mn2 = 1e30f, d_mx1 = -1e30f, d_mx2 = -1e30f;
            for (int k = 0; k < d_cnt; ++k) {
                const float u_k = vv_s[k] - beta_c * gg_s[k];
                if (u_k < d_mn1) { d_mn2 = d_mn1; d_mn1 = u_k; } else if (u_k < d_mn2) { d_mn2 = u_k; }
                if (u_k > d_mx1) { d_mx2 = d_mx1; d_mx1 = u_k; } else if (u_k > d_mx2) { d_mx2 = u_k; }
            }
            const float n_floor = 3.5f * wb * std::sqrt(std::max(1e-16f, v_1px));
            out_span = (d_cnt >= 4 && d_mx2 > d_mn2) ? std::max(0.0f, (d_mx2 - d_mn2) - n_floor) : 0.0f;
            return (sum_w6 > 1e-12f)
                ? ((sum_v6 - beta_c * sum_g6) / sum_w6 - (1.0f - beta_c) * g_bar_h)
                : 0.0f;
        };
        for (int yi = r0; yi < r1; ++yi) {
            float* ar = ctx.anc_r + size_t(yi) * Wh;
            float* ab = ctx.anc_b + size_t(yi) * Wh;
            float* sr = ctx.span_r_half.data() + size_t(yi) * Wh;
            float* sb = ctx.span_b_half.data() + size_t(yi) * Wh;
            float* br = ctx.beta_r_half.data() + size_t(yi) * Wh;
            float* bb = ctx.beta_b_half.data() + size_t(yi) * Wh;
            const float* gg = j.g_guide + size_t(yi) * Wh;
            for (int xi = 0; xi < Wh; ++xi) {
                ar[xi] = eval_anc(yi, xi, 0u, j.wb_r, gg[xi], sr[xi], br[xi]);
                ab[xi] = eval_anc(yi, xi, 2u, j.wb_b, gg[xi], sb[xi], bb[xi]);
            }
        }
    });
}

inline void fuse_chroma(V3Stage4Ctx& ctx) {
    const auto& j = ctx.j;
    const int H = ctx.H, W = ctx.W, Hh = ctx.Hh, Wh = ctx.Wh;
    const int out_scale = ctx.out_scale, nt = ctx.nt;
    const auto& frames = *j.frames_lin;
    const auto& fy = *j.flows_fy;
    const auto& fx = *j.flows_fx;
    const auto& motion = *j.mw_half;
    const uint8_t (&cfa2)[2][2] = ctx.cfa2x2;
    constexpr int kRadC = 2;
    constexpr float kDlimC = 7.5f;

    parallel_for_rows(H, nt, [&](int y0, int y1, int) {
        const float out_s_f = float(out_scale);
        for (int xb = 0; xb < W; xb += ctx.s4_xtile) {
            const int xe = std::min(W, xb + ctx.s4_xtile);
            for (int Y = y0; Y < y1; ++Y) {
                const float y1_f = float(Y);
                const int yi = clamp_i(Y >> 1, 0, std::max(0, Hh - 1));
                const size_t hrow = size_t(yi) * ctx.wh_stride;
                const HalfAxis hay = ctx.h_ge2 ? ctx.hy_axis[size_t(Y * out_scale)] : HalfAxis{0, 1.0f, 0.0f};
                const size_t bi_row0 = size_t(hay.i0) * ctx.wh_stride;
                const float ry = (y1_f + float(ctx.opt_oy_v3)) - ctx.opt_cy;
                const float ryn = ry * ctx.inv_opt_r;

                for (int X = xb; X < xe; ++X) {
                    const float x1_f = float(X);
                    const int xi = clamp_i(X >> 1, 0, std::max(0, Wh - 1));
                    const size_t hi = hrow + xi;
                    const HalfAxis hax = ctx.h_ge2 ? ctx.hx_axis[size_t(X * out_scale)] : HalfAxis{0, 1.0f, 0.0f};
                    const size_t b00 = bi_row0 + hax.i0;
                    const size_t b10 = b00 + ctx.wh_stride;
                    auto sample_half_c = [&](const float* p) -> float {
                        if (!ctx.h_ge2) return p[0];
                        return hay.f0 * (hax.f0 * p[b00] + hax.f1 * p[b00 + 1]) +
                               hay.f1 * (hax.f0 * p[b10] + hax.f1 * p[b10 + 1]);
                    };
                    const float base_axx = ctx.scale_c * ctx.cov_glrt[hi * 3 + 0];
                    const float base_axy = ctx.scale_c * ctx.cov_glrt[hi * 3 + 1];
                    const float base_ayy = ctx.scale_c * ctx.cov_glrt[hi * 3 + 2];
                    const float g_gd = j.g_guide[hi];
                    const float g_here = ctx.green[size_t(Y * out_scale) * ctx.W_out + size_t(X * out_scale)];

                    const float rx = (x1_f + float(ctx.opt_ox_v3)) - ctx.opt_cx;
                    const float rxn = rx * ctx.inv_opt_r;
                    const float rn = rxn * rxn + ryn * ryn;
                    const float br_x = clamp_f(sample_half_c(ctx.beta_r_half.data()), 0.0f, 1.0f);
                    const float bb_x = clamp_f(sample_half_c(ctx.beta_b_half.data()), 0.0f, 1.0f);
                    float g_mean_here = g_gd;
                    if (br_x < 0.9999f || bb_x < 0.9999f) {
                        if (!ctx.h_ge2) {
                            g_mean_here = v3_g_bar_cell(j.g_guide, Hh, Wh, 0, 0);
                        } else {
                            const int hr0 = hay.i0, hr1 = std::min(std::max(0, Hh - 1), hr0 + 1);
                            const int hc0 = hax.i0, hc1 = std::min(std::max(0, Wh - 1), hc0 + 1);
                            g_mean_here = hay.f0 * (hax.f0 * v3_g_bar_cell(j.g_guide, Hh, Wh, hr0, hc0) +
                                                    hax.f1 * v3_g_bar_cell(j.g_guide, Hh, Wh, hr0, hc1)) +
                                          hay.f1 * (hax.f0 * v3_g_bar_cell(j.g_guide, Hh, Wh, hr1, hc0) +
                                                    hax.f1 * v3_g_bar_cell(j.g_guide, Hh, Wh, hr1, hc1));
                        }
                    }
                    float pil_a_ch[2] = {0.0f, 0.0f}, pil_b_ch[2] = {0.0f, 0.0f};
                    bool has_pil_ch[2] = {false, false};
                    for (int b = 0; b < 2; ++b) {
                        const float anc_diff = sample_half_c(b ? ctx.anc_b : ctx.anc_r);
                        const float chr_span = sample_half_c(b ? ctx.span_b_half.data() : ctx.span_r_half.data());
                        const float beta_c = b ? bb_x : br_x;
                        const float g_off_c = (1.0f - beta_c) * g_mean_here;
                        const float wb = b ? j.wb_b : j.wb_r;
                        const float anchor_raw = std::max(0.0f, (beta_c * g_gd + g_off_c + anc_diff) / std::max(1e-4f, wb));
                        const float c_pos = std::max(0.0f, std::max(anchor_raw, g_gd));
                        const float s_scale = std::max(1e-7f, std::max(g_mean_here, c_pos * wb));
                        const float opp_b = clamp_f((chr_span - 0.04f * s_scale) / (0.30f * s_scale), 0.0f, 1.0f);
                        const float tight_mul = (ctx.scale_c + 1.05f * opp_b) * (1.0f / 0.55f);
                        const float area_c_norm = tight_mul;
                        const float v_ref = ctx.sig0_ref + ctx.gain_ref * c_pos;
                        const float nlt_sq = (j.q_chroma_var > 0.0f)
                            ? heraw_gpu::gpu_eval_nlt_sq(j.q_nlt_s0, j.q_nlt_s1, j.q_nlt_s2, c_pos) : 0.0f;
                        const float thr_base_wb = (!ctx.is_aeb && ctx.any_rob)
                            ? (wb * (4.0f * std::sqrt(std::max(0.0f, v_ref + j.q_chroma_var * nlt_sq)) + 0.03f * c_pos)) : 0.0f;
                        const float lca = (b ? j.lca_b_k1 : j.lca_r_k1) + (b ? j.lca_b_k2 : j.lca_r_k2) * rn;
                        const float lca_dy = lca * ry, lca_dx = lca * rx;
                        const uint8_t target_ch = b ? 2u : 0u;
                        const int rb_y_par = ctx.rb_ry[b], rb_x_par = ctx.rb_rx[b];

                        float S0 = 0.0f, Sx = 0.0f, Sy = 0.0f;
                        float Sxx = 0.0f, Sxy = 0.0f, Syy = 0.0f;
                        float T0 = 0.0f, Tx = 0.0f, Ty = 0.0f;
                        float s0_a = 0.0f, t0_a = 0.0f, s0_b = 0.0f, t0_b = 0.0f;
                        float dmin = std::numeric_limits<float>::infinity();
                        float dmax = -dmin;

                        for (int n = 0; n < j.N; ++n) {
                            const float fw = ctx.fw_arr[n];
                            if (fw <= 0.0f) continue;
                            const int fold_n = ((n + 1) >> 1) & 1;
                            const float mw_raw = ctx.unit_mw_arr[n] ? 1.0f : sample_half_c(motion[n].data());
                            const float mw = (j.is_virtual_nd ? 1.0f : mw_raw) * fw;
                            if (mw < 0.01f) continue;

                            const float dy = (ctx.has_flow_arr[n] ? 2.0f * sample_half_c(fy[n].data()) : 0.0f)
                                           + lca_dy + ctx.ois_arr[n][b * 2];
                            const float dx = (ctx.has_flow_arr[n] ? 2.0f * sample_half_c(fx[n].data()) : 0.0f)
                                           + lca_dx + ctx.ois_arr[n][b * 2 + 1];
                            const float yt = (float(Y + j.origin_y) + dy) - float(j.origin_y);
                            const float xt = (float(X + j.origin_x) + dx) - float(j.origin_x);
                            if (yt < -0.5f || yt > float(H) - 0.5f || xt < -0.5f || xt > float(W) - 0.5f) continue;

                            const float* f_ptr = frames[n].data();
                            const float sat_lo_n = ctx.sat_lo_arr[n], sat_ispan_n = ctx.sat_ispan_arr[n];
                            float inv_var_rel = 1.0f;
                            const bool use_rob = ctx.rob_arr[n] != 0;
                            float thr_wb = thr_base_wb;
                            if (ctx.is_aeb && !j.is_virtual_nd) {
                                const float v_n = ctx.rv_arr[n] + ctx.sh_arr[n] * c_pos;
                                if (v_ref > 1e-12f && v_n > 1e-12f) {
                                    inv_var_rel = clamp_f(v_ref / v_n, 0.02f, 32.0f);
                                }
                                if (use_rob) thr_wb = wb * (4.0f * std::sqrt(std::max(0.0f, v_n + j.q_chroma_var * nlt_sq)) + 0.03f * c_pos);
                            }
                            if (use_rob && chr_span > 0.0f && mw >= 0.72f * fw) {
                                thr_wb += 1.35f * chr_span * clamp_f((mw / fw - 0.72f) * (1.0f / 0.20f), 0.0f, 1.0f);
                            }

                            const int r_lo = std::max(0, int(std::floor(yt)) - (kRadC - 1));
                            const int r_hi = std::min(H - 1, int(std::floor(yt)) + kRadC);
                            const int c_lo = std::max(0, int(std::floor(xt)) - (kRadC - 1));
                            const int c_hi = std::min(W - 1, int(std::floor(xt)) + kRadC);
                            auto accum_rb = [&](int cc, float yy, float gy_src, float raw_v) {
                                const float xx = float(cc) - xt;
                                const float d_base = base_axx * xx * xx + 2.0f * base_axy * xx * yy + base_ayy * yy * yy;
                                if (d_base > kDlimC) return;
                                float st_raw = 1.0f;
                                if (raw_v > sat_lo_n) [[unlikely]] st_raw = v3_sat_taper_slow(raw_v, sat_lo_n, sat_ispan_n);
                                const float v = raw_v * wb;
                                const float gx_src = ((float(cc + j.origin_x) - dx) - float(j.origin_x)) * out_s_f;
                                const float g_ref = v3_sample_green_out(ctx, gy_src, gx_src);
                                float st_g = 1.0f;
                                if (g_ref > ctx.g_sat_lo) [[unlikely]] st_g = v3_sat_taper_slow(g_ref, ctx.g_sat_lo, ctx.g_sat_ispan);
                                const float dv = v - (beta_c * g_ref + g_off_c);
                                float rob = 1.0f;
                                if (use_rob && (g_gd < 0.82f * ctx.sat0 && raw_v < 0.82f * ctx.sat0)) {
                                    const float ad = std::fabs(dv - anc_diff);
                                    if (ad > thr_wb) { const float q = thr_wb / ad; rob = q * q * q; }
                                }
                                const float w_kern = weight_exp(0.5f * d_base * tight_mul) + 0.035f * weight_exp(0.5f * d_base);
                                const float w = mw * inv_var_rel * (st_raw * st_g) * rob * w_kern;
                                if (w <= 1e-12f) return;
                                S0 += w; Sx += w * xx; Sy += w * yy;
                                Sxx += w * xx * xx; Sxy += w * xx * yy; Syy += w * yy * yy;
                                T0 += w * dv; Tx += w * xx * dv; Ty += w * yy * dv;
                                if (fold_n == 0) { s0_a += w; t0_a += w * dv; }
                                else             { s0_b += w; t0_b += w * dv; }
                                dmin = std::min(dmin, dv);
                                dmax = std::max(dmax, dv);
                            };
                            if (rb_y_par >= 0) {
                                int rr_start = r_lo;
                                if ((rr_start & 1) != rb_y_par) ++rr_start;
                                int cc_start = c_lo;
                                if ((cc_start & 1) != rb_x_par) ++cc_start;
                                for (int rr = rr_start; rr <= r_hi; rr += 2) {
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    const float yy = float(rr) - yt;
                                    const float gy_src = ((float(rr + j.origin_y) - dy) - float(j.origin_y)) * out_s_f;
                                    for (int cc = cc_start; cc <= c_hi; cc += 2) accum_rb(cc, yy, gy_src, f_row[cc]);
                                }
                            } else {
                                for (int rr = r_lo; rr <= r_hi; ++rr) {
                                    const uint8_t* rcfa = cfa2[rr & 1];
                                    const float* f_row = f_ptr + size_t(rr) * W;
                                    const float yy = float(rr) - yt;
                                    const float gy_src = ((float(rr + j.origin_y) - dy) - float(j.origin_y)) * out_s_f;
                                    for (int cc = c_lo; cc <= c_hi; ++cc) {
                                        if (rcfa[cc & 1] == target_ch) accum_rb(cc, yy, gy_src, f_row[cc]);
                                    }
                                }
                            }
                        }

                        const float diff = v3_finalize_chroma_site(
                            ctx, S0, Sx, Sy, Sxx, Sxy, Syy, T0, Tx, Ty,
                            s0_a, t0_a, s0_b, t0_b, dmin, dmax,
                            area_c_norm, anc_diff, g_here, anchor_raw,
                            pil_a_ch[b], pil_b_ch[b], has_pil_ch[b]);
                        (b ? ctx.blue : ctx.red)[size_t(Y) * W + X] = diff;
                    }
                    if (ctx.emit_gc2s_pilots && has_pil_ch[0] && has_pil_ch[1]) {
                        const size_t idx_c = size_t(Y) * W + X;
                        ctx.pilA_1x[idx_c] = heraw_gc2s::pack_f16x2(pil_a_ch[0], pil_a_ch[1]);
                        ctx.pilB_1x[idx_c] = heraw_gc2s::pack_f16x2(pil_b_ch[0], pil_b_ch[1]);
                    }
                }
            }
        }
    }, 16);
}

} // namespace heraw_bayer_stage45
