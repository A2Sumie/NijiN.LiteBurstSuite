#!/usr/bin/env python3
"""Compile GLSL 450 compute shaders via glslc into heraw_gpu_spirv.hpp (SPIR-V 1.0)."""

import subprocess
import struct
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_HPP = ROOT.parent / "heraw_gpu_spirv.hpp"
GLSLC = shutil.which("glslc")
GLSLANG = shutil.which("glslangValidator") or shutil.which("glslang")
SPIRV_VAL = shutil.which("spirv-val")

COMMON = r"""#version 450
float fast_exp_neg(float x) {
    return exp(-clamp(x, 0.0, 40.0));
}
"""

SHADERS = {}

SHADERS["k_zero"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer B0 { float dst[]; };
layout(push_constant) uniform PC { uint count; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.count) dst[i] = 0.0;
}
"""

SHADERS["k_green_accum"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float frame_n[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flow_mw[]; };
layout(set = 0, binding = 2) readonly buffer B2 { vec4 icov_guide[]; };
layout(set = 0, binding = 3) buffer B3 { float acc_gv[]; };
layout(set = 0, binding = 4) buffer B4 { float acc_gw[]; };
layout(set = 0, binding = 5) buffer B5 { float acc_w2[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, Ew, is_frame0, use_rob, is_xtrans;
    uint cfa0, cfa1, cfa2;
    float pg_sig0_sq, pg_gain, frame_w_scale;
    int origin_y, origin_x;
    float q_luma_var, q_nlt_s0, q_nlt_s1, q_nlt_s2;
} pc;

uint cfa_at(int r, int c) {
    int idx = (r % 6) * 6 + (c % 6);
    uint w = (idx < 16) ? pc.cfa0 : ((idx < 32) ? pc.cfa1 : pc.cfa2);
    return (w >> uint((idx & 15) * 2)) & 3u;
}

vec4 sample_flow_mw(float y, float x) {
    y = clamp(y, 0.0, float(pc.Hh - 1));
    x = clamp(x, 0.0, float(pc.Wh - 1));
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1 = min(y0 + 1, pc.Hh - 1), x1 = min(x0 + 1, pc.Wh - 1);
    float fy = y - float(y0), fx = x - float(x0);
    vec4 v00 = flow_mw[y0 * pc.Wh + x0];
    vec4 v01 = flow_mw[y0 * pc.Wh + x1];
    vec4 v10 = flow_mw[y1 * pc.Wh + x0];
    vec4 v11 = flow_mw[y1 * pc.Wh + x1];
    return mix(mix(v00, v01, fx), mix(v10, v11, fx), fy);
}

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (X >= pc.W1 || Y >= pc.H1) return;

    float yh = 0.5 * float(Y) + 0.125;
    float xh = 0.5 * float(X) + 0.125;
    int yh_i = clamp(int(yh + 0.5), 0, pc.Hh - 1);
    int xh_i = clamp(int(xh + 0.5), 0, pc.Wh - 1);
    int h_idx = yh_i * pc.Wh + xh_i;

    vec4 fm = sample_flow_mw(yh, xh);
    float mw = fm.z * pc.frame_w_scale;
    if (mw < 0.02) return;

    float dy1 = (pc.is_frame0 != 0) ? 0.0 : (2.0 * fm.x);
    float dx1 = (pc.is_frame0 != 0) ? 0.0 : (2.0 * fm.y);
    precise float yt0 = (float(Y + pc.origin_y) + dy1) - float(pc.origin_y);
    precise float xt0 = (float(X + pc.origin_x) + dx1) - float(pc.origin_x);
    if (yt0 < -0.5 || yt0 > float(pc.H1) - 0.5 || xt0 < -0.5 || xt0 > float(pc.W1) - 0.5) return;

    vec4 icg = icov_guide[h_idx];
    float axx = icg.x, axy = icg.y, ayy = icg.z, anchor = icg.w;
    float a_pos = max(0.0, anchor);
    float ax_cl = min(1.0, a_pos);
    float qv = pc.q_luma_var * max(0.0, pc.q_nlt_s0 + ax_cl * (pc.q_nlt_s1 + ax_cl * pc.q_nlt_s2));
    float thr = 3.5 * sqrt(pc.pg_sig0_sq + pc.pg_gain * a_pos + qv) + 0.008;

    float ws0 = 0.0, ws1 = 0.0, ws2 = 0.0, ws3 = 0.0;
    float vs0 = 0.0, vs1 = 0.0, vs2 = 0.0, vs3 = 0.0;
    float w2_0 = 0.0;

    int rb = int(floor(yt0));
    int cb = int(floor(xt0));
    int g_col0 = (cfa_at(0, 0) == 1u) ? 0 : 1;
    int g_col1 = (cfa_at(1, 0) == 1u) ? 0 : 1;
    for (int rr = rb - 1; rr <= rb + 2; ++rr) {
        int r_cl = clamp(rr, 0, pc.H1 - 1);
        float dy_0 = float(rr) - yt0;
        float dy_1 = dy_0 - 0.5;
        int cc_start = cb - 1;
        int cc_step = 1;
        if (pc.is_xtrans == 0) {
            int par = ((r_cl & 1) == 0) ? g_col0 : g_col1;
            if ((cc_start & 1) != par) ++cc_start;
            cc_step = 2;
        }
        for (int cc = cc_start; cc <= cb + 2; cc += cc_step) {
            if (cc < 0 || cc >= pc.W1) continue;
            if (pc.is_xtrans != 0 && cfa_at(r_cl, cc) != 1u) continue;
            float val = frame_n[r_cl * pc.W1 + cc];
            float rob = mw;
            if (pc.use_rob != 0) {
                float ad = abs(val - anchor);
                if (ad > thr) { float q = thr / ad; rob *= q * q * q; }
            }
            float dx_0 = float(cc) - xt0;
            float dx_1 = dx_0 - 0.5;

            float d00 = axx * dx_0 * dx_0 + 2.0 * axy * dx_0 * dy_0 + ayy * dy_0 * dy_0;
            float d01 = axx * dx_1 * dx_1 + 2.0 * axy * dx_1 * dy_0 + ayy * dy_0 * dy_0;
            float d10 = axx * dx_0 * dx_0 + 2.0 * axy * dx_0 * dy_1 + ayy * dy_1 * dy_1;
            float d11 = axx * dx_1 * dx_1 + 2.0 * axy * dx_1 * dy_1 + ayy * dy_1 * dy_1;

            if (d00 <= 6.5) { float w = rob * fast_exp_neg(0.5 * d00); ws0 += w; vs0 += w * val; w2_0 += w * w; }
            if (d01 <= 6.5) { float w = rob * fast_exp_neg(0.5 * d01); ws1 += w; vs1 += w * val; }
            if (d10 <= 6.5) { float w = rob * fast_exp_neg(0.5 * d10); ws2 += w; vs2 += w * val; }
            if (d11 <= 6.5) { float w = rob * fast_exp_neg(0.5 * d11); ws3 += w; vs3 += w * val; }
        }
    }

    int W2 = pc.W1 * 2;
    int r2_0 = (2 * Y) * W2 + (2 * X);
    int r2_1 = r2_0 + W2;
    acc_gv[r2_0]     += vs0; acc_gw[r2_0]     += ws0;
    acc_gv[r2_0 + 1] += vs1; acc_gw[r2_0 + 1] += ws1;
    acc_gv[r2_1]     += vs2; acc_gw[r2_1]     += ws2;
    acc_gv[r2_1 + 1] += vs3; acc_gw[r2_1 + 1] += ws3;

    if (((Y | X) & 3) == 0) {
        acc_w2[(Y >> 2) * pc.Ew + (X >> 2)] += w2_0;
    }
}
"""

SHADERS["k_green_final"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float acc_gv[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float acc_gw[]; };
layout(set = 0, binding = 2) buffer B2 { float acc_w2[]; };
layout(set = 0, binding = 3) readonly buffer B3 { vec4 icov_guide[]; };
layout(set = 0, binding = 4) readonly buffer B4 { float g0_ha_1x[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float g_sr2x[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, Ew;
} pc;

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (X >= pc.W1 || Y >= pc.H1) return;

    int yh_i = clamp(int(0.5 * float(Y) + 0.625), 0, pc.Hh - 1);
    int xh_i = clamp(int(0.5 * float(X) + 0.625), 0, pc.Wh - 1);
    vec4 icg = icov_guide[yh_i * pc.Wh + xh_i];
    // Note: icg.w stores g_guide, and sign/fract or separate? Wait: anchor is icg.w!

    int W2 = pc.W1 * 2;
    int r2_0 = (2 * Y) * W2 + (2 * X);
    int r2_1 = r2_0 + W2;

    float w0 = acc_gw[r2_0],     v0 = acc_gv[r2_0];
    float w1 = acc_gw[r2_0 + 1], v1 = acc_gv[r2_0 + 1];
    float w2 = acc_gw[r2_1],     v2 = acc_gv[r2_1];
    float w3 = acc_gw[r2_1 + 1], v3 = acc_gv[r2_1 + 1];

    float anchor = icg.w;
    float g0 = (w0 > 1e-8) ? (v0 / w0) : anchor;
    float g1 = (w1 > 1e-8) ? (v1 / w1) : anchor;
    float g2 = (w2 > 1e-8) ? (v2 / w2) : anchor;
    float g3 = (w3 > 1e-8) ? (v3 / w3) : anchor;

    // Smooth single-frame Hamilton-Adams directional detail recovery when multi-frame weight collapses (w -> 1)
    // OR when tripod/low-phase bursts lack Green photodiode coverage on R/B subpixel sites (phase_def)
    float w_avg = 0.25 * (w0 + w1 + w2 + w3);
    float phase_def = clamp((0.72 - min(w0, w3) / max(max(w1, w2), 1e-6)) / 0.28, 0.0, 0.48);
    float alpha_ha = max(clamp((2.3 - w_avg) / 1.35, 0.0, 0.88), phase_def);
    if (alpha_ha > 1e-3) {
        int Xp = min(X + 1, pc.W1 - 1);
        int Yp = min(Y + 1, pc.H1 - 1);
        float h00 = g0_ha_1x[Y  * pc.W1 + X];
        float h01 = g0_ha_1x[Y  * pc.W1 + Xp];
        float h10 = g0_ha_1x[Yp * pc.W1 + X];
        float h11 = g0_ha_1x[Yp * pc.W1 + Xp];

        float d_nw = abs(h00 - h11);
        float d_ne = abs(h01 - h10);
        float w_nw = 1.0 / (d_nw + 0.002);
        float w_ne = 1.0 / (d_ne + 0.002);
        float diag = (w_nw * 0.5 * (h00 + h11) + w_ne * 0.5 * (h01 + h10)) / (w_nw + w_ne);

        g0 = mix(g0, h00, alpha_ha);
        g1 = mix(g1, 0.5 * (h00 + h01), alpha_ha);
        g2 = mix(g2, 0.5 * (h00 + h10), alpha_ha);
        g3 = mix(g3, diag, alpha_ha);
    }

    g_sr2x[r2_0]     = g0;
    g_sr2x[r2_0 + 1] = g1;
    g_sr2x[r2_1]     = g2;
    g_sr2x[r2_1 + 1] = g3;

    if (((Y | X) & 3) == 0) {
        int ei = (Y >> 2) * pc.Ew + (X >> 2);
        float w2_0 = acc_w2[ei];
        acc_w2[ei] = (w0 > 1e-8) ? (w2_0 / (w0 * w0)) : -1.0;
    }
}
"""

SHADERS["k_chroma_accum"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float frame_n[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flow_mw[]; };
layout(set = 0, binding = 2) readonly buffer B2 { vec4 icov_guide[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float g_sr2x[]; };
layout(set = 0, binding = 4) readonly buffer B4 { float c_anc_1x[]; };
layout(set = 0, binding = 5) buffer B5 { vec4 acc_chroma[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, is_frame0, use_rob, is_xtrans;
    uint cfa0, cfa1, cfa2;
    float pg_sig0_sq, pg_gain, wb_r, wb_b;
    float lca_r_k1, lca_r_k2, lca_b_k1, lca_b_k2;
    float ois_dr_y, ois_dr_x, ois_db_y, ois_db_x;
    int full_H1, full_W1, origin_y, origin_x;
    float q_chroma_var, q_nlt_s0, q_nlt_s1, q_nlt_s2;
} pc;

uint cfa_at_c(int r, int c) {
    int idx = (r % 6) * 6 + (c % 6);
    uint w = (idx < 16) ? pc.cfa0 : ((idx < 32) ? pc.cfa1 : pc.cfa2);
    return (w >> uint((idx & 15) * 2)) & 3u;
}

float chroma_anchor(int y, int x, uint ch) {
    float sum = 0.0, weights = 0.0;
    for (int r = max(0, y - 3); r <= min(pc.H1 - 1, y + 3); ++r)
        for (int c = max(0, x - 3); c <= min(pc.W1 - 1, x + 3); ++c) {
            if (cfa_at_c(r, c) != ch) continue;
            float w = 1.0 / (0.25 + float((r-y)*(r-y) + (c-x)*(c-x)));
            sum += w * c_anc_1x[r * pc.W1 + c];
            weights += w;
        }
    return sum / max(weights, 1e-12);
}

vec4 sample_flow_mw(float y, float x) {
    y = clamp(y, 0.0, float(pc.Hh - 1));
    x = clamp(x, 0.0, float(pc.Wh - 1));
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1 = min(y0 + 1, pc.Hh - 1), x1 = min(x0 + 1, pc.Wh - 1);
    float fy = y - float(y0), fx = x - float(x0);
    return mix(mix(flow_mw[y0 * pc.Wh + x0], flow_mw[y0 * pc.Wh + x1], fx),
               mix(flow_mw[y1 * pc.Wh + x0], flow_mw[y1 * pc.Wh + x1], fx), fy);
}

float bilerp_g2x(float y, float x) {
    int H2 = pc.H1 * 2, W2 = pc.W1 * 2;
    y = clamp(y, 0.0, float(H2 - 1));
    x = clamp(x, 0.0, float(W2 - 1));
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1 = min(y0 + 1, H2 - 1), x1 = min(x0 + 1, W2 - 1);
    float fy = y - float(y0), fx = x - float(x0);
    return mix(mix(g_sr2x[y0 * W2 + x0], g_sr2x[y0 * W2 + x1], fx),
               mix(g_sr2x[y1 * W2 + x0], g_sr2x[y1 * W2 + x1], fx), fy);
}

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (X >= pc.W1 || Y >= pc.H1) return;

    vec2 add_r = vec2(0.0);
    vec2 add_b = vec2(0.0);

    for (int is_b = 0; is_b < 2; ++is_b) {
        int r2 = 2 * Y + is_b;
        int c2 = 2 * X + is_b;
        float y1_ref = 0.5 * float(r2);
        float x1_ref = 0.5 * float(c2);
        float yh = 0.25 * float(r2);
        float xh = 0.25 * float(c2);

        vec4 fm = sample_flow_mw(yh, xh);
        float mw = fm.z;
        if (mw < 0.02) continue;

        float dy1 = (pc.is_frame0 != 0) ? 0.0 : (2.0 * fm.x);
        float dx1 = (pc.is_frame0 != 0) ? 0.0 : (2.0 * fm.y);

        float cy = 0.5 * float(pc.full_H1), cx = 0.5 * float(pc.full_W1);
        float inv_rmax = 1.0 / max(1.0, max(cy, cx));
        float ry = (y1_ref + float(pc.origin_y)) - cy;
        float rx = (x1_ref + float(pc.origin_x)) - cx;
        float ry_n = ry * inv_rmax;
        float rx_n = rx * inv_rmax;
        float r2_n = rx_n * rx_n + ry_n * ry_n;
        float k1 = (is_b != 0) ? pc.lca_b_k1 : pc.lca_r_k1;
        float k2 = (is_b != 0) ? pc.lca_b_k2 : pc.lca_r_k2;
        float lca_s = k1 + k2 * r2_n;
        float ody = (is_b != 0) ? pc.ois_db_y : pc.ois_dr_y;
        float odx = (is_b != 0) ? pc.ois_db_x : pc.ois_dr_x;

        float tot_dy = dy1 + lca_s * ry + ody;
        float tot_dx = dx1 + lca_s * rx + odx;
        precise float yt = ((y1_ref + float(pc.origin_y)) + tot_dy) - float(pc.origin_y);
        precise float xt = ((x1_ref + float(pc.origin_x)) + tot_dx) - float(pc.origin_x);
        if (yt < 0.0 || yt > float(pc.H1 - 1) || xt < 0.0 || xt > float(pc.W1 - 1)) continue;

        int yh_i = clamp(int(yh + 0.5), 0, pc.Hh - 1);
        int xh_i = clamp(int(xh + 0.5), 0, pc.Wh - 1);
        vec4 icg = icov_guide[yh_i * pc.Wh + xh_i];
        float axx = 0.60 * icg.x, axy = 0.60 * icg.y, ayy = 0.60 * icg.z;

        int r1_anc = clamp(2 * yh_i + is_b, 0, pc.H1 - 1);
        int c1_anc = clamp(2 * xh_i + is_b, 0, pc.W1 - 1);
        float c_anc = chroma_anchor(r1_anc, c1_anc, is_b != 0 ? 2u : 0u);
        float c_pos = max(0.0, max(c_anc, icg.w));
        float cx_cl = min(1.0, c_pos);
        float qvc = pc.q_chroma_var * max(0.0, pc.q_nlt_s0 + cx_cl * (pc.q_nlt_s1 + cx_cl * pc.q_nlt_s2));
        float thr = 4.0 * sqrt(pc.pg_sig0_sq + pc.pg_gain * c_pos + qvc) + 0.01;
        float wb = (is_b != 0) ? pc.wb_b : pc.wb_r;

        float d_sum = 0.0, w_sum = 0.0;
        if (pc.is_xtrans == 0) {
            uint want_ch = (is_b != 0) ? 2u : 0u;
            int rb_ry = 0, rb_rx = 0;
            for (int dy_b = 0; dy_b < 2; ++dy_b)
                for (int dx_b = 0; dx_b < 2; ++dx_b)
                    if (cfa_at_c(dy_b, dx_b) == want_ch) { rb_ry = dy_b; rb_rx = dx_b; }
            int qyc = int(floor((yt - float(rb_ry)) * 0.5));
            int qxc = int(floor((xt - float(rb_rx)) * 0.5));
            for (int dq_y = 0; dq_y <= 1; ++dq_y) {
                int rr = clamp(2 * (qyc + dq_y) + rb_ry, rb_ry, pc.H1 - 2 + rb_ry);
                float dy = float(rr) - yt;
                for (int dq_x = 0; dq_x <= 1; ++dq_x) {
                    int cc = clamp(2 * (qxc + dq_x) + rb_rx, rb_rx, pc.W1 - 2 + rb_rx);
                    float dx = float(cc) - xt;
                    float d2 = axx * dx * dx + 2.0 * axy * dx * dy + ayy * dy * dy;
                    if (d2 > 7.5) continue;

                    float c_val = frame_n[rr * pc.W1 + cc] * wb;
                    float g_at_q = bilerp_g2x(
                        2.0 * ((float(rr + pc.origin_y) - tot_dy) - float(pc.origin_y)),
                        2.0 * ((float(cc + pc.origin_x) - tot_dx) - float(pc.origin_x)));
                    float diff_cg = c_val - g_at_q;

                    float rob = 1.0;
                    if (pc.use_rob != 0) {
                        float ad = abs(c_val - c_anc * wb);
                        float tw = thr * wb;
                        if (ad > tw) { float q = tw / ad; rob = q * q * q; }
                    }
                    float w = mw * rob * fast_exp_neg(0.5 * d2);
                    w_sum += w;
                    d_sum += w * diff_cg;
                }
            }
        } else {
            uint want_ch = (is_b != 0) ? 2u : 0u;
            int rb = int(floor(yt)), cb = int(floor(xt));
            for (int rr = rb - 2; rr <= rb + 3; ++rr) {
                if (rr < 0 || rr >= pc.H1) continue;
                float dy = float(rr) - yt;
                for (int cc = cb - 2; cc <= cb + 3; ++cc) {
                    if (cc < 0 || cc >= pc.W1) continue;
                    if (cfa_at_c(rr, cc) != want_ch) continue;
                    float dx = float(cc) - xt;
                    float d2 = 0.55 * (axx * dx * dx + 2.0 * axy * dx * dy + ayy * dy * dy);
                    if (d2 > 9.5) continue;

                    float c_val = frame_n[rr * pc.W1 + cc] * wb;
                    float g_at_q = bilerp_g2x(
                        2.0 * ((float(rr + pc.origin_y) - tot_dy) - float(pc.origin_y)),
                        2.0 * ((float(cc + pc.origin_x) - tot_dx) - float(pc.origin_x)));
                    float diff_cg = c_val - g_at_q;

                    float rob = 1.0;
                    if (pc.use_rob != 0) {
                        float ad = abs(c_val - c_anc * wb);
                        float tw = thr * wb;
                        if (ad > tw) { float q = tw / ad; rob = q * q * q; }
                    }
                    float w = mw * rob * fast_exp_neg(0.5 * d2);
                    w_sum += w;
                    d_sum += w * diff_cg;
                }
            }
        }
        if (is_b == 0) add_r = vec2(d_sum, w_sum);
        else           add_b = vec2(d_sum, w_sum);
    }

    int q_idx = Y * pc.W1 + X;
    acc_chroma[q_idx] += vec4(add_r, add_b);
}
"""

SHADERS["k_chroma_final"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { vec4 acc_chroma[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float g_sr2x[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float c_anc_1x[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float dR_1x[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float dB_1x[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh;
    float wb_r, wb_b, hl_start, hl_span;
    uint cfa0, cfa1, cfa2;
    int is_xtrans;
} pc;

uint cfa_at_c(int r, int c) {
    int idx = (r % 6) * 6 + (c % 6);
    uint w = (idx < 16) ? pc.cfa0 : ((idx < 32) ? pc.cfa1 : pc.cfa2);
    return (w >> uint((idx & 15) * 2)) & 3u;
}

float chroma_anchor(int y, int x, uint ch) {
    float sum = 0.0, weights = 0.0;
    for (int r = max(0, y - 3); r <= min(pc.H1 - 1, y + 3); ++r)
        for (int c = max(0, x - 3); c <= min(pc.W1 - 1, x + 3); ++c) {
            if (cfa_at_c(r, c) != ch) continue;
            float w = 1.0 / (0.25 + float((r-y)*(r-y) + (c-x)*(c-x)));
            sum += w * c_anc_1x[r * pc.W1 + c];
            weights += w;
        }
    return sum / max(weights, 1e-12);
}

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (X >= pc.W1 || Y >= pc.H1) return;

    int W2 = pc.W1 * 2;
    int q_idx = Y * pc.W1 + X;
    vec4 ac = acc_chroma[q_idx];

    for (int is_b = 0; is_b < 2; ++is_b) {
        int r2 = 2 * Y + is_b;
        int c2 = 2 * X + is_b;
        int yh_i = clamp(int(0.25 * float(r2) + 0.5), 0, pc.Hh - 1);
        int xh_i = clamp(int(0.25 * float(c2) + 0.5), 0, pc.Wh - 1);
        int r1_anc = clamp(2 * yh_i + is_b, 0, pc.H1 - 1);
        int c1_anc = clamp(2 * xh_i + is_b, 0, pc.W1 - 1);
        float c_anc = chroma_anchor(r1_anc, c1_anc, is_b != 0 ? 2u : 0u);
        float wb = (is_b != 0) ? pc.wb_b : pc.wb_r;
        float g_here = g_sr2x[r2 * W2 + c2];

        float d_sum = (is_b == 0) ? ac.x : ac.z;
        float w_sum = (is_b == 0) ? ac.y : ac.w;
        float dv = (w_sum > 1e-8) ? (d_sum / w_sum) : (c_anc * wb - g_here);

        float hl_peak = max(g_here, c_anc);
        if (hl_peak > pc.hl_start) {
            float t = clamp((hl_peak - pc.hl_start) / pc.hl_span, 0.0, 1.0);
            dv *= (1.0 - t) * (1.0 - t);
        }
        if (is_b == 0) dR_1x[q_idx] = dv;
        else           dB_1x[q_idx] = dv;
    }
}
"""

SHADERS["k_gat_fwd"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float g_sr2x[]; };
layout(set = 0, binding = 1) writeonly buffer B1 { float z_gat[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float pyr0[]; };

layout(push_constant) uniform PC {
    uint count;
    float ped, g_eff, gat_c, sqrt_c;
} pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    float x = max(0.0, g_sr2x[i] + pc.ped);
    float zv = (2.0 * x) / (sqrt(pc.g_eff * x + pc.gat_c) + pc.sqrt_c);
    z_gat[i] = zv;
    pyr0[i]  = zv;
}
"""

SHADERS["k_box_down2x"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float src[]; };
layout(set = 0, binding = 1) writeonly buffer B1 { float dst[]; };
layout(push_constant) uniform PC { int Hs, Ws, Hd, Wd; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.Wd || r >= pc.Hd) return;
    int r0 = 2 * r, c0 = 2 * c;
    dst[r * pc.Wd + c] = 0.25 * (
        src[r0 * pc.Ws + c0] + src[r0 * pc.Ws + c0 + 1] +
        src[(r0 + 1) * pc.Ws + c0] + src[(r0 + 1) * pc.Ws + c0 + 1]
    );
}
"""

SHADERS["k_dct_wiener"] = COMMON + r"""
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float src_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float guide_in[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float snr_boost[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float dst_out[]; };

layout(push_constant) uniform PC {
    int H, W, Hh, Wh, is_wiener, scale_mul;
    float sigma;
    int roi_y0, roi_x0, roi_y1, roi_x1;
} pc;

// Cooperative 14-block x 8-lane zero-bank-conflict tile covering 20x10 output pixels (two 10x10 ROI subtiles).
// Total shared memory = 10,868 B (fits 3 workgroups = 384 threads on 32 KB Apple GPU, up to 9 on desktop GPUs).
shared float s_src[24][35];
shared float s_gde[24][35];
shared float s_work[14][8][9];
shared float s_bw[14];
shared int   s_rx[14];

void dct8_fwd_1d(inout float p0, inout float p1, inout float p2, inout float p3,
                 inout float p4, inout float p5, inout float p6, inout float p7) {
    const float c1 = 0.4903926402, c2 = 0.4619397663, c3 = 0.4157348062, c4 = 0.3535533906;
    const float c5 = 0.2777851165, c6 = 0.1913417162, c7 = 0.0975451610;
    float s0 = p0 + p7, d7 = p0 - p7;
    float s1 = p1 + p6, d6 = p1 - p6;
    float s2 = p2 + p5, d5 = p2 - p5;
    float s3 = p3 + p4, d4 = p3 - p4;
    float e0 = s0 + s3, e3 = s0 - s3;
    float e1 = s1 + s2, e2 = s1 - s2;
    p0 = (e0 + e1) * c4;
    p4 = (e0 - e1) * c4;
    p2 = e3 * c2 + e2 * c6;
    p6 = e3 * c6 - e2 * c2;
    p1 = d7 * c1 + d6 * c3 + d5 * c5 + d4 * c7;
    p3 = d7 * c3 - d6 * c7 - d5 * c1 - d4 * c5;
    p5 = d7 * c5 - d6 * c1 + d5 * c7 + d4 * c3;
    p7 = d7 * c7 - d6 * c5 + d5 * c3 - d4 * c1;
}

void dct8_inv_1d(inout float p0, inout float p1, inout float p2, inout float p3,
                 inout float p4, inout float p5, inout float p6, inout float p7) {
    const float c1 = 0.4903926402, c2 = 0.4619397663, c3 = 0.4157348062, c4 = 0.3535533906;
    const float c5 = 0.2777851165, c6 = 0.1913417162, c7 = 0.0975451610;
    float e0 = (p0 + p4) * c4;
    float e1 = (p0 - p4) * c4;
    float e3 = p2 * c2 + p6 * c6;
    float e2 = p2 * c6 - p6 * c2;
    float s0 = e0 + e3, s3 = e0 - e3;
    float s1 = e1 + e2, s2 = e1 - e2;
    float d7 = p1 * c1 + p3 * c3 + p5 * c5 + p7 * c7;
    float d6 = p1 * c3 - p3 * c7 - p5 * c1 - p7 * c5;
    float d5 = p1 * c5 - p3 * c1 + p5 * c7 + p7 * c3;
    float d4 = p1 * c7 - p3 * c5 + p5 * c3 - p7 * c1;
    p0 = s0 + d7; p7 = s0 - d7;
    p1 = s1 + d6; p6 = s1 - d6;
    p2 = s2 + d5; p5 = s2 - d5;
    p3 = s3 + d4; p4 = s3 - d4;
}

void main() {
    int tid = int(gl_LocalInvocationID.x);
    int b_slot = tid >> 3;
    int lane = tid & 7;
    int out_x0 = int(gl_WorkGroupID.x) * 20;
    int out_y0 = int(gl_WorkGroupID.y) * 10;

    bool skip0 = (pc.roi_y1 > 0) && (out_y0 + 10 <= pc.roi_y0 || out_y0 >= pc.roi_y1 ||
                                     out_x0 + 10 <= pc.roi_x0 || out_x0 >= pc.roi_x1);
    bool skip1 = (out_x0 + 10 >= pc.W) ||
                 ((pc.roi_y1 > 0) && (out_y0 + 10 <= pc.roi_y0 || out_y0 >= pc.roi_y1 ||
                                      out_x0 + 20 <= pc.roi_x0 || out_x0 + 10 >= pc.roi_x1));
    if (skip0 && skip1) {
        for (int k = tid; k < 200; k += 128) {
            int y = out_y0 + k / 20, x = out_x0 + k % 20;
            if (y < pc.H && x < pc.W) dst_out[y * pc.W + x] = src_in[y * pc.W + x];
        }
        return;
    }

    for (int k = tid; k < 24 * 34; k += 128) {
        int sy = k / 34, sx = k % 34;
        int gy = clamp(out_y0 - 7 + sy, 0, pc.H - 1);
        int gx = clamp(out_x0 - 7 + sx, 0, pc.W - 1);
        int gi = gy * pc.W + gx;
        s_src[sy][sx] = src_in[gi];
        if (pc.is_wiener != 0) s_gde[sy][sx] = guide_in[gi];
    }
    int bc = out_x0 - 6 + 2 * b_slot;
    if ((pc.W & 1) != 0 && bc == pc.W - 7) bc = pc.W - 8;
    if (tid < 14) {
        int bc_t = out_x0 - 6 + 2 * tid;
        if ((pc.W & 1) != 0 && bc_t == pc.W - 7) bc_t = pc.W - 8;
        s_rx[tid] = bc_t - out_x0;
    }
    barrier();

    bool active_x = (b_slot < 14) && (bc >= 0 && bc <= pc.W - 8);
    int sx0 = bc - (out_x0 - 7);
    int ch = active_x ? clamp(((bc + 4) * pc.scale_mul) >> 2, 0, pc.Wh - 1) : 0;

    float acc0 = 0.0, wgt0 = 0.0, acc1 = 0.0, wgt1 = 0.0;
    int oy0 = tid / 20, ox0 = tid % 20;
    int k1 = tid + 128;
    int oy1 = k1 / 20, ox1 = k1 % 20;

    for (int by = 0; by < 9; ++by) {
        int br = out_y0 - 6 + 2 * by;
        if ((pc.H & 1) != 0 && br == pc.H - 7) br = pc.H - 8;
        if (br < 0) continue;
        int ry = br - out_y0;
        if (br > pc.H - 8 || ry >= 10) break;

        int sy0 = br - (out_y0 - 7);
        float sig = 0.0;
        if (active_x) {
            int rh = clamp(((br + 4) * pc.scale_mul) >> 2, 0, pc.Hh - 1);
            sig = pc.sigma * snr_boost[rh * pc.Wh + ch];
        }

        if (pc.is_wiener == 0) {
            if (active_x) {
                int r = sy0 + lane;
                float p0 = s_src[r][sx0 + 0], p1 = s_src[r][sx0 + 1], p2 = s_src[r][sx0 + 2], p3 = s_src[r][sx0 + 3];
                float p4 = s_src[r][sx0 + 4], p5 = s_src[r][sx0 + 5], p6 = s_src[r][sx0 + 6], p7 = s_src[r][sx0 + 7];
                dct8_fwd_1d(p0, p1, p2, p3, p4, p5, p6, p7);
                s_work[b_slot][lane][0] = p0; s_work[b_slot][lane][1] = p1;
                s_work[b_slot][lane][2] = p2; s_work[b_slot][lane][3] = p3;
                s_work[b_slot][lane][4] = p4; s_work[b_slot][lane][5] = p5;
                s_work[b_slot][lane][6] = p6; s_work[b_slot][lane][7] = p7;
            }
            barrier();
            float q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0, q4 = 0.0, q5 = 0.0, q6 = 0.0, q7 = 0.0;
            int nz = 0;
            if (active_x) {
                q0 = s_work[b_slot][0][lane]; q1 = s_work[b_slot][1][lane];
                q2 = s_work[b_slot][2][lane]; q3 = s_work[b_slot][3][lane];
                q4 = s_work[b_slot][4][lane]; q5 = s_work[b_slot][5][lane];
                q6 = s_work[b_slot][6][lane]; q7 = s_work[b_slot][7][lane];
                dct8_fwd_1d(q0, q1, q2, q3, q4, q5, q6, q7);
                float thr = 3.10 * sig;
                if (lane == 0) nz = 1;
                else if (abs(q0) < thr) q0 = 0.0; else ++nz;
                if (abs(q1) < thr) q1 = 0.0; else ++nz;
                if (abs(q2) < thr) q2 = 0.0; else ++nz;
                if (abs(q3) < thr) q3 = 0.0; else ++nz;
                if (abs(q4) < thr) q4 = 0.0; else ++nz;
                if (abs(q5) < thr) q5 = 0.0; else ++nz;
                if (abs(q6) < thr) q6 = 0.0; else ++nz;
                if (abs(q7) < thr) q7 = 0.0; else ++nz;
                dct8_inv_1d(q0, q1, q2, q3, q4, q5, q6, q7);
            }
            barrier();
            if (active_x) {
                s_work[b_slot][0][lane] = q0; s_work[b_slot][1][lane] = q1;
                s_work[b_slot][2][lane] = q2; s_work[b_slot][3][lane] = q3;
                s_work[b_slot][4][lane] = q4; s_work[b_slot][5][lane] = q5;
                s_work[b_slot][6][lane] = q6; s_work[b_slot][7][lane] = q7;
                s_work[b_slot][lane][8] = float(nz);
            }
            barrier();
            if (active_x) {
                float tot_nz = s_work[b_slot][0][8] + s_work[b_slot][1][8] + s_work[b_slot][2][8] + s_work[b_slot][3][8]
                             + s_work[b_slot][4][8] + s_work[b_slot][5][8] + s_work[b_slot][6][8] + s_work[b_slot][7][8];
                float bw = 1.0 / tot_nz;
                float p0 = s_work[b_slot][lane][0], p1 = s_work[b_slot][lane][1];
                float p2 = s_work[b_slot][lane][2], p3 = s_work[b_slot][lane][3];
                float p4 = s_work[b_slot][lane][4], p5 = s_work[b_slot][lane][5];
                float p6 = s_work[b_slot][lane][6], p7 = s_work[b_slot][lane][7];
                dct8_inv_1d(p0, p1, p2, p3, p4, p5, p6, p7);
                s_work[b_slot][lane][0] = bw * p0; s_work[b_slot][lane][1] = bw * p1;
                s_work[b_slot][lane][2] = bw * p2; s_work[b_slot][lane][3] = bw * p3;
                s_work[b_slot][lane][4] = bw * p4; s_work[b_slot][lane][5] = bw * p5;
                s_work[b_slot][lane][6] = bw * p6; s_work[b_slot][lane][7] = bw * p7;
                if (lane == 0) s_bw[b_slot] = bw;
            } else if (b_slot < 14 && lane == 0) {
                s_bw[b_slot] = 0.0;
            }
            barrier();
        } else {
            if (active_x) {
                int r = sy0 + lane;
                float p0 = s_gde[r][sx0 + 0], p1 = s_gde[r][sx0 + 1], p2 = s_gde[r][sx0 + 2], p3 = s_gde[r][sx0 + 3];
                float p4 = s_gde[r][sx0 + 4], p5 = s_gde[r][sx0 + 5], p6 = s_gde[r][sx0 + 6], p7 = s_gde[r][sx0 + 7];
                dct8_fwd_1d(p0, p1, p2, p3, p4, p5, p6, p7);
                s_work[b_slot][lane][0] = p0; s_work[b_slot][lane][1] = p1;
                s_work[b_slot][lane][2] = p2; s_work[b_slot][lane][3] = p3;
                s_work[b_slot][lane][4] = p4; s_work[b_slot][lane][5] = p5;
                s_work[b_slot][lane][6] = p6; s_work[b_slot][lane][7] = p7;
            }
            barrier();
            float gw0 = 1.0, gw1 = 0.0, gw2 = 0.0, gw3 = 0.0, gw4 = 0.0, gw5 = 0.0, gw6 = 0.0, gw7 = 0.0;
            if (active_x) {
                float g0 = s_work[b_slot][0][lane], g1 = s_work[b_slot][1][lane];
                float g2 = s_work[b_slot][2][lane], g3 = s_work[b_slot][3][lane];
                float g4 = s_work[b_slot][4][lane], g5 = s_work[b_slot][5][lane];
                float g6 = s_work[b_slot][6][lane], g7 = s_work[b_slot][7][lane];
                dct8_fwd_1d(g0, g1, g2, g3, g4, g5, g6, g7);
                float sig2 = 1.35 * sig * sig;
                gw0 = (lane == 0) ? 1.0 : ((g0 * g0) / (g0 * g0 + sig2));
                gw1 = (g1 * g1) / (g1 * g1 + sig2);
                gw2 = (g2 * g2) / (g2 * g2 + sig2);
                gw3 = (g3 * g3) / (g3 * g3 + sig2);
                gw4 = (g4 * g4) / (g4 * g4 + sig2);
                gw5 = (g5 * g5) / (g5 * g5 + sig2);
                gw6 = (g6 * g6) / (g6 * g6 + sig2);
                gw7 = (g7 * g7) / (g7 * g7 + sig2);
                s_work[b_slot][lane][8] = gw0*gw0 + gw1*gw1 + gw2*gw2 + gw3*gw3
                                        + gw4*gw4 + gw5*gw5 + gw6*gw6 + gw7*gw7;
            }
            barrier();
            float bw = 0.0;
            if (active_x) {
                float w2_sum = s_work[b_slot][0][8] + s_work[b_slot][1][8] + s_work[b_slot][2][8] + s_work[b_slot][3][8]
                             + s_work[b_slot][4][8] + s_work[b_slot][5][8] + s_work[b_slot][6][8] + s_work[b_slot][7][8];
                bw = 1.0 / w2_sum;
                int r = sy0 + lane;
                float p0 = s_src[r][sx0 + 0], p1 = s_src[r][sx0 + 1], p2 = s_src[r][sx0 + 2], p3 = s_src[r][sx0 + 3];
                float p4 = s_src[r][sx0 + 4], p5 = s_src[r][sx0 + 5], p6 = s_src[r][sx0 + 6], p7 = s_src[r][sx0 + 7];
                dct8_fwd_1d(p0, p1, p2, p3, p4, p5, p6, p7);
                s_work[b_slot][lane][0] = p0; s_work[b_slot][lane][1] = p1;
                s_work[b_slot][lane][2] = p2; s_work[b_slot][lane][3] = p3;
                s_work[b_slot][lane][4] = p4; s_work[b_slot][lane][5] = p5;
                s_work[b_slot][lane][6] = p6; s_work[b_slot][lane][7] = p7;
            }
            barrier();
            float q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0, q4 = 0.0, q5 = 0.0, q6 = 0.0, q7 = 0.0;
            if (active_x) {
                q0 = s_work[b_slot][0][lane]; q1 = s_work[b_slot][1][lane];
                q2 = s_work[b_slot][2][lane]; q3 = s_work[b_slot][3][lane];
                q4 = s_work[b_slot][4][lane]; q5 = s_work[b_slot][5][lane];
                q6 = s_work[b_slot][6][lane]; q7 = s_work[b_slot][7][lane];
                dct8_fwd_1d(q0, q1, q2, q3, q4, q5, q6, q7);
                q0 *= gw0; q1 *= gw1; q2 *= gw2; q3 *= gw3;
                q4 *= gw4; q5 *= gw5; q6 *= gw6; q7 *= gw7;
                dct8_inv_1d(q0, q1, q2, q3, q4, q5, q6, q7);
            }
            barrier();
            if (active_x) {
                s_work[b_slot][0][lane] = q0; s_work[b_slot][1][lane] = q1;
                s_work[b_slot][2][lane] = q2; s_work[b_slot][3][lane] = q3;
                s_work[b_slot][4][lane] = q4; s_work[b_slot][5][lane] = q5;
                s_work[b_slot][6][lane] = q6; s_work[b_slot][7][lane] = q7;
            }
            barrier();
            if (active_x) {
                float p0 = s_work[b_slot][lane][0], p1 = s_work[b_slot][lane][1];
                float p2 = s_work[b_slot][lane][2], p3 = s_work[b_slot][lane][3];
                float p4 = s_work[b_slot][lane][4], p5 = s_work[b_slot][lane][5];
                float p6 = s_work[b_slot][lane][6], p7 = s_work[b_slot][lane][7];
                dct8_inv_1d(p0, p1, p2, p3, p4, p5, p6, p7);
                s_work[b_slot][lane][0] = bw * p0; s_work[b_slot][lane][1] = bw * p1;
                s_work[b_slot][lane][2] = bw * p2; s_work[b_slot][lane][3] = bw * p3;
                s_work[b_slot][lane][4] = bw * p4; s_work[b_slot][lane][5] = bw * p5;
                s_work[b_slot][lane][6] = bw * p6; s_work[b_slot][lane][7] = bw * p7;
                if (lane == 0) s_bw[b_slot] = bw;
            } else if (b_slot < 14 && lane == 0) {
                s_bw[b_slot] = 0.0;
            }
            barrier();
        }

        int py0 = oy0 - ry;
        if (uint(py0) < 8u) {
            int bx0 = max(0, ox0 >> 1), bx1 = min(13, (ox0 + 7) >> 1);
            for (int bx = bx0; bx <= bx1; ++bx) {
                float bw = s_bw[bx];
                int px = ox0 - s_rx[bx];
                if (bw > 0.0 && uint(px) < 8u) {
                    acc0 += s_work[bx][py0][px];
                    wgt0 += bw;
                }
            }
        }
        if (k1 < 200) {
            int py1 = oy1 - ry;
            if (uint(py1) < 8u) {
                int bx0 = max(0, ox1 >> 1), bx1 = min(13, (ox1 + 7) >> 1);
                for (int bx = bx0; bx <= bx1; ++bx) {
                    float bw = s_bw[bx];
                    int px = ox1 - s_rx[bx];
                    if (bw > 0.0 && uint(px) < 8u) {
                        acc1 += s_work[bx][py1][px];
                        wgt1 += bw;
                    }
                }
            }
        }
        barrier();
    }

    int gy0 = out_y0 + oy0, gx0 = out_x0 + ox0;
    if (gy0 < pc.H && gx0 < pc.W) {
        bool sk = (ox0 < 10) ? skip0 : skip1;
        dst_out[gy0 * pc.W + gx0] = (!sk && wgt0 > 1e-12) ? (acc0 / wgt0) : s_src[oy0 + 7][ox0 + 7];
    }
    if (k1 < 200) {
        int gy1 = out_y0 + oy1, gx1 = out_x0 + ox1;
        if (gy1 < pc.H && gx1 < pc.W) {
            bool sk = (ox1 < 10) ? skip0 : skip1;
            dst_out[gy1 * pc.W + gx1] = (!sk && wgt1 > 1e-12) ? (acc1 / wgt1) : s_src[oy1 + 7][ox1 + 7];
        }
    }
}
"""

SHADERS["k_pyr_sub_down2x"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float den_cur[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float den_coarse[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float diff_out[]; };
layout(push_constant) uniform PC { int Hs, Ws, Hd, Wd; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.Wd || r >= pc.Hd) return;
    int r0 = 2 * r, c0 = 2 * c;
    float down = 0.25 * (
        den_cur[r0 * pc.Ws + c0] + den_cur[r0 * pc.Ws + c0 + 1] +
        den_cur[(r0 + 1) * pc.Ws + c0] + den_cur[(r0 + 1) * pc.Ws + c0 + 1]
    );
    diff_out[r * pc.Wd + c] = den_coarse[r * pc.Wd + c] - down;
}
"""

SHADERS["k_pyr_lap_add"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float diff_coarse[]; };
layout(set = 0, binding = 1) buffer B1 { float den_cur[]; };
layout(push_constant) uniform PC { int Hs, Ws, Hd, Wd; float tau2; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.Ws || r >= pc.Hs) return;

    float ys = clamp((float(r) + 0.5) * 0.5 - 0.5, 0.0, float(pc.Hd - 1));
    float xs = clamp((float(c) + 0.5) * 0.5 - 0.5, 0.0, float(pc.Wd - 1));
    int y0 = int(floor(ys)), x0 = int(floor(xs));
    int y1 = min(y0 + 1, pc.Hd - 1), x1 = min(x0 + 1, pc.Wd - 1);
    float fy = ys - float(y0), fx = xs - float(x0);
    float d = mix(mix(diff_coarse[y0 * pc.Wd + x0], diff_coarse[y0 * pc.Wd + x1], fx),
                  mix(diff_coarse[y1 * pc.Wd + x0], diff_coarse[y1 * pc.Wd + x1], fx), fy);
    float gate = pc.tau2 / (pc.tau2 + d * d);
    den_cur[r * pc.Ws + c] += 0.92 * gate * d;
}
"""

SHADERS["k_edge_polish"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float src[]; };
layout(set = 0, binding = 1) writeonly buffer B1 { float dst[]; };
layout(push_constant) uniform PC { int H, W, dir; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W || r >= pc.H) return;

    int roff = r * pc.W;
    int rm = max(r - 1, 0), rp = min(r + 1, pc.H - 1);
    int cm = max(c - 1, 0), cp = min(c + 1, pc.W - 1);
    float v0 = src[roff + c];
    float gx = src[roff + cp] - src[roff + cm];
    float gy = src[rp * pc.W + c] - src[rm * pc.W + c];
    if (gx * gx + gy * gy > 3.2) {
        dst[roff + c] = v0;
        return;
    }
    const float k1d[5] = float[5](1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0);
    const float inv_2s2 = 1.0 / (2.0 * 1.05 * 1.05);
    float ws = 0.0, vs = 0.0;
    for (int k = -2; k <= 2; ++k) {
        float vk = (pc.dir == 0)
            ? src[roff + clamp(c + k, 0, pc.W - 1)]
            : src[clamp(r + k, 0, pc.H - 1) * pc.W + c];
        float d = vk - v0;
        float w = k1d[k + 2] * fast_exp_neg(d * d * inv_2s2);
        ws += w; vs += w * vk;
    }
    dst[roff + c] = vs / max(ws, 1e-12);
}
"""

SHADERS["k_dv_map"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float z_gat[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float z_den[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float dv_map[]; };
layout(push_constant) uniform PC { int Hh, Wh, W2; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.Wh || r >= pc.Hh) return;
    float s2 = 0.0;
    for (int dy = 0; dy < 4; ++dy) {
        int ro = (4 * r + dy) * pc.W2 + 4 * c;
        for (int dx = 0; dx < 4; ++dx) {
            float d = z_gat[ro + dx] - z_den[ro + dx];
            s2 += d * d;
        }
    }
    dv_map[r * pc.Wh + c] = min(s2 * (1.0 / 16.0), 1.25);
}
"""

SHADERS["k_gauss_1d"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float src[]; };
layout(set = 0, binding = 1) writeonly buffer B1 { float dst[]; };
layout(push_constant) uniform PC {
    int H, W, dir, radius;
    float w[25];
} pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W || r >= pc.H) return;

    float acc = src[r * pc.W + c] * pc.w[0];
    if (pc.dir == 0) {
        int roff = r * pc.W;
        for (int k = 1; k <= pc.radius; ++k) {
            acc += (src[roff + max(c - k, 0)] + src[roff + min(c + k, pc.W - 1)]) * pc.w[k];
        }
    } else {
        for (int k = 1; k <= pc.radius; ++k) {
            acc += (src[max(r - k, 0) * pc.W + c] + src[min(r + k, pc.H - 1) * pc.W + c]) * pc.w[k];
        }
    }
    dst[r * pc.W + c] = acc;
}
"""

SHADERS["k_gat_inv_quad"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float z_den[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float dv_map[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float g_sr2x[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float g_at_quad[]; };
layout(set = 0, binding = 4) readonly buffer B4 { float z_gat[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh;
    float sqrt_c, g_eff, ped;
} pc;

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (X >= pc.W1 || Y >= pc.H1) return;

    int H2 = pc.H1 * 2, W2 = pc.W1 * 2;
    int rh = clamp(Y >> 1, 0, pc.Hh - 1);
    int ch = clamp(X >> 1, 0, pc.Wh - 1);
    float dv = dv_map[rh * pc.Wh + ch];

    float zg[4][4];
    for (int dr = 0; dr < 4; ++dr) {
        int rr = clamp(2 * Y - 1 + dr, 0, H2 - 1);
        for (int dc = 0; dc < 4; ++dc) {
            int cc = clamp(2 * X - 1 + dc, 0, W2 - 1);
            zg[dr][dc] = z_gat[rr * W2 + cc];
        }
    }

    int i00 = (2 * Y) * W2 + (2 * X);
    int i01 = i00 + 1;
    int i10 = i00 + W2;
    int i11 = i10 + 1;

    float lo00 = zg[0][0], hi00 = lo00;
    float lo01 = zg[0][1], hi01 = lo01;
    float lo10 = zg[1][0], hi10 = lo10;
    float lo11 = zg[1][1], hi11 = lo11;
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            float v00 = zg[0 + dy][0 + dx]; lo00 = min(lo00, v00); hi00 = max(hi00, v00);
            float v01 = zg[0 + dy][1 + dx]; lo01 = min(lo01, v01); hi01 = max(hi01, v01);
            float v10 = zg[1 + dy][0 + dx]; lo10 = min(lo10, v10); hi10 = max(hi10, v10);
            float v11 = zg[1 + dy][1 + dx]; lo11 = min(lo11, v11); hi11 = max(hi11, v11);
        }
    }

    float z00 = clamp(z_den[i00], lo00, hi00);
    float z01 = clamp(z_den[i01], lo01, hi01);
    float z10 = clamp(z_den[i10], lo10, hi10);
    float z11 = clamp(z_den[i11], lo11, hi11);
    float g00 = pc.sqrt_c * z00 + 0.25 * pc.g_eff * (z00 * z00 + dv) - pc.ped;
    float g01 = pc.sqrt_c * z01 + 0.25 * pc.g_eff * (z01 * z01 + dv) - pc.ped;
    float g10 = pc.sqrt_c * z10 + 0.25 * pc.g_eff * (z10 * z10 + dv) - pc.ped;
    float g11 = pc.sqrt_c * z11 + 0.25 * pc.g_eff * (z11 * z11 + dv) - pc.ped;

    g_sr2x[i00] = g00;
    g_sr2x[i01] = g01;
    g_sr2x[i10] = g10;
    g_sr2x[i11] = g11;
    g_at_quad[Y * pc.W1 + X] = 0.5 * (g01 + g10);
}
"""

SHADERS["k_median3x3"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float src[]; };
layout(set = 0, binding = 1) writeonly buffer B1 { float dst[]; };
layout(push_constant) uniform PC { int H, W; } pc;

#define PIX_SORT(a, b) { float t = min(a, b); b = max(a, b); a = t; }

void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W || r >= pc.H) return;

    int rm = max(r - 1, 0), rp = min(r + 1, pc.H - 1);
    int cm = max(c - 1, 0), cp = min(c + 1, pc.W - 1);

    float p0 = src[rm * pc.W + cm], p1 = src[rm * pc.W + c], p2 = src[rm * pc.W + cp];
    float p3 = src[r  * pc.W + cm], p4 = src[r  * pc.W + c], p5 = src[r  * pc.W + cp];
    float p6 = src[rp * pc.W + cm], p7 = src[rp * pc.W + c], p8 = src[rp * pc.W + cp];

    PIX_SORT(p1, p2); PIX_SORT(p4, p5); PIX_SORT(p7, p8);
    PIX_SORT(p0, p1); PIX_SORT(p3, p4); PIX_SORT(p6, p7);
    PIX_SORT(p1, p2); PIX_SORT(p4, p5); PIX_SORT(p7, p8);
    PIX_SORT(p0, p3); PIX_SORT(p5, p8); PIX_SORT(p4, p7);
    PIX_SORT(p3, p6); PIX_SORT(p1, p4); PIX_SORT(p2, p5);
    PIX_SORT(p4, p7); PIX_SORT(p4, p2); PIX_SORT(p6, p4);
    PIX_SORT(p4, p2);
    dst[r * pc.W + c] = p4;
}
"""

SHADERS["k_glint_desat"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float g_at_quad[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float medG[]; };
layout(set = 0, binding = 2) buffer B2 { float dR[]; };
layout(set = 0, binding = 3) buffer B3 { float dB[]; };
layout(push_constant) uniform PC { int H, W; float inv_wbr, inv_wbb; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W || r >= pc.H) return;
    int i = r * pc.W + c;
    float g = g_at_quad[i];
    float g_bg = medG[i];
    float dr = dR[i], db = dB[i];
    float spike_g = max(0.0, g - g_bg);
    float glint_exc = (spike_g > 0.015) ? (spike_g + 0.35 * max(0.0, max(dr, db))) : 0.0;
    float hl_lvl = max(g, max((g + dr) * pc.inv_wbr, (g + db) * pc.inv_wbb));
    float desat = max(clamp((glint_exc - 0.045) / 0.12, 0.0, 0.92),
                      clamp((hl_lvl - 0.94) / 0.10, 0.0, 0.85));
    if (desat > 0.0) {
        dR[i] = dr * (1.0 - desat);
        dB[i] = db * (1.0 - desat);
    }
}
"""

SHADERS["k_atrous_1d"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float inR[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float inB[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float guide_G[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float snr_boost[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float outR[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float outB[]; };

layout(push_constant) uniform PC {
    int H, W, Hh, Wh, dir, step;
    float inv_sr2, inv_sb2, inv_sg2;
} pc;

void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W || r >= pc.H) return;

    int i = r * pc.W + c;
    float boost = snr_boost[clamp(r >> 1, 0, pc.Hh - 1) * pc.Wh + clamp(c >> 1, 0, pc.Wh - 1)];
    float inv_b2 = 1.0 / (boost * boost);
    float isr2 = pc.inv_sr2 * inv_b2;
    float isb2 = pc.inv_sb2 * inv_b2;

    float cr0 = inR[i], cb0 = inB[i], cg0 = guide_G[i];
    const float k1d[5] = float[5](1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0);
    float wr_s = 0.0, vr_s = 0.0, wb_s = 0.0, vb_s = 0.0;

    for (int k = -2; k <= 2; ++k) {
        int ki = (pc.dir == 0)
            ? (r * pc.W + clamp(c + k * pc.step, 0, pc.W - 1))
            : (clamp(r + k * pc.step, 0, pc.H - 1) * pc.W + c);
        float dg = guide_G[ki] - cg0;
        float wg = k1d[k + 2] * fast_exp_neg(dg * dg * pc.inv_sg2);
        float vr = inR[ki], dr = vr - cr0;
        float wr = wg * fast_exp_neg(dr * dr * isr2);
        wr_s += wr; vr_s += wr * vr;
        float vb = inB[ki], db = vb - cb0;
        float wb = wg * fast_exp_neg(db * db * isb2);
        wb_s += wb; vb_s += wb * vb;
    }
    outR[i] = vr_s / max(wr_s, 1e-12);
    outB[i] = vb_s / max(wb_s, 1e-12);
}
"""

SHADERS["k_assemble_rgb"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float g_sr2x[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float dR_1x[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float dB_1x[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float outR[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float outG[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float outB[]; };

layout(push_constant) uniform PC {
    int H1, W1, H2, W2;
    float inv_wb_r, inv_wb_b;
} pc;

float bilerp_d(int which_b, float y, float x) {
    y = clamp(y, 0.0, float(pc.H1 - 1));
    x = clamp(x, 0.0, float(pc.W1 - 1));
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1 = min(y0 + 1, pc.H1 - 1), x1 = min(x0 + 1, pc.W1 - 1);
    float fy = y - float(y0), fx = x - float(x0);
    if (which_b == 0) {
        return mix(mix(dR_1x[y0 * pc.W1 + x0], dR_1x[y0 * pc.W1 + x1], fx),
                   mix(dR_1x[y1 * pc.W1 + x0], dR_1x[y1 * pc.W1 + x1], fx), fy);
    } else {
        return mix(mix(dB_1x[y0 * pc.W1 + x0], dB_1x[y0 * pc.W1 + x1], fx),
                   mix(dB_1x[y1 * pc.W1 + x0], dB_1x[y1 * pc.W1 + x1], fx), fy);
    }
}

void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W2 || r >= pc.H2) return;

    int i = r * pc.W2 + c;
    float g = g_sr2x[i];
    float dr_wb = bilerp_d(0, 0.5 * float(r), 0.5 * float(c));
    float db_wb = bilerp_d(1, 0.5 * float(r - 1), 0.5 * float(c - 1));
    outR[i] = max(0.0, (g + dr_wb) * pc.inv_wb_r);
    outG[i] = max(0.0, g);
    outB[i] = max(0.0, (g + db_wb) * pc.inv_wb_b);
}
"""

SHADERS["k_rl_lum"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float R[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float G[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float B[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float lum0[]; };
layout(push_constant) uniform PC { uint count; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    lum0[i] = max(1e-6, 0.2126 * R[i] + 0.7152 * G[i] + 0.0722 * B[i]);
}
"""

SHADERS["k_rl_prep_h"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float lum0[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float conv[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float edge_gate[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { uint hminmax_f16[]; };
layout(set = 0, binding = 4) readonly buffer B4 { uint rl_mod_f16[]; };
layout(push_constant) uniform PC { int H, W, Hh, Wh; float g_thr2; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W || r >= pc.H) return;
    int rm = max(r - 1, 0), rp = min(r + 1, pc.H - 1);
    int cm = max(c - 1, 0), cp = min(c + 1, pc.W - 1);
    int i = r * pc.W + c;

    int rh = clamp(r >> 2, 0, pc.Hh - 1);
    int ch = clamp(c >> 2, 0, pc.Wh - 1);
    vec2 rlm = unpackHalf2x16(rl_mod_f16[rh * pc.Wh + ch]); // .x = rl_gain, .y = thr_mul

    float gx = 0.5 * (conv[r * pc.W + cp] - conv[r * pc.W + cm]);
    float gy = 0.5 * (conv[rp * pc.W + c] - conv[rm * pc.W + c]);
    float lap = conv[rm * pc.W + c] + conv[rp * pc.W + c] + conv[r * pc.W + cm] + conv[r * pc.W + cp] - 4.0 * conv[i];
    float se2 = gx * gx + gy * gy + 0.35 * lap * lap;
    edge_gate[i] = rlm.x * (se2 / (se2 + pc.g_thr2 * rlm.y));

    float hmin = lum0[i], hmax = lum0[i];
    int x0 = max(0, c - 4), x1 = min(pc.W - 1, c + 4);
    for (int cx = x0; cx <= x1; ++cx) {
        float v = lum0[r * pc.W + cx];
        hmin = min(hmin, v);
        hmax = max(hmax, v);
    }
    hminmax_f16[i] = packHalf2x16(vec2(hmin, hmax));
}
"""

SHADERS["k_rl_prep_v"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float lum0[]; };
layout(set = 0, binding = 1) readonly buffer B1 { uint hminmax_in[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { uint bounds_out[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float est[]; };
layout(push_constant) uniform PC { int H, W, is_astro; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.W || r >= pc.H) return;
    int y0 = max(0, r - 4), y1 = min(pc.H - 1, r + 4);
    vec2 mm0 = unpackHalf2x16(hminmax_in[y0 * pc.W + c]);
    float vmin = mm0.x, vmax = mm0.y;
    for (int ry = y0 + 1; ry <= y1; ++ry) {
        vec2 mm = unpackHalf2x16(hminmax_in[ry * pc.W + c]);
        vmin = min(vmin, mm.x);
        vmax = max(vmax, mm.y);
    }
    float span = vmax - vmin;
    int i = r * pc.W + c;
    float l0 = lum0[i];
    float lo_b = (pc.is_astro != 0) ? max(1e-6, max(vmin, l0 - 0.02 * max(0.0, l0 - vmin))) : max(1e-6, vmin - 0.02 * span);
    float hi_b = (pc.is_astro != 0) ? (vmax + 0.06 * span) : (vmax + 0.02 * span);
    bounds_out[i] = packHalf2x16(vec2(lo_b, hi_b));
    est[i] = l0;
}
"""

SHADERS["k_rl_ratio"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float R[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float G[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float B[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float edge_gate[]; };
layout(set = 0, binding = 4) buffer B4 { float conv[]; };
layout(push_constant) uniform PC { uint count; float snr_knee, clamp_delta; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    float l0 = max(1e-6, 0.2126 * R[i] + 0.7152 * G[i] + 0.0722 * B[i]);
    float d = l0 / max(conv[i], 1e-6) - 1.0;
    float snr_w = (l0 / (l0 + pc.snr_knee)) * edge_gate[i];
    conv[i] = 1.0 + clamp(d, -pc.clamp_delta, pc.clamp_delta) * snr_w;
}
"""

SHADERS["k_rl_update"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer B0 { float est[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float corr[]; };
layout(set = 0, binding = 2) readonly buffer B2 { uint bounds_f16[]; };
layout(push_constant) uniform PC { uint count; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    vec2 b = unpackHalf2x16(bounds_f16[i]);
    est[i] = clamp(est[i] * corr[i], b.x, b.y);
}
"""

SHADERS["k_rl_apply"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer B0 { float R[]; };
layout(set = 0, binding = 1) buffer B1 { float G[]; };
layout(set = 0, binding = 2) buffer B2 { float B[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float est[]; };
layout(push_constant) uniform PC { uint count; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    float r = R[i], g = G[i], b = B[i];
    float l0 = max(1e-6, 0.2126 * r + 0.7152 * g + 0.0722 * b);
    float gain = est[i] / l0;
    R[i] = max(0.0, r * gain);
    G[i] = max(0.0, g * gain);
    B[i] = max(0.0, b * gain);
}
"""

SHADERS["k_sensor_residual"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float raw_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flow_in[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float scene_in[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float residual_out[]; };

layout(push_constant) uniform PC {
    int H, W, Hh, Wh;
    float read_variance, shot;
    uint cfa0, cfa1, cfa2;
} pc;

uint cfa_at_sr(int r, int c) {
    int idx = (r % 6) * 6 + (c % 6);
    uint w = (idx < 16) ? pc.cfa0 : ((idx < 32) ? pc.cfa1 : pc.cfa2);
    return (w >> uint((idx & 15) * 2)) & 3u;
}

vec4 sample_flow_sr(float y, float x) {
    y = clamp(y, 0.0, float(pc.Hh - 1));
    x = clamp(x, 0.0, float(pc.Wh - 1));
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1 = min(y0 + 1, pc.Hh - 1), x1 = min(x0 + 1, pc.Wh - 1);
    float fy = y - float(y0), fx = x - float(x0);
    return mix(mix(flow_in[y0 * pc.Wh + x0], flow_in[y0 * pc.Wh + x1], fx),
               mix(flow_in[y1 * pc.Wh + x0], flow_in[y1 * pc.Wh + x1], fx), fy);
}

float sensor_scene(float y, float x, int ch) {
    y = clamp(y, 0.0, float(pc.Hh - 1));
    x = clamp(x, 0.0, float(pc.Wh - 1));
    int r = int(floor(y)), c = int(floor(x));
    int r1 = min(r + 1, pc.Hh - 1), c1 = min(c + 1, pc.Wh - 1);
    float ty = y - float(r), tx = x - float(c);
    return (1.0 - ty) * ((1.0 - tx) * scene_in[(r * pc.Wh + c) * 3 + ch] + tx * scene_in[(r * pc.Wh + c1) * 3 + ch]) +
           ty * ((1.0 - tx) * scene_in[(r1 * pc.Wh + c) * 3 + ch] + tx * scene_in[(r1 * pc.Wh + c1) * 3 + ch]);
}

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (Y >= pc.H || X >= pc.W) return;
    int i = Y * pc.W + X;
    residual_out[i] = uintBitsToFloat(0x7fc00000u);
    float y = float(Y), x = float(X);
    for (int k = 0; k < 5; ++k) {
        vec4 f = sample_flow_sr(y * 0.5, x * 0.5);
        float yy = float(Y) - 2.0 * f.x;
        float xx = float(X) - 2.0 * f.y;
        bool settled = (yy == y && xx == x);
        y = yy; x = xx;
        if (settled) break;
    }
    if (isnan(y) || isinf(y) || isnan(x) || isinf(x) ||
        y < 0.0 || x < 0.0 || y > float(pc.H - 1) || x > float(pc.W - 1)) return;
    if (sample_flow_sr(y * 0.5, x * 0.5).z < 0.7) return;
    int ch = int(cfa_at_sr(Y, X));
    float estimate = sensor_scene(y * 0.5, x * 0.5, ch);
    float v = raw_in[i];
    if (isnan(v + estimate) || isinf(v + estimate) || estimate >= 0.15) return;
    float sigma = sqrt(max(1e-12, pc.read_variance + pc.shot * max(0.0, estimate)));
    float gx = 0.5 * (sensor_scene(y * 0.5, (x + 1.0) * 0.5, ch) -
                      sensor_scene(y * 0.5, (x - 1.0) * 0.5, ch));
    float gy = 0.5 * (sensor_scene((y + 1.0) * 0.5, x * 0.5, ch) -
                      sensor_scene((y - 1.0) * 0.5, x * 0.5, ch));
    if (gx * gx + gy * gy >= 4.0 * sigma * sigma) return;
    residual_out[i] = v - estimate;
}
"""

SHADERS["k_v3_prep_guides"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { vec4 icov_guide[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float c_anc_1x[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float snr_boost[]; };
layout(set = 0, binding = 3) buffer B3 { vec4 v3_guides[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, cov_off;
    float sig0_ref, gain_ref;
    uint cfa0, cfa1, cfa2;
} pc;

uint cfa_bayer_at(int r, int c) {
    int idx = (r & 1) * 6 + (c & 1);
    return (pc.cfa0 >> uint(idx * 2)) & 3u;
}

float sat_taper(float v, float lo, float inv_span) {
    float t = (v - lo) * inv_span;
    if (t >= 1.0) return 1e-4;
    return max(1e-4, 0.5 * (1.0 + cos(3.14159265 * t)));
}

float local_g_anc(int rr, int cc, float fallback_g) {
    int rm = max(0, rr - 1), rp = min(pc.H1 - 1, rr + 1);
    int cm = max(0, cc - 1), cp = min(pc.W1 - 1, cc + 1);
    float gs = 0.0, gc = 0.0;
    int cy[4] = int[4](rm, rp, rr, rr);
    int cx[4] = int[4](cc, cc, cm, cp);
    for (int k = 0; k < 4; ++k) {
        if (cfa_bayer_at(cy[k], cx[k]) == 1u) {
            gs += c_anc_1x[cy[k] * pc.W1 + cx[k]];
            gc += 1.0;
        }
    }
    return (gc > 0.0) ? (gs / gc) : fallback_g;
}

float g_bar_cell_init(int hr, int hc) {
    int rm = max(0, hr - 1), rp = min(max(0, pc.Hh - 1), hr + 1);
    int cm = max(0, hc - 1), cp = min(max(0, pc.Wh - 1), hc + 1);
    int rs[3] = int[3](rm, hr, rp);
    int cs[3] = int[3](cm, hc, cp);
    float kw[3] = float[3](0.25, 0.50, 0.25);
    float acc = 0.0;
    for (int dy = 0; dy < 3; ++dy) {
        int ro = rs[dy] * max(1, pc.Wh);
        acc += kw[dy] * (kw[0] * icov_guide[ro + cs[0]].w + kw[1] * icov_guide[ro + cs[1]].w + kw[2] * icov_guide[ro + cs[2]].w);
    }
    return acc;
}

float anc_diff(int yi, int xi, uint tch, float wb, float fallback_g, float v_1px, float g_sat_lo, float g_sat_ispan, out float out_span, out float out_beta) {
    float yc = float(2 * yi) + 0.5, xc = float(2 * xi) + 0.5;
    int r0_8 = max(0, 2 * yi - 3), r1_8 = min(pc.H1 - 1, 2 * yi + 4);
    int c0_8 = max(0, 2 * xi - 3), c1_8 = min(pc.W1 - 1, 2 * xi + 4);
    int r0_6 = max(0, 2 * yi - 2), r1_6 = min(pc.H1 - 1, 2 * yi + 3);
    int c0_6 = max(0, 2 * xi - 2), c1_6 = min(pc.W1 - 1, 2 * xi + 3);
    float sw_c = 0.0, sv_c = 0.0, sg_c = 0.0, sgg_c = 0.0, svg_c = 0.0;
    float sum_v6 = 0.0, sum_g6 = 0.0, sum_w6 = 0.0;
    float g_mn_loc = 1e30, g_mx_loc = -1e30;
    float vv_s[16], gg_s[16];
    int d_cnt = 0;
    bool any_hi = false;
    int rb_ry = 0, rb_rx = 0;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            if (cfa_bayer_at(dy, dx) == tch) { rb_ry = dy; rb_rx = dx; }
        }
    }
    int rr_s = r0_8 + (((r0_8 & 1) != rb_ry) ? 1 : 0);
    int cc_s = c0_8 + (((c0_8 & 1) != rb_rx) ? 1 : 0);
    for (int rr = rr_s; rr <= r1_8; rr += 2) {
        float dy2 = (float(rr) - yc) * (float(rr) - yc);
        bool in_r6 = (rr >= r0_6 && rr <= r1_6);
        for (int cc = cc_s; cc <= c1_8; cc += 2) {
            float raw_c = c_anc_1x[rr * pc.W1 + cc];
            float g_loc = local_g_anc(rr, cc, fallback_g);
            float v_wb = raw_c * wb;
            float st_c = (raw_c > g_sat_lo) ? sat_taper(raw_c, g_sat_lo, g_sat_ispan) : 1.0;
            float st_g = (g_loc > g_sat_lo) ? sat_taper(g_loc, g_sat_lo, g_sat_ispan) : 1.0;
            float d2 = dy2 + (float(cc) - xc) * (float(cc) - xc);
            float wc = (st_c * st_g) / (2.0 + d2);
            sw_c += wc;
            sv_c += wc * v_wb;
            sg_c += wc * g_loc;
            sgg_c += wc * g_loc * g_loc;
            svg_c += wc * v_wb * g_loc;
            if (in_r6 && cc >= c0_6 && cc <= c1_6) {
                float w6 = (st_c * st_g) / (0.25 + d2);
                sum_v6 += w6 * v_wb;
                sum_g6 += w6 * g_loc;
                sum_w6 += w6;
                if (raw_c >= 0.60 * g_sat_lo || g_loc >= 0.60 * g_sat_lo) any_hi = true;
                if (raw_c < g_sat_lo && g_loc < g_sat_lo && d_cnt < 16) {
                    vv_s[d_cnt] = v_wb;
                    gg_s[d_cnt] = g_loc;
                    g_mn_loc = min(g_mn_loc, g_loc);
                    g_mx_loc = max(g_mx_loc, g_loc);
                    ++d_cnt;
                }
            }
        }
    }
    float beta_c = 1.0;
    if (sw_c > 1e-6) {
        float inv_sw = 1.0 / sw_c;
        float mv = sv_c * inv_sw, mg = sg_c * inv_sw;
        float cov_vg = svg_c * inv_sw - mv * mg;
        float var_g_sig = max(0.0, (sgg_c * inv_sw - mg * mg) - v_1px);
        float v_gate = max(8.0 * v_1px, 1e-4 * mg * mg + 1e-10);
        if (var_g_sig > v_gate && cov_vg < 0.45 * var_g_sig) {
            float raw_b = clamp(max(0.0, cov_vg) / max(1e-12, var_g_sig), 0.0, 1.0);
            float g_str = clamp((var_g_sig - v_gate) / v_gate, 0.0, 1.0);
            float c_str = clamp((0.45 * var_g_sig - cov_vg) / (0.30 * var_g_sig), 0.0, 1.0);
            beta_c = 1.0 - (g_str * c_str) * (1.0 - raw_b);
        }
    }
    out_beta = beta_c;
    float g_bar_h = (beta_c < 0.9999) ? g_bar_cell_init(yi, xi) : fallback_g;
    float d_mn1 = 1e30, d_mn2 = 1e30, d_mx1 = -1e30, d_mx2 = -1e30;
    for (int k = 0; k < d_cnt; ++k) {
        float u_k = vv_s[k] - beta_c * gg_s[k];
        if (u_k < d_mn1) { d_mn2 = d_mn1; d_mn1 = u_k; } else if (u_k < d_mn2) { d_mn2 = u_k; }
        if (u_k > d_mx1) { d_mx2 = d_mx1; d_mx1 = u_k; } else if (u_k > d_mx2) { d_mx2 = u_k; }
    }
    float n_floor = 3.5 * wb * sqrt(max(1e-16, v_1px));
    out_span = (d_cnt >= 4 && d_mx2 > d_mn2) ? max(0.0, (d_mx2 - d_mn2) - n_floor) : 0.0;
    return (sum_w6 > 1e-12) ? ((sum_v6 - beta_c * sum_g6) / sum_w6 - (1.0 - beta_c) * g_bar_h) : 0.0;
}

void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.Wh || r >= pc.Hh) return;

    int hi = r * pc.Wh + c;
    vec4 ic = icov_guide[hi];
    float gx = icov_guide[r * pc.Wh + min(c + 1, pc.Wh - 1)].w - icov_guide[r * pc.Wh + max(c - 1, 0)].w;
    float gy = icov_guide[min(r + 1, pc.Hh - 1) * pc.Wh + c].w - icov_guide[max(r - 1, 0) * pc.Wh + c].w;
    float grad_sq = 0.25 * (gx * gx + gy * gy);
    float v_1px = pc.sig0_ref + pc.gain_ref * max(0.0, ic.w);
    float v_loc = max(1e-16, 2.0 * v_1px);
    float g_mn = 1e30, g_mx = -1e30;
    int g_cnt = 0;
    int y0_a = max(0, 2 * r - 1), y1_a = min(pc.H1 - 1, 2 * r + 2);
    int x0_a = max(0, 2 * c - 1), x1_a = min(pc.W1 - 1, 2 * c + 2);
    int g_col0_pg = (cfa_bayer_at(0, 0) == 1u) ? 0 : 1;
    int g_col1_pg = 1 - g_col0_pg;
    for (int yy = y0_a; yy <= y1_a; ++yy) {
        int par = ((yy & 1) == 0) ? g_col0_pg : g_col1_pg;
        int xx0 = x0_a + (((x0_a & 1) != par) ? 1 : 0);
        for (int xx = xx0; xx <= x1_a; xx += 2) {
            float gv = c_anc_1x[yy * pc.W1 + xx];
            g_mn = min(g_mn, gv);
            g_mx = max(g_mx, gv);
            ++g_cnt;
        }
    }
    float span_g = (g_cnt >= 2) ? (g_mx - g_mn) : 0.0;
    float hf_sq = 0.25 * max(0.0, span_g * span_g - 14.0 * v_1px);
    float snr2 = max(grad_sq, hf_sq) / v_loc;
    float gamma = snr2 / (1.0 + snr2);
    float iso = 0.5 * (ic.x + ic.z);
    v3_guides[pc.cov_off + hi] = vec4(iso + gamma * (ic.x - iso), gamma * ic.y, iso + gamma * (ic.z - iso), ic.w);

    vec4 hdr0 = v3_guides[0];
    vec4 hdr1 = v3_guides[1];
    vec4 fp0_0 = v3_guides[4];
    vec4 fp1_0 = v3_guides[5];
    float wb_r = hdr0.w, wb_b = hdr1.x;
    float g_sat_lo = fp0_0.w, g_sat_ispan = fp1_0.x;
    int n_frames_pg = max(1, (pc.cov_off - 4) / 3);
    for (int fn = 1; fn < n_frames_pg; ++fn) {
        vec4 fp0_n = v3_guides[4 + 3 * fn + 0];
        if (fp0_n.w > g_sat_lo) {
            g_sat_lo = fp0_n.w;
            g_sat_ispan = v3_guides[4 + 3 * fn + 1].x;
        }
    }
    float sr = 0.0, sb = 0.0, br = 1.0, bb = 1.0;
    float ar = anc_diff(r, c, 0u, wb_r, ic.w, v_1px, g_sat_lo, g_sat_ispan, sr, br);
    float ab = anc_diff(r, c, 2u, wb_b, ic.w, v_1px, g_sat_lo, g_sat_ispan, sb, bb);
    float packed_beta = uintBitsToFloat(packHalf2x16(vec2(br, bb)));
    float packed_span = uintBitsToFloat(packHalf2x16(vec2(sr, sb)));
    v3_guides[pc.cov_off + pc.Hh * pc.Wh + hi] = vec4(ar, ab, packed_beta, packed_span);
}
"""

SHADERS["k_xt_prep_guides"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { vec4 icov_guide[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float c_anc_1x[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float snr_boost[]; };
layout(set = 0, binding = 3) buffer B3 { vec4 v3_guides[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, cov_off;
    float sig0_ref, gain_ref;
    uint cfa0, cfa1, cfa2;
} pc;

uint cfa_at(int r, int c) {
    int idx = (r % 6) * 6 + (c % 6);
    uint w = (idx < 16) ? pc.cfa0 : ((idx < 32) ? pc.cfa1 : pc.cfa2);
    return (w >> uint((idx & 15) * 2)) & 3u;
}

float sat_taper(float v, float lo, float inv_span) {
    float t = (v - lo) * inv_span;
    if (t >= 1.0) return 1e-4;
    return max(1e-4, 0.5 * (1.0 + cos(3.14159265 * t)));
}

float local_g_anc(int rr, int cc, float fallback_g) {
    int rm = max(0, rr - 1), rp = min(pc.H1 - 1, rr + 1);
    int cm = max(0, cc - 1), cp = min(pc.W1 - 1, cc + 1);
    float gs = 0.0, gc = 0.0;
    int cy[4] = int[4](rm, rp, rr, rr);
    int cx[4] = int[4](cc, cc, cm, cp);
    for (int k = 0; k < 4; ++k) {
        if (cfa_at(cy[k], cx[k]) == 1u) {
            gs += c_anc_1x[cy[k] * pc.W1 + cx[k]];
            gc += 1.0;
        }
    }
    return (gc > 0.0) ? (gs / gc) : fallback_g;
}

float g_bar_cell_init(int hr, int hc) {
    int rm = max(0, hr - 1), rp = min(max(0, pc.Hh - 1), hr + 1);
    int cm = max(0, hc - 1), cp = min(max(0, pc.Wh - 1), hc + 1);
    int rs[3] = int[3](rm, hr, rp);
    int cs[3] = int[3](cm, hc, cp);
    float kw[3] = float[3](0.25, 0.50, 0.25);
    float acc = 0.0;
    for (int dy = 0; dy < 3; ++dy) {
        int ro = rs[dy] * max(1, pc.Wh);
        acc += kw[dy] * (kw[0] * icov_guide[ro + cs[0]].w + kw[1] * icov_guide[ro + cs[1]].w + kw[2] * icov_guide[ro + cs[2]].w);
    }
    return acc;
}

float anc_diff(int yi, int xi, uint tch, float wb, float fallback_g, float v_1px, float g_sat_lo, float g_sat_ispan, out float out_span, out float out_beta) {
    float yc = float(2 * yi) + 0.5, xc = float(2 * xi) + 0.5;
    int r0_8 = max(0, 2 * yi - 3), r1_8 = min(pc.H1 - 1, 2 * yi + 4);
    int c0_8 = max(0, 2 * xi - 3), c1_8 = min(pc.W1 - 1, 2 * xi + 4);
    int r0_6 = max(0, 2 * yi - 2), r1_6 = min(pc.H1 - 1, 2 * yi + 3);
    int c0_6 = max(0, 2 * xi - 2), c1_6 = min(pc.W1 - 1, 2 * xi + 3);
    float sw_c = 0.0, sv_c = 0.0, sg_c = 0.0, sgg_c = 0.0, svg_c = 0.0;
    float sum_v6 = 0.0, sum_g6 = 0.0, sum_w6 = 0.0;
    float g_mn_loc = 1e30, g_mx_loc = -1e30;
    float vv_s[16], gg_s[16];
    int d_cnt = 0;
    bool any_hi = false;
    for (int rr = r0_8; rr <= r1_8; ++rr) {
        float dy2 = (float(rr) - yc) * (float(rr) - yc);
        bool in_r6 = (rr >= r0_6 && rr <= r1_6);
        for (int cc = c0_8; cc <= c1_8; ++cc) {
            if (cfa_at(rr, cc) != tch) continue;
            float raw_c = c_anc_1x[rr * pc.W1 + cc];
            float g_loc = local_g_anc(rr, cc, fallback_g);
            float v_wb = raw_c * wb;
            float st_c = (raw_c > g_sat_lo) ? sat_taper(raw_c, g_sat_lo, g_sat_ispan) : 1.0;
            float st_g = (g_loc > g_sat_lo) ? sat_taper(g_loc, g_sat_lo, g_sat_ispan) : 1.0;
            float d2 = dy2 + (float(cc) - xc) * (float(cc) - xc);
            float wc = (st_c * st_g) / (2.0 + d2);
            sw_c += wc;
            sv_c += wc * v_wb;
            sg_c += wc * g_loc;
            sgg_c += wc * g_loc * g_loc;
            svg_c += wc * v_wb * g_loc;
            if (in_r6 && cc >= c0_6 && cc <= c1_6) {
                float w6 = (st_c * st_g) / (0.25 + d2);
                sum_v6 += w6 * v_wb;
                sum_g6 += w6 * g_loc;
                sum_w6 += w6;
                if (raw_c >= 0.60 * g_sat_lo || g_loc >= 0.60 * g_sat_lo) any_hi = true;
                if (raw_c < g_sat_lo && g_loc < g_sat_lo && d_cnt < 16) {
                    vv_s[d_cnt] = v_wb;
                    gg_s[d_cnt] = g_loc;
                    g_mn_loc = min(g_mn_loc, g_loc);
                    g_mx_loc = max(g_mx_loc, g_loc);
                    ++d_cnt;
                }
            }
        }
    }
    float beta_c = 1.0;
    if (sw_c > 1e-6) {
        float inv_sw = 1.0 / sw_c;
        float mv = sv_c * inv_sw, mg = sg_c * inv_sw;
        float cov_vg = svg_c * inv_sw - mv * mg;
        float var_g_sig = max(0.0, (sgg_c * inv_sw - mg * mg) - v_1px);
        float v_gate = max(8.0 * v_1px, 1e-4 * mg * mg + 1e-10);
        if (var_g_sig > v_gate && cov_vg < 0.45 * var_g_sig) {
            float raw_b = clamp(max(0.0, cov_vg) / max(1e-12, var_g_sig), 0.0, 1.0);
            float g_str = clamp((var_g_sig - v_gate) / v_gate, 0.0, 1.0);
            float c_str = clamp((0.45 * var_g_sig - cov_vg) / (0.30 * var_g_sig), 0.0, 1.0);
            beta_c = 1.0 - (g_str * c_str) * (1.0 - raw_b);
        }
    }
    out_beta = beta_c;
    float g_bar_h = (beta_c < 0.9999) ? g_bar_cell_init(yi, xi) : fallback_g;
    float d_mn1 = 1e30, d_mn2 = 1e30, d_mx1 = -1e30, d_mx2 = -1e30;
    for (int k = 0; k < d_cnt; ++k) {
        float u_k = vv_s[k] - beta_c * gg_s[k];
        if (u_k < d_mn1) { d_mn2 = d_mn1; d_mn1 = u_k; } else if (u_k < d_mn2) { d_mn2 = u_k; }
        if (u_k > d_mx1) { d_mx2 = d_mx1; d_mx1 = u_k; } else if (u_k > d_mx2) { d_mx2 = u_k; }
    }
    float n_floor = 3.5 * wb * sqrt(max(1e-16, v_1px));
    out_span = (d_cnt >= 4 && d_mx2 > d_mn2) ? max(0.0, (d_mx2 - d_mn2) - n_floor) : 0.0;
    return (sum_w6 > 1e-12) ? ((sum_v6 - beta_c * sum_g6) / sum_w6 - (1.0 - beta_c) * g_bar_h) : 0.0;
}

void main() {
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (c >= pc.Wh || r >= pc.Hh) return;

    int hi = r * pc.Wh + c;
    vec4 ic = icov_guide[hi];
    float gx = icov_guide[r * pc.Wh + min(c + 1, pc.Wh - 1)].w - icov_guide[r * pc.Wh + max(c - 1, 0)].w;
    float gy = icov_guide[min(r + 1, pc.Hh - 1) * pc.Wh + c].w - icov_guide[max(r - 1, 0) * pc.Wh + c].w;
    float grad_sq = 0.25 * (gx * gx + gy * gy);
    float v_1px = pc.sig0_ref + pc.gain_ref * max(0.0, ic.w);
    float v_loc = max(1e-16, 2.0 * v_1px);
    float g_mn = 1e30, g_mx = -1e30;
    int g_cnt = 0;
    int y0_a = max(0, 2 * r - 1), y1_a = min(pc.H1 - 1, 2 * r + 2);
    int x0_a = max(0, 2 * c - 1), x1_a = min(pc.W1 - 1, 2 * c + 2);
    for (int yy = y0_a; yy <= y1_a; ++yy) {
        for (int xx = x0_a; xx <= x1_a; ++xx) {
            if (cfa_at(yy, xx) == 1u) {
                float gv = c_anc_1x[yy * pc.W1 + xx];
                g_mn = min(g_mn, gv);
                g_mx = max(g_mx, gv);
                ++g_cnt;
            }
        }
    }
    float span_g = (g_cnt >= 2) ? (g_mx - g_mn) : 0.0;
    float hf_sq = 0.25 * max(0.0, span_g * span_g - 14.0 * v_1px);
    float snr2 = max(grad_sq, hf_sq) / v_loc;
    float gamma = snr2 / (1.0 + snr2);
    float iso = 0.5 * (ic.x + ic.z);
    v3_guides[pc.cov_off + hi] = vec4(iso + gamma * (ic.x - iso), gamma * ic.y, iso + gamma * (ic.z - iso), ic.w);

    vec4 hdr0 = v3_guides[0];
    vec4 hdr1 = v3_guides[1];
    vec4 fp0_0 = v3_guides[4];
    vec4 fp1_0 = v3_guides[5];
    float wb_r = hdr0.w, wb_b = hdr1.x;
    float g_sat_lo = fp0_0.w, g_sat_ispan = fp1_0.x;
    int n_frames_pg = max(1, (pc.cov_off - 4) / 3);
    for (int fn = 1; fn < n_frames_pg; ++fn) {
        vec4 fp0_n = v3_guides[4 + 3 * fn + 0];
        if (fp0_n.w > g_sat_lo) {
            g_sat_lo = fp0_n.w;
            g_sat_ispan = v3_guides[4 + 3 * fn + 1].x;
        }
    }
    float sr = 0.0, sb = 0.0, br = 1.0, bb = 1.0;
    float ar = anc_diff(r, c, 0u, wb_r, ic.w, v_1px, g_sat_lo, g_sat_ispan, sr, br);
    float ab = anc_diff(r, c, 2u, wb_b, ic.w, v_1px, g_sat_lo, g_sat_ispan, sb, bb);
    float packed_beta = uintBitsToFloat(packHalf2x16(vec2(br, bb)));
    float packed_span = uintBitsToFloat(packHalf2x16(vec2(sr, sb)));
    v3_guides[pc.cov_off + pc.Hh * pc.Wh + hi] = vec4(ar, ab, packed_beta, packed_span);
}
"""

SHADERS["k_v3_green"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float frames_all[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flows_all[]; };
layout(set = 0, binding = 2) readonly buffer B2 { vec4 v3_guides[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float g0_ha_1x[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float green_out[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float fcomp_eta_out[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, Ew, Eh, N, out_scale;
    int origin_y, origin_x, is_bayer, is_clean_plate;
    int is_virtual_nd, is_aeb, any_rob, fcomp_off_eta;
    uint cfa0, cfa1, cfa2;
    int disable_ha_fallback;
} pc;

uint cfa_bayer_at(int r, int c) {
    int idx = (r & 1) * 6 + (c & 1);
    return (pc.cfa0 >> uint(idx * 2)) & 3u;
}

float eval_nlt_sq(float s0, float s1, float s2, float iv) {
    float x = clamp(iv, 0.0, 1.0);
    return max(0.0, s0 + x * (s1 + x * s2));
}

float sat_taper(float v, float lo, float inv_span) {
    float t = (v - lo) * inv_span;
    if (t >= 1.0) return 1e-4;
    return max(1e-4, 0.5 * (1.0 + cos(3.14159265 * t)));
}

vec4 sample_half(int base, float y1, float x1) {
    if (pc.Hh < 2 || pc.Wh < 2) return flows_all[base];
    float yc = clamp(0.5 * y1 - 0.25, 0.0, float(pc.Hh - 1));
    float xc = clamp(0.5 * x1 - 0.25, 0.0, float(pc.Wh - 1));
    int y0 = clamp(int(yc), 0, pc.Hh - 2);
    int x0 = clamp(int(xc), 0, pc.Wh - 2);
    int y1i = min(y0 + 1, pc.Hh - 1);
    int x1i = min(x0 + 1, pc.Wh - 1);
    float fy = clamp(yc - float(y0), 0.0, 1.0);
    float fx = clamp(xc - float(x0), 0.0, 1.0);
    int idx0 = base + y0 * pc.Wh + x0;
    int idx1 = base + y1i * pc.Wh + x0;
    vec4 v0 = mix(flows_all[idx0], flows_all[idx0 + 1], fx);
    vec4 v1 = mix(flows_all[idx1], flows_all[idx1 + 1], fx);
    return mix(v0, v1, fy);
}

float ha_at(int yy, int xx) {
    return g0_ha_1x[clamp(yy, 0, pc.H1 - 1) * pc.W1 + clamp(xx, 0, pc.W1 - 1)];
}

float mono5(float u0, float u1, float u2, float u3, float u4, float min_tv) {
    float tv = abs(u1 - u0) + abs(u2 - u1) + abs(u3 - u2) + abs(u4 - u3);
    if (tv <= min_tv) return 0.0;
    return clamp((tv - abs(u4 - u0)) / tv, 0.0, 1.0);
}

void main() {
    int X1 = int(gl_GlobalInvocationID.x);
    int Y1 = int(gl_GlobalInvocationID.y);
    if (X1 >= pc.W1 || Y1 >= pc.H1) return;

    bool eta_only = (pc.fcomp_off_eta < 0);
    bool is_eta_site = (((Y1 | X1) & 3) == 0);
    if (eta_only && !is_eta_site) return;

    vec4 c0 = v3_guides[0];
    vec4 c2 = v3_guides[2];
    vec4 c3 = v3_guides[3];
    float sig0_ref = c0.x, gain_ref = c0.y, sat0 = c0.z;
    float q_luma_var = c2.z;
    float q_nlt_s0 = c3.x, q_nlt_s1 = c3.y, q_nlt_s2 = c3.z;

    float ha_c = ha_at(Y1, X1);
    float mn3 = ha_c, mx3 = ha_c;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float hv = ha_at(Y1 + dy, X1 + dx);
            mn3 = min(mn3, hv);
            mx3 = max(mx3, hv);
        }
    }
    float c_loc = mx3 - mn3;
    float ha_pos = max(0.0, ha_c);
    float min_tv = max(0.04 * ha_pos, 8.0 * sqrt(max(1e-12, sig0_ref + gain_ref * ha_pos)));
    float gm2x = ha_at(Y1, X1 - 2), gm1x = ha_at(Y1, X1 - 1), gp1x = ha_at(Y1, X1 + 1), gp2x = ha_at(Y1, X1 + 2);
    float gm2y = ha_at(Y1 - 2, X1), gm1y = ha_at(Y1 - 1, X1), gp1y = ha_at(Y1 + 1, X1), gp2y = ha_at(Y1 + 2, X1);
    float rho_hv = max(mono5(gm2x, gm1x, ha_c, gp1x, gp2x, min_tv), mono5(gm2y, gm1y, ha_c, gp1y, gp2y, min_tv));
    float ha_keys[4] = float[4](ha_c, ha_c, ha_c, ha_c);
    if (pc.out_scale == 2 && !eta_only) {
        float g01 = gp1x, g10 = gp1y, g11 = ha_at(Y1 + 1, X1 + 1);
        ha_keys[1] = clamp((-gm1x + 9.0 * ha_c + 9.0 * g01 - gp2x) * 0.0625, min(ha_c, g01), max(ha_c, g01));
        ha_keys[2] = clamp((-gm1y + 9.0 * ha_c + 9.0 * g10 - gp2y) * 0.0625, min(ha_c, g10), max(ha_c, g10));
        float rv4[4];
        for (int kr = -1; kr <= 2; ++kr) {
            rv4[kr + 1] = (-ha_at(Y1 + kr, X1 - 1) + 9.0 * ha_at(Y1 + kr, X1) +
                           9.0 * ha_at(Y1 + kr, X1 + 1) - ha_at(Y1 + kr, X1 + 2)) * 0.0625;
        }
        float mn2 = min(min(ha_c, g01), min(g10, g11));
        float mx2 = max(max(ha_c, g01), max(g10, g11));
        ha_keys[3] = clamp((-rv4[0] + 9.0 * rv4[1] + 9.0 * rv4[2] - rv4[3]) * 0.0625, mn2, mx2);
    }

    int cov_off = 4 + 3 * pc.N;
    int hi = clamp(Y1 >> 1, 0, max(0, pc.Hh - 1)) * max(1, pc.Wh) + clamp(X1 >> 1, 0, max(0, pc.Wh - 1));
    vec4 cg = v3_guides[cov_off + hi];
    float anchor = cg.w;
    float a_pos = max(0.0, ha_c);
    float v_ref = sig0_ref + gain_ref * a_pos;
    float gq_cell = (pc.out_scale == 2 && !eta_only) ? sample_half(0, float(Y1), float(X1)).w : 0.0;
    float snr_cell = max(0.0, c_loc * c_loc - 16.0 * v_ref) / max(1e-10, 64.0 * v_ref);
    float detail_g = snr_cell / (1.0 + snr_cell);
    float w_2x = (pc.out_scale == 2 && !eta_only) ? (gq_cell * detail_g) : 0.0;
    float axx = (pc.out_scale == 2) ? (cg.x + w_2x * (22.0 - cg.x)) : (0.72 * cg.x);
    float axy = (pc.out_scale == 2) ? (cg.y * (1.0 - w_2x)) : (0.72 * cg.y);
    float ayy = (pc.out_scale == 2) ? (cg.z + w_2x * (22.0 - cg.z)) : (0.72 * cg.z);
    float area_norm = (pc.out_scale == 2 && !eta_only) ? max(1.0, 0.5 * (axx + ayy) * (1.0 / 6.57)) : 1.0;
    float inv_area = 1.0 / max(1.0, area_norm);
    float tr_a = axx + ayy, df_a = axx - ayy;
    float disc_a = sqrt(max(0.0, df_a * df_a + 4.0 * axy * axy));
    float anis = disc_a / max(1e-6, tr_a);
    bool use_curv = (pc.N >= 3) && (pc.is_clean_plate == 0) && (pc.is_virtual_nd == 0) && (anis > 0.25) && (rho_hv <= 0.35) && (w_2x < 0.45);
    float nx_c = 1.0, ny_c = 0.0;
    if (use_curv) {
        float vx = (df_a >= 0.0) ? (df_a + disc_a) : (2.0 * axy);
        float vy = (df_a >= 0.0) ? (2.0 * axy) : (disc_a - df_a);
        float inv_vn = 1.0 / sqrt(max(1e-18, vx * vx + vy * vy));
        nx_c = vx * inv_vn; ny_c = vy * inv_vn;
    }
    float nlt_sq = (q_luma_var > 0.0) ? eval_nlt_sq(q_nlt_s0, q_nlt_s1, q_nlt_s2, a_pos) : 0.0;
    float thr_base = (pc.is_aeb == 0 && pc.any_rob != 0)
        ? (3.5 * sqrt(max(0.0, v_ref + q_luma_var * nlt_sq)) + 0.025 * a_pos) : 0.0;
    float osc_slack_hi = 0.65 * c_loc + 0.35 * rho_hv * max(0.25 * a_pos, c_loc);
    float osc_slack_lo = 0.15 * c_loc;

    int g_col0 = (cfa_bayer_at(0, 0) == 1u) ? 0 : 1;
    int g_col1 = 1 - g_col0;
    int p_cnt = (eta_only || pc.out_scale == 1) ? 1 : 4;
    float max_ha_blend = (pc.out_scale == 1) ? 0.85 : 1.0;

    float S0[4], S0_cov[4], Sx[4], Sy[4], Sxx[4], Sxy[4], Syy[4], T0[4], Tx[4], Ty[4], Sw2[4], vmin[4], vmax[4];
    float Sqx[4], Sqy[4], Sqq[4], Tq[4];
    float y_base[4], x_base[4];
    for (int p = 0; p < 4; ++p) {
        S0[p] = 0.0; S0_cov[p] = 0.0; Sx[p] = 0.0; Sy[p] = 0.0;
        Sxx[p] = 0.0; Sxy[p] = 0.0; Syy[p] = 0.0;
        Sqx[p] = 0.0; Sqy[p] = 0.0; Sqq[p] = 0.0; Tq[p] = 0.0;
        T0[p] = 0.0; Tx[p] = 0.0; Ty[p] = 0.0;
        Sw2[p] = 0.0; vmin[p] = 1e30; vmax[p] = -1e30;
        y_base[p] = float(Y1) + ((p >= 2) ? 0.5 : 0.0);
        x_base[p] = float(X1) + (((p & 1) != 0) ? 0.5 : 0.0);
    }

    int n_1x = pc.H1 * pc.W1;
    int n_half = pc.Hh * pc.Wh;

    for (int n = 0; n < pc.N; ++n) {
        vec4 fp0 = v3_guides[4 + 3 * n + 0];
        vec4 fp1 = v3_guides[4 + 3 * n + 1];
        float fw = fp0.x;
        if (fw <= 0.0) continue;
        float rv_n = fp0.y, sh_n = fp0.z, sat_lo_n = fp0.w;
        float sat_ispan_n = fp1.x;
        bool use_rob = (fp1.y > 0.5);
        bool unit_m = (pc.is_virtual_nd != 0) || (fp1.z > 0.5);
        bool has_fl = (fp1.w > 0.5);

        int fbase = n * n_1x;
        int flbase = n * n_half;

        float sy[4], sx[4], mwp[4];
        uint act_mask = 0u;
        float max_mw_n = 0.0;
        for (int p = 0; p < p_cnt; ++p) {
            vec4 fm = (unit_m && !has_fl) ? vec4(0.0, 0.0, 1.0, 0.0) : sample_half(flbase, y_base[p], x_base[p]);
            float mw = (unit_m ? 1.0 : fm.z) * fw;
            mwp[p] = mw;
            if (mw < 0.01) continue;
            max_mw_n = max(max_mw_n, mw);
            float dy = has_fl ? (2.0 * fm.x) : 0.0;
            float dx = has_fl ? (2.0 * fm.y) : 0.0;
            precise float syv = (float(Y1 + pc.origin_y) + (y_base[p] - float(Y1)) + dy) - float(pc.origin_y);
            precise float sxv = (float(X1 + pc.origin_x) + (x_base[p] - float(X1)) + dx) - float(pc.origin_x);
            sy[p] = syv; sx[p] = sxv;
            if (syv >= -0.5 && syv <= float(pc.H1) - 0.5 && sxv >= -0.5 && sxv <= float(pc.W1) - 0.5) {
                act_mask |= (1u << uint(p));
            }
        }
        if (act_mask == 0u) continue;

        float inv_var_rel = 1.0, inv_wvar = 1.0;
        float thr_n = thr_base;
        if (pc.is_aeb != 0 && pc.is_virtual_nd == 0) {
            float v_n = rv_n + sh_n * a_pos;
            if (v_ref > 1e-12 && v_n > 1e-12) {
                inv_var_rel = clamp(v_ref / v_n, 0.004, 64.0);
                inv_wvar = 1.0 / inv_var_rel;
            }
            if (use_rob) thr_n = 3.5 * sqrt(max(0.0, v_n + q_luma_var * nlt_sq)) + 0.025 * a_pos;
        }

        float min_sy = 1e9, max_sy = -1e9, min_sx = 1e9, max_sx = -1e9;
        for (int p = 0; p < p_cnt; ++p) {
            if ((act_mask & (1u << uint(p))) == 0u) continue;
            min_sy = min(min_sy, sy[p]); max_sy = max(max_sy, sy[p]);
            min_sx = min(min_sx, sx[p]); max_sx = max(max_sx, sx[p]);
        }
        int r_lo = max(0, int(floor(min_sy)) - 2);
        int r_hi = min(pc.H1 - 1, int(floor(max_sy)) + 3);
        int c_lo = max(0, int(floor(min_sx)) - 2);
        int c_hi = min(pc.W1 - 1, int(floor(max_sx)) + 3);

        float nyq_slack = 0.0;
        if (p_cnt == 4 && use_rob && gq_cell >= 0.25 && max_mw_n >= 0.75 * fw) {
            float g_mn1 = 1e30, g_mn2 = 1e30, g_mx1 = -1e30, g_mx2 = -1e30;
            int g_cnt_s = 0;
            for (int rr = r_lo; rr <= r_hi; ++rr) {
                int par = ((rr & 1) == 0) ? g_col0 : g_col1;
                int c_s = c_lo + (((c_lo & 1) != par) ? 1 : 0);
                for (int cc = c_s; cc <= c_hi; cc += 2) {
                    float gv = frames_all[fbase + rr * pc.W1 + cc];
                    if (gv >= sat_lo_n) continue;
                    if (gv < g_mn1) { g_mn2 = g_mn1; g_mn1 = gv; } else if (gv < g_mn2) { g_mn2 = gv; }
                    if (gv > g_mx1) { g_mx2 = g_mx1; g_mx1 = gv; } else if (gv > g_mx2) { g_mx2 = gv; }
                    ++g_cnt_s;
                }
            }
            if (g_cnt_s >= 4 && g_mx2 > g_mn2) {
                float stat_g = clamp((max_mw_n / fw - 0.75) * (1.0 / 0.20), 0.0, 1.0);
                nyq_slack = 0.90 * (g_mx2 - g_mn2) * stat_g * clamp((gq_cell - 0.25) * 2.5, 0.0, 1.0);
            }
        }
        float thr_eff = thr_n + max((max_mw_n >= 0.55 * fw) ? osc_slack_hi : osc_slack_lo, nyq_slack);

        for (int rr = r_lo; rr <= r_hi; ++rr) {
            int par = ((rr & 1) == 0) ? g_col0 : g_col1;
            int cc_start = c_lo + (((c_lo & 1) != par) ? 1 : 0);
            for (int cc = cc_start; cc <= c_hi; cc += 2) {
                float v = frames_all[fbase + rr * pc.W1 + cc];
                float st = (v > sat_lo_n) ? sat_taper(v, sat_lo_n, sat_ispan_n) : 1.0;
                float rob = 1.0;
                if (use_rob && (anchor < 0.82 * sat0 && v < 0.82 * sat0)) {
                    float ad = abs(v - ha_c);
                    if (ad > thr_eff) { float q = thr_eff / ad; rob = q * q * q; }
                }
                float w_cov_base = st * rob;
                float w_base = inv_var_rel * w_cov_base;
                for (int p = 0; p < p_cnt; ++p) {
                    if ((act_mask & (1u << uint(p))) == 0u) continue;
                    float yy = float(rr) - sy[p];
                    float xx = float(cc) - sx[p];
                    float d = axx * xx * xx + 2.0 * axy * xx * yy + ayy * yy * yy;
                    if (d >= 9.0) continue;
                    float tap_w = 1.0;
                    if (d > 6.0) {
                        float tt = (d - 6.0) * (1.0 / 3.0);
                        tap_w = 1.0 - tt * tt * (3.0 - 2.0 * tt);
                    }
                    float k_tap = fast_exp_neg(0.5 * d) * tap_w;
                    float w = mwp[p] * w_base * k_tap;
                    if (w <= 1e-12) continue;
                    S0_cov[p] += mwp[p] * w_cov_base * k_tap;
                    S0[p] += w; Sx[p] += w * xx; Sy[p] += w * yy;
                    Sxx[p] += w * xx * xx; Sxy[p] += w * xx * yy; Syy[p] += w * yy * yy;
                    if (use_curv) {
                        float un = nx_c * xx + ny_c * yy;
                        float q = 0.5 * un * un;
                        Sqx[p] += w * q * xx; Sqy[p] += w * q * yy;
                        Sqq[p] += w * q * q; Tq[p] += w * q * v;
                    }
                    T0[p] += w * v; Tx[p] += w * xx * v; Ty[p] += w * yy * v;
                    Sw2[p] += w * w * inv_wvar;
                    vmin[p] = min(vmin[p], v);
                    vmax[p] = max(vmax[p], v);
                }
            }
        }
    }

    float g_s0_cell = 0.0;
    if (p_cnt == 4) {
        float min_s0_cell = min(min(S0_cov[0], S0_cov[1]), min(S0_cov[2], S0_cov[3])) * area_norm;
        float ts_cell = clamp((min_s0_cell - 0.20) * (1.0 / 0.65), 0.0, 1.0);
        g_s0_cell = ts_cell * ts_cell * (3.0 - 2.0 * ts_cell);
    }

    int W_out = pc.W1 * pc.out_scale;
    for (int p = 0; p < p_cnt; ++p) {
        float phi_fisher = 0.0, eta_px = 1.0, g_val = 0.0;
        float ha_val = ha_keys[p];
        float a_ha_blend = 0.0;
        if (pc.out_scale == 2 && p_cnt == 4) {
            float gq = sample_half(0, y_base[p], x_base[p]).w;
            a_ha_blend = 1.0 - gq * g_s0_cell;
        } else {
            a_ha_blend = (1.5 - S0_cov[p]) / 1.1;
        }
        if (S0[p] > 1e-8) {
            float inv_s0 = 1.0 / S0[p];
            float g_nw = T0[p] * inv_s0;
            float eta_nw = clamp(Sw2[p] * inv_s0 * inv_s0, 1e-4, 1.0);
            float mx = Sx[p] * inv_s0, my = Sy[p] * inv_s0;
            float F00 = max(0.0, Sxx[p] - Sx[p] * mx);
            float F01 = Sxy[p] - Sx[p] * my;
            float F11 = max(0.0, Syy[p] - Sy[p] * my);
            float tr_f = (F00 + F11) * inv_s0;
            float df_f = (F00 - F11) * inv_s0;
            float s01 = (2.0 * F01) * inv_s0;
            float disc = sqrt(max(0.0, df_f * df_f + s01 * s01));
            float lam_min = max(0.0, 0.5 * (tr_f - disc));
            float anis_scale = 1.0 - 0.55 * (use_curv ? anis : 0.0);
            phi_fisher = clamp((lam_min * area_norm) / (0.16 * anis_scale), 0.0, 1.0) *
                         clamp((max(S0[p], S0_cov[p]) * area_norm) / (3.0 * anis_scale), 0.0, 1.0);

            float reg = (use_curv ? 0.008 : 0.02) * S0[p] * inv_area;
            float F00_r = F00 + reg, F11_r = F11 + reg;
            float det_r = max(1e-12, F00_r * F11_r - F01 * F01);
            float rx_t = Tx[p] - mx * T0[p], ry_t = Ty[p] - my * T0[p];
            float bx = (F11_r * rx_t - F01 * ry_t) / det_r;
            float by = (F00_r * ry_t - F01 * rx_t) / det_r;
            float q_lev = max(0.0, S0[p] * (F11_r * mx * mx - 2.0 * F01 * mx * my + F00_r * my * my) / det_r);
            float lev_cap = (q_lev > 0.5) ? sqrt(0.5 / q_lev) : 1.0;
            float alpha_ll = phi_fisher * lev_cap;
            float delta_g = -alpha_ll * (bx * mx + by * my);
            float extra_var = alpha_ll * alpha_ll * q_lev;
            if (use_curv && S0[p] * area_norm > 0.85) {
                float inv_area2 = inv_area * inv_area;
                float Sq = 0.5 * (nx_c * nx_c * Sxx[p] + 2.0 * nx_c * ny_c * Sxy[p] + ny_c * ny_c * Syy[p]);
                float mu_q = Sq * inv_s0;
                float cqx = Sqx[p] - mu_q * Sx[p], cqy = Sqy[p] - mu_q * Sy[p];
                float cqq = max(0.0, Sqq[p] - mu_q * Sq);
                float rq = Tq[p] - mu_q * T0[p];
                float gx_q = (F11_r * cqx - F01 * cqy) / det_r;
                float gy_q = (F00_r * cqy - F01 * cqx) / det_r;
                float Dq = max(0.0, cqq - (gx_q * cqx + gy_q * cqy));
                float Dq_r = Dq + 0.003 * S0[p] * inv_area2;
                float rq_orth = rq - (bx * cqx + by * cqy);
                float bq = rq_orth / Dq_r;
                float q0_orth = -mu_q + gx_q * mx + gy_q * my;
                float q_lev_q = max(0.0, S0[p] * q0_orth * q0_orth / Dq_r);
                float lev_cap_q = (q_lev_q > 0.35) ? sqrt(0.35 / q_lev_q) : 1.0;
                float gate_q = clamp((anis - 0.25) * 2.0, 0.0, 1.0) * clamp(Dq / (0.004 * S0[p] * inv_area2), 0.0, 1.0);
                float alpha_q = alpha_ll * gate_q * lev_cap_q;
                delta_g += alpha_q * bq * q0_orth;
                extra_var += alpha_q * alpha_q * q_lev_q;
            }
            g_val = clamp(g_nw + delta_g, vmin[p], vmax[p]);

            float a_ha = (pc.is_clean_plate != 0 || pc.is_virtual_nd != 0 || pc.disable_ha_fallback != 0)
                ? 0.0 : clamp(a_ha_blend, 0.0, max_ha_blend);
            if (a_ha > 1e-4) g_val += a_ha * (ha_val - g_val);
            eta_px = (1.0 - a_ha) * (1.0 - a_ha) * eta_nw * (1.0 + extra_var) + a_ha * a_ha * 0.55;
        } else {
            phi_fisher = 0.0;
            eta_px = 1.0;
            if (pc.is_clean_plate != 0 || pc.is_virtual_nd != 0) {
                g_val = g0_ha_1x[clamp(int(y_base[p] + 0.5), 0, pc.H1 - 1) * pc.W1 + clamp(int(x_base[p] + 0.5), 0, pc.W1 - 1)];
            } else {
                g_val = ha_val;
            }
        }
        int Yo = (pc.out_scale == 2) ? (2 * Y1 + (p >> 1)) : Y1;
        int Xo = (pc.out_scale == 2) ? (2 * X1 + (p & 1)) : X1;
        int out_idx = Yo * W_out + Xo;
        if (!eta_only) {
            green_out[out_idx] = g_val;
            if (pc.fcomp_off_eta > 0) fcomp_eta_out[out_idx] = 1.0 - phi_fisher;
        }
        if (p == 0 && is_eta_site) {
            int eta_base = (pc.fcomp_off_eta > 0) ? pc.fcomp_off_eta : 0;
            int ey = clamp(Y1 >> 2, 0, pc.Eh - 1);
            int ex = clamp(X1 >> 2, 0, pc.Ew - 1);
            fcomp_eta_out[eta_base + ey * pc.Ew + ex] = eta_px;
        }
    }
}
"""

SHADERS["k_xt_green"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float frames_all[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flows_all[]; };
layout(set = 0, binding = 2) readonly buffer B2 { vec4 v3_guides[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float g0_ha_1x[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float green_out[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float fcomp_eta_out[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, Ew, Eh, N, out_scale;
    int origin_y, origin_x, is_bayer, is_clean_plate;
    int is_virtual_nd, is_aeb, any_rob, fcomp_off_eta;
    uint cfa0, cfa1, cfa2;
    int disable_ha_fallback;
} pc;

uint cfa_at(int r, int c) {
    int idx = (r % 6) * 6 + (c % 6);
    uint w = (idx < 16) ? pc.cfa0 : ((idx < 32) ? pc.cfa1 : pc.cfa2);
    return (w >> uint((idx & 15) * 2)) & 3u;
}

float eval_nlt_sq(float s0, float s1, float s2, float iv) {
    float x = clamp(iv, 0.0, 1.0);
    return max(0.0, s0 + x * (s1 + x * s2));
}

float sat_taper(float v, float lo, float inv_span) {
    float t = (v - lo) * inv_span;
    if (t >= 1.0) return 1e-4;
    return max(1e-4, 0.5 * (1.0 + cos(3.14159265 * t)));
}

vec4 sample_half(int base, float y1, float x1) {
    if (pc.Hh < 2 || pc.Wh < 2) return flows_all[base];
    float yc = clamp(0.5 * y1 - 0.25, 0.0, float(pc.Hh - 1));
    float xc = clamp(0.5 * x1 - 0.25, 0.0, float(pc.Wh - 1));
    int y0 = clamp(int(yc), 0, pc.Hh - 2);
    int x0 = clamp(int(xc), 0, pc.Wh - 2);
    int y1i = min(y0 + 1, pc.Hh - 1);
    int x1i = min(x0 + 1, pc.Wh - 1);
    float fy = clamp(yc - float(y0), 0.0, 1.0);
    float fx = clamp(xc - float(x0), 0.0, 1.0);
    int idx0 = base + y0 * pc.Wh + x0;
    int idx1 = base + y1i * pc.Wh + x0;
    vec4 v0 = mix(flows_all[idx0], flows_all[idx0 + 1], fx);
    vec4 v1 = mix(flows_all[idx1], flows_all[idx1 + 1], fx);
    return mix(v0, v1, fy);
}

float ha_at(int yy, int xx) {
    return g0_ha_1x[clamp(yy, 0, pc.H1 - 1) * pc.W1 + clamp(xx, 0, pc.W1 - 1)];
}

float mono5(float u0, float u1, float u2, float u3, float u4, float min_tv) {
    float tv = abs(u1 - u0) + abs(u2 - u1) + abs(u3 - u2) + abs(u4 - u3);
    if (tv <= min_tv) return 0.0;
    return clamp((tv - abs(u4 - u0)) / tv, 0.0, 1.0);
}

void main() {
    int X1 = int(gl_GlobalInvocationID.x);
    int Y1 = int(gl_GlobalInvocationID.y);
    if (X1 >= pc.W1 || Y1 >= pc.H1) return;

    bool eta_only = (pc.fcomp_off_eta < 0);
    bool is_eta_site = (((Y1 | X1) & 3) == 0);
    if (eta_only && !is_eta_site) return;

    vec4 c0 = v3_guides[0];
    vec4 c2 = v3_guides[2];
    vec4 c3 = v3_guides[3];
    float sig0_ref = c0.x, gain_ref = c0.y, sat0 = c0.z;
    float q_luma_var = c2.z;
    float q_nlt_s0 = c3.x, q_nlt_s1 = c3.y, q_nlt_s2 = c3.z;

    float ha_c = ha_at(Y1, X1);
    float mn3 = ha_c, mx3 = ha_c;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float hv = ha_at(Y1 + dy, X1 + dx);
            mn3 = min(mn3, hv);
            mx3 = max(mx3, hv);
        }
    }
    float c_loc = mx3 - mn3;
    float ha_pos = max(0.0, ha_c);
    float min_tv = max(0.04 * ha_pos, 8.0 * sqrt(max(1e-12, sig0_ref + gain_ref * ha_pos)));
    float gm2x = ha_at(Y1, X1 - 2), gm1x = ha_at(Y1, X1 - 1), gp1x = ha_at(Y1, X1 + 1), gp2x = ha_at(Y1, X1 + 2);
    float gm2y = ha_at(Y1 - 2, X1), gm1y = ha_at(Y1 - 1, X1), gp1y = ha_at(Y1 + 1, X1), gp2y = ha_at(Y1 + 2, X1);
    float rho_hv = max(mono5(gm2x, gm1x, ha_c, gp1x, gp2x, min_tv), mono5(gm2y, gm1y, ha_c, gp1y, gp2y, min_tv));
    float ha_keys[4] = float[4](ha_c, ha_c, ha_c, ha_c);
    if (pc.out_scale == 2 && !eta_only) {
        float g01 = gp1x, g10 = gp1y, g11 = ha_at(Y1 + 1, X1 + 1);
        ha_keys[1] = clamp((-gm1x + 9.0 * ha_c + 9.0 * g01 - gp2x) * 0.0625, min(ha_c, g01), max(ha_c, g01));
        ha_keys[2] = clamp((-gm1y + 9.0 * ha_c + 9.0 * g10 - gp2y) * 0.0625, min(ha_c, g10), max(ha_c, g10));
        float rv4[4];
        for (int kr = -1; kr <= 2; ++kr) {
            rv4[kr + 1] = (-ha_at(Y1 + kr, X1 - 1) + 9.0 * ha_at(Y1 + kr, X1) +
                           9.0 * ha_at(Y1 + kr, X1 + 1) - ha_at(Y1 + kr, X1 + 2)) * 0.0625;
        }
        float mn2 = min(min(ha_c, g01), min(g10, g11));
        float mx2 = max(max(ha_c, g01), max(g10, g11));
        ha_keys[3] = clamp((-rv4[0] + 9.0 * rv4[1] + 9.0 * rv4[2] - rv4[3]) * 0.0625, mn2, mx2);
    }

    int cov_off = 4 + 3 * pc.N;
    int hi = clamp(Y1 >> 1, 0, max(0, pc.Hh - 1)) * max(1, pc.Wh) + clamp(X1 >> 1, 0, max(0, pc.Wh - 1));
    vec4 cg = v3_guides[cov_off + hi];
    float anchor = cg.w;
    float a_pos = max(0.0, ha_c);
    float v_ref = sig0_ref + gain_ref * a_pos;
    float gq_cell = (pc.out_scale == 2 && !eta_only) ? sample_half(0, float(Y1), float(X1)).w : 0.0;
    float snr_cell = max(0.0, c_loc * c_loc - 16.0 * v_ref) / max(1e-10, 64.0 * v_ref);
    float detail_g = snr_cell / (1.0 + snr_cell);
    float w_2x = (pc.out_scale == 2 && !eta_only) ? (gq_cell * detail_g) : 0.0;
    float axx = (pc.out_scale == 2) ? (cg.x + w_2x * (22.0 - cg.x)) : (0.72 * cg.x);
    float axy = (pc.out_scale == 2) ? (cg.y * (1.0 - w_2x)) : (0.72 * cg.y);
    float ayy = (pc.out_scale == 2) ? (cg.z + w_2x * (22.0 - cg.z)) : (0.72 * cg.z);
    float area_norm = (pc.out_scale == 2 && !eta_only) ? max(1.0, 0.5 * (axx + ayy) * (1.0 / 6.57)) : 1.0;
    float inv_area = 1.0 / max(1.0, area_norm);
    float tr_a = axx + ayy, df_a = axx - ayy;
    float disc_a = sqrt(max(0.0, df_a * df_a + 4.0 * axy * axy));
    float anis = disc_a / max(1e-6, tr_a);
    bool use_curv = (pc.N >= 3) && (pc.is_clean_plate == 0) && (pc.is_virtual_nd == 0) && (anis > 0.25) && (rho_hv <= 0.35) && (w_2x < 0.45);
    float nx_c = 1.0, ny_c = 0.0;
    if (use_curv) {
        float vx = (df_a >= 0.0) ? (df_a + disc_a) : (2.0 * axy);
        float vy = (df_a >= 0.0) ? (2.0 * axy) : (disc_a - df_a);
        float inv_vn = 1.0 / sqrt(max(1e-18, vx * vx + vy * vy));
        nx_c = vx * inv_vn; ny_c = vy * inv_vn;
    }
    float nlt_sq = (q_luma_var > 0.0) ? eval_nlt_sq(q_nlt_s0, q_nlt_s1, q_nlt_s2, a_pos) : 0.0;
    float thr_base = (pc.is_aeb == 0 && pc.any_rob != 0)
        ? (3.5 * sqrt(max(0.0, v_ref + q_luma_var * nlt_sq)) + 0.025 * a_pos) : 0.0;
    float osc_slack_hi = 0.65 * c_loc + 0.35 * rho_hv * max(0.25 * a_pos, c_loc);
    float osc_slack_lo = 0.15 * c_loc;

    int p_cnt = (eta_only || pc.out_scale == 1) ? 1 : 4;
    float max_ha_blend = (pc.out_scale == 1) ? 0.85 : 1.0;

    float S0[4], S0_cov[4], Sx[4], Sy[4], Sxx[4], Sxy[4], Syy[4], T0[4], Tx[4], Ty[4], Sw2[4], vmin[4], vmax[4];
    float Sqx[4], Sqy[4], Sqq[4], Tq[4];
    float y_base[4], x_base[4];
    for (int p = 0; p < 4; ++p) {
        S0[p] = 0.0; S0_cov[p] = 0.0; Sx[p] = 0.0; Sy[p] = 0.0;
        Sxx[p] = 0.0; Sxy[p] = 0.0; Syy[p] = 0.0;
        Sqx[p] = 0.0; Sqy[p] = 0.0; Sqq[p] = 0.0; Tq[p] = 0.0;
        T0[p] = 0.0; Tx[p] = 0.0; Ty[p] = 0.0;
        Sw2[p] = 0.0; vmin[p] = 1e30; vmax[p] = -1e30;
        y_base[p] = float(Y1) + ((p >= 2) ? 0.5 : 0.0);
        x_base[p] = float(X1) + (((p & 1) != 0) ? 0.5 : 0.0);
    }

    int n_1x = pc.H1 * pc.W1;
    int n_half = pc.Hh * pc.Wh;

    for (int n = 0; n < pc.N; ++n) {
        vec4 fp0 = v3_guides[4 + 3 * n + 0];
        vec4 fp1 = v3_guides[4 + 3 * n + 1];
        float fw = fp0.x;
        if (fw <= 0.0) continue;
        float rv_n = fp0.y, sh_n = fp0.z, sat_lo_n = fp0.w;
        float sat_ispan_n = fp1.x;
        bool use_rob = (fp1.y > 0.5);
        bool unit_m = (pc.is_virtual_nd != 0) || (fp1.z > 0.5);
        bool has_fl = (fp1.w > 0.5);

        int fbase = n * n_1x;
        int flbase = n * n_half;

        float sy[4], sx[4], mwp[4];
        uint act_mask = 0u;
        float max_mw_n = 0.0;
        for (int p = 0; p < p_cnt; ++p) {
            vec4 fm = (unit_m && !has_fl) ? vec4(0.0, 0.0, 1.0, 0.0) : sample_half(flbase, y_base[p], x_base[p]);
            float mw = (unit_m ? 1.0 : fm.z) * fw;
            mwp[p] = mw;
            if (mw < 0.01) continue;
            max_mw_n = max(max_mw_n, mw);
            float dy = has_fl ? (2.0 * fm.x) : 0.0;
            float dx = has_fl ? (2.0 * fm.y) : 0.0;
            precise float syv = (float(Y1 + pc.origin_y) + (y_base[p] - float(Y1)) + dy) - float(pc.origin_y);
            precise float sxv = (float(X1 + pc.origin_x) + (x_base[p] - float(X1)) + dx) - float(pc.origin_x);
            sy[p] = syv; sx[p] = sxv;
            if (syv >= -0.5 && syv <= float(pc.H1) - 0.5 && sxv >= -0.5 && sxv <= float(pc.W1) - 0.5) {
                act_mask |= (1u << uint(p));
            }
        }
        if (act_mask == 0u) continue;

        float inv_var_rel = 1.0, inv_wvar = 1.0;
        float thr_n = thr_base;
        if (pc.is_aeb != 0 && pc.is_virtual_nd == 0) {
            float v_n = rv_n + sh_n * a_pos;
            if (v_ref > 1e-12 && v_n > 1e-12) {
                inv_var_rel = clamp(v_ref / v_n, 0.004, 64.0);
                inv_wvar = 1.0 / inv_var_rel;
            }
            if (use_rob) thr_n = 3.5 * sqrt(max(0.0, v_n + q_luma_var * nlt_sq)) + 0.025 * a_pos;
        }

        float min_sy = 1e9, max_sy = -1e9, min_sx = 1e9, max_sx = -1e9;
        for (int p = 0; p < p_cnt; ++p) {
            if ((act_mask & (1u << uint(p))) == 0u) continue;
            min_sy = min(min_sy, sy[p]); max_sy = max(max_sy, sy[p]);
            min_sx = min(min_sx, sx[p]); max_sx = max(max_sx, sx[p]);
        }
        int r_lo = max(0, int(floor(min_sy)) - 2);
        int r_hi = min(pc.H1 - 1, int(floor(max_sy)) + 3);
        int c_lo = max(0, int(floor(min_sx)) - 2);
        int c_hi = min(pc.W1 - 1, int(floor(max_sx)) + 3);

        float nyq_slack = 0.0;
        if (p_cnt == 4 && use_rob && gq_cell >= 0.25 && max_mw_n >= 0.75 * fw) {
            float g_mn1 = 1e30, g_mn2 = 1e30, g_mx1 = -1e30, g_mx2 = -1e30;
            int g_cnt_s = 0;
            for (int rr = r_lo; rr <= r_hi; ++rr) {
                for (int cc = c_lo; cc <= c_hi; ++cc) {
                    if (cfa_at(rr, cc) != 1u) continue;
                    float gv = frames_all[fbase + rr * pc.W1 + cc];
                    if (gv >= sat_lo_n) continue;
                    if (gv < g_mn1) { g_mn2 = g_mn1; g_mn1 = gv; } else if (gv < g_mn2) { g_mn2 = gv; }
                    if (gv > g_mx1) { g_mx2 = g_mx1; g_mx1 = gv; } else if (gv > g_mx2) { g_mx2 = gv; }
                    ++g_cnt_s;
                }
            }
            if (g_cnt_s >= 4 && g_mx2 > g_mn2) {
                float stat_g = clamp((max_mw_n / fw - 0.75) * (1.0 / 0.20), 0.0, 1.0);
                nyq_slack = 0.90 * (g_mx2 - g_mn2) * stat_g * clamp((gq_cell - 0.25) * 2.5, 0.0, 1.0);
            }
        }
        float thr_eff = thr_n + max((max_mw_n >= 0.55 * fw) ? osc_slack_hi : osc_slack_lo, nyq_slack);

        for (int rr = r_lo; rr <= r_hi; ++rr) {
            for (int cc = c_lo; cc <= c_hi; ++cc) {
                if (cfa_at(rr, cc) != 1u) continue;
                float v = frames_all[fbase + rr * pc.W1 + cc];
                float st = (v > sat_lo_n) ? sat_taper(v, sat_lo_n, sat_ispan_n) : 1.0;
                float rob = 1.0;
                if (use_rob && (anchor < 0.82 * sat0 && v < 0.82 * sat0)) {
                    float ad = abs(v - ha_c);
                    if (ad > thr_eff) { float q = thr_eff / ad; rob = q * q * q; }
                }
                float w_cov_base = st * rob;
                float w_base = inv_var_rel * w_cov_base;
                for (int p = 0; p < p_cnt; ++p) {
                    if ((act_mask & (1u << uint(p))) == 0u) continue;
                    float yy = float(rr) - sy[p];
                    float xx = float(cc) - sx[p];
                    float d = axx * xx * xx + 2.0 * axy * xx * yy + ayy * yy * yy;
                    if (d >= 9.0) continue;
                    float tap_w = 1.0;
                    if (d > 6.0) {
                        float tt = (d - 6.0) * (1.0 / 3.0);
                        tap_w = 1.0 - tt * tt * (3.0 - 2.0 * tt);
                    }
                    float k_tap = fast_exp_neg(0.5 * d) * tap_w;
                    float w = mwp[p] * w_base * k_tap;
                    if (w <= 1e-12) continue;
                    S0_cov[p] += mwp[p] * w_cov_base * k_tap;
                    S0[p] += w; Sx[p] += w * xx; Sy[p] += w * yy;
                    Sxx[p] += w * xx * xx; Sxy[p] += w * xx * yy; Syy[p] += w * yy * yy;
                    if (use_curv) {
                        float un = nx_c * xx + ny_c * yy;
                        float q = 0.5 * un * un;
                        Sqx[p] += w * q * xx; Sqy[p] += w * q * yy;
                        Sqq[p] += w * q * q; Tq[p] += w * q * v;
                    }
                    T0[p] += w * v; Tx[p] += w * xx * v; Ty[p] += w * yy * v;
                    Sw2[p] += w * w * inv_wvar;
                    vmin[p] = min(vmin[p], v);
                    vmax[p] = max(vmax[p], v);
                }
            }
        }
    }

    float g_s0_cell = 0.0;
    if (p_cnt == 4) {
        float min_s0_cell = min(min(S0_cov[0], S0_cov[1]), min(S0_cov[2], S0_cov[3])) * area_norm;
        float ts_cell = clamp((min_s0_cell - 0.20) * (1.0 / 0.65), 0.0, 1.0);
        g_s0_cell = ts_cell * ts_cell * (3.0 - 2.0 * ts_cell);
    }

    int W_out = pc.W1 * pc.out_scale;
    for (int p = 0; p < p_cnt; ++p) {
        float phi_fisher = 0.0, eta_px = 1.0, g_val = 0.0;
        float ha_val = ha_keys[p];
        float a_ha_blend = 0.0;
        if (pc.out_scale == 2 && p_cnt == 4) {
            float gq = sample_half(0, y_base[p], x_base[p]).w;
            a_ha_blend = 1.0 - gq * g_s0_cell;
        } else {
            a_ha_blend = (1.5 - S0_cov[p]) / 1.1;
        }
        if (S0[p] > 1e-8) {
            float inv_s0 = 1.0 / S0[p];
            float g_nw = T0[p] * inv_s0;
            float eta_nw = clamp(Sw2[p] * inv_s0 * inv_s0, 1e-4, 1.0);
            float mx = Sx[p] * inv_s0, my = Sy[p] * inv_s0;
            float F00 = max(0.0, Sxx[p] - Sx[p] * mx);
            float F01 = Sxy[p] - Sx[p] * my;
            float F11 = max(0.0, Syy[p] - Sy[p] * my);
            float tr_f = (F00 + F11) * inv_s0;
            float df_f = (F00 - F11) * inv_s0;
            float s01 = (2.0 * F01) * inv_s0;
            float disc = sqrt(max(0.0, df_f * df_f + s01 * s01));
            float lam_min = max(0.0, 0.5 * (tr_f - disc));
            float anis_scale = 1.0 - 0.55 * (use_curv ? anis : 0.0);
            phi_fisher = clamp((lam_min * area_norm) / (0.16 * anis_scale), 0.0, 1.0) *
                         clamp((max(S0[p], S0_cov[p]) * area_norm) / (3.0 * anis_scale), 0.0, 1.0);

            float reg = (use_curv ? 0.008 : 0.02) * S0[p] * inv_area;
            float F00_r = F00 + reg, F11_r = F11 + reg;
            float det_r = max(1e-12, F00_r * F11_r - F01 * F01);
            float rx_t = Tx[p] - mx * T0[p], ry_t = Ty[p] - my * T0[p];
            float bx = (F11_r * rx_t - F01 * ry_t) / det_r;
            float by = (F00_r * ry_t - F01 * rx_t) / det_r;
            float q_lev = max(0.0, S0[p] * (F11_r * mx * mx - 2.0 * F01 * mx * my + F00_r * my * my) / det_r);
            float lev_cap = (q_lev > 0.5) ? sqrt(0.5 / q_lev) : 1.0;
            float alpha_ll = phi_fisher * lev_cap;
            float delta_g = -alpha_ll * (bx * mx + by * my);
            float extra_var = alpha_ll * alpha_ll * q_lev;
            if (use_curv && S0[p] * area_norm > 0.85) {
                float inv_area2 = inv_area * inv_area;
                float Sq = 0.5 * (nx_c * nx_c * Sxx[p] + 2.0 * nx_c * ny_c * Sxy[p] + ny_c * ny_c * Syy[p]);
                float mu_q = Sq * inv_s0;
                float cqx = Sqx[p] - mu_q * Sx[p], cqy = Sqy[p] - mu_q * Sy[p];
                float cqq = max(0.0, Sqq[p] - mu_q * Sq);
                float rq = Tq[p] - mu_q * T0[p];
                float gx_q = (F11_r * cqx - F01 * cqy) / det_r;
                float gy_q = (F00_r * cqy - F01 * cqx) / det_r;
                float Dq = max(0.0, cqq - (gx_q * cqx + gy_q * cqy));
                float Dq_r = Dq + 0.003 * S0[p] * inv_area2;
                float rq_orth = rq - (bx * cqx + by * cqy);
                float bq = rq_orth / Dq_r;
                float q0_orth = -mu_q + gx_q * mx + gy_q * my;
                float q_lev_q = max(0.0, S0[p] * q0_orth * q0_orth / Dq_r);
                float lev_cap_q = (q_lev_q > 0.35) ? sqrt(0.35 / q_lev_q) : 1.0;
                float gate_q = clamp((anis - 0.25) * 2.0, 0.0, 1.0) * clamp(Dq / (0.004 * S0[p] * inv_area2), 0.0, 1.0);
                float alpha_q = alpha_ll * gate_q * lev_cap_q;
                delta_g += alpha_q * bq * q0_orth;
                extra_var += alpha_q * alpha_q * q_lev_q;
            }
            g_val = clamp(g_nw + delta_g, vmin[p], vmax[p]);

            float a_ha = (pc.is_clean_plate != 0 || pc.is_virtual_nd != 0 || pc.disable_ha_fallback != 0)
                ? 0.0 : clamp(a_ha_blend, 0.0, max_ha_blend);
            if (a_ha > 1e-4) g_val += a_ha * (ha_val - g_val);
            eta_px = (1.0 - a_ha) * (1.0 - a_ha) * eta_nw * (1.0 + extra_var) + a_ha * a_ha * 0.55;
        } else {
            phi_fisher = 0.0;
            eta_px = 1.0;
            if (pc.is_clean_plate != 0 || pc.is_virtual_nd != 0) {
                g_val = g0_ha_1x[clamp(int(y_base[p] + 0.5), 0, pc.H1 - 1) * pc.W1 + clamp(int(x_base[p] + 0.5), 0, pc.W1 - 1)];
            } else {
                g_val = ha_val;
            }
        }
        int Yo = (pc.out_scale == 2) ? (2 * Y1 + (p >> 1)) : Y1;
        int Xo = (pc.out_scale == 2) ? (2 * X1 + (p & 1)) : X1;
        int out_idx = Yo * W_out + Xo;
        if (!eta_only) {
            green_out[out_idx] = g_val;
            if (pc.fcomp_off_eta > 0) fcomp_eta_out[out_idx] = 1.0 - phi_fisher;
        }
        if (p == 0 && is_eta_site) {
            int eta_base = (pc.fcomp_off_eta > 0) ? pc.fcomp_off_eta : 0;
            int ey = clamp(Y1 >> 2, 0, pc.Eh - 1);
            int ex = clamp(X1 >> 2, 0, pc.Ew - 1);
            fcomp_eta_out[eta_base + ey * pc.Ew + ex] = eta_px;
        }
    }
}
"""

SHADERS["k_v3_chroma"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float frames_all[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flows_all[]; };
layout(set = 0, binding = 2) readonly buffer B2 { vec4 v3_guides[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float green_in[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { uint dR_u32[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { uint dB_u32[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, N, out_scale, full_H1, full_W1;
    int origin_y, origin_x, is_bayer, is_xtrans;
    int is_virtual_nd, is_aeb, any_rob, is_astro;
    uint cfa0, cfa1, cfa2;
    int emit_fold_pilots;
} pc;

uint cfa_bayer_at(int r, int c) {
    int idx = (r & 1) * 6 + (c & 1);
    return (pc.cfa0 >> uint(idx * 2)) & 3u;
}

float eval_nlt_sq(float s0, float s1, float s2, float iv) {
    float x = clamp(iv, 0.0, 1.0);
    return max(0.0, s0 + x * (s1 + x * s2));
}

float sat_taper(float v, float lo, float inv_span) {
    float t = (v - lo) * inv_span;
    if (t >= 1.0) return 1e-4;
    return max(1e-4, 0.5 * (1.0 + cos(3.14159265 * t)));
}

vec4 sample_half(int base, float y1, float x1) {
    if (pc.Hh < 2 || pc.Wh < 2) return flows_all[base];
    float yc = clamp(0.5 * y1 - 0.25, 0.0, float(pc.Hh - 1));
    float xc = clamp(0.5 * x1 - 0.25, 0.0, float(pc.Wh - 1));
    int y0 = clamp(int(yc), 0, pc.Hh - 2);
    int x0 = clamp(int(xc), 0, pc.Wh - 2);
    int y1i = min(y0 + 1, pc.Hh - 1);
    int x1i = min(x0 + 1, pc.Wh - 1);
    float fy = clamp(yc - float(y0), 0.0, 1.0);
    float fx = clamp(xc - float(x0), 0.0, 1.0);
    int idx0 = base + y0 * pc.Wh + x0;
    int idx1 = base + y1i * pc.Wh + x0;
    vec4 v0 = mix(flows_all[idx0], flows_all[idx0 + 1], fx);
    vec4 v1 = mix(flows_all[idx1], flows_all[idx1 + 1], fx);
    return mix(v0, v1, fy);
}

float bilerp_g(float y, float x) {
    int Ho = pc.H1 * pc.out_scale, Wo = pc.W1 * pc.out_scale;
    y = clamp(y, 0.0, float(Ho - 1));
    x = clamp(x, 0.0, float(Wo - 1));
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1i = min(y0 + 1, Ho - 1), x1i = min(x0 + 1, Wo - 1);
    float fy = y - float(y0), fx = x - float(x0);
    return mix(mix(green_in[y0 * Wo + x0], green_in[y0 * Wo + x1i], fx),
               mix(green_in[y1i * Wo + x0], green_in[y1i * Wo + x1i], fx), fy);
}

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (X >= pc.W1 || Y >= pc.H1) return;

    vec4 c0 = v3_guides[0], c1 = v3_guides[1], c2 = v3_guides[2], c3 = v3_guides[3];
    float sig0_ref = c0.x, gain_ref = c0.y, sat0 = c0.z, wb_r = c0.w;
    float wb_b = c1.x, hl_lim = c1.y, lca_rk1 = c1.z, lca_rk2 = c1.w;
    float lca_bk1 = c2.x, lca_bk2 = c2.y, q_chroma_var = c2.w;
    float q_nlt_s0 = c3.x, q_nlt_s1 = c3.y, q_nlt_s2 = c3.z;

    int cov_off = 4 + 3 * pc.N;
    int anc_off = cov_off + pc.Hh * pc.Wh;
    int hi = clamp(Y >> 1, 0, max(0, pc.Hh - 1)) * max(1, pc.Wh) + clamp(X >> 1, 0, max(0, pc.Wh - 1));
    vec4 cg = v3_guides[cov_off + hi];
    float base_axx = 0.55 * cg.x, base_axy = 0.55 * cg.y, base_ayy = 0.55 * cg.z, g_gd = cg.w;

    float yh_b = clamp((float(Y) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Hh - 1)));
    float xh_b = clamp((float(X) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Wh - 1)));
    int hr0 = min(int(floor(yh_b)), max(0, pc.Hh - 2)), hr1 = min(hr0 + 1, max(0, pc.Hh - 1));
    int hc0 = min(int(floor(xh_b)), max(0, pc.Wh - 2)), hc1 = min(hc0 + 1, max(0, pc.Wh - 1));
    float hfy = yh_b - float(hr0), hfx = xh_b - float(hc0);
    vec4 ab00 = v3_guides[anc_off + hr0 * pc.Wh + hc0];
    vec4 ab01 = v3_guides[anc_off + hr0 * pc.Wh + hc1];
    vec4 ab10 = v3_guides[anc_off + hr1 * pc.Wh + hc0];
    vec4 ab11 = v3_guides[anc_off + hr1 * pc.Wh + hc1];
    vec2 anc_interp = mix(mix(ab00.xy, ab01.xy, hfx), mix(ab10.xy, ab11.xy, hfx), hfy);
    vec2 bt00 = unpackHalf2x16(floatBitsToUint(ab00.z)), bt01 = unpackHalf2x16(floatBitsToUint(ab01.z));
    vec2 bt10 = unpackHalf2x16(floatBitsToUint(ab10.z)), bt11 = unpackHalf2x16(floatBitsToUint(ab11.z));
    vec2 beta_interp = clamp(mix(mix(bt00, bt01, hfx), mix(bt10, bt11, hfx), hfy), 0.0, 1.0);
    vec2 sp00 = unpackHalf2x16(floatBitsToUint(ab00.w)), sp01 = unpackHalf2x16(floatBitsToUint(ab01.w));
    vec2 sp10 = unpackHalf2x16(floatBitsToUint(ab10.w)), sp11 = unpackHalf2x16(floatBitsToUint(ab11.w));
    vec2 span_interp = mix(mix(sp00, sp01, hfx), mix(sp10, sp11, hfx), hfy);
    float g_mean_here = g_gd;
    if (beta_interp.x < 0.9999 || beta_interp.y < 0.9999) {
        float kw[3] = float[3](0.25, 0.50, 0.25);
        float gb4[4];
        int hrs[4] = int[4](hr0, hr0, hr1, hr1);
        int hcs[4] = int[4](hc0, hc1, hc0, hc1);
        for (int q = 0; q < 4; ++q) {
            int rm = max(0, hrs[q] - 1), rp = min(max(0, pc.Hh - 1), hrs[q] + 1);
            int cm = max(0, hcs[q] - 1), cp = min(max(0, pc.Wh - 1), hcs[q] + 1);
            int rs[3] = int[3](rm, hrs[q], rp);
            int cs[3] = int[3](cm, hcs[q], cp);
            float acc = 0.0;
            for (int dy = 0; dy < 3; ++dy) {
                int ro = cov_off + rs[dy] * max(1, pc.Wh);
                acc += kw[dy] * (kw[0] * v3_guides[ro + cs[0]].w + kw[1] * v3_guides[ro + cs[1]].w + kw[2] * v3_guides[ro + cs[2]].w);
            }
            gb4[q] = acc;
        }
        g_mean_here = mix(mix(gb4[0], gb4[1], hfx), mix(gb4[2], gb4[3], hfx), hfy);
    }

    int Wo = pc.W1 * pc.out_scale;
    float g_here = green_in[(Y * pc.out_scale) * Wo + (X * pc.out_scale)];
    float out_s_f = float(pc.out_scale);

    float opt_cy = 0.5 * float(pc.full_H1), opt_cx = 0.5 * float(pc.full_W1);
    float inv_opt_r = 1.0 / max(1.0, max(opt_cy, opt_cx));
    float ry = (float(Y) + float(pc.origin_y)) - opt_cy;
    float rx = (float(X) + float(pc.origin_x)) - opt_cx;
    float rn = (rx * inv_opt_r) * (rx * inv_opt_r) + (ry * inv_opt_r) * (ry * inv_opt_r);

    const int rad_c = 2;
    const float dlim_c = 7.5;
    int n_1x = pc.H1 * pc.W1;
    int n_half = pc.Hh * pc.Wh;

    vec4 fp0_0 = v3_guides[4], fp1_0 = v3_guides[5];
    float g_sat_lo = fp0_0.w, g_sat_ispan = fp1_0.x;
    if (pc.is_aeb != 0) {
        for (int fn = 1; fn < pc.N; ++fn) {
            vec4 fp0_n = v3_guides[4 + 3 * fn + 0];
            if (fp0_n.w > g_sat_lo) {
                g_sat_lo = fp0_n.w;
                g_sat_ispan = v3_guides[4 + 3 * fn + 1].x;
            }
        }
    }

    float pil_a_ch[2] = float[2](0.0, 0.0);
    float pil_b_ch[2] = float[2](0.0, 0.0);
    bool has_pil_ch[2] = bool[2](false, false);
    for (int b = 0; b < 2; ++b) {
        float anc_diff = (b != 0) ? anc_interp.y : anc_interp.x;
        float chr_span = (b != 0) ? span_interp.y : span_interp.x;
        float beta_c = (b != 0) ? beta_interp.y : beta_interp.x;
        float g_off_c = (1.0 - beta_c) * g_mean_here;
        float wb = (b != 0) ? wb_b : wb_r;
        float anchor_raw = max(0.0, (beta_c * g_gd + g_off_c + anc_diff) / max(1e-4, wb));
        float c_pos = max(0.0, max(anchor_raw, g_gd));
        float s_scale = max(1e-7, max(g_mean_here, c_pos * wb));
        float opp_b = clamp((chr_span - 0.04 * s_scale) / (0.30 * s_scale), 0.0, 1.0);
        float tight_mul = (0.55 + 1.05 * opp_b) * (1.0 / 0.55);
        float area_c_norm = tight_mul;
        float v_ref = sig0_ref + gain_ref * c_pos;
        float nlt_sq = (q_chroma_var > 0.0) ? eval_nlt_sq(q_nlt_s0, q_nlt_s1, q_nlt_s2, c_pos) : 0.0;
        float thr_base_wb = (pc.is_aeb == 0 && pc.any_rob != 0)
            ? (wb * (4.0 * sqrt(max(0.0, v_ref + q_chroma_var * nlt_sq)) + 0.03 * c_pos)) : 0.0;
        float lca = (b != 0) ? (lca_bk1 + lca_bk2 * rn) : (lca_rk1 + lca_rk2 * rn);
        float lca_dy = lca * ry, lca_dx = lca * rx;
        uint target_ch = (b != 0) ? 2u : 0u;

        int rb_ry = 0, rb_rx = 0;
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                if (cfa_bayer_at(dy, dx) == target_ch) { rb_ry = dy; rb_rx = dx; }
            }
        }

        float S0 = 0.0, Sx = 0.0, Sy = 0.0, Sxx = 0.0, Sxy = 0.0, Syy = 0.0, T0 = 0.0, Tx = 0.0, Ty = 0.0;
        float s0_a = 0.0, t0_a = 0.0, s0_b = 0.0, t0_b = 0.0;
        float dmin = 1e30, dmax = -1e30;

        for (int n = 0; n < pc.N; ++n) {
            vec4 fp0 = v3_guides[4 + 3 * n + 0];
            vec4 fp1 = v3_guides[4 + 3 * n + 1];
            vec4 fp2 = v3_guides[4 + 3 * n + 2];
            float fw = fp0.x;
            if (fw <= 0.0) continue;
            int fold_n = ((n + 1) >> 1) & 1;
            float rv_n = fp0.y, sh_n = fp0.z, sat_lo_n = fp0.w;
            float sat_ispan_n = fp1.x;
            bool use_rob = (fp1.y > 0.5);
            bool unit_m = (pc.is_virtual_nd != 0) || (fp1.z > 0.5);
            bool has_fl = (fp1.w > 0.5);

            vec4 fm = (unit_m && !has_fl) ? vec4(0.0, 0.0, 1.0, 0.0) : sample_half(n * n_half, float(Y), float(X));
            float mw = (unit_m ? 1.0 : fm.z) * fw;
            if (mw < 0.01) continue;

            float ois_y = (b != 0) ? fp2.z : fp2.x;
            float ois_x = (b != 0) ? fp2.w : fp2.y;
            float dy = (has_fl ? (2.0 * fm.x) : 0.0) + lca_dy + ois_y;
            float dx = (has_fl ? (2.0 * fm.y) : 0.0) + lca_dx + ois_x;
            precise float yt = (float(Y + pc.origin_y) + dy) - float(pc.origin_y);
            precise float xt = (float(X + pc.origin_x) + dx) - float(pc.origin_x);
            if (yt < -0.5 || yt > float(pc.H1) - 0.5 || xt < -0.5 || xt > float(pc.W1) - 0.5) continue;

            float inv_var_rel = 1.0;
            float thr_wb = thr_base_wb;
            if (pc.is_aeb != 0 && pc.is_virtual_nd == 0) {
                float v_n = rv_n + sh_n * c_pos;
                if (v_ref > 1e-12 && v_n > 1e-12) inv_var_rel = clamp(v_ref / v_n, 0.02, 32.0);
                if (use_rob) thr_wb = wb * (4.0 * sqrt(max(0.0, v_n + q_chroma_var * nlt_sq)) + 0.03 * c_pos);
            }
            if (use_rob && chr_span > 0.0 && mw >= 0.72 * fw) {
                thr_wb += 1.35 * chr_span * clamp((mw / fw - 0.72) * (1.0 / 0.20), 0.0, 1.0);
            }

            int r_lo = max(0, int(floor(yt)) - (rad_c - 1));
            int r_hi = min(pc.H1 - 1, int(floor(yt)) + rad_c);
            int c_lo = max(0, int(floor(xt)) - (rad_c - 1));
            int c_hi = min(pc.W1 - 1, int(floor(xt)) + rad_c);
            int fbase = n * n_1x;

            int rr_start = r_lo + (((r_lo & 1) != rb_ry) ? 1 : 0);
            int cc_start0 = c_lo + (((c_lo & 1) != rb_rx) ? 1 : 0);
            for (int rr = rr_start; rr <= r_hi; rr += 2) {
                float yy = float(rr) - yt;
                precise float gy_src = ((float(rr + pc.origin_y) - dy) - float(pc.origin_y)) * out_s_f;
                for (int cc = cc_start0; cc <= c_hi; cc += 2) {
                    float xx = float(cc) - xt;
                    float d_base = base_axx * xx * xx + 2.0 * base_axy * xx * yy + base_ayy * yy * yy;
                    if (d_base > dlim_c) continue;
                    float raw_v = frames_all[fbase + rr * pc.W1 + cc];
                    float st_raw = (raw_v > sat_lo_n) ? sat_taper(raw_v, sat_lo_n, sat_ispan_n) : 1.0;
                    float v = raw_v * wb;
                    precise float gx_src = ((float(cc + pc.origin_x) - dx) - float(pc.origin_x)) * out_s_f;
                    float g_ref = bilerp_g(gy_src, gx_src);
                    float st_g = (g_ref > g_sat_lo) ? sat_taper(g_ref, g_sat_lo, g_sat_ispan) : 1.0;
                    float dv = v - (beta_c * g_ref + g_off_c);
                    float rob = 1.0;
                    if (use_rob && (g_gd < 0.82 * sat0 && raw_v < 0.82 * sat0)) {
                        float ad = abs(dv - anc_diff);
                        if (ad > thr_wb) { float q = thr_wb / ad; rob = q * q * q; }
                    }
                    float w_kern = fast_exp_neg(0.5 * d_base * tight_mul) + 0.035 * fast_exp_neg(0.5 * d_base);
                    float w = mw * inv_var_rel * (st_raw * st_g) * rob * w_kern;
                    if (w <= 1e-12) continue;
                    S0 += w; Sx += w * xx; Sy += w * yy;
                    Sxx += w * xx * xx; Sxy += w * xx * yy; Syy += w * yy * yy;
                    T0 += w * dv; Tx += w * xx * dv; Ty += w * yy * dv;
                    if (fold_n == 0) { s0_a += w; t0_a += w * dv; }
                    else             { s0_b += w; t0_b += w * dv; }
                    dmin = min(dmin, dv);
                    dmax = max(dmax, dv);
                }
            }
        }

        float diff = anc_diff;
        if (S0 > 1e-8) {
            float inv_s0 = 1.0 / S0;
            float nw_diff = T0 * inv_s0;
            float mx = Sx * inv_s0, my = Sy * inv_s0;
            float F00 = max(0.0, Sxx - Sx * mx);
            float F01 = Sxy - Sx * my;
            float F11 = max(0.0, Syy - Sy * my);
            float tr_f = (F00 + F11) * inv_s0;
            float df_f = (F00 - F11) * inv_s0;
            float s01 = (2.0 * F01) * inv_s0;
            float disc = sqrt(max(0.0, df_f * df_f + s01 * s01));
            float lam_min = max(0.0, 0.5 * (tr_f - disc));
            float phi_c = clamp((lam_min * area_c_norm) / 0.14, 0.0, 1.0) * clamp((S0 * area_c_norm) / 1.5, 0.0, 1.0);
            float reg = (0.02 * S0) / area_c_norm;
            float F00_r = F00 + reg, F11_r = F11 + reg;
            float det_r = max(1e-12, F00_r * F11_r - F01 * F01);
            float bx = (F11_r * (Tx - mx * T0) - F01 * (Ty - my * T0)) / det_r;
            float by = (F00_r * (Ty - my * T0) - F01 * (Tx - mx * T0)) / det_r;
            float q_lev = max(0.0, S0 * (F11_r * mx * mx - 2.0 * F01 * mx * my + F00_r * my * my) / det_r);
            float lev_cap = (q_lev > 0.35) ? sqrt(0.35 / q_lev) : 1.0;
            float alpha_ll = phi_c * lev_cap;
            float d_ll = clamp(nw_diff - alpha_ll * (bx * mx + by * my), dmin, dmax);
            float cov_w = clamp(S0 / 0.35, 0.0, 1.0);
            diff = cov_w * d_ll + (1.0 - cov_w) * anc_diff;
        }
        float hl_mul = 1.0;
        if (hl_lim < 100.0 && g_here > 0.82 * sat0 && diff > 0.0) {
            float tg = clamp((g_here - 0.82 * sat0) / max(1e-5, 0.16 * sat0), 0.0, 1.0);
            hl_mul *= 1.0 - tg * tg * (3.0 - 2.0 * tg);
        }
        float peak = max(g_here, anchor_raw);
        if (peak > hl_lim) {
            float t = clamp((peak - hl_lim) / 0.14, 0.0, 1.0);
            hl_mul *= (1.0 - t) * (1.0 - t);
        }
        diff *= hl_mul;
        if (pc.emit_fold_pilots != 0 && S0 > 1e-6 && s0_a > 0.05 * S0 && s0_b > 0.05 * S0) {
            pil_a_ch[b] = clamp(t0_a / s0_a, dmin, dmax) * hl_mul;
            pil_b_ch[b] = clamp(t0_b / s0_b, dmin, dmax) * hl_mul;
            has_pil_ch[b] = true;
        }
        if (b == 0) dR_u32[Y * pc.W1 + X] = floatBitsToUint(diff);
        else        dB_u32[Y * pc.W1 + X] = floatBitsToUint(diff);
    }
    if (pc.emit_fold_pilots != 0) {
        int out_i = n_1x + Y * pc.W1 + X;
        if (has_pil_ch[0] && has_pil_ch[1]) {
            dR_u32[out_i] = packHalf2x16(vec2(pil_a_ch[0], pil_a_ch[1]));
            dB_u32[out_i] = packHalf2x16(vec2(pil_b_ch[0], pil_b_ch[1]));
        } else {
            dR_u32[out_i] = 0x7FFF7FFFu;
            dB_u32[out_i] = 0x7FFF7FFFu;
        }
    }
}
"""

SHADERS["k_xt_chroma"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float frames_all[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flows_all[]; };
layout(set = 0, binding = 2) readonly buffer B2 { vec4 v3_guides[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float green_in[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { uint dR_u32[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { uint dB_u32[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh, N, out_scale, full_H1, full_W1;
    int origin_y, origin_x, is_bayer, is_xtrans;
    int is_virtual_nd, is_aeb, any_rob, is_astro;
    uint cfa0, cfa1, cfa2;
    int emit_fold_pilots;
} pc;

uint cfa_at(int r, int c) {
    int idx = (r % 6) * 6 + (c % 6);
    uint w = (idx < 16) ? pc.cfa0 : ((idx < 32) ? pc.cfa1 : pc.cfa2);
    return (w >> uint((idx & 15) * 2)) & 3u;
}

float eval_nlt_sq(float s0, float s1, float s2, float iv) {
    float x = clamp(iv, 0.0, 1.0);
    return max(0.0, s0 + x * (s1 + x * s2));
}

float sat_taper(float v, float lo, float inv_span) {
    float t = (v - lo) * inv_span;
    if (t >= 1.0) return 1e-4;
    return max(1e-4, 0.5 * (1.0 + cos(3.14159265 * t)));
}

vec4 sample_half(int base, float y1, float x1) {
    if (pc.Hh < 2 || pc.Wh < 2) return flows_all[base];
    float yc = clamp(0.5 * y1 - 0.25, 0.0, float(pc.Hh - 1));
    float xc = clamp(0.5 * x1 - 0.25, 0.0, float(pc.Wh - 1));
    int y0 = clamp(int(yc), 0, pc.Hh - 2);
    int x0 = clamp(int(xc), 0, pc.Wh - 2);
    int y1i = min(y0 + 1, pc.Hh - 1);
    int x1i = min(x0 + 1, pc.Wh - 1);
    float fy = clamp(yc - float(y0), 0.0, 1.0);
    float fx = clamp(xc - float(x0), 0.0, 1.0);
    int idx0 = base + y0 * pc.Wh + x0;
    int idx1 = base + y1i * pc.Wh + x0;
    vec4 v0 = mix(flows_all[idx0], flows_all[idx0 + 1], fx);
    vec4 v1 = mix(flows_all[idx1], flows_all[idx1 + 1], fx);
    return mix(v0, v1, fy);
}

float bilerp_g(float y, float x) {
    int Ho = pc.H1 * pc.out_scale, Wo = pc.W1 * pc.out_scale;
    y = clamp(y, 0.0, float(Ho - 1));
    x = clamp(x, 0.0, float(Wo - 1));
    int y0 = int(floor(y)), x0 = int(floor(x));
    int y1i = min(y0 + 1, Ho - 1), x1i = min(x0 + 1, Wo - 1);
    float fy = y - float(y0), fx = x - float(x0);
    return mix(mix(green_in[y0 * Wo + x0], green_in[y0 * Wo + x1i], fx),
               mix(green_in[y1i * Wo + x0], green_in[y1i * Wo + x1i], fx), fy);
}

void main() {
    int X = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (X >= pc.W1 || Y >= pc.H1) return;

    vec4 c0 = v3_guides[0], c1 = v3_guides[1], c2 = v3_guides[2], c3 = v3_guides[3];
    float sig0_ref = c0.x, gain_ref = c0.y, sat0 = c0.z, wb_r = c0.w;
    float wb_b = c1.x, hl_lim = c1.y, lca_rk1 = c1.z, lca_rk2 = c1.w;
    float lca_bk1 = c2.x, lca_bk2 = c2.y, q_chroma_var = c2.w;
    float q_nlt_s0 = c3.x, q_nlt_s1 = c3.y, q_nlt_s2 = c3.z;

    int cov_off = 4 + 3 * pc.N;
    int anc_off = cov_off + pc.Hh * pc.Wh;
    int hi = clamp(Y >> 1, 0, max(0, pc.Hh - 1)) * max(1, pc.Wh) + clamp(X >> 1, 0, max(0, pc.Wh - 1));
    vec4 cg = v3_guides[cov_off + hi];
    float base_axx = 0.55 * cg.x, base_axy = 0.55 * cg.y, base_ayy = 0.55 * cg.z, g_gd = cg.w;

    float yh_b = clamp((float(Y) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Hh - 1)));
    float xh_b = clamp((float(X) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Wh - 1)));
    int hr0 = min(int(floor(yh_b)), max(0, pc.Hh - 2)), hr1 = min(hr0 + 1, max(0, pc.Hh - 1));
    int hc0 = min(int(floor(xh_b)), max(0, pc.Wh - 2)), hc1 = min(hc0 + 1, max(0, pc.Wh - 1));
    float hfy = yh_b - float(hr0), hfx = xh_b - float(hc0);
    vec4 ab00 = v3_guides[anc_off + hr0 * pc.Wh + hc0];
    vec4 ab01 = v3_guides[anc_off + hr0 * pc.Wh + hc1];
    vec4 ab10 = v3_guides[anc_off + hr1 * pc.Wh + hc0];
    vec4 ab11 = v3_guides[anc_off + hr1 * pc.Wh + hc1];
    vec2 anc_interp = mix(mix(ab00.xy, ab01.xy, hfx), mix(ab10.xy, ab11.xy, hfx), hfy);
    vec2 bt00 = unpackHalf2x16(floatBitsToUint(ab00.z)), bt01 = unpackHalf2x16(floatBitsToUint(ab01.z));
    vec2 bt10 = unpackHalf2x16(floatBitsToUint(ab10.z)), bt11 = unpackHalf2x16(floatBitsToUint(ab11.z));
    vec2 beta_interp = clamp(mix(mix(bt00, bt01, hfx), mix(bt10, bt11, hfx), hfy), 0.0, 1.0);
    vec2 sp00 = unpackHalf2x16(floatBitsToUint(ab00.w)), sp01 = unpackHalf2x16(floatBitsToUint(ab01.w));
    vec2 sp10 = unpackHalf2x16(floatBitsToUint(ab10.w)), sp11 = unpackHalf2x16(floatBitsToUint(ab11.w));
    vec2 span_interp = mix(mix(sp00, sp01, hfx), mix(sp10, sp11, hfx), hfy);
    float g_mean_here = g_gd;
    if (beta_interp.x < 0.9999 || beta_interp.y < 0.9999) {
        float kw[3] = float[3](0.25, 0.50, 0.25);
        float gb4[4];
        int hrs[4] = int[4](hr0, hr0, hr1, hr1);
        int hcs[4] = int[4](hc0, hc1, hc0, hc1);
        for (int q = 0; q < 4; ++q) {
            int rm = max(0, hrs[q] - 1), rp = min(max(0, pc.Hh - 1), hrs[q] + 1);
            int cm = max(0, hcs[q] - 1), cp = min(max(0, pc.Wh - 1), hcs[q] + 1);
            int rs[3] = int[3](rm, hrs[q], rp);
            int cs[3] = int[3](cm, hcs[q], cp);
            float acc = 0.0;
            for (int dy = 0; dy < 3; ++dy) {
                int ro = cov_off + rs[dy] * max(1, pc.Wh);
                acc += kw[dy] * (kw[0] * v3_guides[ro + cs[0]].w + kw[1] * v3_guides[ro + cs[1]].w + kw[2] * v3_guides[ro + cs[2]].w);
            }
            gb4[q] = acc;
        }
        g_mean_here = mix(mix(gb4[0], gb4[1], hfx), mix(gb4[2], gb4[3], hfx), hfy);
    }

    int Wo = pc.W1 * pc.out_scale;
    float g_here = green_in[(Y * pc.out_scale) * Wo + (X * pc.out_scale)];
    float out_s_f = float(pc.out_scale);

    float opt_cy = 0.5 * float(pc.full_H1), opt_cx = 0.5 * float(pc.full_W1);
    float inv_opt_r = 1.0 / max(1.0, max(opt_cy, opt_cx));
    float ry = (float(Y) + float(pc.origin_y)) - opt_cy;
    float rx = (float(X) + float(pc.origin_x)) - opt_cx;
    float rn = (rx * inv_opt_r) * (rx * inv_opt_r) + (ry * inv_opt_r) * (ry * inv_opt_r);

    const int rad_c = 3;
    const float xt_scale = (pc.N >= 4) ? 0.85 : 0.58;
    const float dlim_c = 9.5;
    int n_1x = pc.H1 * pc.W1;
    int n_half = pc.Hh * pc.Wh;

    vec4 fp0_0 = v3_guides[4], fp1_0 = v3_guides[5];
    float g_sat_lo = fp0_0.w, g_sat_ispan = fp1_0.x;
    if (pc.is_aeb != 0) {
        for (int fn = 1; fn < pc.N; ++fn) {
            vec4 fp0_n = v3_guides[4 + 3 * fn + 0];
            if (fp0_n.w > g_sat_lo) {
                g_sat_lo = fp0_n.w;
                g_sat_ispan = v3_guides[4 + 3 * fn + 1].x;
            }
        }
    }

    float pil_a_ch[2] = float[2](0.0, 0.0);
    float pil_b_ch[2] = float[2](0.0, 0.0);
    bool has_pil_ch[2] = bool[2](false, false);
    for (int b = 0; b < 2; ++b) {
        float anc_diff = (b != 0) ? anc_interp.y : anc_interp.x;
        float chr_span = (b != 0) ? span_interp.y : span_interp.x;
        float beta_c = (b != 0) ? beta_interp.y : beta_interp.x;
        float g_off_c = (1.0 - beta_c) * g_mean_here;
        float wb = (b != 0) ? wb_b : wb_r;
        float anchor_raw = max(0.0, (beta_c * g_gd + g_off_c + anc_diff) / max(1e-4, wb));
        float c_pos = max(0.0, max(anchor_raw, g_gd));
        float s_scale = max(1e-7, max(g_mean_here, c_pos * wb));
        float opp_b = clamp((chr_span - 0.04 * s_scale) / (0.30 * s_scale), 0.0, 1.0);
        float tight_mul = (0.55 + 1.05 * opp_b) * (1.0 / 0.55);
        float area_c_norm = tight_mul;
        float v_ref = sig0_ref + gain_ref * c_pos;
        float nlt_sq = (q_chroma_var > 0.0) ? eval_nlt_sq(q_nlt_s0, q_nlt_s1, q_nlt_s2, c_pos) : 0.0;
        float thr_base_wb = (pc.is_aeb == 0 && pc.any_rob != 0)
            ? (wb * (4.0 * sqrt(max(0.0, v_ref + q_chroma_var * nlt_sq)) + 0.03 * c_pos)) : 0.0;
        float lca = (b != 0) ? (lca_bk1 + lca_bk2 * rn) : (lca_rk1 + lca_rk2 * rn);
        float lca_dy = lca * ry, lca_dx = lca * rx;
        uint target_ch = (b != 0) ? 2u : 0u;


        float S0 = 0.0, Sx = 0.0, Sy = 0.0, Sxx = 0.0, Sxy = 0.0, Syy = 0.0, T0 = 0.0, Tx = 0.0, Ty = 0.0;
        float s0_a = 0.0, t0_a = 0.0, s0_b = 0.0, t0_b = 0.0;
        float dmin = 1e30, dmax = -1e30;

        for (int n = 0; n < pc.N; ++n) {
            vec4 fp0 = v3_guides[4 + 3 * n + 0];
            vec4 fp1 = v3_guides[4 + 3 * n + 1];
            vec4 fp2 = v3_guides[4 + 3 * n + 2];
            float fw = fp0.x;
            if (fw <= 0.0) continue;
            int fold_n = ((n + 1) >> 1) & 1;
            float rv_n = fp0.y, sh_n = fp0.z, sat_lo_n = fp0.w;
            float sat_ispan_n = fp1.x;
            bool use_rob = (fp1.y > 0.5);
            bool unit_m = (pc.is_virtual_nd != 0) || (fp1.z > 0.5);
            bool has_fl = (fp1.w > 0.5);

            vec4 fm = (unit_m && !has_fl) ? vec4(0.0, 0.0, 1.0, 0.0) : sample_half(n * n_half, float(Y), float(X));
            float mw = (unit_m ? 1.0 : fm.z) * fw;
            if (mw < 0.01) continue;

            float ois_y = (b != 0) ? fp2.z : fp2.x;
            float ois_x = (b != 0) ? fp2.w : fp2.y;
            float dy = (has_fl ? (2.0 * fm.x) : 0.0) + lca_dy + ois_y;
            float dx = (has_fl ? (2.0 * fm.y) : 0.0) + lca_dx + ois_x;
            precise float yt = (float(Y + pc.origin_y) + dy) - float(pc.origin_y);
            precise float xt = (float(X + pc.origin_x) + dx) - float(pc.origin_x);
            if (yt < -0.5 || yt > float(pc.H1) - 0.5 || xt < -0.5 || xt > float(pc.W1) - 0.5) continue;

            float inv_var_rel = 1.0;
            float thr_wb = thr_base_wb;
            if (pc.is_aeb != 0 && pc.is_virtual_nd == 0) {
                float v_n = rv_n + sh_n * c_pos;
                if (v_ref > 1e-12 && v_n > 1e-12) inv_var_rel = clamp(v_ref / v_n, 0.02, 32.0);
                if (use_rob) thr_wb = wb * (4.0 * sqrt(max(0.0, v_n + q_chroma_var * nlt_sq)) + 0.03 * c_pos);
            }
            if (use_rob && chr_span > 0.0 && mw >= 0.72 * fw) {
                thr_wb += 1.35 * chr_span * clamp((mw / fw - 0.72) * (1.0 / 0.20), 0.0, 1.0);
            }

            int r_lo = max(0, int(floor(yt)) - (rad_c - 1));
            int r_hi = min(pc.H1 - 1, int(floor(yt)) + rad_c);
            int c_lo = max(0, int(floor(xt)) - (rad_c - 1));
            int c_hi = min(pc.W1 - 1, int(floor(xt)) + rad_c);
            int fbase = n * n_1x;

            for (int rr = r_lo; rr <= r_hi; ++rr) {
                float yy = float(rr) - yt;
                precise float gy_src = ((float(rr + pc.origin_y) - dy) - float(pc.origin_y)) * out_s_f;
                for (int cc = c_lo; cc <= c_hi; ++cc) {
                    if (cfa_at(rr, cc) != target_ch) continue;
                    float xx = float(cc) - xt;
                    float d_base = xt_scale * (base_axx * xx * xx + 2.0 * base_axy * xx * yy + base_ayy * yy * yy);
                    if (d_base > dlim_c) continue;
                    float raw_v = frames_all[fbase + rr * pc.W1 + cc];
                    float st_raw = (raw_v > sat_lo_n) ? sat_taper(raw_v, sat_lo_n, sat_ispan_n) : 1.0;
                    float v = raw_v * wb;
                    precise float gx_src = ((float(cc + pc.origin_x) - dx) - float(pc.origin_x)) * out_s_f;
                    float g_ref = bilerp_g(gy_src, gx_src);
                    float st_g = (g_ref > g_sat_lo) ? sat_taper(g_ref, g_sat_lo, g_sat_ispan) : 1.0;
                    float dv = v - (beta_c * g_ref + g_off_c);
                    float rob = 1.0;
                    if (use_rob && (g_gd < 0.82 * sat0 && raw_v < 0.82 * sat0)) {
                        float ad = abs(dv - anc_diff);
                        if (ad > thr_wb) { float q = thr_wb / ad; rob = q * q * q; }
                    }
                    float w_kern = fast_exp_neg(0.5 * d_base * tight_mul) + 0.035 * fast_exp_neg(0.5 * d_base);
                    float w = mw * inv_var_rel * (st_raw * st_g) * rob * w_kern;
                    if (w <= 1e-12) continue;
                    S0 += w; Sx += w * xx; Sy += w * yy;
                    Sxx += w * xx * xx; Sxy += w * xx * yy; Syy += w * yy * yy;
                    T0 += w * dv; Tx += w * xx * dv; Ty += w * yy * dv;
                    if (fold_n == 0) { s0_a += w; t0_a += w * dv; }
                    else             { s0_b += w; t0_b += w * dv; }
                    dmin = min(dmin, dv);
                    dmax = max(dmax, dv);
                }
            }
        }

        float diff = anc_diff;
        if (S0 > 1e-8) {
            float inv_s0 = 1.0 / S0;
            float nw_diff = T0 * inv_s0;
            float mx = Sx * inv_s0, my = Sy * inv_s0;
            float F00 = max(0.0, Sxx - Sx * mx);
            float F01 = Sxy - Sx * my;
            float F11 = max(0.0, Syy - Sy * my);
            float tr_f = (F00 + F11) * inv_s0;
            float df_f = (F00 - F11) * inv_s0;
            float s01 = (2.0 * F01) * inv_s0;
            float disc = sqrt(max(0.0, df_f * df_f + s01 * s01));
            float lam_min = max(0.0, 0.5 * (tr_f - disc));
            float phi_c = clamp((lam_min * area_c_norm) / 0.14, 0.0, 1.0) * clamp((S0 * area_c_norm) / 1.5, 0.0, 1.0);
            float reg = (0.02 * S0) / area_c_norm;
            float F00_r = F00 + reg, F11_r = F11 + reg;
            float det_r = max(1e-12, F00_r * F11_r - F01 * F01);
            float bx = (F11_r * (Tx - mx * T0) - F01 * (Ty - my * T0)) / det_r;
            float by = (F00_r * (Ty - my * T0) - F01 * (Tx - mx * T0)) / det_r;
            float q_lev = max(0.0, S0 * (F11_r * mx * mx - 2.0 * F01 * mx * my + F00_r * my * my) / det_r);
            float lev_cap = (q_lev > 0.35) ? sqrt(0.35 / q_lev) : 1.0;
            float alpha_ll = phi_c * lev_cap;
            float d_ll = clamp(nw_diff - alpha_ll * (bx * mx + by * my), dmin, dmax);
            float cov_w = clamp(S0 / 0.35, 0.0, 1.0);
            diff = cov_w * d_ll + (1.0 - cov_w) * anc_diff;
        }
        float hl_mul = 1.0;
        if (hl_lim < 100.0 && g_here > 0.82 * sat0 && diff > 0.0) {
            float tg = clamp((g_here - 0.82 * sat0) / max(1e-5, 0.16 * sat0), 0.0, 1.0);
            hl_mul *= 1.0 - tg * tg * (3.0 - 2.0 * tg);
        }
        float peak = max(g_here, anchor_raw);
        if (peak > hl_lim) {
            float t = clamp((peak - hl_lim) / 0.14, 0.0, 1.0);
            hl_mul *= (1.0 - t) * (1.0 - t);
        }
        diff *= hl_mul;
        if (pc.emit_fold_pilots != 0 && S0 > 1e-6 && s0_a > 0.05 * S0 && s0_b > 0.05 * S0) {
            pil_a_ch[b] = clamp(t0_a / s0_a, dmin, dmax) * hl_mul;
            pil_b_ch[b] = clamp(t0_b / s0_b, dmin, dmax) * hl_mul;
            has_pil_ch[b] = true;
        }
        if (b == 0) dR_u32[Y * pc.W1 + X] = floatBitsToUint(diff);
        else        dB_u32[Y * pc.W1 + X] = floatBitsToUint(diff);
    }
    if (pc.emit_fold_pilots != 0) {
        int out_i = n_1x + Y * pc.W1 + X;
        if (has_pil_ch[0] && has_pil_ch[1]) {
            dR_u32[out_i] = packHalf2x16(vec2(pil_a_ch[0], pil_a_ch[1]));
            dB_u32[out_i] = packHalf2x16(vec2(pil_b_ch[0], pil_b_ch[1]));
        } else {
            dR_u32[out_i] = 0x7FFF7FFFu;
            dB_u32[out_i] = 0x7FFF7FFFu;
        }
    }
}
"""

SHADERS["k_v3_vst_fwd"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float green_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float lut[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float z_out[]; };

layout(push_constant) uniform PC {
    int H_out, W_out, full_H_out, origin_out_y;
    float u_min, u_max, inv_du, pad0;
} pc;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.W_out || y >= pc.H_out) return;

    int b = clamp(((y + pc.origin_out_y) * 16) / pc.full_H_out, 0, 15);
    int fwd_base = b * 256;
    int meta_base = 12288 + b * 8;
    float slo = lut[meta_base + 0];
    float shi = lut[meta_base + 1];
    float zmax = lut[meta_base + 3];

    int i = y * pc.W_out + x;
    float u = green_in[i];
    float zv;
    if (u <= pc.u_min) {
        zv = (u - pc.u_min) * slo;
    } else if (u >= pc.u_max) {
        zv = zmax + (u - pc.u_max) * shi;
    } else {
        float f = (u - pc.u_min) * pc.inv_du;
        int idx = min(254, max(0, int(f)));
        float t = f - float(idx);
        zv = mix(lut[fwd_base + idx], lut[fwd_base + idx + 1], t);
    }
    z_out[i] = zv;
}
"""

SHADERS["k_v3_fft64_sure"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float z_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float lut[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float snr_boost[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float fcomp_eta[]; };
layout(set = 0, binding = 4) buffer B4 { float den_out[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float dv_tile_out[]; };

layout(push_constant) uniform PC {
    int H_out, W_out, Hh, Wh, eta_h, eta_w, eta_off, color;
    int ntr_c, ntc_c, phase_y, phase_x, inv_out_s, eta_shift;
    float inv_mean_eta, oct_mul0, oct_mul1, oct_mul2, oct_mul3;
    int nr_t, nc_t;
} pc;

shared float s_re[64][33];
shared float s_im[64][33];
shared float s_tmp[256];
shared float s_oct[4];
shared float s_goct[4];
shared uint  s_hist[128];

int reflect_coord(int i, int n) {
    if (n <= 1) return 0;
    if (i < 0) i = -i;
    while (i >= n) {
        i = (i >= 2 * n - 1) ? (i % max(1, 2 * n - 2)) : (2 * n - 2 - i);
        if (i < 0) i = -i;
    }
    return clamp(i, 0, n - 1);
}

void main() {
    int tid = int(gl_LocalInvocationID.x);
    int wgid = int(gl_WorkGroupID.x);
    if (wgid >= pc.ntr_c * pc.ntc_c) return;

    int tr = (wgid / pc.ntc_c) * 2 + (pc.color >> 1);
    int tc = (wgid % pc.ntc_c) * 2 + (pc.color & 1);
    int py = tr * 32 - 32 - pc.phase_y;
    int px = tc * 32 - 32 - pc.phase_x;

    int kOffPsi = 12416, kOffGFloor = 16512, kOffOctF = 20608;
    int kOffTwCos = 24704, kOffTwSin = 24768, kOffSinWin = 24832, kOffOctCnt = 24896;

    // 1. Load windowed 64x64 patch and reduce COLA mean
    float local_wz = 0.0;
    float lv0[8], lv1[8], lw0[8], lw1[8];
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        int ry = reflect_coord(py + r, pc.H_out);
        int rx0 = reflect_coord(px + 2 * c, pc.W_out);
        int rx1 = reflect_coord(px + 2 * c + 1, pc.W_out);
        float wy = lut[kOffSinWin + r];
        float w0 = wy * lut[kOffSinWin + 2 * c];
        float w1 = wy * lut[kOffSinWin + 2 * c + 1];
        float v0 = z_in[ry * pc.W_out + rx0];
        float v1 = z_in[ry * pc.W_out + rx1];
        lv0[it] = v0; lv1[it] = v1; lw0[it] = w0; lw1[it] = w1;
        local_wz += w0 * w0 * v0 + w1 * w1 * v1;
    }
    s_tmp[tid] = local_wz;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_tmp[tid] += s_tmp[tid + stride];
        barrier();
    }
    float mu_p = s_tmp[0] * (1.0 / 1024.0);
    if (tid < 128) s_hist[tid] = 0u;
    barrier();

    // 2. Pack zero-mean windowed pairs into bit-reversed 32-pt complex rows
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        int cr = int(bitfieldReverse(uint(c)) >> 27);
        s_re[r][cr] = lw0[it] * (lv0[it] - mu_p);
        s_im[r][cr] = lw1[it] * (lv1[it] - mu_p);
    }
    barrier();

    // 3. Forward 32-pt Row FFT across 64 rows
    for (int s = 1; s <= 5; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int r = bf_id >> 4;
            int lbf = bf_id & 15;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = lut[kOffTwCos + widx];
            float wi = -lut[kOffTwSin + widx];
            float r1 = s_re[r][i1], m1 = s_im[r][i1];
            float tr = wr * r1 - wi * m1;
            float ti = wr * m1 + wi * r1;
            float r0 = s_re[r][i0], m0 = s_im[r][i0];
            s_re[r][i1] = r0 - tr; s_im[r][i1] = m0 - ti;
            s_re[r][i0] = r0 + tr; s_im[r][i0] = m0 + ti;
        }
        barrier();
    }

    // 4. Hermitian Unpack of 64 rows into col 0 = (F0, F32), cols 1..31
    {
        int r = tid >> 2;
        int sub = tid & 3;
        int ks[4];
        vec2 fa_arr[4], fb_arr[4];
        for (int p = 0; p < 4; ++p) {
            int k = 1 + sub * 4 + p;
            ks[p] = k;
            if (k <= 15) {
                int kc = 32 - k;
                float ar = s_re[r][k], ai = s_im[r][k];
                float pr = s_re[r][kc], pi = s_im[r][kc];
                vec2 E = 0.5 * vec2(ar + pr, ai - pi);
                vec2 O = 0.5 * vec2(ai + pi, pr - ar);
                float wr = lut[kOffTwCos + k], wi = -lut[kOffTwSin + k];
                fa_arr[p] = E + vec2(wr * O.x - wi * O.y, wr * O.y + wi * O.x);
                vec2 E2 = vec2(E.x, -E.y);
                vec2 O2 = vec2(O.x, -O.y);
                float wr2 = lut[kOffTwCos + kc], wi2 = -lut[kOffTwSin + kc];
                fb_arr[p] = E2 + vec2(wr2 * O2.x - wi2 * O2.y, wr2 * O2.y + wi2 * O2.x);
            }
        }
        float p0r = 0.0, p0i = 0.0, p16r = 0.0, p16i = 0.0;
        if (sub == 0) {
            p0r = s_re[r][0] + s_im[r][0];
            p0i = s_re[r][0] - s_im[r][0];
            p16r = s_re[r][16];
            p16i = -s_im[r][16];
        }
        barrier();
        for (int p = 0; p < 4; ++p) {
            int k = ks[p];
            if (k <= 15) {
                int kc = 32 - k;
                s_re[r][k] = fa_arr[p].x; s_im[r][k] = fa_arr[p].y;
                s_re[r][kc] = fb_arr[p].x; s_im[r][kc] = fb_arr[p].y;
            }
        }
        if (sub == 0) {
            s_re[r][0] = p0r; s_im[r][0] = p0i;
            s_re[r][16] = p16r; s_im[r][16] = p16i;
        }
        barrier();
    }

    // 5. Forward 64-pt Column FFT (bit-reversal + 6 stages across cols 0..31)
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int col = k & 31;
        int jr = int(bitfieldReverse(uint(r)) >> 26);
        if (r < jr) {
            float tr = s_re[r][col], ti = s_im[r][col];
            s_re[r][col] = s_re[jr][col]; s_im[r][col] = s_im[jr][col];
            s_re[jr][col] = tr; s_im[jr][col] = ti;
        }
    }
    barrier();
    for (int s = 1; s <= 6; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int col = bf_id >> 5;
            int lbf = bf_id & 31;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = lut[kOffTwCos + widx];
            float wi = -lut[kOffTwSin + widx];
            float r1 = s_re[i1][col], m1 = s_im[i1][col];
            float tr = wr * r1 - wi * m1;
            float ti = wr * m1 + wi * r1;
            float r0 = s_re[i0][col], m0 = s_im[i0][col];
            s_re[i1][col] = r0 - tr; s_im[i1][col] = m0 - ti;
            s_re[i0][col] = r0 + tr; s_im[i0][col] = m0 + ti;
        }
        barrier();
    }

    // All invocations reach the same barrier before any mirrored column is overwritten.
    {
        vec2 za=vec2(0.0), zb=vec2(0.0);
        if (tid<64) {
            int kc=(64-tid)&63;
            za=vec2(s_re[tid][0],s_im[tid][0]);
            zb=vec2(s_re[kc][0],s_im[kc][0]);
        }
        barrier();
        if (tid<64) {
            s_re[tid][0]=0.5*(za.x+zb.x); s_im[tid][0]=0.5*(za.y-zb.y);
            s_re[tid][32]=0.5*(za.y+zb.y); s_im[tid][32]=0.5*(zb.x-za.x);
        }
        barrier();
    }

    // 7. Compute nu_ana, 4-octave Parseval energies & oct3 median histogram
    int cy1 = clamp((py + 32) >> (1 + pc.inv_out_s), 0, max(0, pc.Hh - 1));
    int cx1 = clamp((px + 32) >> (1 + pc.inv_out_s), 0, max(0, pc.Wh - 1));
    float boost = snr_boost[cy1 * max(1, pc.Wh) + cx1];
    float eta_ratio = 1.0;
    if (pc.eta_w > 0 && pc.eta_h > 0) {
        int ey = clamp((py + 32) >> pc.eta_shift, 0, pc.eta_h - 1);
        int ex = clamp((px + 32) >> pc.eta_shift, 0, pc.eta_w - 1);
        float el = fcomp_eta[pc.eta_off + ey * pc.eta_w + ex];
        if (el >= 0.0) eta_ratio = clamp(el * pc.inv_mean_eta, 0.25, 3.0);
    }
    float nu_ana = 1024.0 * eta_ratio * boost * boost;
    float hist_lo = 0.5 * nu_ana * 0.6931472;
    float hist_span = max(1e-12, 1.5 * nu_ana * 0.6931472);
    float hist_inv_w = 127.0 / hist_span;

    float loc_ew0 = 0.0, loc_ew1 = 0.0, loc_ew2 = 0.0, loc_ew3 = 0.0;
    for (int kh = tid; kh < 64 * 33; kh += 256) {
        int ky = kh / 33;
        int kx = kh % 33;
        if (ky == 0 && kx == 0) continue;
        float w_mult = (kx == 0 || kx == 32) ? 1.0 : 2.0;
        int idx = ky * 64 + kx;
        float psi_k = lut[kOffPsi + idx];
        int o = int(lut[kOffOctF + idx] + 0.5);
        float p = s_re[ky][kx] * s_re[ky][kx] + s_im[ky][kx] * s_im[ky][kx];
        float pw = p / psi_k;
        float wpw = w_mult * pw;
        if (o == 0) loc_ew0 += wpw;
        else if (o == 1) loc_ew1 += wpw;
        else if (o == 2) loc_ew2 += wpw;
        else loc_ew3 += wpw;

        if (o == 3) {
            int hb = clamp(int(floor((pw - hist_lo) * hist_inv_w)), 0, 127);
            if ((idx & 3) == 0) atomicAdd(s_hist[hb], 1u);
            if (kx >= 1 && kx <= 31) {
                int ky_m = (64 - ky) & 63;
                int idx_m = ky_m * 64 + (64 - kx);
                if ((idx_m & 3) == 0) atomicAdd(s_hist[hb], 1u);
            }
        }
    }
    for (int o = 0; o < 4; ++o) {
        s_tmp[tid] = (o == 0) ? loc_ew0 : ((o == 1) ? loc_ew1 : ((o == 2) ? loc_ew2 : loc_ew3));
        barrier();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_tmp[tid] += s_tmp[tid + stride];
            barrier();
        }
        if (tid == 0) s_oct[o] = s_tmp[0];
        barrier();
    }

    if (tid == 0) {
        uint total_h = 0u;
        for (int b = 0; b < 128; ++b) total_h += s_hist[b];
        float nu_emp = nu_ana;
        if (total_h > 0u) {
            uint target = total_h / 2u + 1u;
            uint acc = 0u;
            int b_hit = 64;
            float frac = 0.5;
            for (int b = 0; b < 128; ++b) {
                uint c = s_hist[b];
                if (acc + c >= target) {
                    b_hit = b;
                    frac = float(target - acc) / max(1.0, float(c));
                    break;
                }
                acc += c;
            }
            float pw_med = hist_lo + (float(b_hit) + frac) / hist_inv_w;
            nu_emp = clamp(pw_med / 0.6931472, 0.5 * nu_ana, 2.0 * nu_ana);
        }
        float nu_eff = 0.65 * nu_ana + 0.35 * nu_emp;
        s_tmp[0] = nu_eff;
        float oct_m[4];
        oct_m[0] = pc.oct_mul0; oct_m[1] = pc.oct_mul1; oct_m[2] = pc.oct_mul2; oct_m[3] = pc.oct_mul3;
        for (int o = 0; o < 4; ++o) {
            float thr_o = nu_eff * oct_m[o];
            float M_dof = max(1.0, lut[kOffOctCnt + o] - 2.0);
            s_goct[o] = clamp(1.0 - (M_dof * thr_o) / max(1e-12, s_oct[o]), 0.0, 1.0);
        }
    }
    barrier();

    float nu_eff = s_tmp[0];
    barrier(); // s_tmp will be reused by the subsequent reduction
    float oct_m[4];
    oct_m[0] = pc.oct_mul0; oct_m[1] = pc.oct_mul1; oct_m[2] = pc.oct_mul2; oct_m[3] = pc.oct_mul3;

    // 8. Shrink 2D spectrum
    if (tid == 0) {
        s_re[0][0] *= s_goct[0];
        s_im[0][0] *= s_goct[0];
    }
    float loc_keep = 0.0;
    for (int kh = tid; kh < 64 * 33; kh += 256) {
        int ky = kh / 33;
        int kx = kh % 33;
        if (ky == 0 && kx == 0) {
            loc_keep += s_goct[0] * s_goct[0];
            continue;
        }
        int idx = ky * 64 + kx;
        float psi_k = lut[kOffPsi + idx];
        int o = int(lut[kOffOctF + idx] + 0.5);
        float gf = lut[kOffGFloor + idx];
        float p = s_re[ky][kx] * s_re[ky][kx] + s_im[ky][kx] * s_im[ky][kx];
        float nu_k = nu_eff * oct_m[o] * psi_k;
        float g_spike = max(0.0, p - 2.4 * nu_k) / (p + 1e-12);
        float gk = max(gf, max(s_goct[o], g_spike));
        s_re[ky][kx] *= gk;
        s_im[ky][kx] *= gk;
        float w_mult = (kx == 0 || kx == 32) ? 1.0 : 2.0;
        loc_keep += w_mult * gk * gk * psi_k;
    }
    s_tmp[tid] = loc_keep;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_tmp[tid] += s_tmp[tid + stride];
        barrier();
    }
    if (tid == 0 && pc.nr_t > 0 && pc.nc_t > 0) {
        float rho_keep = clamp(s_tmp[0] * (1.0 / 4096.0), 0.0, 1.0);
        dv_tile_out[tr * pc.nc_t + tc] = clamp(eta_ratio * (1.0 - rho_keep), 0.0, eta_ratio);
    }
    barrier();

    // 9. Re-pack col0 + i*col32, Inverse 64-pt Column FFT
    if (tid < 64) {
        int ky = tid;
        float c0r = s_re[ky][0], c0i = s_im[ky][0];
        float c32r = s_re[ky][32], c32i = s_im[ky][32];
        s_re[ky][0] = c0r - c32i;
        s_im[ky][0] = c0i + c32r;
    }
    barrier();
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int col = k & 31;
        int jr = int(bitfieldReverse(uint(r)) >> 26);
        if (r < jr) {
            float tr = s_re[r][col], ti = s_im[r][col];
            s_re[r][col] = s_re[jr][col]; s_im[r][col] = s_im[jr][col];
            s_re[jr][col] = tr; s_im[jr][col] = ti;
        }
    }
    barrier();
    for (int s = 1; s <= 6; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int col = bf_id >> 5;
            int lbf = bf_id & 31;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = lut[kOffTwCos + widx];
            float wi = lut[kOffTwSin + widx];
            float r1 = s_re[i1][col], m1 = s_im[i1][col];
            float tr = wr * r1 - wi * m1;
            float ti = wr * m1 + wi * r1;
            float r0 = s_re[i0][col], m0 = s_im[i0][col];
            s_re[i1][col] = r0 - tr; s_im[i1][col] = m0 - ti;
            s_re[i0][col] = r0 + tr; s_im[i0][col] = m0 + ti;
        }
        barrier();
    }

    // 10. Inverse Hermitian unpack F'[r, 0..31], F'[r, 32] -> P'[0..31]
    {
        int r = tid >> 2;
        int sub = tid & 3;
        int ks[4];
        vec2 pa_arr[4], pb_arr[4];
        for (int p = 0; p < 4; ++p) {
            int k = 1 + sub * 4 + p;
            ks[p] = k;
            if (k <= 15) {
                int kc = 32 - k;
                float far = s_re[r][k], fai = s_im[r][k];
                float fbr = s_re[r][kc], fbi = s_im[r][kc];
                vec2 E = 0.5 * vec2(far + fbr, fai - fbi);
                vec2 WO = 0.5 * vec2(far - fbr, fai + fbi);
                float wr = lut[kOffTwCos + k], wi = lut[kOffTwSin + k];
                vec2 O = vec2(wr * WO.x - wi * WO.y, wr * WO.y + wi * WO.x);
                pa_arr[p] = vec2(E.x - O.y, E.y + O.x);
                pb_arr[p] = vec2(E.x + O.y, O.x - E.y);
            }
        }
        float q0r = 0.0, q0i = 0.0, q16r = 0.0, q16i = 0.0;
        if (sub == 0) {
            float F0 = s_re[r][0], F32 = s_im[r][0];
            q0r = 0.5 * (F0 + F32);
            q0i = 0.5 * (F0 - F32);
            q16r = s_re[r][16];
            q16i = -s_im[r][16];
        }
        barrier();
        for (int p = 0; p < 4; ++p) {
            int k = ks[p];
            if (k <= 15) {
                int kc = 32 - k;
                s_re[r][k] = pa_arr[p].x; s_im[r][k] = pa_arr[p].y;
                s_re[r][kc] = pb_arr[p].x; s_im[r][kc] = pb_arr[p].y;
            }
        }
        if (sub == 0) {
            s_re[r][0] = q0r; s_im[r][0] = q0i;
            s_re[r][16] = q16r; s_im[r][16] = q16i;
        }
        barrier();
    }

    // Bit-reverse P'[0..31] along cols for inverse 32-pt Row FFT
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        int jc = int(bitfieldReverse(uint(c)) >> 27);
        if (c < jc) {
            float tr = s_re[r][c], ti = s_im[r][c];
            s_re[r][c] = s_re[r][jc]; s_im[r][c] = s_im[r][jc];
            s_re[r][jc] = tr; s_im[r][jc] = ti;
        }
    }
    barrier();
    for (int s = 1; s <= 5; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int r = bf_id >> 4;
            int lbf = bf_id & 15;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = lut[kOffTwCos + widx];
            float wi = lut[kOffTwSin + widx];
            float r1 = s_re[r][i1], m1 = s_im[r][i1];
            float tr = wr * r1 - wi * m1;
            float ti = wr * m1 + wi * r1;
            float r0 = s_re[r][i0], m0 = s_im[r][i0];
            s_re[r][i1] = r0 - tr; s_im[r][i1] = m0 - ti;
            s_re[r][i0] = r0 + tr; s_im[r][i0] = m0 + ti;
        }
        barrier();
    }

    // 11. Sine synthesis window overlap-add into disjoint color den_out
    float inv_n = 1.0 / 2048.0;
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        int oy = py + r;
        if (oy >= 0 && oy < pc.H_out) {
            float wy = lut[kOffSinWin + r];
            int c0 = 2 * c, c1 = 2 * c + 1;
            int ox0 = px + c0;
            if (ox0 >= 0 && ox0 < pc.W_out) {
                float w0c = wy * lut[kOffSinWin + c0];
                den_out[oy * pc.W_out + ox0] += w0c * (inv_n * s_re[r][c] + w0c * mu_p);
            }
            int ox1 = px + c1;
            if (ox1 >= 0 && ox1 < pc.W_out) {
                float w1c = wy * lut[kOffSinWin + c1];
                den_out[oy * pc.W_out + ox1] += w1c * (inv_n * s_im[r][c] + w1c * mu_p);
            }
        }
    }
}
"""

SHADERS["k_v3_dv_half"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float z_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float den_in[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float dv_out[]; };

layout(push_constant) uniform PC { int H_out, W_out, Hv, Wv; } pc;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.Wv || y >= pc.Hv) return;
    float s = 0.0;
    int cnt = 0;
    for (int dy = 0; dy < 2 && 2 * y + dy < pc.H_out; ++dy) {
        int roff = (2 * y + dy) * pc.W_out;
        for (int dx = 0; dx < 2 && 2 * x + dx < pc.W_out; ++dx) {
            int i = roff + 2 * x + dx;
            float d = z_in[i] - den_in[i];
            s += d * d;
            ++cnt;
        }
    }
    dv_out[y * pc.Wv + x] = min((cnt > 0) ? (s / float(cnt)) : 0.0, 3.0);
}
"""

SHADERS["k_v3_vst_inv"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float den_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float z_in[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float dv_tile[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float lut[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float green_out[]; };

layout(push_constant) uniform PC {
    int H_out, W_out, Hv, Wv, full_H_out, origin_out_y;
    float u_min, u_max, inv_du, pad0;
    int phase_y, phase_x;
} pc;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.W_out || y >= pc.H_out) return;

    int b = clamp(((y + pc.origin_out_y) * 16) / pc.full_H_out, 0, 15);
    int inv_base = 4096 + b * 256;
    int dsig_base = 8192 + b * 256;
    int meta_base = 12288 + b * 8;
    float zmin = lut[meta_base + 2];
    float zmax = lut[meta_base + 3];
    float idz = lut[meta_base + 4];
    float inv_slo = lut[meta_base + 5];
    float inv_shi = lut[meta_base + 6];

    float lo = 1e30, hi = -1e30;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = clamp(y + dy, 0, pc.H_out - 1);
        int ro = yy * pc.W_out;
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = clamp(x + dx, 0, pc.W_out - 1);
            float v = z_in[ro + xx];
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    int i = y * pc.W_out + x;
    float zv = clamp(den_in[i], lo, hi);
    float u_est;
    if (zv <= zmin) {
        u_est = pc.u_min + (zv - zmin) * inv_slo;
    } else if (zv >= zmax) {
        u_est = pc.u_max + (zv - zmax) * inv_shi;
    } else {
        float f = (zv - zmin) * idz;
        int idx = min(254, max(0, int(f)));
        float t = f - float(idx);
        u_est = mix(lut[inv_base + idx], lut[inv_base + idx + 1], t);
    }
    if (u_est > pc.u_min && u_est < pc.u_max) {
        float fu = (u_est - pc.u_min) * pc.inv_du;
        int uidx = min(254, max(0, int(fu)));
        float ut = fu - float(uidx);
        float ds2 = mix(lut[dsig_base + uidx], lut[dsig_base + uidx + 1], ut);
        float ty = clamp(float(y + pc.phase_y) * (1.0 / 32.0), 0.0, float(pc.Hv - 1));
        float tx = clamp(float(x + pc.phase_x) * (1.0 / 32.0), 0.0, float(pc.Wv - 1));
        int ty0 = int(ty), ty1 = min(pc.Hv - 1, ty0 + 1);
        int tx0 = int(tx), tx1 = min(pc.Wv - 1, tx0 + 1);
        float fty = ty - float(ty0), ftx = tx - float(tx0);
        float d0 = mix(dv_tile[ty0 * pc.Wv + tx0], dv_tile[ty0 * pc.Wv + tx1], ftx);
        float d1 = mix(dv_tile[ty1 * pc.Wv + tx0], dv_tile[ty1 * pc.Wv + tx1], ftx);
        float dv_z = mix(d0, d1, fty);
        u_est += 0.25 * ds2 * dv_z;
    }
    green_out[i] = u_est;
}
"""

SHADERS["k_v3_impulse_clamp"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float dR[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float dB[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float mR[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float mB[]; };

layout(push_constant) uniform PC {
    int H, W;
    float imp_thr, pad0;
} pc;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.W || y >= pc.H) return;
    int ys[3] = int[3](max(0, y - 1), y, min(pc.H - 1, y + 1));
    int xs[3] = int[3](max(0, x - 1), x, min(pc.W - 1, x + 1));
    float r_mn = 1e30, r_mx = -1e30, b_mn = 1e30, b_mx = -1e30;
    for (int dy = 0; dy < 3; ++dy) {
        int ro = ys[dy] * pc.W;
        for (int dx = 0; dx < 3; ++dx) {
            if (dy == 1 && dx == 1) continue;
            int idx = ro + xs[dx];
            float rv = dR[idx], bv = dB[idx];
            r_mn = min(r_mn, rv); r_mx = max(r_mx, rv);
            b_mn = min(b_mn, bv); b_mx = max(b_mx, bv);
        }
    }
    int i = y * pc.W + x;
    float vr = dR[i], vb = dB[i];
    float tol_r = pc.imp_thr + 0.55 * max(0.0, r_mx - r_mn);
    float tol_b = pc.imp_thr + 0.55 * max(0.0, b_mx - b_mn);
    mR[i] = (r_mx >= r_mn) ? clamp(vr, r_mn - tol_r, r_mx + tol_r) : vr;
    mB[i] = (b_mx >= b_mn) ? clamp(vb, b_mn - tol_b, b_mx + tol_b) : vb;
}
"""

SHADERS["k_v3_down2"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float src[]; };
layout(set = 0, binding = 1) writeonly buffer B1 { float dst[]; };

layout(push_constant) uniform PC { int Hs, Ws, Hd, Wd; } pc;

int reflect_coord(int i, int n) {
    if (n <= 1) return 0;
    if (i < 0) i = -i;
    while (i >= n) {
        i = (i >= 2 * n - 1) ? (i % max(1, 2 * n - 2)) : (2 * n - 2 - i);
        if (i < 0) i = -i;
    }
    return clamp(i, 0, n - 1);
}

void main() {
    int xd = int(gl_GlobalInvocationID.x);
    int yd = int(gl_GlobalInvocationID.y);
    if (xd >= pc.Wd || yd >= pc.Hd) return;
    const float kw[5] = float[5](1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0);
    int yc = min(pc.Hs - 1, 2 * yd);
    int xc = min(pc.Ws - 1, 2 * xd);
    int rx[5];
    for (int kx = 0; kx < 5; ++kx) rx[kx] = reflect_coord(xc + kx - 2, pc.Ws);
    float acc = 0.0;
    for (int ky = 0; ky < 5; ++ky) {
        int ry = reflect_coord(yc + ky - 2, pc.Hs);
        int roff = ry * pc.Ws;
        float row_s = 0.0;
        for (int kx = 0; kx < 5; ++kx) row_s += kw[kx] * src[roff + rx[kx]];
        acc += kw[ky] * row_s;
    }
    dst[yd * pc.Wd + xd] = acc;
}
"""

SHADERS["k_v3_up2_lap"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float cur[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float coarse[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float out_buf[]; };

layout(push_constant) uniform PC { int Hs, Ws, Hd, Wd, mode; } pc;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.Ws || y >= pc.Hs) return;
    int i = y * pc.Ws + x;
    if (pc.mode == 2) {
        out_buf[i] = cur[(2 * y) * (2 * pc.Ws) + (2 * x)];
        return;
    }
    if (pc.mode == 3) {
        out_buf[2 * i + 0] = cur[i];
        out_buf[2 * i + 1] = coarse[i];
        return;
    }
    if (pc.mode == 4) {
        out_buf[i] = cur[2 * i + 0];
        return;
    }
    if (pc.mode == 5) {
        out_buf[i] = cur[2 * i + 1];
        return;
    }
    if (pc.mode == 7) {
        out_buf[i] = cur[i];
        return;
    }
    if (pc.mode == 8) {
        out_buf[i] = cur[i] + uintBitsToFloat(uint(pc.Hd)) * coarse[i];
        return;
    }
    if (pc.mode == 6) {
        int rm = max(0, y - 1), rp = min(max(0, pc.Hs - 1), y + 1);
        int cm = max(0, x - 1), cp = min(max(0, pc.Ws - 1), x + 1);
        int rs[3] = int[3](rm, y, rp);
        int cs[3] = int[3](cm, x, cp);
        float kw3[3] = float[3](0.25, 0.50, 0.25);
        float gm = 0.0;
        for (int dy = 0; dy < 3; ++dy) {
            int ro = pc.Hd + rs[dy] * max(1, pc.Ws);
            gm += kw3[dy] * (kw3[0] * cur[4 * (ro + cs[0]) + 3] +
                             kw3[1] * cur[4 * (ro + cs[1]) + 3] +
                             kw3[2] * cur[4 * (ro + cs[2]) + 3]);
        }
        vec2 bt = clamp(unpackHalf2x16(floatBitsToUint(cur[4 * (pc.Wd + i) + 2])), 0.0, 1.0);
        float g_pos = max(0.0, cur[4 * (pc.Hd + i) + 3]);
        float x_nlt = clamp(g_pos, 0.0, 1.0);
        float nlt2 = max(0.0, cur[12] + x_nlt * (cur[13] + x_nlt * cur[14]));
        float vloc = max(0.0, coarse[432] * (cur[0] + cur[1] * g_pos) + coarse[433] * nlt2);
        out_buf[4 * i + 0] = gm;
        out_buf[4 * i + 1] = bt.x;
        out_buf[4 * i + 2] = bt.y;
        out_buf[4 * i + 3] = vloc;
        return;
    }
    float ys = clamp(0.5 * float(y), 0.0, float(max(0, pc.Hd - 1)));
    float xs = clamp(0.5 * float(x), 0.0, float(max(0, pc.Wd - 1)));
    int r0 = clamp(int(ys), 0, max(0, pc.Hd - 2));
    int r1 = min(max(0, pc.Hd - 1), r0 + 1);
    int c0 = clamp(int(xs), 0, max(0, pc.Wd - 2));
    int c1 = min(max(0, pc.Wd - 1), c0 + 1);
    float fy = ys - float(r0), fx = xs - float(c0);
    float v0 = mix(coarse[r0 * pc.Wd + c0], coarse[r0 * pc.Wd + c1], fx);
    float v1 = mix(coarse[r1 * pc.Wd + c0], coarse[r1 * pc.Wd + c1], fx);
    float up = mix(v0, v1, fy);
    out_buf[i] = (pc.mode == 0) ? (cur[i] - up) : (up + cur[i]);
}
"""

SHADERS["k_v3_odd_huber"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { vec2 in_dRB[]; };
layout(set = 0, binding = 1) writeonly buffer B1 { vec2 out_dRB[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float in_G[]; };
layout(set = 0, binding = 3) readonly buffer B3 { vec4 b_guide_half[]; };
layout(set = 0, binding = 4) readonly buffer B4 { float b_cov_lut[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { vec4 b_diag[]; };

layout(push_constant) uniform PC {
    int H, W, Hh, Wh;
    int lv, apply_zero_shrink, parity_mode, flags;
    float rank_rel, hub1, hub2, shrink_tau_z;
    float lum_barrier_inv2s2, reserved0, reserved1, reserved2;
} pc;

void v3_psd2x2_sqrt(float a, float b, float c, out float r00, out float r01, out float r11) {
    float a_p = max(0.0, a);
    float c_p = max(0.0, c);
    float det = max(0.0, a_p * c_p - b * b);
    float s = sqrt(det);
    float tr_s = a_p + c_p + 2.0 * s;
    if (tr_s <= 1e-30) {
        r00 = 0.0; r01 = 0.0; r11 = 0.0;
        return;
    }
    float inv_t = 1.0 / sqrt(tr_s);
    r00 = (a_p + s) * inv_t;
    r01 = b * inv_t;
    r11 = (c_p + s) * inv_t;
}

void v3_psd2x2_eig_maha(
    float s_rr, float s_rb, float s_bb, float rank_rel,
    float vx, float vy,
    out int out_rank, out float out_m2, out float proj_x, out float proj_y
) {
    float a = max(0.0, s_rr);
    float c = max(0.0, s_bb);
    float tr = a + c;
    if (tr <= 1e-30) {
        out_rank = 0; out_m2 = 0.0; proj_x = 0.0; proj_y = 0.0;
        return;
    }
    float diff = a - c;
    float disc = sqrt(diff * diff + 4.0 * s_rb * s_rb);
    float lam1 = 0.5 * (tr + disc);
    if (lam1 <= 1e-30) {
        out_rank = 0; out_m2 = 0.0; proj_x = 0.0; proj_y = 0.0;
        return;
    }
    float lam2 = max(0.0, 0.5 * (tr - disc));
    float u1x = 1.0, u1y = 0.0;
    if (abs(s_rb) > 1e-12 * lam1) {
        float rx = (a >= c) ? (0.5 * (diff + disc)) : s_rb;
        float ry = (a >= c) ? s_rb : (0.5 * (-diff + disc));
        float inv_n = 1.0 / sqrt(rx * rx + ry * ry);
        u1x = rx * inv_n;
        u1y = ry * inv_n;
    } else if (c > a) {
        u1x = 0.0;
        u1y = 1.0;
    }
    float u2x = -u1y;
    float u2y = u1x;
    float p1 = u1x * vx + u1y * vy;
    float p2 = u2x * vx + u2y * vy;
    out_rank = 1;
    out_m2 = (p1 * p1) / lam1;
    proj_x = p1 * u1x;
    proj_y = p1 * u1y;
    if (lam2 > rank_rel * lam1) {
        out_rank = 2;
        out_m2 += (p2 * p2) / lam2;
        proj_x += p2 * u2x;
        proj_y += p2 * u2y;
    }
}

float v3_band_gamma(int lut_off, int oy_par, int ox_par, int yi, int xi, int yj, int xj) {
    int ph = (((yi + oy_par) & 1) << 1) | ((xi + ox_par) & 1);
    int dy = clamp(yj - yi, -2, 2);
    int dx = clamp(xj - xi, -2, 2);
    return b_cov_lut[lut_off + 8 + ph * 25 + (dy + 2) * 5 + (dx + 2)];
}

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.W || y >= pc.H) return;
    int ci = y * pc.W + x;
    vec2 s0 = in_dRB[ci];
    if (pc.H < 2 || pc.W < 2) {
        out_dRB[ci] = s0;
        if (pc.parity_mode != 0) {
            b_diag[2 * ci + 0] = vec4(0.0, s0.x, s0.y, 0.0);
            b_diag[2 * ci + 1] = vec4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }
    int lut_off = ((pc.flags & 1) != 0) ? (pc.lv * 108) : 0;
    float wb_r2 = b_cov_lut[lut_off + 0];
    float wb_b2 = b_cov_lut[lut_off + 1];
    float var_g = b_cov_lut[lut_off + 2];
    float var_gm = b_cov_lut[lut_off + 3];
    float cov_ggm = b_cov_lut[lut_off + 4];
    int oy_par = int(b_cov_lut[lut_off + 5]);
    int ox_par = int(b_cov_lut[lut_off + 6]);
    float step_h = 0.5 * float(1 << pc.lv);

    const float kw_raw[9] = float[9](
        0.075, 0.125, 0.075,
        0.125, 0.200, 0.125,
        0.075, 0.125, 0.075
    );
    int uy[9];
    int ux[9];
    float ukw[9];
    int n_sites = 1;
    uy[0] = y;
    ux[0] = x;
    ukw[0] = 0.200;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(y + dy, 0, pc.H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            int nx = clamp(x + dx, 0, pc.W - 1);
            float kw = kw_raw[(dy + 1) * 3 + (dx + 1)];
            int found = -1;
            for (int k = 0; k < n_sites; ++k) {
                if (uy[k] == ny && ux[k] == nx) { found = k; break; }
            }
            if (found >= 0) {
                ukw[found] += kw;
            } else {
                uy[n_sites] = ny;
                ux[n_sites] = nx;
                ukw[n_sites] = kw;
                ++n_sites;
            }
        }
    }

    float sr[9];
    float sb[9];
    float sg[9];
    float l00[9];
    float l01[9];
    float l11[9];
    for (int k = 0; k < n_sites; ++k) {
        int idx = uy[k] * pc.W + ux[k];
        vec2 sv = in_dRB[idx];
        sr[k] = sv.x;
        sb[k] = sv.y;
        sg[k] = in_G[idx];

        float yh = clamp((float(uy[k]) + 0.5) * step_h - 0.5, 0.0, float(max(0, pc.Hh - 1)));
        float xh = clamp((float(ux[k]) + 0.5) * step_h - 0.5, 0.0, float(max(0, pc.Wh - 1)));
        int r0 = min(int(floor(yh)), max(0, pc.Hh - 2));
        int c0 = min(int(floor(xh)), max(0, pc.Wh - 2));
        int r1 = min(max(0, pc.Hh - 1), r0 + 1);
        int c1 = min(max(0, pc.Wh - 1), c0 + 1);
        float fy = yh - float(r0);
        float fx = xh - float(c0);
        vec4 p00 = b_guide_half[r0 * pc.Wh + c0];
        vec4 p01 = b_guide_half[r0 * pc.Wh + c1];
        vec4 p10 = b_guide_half[r1 * pc.Wh + c0];
        vec4 p11 = b_guide_half[r1 * pc.Wh + c1];
        vec4 g4 = (1.0 - fy) * ((1.0 - fx) * p00 + fx * p01) +
                  fy * ((1.0 - fx) * p10 + fx * p11);
        float br = clamp(g4.y, 0.0, 1.0);
        float bb = clamp(g4.z, 0.0, 1.0);
        float vloc = max(0.0, g4.w);
        float omr = 1.0 - br;
        float omb = 1.0 - bb;
        float c_rr_g = br * br * var_g + 2.0 * br * omr * cov_ggm + omr * omr * var_gm;
        float c_bb_g = bb * bb * var_g + 2.0 * bb * omb * cov_ggm + omb * omb * var_gm;
        float c_rb_g = br * bb * var_g + (br * omb + omr * bb) * cov_ggm + omr * omb * var_gm;
        v3_psd2x2_sqrt(vloc * (wb_r2 + c_rr_g), vloc * c_rb_g, vloc * (wb_b2 + c_bb_g), l00[k], l01[k], l11[k]);
    }

    float g00 = v3_band_gamma(lut_off, oy_par, ox_par, uy[0], ux[0], uy[0], ux[0]);
    float c00_rr = g00 * (l00[0] * l00[0] + l01[0] * l01[0]);
    float c00_rb = g00 * (l00[0] * l01[0] + l01[0] * l11[0]);
    float c00_bb = g00 * (l01[0] * l01[0] + l11[0] * l11[0]);
    int r0_rank = 0;
    float dummy_m2 = 0.0, dummy_px = 0.0, dummy_py = 0.0;
    v3_psd2x2_eig_maha(c00_rr, c00_rb, c00_bb, pc.rank_rel, 0.0, 0.0, r0_rank, dummy_m2, dummy_px, dummy_py);
    if (r0_rank == 0) {
        out_dRB[ci] = vec2(sr[0], sb[0]);
        if (pc.parity_mode != 0) {
            b_diag[2 * ci + 0] = vec4(0.0, sr[0], sb[0], 0.0);
            b_diag[2 * ci + 1] = vec4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }

    float q_num = 0.0, q_den = 0.0;
    int r_nb[9];
    float m2_nb[9];
    r_nb[0] = 0;
    m2_nb[0] = 0.0;
    for (int k = 1; k < n_sites; ++k) {
        float gkk = v3_band_gamma(lut_off, oy_par, ox_par, uy[k], ux[k], uy[k], ux[k]);
        float cjj_rr = gkk * (l00[k] * l00[k] + l01[k] * l01[k]);
        float cjj_rb = gkk * (l00[k] * l01[k] + l01[k] * l11[k]);
        float cjj_bb = gkk * (l01[k] * l01[k] + l11[k] * l11[k]);
        float gk0 = v3_band_gamma(lut_off, oy_par, ox_par, uy[k], ux[k], uy[0], ux[0]);
        float cj0_rr = gk0 * (l00[k] * l00[0] + l01[k] * l01[0]);
        float cj0_rb = gk0 * (l00[k] * l01[0] + l01[k] * l11[0]);
        float cj0_br = gk0 * (l01[k] * l00[0] + l11[k] * l01[0]);
        float cj0_bb = gk0 * (l01[k] * l01[0] + l11[k] * l11[0]);
        float sd_rr = cjj_rr + c00_rr - 2.0 * cj0_rr;
        float sd_rb = cjj_rb + c00_rb - (cj0_rb + cj0_br);
        float sd_bb = cjj_bb + c00_bb - 2.0 * cj0_bb;
        int rk = 0;
        float m2 = 0.0, px = 0.0, py = 0.0;
        v3_psd2x2_eig_maha(sd_rr, sd_rb, sd_bb, pc.rank_rel, sr[k] - sr[0], sb[k] - sb[0], rk, m2, px, py);
        r_nb[k] = rk;
        m2_nb[k] = m2;
        if (rk > 0) {
            q_num += ukw[k] * (m2 / float(rk));
            q_den += ukw[k];
        }
    }
    float q_var = (q_den > 0.0) ? (q_num / q_den) : 0.0;
    float nu = 1.0 / (1.0 + q_var * q_var);

    float w[9];
    w[0] = ukw[0];
    float w_sum = w[0];
    for (int k = 1; k < n_sites; ++k) {
        float hcut = (r_nb[k] >= 2) ? pc.hub2 : pc.hub1;
        float hub = (m2_nb[k] > 0.0) ? min(1.0, hcut / sqrt(m2_nb[k])) : 1.0;
        float dg = sg[k] - sg[0];
        float w_lum = exp(-clamp(dg * dg * pc.lum_barrier_inv2s2, 0.0, 40.0));
        w[k] = ukw[k] * nu * hub * w_lum;
        w_sum += w[k];
    }

    float a_w[9];
    float inv_w = 1.0 / max(1e-20, w_sum);
    float d_diff_r = 0.0, d_diff_b = 0.0;
    for (int k = 0; k < n_sites; ++k) {
        a_w[k] = w[k] * inv_w;
        d_diff_r += a_w[k] * sr[k];
        d_diff_b += a_w[k] * sb[k];
    }

    float sp_rr = 0.0, sp_rb = 0.0, sp_bb = 0.0;
    for (int i = 0; i < n_sites; ++i) {
        float gii = v3_band_gamma(lut_off, oy_par, ox_par, uy[i], ux[i], uy[i], ux[i]);
        float cii_rr = gii * (l00[i] * l00[i] + l01[i] * l01[i]);
        float cii_rb = gii * (l00[i] * l01[i] + l01[i] * l11[i]);
        float cii_bb = gii * (l01[i] * l01[i] + l11[i] * l11[i]);
        float wi2 = a_w[i] * a_w[i];
        sp_rr += wi2 * cii_rr;
        sp_rb += wi2 * cii_rb;
        sp_bb += wi2 * cii_bb;
        for (int j = i + 1; j < n_sites; ++j) {
            float gij = v3_band_gamma(lut_off, oy_par, ox_par, uy[i], ux[i], uy[j], ux[j]);
            float cij_rr = gij * (l00[i] * l00[j] + l01[i] * l01[j]);
            float cij_rb = gij * (l00[i] * l01[j] + l01[i] * l11[j]);
            float cij_br = gij * (l01[i] * l00[j] + l11[i] * l01[j]);
            float cij_bb = gij * (l01[i] * l01[j] + l11[i] * l11[j]);
            float wij = a_w[i] * a_w[j];
            sp_rr += 2.0 * wij * cij_rr;
            sp_rb += wij * (cij_rb + cij_br);
            sp_bb += 2.0 * wij * cij_bb;
        }
    }

    int sp_rank = 0;
    float m2_post = 0.0, proj_r = 0.0, proj_b = 0.0;
    v3_psd2x2_eig_maha(sp_rr, sp_rb, sp_bb, pc.rank_rel, d_diff_r, d_diff_b, sp_rank, m2_post, proj_r, proj_b);
    float q_amp = sqrt(max(0.0, m2_post));

    if (pc.apply_zero_shrink == 0 || sp_rank == 0) {
        out_dRB[ci] = vec2(d_diff_r, d_diff_b);
        if (pc.parity_mode != 0) {
            b_diag[2 * ci + 0] = vec4(q_var, d_diff_r, d_diff_b, q_amp);
            b_diag[2 * ci + 1] = vec4(sp_rr, sp_rb, sp_bb, 1.0);
        }
        return;
    }

    float gain = (q_amp > 0.0) ? max(0.0, 1.0 - pc.shrink_tau_z / q_amp) : 0.0;
    out_dRB[ci] = vec2(d_diff_r - (1.0 - gain) * proj_r, d_diff_b - (1.0 - gain) * proj_b);
    if (pc.parity_mode != 0) {
        b_diag[2 * ci + 0] = vec4(q_var, d_diff_r, d_diff_b, q_amp);
        b_diag[2 * ci + 1] = vec4(sp_rr, sp_rb, sp_bb, 0.0);
    }
}
"""

SHADERS["k_v3_assemble_rgb"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float green_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float dR_1x[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float dB_1x[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float outR[]; };
layout(set = 0, binding = 4) readonly buffer B4 { vec4 v3_guides[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float outB[]; };

layout(push_constant) uniform PC {
    int H1, W1, H_out, W_out;
    int out_scale, Hh, Wh, anc_off;
    float inv_wb_r, inv_wb_b, inv_2sig_g2, pad0;
} pc;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.W_out || y >= pc.H_out) return;
    int i = y * pc.W_out + x;
    float gv = green_in[i];
    float h_step = (pc.out_scale == 2) ? 0.25 : 0.5;
    float yh = clamp((float(y) + 0.5) * h_step - 0.5, 0.0, float(max(0, pc.Hh - 1)));
    float xh = clamp((float(x) + 0.5) * h_step - 0.5, 0.0, float(max(0, pc.Wh - 1)));
    int hr0 = min(int(floor(yh)), max(0, pc.Hh - 2)), hr1 = min(hr0 + 1, max(0, pc.Hh - 1));
    int hc0 = min(int(floor(xh)), max(0, pc.Wh - 2)), hc1 = min(hc0 + 1, max(0, pc.Wh - 1));
    float hfy = yh - float(hr0), hfx = xh - float(hc0);
    vec2 bt00 = unpackHalf2x16(floatBitsToUint(v3_guides[pc.anc_off + hr0 * pc.Wh + hc0].z));
    vec2 bt01 = unpackHalf2x16(floatBitsToUint(v3_guides[pc.anc_off + hr0 * pc.Wh + hc1].z));
    vec2 bt10 = unpackHalf2x16(floatBitsToUint(v3_guides[pc.anc_off + hr1 * pc.Wh + hc0].z));
    vec2 bt11 = unpackHalf2x16(floatBitsToUint(v3_guides[pc.anc_off + hr1 * pc.Wh + hc1].z));
    vec2 beta = clamp(mix(mix(bt00, bt01, hfx), mix(bt10, bt11, hfx), hfy), 0.0, 1.0);
    float br = beta.x, bb = beta.y;
    float gm = gv;
    if (br < 0.9999 || bb < 0.9999) {
        int cov_off = pc.anc_off - pc.Hh * pc.Wh;
        float kw[3] = float[3](0.25, 0.50, 0.25);
        float gb4[4];
        int hrs[4] = int[4](hr0, hr0, hr1, hr1);
        int hcs[4] = int[4](hc0, hc1, hc0, hc1);
        for (int q = 0; q < 4; ++q) {
            int rm = max(0, hrs[q] - 1), rp = min(max(0, pc.Hh - 1), hrs[q] + 1);
            int cm = max(0, hcs[q] - 1), cp = min(max(0, pc.Wh - 1), hcs[q] + 1);
            int rs[3] = int[3](rm, hrs[q], rp);
            int cs[3] = int[3](cm, hcs[q], cp);
            float acc = 0.0;
            for (int dy = 0; dy < 3; ++dy) {
                int ro = cov_off + rs[dy] * max(1, pc.Wh);
                acc += kw[dy] * (kw[0] * v3_guides[ro + cs[0]].w + kw[1] * v3_guides[ro + cs[1]].w + kw[2] * v3_guides[ro + cs[2]].w);
            }
            gb4[q] = acc;
        }
        gm = mix(mix(gb4[0], gb4[1], hfx), mix(gb4[2], gb4[3], hfx), hfy);
    }

    float dr, db;
    if (pc.out_scale == 1) {
        int i1 = y * pc.W1 + x;
        dr = dR_1x[i1];
        db = dB_1x[i1];
    } else {
        int ry0 = clamp(y >> 1, 0, pc.H1 - 1);
        int ry1 = ((y & 1) != 0) ? min(pc.H1 - 1, ry0 + 1) : ry0;
        int cx0 = clamp(x >> 1, 0, pc.W1 - 1);
        int cx1 = ((x & 1) != 0) ? min(pc.W1 - 1, cx0 + 1) : cx0;
        float wy0 = ((y & 1) != 0) ? 0.5 : 1.0;
        float wy1 = ((y & 1) != 0) ? 0.5 : 0.0;
        float wx0 = ((x & 1) != 0) ? 0.5 : 1.0;
        float wx1 = ((x & 1) != 0) ? 0.5 : 0.0;
        float dg00 = green_in[(2 * ry0) * pc.W_out + 2 * cx0] - gv;
        float dg01 = green_in[(2 * ry0) * pc.W_out + 2 * cx1] - gv;
        float dg10 = green_in[(2 * ry1) * pc.W_out + 2 * cx0] - gv;
        float dg11 = green_in[(2 * ry1) * pc.W_out + 2 * cx1] - gv;
        float br2_s = br * br * pc.inv_2sig_g2;
        float bb2_s = bb * bb * pc.inv_2sig_g2;
        int i00 = ry0 * pc.W1 + cx0, i01 = ry0 * pc.W1 + cx1;
        int i10 = ry1 * pc.W1 + cx0, i11 = ry1 * pc.W1 + cx1;
        float wr00 = wy0 * wx0 * (fast_exp_neg(dg00 * dg00 * br2_s) + 1e-4);
        float wr01 = wy0 * wx1 * (fast_exp_neg(dg01 * dg01 * br2_s) + 1e-4);
        float wr10 = wy1 * wx0 * (fast_exp_neg(dg10 * dg10 * br2_s) + 1e-4);
        float wr11 = wy1 * wx1 * (fast_exp_neg(dg11 * dg11 * br2_s) + 1e-4);
        dr = (wr00 * dR_1x[i00] + wr01 * dR_1x[i01] + wr10 * dR_1x[i10] + wr11 * dR_1x[i11]) /
             max(1e-12, wr00 + wr01 + wr10 + wr11);
        float wb00 = wy0 * wx0 * (fast_exp_neg(dg00 * dg00 * bb2_s) + 1e-4);
        float wb01 = wy0 * wx1 * (fast_exp_neg(dg01 * dg01 * bb2_s) + 1e-4);
        float wb10 = wy1 * wx0 * (fast_exp_neg(dg10 * dg10 * bb2_s) + 1e-4);
        float wb11 = wy1 * wx1 * (fast_exp_neg(dg11 * dg11 * bb2_s) + 1e-4);
        db = (wb00 * dB_1x[i00] + wb01 * dB_1x[i01] + wb10 * dB_1x[i10] + wb11 * dB_1x[i11]) /
             max(1e-12, wb00 + wb01 + wb10 + wb11);
    }
    outR[i] = (br * gv + (1.0 - br) * gm + dr) * pc.inv_wb_r;
    outB[i] = (bb * gv + (1.0 - bb) * gm + db) * pc.inv_wb_b;
}
"""

SHADERS["k_m5a_zero_u32"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) writeonly buffer B0 { uint dst[]; };
layout(push_constant) uniform PC { uint count; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.count) dst[i] = 0u;
}
"""

SHADERS["k_m5a_scatter"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float raw_slice[]; };
layout(set = 0, binding = 1) readonly buffer B1 { vec4 flow_mw_slice[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float rgb_band_in[]; };
layout(set = 0, binding = 3) buffer B3 { int gm_i32[]; };
layout(set = 0, binding = 4) buffer B4 { uint tile_stats[]; };
layout(set = 0, binding = 5) readonly buffer B5 { float params[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh;
    int H_out, W_out, out_scale, tile;
    int nr, nc, nr_band, tr_b0;
    int band_y0, band_h, rgb_in_y0, rgb_in_h;
    int sy0, sy_cnt, hy0, hy_cnt;
    int frame_n, is_it0, zero_gm_only, eval_gls_mode;
    float v_scale, quad, q_scale, t_shared;
} pc;

void m5a_atomic_add_u64(int idx, uint dq) {
    if (dq == 0u) return;
    uint old_lo = atomicAdd(tile_stats[idx + 0], dq);
    if (old_lo > 0xFFFFFFFFu - dq) atomicAdd(tile_stats[idx + 1], 1u);
}

void m5a_atomic_add_i64(int idx, int dq) {
    if (dq == 0) return;
    uint ulo = uint(dq);
    uint uhi = (dq < 0) ? 0xFFFFFFFFu : 0u;
    uint old_lo = atomicAdd(tile_stats[idx + 0], ulo);
    uint carry = (old_lo > 0xFFFFFFFFu - ulo) ? 1u : 0u;
    uint add_hi = uhi + carry;
    if (add_hi != 0u) atomicAdd(tile_stats[idx + 1], add_hi);
}

vec4 sample_fm(float y, float x) {
    int hy = clamp(int(floor(y)), 0, pc.Hh - 2);
    int hx = clamp(int(floor(x)), 0, pc.Wh - 2);
    int hy1 = min(hy + 1, pc.Hh - 1);
    int hx1 = min(hx + 1, pc.Wh - 1);
    float fy = clamp(y - float(hy), 0.0, 1.0);
    float fx = clamp(x - float(hx), 0.0, 1.0);
    int sy_0 = clamp(hy - pc.hy0, 0, pc.hy_cnt - 1);
    int sy_1 = clamp(hy1 - pc.hy0, 0, pc.hy_cnt - 1);
    vec4 v00 = flow_mw_slice[sy_0 * pc.Wh + hx];
    vec4 v01 = flow_mw_slice[sy_0 * pc.Wh + hx1];
    vec4 v10 = flow_mw_slice[sy_1 * pc.Wh + hx];
    vec4 v11 = flow_mw_slice[sy_1 * pc.Wh + hx1];
    return mix(mix(v00, v01, fx), mix(v10, v11, fx), fy);
}

float m5a_fast_erf(float x) {
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    float val = 1.0 - poly * exp(-ax * ax);
    return (x >= 0.0) ? val : -val;
}

void m5a_a4_weights_6tap(float coord_2x, float inv_blur, out int out_f0, out float w[6]) {
    int i0 = int(floor(coord_2x));
    out_f0 = i0 - 2;
    float u = coord_2x - float(i0);
    float ib = max(0.35, inv_blur);
    float sig = max(0.32, 0.90 * sqrt(max(0.0, 1.0 / (ib * ib) - 0.75)));
    float inv_s2 = 0.70710678 / sig;
    float w0[6], ts[6];
    float s0 = 0.0;
    for (int d = 0; d < 6; ++d) {
        float t = float(d - 2) - u;
        ts[d] = t;
        float b = 0.5 * (m5a_fast_erf((t + 1.0) * inv_s2) - m5a_fast_erf((t - 1.0) * inv_s2));
        float at = abs(t);
        float win = 1.0;
        if (at > 2.0) {
            float st = min(1.0, at - 2.0);
            win = 1.0 - st * st * (3.0 - 2.0 * st);
        }
        w0[d] = max(0.0, b * win);
        s0 += w0[d];
    }
    float inv_sum0 = 1.0 / max(1e-12, s0);
    float m1 = 0.0, m2 = 0.0;
    for (int d = 0; d < 6; ++d) {
        w0[d] *= inv_sum0;
        m1 += w0[d] * ts[d];
        m2 += w0[d] * ts[d] * ts[d];
    }
    float alpha = m1 / max(1e-12, m2);
    float sw = 0.0;
    for (int d = 0; d < 6; ++d) {
        w[d] = max(0.0, w0[d] * (1.0 - alpha * ts[d]));
        sw += w[d];
    }
    float inv_sw = 1.0 / max(1e-12, sw);
    for (int d = 0; d < 6; ++d) w[d] *= inv_sw;
}

void main() {
    int c = int(gl_GlobalInvocationID.x);
    int Y = int(gl_GlobalInvocationID.y);
    if (c >= pc.W1 || Y >= pc.sy_cnt) return;
    int r = pc.sy0 + Y;

    int fp_off = 48 + pc.frame_n * 16;
    float rv_n = params[fp_off + 0];
    float sh_n = params[fp_off + 1];
    float sat_n = params[fp_off + 2];
    bool all_valid = (params[fp_off + 3] > 0.5);
    bool unit_mw = (params[fp_off + 4] > 0.5);
    bool has_flow = (params[fp_off + 5] > 0.5);
    bool const_shift = (params[fp_off + 6] > 0.5);
    float shift_y = params[fp_off + 7];
    float shift_x = params[fp_off + 8];
    float inv_blur = params[fp_off + 9];
    float half_tau2 = params[fp_off + 10];
    float ois_r0 = params[fp_off + 11], ois_r1 = params[fp_off + 12];
    float ois_b0 = params[fp_off + 13], ois_b1 = params[fp_off + 14];
    bool has_sat = (params[fp_off + 15] > 0.5);

    float v = raw_slice[Y * pc.W1 + c];
    if (!all_valid && (isnan(v) || isinf(v) || (has_sat && v >= sat_n))) return;

    float yb = float(r), xb = float(c);
    if (const_shift) {
        yb -= shift_y;
        xb -= shift_x;
    } else if (has_flow) {
        for (int k = 0; k < 5; ++k) {
            float y = clamp(yb * 0.5, 0.0, float(pc.Hh - 1));
            float x = clamp(xb * 0.5, 0.0, float(pc.Wh - 1));
            vec4 fm = sample_fm(y, x);
            float ny = fma(-2.0, fm.x, float(r));
            float nx = fma(-2.0, fm.y, float(c));
            bool settled = (abs(ny - yb) <= 1e-7 && abs(nx - xb) <= 1e-7);
            yb = ny; xb = nx;
            if (settled) break;
        }
    }
    if (isnan(yb) || isinf(yb) || isnan(xb) || isinf(xb) ||
        yb < 0.0 || yb > float(pc.H1 - 1) || xb < 0.0 || xb > float(pc.W1 - 1)) return;

    int ch = int(params[8 + (r % 6) * 6 + (c % 6)] + 0.5);
    float ry = yb, rx = xb;
    if (ch != 1) {
        float lca_rk1 = params[0], lca_rk2 = params[1];
        float lca_bk1 = params[2], lca_bk2 = params[3];
        float cy_opt = params[4], cx_opt = params[5], inv_ropt = params[6];
        float dyc = yb - cy_opt, dxc = xb - cx_opt;
        float rn = (dxc * inv_ropt) * (dxc * inv_ropt) + (dyc * inv_ropt) * (dyc * inv_ropt);
        float lca = (ch == 0) ? (lca_rk1 + lca_rk2 * rn) : (lca_bk1 + lca_bk2 * rn);
        ry -= lca * dyc + ((ch == 0) ? ois_r0 : ois_b0);
        rx -= lca * dxc + ((ch == 0) ? ois_r1 : ois_b1);
    }

    float yo = float(pc.out_scale) * ry;
    float xo = float(pc.out_scale) * rx;
    if (yo < float(pc.band_y0) - 3.0 || yo > float(pc.band_y0 + pc.band_h) + 2.0) return;

    float gate = (unit_mw || !has_flow) ? 1.0 : clamp(sample_fm(yb * 0.5, xb * 0.5).z, 0.0, 1.0);
    if (gate <= 0.0) return;

    float proj = 0.0, v_proj = 0.0, p_min = 1e30, p_max = -1e30;
    float ky[6], kx[6];
    int fr0 = 0, fc0 = 0;
    int cand_base = pc.rgb_in_h * pc.W_out * 3;

    if (pc.out_scale == 2) {
        m5a_a4_weights_6tap(yo, inv_blur, fr0, ky);
        m5a_a4_weights_6tap(xo, inv_blur, fc0, kx);
        for (int dr = 0; dr < 6; ++dr) {
            if (ky[dr] <= 0.0) continue;
            int fr = clamp(fr0 + dr, 0, pc.H_out - 1);
            int lry = clamp(fr - pc.rgb_in_y0, 0, pc.rgb_in_h - 1);
            int rbase = lry * pc.W_out * 3 + ch;
            int cbase = cand_base + clamp(fr - pc.band_y0, 0, pc.band_h - 1) * pc.W_out * 3 + ch;
            float row_acc = 0.0, v_acc = 0.0;
            for (int dc = 0; dc < 6; ++dc) {
                int fc = clamp(fc0 + dc, 0, pc.W_out - 1);
                float sv = rgb_band_in[rbase + fc * 3];
                if (kx[dc] > 0.0) {
                    p_min = min(p_min, sv);
                    p_max = max(p_max, sv);
                    if (pc.eval_gls_mode != 0) v_acc += kx[dc] * rgb_band_in[cbase + fc * 3];
                }
                row_acc += kx[dc] * sv;
            }
            proj += ky[dr] * row_acc;
            if (pc.eval_gls_mode != 0) v_proj += ky[dr] * v_acc;
        }
    } else {
        float y_c = clamp(yo, 0.0, float(pc.H_out - 1));
        float x_c = clamp(xo, 0.0, float(pc.W_out - 1));
        fr0 = int(y_c); fc0 = int(x_c);
        int y1i = min(pc.H_out - 1, fr0 + 1), x1i = min(pc.W_out - 1, fc0 + 1);
        float ty = y_c - float(fr0), tx = x_c - float(fc0);
        ky[0] = 1.0 - ty; ky[1] = ty;
        kx[0] = 1.0 - tx; kx[1] = tx;
        int ly0 = clamp(fr0 - pc.rgb_in_y0, 0, pc.rgb_in_h - 1);
        int ly1 = clamp(y1i - pc.rgb_in_y0, 0, pc.rgb_in_h - 1);
        float a = rgb_band_in[(ly0 * pc.W_out + fc0) * 3 + ch];
        float b = rgb_band_in[(ly0 * pc.W_out + x1i) * 3 + ch];
        float c1 = rgb_band_in[(ly1 * pc.W_out + fc0) * 3 + ch];
        float d = rgb_band_in[(ly1 * pc.W_out + x1i) * 3 + ch];
        p_min = min(min(a,b),min(c1,d)); p_max = max(max(a,b),max(c1,d));
        proj = ky[0]*(kx[0]*a + kx[1]*b) + ky[1]*(kx[0]*c1 + kx[1]*d);
        if (pc.eval_gls_mode != 0) {
            int cy0 = clamp(fr0 - pc.band_y0, 0, pc.band_h - 1);
            int cy1 = clamp(y1i - pc.band_y0, 0, pc.band_h - 1);
            float ca = rgb_band_in[cand_base + (cy0 * pc.W_out + fc0) * 3 + ch];
            float cb = rgb_band_in[cand_base + (cy0 * pc.W_out + x1i) * 3 + ch];
            float cc = rgb_band_in[cand_base + (cy1 * pc.W_out + fc0) * 3 + ch];
            float cd = rgb_band_in[cand_base + (cy1 * pc.W_out + x1i) * 3 + ch];
            v_proj = ky[0]*(kx[0]*ca + kx[1]*cb) + ky[1]*(kx[0]*cc + kx[1]*cd);
        }
    }

    float p_pos = max(0.0, proj);
    float fvar = max(1e-12, rv_n + p_pos * (sh_n + pc.quad * p_pos));
    float raw_res = v - proj;
    float w_rob = 1.0;
    if (pc.frame_n > 0) {
        float cr2 = (pc.out_scale == 1) ? 9.0 : 64.0;
        float st = 0.35 * max(0.0, p_max - p_min);
        float zr = (raw_res * raw_res) / (cr2 * fvar + st * st);
        w_rob = 1.0 / (1.0 + zr * zr);
    }
    float iw = (gate * w_rob) / fvar;
    float z2 = iw * raw_res * raw_res;

    uint q_tile = uint(clamp(z2 * 256.0, 0.0, 4.0e8));
    uint q_sub  = uint(clamp(z2 * 16.0, 0.0, 65535.0));

    int tr0_chk = max(pc.tr_b0, int(floor((yo - 2.5) / float(pc.tile))) - 1);
    int tr1_chk = min(pc.tr_b0 + pc.nr_band - 1, int(floor((yo + 3.5) / float(pc.tile))) + 1);
    int tc0_chk = max(0, int(floor((xo - 2.5) / float(pc.tile))) - 1);
    int tc1_chk = min(pc.nc - 1, int(floor((xo + 3.5) / float(pc.tile))) + 1);
    for (int tr = tr0_chk; tr <= tr1_chk; ++tr) {
        int r0 = tr * pc.tile;
        int th = min(pc.tile, pc.H_out - r0);
        if (yo < float(r0) - 3.0 || yo > float(r0 + th) + 2.0) continue;
        int sy_c = clamp(((int(yo) - r0) * 8) / max(1, th), 0, 7);
        for (int tc = tc0_chk; tc <= tc1_chk; ++tc) {
            int c0 = tc * pc.tile;
            int tw = min(pc.tile, pc.W_out - c0);
            if (xo < float(c0) - 3.0 || xo > float(c0 + tw) + 2.0) continue;
            int sx_c = clamp(((int(xo) - c0) * 8) / max(1, tw), 0, 7);
            int sb = (sy_c << 3) | sx_c;
            int tb = ((tr - pc.tr_b0) * pc.nc + tc) * 144;
            m5a_atomic_add_u64(tb + 0, q_tile);
            atomicAdd(tile_stats[tb + 2], 1u);
            atomicAdd(tile_stats[tb + 6 + sb], q_sub);
            atomicAdd(tile_stats[tb + 70 + sb], 1u);
        }
    }

    int oy_i = int(floor(yo));
    int ox_i = int(floor(xo));
    int own_tr = (oy_i <= 0) ? 0 : min(pc.nr - 1, oy_i / pc.tile);
    int own_tc = (ox_i <= 0) ? 0 : min(pc.nc - 1, ox_i / pc.tile);
    if (own_tr >= pc.tr_b0 && own_tr < pc.tr_b0 + pc.nr_band) {
        int local_t = (own_tr - pc.tr_b0) * pc.nc + own_tc;
        if (pc.is_it0 != 0) {
            int tb_o = local_t * 144;
            m5a_atomic_add_u64(tb_o + 3, q_tile);
            atomicAdd(tile_stats[tb_o + 5], 1u);
        }
        if (pc.eval_gls_mode != 0 && pc.zero_gm_only == 0) {
            int r0_o = own_tr * pc.tile, th_o = min(pc.tile, pc.H_out - r0_o);
            int c0_o = own_tc * pc.tile, tw_o = min(pc.tile, pc.W_out - c0_o);
            int sy_o = clamp(((int(yo) - r0_o) * 8) / max(1, th_o), 0, 7);
            int sx_o = clamp(((int(xo) - c0_o) * 8) / max(1, tw_o), 0, 7);
            int sb_o = (sy_o << 3) | sx_o;
            float iw_gls = gate / max(fvar, max(raw_res * raw_res, v_proj * v_proj) * (1.0 / 64.0));
            float siw = sqrt(max(0.0, iw_gls));
            float tv = clamp(siw * v_proj, -128.0, 128.0);
            float tr_w = clamp(siw * raw_res, -128.0, 128.0);
            uint dq_vv = uint(round(tv * tv * 65536.0));
            int dq_vr = int(round(tv * tr_w * 65536.0));
            int dq_uv = int(round(tv * 65536.0));
            int dq_ur = int(round(tr_w * 65536.0));
            int sub_off = pc.nr_band * pc.nc * 144 + (local_t * 64 + sb_o) * 9;
            m5a_atomic_add_u64(sub_off + 0, dq_vv);
            m5a_atomic_add_i64(sub_off + 2, dq_vr);
            m5a_atomic_add_i64(sub_off + 4, dq_uv);
            m5a_atomic_add_i64(sub_off + 6, dq_ur);
            atomicAdd(tile_stats[sub_off + 8], 1u);
        }
    }

    if (pc.zero_gm_only != 0) return;

    float res = raw_res;
    if (half_tau2 > 0.0) res *= (res * res) / (res * res + half_tau2);
    float w_tilde = clamp(iw * pc.v_scale, 0.0, 64.0);

    if (pc.out_scale == 2) {
        for (int dr = 0; dr < 6; ++dr) {
            if (ky[dr] <= 0.0) continue;
            int fr = clamp(fr0 + dr, 0, pc.H_out - 1);
            if (fr < pc.band_y0 || fr >= pc.band_y0 + pc.band_h) continue;
            int ro = (fr - pc.band_y0) * pc.W_out;
            for (int dc = 0; dc < 6; ++dc) {
                if (kx[dc] <= 0.0) continue;
                int fc = clamp(fc0 + dc, 0, pc.W_out - 1);
                float wk = ky[dr] * kx[dc];
                int dg = int(round(wk * clamp(w_tilde * res, -16.0, 16.0) * (262144.0 * pc.q_scale)));
                int dm = int(round(wk * w_tilde * (16384.0 * pc.q_scale)));
                int pi = (ro + fc) * 6;
                if (dg != 0) atomicAdd(gm_i32[pi + ch], dg);
                if (dm != 0) atomicAdd(gm_i32[pi + 3 + ch], dm);
            }
        }
    } else {
        int frs[2] = int[2](fr0, min(pc.H_out - 1, fr0 + 1));
        int fcs[2] = int[2](fc0, min(pc.W_out - 1, fc0 + 1));
        for (int dr = 0; dr < 2; ++dr) {
            int fr = frs[dr];
            if (fr < pc.band_y0 || fr >= pc.band_y0 + pc.band_h || ky[dr] <= 0.0) continue;
            int ro = (fr - pc.band_y0) * pc.W_out;
            for (int dc = 0; dc < 2; ++dc) {
                int fc = fcs[dc];
                float wk = ky[dr] * kx[dc];
                if (wk <= 0.0) continue;
                int dg = int(round(wk * clamp(w_tilde * res, -16.0, 16.0) * (262144.0 * pc.q_scale)));
                int dm = int(round(wk * w_tilde * (16384.0 * pc.q_scale)));
                int pi = (ro + fc) * 6;
                if (dg != 0) atomicAdd(gm_i32[pi + ch], dg);
                if (dm != 0) atomicAdd(gm_i32[pi + 3 + ch], dm);
            }
        }
    }
}
"""

SHADERS["k_m5a_update"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float rgb_band_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { int gm_i32[]; };
layout(set = 0, binding = 2) buffer B2 { uint tile_stats[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float rgb_band_out[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float wg_stats[]; };

layout(push_constant) uniform PC {
    int H_out, W_out, out_scale, tile;
    int nc, nr_band, tr_b0, band_y0;
    int band_h, rgb_in_y0, wg_x;
    float q_scale;
    float tau_morozov, v_scale, rv_base, sh_base;
    float quad, k_pi_g, k_pi_c_coarse, k_pi_c;
    float sat0, wb_r, wb_b;
    int mode;
    float k_gls, t_shared, n_eff_mod;
} pc;

shared float s_crg[18][18], s_cbg[18][18];
shared float s_crn[18][18], s_crm[18][18], s_cbn[18][18], s_cbm[18][18];
shared float s_gv[20][20], s_g1[20][20], s_m1[20][20];
shared float s_rms[256], s_chg[256];
shared uint s_cnt[64];

float noise_var(float v) {
    float s = max(0.0, v);
    return max(1e-10, pc.rv_base + s * (pc.sh_base + pc.quad * s));
}

float m5a_decode_u64_q16(uint lo, uint hi) {
    if (hi == 0u) return float(lo >> 16) + float(lo & 0xFFFFu) * (1.0 / 65536.0);
    return float(hi) * 65536.0 + float(lo >> 16) + float(lo & 0xFFFFu) * (1.0 / 65536.0);
}

float m5a_decode_i64_q16(uint lo, uint hi) {
    int shi = int(hi);
    if (shi == 0) return float(lo >> 16) + float(lo & 0xFFFFu) * (1.0 / 65536.0);
    if (shi == -1 && (lo & 0x80000000u) != 0u) {
        uint mag = (~lo) + 1u;
        return -(float(mag >> 16) + float(mag & 0xFFFFu) * (1.0 / 65536.0));
    }
    return float(shi) * 65536.0 + float(lo >> 16) + float(lo & 0xFFFFu) * (1.0 / 65536.0);
}

void m5a_encode_u64_q16(float val, out uint out_lo, out uint out_hi) {
    float c = clamp(val, 0.0, 4.0e13);
    uint hi = uint(floor(c * (1.0 / 65536.0)));
    float rem = max(0.0, c - float(hi) * 65536.0);
    uint rem_i = min(65535u, uint(floor(rem)));
    uint rem_f = uint(round(max(0.0, rem - float(rem_i)) * 65536.0));
    if (rem_f >= 65536u) {
        rem_f -= 65536u;
        rem_i += 1u;
        if (rem_i >= 65536u) { rem_i = 0u; hi += 1u; }
    }
    out_lo = (rem_i << 16) | (rem_f & 0xFFFFu);
    out_hi = hi;
}

void m5a_encode_i64_q16(float val, out uint out_lo, out uint out_hi) {
    if (val >= 0.0) {
        m5a_encode_u64_q16(val, out_lo, out_hi);
        return;
    }
    uint mlo = 0u, mhi = 0u;
    m5a_encode_u64_q16(-val, mlo, mhi);
    if (mlo == 0u && mhi == 0u) { out_lo = 0u; out_hi = 0u; return; }
    out_lo = (~mlo) + 1u;
    out_hi = (~mhi) + ((out_lo == 0u) ? 1u : 0u);
}

float m5a_eval_gls_alpha(float b, float a, float k_gate) {
    if (!(a > 1e-12)) return 0.0;
    float se_b = sqrt(max(0.0, a));
    float num = b - k_gate * se_b;
    return (num > 0.0) ? clamp(num / a, 0.0, 1.0) : 0.0;
}

float eval_tile_chi2(int tr_i, int tc_i) {
    int tb = (tr_i * pc.nc + tc_i) * 144;
    uint t_cnt = tile_stats[tb + 2];
    float t_chi2 = 0.0;
    if (t_cnt > 0u) {
        float tot = float(tile_stats[tb + 1]) * 4294967296.0 + float(tile_stats[tb + 0]);
        t_chi2 = (tot / 256.0) / float(t_cnt);
    }
    float max_sub = 0.0;
    for (int sb = 0; sb < 64; ++sb) {
        uint sc = tile_stats[tb + 70 + sb];
        if (sc >= 32u) {
            max_sub = max(max_sub, (float(tile_stats[tb + 6 + sb]) / 16.0) / float(sc));
        }
    }
    return max(t_chi2, 0.80 * max_sub);
}

float eval_tile_alpha(int tr_i, int tc_i) {
    int tb = (tr_i * pc.nc + tc_i) * 144;
    float b_q = m5a_decode_i64_q16(tile_stats[tb + 136], tile_stats[tb + 137]);
    float a_q = m5a_decode_u64_q16(tile_stats[tb + 138], tile_stats[tb + 139]);
    return m5a_eval_gls_alpha(b_q, a_q, pc.k_gls);
}

void main() {
    int tid = int(gl_LocalInvocationIndex);
    int wgx = int(gl_WorkGroupID.x);
    int wgy = int(gl_WorkGroupID.y);
    if (pc.mode == 2) {
        int tile_idx = wgx;
        if (tile_idx >= pc.nr_band * pc.nc) return;
        float a_sb = 0.0, b_sb = 0.0;
        uint cnt = 0u;
        if (tid < 64) {
            int sub_off = pc.nr_band * pc.nc * 144 + (tile_idx * 64 + tid) * 9;
            cnt = tile_stats[sub_off + 8];
            if (cnt > 0u) {
                float s_vv = m5a_decode_u64_q16(tile_stats[sub_off + 0], tile_stats[sub_off + 1]);
                float s_vr = m5a_decode_i64_q16(tile_stats[sub_off + 2], tile_stats[sub_off + 3]);
                float s_uv = m5a_decode_i64_q16(tile_stats[sub_off + 4], tile_stats[sub_off + 5]);
                float s_ur = m5a_decode_i64_q16(tile_stats[sub_off + 6], tile_stats[sub_off + 7]);
                float t_pos = max(0.0, pc.t_shared);
                float coeff = t_pos / (1.0 + t_pos * float(cnt));
                a_sb = max(0.0, s_vv - coeff * s_uv * s_uv);
                b_sb = s_vr - coeff * s_uv * s_ur;
            }
            s_rms[tid] = a_sb;
            s_chg[tid] = b_sb;
            s_cnt[tid] = cnt;
        }
        barrier();
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_rms[tid] += s_rms[tid + stride];
                s_chg[tid] += s_chg[tid + stride];
                s_cnt[tid] += s_cnt[tid + stride];
            }
            barrier();
        }
        if (tid == 0) {
            int tb = tile_idx * 144;
            float a_tot = max(0.0, s_rms[0]);
            float b_tot = s_chg[0];
            uint b_lo = 0u, b_hi = 0u, a_lo = 0u, a_hi = 0u;
            m5a_encode_i64_q16(b_tot, b_lo, b_hi);
            m5a_encode_u64_q16(a_tot, a_lo, a_hi);
            tile_stats[tb + 136] = b_lo;
            tile_stats[tb + 137] = b_hi;
            tile_stats[tb + 138] = a_lo;
            tile_stats[tb + 139] = a_hi;
            tile_stats[tb + 140] = s_cnt[0];
            float b_dec = m5a_decode_i64_q16(b_lo, b_hi);
            float a_dec = m5a_decode_u64_q16(a_lo, a_hi);
            float alpha_g = m5a_eval_gls_alpha(b_dec, a_dec, pc.k_gls);
            tile_stats[tb + 141] = uint(round(alpha_g * 65536.0));
            tile_stats[tb + 142] = 0u;
            tile_stats[tb + 143] = 0u;
        }
        return;
    }

    int gx = wgx * 16 + int(gl_LocalInvocationID.x);
    int gy = wgy * 16 + int(gl_LocalInvocationID.y);

    int wx_base = wgx * 16;
    int wy_base = wgy * 16;
    float inv_g = 1.0 / (262144.0 * pc.v_scale * pc.q_scale);
    float inv_m = 1.0 / (16384.0 * pc.v_scale * pc.q_scale);
    float wbr = max(0.25, pc.wb_r), wbb = max(0.25, pc.wb_b);
    float inv_wbr = 1.0 / wbr, inv_wbb = 1.0 / wbb;
    float inv_wbr2 = inv_wbr * inv_wbr, inv_wbb2 = inv_wbb * inv_wbb;

    for (int idx = tid; idx < 400; idx += 256) {
        int sy = idx / 20;
        int sx = idx % 20;
        int ny = clamp(wy_base + sy - 2, 0, pc.band_h - 1);
        int nx = clamp(wx_base + sx - 2, 0, pc.W_out - 1);
        int in_off = ((ny + pc.band_y0 - pc.rgb_in_y0) * pc.W_out + nx) * 3;
        s_gv[sy][sx] = rgb_band_in[in_off + 1];
        int p6 = (ny * pc.W_out + nx) * 6;
        s_g1[sy][sx] = float(gm_i32[p6 + 1]) * inv_g;
        s_m1[sy][sx] = float(gm_i32[p6 + 4]) * inv_m;
    }
    for (int idx = tid; idx < 324; idx += 256) {
        int sy = idx / 18;
        int sx = idx % 18;
        int ny = clamp(wy_base + sy - 1, 0, pc.band_h - 1);
        int nx = clamp(wx_base + sx - 1, 0, pc.W_out - 1);
        int in_off = ((ny + pc.band_y0 - pc.rgb_in_y0) * pc.W_out + nx) * 3;
        float r_v = rgb_band_in[in_off + 0];
        float b_v = rgb_band_in[in_off + 2];
        s_crg[sy][sx] = wbr * r_v;
        s_cbg[sy][sx] = wbb * b_v;
        int p6 = (ny * pc.W_out + nx) * 6;
        s_crn[sy][sx] = float(gm_i32[p6 + 0]) * inv_g * inv_wbr;
        s_crm[sy][sx] = float(gm_i32[p6 + 3]) * inv_m * inv_wbr2;
        s_cbn[sy][sx] = float(gm_i32[p6 + 2]) * inv_g * inv_wbb;
        s_cbm[sy][sx] = float(gm_i32[p6 + 5]) * inv_m * inv_wbb2;
    }
    barrier();

    float pix_rms = 0.0, pix_chg = 0.0;
    if (gx < pc.W_out && gy < pc.band_h) {
        int tr_loc = gy / pc.tile;
        int tc = gx / pc.tile;
        int in_off = ((gy + pc.band_y0 - pc.rgb_in_y0) * pc.W_out + gx) * 3;
        int out_off = (gy * pc.W_out + gx) * 3;
        float cur_r = rgb_band_in[in_off + 0];
        float cur_g = rgb_band_in[in_off + 1];
        float cur_b = rgb_band_in[in_off + 2];

        int p6 = (gy * pc.W_out + gx) * 6;
        float g0 = float(gm_i32[p6 + 0]) * inv_g * inv_wbr;
        float g1 = float(gm_i32[p6 + 1]) * inv_g;
        float g2 = float(gm_i32[p6 + 2]) * inv_g * inv_wbb;
        float m0 = float(gm_i32[p6 + 3]) * inv_m * inv_wbr2;
        float m1 = float(gm_i32[p6 + 4]) * inv_m;
        float m2 = float(gm_i32[p6 + 5]) * inv_m * inv_wbb2;

        float tile_gain = 1.0;
        if (pc.mode == 0) {
            int nr_loc = max(1, (pc.band_h + pc.tile - 1) / pc.tile);
            float tfy = (float(gy) + 0.5) / float(pc.tile) - 0.5;
            float tfx = (float(gx) + 0.5) / float(pc.tile) - 0.5;
            int tr0 = clamp(int(floor(tfy)), 0, nr_loc - 1), tr1 = clamp(tr0 + 1, 0, nr_loc - 1);
            int tc0 = clamp(int(floor(tfx)), 0, pc.nc - 1), tc1 = clamp(tc0 + 1, 0, pc.nc - 1);
            float wy_t = clamp(tfy - float(tr0), 0.0, 1.0), wx_t = clamp(tfx - float(tc0), 0.0, 1.0);
            float c_ref = eval_tile_chi2(clamp(tr_loc, 0, nr_loc - 1), clamp(tc, 0, pc.nc - 1));
            int trs[4] = int[4](tr0, tr0, tr1, tr1);
            int tcs[4] = int[4](tc0, tc1, tc0, tc1);
            float wbs[4] = float[4]((1.0 - wy_t) * (1.0 - wx_t), (1.0 - wy_t) * wx_t,
                                    wy_t * (1.0 - wx_t), wy_t * wx_t);
            float num_a = 0.0, den_a = 0.0;
            for (int q = 0; q < 4; ++q) {
                if (wbs[q] <= 0.0) continue;
                float c_q = eval_tile_chi2(trs[q], tcs[q]);
                float dc_q = c_q - c_ref;
                float w_compat = 1.0 / (1.0 + (dc_q * dc_q) / max(1.0, c_ref * c_ref));
                float a_q = (c_q > 0.5 * pc.tau_morozov) ? eval_tile_alpha(trs[q], tcs[q]) : 0.0;
                num_a += wbs[q] * w_compat * a_q;
                den_a += wbs[q] * w_compat;
            }
            float alpha_interp = (den_a > 1e-12) ? (num_a / den_a) : 0.0;
            tile_gain = clamp(pc.n_eff_mod * alpha_interp, 0.0, 1.0);
        }

        if (tile_gain <= 0.0 || (m0 + m1 + m2) <= 0.0) {
            if (pc.mode == 1) {
                rgb_band_out[out_off + 0] = 0.0;
                rgb_band_out[out_off + 1] = 0.0;
                rgb_band_out[out_off + 2] = 0.0;
            } else {
                rgb_band_out[out_off + 0] = cur_r;
                rgb_band_out[out_off + 1] = cur_g;
                rgb_band_out[out_off + 2] = cur_b;
            }
        } else {
            int lly = int(gl_LocalInvocationID.y) + 1;
            int llx = int(gl_LocalInvocationID.x) + 1;
            float wy3[3] = float[3](1.0, 2.0, 1.0);

            float nv = noise_var(cur_g);
            float thr9 = 9.0 * nv;

            float mr_wb = 0.0, mg_3 = 0.0, mb_wb = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    mr_wb += s_crg[lly + dy][llx + dx];
                    mg_3 += s_gv[lly + dy + 1][llx + dx + 1];
                    mb_wb += s_cbg[lly + dy][llx + dx];
                }
            }
            mr_wb *= (1.0 / 9.0); mg_3 *= (1.0 / 9.0); mb_wb *= (1.0 / 9.0);
            float cov_rg = 0.0, cov_bg = 0.0, var_g3 = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    float dg_q = s_gv[lly + dy + 1][llx + dx + 1] - mg_3;
                    var_g3 += dg_q * dg_q;
                    cov_rg += (s_crg[lly + dy][llx + dx] - mr_wb) * dg_q;
                    cov_bg += (s_cbg[lly + dy][llx + dx] - mb_wb) * dg_q;
                }
            }
            var_g3 *= (1.0 / 9.0); cov_rg *= (1.0 / 9.0); cov_bg *= (1.0 / 9.0);
            float vg_sig = max(0.0, var_g3 - 0.5 * nv);
            float vg_gate = max(6.0 * nv, 1.5e-4);
            float beta_r = 1.0, beta_b = 1.0;
            if (vg_sig > vg_gate) {
                float t_g = clamp((vg_sig - vg_gate) / vg_gate, 0.0, 1.0);
                float g_s = t_g * t_g * (3.0 - 2.0 * t_g);
                if (cov_rg < 0.45 * vg_sig) {
                    float raw_r = clamp(max(0.0, cov_rg) / vg_sig, 0.0, 1.0);
                    float t_c = clamp((0.45 * vg_sig - cov_rg) / (0.30 * vg_sig), 0.0, 1.0);
                    beta_r = 1.0 - (g_s * t_c * t_c * (3.0 - 2.0 * t_c)) * (1.0 - raw_r);
                }
                if (cov_bg < 0.45 * vg_sig) {
                    float raw_b = clamp(max(0.0, cov_bg) / vg_sig, 0.0, 1.0);
                    float t_c = clamp((0.45 * vg_sig - cov_bg) / (0.30 * vg_sig), 0.0, 1.0);
                    beta_b = 1.0 - (g_s * t_c * t_c * (3.0 - 2.0 * t_c)) * (1.0 - raw_b);
                }
            }

            float c_rg = wbr * cur_r - beta_r * cur_g, c_bg = wbb * cur_b - beta_b * cur_g;
            float srn = 0.0, srm = 0.0, sbn = 0.0, sbm = 0.0;
            for (int dy = 0; dy < 3; ++dy) {
                int yy = lly + dy - 1;
                for (int dx = 0; dx < 3; ++dx) {
                    int xx = llx + dx - 1;
                    float kw = wy3[dy] * wy3[dx];
                    float n_g = s_gv[yy + 1][xx + 1];
                    float ng0 = s_crn[yy][xx], ng1 = s_g1[yy + 1][xx + 1], ng2 = s_cbn[yy][xx];
                    float nm0 = s_crm[yy][xx], nm1 = s_m1[yy + 1][xx + 1], nm2 = s_cbm[yy][xx];
                    if (nm0 + nm1 + nm2 > 0.0) {
                        float pi_gn = pc.k_pi_g / noise_var(n_g);
                        float dg0_n = (beta_r * ng0 + ng1 + beta_b * ng2) /
                                      (beta_r * beta_r * nm0 + nm1 + beta_b * beta_b * nm2 + pi_gn);
                        float dcr = (s_crg[yy][xx] - beta_r * n_g) - c_rg;
                        float dcb = (s_cbg[yy][xx] - beta_b * n_g) - c_bg;
                        float wcr = kw * ((dcr * dcr < thr9) ? 1.0 : (thr9 / (dcr * dcr + 1e-12)));
                        float wcb = kw * ((dcb * dcb < thr9) ? 1.0 : (thr9 / (dcb * dcb + 1e-12)));
                        srn += wcr * (ng0 - beta_r * nm0 * dg0_n); srm += wcr * nm0;
                        sbn += wcb * (ng2 - beta_b * nm2 * dg0_n); sbm += wcb * nm2;
                    }
                }
            }
            float g1_eff = g1, m1_eff = m1, dg_parity = 0.0, coh_m5 = 0.0, peak_g = cur_g, edge_g2 = 0.0;
            if (pc.out_scale > 1) {
                int lly5 = int(gl_LocalInvocationID.y) + 2;
                int llx5 = int(gl_LocalInvocationID.x) + 2;
                int ym1 = lly5 - 1, yp1 = lly5 + 1;
                int xm1 = llx5 - 1, xp1 = llx5 + 1;
                int ys5[5] = int[5](lly5 - 2, ym1, lly5, yp1, lly5 + 2);
                int xs5[5] = int[5](llx5 - 2, xm1, llx5, xp1, llx5 + 2);
                float wy5[5] = float[5](1.0, 2.0, 2.0, 2.0, 1.0);
                float row_bar[5] = float[5](0.0, 0.0, 0.0, 0.0, 0.0);
                float col_bar[5] = float[5](0.0, 0.0, 0.0, 0.0, 0.0);
                for (int dy5 = 0; dy5 < 5; ++dy5) {
                    int yy5 = ys5[dy5];
                    for (int dx5 = 0; dx5 < 5; ++dx5) {
                        float v5 = s_gv[yy5][xs5[dx5]];
                        peak_g = max(peak_g, v5);
                        row_bar[dy5] += wy5[dx5] * v5;
                        col_bar[dx5] += wy5[dy5] * v5;
                    }
                    row_bar[dy5] *= 0.125;
                }
                for (int dx5 = 0; dx5 < 5; ++dx5) col_bar[dx5] *= 0.125;
                float gx1 = 0.5 * (col_bar[3] - col_bar[1]);
                float gy1 = 0.5 * (row_bar[3] - row_bar[1]);
                float gxx = col_bar[1] - 2.0 * col_bar[2] + col_bar[3];
                float gyy = row_bar[1] - 2.0 * row_bar[2] + row_bar[3];
                float gxy = 0.25 * (s_gv[yp1][xp1] - s_gv[yp1][xm1] - s_gv[ym1][xp1] + s_gv[ym1][xm1]);
                float Txx = gx1 * gx1 + 0.5 * (gxx * gxx + gxy * gxy);
                float Tyy = gy1 * gy1 + 0.5 * (gxy * gxy + gyy * gyy);
                float Txy = gx1 * gy1 + 0.5 * (gxx + gyy) * gxy;
                float tr_T = Txx + Tyy, df_T = Txx - Tyy;
                float disc_T = sqrt(max(0.0, df_T * df_T + 4.0 * Txy * Txy));
                float lam1 = 0.5 * (tr_T + disc_T);
                edge_g2 = gx1 * gx1 + gy1 * gy1;
                float rc0 = 0.5 * (row_bar[0] + row_bar[2]), rc1 = 0.5 * (row_bar[1] + row_bar[3]), rc2 = 0.5 * (row_bar[2] + row_bar[4]);
                float cc0 = 0.5 * (col_bar[0] + col_bar[2]), cc1 = 0.5 * (col_bar[1] + col_bar[3]), cc2 = 0.5 * (col_bar[2] + col_bar[4]);
                float gx_c = 0.5 * (cc2 - cc0), gy_c = 0.5 * (rc2 - rc0);
                float gxx_c = cc0 - 2.0 * cc1 + cc2, gyy_c = rc0 - 2.0 * rc1 + rc2;
                float Txx_c = gx_c * gx_c + 0.5 * gxx_c * gxx_c;
                float Tyy_c = gy_c * gy_c + 0.5 * gyy_c * gyy_c;
                float Txy_c = gx_c * gy_c;
                float disc_c = sqrt(max(0.0, (Txx_c - Tyy_c) * (Txx_c - Tyy_c) + 4.0 * Txy_c * Txy_c));
                float lam2 = max(0.0, 0.5 * ((Txx_c + Tyy_c) - disc_c));
                float nx_m = 1.0, ny_m = 0.0;
                if (disc_T > 1e-12) {
                    float vx = (df_T >= 0.0) ? (0.5 * (df_T + disc_T)) : Txy;
                    float vy = (df_T >= 0.0) ? Txy : (0.5 * (-df_T + disc_T));
                    float vn = sqrt(max(1e-18, vx * vx + vy * vy));
                    nx_m = vx / vn; ny_m = vy / vn;
                }
                coh_m5 = clamp((lam1 - lam2) / (lam1 + lam2 + 0.025 * nv + 1e-12), 0.0, 1.0);
                float aniso_pen = 14.0 * max(0.0, lam1 - lam2);
                float iso_pen = 10.0 * lam2;
                float thr_lg = 0.25 * nv + 0.40 * lam1 + 1e-12;
                float dg_w = 1.0 - 0.94 * coh_m5;
                float sg1 = 0.0, sm1 = 0.0, sg_bar = 0.0, swlg = 0.0;
                for (int dy5 = 0; dy5 < 5; ++dy5) {
                    float oy = float(dy5 - 2);
                    int yy5 = ys5[dy5];
                    for (int dx5 = 0; dx5 < 5; ++dx5) {
                        float ox = float(dx5 - 2);
                        float kw5 = wy5[dy5] * wy5[dx5];
                        int xx5 = xs5[dx5];
                        float n_gv = s_gv[yy5][xx5];
                        float dg_l = n_gv - cur_g;
                        float un_m = ox * nx_m + oy * ny_m;
                        float d2_s = un_m * un_m * aniso_pen + (ox * ox + oy * oy) * iso_pen + dg_w * dg_l * dg_l;
                        float wlg = kw5 * ((d2_s < thr_lg) ? 1.0 : (thr_lg / (d2_s + 1e-12)));
                        sg1 += wlg * s_g1[yy5][xx5];
                        sm1 += wlg * s_m1[yy5][xx5];
                        sg_bar += wlg * n_gv;
                        swlg += wlg;
                    }
                }
                float inv_swlg = 1.0 / max(1e-6, swlg);
                g1_eff = sg1 * inv_swlg;
                m1_eff = sm1 * inv_swlg;
                dg_parity = 0.98 * coh_m5 * ((sg_bar * inv_swlg) - cur_g);
            } else {
                int lly5 = int(gl_LocalInvocationID.y) + 2;
                int llx5 = int(gl_LocalInvocationID.x) + 2;
                for (int dy3 = -1; dy3 <= 1; ++dy3) {
                    for (int dx3 = -1; dx3 <= 1; ++dx3) {
                        peak_g = max(peak_g, s_gv[lly5 + dy3][llx5 + dx3]);
                    }
                }
                float gx1 = 0.5 * (s_gv[lly5][llx5 + 1] - s_gv[lly5][llx5 - 1]);
                float gy1 = 0.5 * (s_gv[lly5 + 1][llx5] - s_gv[lly5 - 1][llx5]);
                edge_g2 = gx1 * gx1 + gy1 * gy1;
            }
            float edge_k = (pc.out_scale > 1) ? 0.35 : 0.12;
            float edge_reg_r = 1.0 + beta_r * beta_r * edge_k * (edge_g2 / nv);
            float edge_reg_b = 1.0 + beta_b * beta_b * edge_k * (edge_g2 / nv);
            float dCr_bar = srn / (srm + (pc.k_pi_c_coarse * edge_reg_r) / nv);
            float dCb_bar = sbn / (sbm + (pc.k_pi_c_coarse * edge_reg_b) / nv);
            float pi_g = pc.k_pi_g / nv;
            float pi_cr = (pc.k_pi_c * edge_reg_r) / nv;
            float pi_cb = (pc.k_pi_c * edge_reg_b) / nv;
            float ar = pi_cr / (m0 + pi_cr);
            float ab = pi_cb / (m2 + pi_cb);
            float gr_t = g0 - m0 * dCr_bar;
            float gb_t = g2 - m2 * dCb_bar;
            float dG = (g1_eff + ar * beta_r * gr_t + ab * beta_b * gb_t) /
                       (m1_eff + pi_g + ar * beta_r * beta_r * m0 + ab * beta_b * beta_b * m2);
            float dCr = dCr_bar + (gr_t - m0 * beta_r * dG) / (m0 + pi_cr);
            float dCb = dCb_bar + (gb_t - m2 * beta_b * dG) / (m2 + pi_cb);
            if (pc.sat0 < 1.0e5 && peak_g > 0.94 * pc.sat0) {
                float th = clamp((peak_g - 0.94 * pc.sat0) / max(1e-5, 0.055 * pc.sat0), 0.0, 1.0);
                float freeze = 1.0 - th * th * (3.0 - 2.0 * th);
                float f2 = freeze * freeze;
                dCr *= f2;
                dCb *= f2;
                dg_parity *= f2;
            }
            float dg_tot = tile_gain * dG + min(1.0, 2.5 * tile_gain) * dg_parity;
            float dr = (beta_r * dg_tot + tile_gain * dCr) * inv_wbr;
            float dg = dg_tot;
            float db = (beta_b * dg_tot + tile_gain * dCb) * inv_wbb;
            if (pc.mode == 1) {
                rgb_band_out[out_off + 0] = dr;
                rgb_band_out[out_off + 1] = dg;
                rgb_band_out[out_off + 2] = db;
            } else {
                rgb_band_out[out_off + 0] = cur_r + dr;
                rgb_band_out[out_off + 1] = cur_g + dg;
                rgb_band_out[out_off + 2] = cur_b + db;
                pix_rms = dr * dr + dg * dg + db * db;
                if (dr != 0.0) pix_chg += 1.0;
                if (dg != 0.0) pix_chg += 1.0;
                if (db != 0.0) pix_chg += 1.0;
            }
        }
    }
    if (pc.mode == 1) return;
    s_rms[tid] = pix_rms;
    s_chg[tid] = pix_chg;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_rms[tid] += s_rms[tid + stride];
            s_chg[tid] += s_chg[tid + stride];
        }
        barrier();
    }
    if (tid == 0) {
        int wgi = (wgy * pc.wg_x + wgx) * 2;
        wg_stats[wgi + 0] = s_rms[0];
        wg_stats[wgi + 1] = s_chg[0];
    }
}
"""

SHADERS["k_m5a_jacobian"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float rgb_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float fcomp[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { float rgb_out[]; };
layout(set = 0, binding = 3) writeonly buffer B3 { float wg_stats[]; };

layout(push_constant) uniform PC {
    int H_out, W_out, band_y0, band_h;
    int rgb_in_y0, rgb_in_h, has_fcomp, wg_x;
    float strength, rv_base, sh_base, quad;
} pc;

shared float sr[18][18], sg[18][18], sb[18][18];
shared float s_rms[256], s_chg[256];

void main() {
    int tid = int(gl_LocalInvocationIndex);
    int wgx = int(gl_WorkGroupID.x), wgy = int(gl_WorkGroupID.y);
    int gx = wgx * 16 + int(gl_LocalInvocationID.x);
    int gy = wgy * 16 + int(gl_LocalInvocationID.y);
    int wx_base = wgx * 16, wy_base = wgy * 16;

    for (int idx = tid; idx < 324; idx += 256) {
        int sy = idx / 18, sx = idx % 18;
        int ny_g = clamp(pc.band_y0 + wy_base + sy - 1, 0, pc.H_out - 1);
        int nx_g = clamp(wx_base + sx - 1, 0, pc.W_out - 1);
        int in_off = ((ny_g - pc.rgb_in_y0) * pc.W_out + nx_g) * 3;
        sr[sy][sx] = rgb_in[in_off + 0];
        sg[sy][sx] = rgb_in[in_off + 1];
        sb[sy][sx] = rgb_in[in_off + 2];
    }
    barrier();

    float pix_rms = 0.0, pix_chg = 0.0;
    if (gx < pc.W_out && gy < pc.band_h) {
        int sy = int(gl_LocalInvocationID.y) + 1;
        int sx = int(gl_LocalInvocationID.x) + 1;
        float p0r = sr[sy][sx], p0g = sg[sy][sx], p0b = sb[sy][sx];
        float out_r = p0r, out_b = p0b;
        float fc = (pc.has_fcomp != 0) ? clamp(fcomp[gy * pc.W_out + gx], 0.0, 1.0) : 0.5;
        if (fc > 0.02) {
            float mr = 0.0, mg = 0.0, mb = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    mr += sr[sy + dy][sx + dx];
                    mg += sg[sy + dy][sx + dx];
                    mb += sb[sy + dy][sx + dx];
                }
            }
            mr *= (1.0 / 9.0); mg *= (1.0 / 9.0); mb *= (1.0 / 9.0);

            float vg = 0.0, vr_s = 0.0, vb_s = 0.0, crg = 0.0, cbg = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    float dr = sr[sy + dy][sx + dx] - mr;
                    float dg = sg[sy + dy][sx + dx] - mg;
                    float db = sb[sy + dy][sx + dx] - mb;
                    vg += dg * dg; vr_s += dr * dr; vb_s += db * db;
                    crg += dr * dg; cbg += db * dg;
                }
            }
            float gr_x = 0.5 * (sr[sy][sx + 1] - sr[sy][sx - 1]);
            float gg_x = 0.5 * (sg[sy][sx + 1] - sg[sy][sx - 1]);
            float gb_x = 0.5 * (sb[sy][sx + 1] - sb[sy][sx - 1]);
            float gr_y = 0.5 * (sr[sy + 1][sx] - sr[sy - 1][sx]);
            float gg_y = 0.5 * (sg[sy + 1][sx] - sg[sy - 1][sx]);
            float gb_y = 0.5 * (sb[sy + 1][sx] - sb[sy - 1][sx]);
            float gxx = gr_x * gr_x + gg_x * gg_x + gb_x * gb_x;
            float gxy = gr_x * gr_y + gg_x * gg_y + gb_x * gb_y;
            float gyy = gr_y * gr_y + gg_y * gg_y + gb_y * gb_y;
            float df = gxx - gyy;
            float disc = sqrt(max(0.0, df * df + 4.0 * gxy * gxy));
            float sig2_sq = max(0.0, 0.5 * ((gxx + gyy) - disc));
            float mg_pos = max(0.0, mg);
            float nv = max(1e-18, pc.rv_base + mg_pos * (pc.sh_base + pc.quad * mg_pos));
            if (sig2_sq > 1e-18 || vg > 1e-18) {
                float slp_r = crg / (vg + 0.5 * nv + 1e-18);
                float slp_b = cbg / (vg + 0.5 * nv + 1e-18);
                float vr_perp = max(0.0, (vr_s - slp_r * crg) * (1.0 / 8.0));
                float vb_perp = max(0.0, (vb_s - slp_b * cbg) * (1.0 / 8.0));
                float iso_k = (vg <= 3.0 * nv) ? 1.5 : 3.0;
                float w_nr = (iso_k * nv) / (vr_perp + iso_k * nv + 1e-20);
                float w_nb = (iso_k * nv) / (vb_perp + iso_k * nv + 1e-20);
                float dg0 = p0g - mg;
                float res_r = p0r - (mr + slp_r * dg0);
                float res_b = p0b - (mb + slp_b * dg0);
                float ratio = sig2_sq / (sig2_sq + max(1e-18, 2.0 * nv));
                float t_fc = clamp((fc - 0.12) * (1.0 / 0.38), 0.0, 1.0);
                float fc_eff = fc * t_fc * t_fc * (3.0 - 2.0 * t_fc);
                float pull = fc_eff * pc.strength * ratio;
                float dr = -(pull * w_nr) * res_r;
                float db = -(pull * w_nb) * res_b;
                out_r = p0r + dr;
                out_b = p0b + db;
                pix_rms = dr * dr + db * db;
                if (dr != 0.0 || db != 0.0) pix_chg = 1.0;
            }
        }
        int out_off = (gy * pc.W_out + gx) * 3;
        rgb_out[out_off + 0] = out_r;
        rgb_out[out_off + 1] = p0g;
        rgb_out[out_off + 2] = out_b;
    }
    s_rms[tid] = pix_rms;
    s_chg[tid] = pix_chg;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_rms[tid] += s_rms[tid + stride];
            s_chg[tid] += s_chg[tid + stride];
        }
        barrier();
    }
    if (tid == 0) {
        int wgi = (wgy * pc.wg_x + wgx) * 2;
        wg_stats[wgi + 0] = s_rms[0];
        wg_stats[wgi + 1] = s_chg[0];
    }
}
"""

SHADERS["k_m5b_fft64"] = COMMON + r"""
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float rgb_in[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float params[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float focus_half[]; };
layout(set = 0, binding = 3) buffer B3 { float rgb_dec[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float tile_act[]; };

layout(push_constant) uniform PC {
    int H, W, band_y0, band_h;
    int in_y0, in_h, nr_band, nc;
    int out_scale, olpf_mode, is_astro, n_zones;
    int focus_h, focus_w, psf_iters, has_complex_otf;
    float str, psf_sigma_tile, rv, sh;
    float quad, max_boost, sig_tgt, m5a_gamma;
    float photo_shelf_k;
    int includes_pix_ap;
    int tr_b0, n_fb_zones;
    float wb_r, wb_b;
    int parity_yx;
    float m5a_alpha;
} pc;

shared float s_re[64][33];
shared float s_im[64][33];
shared float s_tmp[256];

int reflect_clamp_i(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

float pou_hann64(int idx) {
    float s = sin(3.14159265359 * (float(idx) + 0.5) * (1.0 / 64.0));
    return s * s;
}

float load_patch_ch(int tile_y0, int tile_x0, int r, int c, int ch) {
    int gy = reflect_clamp_i(tile_y0 + r, pc.H);
    int gx = reflect_clamp_i(tile_x0 + c, pc.W);
    int sy = clamp(gy - pc.in_y0, 0, pc.in_h - 1);
    return rgb_in[(sy * pc.W + gx) * 3 + ch];
}

void accum_pou_orig_ch(int tid, int tile_y0, int tile_x0, int ch) {
    for (int it = 0; it < 16; ++it) {
        int k = tid + it * 256;
        int r = k >> 6, c = k & 63;
        int gy = tile_y0 + r, gx = tile_x0 + c;
        if (gy >= pc.band_y0 && gy < pc.band_y0 + pc.band_h && gx >= 0 && gx < pc.W) {
            int sy = clamp(gy - pc.in_y0, 0, pc.in_h - 1);
            float wgt = pou_hann64(r) * pou_hann64(c);
            rgb_dec[((gy - pc.band_y0) * pc.W + gx) * 3 + ch] += wgt * rgb_in[(sy * pc.W + gx) * 3 + ch];
        }
    }
    barrier();
}

float fft64_fwd(int tid, int tile_y0, int tile_x0, int ch) {
    float sum_loc = 0.0;
    float v0[8], v1[8];
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        v0[it] = load_patch_ch(tile_y0, tile_x0, r, 2 * c, ch);
        v1[it] = load_patch_ch(tile_y0, tile_x0, r, 2 * c + 1, ch);
        sum_loc += v0[it] + v1[it];
    }
    s_tmp[tid] = sum_loc;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_tmp[tid] += s_tmp[tid + stride];
        barrier();
    }
    float mu = s_tmp[0] * (1.0 / 4096.0);
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        int cr = int(bitfieldReverse(uint(c)) >> 27);
        s_re[r][cr] = v0[it] - mu;
        s_im[r][cr] = v1[it] - mu;
    }
    barrier();

    for (int s = 1; s <= 5; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int r = bf_id >> 4;
            int lbf = bf_id & 15;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = params[widx], wi = -params[64 + widx];
            float r1 = s_re[r][i1], m1 = s_im[r][i1];
            float trv = wr * r1 - wi * m1;
            float tiv = wr * m1 + wi * r1;
            float r0 = s_re[r][i0], m0 = s_im[r][i0];
            s_re[r][i1] = r0 - trv; s_im[r][i1] = m0 - tiv;
            s_re[r][i0] = r0 + trv; s_im[r][i0] = m0 + tiv;
        }
        barrier();
    }

    {
        int r = tid >> 2;
        int sub = tid & 3;
        int ks[4];
        vec2 fa_arr[4], fb_arr[4];
        for (int p = 0; p < 4; ++p) {
            int k = 1 + sub * 4 + p;
            ks[p] = k;
            if (k <= 15) {
                int kc = 32 - k;
                float ar = s_re[r][k], ai = s_im[r][k];
                float pr = s_re[r][kc], pi = s_im[r][kc];
                vec2 E = 0.5 * vec2(ar + pr, ai - pi);
                vec2 O = 0.5 * vec2(ai + pi, pr - ar);
                float wr = params[k], wi = -params[64 + k];
                fa_arr[p] = E + vec2(wr * O.x - wi * O.y, wr * O.y + wi * O.x);
                vec2 E2 = vec2(E.x, -E.y), O2 = vec2(O.x, -O.y);
                float wr2 = params[kc], wi2 = -params[64 + kc];
                fb_arr[p] = E2 + vec2(wr2 * O2.x - wi2 * O2.y, wr2 * O2.y + wi2 * O2.x);
            }
        }
        float p0r = 0.0, p0i = 0.0, p16r = 0.0, p16i = 0.0;
        if (sub == 0) {
            p0r = s_re[r][0] + s_im[r][0];
            p0i = s_re[r][0] - s_im[r][0];
            p16r = s_re[r][16];
            p16i = -s_im[r][16];
        }
        barrier();
        for (int p = 0; p < 4; ++p) {
            int k = ks[p];
            if (k <= 15) {
                int kc = 32 - k;
                s_re[r][k] = fa_arr[p].x; s_im[r][k] = fa_arr[p].y;
                s_re[r][kc] = fb_arr[p].x; s_im[r][kc] = fb_arr[p].y;
            }
        }
        if (sub == 0) {
            s_re[r][0] = p0r; s_im[r][0] = p0i;
            s_re[r][16] = p16r; s_im[r][16] = p16i;
        }
        barrier();
    }

    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int col = k & 31;
        int jr = int(bitfieldReverse(uint(r)) >> 26);
        if (r < jr) {
            float trv = s_re[r][col], tiv = s_im[r][col];
            s_re[r][col] = s_re[jr][col]; s_im[r][col] = s_im[jr][col];
            s_re[jr][col] = trv; s_im[jr][col] = tiv;
        }
    }
    barrier();
    for (int s = 1; s <= 6; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int col = bf_id >> 5;
            int lbf = bf_id & 31;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = params[widx], wi = -params[64 + widx];
            float r1 = s_re[i1][col], m1 = s_im[i1][col];
            float trv = wr * r1 - wi * m1;
            float tiv = wr * m1 + wi * r1;
            float r0 = s_re[i0][col], m0 = s_im[i0][col];
            s_re[i1][col] = r0 - trv; s_im[i1][col] = m0 - tiv;
            s_re[i0][col] = r0 + trv; s_im[i0][col] = m0 + tiv;
        }
        barrier();
    }
    {
        float zax = 0.0, zay = 0.0, zbx = 0.0, zby = 0.0;
        if (tid < 64) {
            int kc = (64 - tid) & 63;
            zax = s_re[tid][0]; zay = s_im[tid][0];
            zbx = s_re[kc][0]; zby = s_im[kc][0];
        }
        barrier();
        if (tid < 64) {
            s_re[tid][0]  = 0.5 * (zax + zbx);
            s_im[tid][0]  = 0.5 * (zay - zby);
            s_re[tid][32] = 0.5 * (zay + zby);
            s_im[tid][32] = 0.5 * (zbx - zax);
        }
        barrier();
    }
    return mu;
}

void fft64_inv_store(int tid, float mu, int tile_y0, int tile_x0, int ch) {
    if (tid < 64) {
        int ky = tid;
        float c0r = s_re[ky][0], c0i = s_im[ky][0];
        float c32r = s_re[ky][32], c32i = s_im[ky][32];
        s_re[ky][0] = c0r - c32i;
        s_im[ky][0] = c0i + c32r;
    }
    barrier();
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int col = k & 31;
        int jr = int(bitfieldReverse(uint(r)) >> 26);
        if (r < jr) {
            float trv = s_re[r][col], tiv = s_im[r][col];
            s_re[r][col] = s_re[jr][col]; s_im[r][col] = s_im[jr][col];
            s_re[jr][col] = trv; s_im[jr][col] = tiv;
        }
    }
    barrier();
    for (int s = 1; s <= 6; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int col = bf_id >> 5;
            int lbf = bf_id & 31;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = params[widx], wi = params[64 + widx];
            float r1 = s_re[i1][col], m1 = s_im[i1][col];
            float trv = wr * r1 - wi * m1;
            float tiv = wr * m1 + wi * r1;
            float r0 = s_re[i0][col], m0 = s_im[i0][col];
            s_re[i1][col] = r0 - trv; s_im[i1][col] = m0 - tiv;
            s_re[i0][col] = r0 + trv; s_im[i0][col] = m0 + tiv;
        }
        barrier();
    }
    {
        int r = tid >> 2;
        int sub = tid & 3;
        int ks[4];
        vec2 pa_arr[4], pb_arr[4];
        for (int p = 0; p < 4; ++p) {
            int k = 1 + sub * 4 + p;
            ks[p] = k;
            if (k <= 15) {
                int kc = 32 - k;
                float far = s_re[r][k], fai = s_im[r][k];
                float fbr = s_re[r][kc], fbi = s_im[r][kc];
                vec2 E = 0.5 * vec2(far + fbr, fai - fbi);
                vec2 WO = 0.5 * vec2(far - fbr, fai + fbi);
                float wr = params[k], wi = params[64 + k];
                vec2 O = vec2(wr * WO.x - wi * WO.y, wr * WO.y + wi * WO.x);
                pa_arr[p] = vec2(E.x - O.y, E.y + O.x);
                pb_arr[p] = vec2(E.x + O.y, O.x - E.y);
            }
        }
        float q0r = 0.0, q0i = 0.0, q16r = 0.0, q16i = 0.0;
        if (sub == 0) {
            float F0 = s_re[r][0], F32 = s_im[r][0];
            q0r = 0.5 * (F0 + F32);
            q0i = 0.5 * (F0 - F32);
            q16r = s_re[r][16];
            q16i = -s_im[r][16];
        }
        barrier();
        for (int p = 0; p < 4; ++p) {
            int k = ks[p];
            if (k <= 15) {
                int kc = 32 - k;
                s_re[r][k] = pa_arr[p].x; s_im[r][k] = pa_arr[p].y;
                s_re[r][kc] = pb_arr[p].x; s_im[r][kc] = pb_arr[p].y;
            }
        }
        if (sub == 0) {
            s_re[r][0] = q0r; s_im[r][0] = q0i;
            s_re[r][16] = q16r; s_im[r][16] = q16i;
        }
        barrier();
    }
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        int jc = int(bitfieldReverse(uint(c)) >> 27);
        if (c < jc) {
            float trv = s_re[r][c], tiv = s_im[r][c];
            s_re[r][c] = s_re[r][jc]; s_im[r][c] = s_im[r][jc];
            s_re[r][jc] = trv; s_im[r][jc] = tiv;
        }
    }
    barrier();
    for (int s = 1; s <= 5; ++s) {
        int m = 1 << s;
        int mh = m >> 1;
        int step64 = 64 >> s;
        for (int b = 0; b < 4; ++b) {
            int bf_id = tid + b * 256;
            int r = bf_id >> 4;
            int lbf = bf_id & 15;
            int k = (lbf / mh) * m;
            int j = lbf % mh;
            int i0 = k + j;
            int i1 = i0 + mh;
            int widx = j * step64;
            float wr = params[widx], wi = params[64 + widx];
            float r1 = s_re[r][i1], m1 = s_im[r][i1];
            float trv = wr * r1 - wi * m1;
            float tiv = wr * m1 + wi * r1;
            float r0 = s_re[r][i0], m0 = s_im[r][i0];
            s_re[r][i1] = r0 - trv; s_im[r][i1] = m0 - tiv;
            s_re[r][i0] = r0 + trv; s_im[r][i0] = m0 + tiv;
        }
        barrier();
    }
    float inv_n = 1.0 / 2048.0;
    for (int it = 0; it < 8; ++it) {
        int k = tid + it * 256;
        int r = k >> 5;
        int c = k & 31;
        int gy = tile_y0 + r;
        if (gy >= pc.band_y0 && gy < pc.band_y0 + pc.band_h) {
            int by = gy - pc.band_y0;
            float wy = pou_hann64(r);
            int c0 = 2 * c, c1 = c0 + 1;
            int gx0 = tile_x0 + c0, gx1 = tile_x0 + c1;
            if (gx0 >= 0 && gx0 < pc.W) {
                rgb_dec[(by * pc.W + gx0) * 3 + ch] += (wy * pou_hann64(c0)) * (inv_n * s_re[r][c] + mu);
            }
            if (gx1 >= 0 && gx1 < pc.W) {
                rgb_dec[(by * pc.W + gx1) * 3 + ch] += (wy * pou_hann64(c1)) * (inv_n * s_im[r][c] + mu);
            }
        }
    }
    barrier();
}

float sinc_1(float t) {
    float at = abs(t);
    return (at > 1e-4) ? (sin(at) / at) : (1.0 - (1.0 / 6.0) * at * at);
}

float eval_lam(int r2, float lam_b[3]) {
    float lr = log(1.0 + float(r2));
    if (lr <= 4.615121) {
        float tl = clamp((lr - 2.833213) * (1.0 / 1.781908), 0.0, 1.0);
        return lam_b[0] + (tl * tl * (3.0 - 2.0 * tl)) * (lam_b[1] - lam_b[0]);
    }
    float tl = clamp((lr - 4.615121) * (1.0 / 1.378840), 0.0, 1.0);
    return lam_b[1] + (tl * tl * (3.0 - 2.0 * tl)) * (lam_b[2] - lam_b[1]);
}

void eval_a9_w(float a_ch, float r_dsk, float h_re, float h_im, float lam, float biharm, float t_sh, out float out_wr, out float out_wi) {
    float h2 = h_re * h_re + h_im * h_im;
    float l0 = max(0.0, lam);
    float l2 = 0.02 * l0;
    float h2_comp = max(0.0, 1.0 - h2);
    float denom = max(h2 + l0 * h2_comp + l2 * max(0.0, biharm), 1.0e-6);
    float w_raw_re = (h_re * t_sh + l0 * h2_comp) / denom;
    float w_raw_im = (-h_im * t_sh) / denom;
    float dw_re = a_ch * (w_raw_re - 1.0);
    float dw_im = a_ch * w_raw_im;
    float dw_mag = sqrt(dw_re * dw_re + dw_im * dw_im);
    if (dw_mag > r_dsk && dw_mag > 1e-12) {
        float sc = r_dsk / dw_mag;
        dw_re *= sc;
        dw_im *= sc;
    }
    float wr = 1.0 + dw_re, wi = dw_im;
    float w_mag = sqrt(wr * wr + wi * wi);
    if (w_mag > 4.0) {
        float sc = 4.0 / w_mag;
        wr *= sc;
        wi *= sc;
    }
    out_wr = wr;
    out_wi = wi;
}

void eval_ch_snr(int tid, float mu_c, float wb_c, float focus_gate_max, float reg_mul, out float out_alpha, out float lam_b[3]) {
    float l_hf = 0.0, l_hc = 0.0;
    float l_b0 = 0.0, l_c0 = 0.0, l_b1 = 0.0, l_c1 = 0.0, l_b2 = 0.0, l_c2 = 0.0;
    for (int kh = tid; kh < 64 * 33; kh += 256) {
        int ky = kh / 33;
        int kx = kh % 33;
        if (ky == 0 && kx == 0) continue;
        float mult = (kx == 0 || kx == 32) ? 1.0 : 2.0;
        int sy = (ky <= 32) ? ky : (ky - 64);
        int sx = kx;
        int r2 = sy * sy + sx * sx;
        float p = s_re[ky][kx] * s_re[ky][kx] + s_im[ky][kx] * s_im[ky][kx];
        float mp = mult * p;
        if (r2 >= 36 && r2 <= 400) { l_hf += mp; l_hc += mult; }
        if (r2 <= 36) { l_b0 += mp; l_c0 += mult; }
        else if (r2 <= 196) { l_b1 += mp; l_c1 += mult; }
        else { l_b2 += mp; l_c2 += mult; }
    }
    float vals[8] = float[8](l_hf, l_hc, l_b0, l_c0, l_b1, l_c1, l_b2, l_c2);
    float sums[8];
    for (int q = 0; q < 8; ++q) {
        s_tmp[tid] = vals[q];
        barrier();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_tmp[tid] += s_tmp[tid + stride];
            barrier();
        }
        sums[q] = s_tmp[0];
        barrier();
    }
    float wb2 = wb_c * wb_c;
    float m_pos = max(0.0, mu_c * wb_c);
    float var_c = max(1e-12, pc.rv + m_pos * (pc.sh + pc.quad * m_pos));
    float p_hf = (sums[1] > 0.0) ? (wb2 * sums[0] / sums[1]) : 0.0;
    float p_nse = 4096.0 * var_c;
    float bok = (pc.is_astro != 0) ? 1.0 : clamp((p_hf - 2.0 * p_nse) / (2.0 * p_nse + 1e-12), 0.0, 1.0);
    out_alpha = pc.str * bok;
    if (out_alpha * focus_gate_max <= 1e-4) out_alpha = 0.0;
    for (int b = 0; b < 3; ++b) {
        float bs = (b == 0) ? sums[2] : ((b == 1) ? sums[4] : sums[6]);
        float bc = (b == 0) ? sums[3] : ((b == 1) ? sums[5] : sums[7]);
        float pb = (bc > 0.0) ? (wb2 * bs / bc) : p_hf;
        float snr_b = clamp((pb - p_nse) / (10.0 * p_nse + 1e-12), 0.0, 1.0);
        lam_b[b] = (0.045 + (0.065 + 0.025 * float(b)) * (1.0 - snr_b)) * reg_mul;
    }
}

void apply_ch_spectrum(
    int tid, int ch, float s_maj_c, float s_min_c, float cs, float sn,
    float olpf_c0, float olpf_d, bool eff_inc_pix_ap, bool apply_pix_sinc, float pix_scale, float a_m5a,
    float alpha, float norm_cx, float norm_cy,
    int otf_base, int act_zb0, int act_nz, bool use_complex_otf,
    float eff_shelf_k, float inv_sw_zones, float lam_b[3]
) {
    if (alpha <= 1e-5) return;
    float r_disk = alpha * max(0.0, pc.max_boost - 1.0);
    float two_pi_64 = 6.28318530718 / 64.0;
    for (int kh = tid; kh < 64 * 33; kh += 256) {
        int ky = kh / 33, kx = kh % 33;
        if (ky == 0 && kx == 0) continue;
        int sy = (ky <= 32) ? ky : (ky - 64), sx = kx;
        int r2 = sy * sy + sx * sx;
        float lam = eval_lam(r2, lam_b);
        float u = float(sy) * two_pi_64, v = float(sx) * two_pi_64;
        float w2_rad = u * u + v * v;
        float w_rad = sqrt(w2_rad);
        float biharm = w2_rad * w2_rad * (1.0 / 64.0);
        float t_shelf = 1.0;
        if (eff_shelf_k > 0.0) {
            float dir_g = 1.0;
            if (pc.out_scale == 2 && w_rad > 1.5707963) {
                float ang_f = atan(abs(u), abs(v));
                if (u * v < 0.0) ang_f = 3.14159265 - ang_f;
                int sec = int(floor((ang_f + 0.3926991) * (1.0 / 0.7853982))) & 3;
                dir_g = clamp(params[128 + sec], 0.0, 1.0);
            }
            float ts = clamp((w_rad - 0.376991) * (1.0 / 1.822124), 0.0, 1.0);
            float sb = sin(3.14159265 * ts);
            t_shelf = 1.0 + (eff_shelf_k * dir_g) * sb * sb;
        }
        float h_olpf = (pc.olpf_mode == 0) ? 1.0 : (olpf_c0 + (1.0 - olpf_c0) * 0.5 * (cos(u * olpf_d) + cos(v * olpf_d)));
        float h_pix_raw = max(0.0, sinc_1(u * pix_scale) * sinc_1(v * pix_scale));
        float h_pix = apply_pix_sinc ? ((1.0 - a_m5a) * h_pix_raw + a_m5a) : 1.0;
        float mod_ap = h_olpf * h_pix;
        float h_re = 0.0, h_im = 0.0;
        if (use_complex_otf) {
            for (int z = 0; z < act_nz; ++z) {
                int zb = act_zb0 + z * 8;
                float dx = norm_cx - params[zb + 0], dy = norm_cy - params[zb + 1];
                float zw = inv_sw_zones / (dx * dx + dy * dy + 0.04);
                int didx = otf_base + (z * 3 + ch) * (64 * 33 * 2) + (ky * 33 + kx) * 2;
                h_re += zw * params[didx + 0];
                h_im += zw * params[didx + 1];
            }
            if ((ky == 0 || ky == 32) && (kx == 0 || kx == 32)) h_im = 0.0;
            if (eff_inc_pix_ap && a_m5a > 0.0) {
                float hp_emp = max(0.0, sinc_1(u * 0.50 * float(pc.out_scale)) * sinc_1(v * 0.50 * float(pc.out_scale)));
                float g_a = min(4.0, 1.0 / max(0.25, hp_emp));
                float mult = (1.0 - a_m5a) + a_m5a * g_a;
                h_re *= mult; h_im *= mult;
            }
            h_re *= mod_ap; h_im *= mod_ap;
            float mag = sqrt(h_re * h_re + h_im * h_im);
            float tgt_inv = exp(0.5 * w2_rad * pc.sig_tgt * pc.sig_tgt);
            float s_rel = (mag > 1e-5) ? min(tgt_inv, 1.0 / mag) : tgt_inv;
            h_re *= s_rel; h_im *= s_rel;
        } else {
            float ur = cs * v + sn * u, vr = -sn * v + cs * u;
            float s2_c = (ur * s_maj_c) * (ur * s_maj_c) + (vr * s_min_c) * (vr * s_min_c);
            h_re = exp(-0.5 * s2_c) * mod_ap;
        }
        float wr = 1.0, wi = 0.0;
        eval_a9_w(alpha, r_disk, h_re, h_im, lam, biharm, 1.0, wr, wi);
        if (t_shelf > 1.00001) {
            float w1_r = 1.0, w1_i = 0.0;
            eval_a9_w(alpha, r_disk, h_re, h_im, lam, biharm, t_shelf, w1_r, w1_i);
            float dr = w1_r - wr, di = w1_i - wi;
            float w0_sq = max(1e-12, wr * wr + wi * wi);
            float rel_r = (dr * wr + di * wi) / w0_sq;
            float rel_i = (di * wr - dr * wi) / w0_sq;
            float a_sq = rel_r * rel_r + rel_i * rel_i;
            float g_step = 1.0;
            if (a_sq > 1e-12 && (2.0 * rel_r + a_sq) > 0.1995) {
                float disc = max(0.0, rel_r * rel_r + 0.1995 * a_sq);
                g_step = clamp((-rel_r + sqrt(disc)) / a_sq, 0.0, 1.0);
            }
            wr += g_step * dr;
            wi += g_step * di;
            float w_mag = sqrt(wr * wr + wi * wi);
            if (w_mag > 4.0) {
                float sc = 4.0 / w_mag;
                wr *= sc;
                wi *= sc;
            }
        }
        float fre = s_re[ky][kx], fim = s_im[ky][kx];
        s_re[ky][kx] = fre * wr - fim * wi;
        s_im[ky][kx] = fre * wi + fim * wr;
    }
}

void main() {
    int tid = int(gl_LocalInvocationIndex);
    int ti = int(gl_WorkGroupID.x);
    int py = (pc.parity_yx >> 1) & 1, px = pc.parity_yx & 1;
    int pc_cnt = (pc.nc - px + 1) / 2;
    if (pc_cnt <= 0) return;
    int tr = py + 2 * (ti / pc_cnt);
    int tc = px + 2 * (ti % pc_cnt);
    if (tr >= pc.nr_band || tc >= pc.nc) return;
    int tile_idx = tr * pc.nc + tc;

    int g_tr = pc.tr_b0 + tr;
    int tile_y0 = g_tr * 32 - 32;
    int tile_x0 = tc * 32 - 32;
    int core_top = clamp(tile_y0 + 12, 0, pc.H - 1);
    int core_bot = clamp(tile_y0 + 52, core_top + 1, pc.H);
    int core_left = clamp(tile_x0 + 12, 0, pc.W - 1);
    int core_right = clamp(tile_x0 + 52, core_left + 1, pc.W);

    float focus_gate_max = 1.0;
    if (pc.focus_h > 0 && pc.focus_w > 0 && pc.is_astro == 0) {
        float fy_s = float(pc.focus_h) / float(pc.H), fx_s = float(pc.focus_w) / float(pc.W);
        int fy0 = max(0, int(floor((float(core_top) + 0.5) * fy_s - 0.5)));
        int fy1 = min(pc.focus_h - 1, int(floor((float(core_bot - 1) + 0.5) * fy_s - 0.5)) + 1);
        int fx0 = max(0, int(floor((float(core_left) + 0.5) * fx_s - 0.5)));
        int fx1 = min(pc.focus_w - 1, int(floor((float(core_right - 1) + 0.5) * fx_s - 0.5)) + 1);
        float mx_loc = 0.0;
        int ncells = (fy1 - fy0 + 1) * (fx1 - fx0 + 1);
        for (int idx = tid; idx < ncells; idx += 256) {
            int fyy = fy0 + idx / (fx1 - fx0 + 1);
            int fxx = fx0 + idx % (fx1 - fx0 + 1);
            float fv = focus_half[fyy * pc.focus_w + fxx];
            mx_loc = max(mx_loc, clamp((fv - 0.02) / 0.12, 0.0, 1.0));
        }
        s_tmp[tid] = mx_loc;
        barrier();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_tmp[tid] = max(s_tmp[tid], s_tmp[tid + stride]);
            barrier();
        }
        focus_gate_max = s_tmp[0];
    }

    if (pc.str * focus_gate_max <= 1e-4) {
        if (tid == 0) tile_act[tile_idx] = 0.0;
        for (int ch = 0; ch < 3; ++ch) accum_pou_orig_ch(tid, tile_y0, tile_x0, ch);
        return;
    }

    int otf_base = 134 + pc.n_zones * 8;
    int fb_zone_base = otf_base + ((pc.has_complex_otf != 0) ? (pc.n_zones * (3 * 64 * 33 * 2)) : 0);
    int tile_meta_base = fb_zone_base + pc.n_fb_zones * 8;
    int g_ti = g_tr * pc.nc + tc;
    float eff_shelf_k = params[tile_meta_base + 2 * g_ti + 0];
    bool tile_use_primary = (params[tile_meta_base + 2 * g_ti + 1] > 0.5);
    int act_nz = tile_use_primary ? pc.n_zones : pc.n_fb_zones;
    int act_zb0 = tile_use_primary ? 134 : fb_zone_base;
    bool use_complex_otf = tile_use_primary && (pc.has_complex_otf != 0) && (act_nz > 0);
    if (!tile_use_primary && act_nz == 0 && pc.olpf_mode == 0 && pc.psf_sigma_tile <= 0.0) {
        if (tid == 0) tile_act[tile_idx] = 0.0;
        for (int ch = 0; ch < 3; ++ch) accum_pou_orig_ch(tid, tile_y0, tile_x0, ch);
        return;
    }

    float norm_cy = (params[133] + float(core_top + core_bot) * 0.5) / max(1.0, params[132]);
    float norm_cx = float(core_left + core_right) * 0.5 / float(pc.W);
    float sig_maj = pc.psf_sigma_tile;
    float sig_min = sig_maj, ang = 0.0;
    float sig_rgb[3] = float[3](sig_maj, sig_maj, sig_maj);
    if (act_nz > 0) {
        float sw = 0.0, smaj = 0.0, smin = 0.0, sc2 = 0.0, ss2 = 0.0;
        float sc_ch[3] = float[3](0.0, 0.0, 0.0);
        for (int z = 0; z < act_nz; ++z) {
            int zb = act_zb0 + z * 8;
            float dx = norm_cx - params[zb + 0], dy = norm_cy - params[zb + 1];
            float wz = 1.0 / (dx * dx + dy * dy + 0.04);
            float zmaj = params[zb + 2], zmin = params[zb + 3], zang = params[zb + 4];
            sw += wz; smaj += wz * zmaj; smin += wz * zmin;
            sc2 += wz * cos(2.0 * zang); ss2 += wz * sin(2.0 * zang);
            for (int k = 0; k < 3; ++k) {
                float scv = (params[zb + 5 + k] > 0.0) ? params[zb + 5 + k] : zmaj;
                sc_ch[k] += wz * scv;
            }
        }
        float invw = 1.0 / sw;
        sig_maj = smaj * invw; sig_min = smin * invw; ang = 0.5 * atan(ss2, sc2);
        for (int k = 0; k < 3; ++k) sig_rgb[k] = sc_ch[k] * invw;
    }
    float s_maj_eff = sqrt(max(0.0, sig_maj * sig_maj - pc.sig_tgt * pc.sig_tgt));
    float s_min_eff = sqrt(max(0.0, sig_min * sig_min - pc.sig_tgt * pc.sig_tgt));
    float s_g_ref = max(0.01, sig_rgb[1]);
    float reg_mul = max(0.25, pc.m5a_gamma);

    float cs = cos(ang), sn = sin(ang);
    float olpf_c0 = (pc.olpf_mode == 1) ? 0.45 : ((pc.olpf_mode == 2) ? 0.15 : 1.0);
    float olpf_d = ((pc.olpf_mode == 1) ? 0.48 : 0.55) * float(pc.out_scale);
    float ratio_ch[3] = float[3](sig_rgb[0] / s_g_ref, 1.0, sig_rgb[2] / s_g_ref);
    bool eff_inc_pix_ap = tile_use_primary && (pc.includes_pix_ap != 0);
    bool apply_pix_sinc = !eff_inc_pix_ap && (use_complex_otf || (act_nz == 0 && (pc.photo_shelf_k > 0.0 || pc.m5a_alpha > 0.0)));
    float vr_maj2 = max(0.0, (sig_maj * ratio_ch[0]) * (sig_maj * ratio_ch[0]) - pc.sig_tgt * pc.sig_tgt);
    float vb_maj2 = max(0.0, (sig_maj * ratio_ch[2]) * (sig_maj * ratio_ch[2]) - pc.sig_tgt * pc.sig_tgt);
    if (!use_complex_otf && !apply_pix_sinc && eff_shelf_k <= 1e-5 && pc.olpf_mode == 0 &&
        s_maj_eff * s_maj_eff <= 1e-6 && vr_maj2 <= 1e-6 && vb_maj2 <= 1e-6) {
        if (tid == 0) tile_act[tile_idx] = 0.0;
        for (int ch = 0; ch < 3; ++ch) accum_pou_orig_ch(tid, tile_y0, tile_x0, ch);
        return;
    }
    float pix_scale = (use_complex_otf ? 0.50 : 0.41) * float(pc.out_scale);
    float a_m5a = clamp(pc.m5a_alpha, 0.0, 1.0);
    float inv_sw_zones = 0.0;
    if (use_complex_otf) {
        float swz = 0.0;
        for (int z = 0; z < act_nz; ++z) {
            int zb = act_zb0 + z * 8;
            float dx = norm_cx - params[zb + 0], dy = norm_cy - params[zb + 1];
            swz += 1.0 / (dx * dx + dy * dy + 0.04);
        }
        inv_sw_zones = 1.0 / max(1e-12, swz);
    }

    float g_mean = fft64_fwd(tid, tile_y0, tile_x0, 1);
    float alpha_g = 0.0, lam_bg[3];
    eval_ch_snr(tid, g_mean, 1.0, focus_gate_max, reg_mul, alpha_g, lam_bg);
    if (alpha_g <= 1e-5) {
        accum_pou_orig_ch(tid, tile_y0, tile_x0, 1);
    } else {
        apply_ch_spectrum(tid, 1, s_maj_eff, s_min_eff, cs, sn, olpf_c0, olpf_d, eff_inc_pix_ap, apply_pix_sinc, pix_scale, a_m5a,
                          alpha_g, norm_cx, norm_cy, otf_base, act_zb0, act_nz, use_complex_otf, eff_shelf_k, inv_sw_zones, lam_bg);
        barrier();
        fft64_inv_store(tid, g_mean, tile_y0, tile_x0, 1);
    }

    float alpha_max = alpha_g;
    int rbs[2] = int[2](0, 2);
    float wbs_rb[2] = float[2](max(0.25, pc.wb_r), max(0.25, pc.wb_b));
    for (int ci = 0; ci < 2; ++ci) {
        int ch = rbs[ci];
        float mu_c = fft64_fwd(tid, tile_y0, tile_x0, ch);
        float alpha_c = 0.0, lam_bc[3];
        eval_ch_snr(tid, mu_c, wbs_rb[ci], focus_gate_max, reg_mul, alpha_c, lam_bc);
        alpha_max = max(alpha_max, alpha_c);
        if (alpha_c <= 1e-5) {
            accum_pou_orig_ch(tid, tile_y0, tile_x0, ch);
        } else {
            float rc = ratio_ch[ch];
            float s_maj_c = sqrt(max(0.0, (sig_maj * rc) * (sig_maj * rc) - pc.sig_tgt * pc.sig_tgt));
            float s_min_c = sqrt(max(0.0, (sig_min * rc) * (sig_min * rc) - pc.sig_tgt * pc.sig_tgt));
            apply_ch_spectrum(tid, ch, s_maj_c, s_min_c, cs, sn, olpf_c0, olpf_d, eff_inc_pix_ap, apply_pix_sinc, pix_scale, a_m5a,
                              alpha_c, norm_cx, norm_cy, otf_base, act_zb0, act_nz, use_complex_otf, eff_shelf_k, inv_sw_zones, lam_bc);
            barrier();
            fft64_inv_store(tid, mu_c, tile_y0, tile_x0, ch);
        }
    }
    if (tid == 0) tile_act[tile_idx] = (alpha_max * focus_gate_max > 1e-4) ? alpha_max : 0.0;
}
"""

SHADERS["k_m5b_clamp"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { float rgb_in[]; };
layout(set = 0, binding = 1) buffer B1 { float rgb_dec[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float tile_act[]; };
layout(set = 0, binding = 3) readonly buffer B3 { float focus_half[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float wg_stats[]; };

layout(push_constant) uniform PC {
    int H, W, band_y0, band_h;
    int in_y0, in_h, nr_band, nc;
    int focus_h, focus_w, has_focus, wg_x;
    float rv, sh, quad, wb_r;
    float wb_b, sat0;
    float psf_sigma_tile, str;
    int out_scale, is_astro;
} pc;

shared float sb0[20][20], sb1[20][20], sb2[20][20];
shared uint s_any_act;
shared float s_rms[256], s_chg[256];

float read_sb(int ch, int ry, int cx) {
    return (ch == 0) ? sb0[ry][cx] : ((ch == 1) ? sb1[ry][cx] : sb2[ry][cx]);
}

vec2 eval_prom_ch(int ch, float wbk, int ry, int cx) {
    float y0 = read_sb(ch, ry, cx) * wbk;
    float yh0 = read_sb(ch, ry, cx - 1) * wbk, yh1 = read_sb(ch, ry, cx + 1) * wbk;
    float yv0 = read_sb(ch, ry - 1, cx) * wbk, yv1 = read_sb(ch, ry + 1, cx) * wbk;
    float yd0 = read_sb(ch, ry - 1, cx - 1) * wbk, yd1 = read_sb(ch, ry + 1, cx + 1) * wbk;
    float ya0 = read_sb(ch, ry - 1, cx + 1) * wbk, ya1 = read_sb(ch, ry + 1, cx - 1) * wbk;
    float p_h = min(y0 - yh0, y0 - yh1), v_h = min(yh0 - y0, yh1 - y0);
    float p_v = min(y0 - yv0, y0 - yv1), v_v = min(yv0 - y0, yv1 - y0);
    float p_d = min(y0 - yd0, y0 - yd1), v_d = min(yd0 - y0, yd1 - y0);
    float p_a = min(y0 - ya0, y0 - ya1), v_a = min(ya0 - y0, ya1 - y0);
    return vec2(max(0.0, max(max(p_h, p_v), max(p_d, p_a))),
                max(0.0, max(max(v_h, v_v), max(v_d, v_a))));
}

vec2 eval_prom_ch_r12(int ch, float wbk, int ry, int cx) {
    float y0 = read_sb(ch, ry, cx) * wbk;
    float yh0_1 = read_sb(ch, ry, cx - 1) * wbk, yh1_1 = read_sb(ch, ry, cx + 1) * wbk;
    float yv0_1 = read_sb(ch, ry - 1, cx) * wbk, yv1_1 = read_sb(ch, ry + 1, cx) * wbk;
    float yd0_1 = read_sb(ch, ry - 1, cx - 1) * wbk, yd1_1 = read_sb(ch, ry + 1, cx + 1) * wbk;
    float ya0_1 = read_sb(ch, ry - 1, cx + 1) * wbk, ya1_1 = read_sb(ch, ry + 1, cx - 1) * wbk;
    float p_h1 = min(y0 - yh0_1, y0 - yh1_1), v_h1 = min(yh0_1 - y0, yh1_1 - y0);
    float p_v1 = min(y0 - yv0_1, y0 - yv1_1), v_v1 = min(yv0_1 - y0, yv1_1 - y0);
    float p_d1 = min(y0 - yd0_1, y0 - yd1_1), v_d1 = min(yd0_1 - y0, yd1_1 - y0);
    float p_a1 = min(y0 - ya0_1, y0 - ya1_1), v_a1 = min(ya0_1 - y0, ya1_1 - y0);
    float out_p = max(0.0, max(max(p_h1, p_v1), max(p_d1, p_a1)));
    float out_v = max(0.0, max(max(v_h1, v_v1), max(v_d1, v_a1)));
    float yh0_2 = read_sb(ch, ry, cx - 2) * wbk, yh1_2 = read_sb(ch, ry, cx + 2) * wbk;
    float yv0_2 = read_sb(ch, ry - 2, cx) * wbk, yv1_2 = read_sb(ch, ry + 2, cx) * wbk;
    float yd0_2 = read_sb(ch, ry - 2, cx - 2) * wbk, yd1_2 = read_sb(ch, ry + 2, cx + 2) * wbk;
    float ya0_2 = read_sb(ch, ry - 2, cx + 2) * wbk, ya1_2 = read_sb(ch, ry + 2, cx - 2) * wbk;
    float p_h2 = (p_h1 > 0.0) ? min(4.0 * p_h1, max(0.0, min(y0 - yh0_2, y0 - yh1_2))) : 0.0;
    float p_v2 = (p_v1 > 0.0) ? min(4.0 * p_v1, max(0.0, min(y0 - yv0_2, y0 - yv1_2))) : 0.0;
    float p_d2 = (p_d1 > 0.0) ? min(4.0 * p_d1, max(0.0, min(y0 - yd0_2, y0 - yd1_2))) : 0.0;
    float p_a2 = (p_a1 > 0.0) ? min(4.0 * p_a1, max(0.0, min(y0 - ya0_2, y0 - ya1_2))) : 0.0;
    float v_h2 = (v_h1 > 0.0) ? min(4.0 * v_h1, max(0.0, min(yh0_2 - y0, yh1_2 - y0))) : 0.0;
    float v_v2 = (v_v1 > 0.0) ? min(4.0 * v_v1, max(0.0, min(yv0_2 - y0, yv1_2 - y0))) : 0.0;
    float v_d2 = (v_d1 > 0.0) ? min(4.0 * v_d1, max(0.0, min(yd0_2 - y0, yd1_2 - y0))) : 0.0;
    float v_a2 = (v_a1 > 0.0) ? min(4.0 * v_a1, max(0.0, min(ya0_2 - y0, ya1_2 - y0))) : 0.0;
    return vec2(max(out_p, max(max(p_h2, p_v2), max(p_d2, p_a2))),
                max(out_v, max(max(v_h2, v_v2), max(v_d2, v_a2))));
}

float sstep_c1(float a, float b, float x) {
    if (b <= a) return (x >= b) ? 1.0 : 0.0;
    float t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

void proj_wsimplex_33(float u[33], float col[33], float mass, out float out_v[33]) {
    if (mass <= 0.0) {
        for (int i = 0; i < 33; ++i) out_v[i] = 0.0;
        return;
    }
    float mu_lo = 1e30, mu_hi = -1e30;
    for (int i = 0; i < 33; ++i) {
        float ci = max(1e-6, col[i]);
        mu_lo = min(mu_lo, (u[i] - mass / ci) / ci);
        mu_hi = max(mu_hi, u[i] / ci);
    }
    float mu = 0.5 * (mu_lo + mu_hi);
    for (int it = 0; it < 28; ++it) {
        float f = -mass, df = 0.0;
        for (int i = 0; i < 33; ++i) {
            float ci = max(1e-6, col[i]);
            float vi = u[i] - mu * ci;
            if (vi > 0.0) {
                f += ci * vi;
                df -= ci * ci;
            }
        }
        if (abs(f) <= 1e-6 * max(1.0, mass)) break;
        if (f > 0.0) mu_lo = mu;
        else mu_hi = mu;
        float nxt = (df < -1e-12) ? (mu - f / df) : (0.5 * (mu_lo + mu_hi));
        if (!(nxt > mu_lo && nxt < mu_hi)) nxt = 0.5 * (mu_lo + mu_hi);
        mu = nxt;
    }
    for (int i = 0; i < 33; ++i) {
        float ci = max(1e-6, col[i]);
        out_v[i] = max(0.0, u[i] - mu * ci);
    }
}

float sample_lum_in(int gy_base, int gx_base, float dy_f, float dx_f, float wb_r_eff, float wb_b_eff) {
    float fy_fl = floor(dy_f), fx_fl = floor(dx_f);
    int y0 = gy_base + int(fy_fl), x0 = gx_base + int(fx_fl);
    float ty = dy_f - fy_fl, tx = dx_f - fx_fl;
    int y1 = y0 + 1, x1 = x0 + 1;
    if (y0 < 0) { y0 = 0; y1 = 0; ty = 0.0; }
    else if (y0 >= pc.H - 1) { y0 = pc.H - 1; y1 = pc.H - 1; ty = 0.0; }
    if (x0 < 0) { x0 = 0; x1 = 0; tx = 0.0; }
    else if (x0 >= pc.W - 1) { x0 = pc.W - 1; x1 = pc.W - 1; tx = 0.0; }
    int sy0 = clamp(y0 - pc.in_y0, 0, pc.in_h - 1);
    int sy1 = clamp(y1 - pc.in_y0, 0, pc.in_h - 1);
    int o00 = (sy0 * pc.W + x0) * 3, o01 = (sy0 * pc.W + x1) * 3;
    int o10 = (sy1 * pc.W + x0) * 3, o11 = (sy1 * pc.W + x1) * 3;
    float v00 = 0.25 * (rgb_in[o00] * wb_r_eff + 2.0 * rgb_in[o00 + 1] + rgb_in[o00 + 2] * wb_b_eff);
    float v01 = 0.25 * (rgb_in[o01] * wb_r_eff + 2.0 * rgb_in[o01 + 1] + rgb_in[o01 + 2] * wb_b_eff);
    float v10 = 0.25 * (rgb_in[o10] * wb_r_eff + 2.0 * rgb_in[o10 + 1] + rgb_in[o10 + 2] * wb_b_eff);
    float v11 = 0.25 * (rgb_in[o11] * wb_r_eff + 2.0 * rgb_in[o11 + 1] + rgb_in[o11 + 2] * wb_b_eff);
    return mix(mix(v00, v01, tx), mix(v10, v11, tx), ty);
}

void pava_31(float v[31], out float out_v[31]) {
    int b_start[31];
    int b_len[31];
    float b_sum[31];
    int nb = 0;
    for (int i = 0; i < 31; ++i) {
        b_start[nb] = i;
        b_len[nb] = 1;
        b_sum[nb] = v[i];
        ++nb;
        while (nb >= 2 && b_sum[nb - 2] * float(b_len[nb - 1]) >= b_sum[nb - 1] * float(b_len[nb - 2])) {
            b_sum[nb - 2] += b_sum[nb - 1];
            b_len[nb - 2] += b_len[nb - 1];
            --nb;
        }
    }
    for (int b = 0; b < nb; ++b) {
        float val = b_sum[b] / float(b_len[b]);
        for (int i = b_start[b]; i < b_start[b] + b_len[b]; ++i) out_v[i] = val;
    }
}

float stage_b2_ray_delta(float y_in[33], float sig_y, out float out_g_qual) {
    out_g_qual = 0.0;
    float lo0 = 0.25 * (y_in[0] + y_in[1] + y_in[2] + y_in[3]);
    float hi0 = 0.25 * (y_in[29] + y_in[30] + y_in[31] + y_in[32]);
    float scale_ref = max(1e-5, max(abs(lo0), abs(hi0)));

    {
        float el[4] = float[4](y_in[0], y_in[1], y_in[2], y_in[3]);
        float er[4] = float[4](y_in[29], y_in[30], y_in[31], y_in[32]);
        float ends[8] = float[8](el[0], el[1], el[2], el[3], er[0], er[1], er[2], er[3]);
        for (int i = 1; i < 4; ++i) {
            float vl = el[i], vr = er[i];
            int jl = i - 1, jr = i - 1;
            while (jl >= 0 && el[jl] > vl) { el[jl + 1] = el[jl]; --jl; }
            el[jl + 1] = vl;
            while (jr >= 0 && er[jr] > vr) { er[jr + 1] = er[jr]; --jr; }
            er[jr + 1] = vr;
        }
        for (int i = 1; i < 8; ++i) {
            float v = ends[i];
            int j = i - 1;
            while (j >= 0 && ends[j] > v) { ends[j + 1] = ends[j]; --j; }
            ends[j + 1] = v;
        }
        float bg = 0.5 * (ends[3] + ends[4]);
        float med_l = 0.5 * (el[1] + el[2]);
        float med_r = 0.5 * (er[1] + er[2]);
        float z_pos = -1e30, z_neg = -1e30;
        for (int i = 9; i <= 23; ++i) {
            float d = y_in[i] - bg;
            z_pos = max(z_pos, d);
            z_neg = max(z_neg, -d);
        }
        float sgn_l = (z_pos >= z_neg) ? 1.0 : -1.0;
        float z_l[33];
        float peak_l = 0.0, neg_l = 0.0, mass_l = 0.0;
        int peak_idx = 16;
        for (int i = 0; i < 33; ++i) {
            float zv = sgn_l * (y_in[i] - bg);
            z_l[i] = zv;
            if (i >= 9 && i <= 23 && zv > peak_l) { peak_l = zv; peak_idx = i; }
            neg_l = max(neg_l, -zv);
            mass_l += zv;
        }
        float lim_pk = max(6.0 * sig_y, 0.025 * scale_ref);
        float lim_neg = max(3.0 * sig_y, 0.10 * peak_l);
        float lim_ep = max(3.0 * sig_y, 0.05 * peak_l);
        float g_dist = 1.0 - sstep_c1(4.5, 6.5, float(abs(peak_idx - 16)));
        float g_pk = sstep_c1(0.85 * lim_pk, 1.15 * lim_pk, peak_l);
        float g_neg = 1.0 - sstep_c1(0.90 * lim_neg, 1.25 * lim_neg, neg_l);
        float g_ep = 1.0 - sstep_c1(0.90 * lim_ep, 1.30 * lim_ep, abs(med_l - med_r));
        float fl_l = 0.5 * (max(0.0, z_l[max(0, peak_idx - 5)]) + max(0.0, z_l[max(0, peak_idx - 6)]));
        float fl_r = 0.5 * (max(0.0, z_l[min(32, peak_idx + 5)]) + max(0.0, z_l[min(32, peak_idx + 6)]));
        float ext_mx = 0.0;
        for (int i = 0; i < 33; ++i) {
            if (abs(i - peak_idx) >= 6) ext_mx = max(ext_mx, z_l[i]);
        }
        float flank_mx = max(max(fl_l, fl_r), 0.80 * ext_mx);
        float lim_fl = max(2.5 * sig_y, 0.16 * peak_l);
        float g_flank = 1.0 - sstep_c1(0.85 * lim_fl, 1.20 * lim_fl, flank_mx);
        float g_line = g_dist * g_pk * g_neg * g_ep * g_flank;
        if (g_line > 1e-4 && mass_l > 1e-6) {
            float m_loc = 0.0, m_loc_signed = 0.0;
            int k0 = max(0, peak_idx - 6), k1 = min(32, peak_idx + 6);
            for (int i = k0; i <= k1; ++i) {
                m_loc += max(0.0, z_l[i]);
                m_loc_signed += z_l[i];
            }
            float target_mass = max(1e-6, m_loc_signed);
            float sig_tgt2_l = (pc.out_scale == 2) ? 0.25 : 0.1296;
            float sig_base = clamp(sqrt(max(0.16, pc.psf_sigma_tile * pc.psf_sigma_tile - sig_tgt2_l)), 0.45, 2.20);
            float sig_cap = min(1.60, 2.3 * pc.psf_sigma_tile + 0.40);
            float sig_l = clamp(0.37 * (m_loc / max(1e-6, peak_l)), sig_base, max(sig_base, sig_cap));
            float inv_2s2_l = 0.5 / (sig_l * sig_l);
            float hk_l[9], col_h[33];
            for (int i = 0; i < 33; ++i) col_h[i] = 0.0;
            float hsum_l = 0.0;
            for (int d = 0; d < 9; ++d) {
                float td = float(d - 4);
                hk_l[d] = exp(-td * td * inv_2s2_l);
                hsum_l += hk_l[d];
            }
            float inv_hs_l = 1.0 / hsum_l;
            for (int d = 0; d < 9; ++d) hk_l[d] *= inv_hs_l;
            for (int r = 0; r < 33; ++r) {
                for (int d = 0; d < 9; ++d) col_h[clamp(r + d - 4, 0, 32)] += hk_l[d];
            }
            float ns_r = sig_y / max(1e-6, peak_l);
            float lam_l = min(0.05, ns_r * ns_r) + 0.0002;
            float step_l = 1.0 / (1.12 + 16.0 * lam_l);
            float s_l[33], z_cur[33], tmp_h[33], grad_l[33], nxt_l[33];
            float init_dot = 0.0;
            for (int i = 0; i < 33; ++i) {
                s_l[i] = (i >= k0 && i <= k1) ? max(0.0, z_l[i]) : 0.0;
                init_dot += col_h[i] * s_l[i];
            }
            float sc_i = (init_dot > 1e-12) ? (target_mass / init_dot) : (target_mass * (1.0 / 33.0));
            for (int i = 0; i < 33; ++i) {
                s_l[i] = (init_dot > 1e-12) ? (s_l[i] * sc_i) : sc_i;
                z_cur[i] = s_l[i];
            }
            float t_l = 1.0;
            for (int it = 0; it < 32; ++it) {
                for (int r = 0; r < 33; ++r) {
                    float hz = 0.0;
                    for (int d = 0; d < 9; ++d) hz += hk_l[d] * z_cur[clamp(r + d - 4, 0, 32)];
                    tmp_h[r] = hz - z_l[r];
                    grad_l[r] = 0.0;
                }
                for (int r = 0; r < 33; ++r) {
                    float rv = tmp_h[r];
                    for (int d = 0; d < 9; ++d) grad_l[clamp(r + d - 4, 0, 32)] += hk_l[d] * rv;
                }
                for (int r = 0; r < 32; ++r) {
                    float d1 = lam_l * (z_cur[r + 1] - z_cur[r]);
                    grad_l[r] -= d1;
                    grad_l[r + 1] += d1;
                }
                for (int i = 0; i < 33; ++i) tmp_h[i] = z_cur[i] - step_l * grad_l[i];
                proj_wsimplex_33(tmp_h, col_h, target_mass, nxt_l);
                float rdot = 0.0;
                for (int i = 0; i < 33; ++i) rdot += (z_cur[i] - nxt_l[i]) * (nxt_l[i] - s_l[i]);
                if (rdot > 0.0) t_l = 1.0;
                float nt = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_l * t_l));
                float mom = (t_l - 1.0) / nt;
                for (int i = 0; i < 33; ++i) {
                    z_cur[i] = nxt_l[i] + mom * (nxt_l[i] - s_l[i]);
                    s_l[i] = nxt_l[i];
                }
                t_l = nt;
            }
            float u_line_16 = bg + sgn_l * s_l[16];
            out_g_qual = 2.5 * g_line;
            return 0.72 * (u_line_16 - y_in[16]);
        }
    }

    float sign_f = (hi0 >= lo0) ? 1.0 : -1.0;
    float span = abs(hi0 - lo0);
    float span_thr = max(6.0 * sig_y, 0.08 * scale_ref);
    if (span <= span_thr) return 0.0;

    float y[33];
    for (int i = 0; i < 33; ++i) y[i] = sign_f * y_in[i];
    float lo = sign_f * ((hi0 >= lo0) ? lo0 : hi0);
    float hi = lo + span;
    float t_span = clamp((span - span_thr) / (4.0 * sig_y + 0.6 * span_thr), 0.0, 1.0);

    float over_sh = 0.0;
    float f_tr = 0.0;
    float tr_lo0 = lo + 0.09 * span, tr_lo1 = lo + 0.15 * span;
    float tr_hi0 = hi - 0.15 * span, tr_hi1 = hi - 0.09 * span;
    for (int i = 0; i < 33; ++i) {
        over_sh = max(over_sh, max(y[i] - hi, lo - y[i]));
        f_tr += sstep_c1(tr_lo0, tr_lo1, y[i]) * (1.0 - sstep_c1(tr_hi0, tr_hi1, y[i]));
    }
    float neg_tv = 0.0;
    for (int i = 0; i < 32; ++i) neg_tv += max(0.0, (y[i] - y[i + 1]) - 1.5 * sig_y);

    float sh_lim = 0.012 * span + 2.8 * sig_y;
    if (over_sh >= sh_lim) {
        float sh_veto_lim = 0.025 * span + 4.0 * sig_y;
        if (over_sh >= sh_veto_lim && neg_tv < 0.25 * span) {
            float g_shv = t_span * sstep_c1(sh_veto_lim, 1.50 * sh_veto_lim, over_sh) *
                          (1.0 - sstep_c1(0.18 * span, 0.25 * span, neg_tv));
            out_g_qual = 2.5 * g_shv;
        }
        return 0.0;
    }

    float tv_lim = 0.06 * span;
    if (neg_tv >= tv_lim) return 0.0;

    float tr_lim = (pc.out_scale == 2)
        ? max(7.0, 3.4 * pc.psf_sigma_tile + 2.5)
        : max(5.0, 3.4 * pc.psf_sigma_tile + 2.2);
    if (f_tr > tr_lim) {
        out_g_qual = 2.5 * t_span * sstep_c1(tr_lim, tr_lim + 2.5, f_tr);
        return 0.0;
    }

    float ep_err = 0.0;
    for (int i = 0; i < 6; ++i) {
        ep_err = max(ep_err, abs(y[i] - lo));
        ep_err = max(ep_err, abs(y[27 + i] - hi));
    }
    float ep_lim = 0.025 * span + 3.0 * sig_y;
    if (ep_err >= ep_lim) return 0.0;

    float t_ep = clamp((ep_lim - ep_err) / max(1e-6, 0.4 * ep_lim), 0.0, 1.0);
    float t_sh = clamp((sh_lim - over_sh) / max(1e-6, 0.4 * sh_lim), 0.0, 1.0);
    float t_tv = clamp((tv_lim - neg_tv) / max(1e-6, 0.4 * tv_lim), 0.0, 1.0);
    float g_lin = t_span * t_ep * t_sh * t_tv;
    float g_qual = g_lin * g_lin * (3.0 - 2.0 * g_lin);
    if (g_qual <= 1e-5) return 0.0;

    float sig_tgt2 = (pc.out_scale == 2) ? 0.25 : 0.1296;
    float sig_eff = clamp(sqrt(max(0.16, pc.psf_sigma_tile * pc.psf_sigma_tile - sig_tgt2)), 0.45, 2.20);
    float inv_2s2 = 0.5 / (sig_eff * sig_eff);
    float hk[9];
    float hsum = 0.0;
    for (int d = 0; d < 9; ++d) {
        float td = float(d - 4);
        hk[d] = exp(-td * td * inv_2s2);
        hsum += hk[d];
    }
    float inv_hs = 1.0 / hsum, h2_sum = 0.0;
    for (int d = 0; d < 9; ++d) { hk[d] *= inv_hs; h2_sum += hk[d] * hk[d]; }
    float ck2_sum = 0.0;
    for (int b = -8; b <= 8; ++b) {
        float c_b = 0.0;
        for (int d = 0; d < 9; ++d) {
            int d2 = d + b;
            if (d2 >= 0 && d2 < 9) c_b += hk[d] * hk[d2];
        }
        ck2_sum += c_b * c_b;
    }

    float ratio_ns = (sig_y / max(1e-6, span)) / 0.004;
    float lam = 0.0025 * max(1.0, pow(max(1e-6, ratio_ns), 1.35));
    float step_f = 1.0 / (1.12 + 16.0 * lam);

    float s_f[33], z_f[33], tmp_h[33], grad[33], p_in[31], iso_mid[31];
    s_f[0] = lo; z_f[0] = lo;
    s_f[32] = hi; z_f[32] = hi;
    for (int i = 1; i < 32; ++i) p_in[i - 1] = clamp(y[i], lo, hi);
    pava_31(p_in, iso_mid);
    for (int i = 0; i < 31; ++i) {
        float v = clamp(iso_mid[i], lo, hi);
        s_f[i + 1] = v;
        z_f[i + 1] = v;
    }

    float t_f = 1.0;
    for (int it = 0; it < 16; ++it) {
        for (int r = 0; r < 33; ++r) {
            float hz = 0.0;
            for (int d = 0; d < 9; ++d) hz += hk[d] * z_f[clamp(r + d - 4, 0, 32)];
            tmp_h[r] = hz - y[r];
            grad[r] = 0.0;
        }
        for (int r = 0; r < 33; ++r) {
            float rv = tmp_h[r];
            for (int d = 0; d < 9; ++d) grad[clamp(r + d - 4, 0, 32)] += hk[d] * rv;
        }
        for (int r = 0; r < 31; ++r) {
            float d2 = lam * (z_f[r] - 2.0 * z_f[r + 1] + z_f[r + 2]);
            grad[r] += d2; grad[r + 1] -= 2.0 * d2; grad[r + 2] += d2;
        }
        for (int i = 1; i < 32; ++i) p_in[i - 1] = z_f[i] - step_f * grad[i];
        pava_31(p_in, iso_mid);
        float nt = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_f * t_f));
        float mom = (t_f - 1.0) / nt;
        z_f[0] = lo; s_f[0] = lo;
        z_f[32] = hi; s_f[32] = hi;
        for (int i = 0; i < 31; ++i) {
            float nxv = clamp(iso_mid[i], lo, hi);
            z_f[i + 1] = nxv + mom * (nxv - s_f[i + 1]);
            s_f[i + 1] = nxv;
        }
        t_f = nt;
    }

    for (int r = 0; r < 33; ++r) {
        float hs = 0.0;
        for (int d = 0; d < 9; ++d) hs += hk[d] * s_f[clamp(r + d - 4, 0, 32)];
        tmp_h[r] = y[r] - hs;
        grad[r] = 0.0;
    }
    for (int r = 0; r < 33; ++r) {
        float rv = tmp_h[r];
        for (int d = 0; d < 9; ++d) grad[clamp(r + d - 4, 0, 32)] += hk[d] * rv;
    }
    float t_val = 0.0;
    for (int i = 0; i < 33; ++i) t_val += grad[i] * grad[i];
    float sig_mod = 0.006 * span;
    float var_ref = sig_y * sig_y + sig_mod * sig_mod;
    float e0 = var_ref * (33.0 * h2_sum);
    float sd0 = var_ref * sqrt(66.0 * ck2_sum);
    float alpha_bg = (t_val > e0 + 2.6 * sd0)
        ? clamp((t_val - e0 - 2.6 * sd0) / max(1e-12, t_val - e0), 0.0, 1.0)
        : 0.0;

    float bg_16 = 0.0;
    if (alpha_bg > 0.0) {
        float mu_bg = max(0.08, 12.0 * lam) / max(0.05, alpha_bg);
        const float norm_b = 0.24618298;
        for (int m = 1; m < 4; m += 2) {
            float wm = 3.14159265 * float(m + 1) * (1.0 / 33.0);
            float proj_m = 0.0;
            for (int i = 0; i < 33; ++i) proj_m += norm_b * cos(wm * (float(i) + 0.5)) * tmp_h[i];
            float gm = exp(-0.5 * sig_eff * sig_eff * wm * wm);
            float cm = 2.0 - 2.0 * cos(wm);
            float theta_m = (gm * proj_m) / (gm * gm + mu_bg * cm * cm + 1.0e-4);
            bg_16 += norm_b * ((m == 1) ? -1.0 : 1.0) * theta_m;
        }
    }
    float w_h = alpha_bg * alpha_bg * (3.0 - 2.0 * alpha_bg);
    float u_center = sign_f * (s_f[16] + w_h * bg_16);
    out_g_qual = g_qual;
    return pc.str * (u_center - y_in[16]);
}

void main() {
    int tid = int(gl_LocalInvocationIndex);
    int wgx = int(gl_WorkGroupID.x), wgy = int(gl_WorkGroupID.y);
    int gx = wgx * 16 + int(gl_LocalInvocationID.x);
    int gy = wgy * 16 + int(gl_LocalInvocationID.y);

    if (tid == 0) {
        int tr0 = clamp((wgy * 16) / 32, 0, pc.nr_band - 1);
        int tr1 = clamp((min(pc.band_h - 1, wgy * 16 + 15)) / 32 + 1, 0, pc.nr_band - 1);
        int tc0 = clamp((wgx * 16) / 32, 0, pc.nc - 1);
        int tc1 = clamp((min(pc.W - 1, wgx * 16 + 15)) / 32 + 1, 0, pc.nc - 1);
        uint aa = 0u;
        for (int tr = tr0; tr <= tr1; ++tr) {
            for (int tc = tc0; tc <= tc1; ++tc) {
                if (tile_act[tr * pc.nc + tc] > 1e-4) aa = 1u;
            }
        }
        s_any_act = aa;
    }
    barrier();

    if (s_any_act == 0u) {
        if (gx < pc.W && gy < pc.band_h) {
            int in_off = ((pc.band_y0 + gy - pc.in_y0) * pc.W + gx) * 3;
            int out_off = (gy * pc.W + gx) * 3;
            rgb_dec[out_off + 0] = rgb_in[in_off + 0];
            rgb_dec[out_off + 1] = rgb_in[in_off + 1];
            rgb_dec[out_off + 2] = rgb_in[in_off + 2];
        }
        if (tid == 0) {
            int wgi = (wgy * pc.wg_x + wgx) * 2;
            wg_stats[wgi + 0] = 0.0;
            wg_stats[wgi + 1] = 0.0;
        }
        return;
    }

    float wb_r_eff = max(1e-4, pc.wb_r);
    float wb_b_eff = max(1e-4, pc.wb_b);
    float wb3[3] = float[3](wb_r_eff, 1.0, wb_b_eff);
    float inv_wb3[3] = float[3](1.0 / wb_r_eff, 1.0, 1.0 / wb_b_eff);

    int wx_base = wgx * 16, wy_base = wgy * 16;
    for (int idx = tid; idx < 400; idx += 256) {
        int sy = idx / 20, sx = idx % 20;
        int ny_g = pc.band_y0 + wy_base + sy - 2;
        if (pc.H <= 1) ny_g = 0;
        else {
            while (ny_g < 0 || ny_g >= pc.H) {
                if (ny_g < 0) ny_g = -ny_g;
                if (ny_g >= pc.H) ny_g = 2 * pc.H - 2 - ny_g;
            }
        }
        int nx_g = wx_base + sx - 2;
        if (pc.W <= 1) nx_g = 0;
        else {
            while (nx_g < 0 || nx_g >= pc.W) {
                if (nx_g < 0) nx_g = -nx_g;
                if (nx_g >= pc.W) nx_g = 2 * pc.W - 2 - nx_g;
            }
        }
        int in_off = (clamp(ny_g - pc.in_y0, 0, pc.in_h - 1) * pc.W + nx_g) * 3;
        sb0[sy][sx] = rgb_in[in_off + 0];
        sb1[sy][sx] = rgb_in[in_off + 1];
        sb2[sy][sx] = rgb_in[in_off + 2];
    }
    barrier();

    float pix_rms = 0.0, pix_chg = 0.0;
    if (gx < pc.W && gy < pc.band_h) {
        int qy = gy / 32, qx = gx / 32;
        int qy1 = min(pc.nr_band - 1, qy + 1), qx1 = min(pc.nc - 1, qx + 1);
        bool px_act = (tile_act[qy * pc.nc + qx] > 1e-4) ||
                      (tile_act[qy * pc.nc + qx1] > 1e-4) ||
                      (tile_act[qy1 * pc.nc + qx] > 1e-4) ||
                      (tile_act[qy1 * pc.nc + qx1] > 1e-4);
        int sy = int(gl_LocalInvocationID.y) + 2;
        int sx = int(gl_LocalInvocationID.x) + 2;
        float o_arr[3] = float[3](sb0[sy][sx], sb1[sy][sx], sb2[sy][sx]);
        int out_off = (gy * pc.W + gx) * 3;

        if (!px_act) {
            rgb_dec[out_off + 0] = o_arr[0];
            rgb_dec[out_off + 1] = o_arr[1];
            rgb_dec[out_off + 2] = o_arr[2];
        } else {
            float d_arr[3] = float[3](rgb_dec[out_off + 0], rgb_dec[out_off + 1], rgb_dec[out_off + 2]);
            if (pc.is_astro == 0 && pc.psf_sigma_tile >= 0.40 && pc.H >= 36 && pc.W >= 36) {
                float y_c0 = 0.25 * (o_arr[0] * wb_r_eff + 2.0 * o_arr[1] + o_arr[2] * wb_b_eff);
                float y_l = 0.25 * (sb0[sy][sx - 1] * wb_r_eff + 2.0 * sb1[sy][sx - 1] + sb2[sy][sx - 1] * wb_b_eff);
                float y_r = 0.25 * (sb0[sy][sx + 1] * wb_r_eff + 2.0 * sb1[sy][sx + 1] + sb2[sy][sx + 1] * wb_b_eff);
                float y_u = 0.25 * (sb0[sy - 1][sx] * wb_r_eff + 2.0 * sb1[sy - 1][sx] + sb2[sy - 1][sx] * wb_b_eff);
                float y_d = 0.25 * (sb0[sy + 1][sx] * wb_r_eff + 2.0 * sb1[sy + 1][sx] + sb2[sy + 1][sx] * wb_b_eff);
                float y_ul = 0.25 * (sb0[sy - 1][sx - 1] * wb_r_eff + 2.0 * sb1[sy - 1][sx - 1] + sb2[sy - 1][sx - 1] * wb_b_eff);
                float y_ur = 0.25 * (sb0[sy - 1][sx + 1] * wb_r_eff + 2.0 * sb1[sy - 1][sx + 1] + sb2[sy - 1][sx + 1] * wb_b_eff);
                float y_dl = 0.25 * (sb0[sy + 1][sx - 1] * wb_r_eff + 2.0 * sb1[sy + 1][sx - 1] + sb2[sy + 1][sx - 1] * wb_b_eff);
                float y_dr = 0.25 * (sb0[sy + 1][sx + 1] * wb_r_eff + 2.0 * sb1[sy + 1][sx + 1] + sb2[sy + 1][sx + 1] * wb_b_eff);
                float gx_y = 0.5 * (y_r - y_l), gy_y = 0.5 * (y_d - y_u);
                float hxx = 0.5 * (y_r - 2.0 * y_c0 + y_l);
                float hyy = 0.5 * (y_d - 2.0 * y_c0 + y_u);
                float hxy = 0.125 * (y_dr - y_dl - y_ur + y_ul);
                float txx = gx_y * gx_y + hxx * hxx + hxy * hxy;
                float txy = gx_y * gy_y + (hxx + hyy) * hxy;
                float tyy = gy_y * gy_y + hxy * hxy + hyy * hyy;
                float df_t = txx - tyy;
                float disc_t = sqrt(max(0.0, df_t * df_t + 4.0 * txy * txy));
                float feat2 = 0.5 * (txx + tyy + disc_t);
                float yp = max(0.0, y_c0);
                float var_y = max(1e-12, (pc.rv + yp * (pc.sh + pc.quad * yp)) * 0.375);
                float g2_thr = max(25.0 * var_y, 1e-4 * yp * yp + 1e-12);
                if (feat2 > g2_thr) {
                    float vx_t = (df_t >= 0.0) ? (df_t + disc_t) : (2.0 * txy);
                    float vy_t = (df_t >= 0.0) ? (2.0 * txy) : (disc_t - df_t);
                    float inv_gn = 1.0 / sqrt(max(1e-20, vx_t * vx_t + vy_t * vy_t));
                    float nx = vx_t * inv_gn, ny = vy_t * inv_gn;
                    int gy_g = pc.band_y0 + gy;
                    float y_ray[33];
                    for (int kr = 0; kr < 33; ++kr) {
                        float tr_s = float(kr - 16);
                        y_ray[kr] = sample_lum_in(gy_g, gx, tr_s * ny, tr_s * nx, wb_r_eff, wb_b_eff);
                    }
                    float g_qual_b2 = 0.0;
                    float dy_cert = stage_b2_ray_delta(y_ray, sqrt(var_y), g_qual_b2);
                    if (g_qual_b2 > 0.0) {
                        float t_g2 = clamp((feat2 - g2_thr) / g2_thr, 0.0, 1.0);
                        float w_b2 = min(0.95, 0.38 * g_qual_b2) * (t_g2 * t_g2 * (3.0 - 2.0 * t_g2));
                        float dy_w = 0.25 * ((d_arr[0] - o_arr[0]) * wb_r_eff + 2.0 * (d_arr[1] - o_arr[1]) + (d_arr[2] - o_arr[2]) * wb_b_eff);
                        float adj_wb = w_b2 * (dy_cert - dy_w);
                        d_arr[0] += adj_wb * inv_wb3[0];
                        d_arr[1] += adj_wb;
                        d_arr[2] += adj_wb * inv_wb3[2];
                    }
                }
            }
            float g_focus = 1.0;
            if (pc.has_focus != 0) {
                float fy_c = clamp((float(pc.band_y0 + gy) + 0.5) * (float(pc.focus_h) / float(pc.H)) - 0.5, 0.0, float(pc.focus_h - 1));
                float fx_c = clamp((float(gx) + 0.5) * (float(pc.focus_w) / float(pc.W)) - 0.5, 0.0, float(pc.focus_w - 1));
                int fy0 = int(fy_c), fx0 = int(fx_c);
                int fy1 = min(pc.focus_h - 1, fy0 + 1), fx1 = min(pc.focus_w - 1, fx0 + 1);
                float fyt = fy_c - float(fy0), fxt = fx_c - float(fx0);
                float fv = mix(mix(focus_half[fy0 * pc.focus_w + fx0], focus_half[fy0 * pc.focus_w + fx1], fxt),
                               mix(focus_half[fy1 * pc.focus_w + fx0], focus_half[fy1 * pc.focus_w + fx1], fxt), fyt);
                g_focus = clamp((fv - 0.02) / 0.12, 0.0, 1.0);
            }
            float t_hl = 1.0;
            if (pc.sat0 < 1.0e5) {
                float pk = max(o_arr[1], max(o_arr[0] * wb_r_eff, o_arr[2] * wb_b_eff));
                if (pk > 0.88 * pc.sat0) {
                    float th = clamp((pk - 0.88 * pc.sat0) / max(1e-5, 0.10 * pc.sat0), 0.0, 1.0);
                    t_hl = 1.0 - th * th * (3.0 - 2.0 * th);
                }
            }

            float hl_mul = t_hl * t_hl;
            float delta_wb[3], lo_wb[3], hi_wb[3], sig_wb[3];
            for (int k = 0; k < 3; ++k) {
                float wbk = wb3[k];
                float vc = o_arr[k];
                float v0_wb = vc * wbk;
                vec2 pv0 = eval_prom_ch_r12(k, wbk, sy, sx);
                float gx_d = 0.5 * (read_sb(k, sy, sx + 1) - read_sb(k, sy, sx - 1)) * wbk;
                float gy_d = 0.5 * (read_sb(k, sy + 1, sx) - read_sb(k, sy - 1, sx)) * wbk;
                float lx_d = 0.5 * (read_sb(k, sy, sx + 1) - 2.0 * vc + read_sb(k, sy, sx - 1)) * wbk;
                float ly_d = 0.5 * (read_sb(k, sy + 1, sx) - 2.0 * vc + read_sb(k, sy - 1, sx)) * wbk;
                float energy_wb = gx_d * gx_d + gy_d * gy_d + 0.5 * (lx_d * lx_d + ly_d * ly_d + pv0.x * pv0.x + pv0.y * pv0.y);
                float vp = max(0.0, v0_wb);
                float var_wb = max(1e-12, pc.rv + vp * (pc.sh + pc.quad * vp));
                float gate_k = g_focus * (max(0.0, energy_wb - 2.4 * var_wb) / (energy_wb + 5.5 * var_wb + 1e-12));
                float sig_k = sqrt(var_wb);
                float sig_dk = max(1.2247449 * sig_k, 1e-4 * max(1e-3, abs(v0_wb)));
                sig_wb[k] = sig_k;

                float mn3 = v0_wb, mx3 = v0_wb, nb_p = 0.0, nb_v = 0.0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dy == 0 && dx == 0) continue;
                        float nv_wb = read_sb(k, sy + dy, sx + dx) * wbk;
                        mn3 = min(mn3, nv_wb);
                        mx3 = max(mx3, nv_wb);
                        vec2 pvn = eval_prom_ch(k, wbk, sy + dy, sx + dx);
                        nb_p = max(nb_p, pvn.x);
                        nb_v = max(nb_v, pvn.y);
                    }
                }
                float w_pk = sstep_c1(1.8 * sig_dk, 3.0 * sig_dk, pv0.x) * (1.0 - sstep_c1(1.0 * sig_dk, 2.0 * sig_dk, pv0.y));
                float w_vl = sstep_c1(1.8 * sig_dk, 3.0 * sig_dk, pv0.y) * (1.0 - sstep_c1(1.0 * sig_dk, 2.0 * sig_dk, pv0.x));
                float w_nb_p = sstep_c1(2.2 * sig_dk, 3.6 * sig_dk, nb_p) * (1.0 - sstep_c1(1.8 * sig_dk, 3.0 * sig_dk, pv0.y));
                float w_nb_v = sstep_c1(2.2 * sig_dk, 3.6 * sig_dk, nb_v) * (1.0 - sstep_c1(1.8 * sig_dk, 3.0 * sig_dk, pv0.x));
                float w_nb_any = w_nb_p + w_nb_v - w_nb_p * w_nb_v;
                float lk_base = (1.0 - w_nb_v) * (mn3 - v0_wb) - (1.0 - 0.85 * w_nb_any) * 0.5 * sig_k;
                float hk_base = (1.0 - w_nb_p) * (mx3 - v0_wb) + (1.0 - 0.85 * w_nb_any) * 0.5 * sig_k;
                float hk_pk = 1.65 * pv0.x + 1.5 * sig_k;
                float lk_vl = -min(1.65 * pv0.y, max(0.0, v0_wb)) - 1.5 * sig_k;
                float w_sum = max(1.0, w_pk + w_vl);
                float a_pk = w_pk / w_sum, a_vl = w_vl / w_sum;
                float a_bs = max(0.0, 1.0 - a_pk - a_vl);
                float lk = a_bs * lk_base + a_vl * lk_vl;
                float hk = a_bs * hk_base + a_pk * hk_pk;
                lo_wb[k] = lk;
                hi_wb[k] = hk;
                delta_wb[k] = clamp(gate_k * hl_mul * ((d_arr[k] - vc) * wbk), lk, hk);
            }

            float mr = 0.0, mg = 0.0, mb = 0.0, mn3_y = 1e30, mx3_y = -1e30;
            float p_rw[9], p_gw[9], p_bw[9];
            int p_idx = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    float rw = sb0[sy + dy][sx + dx] * wb3[0];
                    float gw = sb1[sy + dy][sx + dx];
                    float bw = sb2[sy + dy][sx + dx] * wb3[2];
                    float yw = 0.25 * (rw + 2.0 * gw + bw);
                    p_rw[p_idx] = rw; p_gw[p_idx] = gw; p_bw[p_idx] = bw; ++p_idx;
                    mr += rw; mg += gw; mb += bw;
                    mn3_y = min(mn3_y, yw);
                    mx3_y = max(mx3_y, yw);
                }
            }
            const float inv9 = 1.0 / 9.0;
            mr *= inv9; mg *= inv9; mb *= inv9;
            float vr = 0.0, vg = 0.0, vb = 0.0, crg = 0.0, cbg = 0.0;
            for (int q = 0; q < 9; ++q) {
                float drq = p_rw[q] - mr, dgq = p_gw[q] - mg, dbq = p_bw[q] - mb;
                vr += drq * drq; vg += dgq * dgq; vb += dbq * dbq;
                crg += drq * dgq; cbg += dbq * dgq;
            }
            vr *= inv9; vg *= inv9; vb *= inv9; crg *= inv9; cbg *= inv9;
            float var_g_nse = sig_wb[1] * sig_wb[1];
            float corr_min = min(crg, cbg) / max(1e-12, vg);
            float ratio_max = max(vr, vb) / max(1e-12, vg);
            float w_neut_edge = clamp((corr_min - 0.50) * 4.0, 0.0, 1.0) *
                                clamp((2.20 - ratio_max) * (1.0 / 0.60), 0.0, 1.0);
            float base_v = vg + var_g_nse;
            float w_neut_flat = clamp((3.5 * base_v - max(vr, vb)) / max(1e-12, 1.5 * base_v), 0.0, 1.0);
            float t_vg = sstep_c1(1.8 * var_g_nse, 3.6 * var_g_nse, vg);
            float w_neut = w_neut_flat + t_vg * (w_neut_edge - w_neut_flat);
            if (w_neut > 1e-5) {
                float c_lim = (0.08 * max(0.0, mx3_y - mn3_y) + 0.75 * sig_wb[1]) * hl_mul;
                float dcr_n = clamp(delta_wb[0] - delta_wb[1], -c_lim, c_lim);
                float dcb_n = clamp(delta_wb[2] - delta_wb[1], -c_lim, c_lim);
                float dr_n = (lo_wb[0] <= hi_wb[0]) ? clamp(delta_wb[1] + dcr_n, lo_wb[0], hi_wb[0]) : delta_wb[0];
                float db_n = (lo_wb[2] <= hi_wb[2]) ? clamp(delta_wb[1] + dcb_n, lo_wb[2], hi_wb[2]) : delta_wb[2];
                delta_wb[0] += w_neut * (dr_n - delta_wb[0]);
                delta_wb[2] += w_neut * (db_n - delta_wb[2]);
            }

            float dr_v = delta_wb[0] * inv_wb3[0];
            float dg_v = delta_wb[1];
            float db_v = delta_wb[2] * inv_wb3[2];
            rgb_dec[out_off + 0] = o_arr[0] + dr_v;
            rgb_dec[out_off + 1] = o_arr[1] + dg_v;
            rgb_dec[out_off + 2] = o_arr[2] + db_v;
            pix_rms = dr_v * dr_v + dg_v * dg_v + db_v * db_v;
            if (dr_v != 0.0) pix_chg += 1.0;
            if (dg_v != 0.0) pix_chg += 1.0;
            if (db_v != 0.0) pix_chg += 1.0;
        }
    }
    s_rms[tid] = pix_rms;
    s_chg[tid] = pix_chg;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_rms[tid] += s_rms[tid + stride];
            s_chg[tid] += s_chg[tid + stride];
        }
        barrier();
    }
    if (tid == 0) {
        int wgi = (wgy * pc.wg_x + wgx) * 2;
        wg_stats[wgi + 0] = s_rms[0];
        wg_stats[wgi + 1] = s_chg[0];
    }
}
"""

GC2S_COMMON = COMMON + r"""
float gc2s_psd2x2_quad_inv(float s_rr, float s_rb, float s_bb, float rank_rel,
                           float ax, float ay, float bx, float by) {
    float a = max(0.0, s_rr);
    float c = max(0.0, s_bb);
    float tr = a + c;
    if (tr <= 1e-30) return 0.0;
    float diff = a - c;
    float disc = sqrt(diff * diff + 4.0 * s_rb * s_rb);
    float lam1 = 0.5 * (tr + disc);
    if (lam1 <= 1e-30) return 0.0;
    float lam2 = max(0.0, 0.5 * (tr - disc));
    float u1x = 1.0, u1y = 0.0;
    if (abs(s_rb) > 1e-12 * lam1) {
        float rx = (a >= c) ? (0.5 * (diff + disc)) : s_rb;
        float ry = (a >= c) ? s_rb : (0.5 * (-diff + disc));
        float inv_n = 1.0 / sqrt(rx * rx + ry * ry);
        u1x = rx * inv_n; u1y = ry * inv_n;
    } else if (c > a) {
        u1x = 0.0; u1y = 1.0;
    }
    float u2x = -u1y, u2y = u1x;
    float q = ((u1x * ax + u1y * ay) * (u1x * bx + u1y * by)) / lam1;
    if (lam2 > rank_rel * lam1) {
        q += ((u2x * ax + u2y * ay) * (u2x * bx + u2y * by)) / lam2;
    }
    return q;
}
"""

_GC2S_FINE_HEAD = GC2S_COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { uint dR_pilA[]; };
layout(set = 0, binding = 1) readonly buffer B1 { uint dB_pilB[]; };
layout(set = 0, binding = 2) readonly buffer B2 { float g0_1x[]; };
layout(set = 0, binding = 3) readonly buffer B3 { vec4 guide_half[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { uint gc_fine_out[]; };

layout(push_constant) uniform PC {
    int H1, W1, Hh, Wh;
    float wb_r2_eta, wb_b2_eta, var_g_rel, var_gm_rel;
    float cov_g_gm_rel, sqrt_fa_fb, tau_luma_hard, lum_barrier_inv2s2;
    float sdelta_scale, hub1, hub2, rank_rel;
} pc;
"""
_GC2S_LOCAL_C00 = r"""
vec3 local_c00(int y1, int x1) {
    float br = 1.0, bb = 1.0, vloc = 0.0;
    if (pc.Hh <= 1 && pc.Wh <= 1) {
        vec4 g = guide_half[0];
        br = g.y; bb = g.z; vloc = max(0.0, g.w);
    } else {
        float yh = clamp((float(y1) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Hh - 1)));
        float xh = clamp((float(x1) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Wh - 1)));
        int r0 = min(int(floor(yh)), max(0, pc.Hh - 2));
        int r1 = min(r0 + 1, max(0, pc.Hh - 1));
        int c0 = min(int(floor(xh)), max(0, pc.Wh - 2));
        int c1 = min(c0 + 1, max(0, pc.Wh - 1));
        float fy = yh - float(r0), fx = xh - float(c0);
        vec4 g00 = guide_half[r0 * pc.Wh + c0], g01 = guide_half[r0 * pc.Wh + c1];
        vec4 g10 = guide_half[r1 * pc.Wh + c0], g11 = guide_half[r1 * pc.Wh + c1];
        vec4 gm = mix(mix(g00, g01, fx), mix(g10, g11, fx), fy);
        br = gm.y; bb = gm.z; vloc = max(0.0, gm.w);
    }
    float hr0 = br, hr1 = 1.0 - br;
    float hb0 = bb, hb1 = 1.0 - bb;
    float c_gg   = vloc * (hr0 * hb0 * pc.var_g_rel + (hr0 * hb1 + hr1 * hb0) * pc.cov_g_gm_rel + hr1 * hb1 * pc.var_gm_rel);
    float c_rr_g = vloc * (hr0 * hr0 * pc.var_g_rel + 2.0 * hr0 * hr1 * pc.cov_g_gm_rel + hr1 * hr1 * pc.var_gm_rel);
    float c_bb_g = vloc * (hb0 * hb0 * pc.var_g_rel + 2.0 * hb0 * hb1 * pc.cov_g_gm_rel + hb1 * hb1 * pc.var_gm_rel);
    return vec3(vloc * pc.wb_r2_eta + c_rr_g, c_gg, vloc * pc.wb_b2_eta + c_bb_g);
}
"""
SHADERS["k_gc2s_fine_init"] = _GC2S_FINE_HEAD + _GC2S_LOCAL_C00 + r"""
float eval_face(int y0, int x0, int y1, int x1, int n_1x) {
    int i0 = y0 * pc.W1 + x0, i1 = y1 * pc.W1 + x1;
    float dg = g0_1x[i0] - g0_1x[i1];
    if (abs(dg) >= pc.tau_luma_hard) return 0.0;
    vec2 krb = unpackHalf2x16(floatBitsToUint(pc.hub1));
    vec3 c0 = local_c00(y0, x0);
    vec3 c1 = local_c00(y1, x1);
    vec3 sd = pc.sdelta_scale * 0.5 * (c0 + c1);
    float dr0 = uintBitsToFloat(dR_pilA[i0]), dr1 = uintBitsToFloat(dR_pilA[i1]);
    float db0 = uintBitsToFloat(dB_pilB[i0]), db1 = uintBitsToFloat(dB_pilB[i1]);
    if (sd.x + sd.z <= 1e-30) {
        float dr = (dr0 - dr1) - krb.x * dg, db = (db0 - db1) - krb.y * dg;
        return (dr * dr + db * db <= 1e-24) ? 1.0 : 0.0;
    }
    float wg = exp(-dg * dg * pc.lum_barrier_inv2s2);
    if (pc.sqrt_fa_fb > 0.0) {
        uint ua0 = dR_pilA[n_1x + i0], ub0 = dB_pilB[n_1x + i0];
        uint ua1 = dR_pilA[n_1x + i1], ub1 = dB_pilB[n_1x + i1];
        bool ok_2f = ((ua0 & 0x7C00u) != 0x7C00u) && (((ua0 >> 16) & 0x7C00u) != 0x7C00u) &&
                     ((ub0 & 0x7C00u) != 0x7C00u) && (((ub0 >> 16) & 0x7C00u) != 0x7C00u) &&
                     ((ua1 & 0x7C00u) != 0x7C00u) && (((ua1 >> 16) & 0x7C00u) != 0x7C00u) &&
                     ((ub1 & 0x7C00u) != 0x7C00u) && (((ub1 >> 16) & 0x7C00u) != 0x7C00u);
        if (ok_2f) {
            vec2 pa0 = unpackHalf2x16(ua0), pb0 = unpackHalf2x16(ub0);
            vec2 pa1 = unpackHalf2x16(ua1), pb1 = unpackHalf2x16(ub1);
            vec2 da = (pa0 - pa1) - krb * dg, dbv = (pb0 - pb1) - krb * dg;
            float T = pc.sqrt_fa_fb * gc2s_psd2x2_quad_inv(sd.x, sd.y, sd.z, pc.rank_rel, da.x, da.y, dbv.x, dbv.y);
            if (T >= 4.6051702) return 0.0;
            float ts = clamp((T - 1.5) * (1.0 / (4.6051702 - 1.5)), 0.0, 1.0);
            return (1.0 - ts * ts * (3.0 - 2.0 * ts)) * wg;
        }
    }
    float dr = (dr0 - dr1) - krb.x * dg, db = (db0 - db1) - krb.y * dg;
    float q = 0.5 * gc2s_psd2x2_quad_inv(sd.x, sd.y, sd.z, pc.rank_rel, dr, db, dr, db);
    if (q >= 5.2983174) return 0.0;
    float ts = clamp((q - 1.8) * (1.0 / (5.2983174 - 1.8)), 0.0, 1.0);
    return (1.0 - ts * ts * (3.0 - 2.0 * ts)) * wg;
}

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= pc.W1 || y >= pc.H1) return;
    int n_1x = pc.H1 * pc.W1;
    int i = y * pc.W1 + x;
    vec2 krb = unpackHalf2x16(floatBitsToUint(pc.hub1));

    float ce   = (x + 1 < pc.W1) ? eval_face(y, x, y, x + 1, n_1x) : 0.0;
    float cs   = (y + 1 < pc.H1) ? eval_face(y, x, y + 1, x, n_1x) : 0.0;
    float cw_f = (x - 1 >= 0)    ? eval_face(y, x - 1, y, x, n_1x) : 0.0;
    float cn   = (y - 1 >= 0)    ? eval_face(y - 1, x, y, x, n_1x) : 0.0;
    gc_fine_out[i] = packHalf2x16(vec2(ce, cs));

    vec3 c0 = local_c00(y, x);
    vec3 sd = pc.sdelta_scale * c0;
    float gi = g0_1x[i];
    float dr0 = uintBitsToFloat(dR_pilA[i]) - krb.x * gi, db0 = uintBitsToFloat(dB_pilB[i]) - krb.y * gi;
    float acc_w = 0.20, acc_r = 0.20 * dr0, acc_b = 0.20 * db0;

    if (sd.x + sd.z > 1e-30) {
        int nys[8] = int[8](y, y, y + 1, y - 1, y - 1, y - 1, y + 1, y + 1);
        int nxs[8] = int[8](x + 1, x - 1, x, x, x - 1, x + 1, x - 1, x + 1);
        float kws[8] = float[8](0.125 * ce, 0.125 * cw_f, 0.125 * cs, 0.125 * cn, 0.0, 0.0, 0.0, 0.0);
        if (y - 1 >= 0 && x - 1 >= 0) {
            float p1 = min(cw_f, eval_face(y - 1, x - 1, y, x - 1, n_1x));
            float p2 = min(cn,   eval_face(y - 1, x - 1, y - 1, x, n_1x));
            kws[4] = 0.075 * max(p1, p2);
        }
        if (y - 1 >= 0 && x + 1 < pc.W1) {
            float p1 = min(ce, eval_face(y - 1, x + 1, y, x + 1, n_1x));
            float p2 = min(cn, eval_face(y - 1, x, y - 1, x + 1, n_1x));
            kws[5] = 0.075 * max(p1, p2);
        }
        if (y + 1 < pc.H1 && x - 1 >= 0) {
            float p1 = min(cw_f, eval_face(y, x - 1, y + 1, x - 1, n_1x));
            float p2 = min(cs,   eval_face(y + 1, x - 1, y + 1, x, n_1x));
            kws[6] = 0.075 * max(p1, p2);
        }
        if (y + 1 < pc.H1 && x + 1 < pc.W1) {
            float p1 = min(ce, eval_face(y, x + 1, y + 1, x + 1, n_1x));
            float p2 = min(cs, eval_face(y + 1, x, y + 1, x + 1, n_1x));
            kws[7] = 0.075 * max(p1, p2);
        }
        for (int k = 0; k < 8; ++k) {
            if (kws[k] <= 0.0 || nys[k] < 0 || nys[k] >= pc.H1 || nxs[k] < 0 || nxs[k] >= pc.W1) continue;
            int ni = nys[k] * pc.W1 + nxs[k];
            float gn = g0_1x[ni];
            float r_n = uintBitsToFloat(dR_pilA[ni]) - krb.x * gn, b_n = uintBitsToFloat(dB_pilB[ni]) - krb.y * gn;
            float dr = r_n - dr0, db = b_n - db0;
            float m2 = max(0.0, gc2s_psd2x2_quad_inv(sd.x, sd.y, sd.z, pc.rank_rel, dr, db, dr, db));
            float hub = (m2 > pc.hub2 * pc.hub2) ? (pc.hub2 / sqrt(m2)) : 1.0;
            float wn = kws[k] * hub;
            acc_w += wn; acc_r += wn * r_n; acc_b += wn * b_n;
        }
    }
    float iw = 1.0 / max(1e-20, acc_w);
    gc_fine_out[n_1x + i] = packHalf2x16(vec2(acc_r * iw, acc_b * iw));
}
"""

SHADERS["k_gc2s_restrict"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer B0 { uint gc_fine[]; };
layout(set = 0, binding = 1) readonly buffer B1 { float g0_1x[]; };
layout(set = 0, binding = 2) buffer B2 { uvec4 gc_cells[]; };
layout(set = 0, binding = 3) buffer B3 { uint gc_topo[]; };

layout(push_constant) uniform PC {
    int lv, mode, ch, cw;
    int ph, pw, c_off, p_off;
    float open_thr, pad0, pad1, pad2;
} pc;

void main() {
    int px = int(gl_GlobalInvocationID.x);
    int py = int(gl_GlobalInvocationID.y);
    if (px >= pc.pw || py >= pc.ph) return;
    int n_1x = pc.ch * pc.cw;

    if (pc.mode == 0) {
        float cdr[8], cdb[8], cw_a[8], cg_a[8], ex_dr[8], ex_db[8];
        uint e_sub[4], s_sub[4];
        for (int i = 0; i < 8; ++i) { cdr[i] = 0.0; cdb[i] = 0.0; cw_a[i] = 0.0; cg_a[i] = 0.0; }
        for (int q = 0; q < 4; ++q) { e_sub[q] = 0u; s_sub[q] = 0u; }

        for (int q = 0; q < 4; ++q) {
            int cy = 2 * py + (q >> 1), cx = 2 * px + (q & 1);
            if (cy >= pc.ch || cx >= pc.cw) continue;
            int ci = cy * pc.cw + cx;
            if (pc.lv == 0) {
                vec2 rb = unpackHalf2x16(gc_fine[n_1x + ci]);
                cdr[2 * q] = rb.x; cdb[2 * q] = rb.y; cw_a[2 * q] = 1.0; cg_a[2 * q] = g0_1x[ci];
                vec2 es = unpackHalf2x16(gc_fine[ci]);
                e_sub[q] = (es.x > pc.open_thr) ? 1u : 0u;
                s_sub[q] = (es.y > pc.open_thr) ? 1u : 0u;
            } else {
                uvec4 u = gc_cells[pc.c_off + ci];
                vec2 rb0 = unpackHalf2x16(u.x), wg0 = unpackHalf2x16(u.y);
                vec2 rb1 = unpackHalf2x16(u.z), wg1 = unpackHalf2x16(u.w);
                cdr[2 * q + 0] = rb0.x; cdb[2 * q + 0] = rb0.y; cw_a[2 * q + 0] = wg0.x; cg_a[2 * q + 0] = wg0.y;
                cdr[2 * q + 1] = rb1.x; cdb[2 * q + 1] = rb1.y; cw_a[2 * q + 1] = wg1.x; cg_a[2 * q + 1] = wg1.y;
                uint ct = gc_topo[pc.c_off + ci];
                e_sub[q] = (ct >> 16) & 0xFu;
                s_sub[q] = (ct >> 20) & 0xFu;
            }
        }

        int dad[8] = int[8](0, 1, 2, 3, 4, 5, 6, 7);
        int qa_arr[4] = int[4](0, 2, 0, 1);
        int qb_arr[4] = int[4](1, 3, 2, 3);
        uint m_arr[4] = uint[4](e_sub[0], e_sub[2], s_sub[0], s_sub[1]);
        for (int p = 0; p < 4; ++p) {
            for (int sa = 0; sa < 2; ++sa) {
                for (int sb = 0; sb < 2; ++sb) {
                    if ((m_arr[p] & (1u << uint(sa * 2 + sb))) != 0u) {
                        int a = 2 * qa_arr[p] + sa, b = 2 * qb_arr[p] + sb;
                        if (cw_a[a] > 0.0 && cw_a[b] > 0.0) {
                            int ra = a; while (dad[ra] != ra) ra = dad[ra];
                            int rb = b; while (dad[rb] != rb) rb = dad[rb];
                            if (ra != rb) dad[max(ra, rb)] = min(ra, rb);
                        }
                    }
                }
            }
        }

        int roots[8]; float comp_w[8], comp_dr[8], comp_db[8], comp_g[8];
        int lane_comp[8] = int[8](-1, -1, -1, -1, -1, -1, -1, -1);
        int n_comp = 0;
        for (int i = 0; i < 8; ++i) {
            ex_dr[i] = cdr[i]; ex_db[i] = cdb[i];
            if (cw_a[i] <= 0.0) continue;
            int r = i; while (dad[r] != r) r = dad[r];
            int ci = -1;
            for (int k = 0; k < n_comp; ++k) if (roots[k] == r) { ci = k; break; }
            if (ci < 0) {
                ci = n_comp++;
                roots[ci] = r; comp_w[ci] = 0.0; comp_dr[ci] = 0.0; comp_db[ci] = 0.0; comp_g[ci] = 0.0;
            }
            lane_comp[i] = ci;
            comp_w[ci] += cw_a[i];
            comp_dr[ci] += cw_a[i] * cdr[i];
            comp_db[ci] += cw_a[i] * cdb[i];
            comp_g[ci]  += cw_a[i] * cg_a[i];
        }
        for (int k = 0; k < n_comp; ++k) {
            float iw = 1.0 / max(1e-20, comp_w[k]);
            comp_dr[k] *= iw; comp_db[k] *= iw; comp_g[k] *= iw;
        }
        int order[8] = int[8](0, 1, 2, 3, 4, 5, 6, 7);
        for (int i = 0; i < n_comp; ++i) {
            for (int j = i + 1; j < n_comp; ++j) {
                int ci = order[i], cj = order[j];
                if (comp_w[cj] > comp_w[ci] || (comp_w[cj] == comp_w[ci] && roots[cj] < roots[ci])) {
                    order[i] = cj; order[j] = ci;
                }
            }
        }
        int comp_code[8] = int[8](0, 0, 0, 0, 0, 0, 0, 0);
        for (int rk = 0; rk < n_comp; ++rk) comp_code[order[rk]] = (rk == 0) ? 1 : ((rk == 1) ? 2 : 3);

        vec2 prb0 = vec2(0.0), pwg0 = vec2(0.0), prb1 = vec2(0.0), pwg1 = vec2(0.0);
        if (n_comp >= 1) { int c0 = order[0]; prb0 = vec2(comp_dr[c0], comp_db[c0]); pwg0 = vec2(0.25 * comp_w[c0], comp_g[c0]); }
        if (n_comp >= 2) { int c1 = order[1]; prb1 = vec2(comp_dr[c1], comp_db[c1]); pwg1 = vec2(0.25 * comp_w[c1], comp_g[c1]); }
        uint t16 = 0u;
        for (int i = 0; i < 8; ++i) {
            int ci = lane_comp[i];
            uint cd = (ci >= 0) ? uint(comp_code[ci]) : 0u;
            t16 |= (cd << uint(2 * i));
            if (cd == 3u && ci >= 0) { ex_dr[i] = comp_dr[ci]; ex_db[i] = comp_db[ci]; }
        }
        int pi = pc.p_off + py * pc.pw + px;
        gc_cells[pi] = uvec4(packHalf2x16(prb0), packHalf2x16(pwg0), packHalf2x16(prb1), packHalf2x16(pwg1));
        gc_topo[pi] = t16;

        for (int q = 0; q < 4; ++q) {
            int cy = 2 * py + (q >> 1), cx = 2 * px + (q & 1);
            if (cy >= pc.ch || cx >= pc.cw) continue;
            int ci = cy * pc.cw + cx;
            if (pc.lv == 0) {
                if (((t16 >> uint(4 * q)) & 3u) == 3u) {
                    gc_fine[n_1x + ci] = packHalf2x16(vec2(ex_dr[2 * q], ex_db[2 * q]));
                }
            } else {
                uint k0 = (t16 >> uint(4 * q + 0)) & 3u;
                uint k1 = (t16 >> uint(4 * q + 2)) & 3u;
                if (k0 == 3u || k1 == 3u) {
                    uvec4 u = gc_cells[pc.c_off + ci];
                    if (k0 == 3u) u.x = packHalf2x16(vec2(ex_dr[2 * q + 0], ex_db[2 * q + 0]));
                    if (k1 == 3u) u.z = packHalf2x16(vec2(ex_dr[2 * q + 1], ex_db[2 * q + 1]));
                    gc_cells[pc.c_off + ci] = u;
                }
            }
        }
        return;
    }

    int pi = pc.p_off + py * pc.pw + px;
    uint tp = gc_topo[pi] & 0xFFFFu;
    uint emask = 0u, smask = 0u;
    if (px + 1 < pc.pw) {
        uint te = gc_topo[pi + 1] & 0xFFFFu;
        for (int row = 0; row < 2; ++row) {
            int cy = 2 * py + row, cx_l = 2 * px + 1, cx_r = 2 * px + 2;
            if (cy >= pc.ch || cx_r >= pc.cw) continue;
            int ci_l = cy * pc.cw + cx_l;
            uint sub_e = (pc.lv == 0)
                ? ((unpackHalf2x16(gc_fine[ci_l]).x > pc.open_thr) ? 1u : 0u)
                : ((gc_topo[pc.c_off + ci_l] >> 16) & 0xFu);
            int q_l = row * 2 + 1, q_r = row * 2 + 0;
            for (int sl = 0; sl < 2; ++sl) {
                uint kl = (tp >> uint(2 * (2 * q_l + sl))) & 3u;
                if (kl != 1u && kl != 2u) continue;
                for (int sr = 0; sr < 2; ++sr) {
                    if ((sub_e & (1u << uint(sl * 2 + sr))) == 0u) continue;
                    uint kr = (te >> uint(2 * (2 * q_r + sr))) & 3u;
                    if (kr == 1u || kr == 2u) emask |= (1u << ((kl - 1u) * 2u + (kr - 1u)));
                }
            }
        }
    }
    if (py + 1 < pc.ph) {
        uint ts = gc_topo[pi + pc.pw] & 0xFFFFu;
        for (int col = 0; col < 2; ++col) {
            int cx = 2 * px + col, cy_t = 2 * py + 1, cy_b = 2 * py + 2;
            if (cx >= pc.cw || cy_b >= pc.ch) continue;
            int ci_t = cy_t * pc.cw + cx;
            uint sub_s = (pc.lv == 0)
                ? ((unpackHalf2x16(gc_fine[ci_t]).y > pc.open_thr) ? 1u : 0u)
                : ((gc_topo[pc.c_off + ci_t] >> 20) & 0xFu);
            int q_t = 2 + col, q_b = col;
            for (int st_i = 0; st_i < 2; ++st_i) {
                uint kt = (tp >> uint(2 * (2 * q_t + st_i))) & 3u;
                if (kt != 1u && kt != 2u) continue;
                for (int sb_i = 0; sb_i < 2; ++sb_i) {
                    if ((sub_s & (1u << uint(st_i * 2 + sb_i))) == 0u) continue;
                    uint kb = (ts >> uint(2 * (2 * q_b + sb_i))) & 3u;
                    if (kb == 1u || kb == 2u) smask |= (1u << ((kt - 1u) * 2u + (kb - 1u)));
                }
            }
        }
    }
    gc_topo[pi] = tp | (emask << 16) | (smask << 20);
}
"""

SHADERS["k_gc2s_diffuse"] = COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { uvec4 src_cells[]; };
layout(set = 0, binding = 1) readonly buffer B1 { uint topo_buf[]; };
layout(set = 0, binding = 2) writeonly buffer B2 { uvec4 dst_cells[]; };

layout(push_constant) uniform PC {
    int ph, pw, src_off, dst_off;
    int topo_off, pad0;
    float lum_barrier_inv2s2, hub_thr;
} pc;

void main() {
    int px = int(gl_GlobalInvocationID.x);
    int py = int(gl_GlobalInvocationID.y);
    if (px >= pc.pw || py >= pc.ph) return;
    int idx0 = py * pc.pw + px;
    uvec4 u0 = src_cells[pc.src_off + idx0];
    vec2 rb_s[2] = vec2[2](unpackHalf2x16(u0.x), unpackHalf2x16(u0.z));
    vec2 wg_s[2] = vec2[2](unpackHalf2x16(u0.y), unpackHalf2x16(u0.w));
    vec2 out_rb[2] = vec2[2](rb_s[0], rb_s[1]);
    uint t_self = topo_buf[pc.topo_off + idx0];

    int nys[4] = int[4](py, py, py + 1, py - 1);
    int nxs[4] = int[4](px + 1, px - 1, px, px);
    bool firsts[4] = bool[4](true, false, true, false);
    uint masks[4] = uint[4](
        (px + 1 < pc.pw) ? ((t_self >> 16) & 0xFu) : 0u,
        (px - 1 >= 0)    ? ((topo_buf[pc.topo_off + idx0 - 1] >> 16) & 0xFu) : 0u,
        (py + 1 < pc.ph) ? ((t_self >> 20) & 0xFu) : 0u,
        (py - 1 >= 0)    ? ((topo_buf[pc.topo_off + idx0 - pc.pw] >> 20) & 0xFu) : 0u
    );

    for (int s = 0; s < 2; ++s) {
        if (wg_s[s].x <= 0.0) continue;
        float acc_w = wg_s[s].x;
        vec2 acc_rb = wg_s[s].x * rb_s[s];
        for (int d = 0; d < 4; ++d) {
            if (masks[d] == 0u || nys[d] < 0 || nys[d] >= pc.ph || nxs[d] < 0 || nxs[d] >= pc.pw) continue;
            uvec4 un = src_cells[pc.src_off + nys[d] * pc.pw + nxs[d]];
            vec2 nrb[2] = vec2[2](unpackHalf2x16(un.x), unpackHalf2x16(un.z));
            vec2 nwg[2] = vec2[2](unpackHalf2x16(un.y), unpackHalf2x16(un.w));
            for (int ns = 0; ns < 2; ++ns) {
                if (nwg[ns].x <= 0.0) continue;
                uint bit = firsts[d] ? (1u << uint(s * 2 + ns)) : (1u << uint(ns * 2 + s));
                if ((masks[d] & bit) == 0u) continue;
                float dg = nwg[ns].y - wg_s[s].y;
                float wg = exp(-dg * dg * pc.lum_barrier_inv2s2);
                vec2 dd = nrb[ns] - rb_s[s];
                float dmag = length(dd);
                float hub = (dmag > pc.hub_thr && dmag > 1e-12) ? (pc.hub_thr / dmag) : 1.0;
                float wn = 0.5 * nwg[ns].x * wg * hub;
                acc_w += wn;
                acc_rb += wn * nrb[ns];
            }
        }
        out_rb[s] = acc_rb / max(1e-20, acc_w);
    }
    dst_cells[pc.dst_off + idx0] = uvec4(packHalf2x16(out_rb[0]), u0.y,
                                         packHalf2x16(out_rb[1]), u0.w);
}
"""

SHADERS["k_gc2s_prolong"] = GC2S_COMMON + r"""
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer B0 { uint p_cells_u32[]; };
layout(set = 0, binding = 1) readonly buffer B1 { uint p_topo[]; };
layout(set = 0, binding = 2) readonly buffer B2 { vec4 guide_half[]; };
layout(set = 0, binding = 3) buffer B3 { uint child_u32[]; };
layout(set = 0, binding = 4) writeonly buffer B4 { float out_dR[]; };
layout(set = 0, binding = 5) writeonly buffer B5 { float out_dB[]; };

layout(push_constant) uniform PC {
    int lv, ch, cw, ph;
    int pw, Hh, Wh, p_off;
    int topo_p_off, c_off, n_1x;
    float heal_dg;
    float wb_r2_eta, wb_b2_eta, var_g_rel, var_gm_rel;
    float cov_g_gm_rel, gamma_det, shrink_tau, rank_rel;
} pc;

vec3 local_c00(int y1, int x1) {
    float br = 1.0, bb = 1.0, vloc = 0.0;
    if (pc.Hh <= 1 && pc.Wh <= 1) {
        vec4 g = guide_half[0];
        br = g.y; bb = g.z; vloc = max(0.0, g.w);
    } else {
        float yh = clamp((float(y1) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Hh - 1)));
        float xh = clamp((float(x1) + 0.5) * 0.5 - 0.5, 0.0, float(max(0, pc.Wh - 1)));
        int r0 = min(int(floor(yh)), max(0, pc.Hh - 2));
        int r1 = min(r0 + 1, max(0, pc.Hh - 1));
        int c0 = min(int(floor(xh)), max(0, pc.Wh - 2));
        int c1 = min(c0 + 1, max(0, pc.Wh - 1));
        float fy = yh - float(r0), fx = xh - float(c0);
        vec4 g00 = guide_half[r0 * pc.Wh + c0], g01 = guide_half[r0 * pc.Wh + c1];
        vec4 g10 = guide_half[r1 * pc.Wh + c0], g11 = guide_half[r1 * pc.Wh + c1];
        vec4 gm = mix(mix(g00, g01, fx), mix(g10, g11, fx), fy);
        br = gm.y; bb = gm.z; vloc = max(0.0, gm.w);
    }
    float hr0 = br, hr1 = 1.0 - br;
    float hb0 = bb, hb1 = 1.0 - bb;
    float c_gg   = vloc * (hr0 * hb0 * pc.var_g_rel + (hr0 * hb1 + hr1 * hb0) * pc.cov_g_gm_rel + hr1 * hb1 * pc.var_gm_rel);
    float c_rr_g = vloc * (hr0 * hr0 * pc.var_g_rel + 2.0 * hr0 * hr1 * pc.cov_g_gm_rel + hr1 * hr1 * pc.var_gm_rel);
    float c_bb_g = vloc * (hb0 * hb0 * pc.var_g_rel + 2.0 * hb0 * hb1 * pc.cov_g_gm_rel + hb1 * hb1 * pc.var_gm_rel);
    return vec3(vloc * pc.wb_r2_eta + c_rr_g, c_gg, vloc * pc.wb_b2_eta + c_bb_g);
}

bool fetch_open_h(int ry, int x_from, int dir_x, int s_from, out vec2 rb_out, out int s_out) {
    int x_to = x_from + dir_x;
    rb_out = vec2(0.0); s_out = -1;
    if (ry < 0 || ry >= pc.ph || x_to < 0 || x_to >= pc.pw) return false;
    uint mask4 = (dir_x > 0) ? ((p_topo[pc.topo_p_off + ry * pc.pw + x_from] >> 16) & 0xFu)
                             : ((p_topo[pc.topo_p_off + ry * pc.pw + x_to]   >> 16) & 0xFu);
    int b = 4 * (pc.p_off + ry * pc.pw + x_to);
    vec2 nrb[2] = vec2[2](unpackHalf2x16(p_cells_u32[b + 0]), unpackHalf2x16(p_cells_u32[b + 2]));
    float nw[2] = float[2](unpackHalf2x16(p_cells_u32[b + 1]).x, unpackHalf2x16(p_cells_u32[b + 3]).x);
    float sw = 0.0; vec2 srb = vec2(0.0);
    int best_s = -1; float best_w = -1.0;
    for (int ns = 0; ns < 2; ++ns) {
        if (nw[ns] <= 0.0) continue;
        uint bit = (dir_x > 0) ? (1u << uint(s_from * 2 + ns)) : (1u << uint(ns * 2 + s_from));
        if ((mask4 & bit) != 0u) {
            sw += nw[ns]; srb += nw[ns] * nrb[ns];
            if (nw[ns] > best_w) { best_w = nw[ns]; best_s = ns; }
        }
    }
    if (sw <= 0.0) return false;
    rb_out = srb / sw; s_out = best_s;
    return true;
}

bool fetch_open_v(int y_from, int cx_p, int dir_y, int s_from, out vec2 rb_out, out int s_out) {
    int y_to = y_from + dir_y;
    rb_out = vec2(0.0); s_out = -1;
    if (cx_p < 0 || cx_p >= pc.pw || y_to < 0 || y_to >= pc.ph) return false;
    uint mask4 = (dir_y > 0) ? ((p_topo[pc.topo_p_off + y_from * pc.pw + cx_p] >> 20) & 0xFu)
                             : ((p_topo[pc.topo_p_off + y_to   * pc.pw + cx_p] >> 20) & 0xFu);
    int b = 4 * (pc.p_off + y_to * pc.pw + cx_p);
    vec2 nrb[2] = vec2[2](unpackHalf2x16(p_cells_u32[b + 0]), unpackHalf2x16(p_cells_u32[b + 2]));
    float nw[2] = float[2](unpackHalf2x16(p_cells_u32[b + 1]).x, unpackHalf2x16(p_cells_u32[b + 3]).x);
    float sw = 0.0; vec2 srb = vec2(0.0);
    int best_s = -1; float best_w = -1.0;
    for (int ns = 0; ns < 2; ++ns) {
        if (nw[ns] <= 0.0) continue;
        uint bit = (dir_y > 0) ? (1u << uint(s_from * 2 + ns)) : (1u << uint(ns * 2 + s_from));
        if ((mask4 & bit) != 0u) {
            sw += nw[ns]; srb += nw[ns] * nrb[ns];
            if (nw[ns] > best_w) { best_w = nw[ns]; best_s = ns; }
        }
    }
    if (sw <= 0.0) return false;
    rb_out = srb / sw; s_out = best_s;
    return true;
}

vec2 prolong_slot(int cy, int cx, int ps) {
    int py = cy >> 1, px = cx >> 1;
    int pb = 4 * (pc.p_off + py * pc.pw + px);
    vec2 prb = unpackHalf2x16(p_cells_u32[pb + 2 * ps]);
    vec2 acc = 0.5625 * prb;
    int sx = ((cx & 1) != 0) ? 1 : -1;
    int sy = ((cy & 1) != 0) ? 1 : -1;
    vec2 hrb, vrb, drb;
    int hs, vs, ds;
    bool ok_h = fetch_open_h(py, px, sx, ps, hrb, hs);
    bool ok_v = fetch_open_v(py, px, sy, ps, vrb, vs);
    acc += 0.1875 * (ok_h ? hrb : prb);
    acc += 0.1875 * (ok_v ? vrb : prb);
    bool ok_d = false;
    if (ok_h && hs >= 0) ok_d = fetch_open_v(py, px + sx, sy, hs, drb, ds);
    if (!ok_d && ok_v && vs >= 0) ok_d = fetch_open_h(py + sy, px, sx, vs, drb, ds);
    acc += 0.0625 * (ok_d ? drb : prb);
    return acc;
}

void main() {
    int cx = int(gl_GlobalInvocationID.x);
    int cy = int(gl_GlobalInvocationID.y);
    if (cx >= pc.cw || cy >= pc.ch) return;
    int py = cy >> 1, px = cx >> 1;
    int q = ((cy & 1) * 2) + (cx & 1);
    uint tp = p_topo[pc.topo_p_off + py * pc.pw + px];
    int ci = cy * pc.cw + cx;

    int H1_est = max(1, pc.Hh * 2), W1_est = max(1, pc.Wh * 2);
    int y1_rep = min(H1_est - 1, cy << (pc.lv - 1));
    int x1_rep = min(W1_est - 1, cx << (pc.lv - 1));
    vec3 c00 = local_c00(y1_rep, x1_rep);

    if (pc.lv == 1) {
        vec2 frb = unpackHalf2x16(child_u32[pc.n_1x + ci]);
        uint code = (tp >> uint(4 * q)) & 3u;
        vec2 orb = frb;
        bool use_bg_slot0 = false;
        if (pc.heal_dg >= 0 && code == 2u) {
            int pb = 4 * (pc.p_off + py * pc.pw + px);
            vec2 pwg0 = unpackHalf2x16(p_cells_u32[pb + 1]);
            vec2 pwg1 = unpackHalf2x16(p_cells_u32[pb + 3]);
            if (pwg1.y < 0.80 && pwg1.x <= 0.50 && abs(pwg1.y - pwg0.y) <= pc.heal_dg) {
                    int tbase = pc.topo_p_off + py * pc.pw + px;
                    bool open_e = (px + 1 < pc.pw) && (((tp >> 16) & 0xCu) != 0u);
                    bool open_w = (px > 0) && (((p_topo[tbase - 1] >> 16) & 0xAu) != 0u);
                    bool open_s = (py + 1 < pc.ph) && (((tp >> 20) & 0xCu) != 0u);
                    bool open_n = (py > 0) && (((p_topo[tbase - pc.pw] >> 20) & 0xAu) != 0u);
                    use_bg_slot0 = !(open_e || open_w || open_s || open_n);
            }
        }
        if (code == 1u || code == 2u || use_bg_slot0) {
            int ps = use_bg_slot0 ? 0 : int(code - 1u);
            float tau_eff = use_bg_slot0 ? 6.0 : pc.shrink_tau;
            vec2 prb = prolong_slot(cy, cx, ps);
            vec2 det = frb - prb;
            vec3 cd = pc.gamma_det * c00;
            float q_amp = (cd.x + cd.z > 1e-30)
                ? sqrt(max(0.0, gc2s_psd2x2_quad_inv(cd.x, cd.y, cd.z, pc.rank_rel, det.x, det.y, det.x, det.y)))
                : 1e30;
            float gain = (q_amp > tau_eff) ? (1.0 - tau_eff / q_amp) : 0.0;
            orb = prb + gain * det;
        }
        out_dR[ci] = orb.x;
        out_dB[ci] = orb.y;
        return;
    }

    int cb = 4 * (pc.c_off + ci);
    vec2 crb[2] = vec2[2](unpackHalf2x16(child_u32[cb + 0]), unpackHalf2x16(child_u32[cb + 2]));
    vec2 cwg[2] = vec2[2](unpackHalf2x16(child_u32[cb + 1]), unpackHalf2x16(child_u32[cb + 3]));
    for (int s = 0; s < 2; ++s) {
        if (cwg[s].x <= 0.0) continue;
        uint code = (tp >> uint(2 * (2 * q + s))) & 3u;
        bool heal_c3 = pc.heal_dg >= 0 && code == 3u && cwg[s].y < 0.80;
        if (heal_c3) heal_c3 = abs(cwg[s].y - unpackHalf2x16(p_cells_u32[4*(pc.p_off + py*pc.pw + px) + 1]).y) <= pc.heal_dg;
        if (code == 1u || code == 2u || heal_c3) {
            int ps = heal_c3 ? 0 : int(code - 1u);
            float tau_eff = heal_c3 ? (1.35 * pc.shrink_tau) : pc.shrink_tau;
            vec2 prb = prolong_slot(cy, cx, ps);
            vec2 det = crb[s] - prb;
            vec3 cd = (pc.gamma_det / max(0.125, cwg[s].x)) * c00;
            float q_amp = (cd.x + cd.z > 1e-30)
                ? sqrt(max(0.0, gc2s_psd2x2_quad_inv(cd.x, cd.y, cd.z, pc.rank_rel, det.x, det.y, det.x, det.y)))
                : 1e30;
            float gain = (q_amp > tau_eff) ? (1.0 - tau_eff / q_amp) : 0.0;
            crb[s] = prb + gain * det;
        }
    }
    child_u32[cb + 0] = packHalf2x16(crb[0]);
    child_u32[cb + 2] = packHalf2x16(crb[1]);
}
"""

SHADERS["k_gc2s_resolve"] = GC2S_COMMON + r"""
layout(local_size_x = 16, local_size_y = 16) in;
layout(set=0,binding=0) buffer R { uint ra[]; };
layout(set=0,binding=1) buffer B { uint bb[]; };
layout(set=0,binding=2) readonly buffer G { float green[]; };
layout(set=0,binding=3) readonly buffer Q { vec4 guide_half[]; };
layout(push_constant) uniform PC {
    int H1,W1,Hh,Wh;
    float wb_r2_eta,wb_b2_eta,var_g_rel,var_gm_rel;
    float cov_g_gm_rel,sqrt_fa_fb,tau_luma_hard,lum_barrier_inv2s2;
    float sdelta_scale,hub1,hub2,rank_rel;
} pc;
""" + _GC2S_LOCAL_C00 + r"""
bool valid2(vec2 p) { return !any(isnan(p)) && !any(isinf(p)); }
void main(){
    int x=int(gl_GlobalInvocationID.x), y=int(gl_GlobalInvocationID.y), w=pc.W1, h=pc.H1;
    if(x>=w || y>=h) return;
    int i=y*w+x,n=w*h;
    vec2 outv=vec2(uintBitsToFloat(ra[i]),uintBitsToFloat(bb[i]))+
              unpackHalf2x16(floatBitsToUint(pc.hub1))*green[i];
    if(pc.sqrt_fa_fb>0.0){
        vec2 a0=unpackHalf2x16(ra[n+i]),b0=unpackHalf2x16(bb[n+i]);
        if(valid2(a0) && valid2(b0)){
            vec2 diff=0.5*(a0+b0)-outv, hd=0.5*(a0-b0);
            vec2 agree=max(vec2(0.0),1.0-hd*hd/(diff*diff+1e-20));
            if(all(equal(agree*diff,vec2(0.0)))){ra[i]=floatBitsToUint(outv.x);bb[i]=floatBitsToUint(outv.y);return;}
            float mass=0.0,mass2=0.0,gm=0.0,g2=0.0;
            vec2 ma=vec2(0.0),mb=vec2(0.0),cross_ab=vec2(0.0),noise=vec2(0.0);
            for(int dy=-4;dy<=4;dy+=2) for(int dx=-4;dx<=4;dx+=2){
                int yy=y+dy,xx=x+dx;
                if(yy<0 || yy>=h || xx<0 || xx>=w) continue;
                int j=yy*w+xx;
                vec2 a=unpackHalf2x16(ra[n+j]),b=unpackHalf2x16(bb[n+j]);
                if(!valid2(a) || !valid2(b)) continue;
                float wt=float((3-abs(dy/2))*(3-abs(dx/2))),dg=green[j]-green[i];
                vec2 da=a-a0,db=b-b0,hn=0.5*(a-b);
                mass+=wt;mass2+=wt*wt;gm+=wt*dg;g2+=wt*dg*dg;
                ma+=wt*da;mb+=wt*db;cross_ab+=wt*da*db;noise+=wt*hn*hn;
            }
            if(mass>9.0){
                float inv=1.0/mass;
                float vg=max(0.0,g2*inv-(gm*inv)*(gm*inv));
                vec2 vn=max(noise*inv,local_c00(y,x).xz*inv);
                vec2 signal=max(vec2(0.0),cross_ab*inv-(ma*inv)*(mb*inv)-(2.0*sqrt(mass2)*inv)*vn);
                outv+=signal/(signal+vn+vg+1e-20)*agree*diff;
            }
        }
    }
    ra[i]=floatBitsToUint(outv.x); bb[i]=floatBitsToUint(outv.y);
}
"""

def main():
    if not (GLSLC or GLSLANG) or not SPIRV_VAL:
        raise SystemExit("Shader generation requires glslc/glslang and spirv-val on PATH")
    ROOT.mkdir(parents=True, exist_ok=True)
    out = [
        "// heraw_gpu_spirv.hpp -- Precompiled Vulkan 1.0 SPIR-V compute kernels for nijinLBS",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace heraw_spirv {",
        ""
    ]
    total_bytes = 0
    for name, src in SHADERS.items():
        comp_path = ROOT / f"{name}.comp"
        spv_path = ROOT / f"{name}.spv"
        comp_path.write_text(src.strip() + "\n", encoding="ascii")
        command = ([GLSLC, "-fshader-stage=compute", "--target-env=vulkan1.0", "-O"] if GLSLC else
                   [GLSLANG, "-V", "--target-env", "vulkan1.0", "-S", "comp"])
        subprocess.run(command + [str(comp_path), "-o", str(spv_path)], check=True)
        subprocess.run([SPIRV_VAL, "--target-env", "vulkan1.0", str(spv_path)], check=True)
        raw = spv_path.read_bytes()
        assert len(raw) % 4 == 0
        words = struct.unpack(f"<{len(raw)//4}I", raw)
        total_bytes += len(raw)

        lines = []
        for i in range(0, len(words), 10):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+10])
            lines.append("    " + chunk)
        out.append(f"static const uint32_t {name}_spv[{len(words)}] = {{")
        out.append(",\n".join(lines))
        out.append("};\n")
        print(f"Compiled {name:18s}: {len(words):5d} words ({len(raw):6d} B)")

    out.append("} // namespace heraw_spirv\n")
    OUT_HPP.write_text("\n".join(out), encoding="ascii")
    print(f"Generated {OUT_HPP} ({total_bytes // 1024} KB total SPIR-V across {len(SHADERS)} kernels)")

if __name__ == "__main__":
    main()
