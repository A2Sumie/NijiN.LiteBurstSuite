// Included in packet_impl.inc so single-frame band() and cross-frame decode_batch() share
// the exact bit-identical vertical IDWT + RCT + NLT strip kernel (AVX2 / NEON / scalar).
inline void run_vertical_strip(
    int r0, int r1,
    SliceWorkBuf& ww,
    int32_t* const v_lh_planes[3],
    const int32_t* plane_yh,
    uint16_t* dst,
    size_t dst_stride_u16,
    const ParsedR0Header& hdr,
    const CodecGeometry& geom,
    const detail::CropRect& crop,
    const uint16_t* baked_lut,
    int lut_max_idx,
    int origin,
    int pitch) {
    const int full_w = geom.full_w;
    const int w_pix = geom.w_pix;
    const int h_pix = geom.h_pix;
    const int n_prec = geom.n_prec;
    const int input_scale = hdr.bayer_tweaks ? (static_cast<int>(hdr.bw) - 2) : hdr.out_bitdepth;
    const int scale = input_scale - hdr.in_bitdepth;
    const int scale_off = (scale > 0) ? (1 << (scale - 1)) : 0;
    const int post_offset = 1 << (scale + hdr.in_bitdepth - 1);
    const int32_t max_value = (1 << hdr.in_bitdepth) - 1;
    const uint32_t dst_y0 = crop.y;
    const bool full_width_crop = (crop.x == 0u) && (crop.w == static_cast<uint32_t>(full_w));

    ww.ensure_strip_cap(w_pix, full_w, true);
#if NIJIN_X86_64
    if (detail::cpu_has_avx2()) {
        run_rct_nlt_strip_avx2(
            r0, r1, ww, v_lh_planes, plane_yh, dst, dst_stride_u16,
            full_w, w_pix, h_pix, n_prec,
            post_offset, scale, scale_off, max_value, baked_lut, lut_max_idx,
            &crop, origin, pitch);
        return;
    }
#endif
    ww.reset_ring_tags();

    auto compute_y0_at = [&](int r, int32_t* out_y0) {
        const int r_up = (r > 0) ? (r - 1) : 0;
        const size_t row = static_cast<size_t>(r - 2 * origin) * static_cast<size_t>(w_pix);
        const size_t row_up = static_cast<size_t>(r_up - 2 * origin) * static_cast<size_t>(w_pix);
        const int32_t* const yl_r = get_spatial_row_scalar(ww, 0, r, v_lh_planes, n_prec, w_pix, origin, pitch);
        compute_y0_row(yl_r, plane_yh + row_up, plane_yh + row, out_y0, w_pix);
    };

    auto compute_g01_at = [&](int r, const int32_t* y0_r, const int32_t* y0_dn_r, int32_t* g0_r, int32_t* g1_r) {
        const int r_up = (r > 0) ? (r - 1) : 0;
        const int r_dn = (r + 1 < h_pix) ? (r + 1) : (h_pix - 1);
        const size_t row = static_cast<size_t>(r - 2 * origin) * static_cast<size_t>(w_pix);
        const int32_t* const cr_r = get_spatial_row_scalar(ww, 1, r, v_lh_planes, n_prec, w_pix, origin, pitch);
        const int32_t* const cr_rdn = (r_dn == r) ? cr_r : get_spatial_row_scalar(ww, 1, r_dn, v_lh_planes, n_prec, w_pix, origin, pitch);
        const int32_t* const cb_r = get_spatial_row_scalar(ww, 2, r, v_lh_planes, n_prec, w_pix, origin, pitch);
        const int32_t* const cb_rup = (r_up == r) ? cb_r : get_spatial_row_scalar(ww, 2, r_up, v_lh_planes, n_prec, w_pix, origin, pitch);
        compute_g0_g1_row(
            y0_r, y0_dn_r, plane_yh + row,
            cr_r, cr_rdn,
            cb_rup, cb_r,
            g0_r, g1_r, w_pix);
    };

    int32_t* y0_cur = ww.y0_a.data();
    int32_t* y0_nxt = ww.y0_b.data();
    int32_t* g0_up = ww.g0_slots[0].data();
    int32_t* g1_up = ww.g1_slots[0].data();
    int32_t* g0_cur = ww.g0_slots[1].data();
    int32_t* g1_cur = ww.g1_slots[1].data();
    int32_t* g0_dn = ww.g0_slots[2].data();
    int32_t* g1_dn = ww.g1_slots[2].data();
    const int32_t* g1_up_ptr = nullptr;

    if (r0 == 0) {
        compute_y0_at(0, y0_cur);
        if (1 < h_pix) {
            compute_y0_at(1, y0_nxt);
            compute_g01_at(0, y0_cur, y0_nxt, g0_cur, g1_cur);
            std::swap(y0_cur, y0_nxt);
        } else {
            compute_g01_at(0, y0_cur, y0_cur, g0_cur, g1_cur);
        }
        g1_up_ptr = g1_cur;
    } else {
        compute_y0_at(r0 - 1, y0_cur);
        compute_y0_at(r0, y0_nxt);
        compute_g01_at(r0 - 1, y0_cur, y0_nxt, g0_up, g1_up);
        std::swap(y0_cur, y0_nxt);
        if (r0 + 1 < h_pix) {
            compute_y0_at(r0 + 1, y0_nxt);
            compute_g01_at(r0, y0_cur, y0_nxt, g0_cur, g1_cur);
            std::swap(y0_cur, y0_nxt);
        } else {
            compute_g01_at(r0, y0_cur, y0_cur, g0_cur, g1_cur);
        }
        g1_up_ptr = g1_up;
    }

    for (int r = r0; r < r1; ++r) {
        const int32_t* g0_dn_ptr = nullptr;
        if (r + 1 < h_pix) {
            if (r + 2 < h_pix) {
                compute_y0_at(r + 2, y0_nxt);
                compute_g01_at(r + 1, y0_cur, y0_nxt, g0_dn, g1_dn);
            } else {
                compute_g01_at(r + 1, y0_cur, y0_cur, g0_dn, g1_dn);
            }
            g0_dn_ptr = g0_dn;
        } else {
            g0_dn_ptr = g0_cur;
        }

        const int32_t* const cr_cur = get_spatial_row_scalar(ww, 1, r, v_lh_planes, n_prec, w_pix, origin, pitch);
        const int32_t* const cb_cur = get_spatial_row_scalar(ww, 2, r, v_lh_planes, n_prec, w_pix, origin, pitch);
        const uint32_t by_ev = static_cast<uint32_t>(2 * r);
        const bool direct_row = full_width_crop && by_ev >= dst_y0 && by_ev + 1u < dst_y0 + crop.h;
        uint16_t* const out_even = direct_row
            ? (dst + static_cast<size_t>(by_ev - dst_y0) * dst_stride_u16)
            : ww.crop_ev.data();
        uint16_t* const out_odd = direct_row
            ? (out_even + dst_stride_u16)
            : ww.crop_od.data();
        emit_bayer_row_pair(
            g1_up_ptr, g0_cur, g1_cur, g0_dn_ptr,
            cr_cur, cb_cur,
            out_even, out_odd, w_pix,
            post_offset, scale, scale_off, max_value, baked_lut, lut_max_idx);
        if (!direct_row) {
            flush_crop_row_pair(r, out_even, out_odd, dst, dst_stride_u16, crop);
        }

        if (r + 1 < r1) {
            int32_t* const tmp0 = g0_up;
            int32_t* const tmp1 = g1_up;
            g0_up = g0_cur;
            g1_up = g1_cur;
            g0_cur = g0_dn;
            g1_cur = g1_dn;
            g0_dn = tmp0;
            g1_dn = tmp1;
            g1_up_ptr = g1_up;
            if (r + 2 < h_pix) {
                std::swap(y0_cur, y0_nxt);
            }
        }
    }
}
