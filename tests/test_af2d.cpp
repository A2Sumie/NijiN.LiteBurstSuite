// tests/test_af2d.cpp -- Unit & live-RAW verification of 2D EXIF/MakerNote AF-point parsing.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../heraw_focus_meta.hpp"
#include "../heraw_exif_io.hpp"

namespace {

int g_fails = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void check_near(double got, double want, double tol, const char* msg) {
    if (!std::isfinite(got) || std::fabs(got - want) > tol) {
        std::fprintf(stderr, "FAIL: %s (got=%.7f want=%.7f tol=%.7f)\n", msg, got, want, tol);
        ++g_fails;
    }
}

void put_u16(std::vector<uint8_t>& buf, size_t off, uint16_t v, bool be) {
    if (be) {
        buf[off + 0] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        buf[off + 1] = static_cast<uint8_t>(v & 0xFFu);
    } else {
        buf[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    }
}

void put_i16(std::vector<uint8_t>& buf, size_t off, int16_t v, bool be) {
    put_u16(buf, off, static_cast<uint16_t>(v), be);
}

void test_synthetic_nikon() {
    // Version 0400 (Z8/Z9) LE
    {
        std::vector<uint8_t> b(80, 0);
        std::memcpy(b.data(), "0400", 4);
        b[4] = 2;
        b[5] = 207;
        put_u16(b, 0x3E, 8256, false);
        put_u16(b, 0x40, 5504, false);
        put_u16(b, 0x42, 4139, false);
        put_u16(b, 0x44, 2763, false);
        put_u16(b, 0x46, 408, false);
        put_u16(b, 0x48, 408, false);
        heraw_focus::AfPoint2D af;
        check_true(heraw_focus::detail::decode_nikon_af_info2(b.data(), b.size(), false, af), "nikon 0400 LE decode");
        check_true(af.valid && af.has_box && af.source == heraw_focus::AfSource::NikonAFInfo2, "nikon 0400 flags");
        check_true(af.area_mode == 207, "nikon 0400 mode");
        check_near(af.norm_x, 4139.0 / 8256.0, 1e-6, "nikon 0400 nx");
        check_near(af.norm_y, 2763.0 / 5504.0, 1e-6, "nikon 0400 ny");
        check_near(af.norm_w, 408.0 / 8256.0, 1e-6, "nikon 0400 nw");
        check_near(af.norm_h, 408.0 / 5504.0, 1e-6, "nikon 0400 nh");
    }
    // Version 0300 (Z7) BE
    {
        std::vector<uint8_t> b(64, 0);
        std::memcpy(b.data(), "0300", 4);
        b[4] = 2;
        b[5] = 193;
        put_u16(b, 0x2A, 8256, true);
        put_u16(b, 0x2C, 5504, true);
        put_u16(b, 0x2E, 2064, true);
        put_u16(b, 0x30, 1376, true);
        put_u16(b, 0x32, 256, true);
        put_u16(b, 0x34, 256, true);
        heraw_focus::AfPoint2D af;
        check_true(heraw_focus::detail::decode_nikon_af_info2(b.data(), b.size(), true, af), "nikon 0300 BE decode");
        check_near(af.norm_x, 0.25, 1e-6, "nikon 0300 nx");
        check_near(af.norm_y, 0.25, 1e-6, "nikon 0300 ny");
    }
    // Version 0100 (DSLR LiveView) LE
    {
        std::vector<uint8_t> b(30, 0);
        std::memcpy(b.data(), "0100", 4);
        b[4] = 1;
        b[5] = 4;
        put_u16(b, 0x10, 6000, false);
        put_u16(b, 0x12, 4000, false);
        put_u16(b, 0x14, 4500, false);
        put_u16(b, 0x16, 1000, false);
        put_u16(b, 0x18, 300, false);
        put_u16(b, 0x1A, 200, false);
        heraw_focus::AfPoint2D af;
        check_true(heraw_focus::detail::decode_nikon_af_info2(b.data(), b.size(), false, af), "nikon 0100 LE decode");
        check_near(af.norm_x, 0.75, 1e-6, "nikon 0100 nx");
        check_near(af.norm_y, 0.25, 1e-6, "nikon 0100 ny");
        check_near(af.norm_w, 0.05, 1e-6, "nikon 0100 nw");
        check_near(af.norm_h, 0.05, 1e-6, "nikon 0100 nh");
    }
}

void test_synthetic_sony() {
    heraw_focus::detail::IfdEntry e2027, e2037, e204a;
    e2027.tag = 0x2027;
    e2027.data.assign(8, 0);
    put_u16(e2027.data, 0, 6000, false);
    put_u16(e2027.data, 2, 4000, false);
    put_u16(e2027.data, 4, 3000, false);
    put_u16(e2027.data, 6, 2000, false);

    e2037.tag = 0x2037;
    e2037.data.assign(6, 0);
    put_u16(e2037.data, 0, 919, false);
    put_u16(e2037.data, 2, 692, false);

    heraw_focus::AfPoint2D af;
    check_true(heraw_focus::detail::decode_sony_af_tags(&e2027, nullptr, &e2037, nullptr, false, af), "sony 2027+2037");
    check_true(af.valid && af.has_box && af.source == heraw_focus::AfSource::SonyFocusLocation, "sony flags");
    check_near(af.norm_x, 0.5, 1e-6, "sony nx");
    check_near(af.norm_y, 0.5, 1e-6, "sony ny");
    check_near(af.norm_w, 919.0 / 6000.0, 1e-6, "sony nw");
    check_near(af.norm_h, 692.0 / 4000.0, 1e-6, "sony nh");

    // 0x204A fallback without 0x2027
    e204a.tag = 0x204A;
    e204a.data.assign(8, 0);
    put_u16(e204a.data, 0, 6000, false);
    put_u16(e204a.data, 2, 4000, false);
    put_u16(e204a.data, 4, 1500, false);
    put_u16(e204a.data, 6, 3000, false);
    heraw_focus::AfPoint2D af2;
    check_true(heraw_focus::detail::decode_sony_af_tags(nullptr, &e204a, nullptr, nullptr, false, af2), "sony 204a");
    check_true(af2.valid && !af2.has_box, "sony 204a no box");
    check_near(af2.norm_x, 0.25, 1e-6, "sony 204a nx");
    check_near(af2.norm_y, 0.75, 1e-6, "sony 204a ny");
}

void test_synthetic_canon() {
    // 4 AF points: point 1 at (+600, +400) [right & UP -> y=0.40], point 2 at (+1000, +400)
    const uint16_t n = 4;
    const size_t n_words = 8 + 4 * n + 2; // +1 infocus +1 selected
    std::vector<uint8_t> b(n_words * 2, 0);
    put_u16(b, 0, static_cast<uint16_t>(b.size()), false); // size
    put_u16(b, 2, 7, false);                              // Zone AF
    put_u16(b, 4, n, false);                              // NumAFPoints
    put_u16(b, 6, n, false);                              // ValidAFPoints
    put_u16(b, 8, 6000, false);                           // CanonImageWidth
    put_u16(b, 10, 4000, false);                          // CanonImageHeight
    put_u16(b, 12, 6000, false);                          // AFImageWidth
    put_u16(b, 14, 4000, false);                          // AFImageHeight
    // widths, heights, x, y
    for (uint16_t i = 0; i < n; ++i) {
        put_i16(b, (8 + i) * 2, 200, false);
        put_i16(b, (8 + n + i) * 2, 200, false);
    }
    put_i16(b, (8 + 2 * n + 1) * 2, 600, false);
    put_i16(b, (8 + 3 * n + 1) * 2, 400, false); // +Y UP => cy = 0.5 - 400/4000 = 0.40
    put_i16(b, (8 + 2 * n + 2) * 2, 1000, false);
    put_i16(b, (8 + 3 * n + 2) * 2, 400, false);
    // In-focus bitmask: bits 1 & 2 set (0b0110 = 6)
    put_u16(b, (8 + 4 * n) * 2, 0x0006u, false);

    heraw_focus::AfPoint2D af;
    check_true(heraw_focus::detail::decode_canon_af_info(b.data(), b.size(), false, af), "canon afinfo2 decode");
    check_true(af.valid && af.has_box && af.source == heraw_focus::AfSource::CanonAFInfo, "canon flags");
    // Union x: [0.5 + 500/6000, 0.5 + 1100/6000] => center = 0.5 + 800/6000, width = 600/6000 = 0.10
    // Union y: [0.40 - 100/4000, 0.40 + 100/4000] => center = 0.40, height = 200/4000 = 0.05
    check_near(af.norm_x, 0.5 + 800.0 / 6000.0, 1e-6, "canon union nx");
    check_near(af.norm_y, 0.40, 1e-6, "canon union ny (-Y flip)");
    check_near(af.norm_w, 0.10, 1e-6, "canon union nw");
    check_near(af.norm_h, 0.05, 1e-6, "canon union nh");
}

void test_synthetic_exif_subject_area_and_orient() {
    // Count=2, 3, 4
    {
        heraw_focus::FocusTelemetry ft;
        const uint16_t v2[2] = {1500, 1000};
        check_true(heraw_focus::apply_exif_subject_area(ft, v2, 2, 6000, 4000, 6000, 4000), "0x9214 count=2");
        check_true(ft.af_2d.valid && !ft.af_2d.has_box, "0x9214 count=2 flags");
        check_near(ft.af_2d.norm_x, 0.25, 1e-6, "0x9214 count=2 nx");
        check_near(ft.af_2d.norm_y, 0.25, 1e-6, "0x9214 count=2 ny");
    }
    {
        heraw_focus::FocusTelemetry ft;
        const uint16_t v3[3] = {3000, 2000, 400};
        check_true(heraw_focus::apply_exif_subject_area(ft, v3, 3, 6000, 4000, 6000, 4000), "0x9214 count=3");
        check_true(ft.af_2d.valid && ft.af_2d.has_box, "0x9214 count=3 flags");
        check_near(ft.af_2d.norm_w, 400.0 / 6000.0, 1e-6, "0x9214 count=3 nw");
        check_near(ft.af_2d.norm_h, 400.0 / 4000.0, 1e-6, "0x9214 count=3 nh");
    }
    {
        heraw_focus::FocusTelemetry ft;
        const uint16_t v4[4] = {4500, 3000, 600, 800};
        check_true(heraw_focus::apply_exif_subject_area(ft, v4, 4, 6000, 4000, 6000, 4000), "0x9214 count=4");
        check_near(ft.af_2d.norm_x, 0.75, 1e-6, "0x9214 count=4 nx");
        check_near(ft.af_2d.norm_y, 0.75, 1e-6, "0x9214 count=4 ny");
        check_near(ft.af_2d.norm_w, 0.10, 1e-6, "0x9214 count=4 nw");
        check_near(ft.af_2d.norm_h, 0.20, 1e-6, "0x9214 count=4 nh");
    }
    // Orientation CW90 (6) & CCW90 (8)
    heraw_focus::AfPoint2D af;
    af.valid = true; af.has_box = true;
    af.norm_x = 0.2f; af.norm_y = 0.3f; af.norm_w = 0.10f; af.norm_h = 0.20f;
    float ux, uy, uw, uh;
    heraw_focus::af2d_to_upright(af, 6, ux, uy, uw, uh);
    check_near(ux, 0.7, 1e-6, "orient 6 ux");
    check_near(uy, 0.2, 1e-6, "orient 6 uy");
    check_near(uw, 0.20, 1e-6, "orient 6 uw");
    check_near(uh, 0.10, 1e-6, "orient 6 uh");

    heraw_focus::af2d_to_upright(af, 8, ux, uy, uw, uh);
    check_near(ux, 0.3, 1e-6, "orient 8 ux");
    check_near(uy, 0.8, 1e-6, "orient 8 uy");
    check_near(uw, 0.20, 1e-6, "orient 8 uw");
    check_near(uh, 0.10, 1e-6, "orient 8 uh");
}

void test_live_raw_files() {
    struct LiveCase {
        const char* path;
        heraw_focus::AfSource src;
        bool has_box;
        double nx, ny, nw, nh;
        uint16_t mode;
    };
    const LiveCase cases[] = {
        {"/Users/zou/Downloads/\xe6\x9c\xaa\xe5\x91\xbd\xe5\x90\x8d\xe6\x96\x87\xe4\xbb\xb6\xe5\xa4\xb9/Z8S_8636.NEF",
         heraw_focus::AfSource::NikonAFInfo2, true,
         4139.0 / 8256.0, 2763.0 / 5504.0, 408.0 / 8256.0, 408.0 / 5504.0, 207u},
        {"/Users/zou/ytdlp/subPrep/livestr/scratch/nijin-suite-salvage-20261114/samples/a9m3_iso1250/DSC00886.ARW",
         heraw_focus::AfSource::SonyFocusLocation, true,
         3000.0 / 6000.0, 2000.0 / 4000.0, 919.0 / 6000.0, 692.0 / 4000.0, 0u},
        {"/Users/zou/ytdlp/subPrep/livestr/scratch/nijin-suite-salvage-20261114/samples/xh2_40mp/DSCF0122.RAF",
         heraw_focus::AfSource::FujiFocusPixel, false,
         2905.0 / 4416.0, 1392.0 / 2944.0, 0.0, 0.0, 1u},
        {"/Users/zou/ytdlp/subPrep/livestr/scratch/nijin-suite-salvage-20261114/samples/xh2s_26mp/DSCF0349.RAF",
         heraw_focus::AfSource::FujiFocusPixel, false,
         2166.0 / 4416.0, 1484.0 / 2944.0, 0.0, 0.0, 1u},
    };
    int ran = 0;
    for (const auto& c : cases) {
        if (!std::filesystem::exists(c.path)) {
            std::fprintf(stderr, "SKIP missing live RAW: %s\n", c.path);
            continue;
        }
        ++ran;
        const auto ex = heraw_io::extract_source_exif(c.path);
        const auto& a = ex.focus_meta.af_2d;
        std::fprintf(stdout, "[LIVE] %s -> valid=%d src=%s box=%d (%.5f,%.5f %.5fx%.5f) mode=%u focus_valid=%d dist=%.2fm\n",
            std::filesystem::path(c.path).filename().string().c_str(),
            (int)a.valid, heraw_focus::af_source_name(a.source), (int)a.has_box,
            a.norm_x, a.norm_y, a.norm_w, a.norm_h, (unsigned)a.area_mode,
            (int)ex.focus_meta.valid, ex.focus_meta.distance_m);
        check_true(a.valid, c.path);
        check_true(a.source == c.src, "live source match");
        check_true(a.has_box == c.has_box, "live has_box match");
        check_near(a.norm_x, c.nx, 1e-6, "live nx match exiftool");
        check_near(a.norm_y, c.ny, 1e-6, "live ny match exiftool");
        if (c.has_box) {
            check_near(a.norm_w, c.nw, 1e-6, "live nw match exiftool");
            check_near(a.norm_h, c.nh, 1e-6, "live nh match exiftool");
        }
        if (c.mode != 0u) {
            check_true(a.area_mode == c.mode, "live area_mode match");
        }
    }
    check_true(ran >= 4, "all 4 workspace RAWs tested live");
}

} // namespace

int main() {
    test_synthetic_nikon();
    test_synthetic_sony();
    test_synthetic_canon();
    test_synthetic_exif_subject_area_and_orient();
    test_live_raw_files();
    if (g_fails == 0) {
        std::fprintf(stdout, "PASS: test_af2d (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_af2d (%d failures)\n", g_fails);
    return 1;
}
