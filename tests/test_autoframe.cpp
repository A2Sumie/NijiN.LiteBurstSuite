// tests/test_autoframe.cpp -- Unit + live tests for zero-RAW preview JPEG extraction,
// Tier 0 optical+AF, Tier 1 macOS Vision, Tier 2 dlopen plugin ABI, and framing solver.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "heraw_exif_io.hpp"
#include "heraw_autoframe.hpp"

namespace {

int g_fails = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_tier0_synthetic_subject() {
    // 320x240 flat dark-gray background with a crisp colorful textured subject rectangle at [0.60..0.84, 0.25..0.55]
    constexpr int W = 320, H = 240;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float nx = (x + 0.5f) / W;
            const float ny = (y + 0.5f) / H;
            const bool inside = (nx >= 0.60f && nx <= 0.84f && ny >= 0.25f && ny <= 0.55f);
            uint8_t r = 34, g = 38, b = 42;
            if (inside) {
                const bool chk = (((x / 4) ^ (y / 4)) & 1) != 0;
                r = chk ? 235 : 185;
                g = chk ? 85 : 55;
                b = chk ? 45 : 30;
            }
            const size_t off = (static_cast<size_t>(y) * W + x) * 3u;
            rgb[off + 0] = r;
            rgb[off + 1] = g;
            rgb[off + 2] = b;
        }
    }

    NijinAutoFrameInput in{};
    in.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
    in.struct_size = sizeof(in);
    in.rgb8 = rgb.data();
    in.width = W;
    in.height = H;
    in.stride_bytes = W * 3;
    in.af_x = 0.72f;
    in.af_y = 0.40f;
    in.has_af = 1u;
    in.has_af_box = 0u;

    NijinAutoFrameOutput out{};
    const bool ok = heraw_autoframe::detect_tier0_optical_af(in, out);
    check_true(ok && out.valid != 0, "Tier 0 detects synthetic off-center subject");
    const float cx = out.box_x + 0.5f * out.box_w;
    const float cy = out.box_y + 0.5f * out.box_h;
    std::fprintf(stdout, "[TIER0] backend=%s box=(%.3f,%.3f %.3fx%.3f) center=(%.3f,%.3f) conf=%.2f\n",
        out.backend_name, out.box_x, out.box_y, out.box_w, out.box_h, cx, cy, out.confidence);
    check_true(std::fabs(cx - 0.72f) < 0.06f, "Tier 0 subject center X within 0.06 of 0.72");
    check_true(std::fabs(cy - 0.40f) < 0.06f, "Tier 0 subject center Y within 0.06 of 0.40");

    // Check framing solver for 1.5x and 2.0x teleconverter keeps subject contained
    const auto sbox = heraw_autoframe::sanitize_norm_box(out.box_x, out.box_y, out.box_w, out.box_h);
    const auto c15 = heraw_autoframe::solve_framing_crop_box(heraw_autoframe::AutoFrameMode::Auto, 15, true, 0.72f, 0.40f, sbox);
    const auto c20 = heraw_autoframe::solve_framing_crop_box(heraw_autoframe::AutoFrameMode::Auto, 20, true, 0.72f, 0.40f, sbox);
    check_true(c15.valid && std::fabs(c15.w - 2.0f / 3.0f) < 1e-3f && c15.x >= 0.0f && c15.x + c15.w <= 1.0001f,
        "1.5x framing crop valid and clamped");
    check_true(c20.valid && std::fabs(c20.w - 0.5f) < 1e-3f && c20.x >= 0.0f && c20.x + c20.w <= 1.0001f,
        "2.0x framing crop valid and clamped");
    check_true(sbox.x >= c15.x - 0.01f && sbox.x + sbox.w <= c15.x + c15.w + 0.01f,
        "1.5x framing contains subject horizontally");
    check_true(sbox.y >= c15.y - 0.01f && sbox.y + sbox.h <= c15.y + c15.h + 0.01f,
        "1.5x framing contains subject vertically");
    check_true(sbox.x >= c20.x - 0.01f && sbox.x + sbox.w <= c20.x + c20.w + 0.01f,
        "2.0x framing contains subject horizontally");
}

void test_tier2_plugin_abi() {
    // 1) Missing plugin must gracefully return false without crashing
    NijinAutoFrameInput in{};
    in.abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
    in.struct_size = sizeof(in);
    std::vector<uint8_t> rgb(64 * 64 * 3, 128);
    in.rgb8 = rgb.data();
    in.width = 64;
    in.height = 64;
    in.stride_bytes = 64 * 3;
    NijinAutoFrameOutput out{};
    const bool miss = heraw_autoframe::try_detect_tier2_plugin(in, out, "/nonexistent/nijin_autoframe_missing.dylib");
    check_true(!miss, "Missing Tier-2 plugin falls back cleanly");

    // 2) If test plugin shared library was built alongside test binary, exercise full dlopen ABI roundtrip
    const char* test_plugin = std::getenv("NIJIN_TEST_PLUGIN_PATH");
    if (test_plugin && test_plugin[0] && std::filesystem::exists(test_plugin)) {
        in.af_x = 0.35f;
        in.af_y = 0.62f;
        in.has_af = 1u;
        const bool hit = heraw_autoframe::try_detect_tier2_plugin(in, out, test_plugin);
        check_true(hit && out.valid != 0, "Tier-2 test plugin loads and returns valid subject box");
        check_true(std::strcmp(out.backend_name, "mock_ncnn_yolo11n_u2netp") == 0, "Tier-2 plugin backend_name roundtrip");
        check_true(std::fabs((out.box_x + 0.5f * out.box_w) - 0.35f) < 1e-3f, "Tier-2 plugin received af_x");
        check_true(std::fabs((out.box_y + 0.5f * out.box_h) - 0.62f) < 1e-3f, "Tier-2 plugin received af_y");
        std::fprintf(stdout, "[TIER2-ABI] loaded=%s box=(%.3f,%.3f %.3fx%.3f) conf=%.2f\n",
            out.backend_name, out.box_x, out.box_y, out.box_w, out.box_h, out.confidence);
    }
}

void test_live_raw_autoframe() {
    struct LiveSample { const char* name; const char* path; };
    const LiveSample samples[] = {
        {"Nikon Z8 NEF", "/Users/zou/Downloads/未命名文件夹/Z8S_8636.NEF"},
        {"Sony A9M3 ARW", "/Users/zou/ytdlp/subPrep/livestr/scratch/nijin-suite-salvage-20261114/samples/a9m3_iso1250/DSC00886.ARW"},
        {"Fuji X-H2 RAF", "/Users/zou/ytdlp/subPrep/livestr/scratch/nijin-suite-salvage-20261114/samples/xh2_40mp/DSCF0122.RAF"},
        {"Fuji X-H2S RAF", "/Users/zou/ytdlp/subPrep/livestr/scratch/nijin-suite-salvage-20261114/samples/xh2s_26mp/DSCF0349.RAF"},
    };
    for (const auto& s : samples) {
        if (!std::filesystem::exists(heraw_fs::from_utf8(s.path))) continue;
        const auto ex = heraw_io::extract_source_exif(s.path);
        const auto res = heraw_autoframe::run_auto_frame_on_raw(
            s.path, heraw_autoframe::AutoFrameMode::Auto,
            ex.focus_meta.af_2d, ex.focus_meta, 15, 640);
        std::fprintf(stdout,
            "[LIVE-AF] %-14s prev=%dx%d(%s %.1fms) tier=%d backend=%-26s detect=%.1fms af=(%.3f,%.3f) subj=(%.3f,%.3f %.3fx%.3f) tele15=(%.3f,%.3f)\n",
            s.name, res.preview_w, res.preview_h, res.preview_source.c_str(), res.preview_ms,
            res.tier, res.backend.c_str(), res.detect_ms,
            res.af_upright_x, res.af_upright_y,
            res.subject_box.x, res.subject_box.y, res.subject_box.w, res.subject_box.h,
            res.tele_center_x, res.tele_center_y);
        check_true(res.valid, "Live RAW auto-frame valid");
        check_true(res.preview_w > 0 && res.preview_h > 0 && std::max(res.preview_w, res.preview_h) <= 640,
            "Live preview extracted and <= 640px");
        check_true(res.subject_box.valid, "Live subject box valid");
        check_true(res.crop_box.valid && res.crop_box.x >= 0.0f && res.crop_box.y >= 0.0f &&
                   res.crop_box.x + res.crop_box.w <= 1.0001f && res.crop_box.y + res.crop_box.h <= 1.0001f,
            "Live crop box in [0,1]^2");
#if defined(__APPLE__)
        check_true(res.tier == 1, "macOS uses Tier-1 Vision.framework on live RAW");
#endif
    }
}

} // namespace

int main() {
    test_tier0_synthetic_subject();
    test_tier2_plugin_abi();
    test_live_raw_autoframe();
    if (g_fails == 0) {
        std::fprintf(stdout, "PASS: test_autoframe (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_autoframe (%d failures)\n", g_fails);
    return 1;
}
