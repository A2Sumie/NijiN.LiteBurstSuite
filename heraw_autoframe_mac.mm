// heraw_autoframe_mac.mm -- Tier 1 macOS Vision.framework subject-instance auto-framing (0 B bundled weights).
// macOS 14+: VNGenerateForegroundInstanceMaskRequest (class-agnostic foreground instance masks).
// macOS 10.15-13.x / landscape fallback: Face + Human + Animal + Objectness saliency batch.
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Vision/Vision.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define HERAW_AUTOFRAME_NO_PREVIEW
#include "heraw_autoframe.hpp"

namespace {

struct InstStats {
    int min_x = 1000000;
    int min_y = 1000000;
    int max_x = -1;
    int max_y = -1;
    int count = 0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    int af_hits = 0;
};

static CGImageRef create_cgimage_from_rgb8(const uint8_t* rgb8, int w, int h, int stride_bytes, std::vector<uint8_t>& rgba_buf) {
    if (!rgb8 || w <= 0 || h <= 0 || stride_bytes < w * 3) return nullptr;
    rgba_buf.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    for (int y = 0; y < h; ++y) {
        const uint8_t* srow = rgb8 + static_cast<size_t>(y) * static_cast<size_t>(stride_bytes);
        uint8_t* drow = rgba_buf.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
        for (int x = 0; x < w; ++x) {
            drow[x * 4 + 0] = srow[x * 3 + 0];
            drow[x * 4 + 1] = srow[x * 3 + 1];
            drow[x * 4 + 2] = srow[x * 3 + 2];
            drow[x * 4 + 3] = 255u;
        }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba_buf.data(), rgba_buf.size(), nullptr);
    CGImageRef img = CGImageCreate(
        static_cast<size_t>(w),
        static_cast<size_t>(h),
        8u,
        32u,
        static_cast<size_t>(w) * 4u,
        cs,
        static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast),
        prov,
        nullptr,
        false,
        kCGRenderingIntentDefault);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    return img;
}

static bool run_vision_instance_mask_14(
    CGImageRef cgImg,
    const NijinAutoFrameInput* in,
    NijinAutoFrameOutput* out
) {
    if (@available(macOS 14.0, *)) {
        NSError* err = nil;
        VNGenerateForegroundInstanceMaskRequest* req = [[VNGenerateForegroundInstanceMaskRequest alloc] init];
        VNImageRequestHandler* handler = [[VNImageRequestHandler alloc] initWithCGImage:cgImg orientation:kCGImagePropertyOrientationUp options:@{}];
        if (![handler performRequests:@[req] error:&err] || err != nil) return false;
        VNInstanceMaskObservation* obs = req.results.firstObject;
        if (!obs || obs.allInstances.count == 0) return false;

        CVPixelBufferRef mask = obs.instanceMask;
        if (!mask) return false;
        if (CVPixelBufferLockBaseAddress(mask, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return false;

        const int mw = static_cast<int>(CVPixelBufferGetWidth(mask));
        const int mh = static_cast<int>(CVPixelBufferGetHeight(mask));
        const size_t bpr = CVPixelBufferGetBytesPerRow(mask);
        const OSType fmt = CVPixelBufferGetPixelFormatType(mask);
        const uint8_t* base = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(mask));

        if (!base || mw <= 0 || mh <= 0) {
            CVPixelBufferUnlockBaseAddress(mask, kCVPixelBufferLock_ReadOnly);
            return false;
        }

        const float ax = in->has_af ? std::clamp(in->af_x, 0.0f, 1.0f) : 0.5f;
        const float ay = in->has_af ? std::clamp(in->af_y, 0.0f, 1.0f) : 0.5f;
        const float aw = (in->has_af && in->has_af_box) ? std::max(0.04f, in->af_w) : 0.06f;
        const float ah = (in->has_af && in->has_af_box) ? std::max(0.04f, in->af_h) : 0.06f;
        const int af_x0 = std::clamp(static_cast<int>(std::floor((ax - 0.5f * aw) * mw)), 0, mw - 1);
        const int af_x1 = std::clamp(static_cast<int>(std::ceil((ax + 0.5f * aw) * mw)), af_x0, mw - 1);
        const int af_y0 = std::clamp(static_cast<int>(std::floor((ay - 0.5f * ah) * mh)), 0, mh - 1);
        const int af_y1 = std::clamp(static_cast<int>(std::ceil((ay + 0.5f * ah) * mh)), af_y0, mh - 1);
        const int af_px = std::clamp(static_cast<int>(std::lround(ax * (mw - 1))), 0, mw - 1);
        const int af_py = std::clamp(static_cast<int>(std::lround(ay * (mh - 1))), 0, mh - 1);

        std::vector<InstStats> stats(256u);
        int center_af_label = 0;

        auto read_label = [&](int y, int x) noexcept -> int {
            if (fmt == kCVPixelFormatType_OneComponent8) {
                return static_cast<int>(base[static_cast<size_t>(y) * bpr + static_cast<size_t>(x)]);
            } else if (fmt == kCVPixelFormatType_OneComponent32Float) {
                const float* frow = reinterpret_cast<const float*>(base + static_cast<size_t>(y) * bpr);
                return std::clamp(static_cast<int>(std::lround(frow[x])), 0, 255);
            } else if (fmt == kCVPixelFormatType_OneComponent16Half || fmt == kCVPixelFormatType_OneComponent16) {
                const uint16_t* urow = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(y) * bpr);
                return std::clamp(static_cast<int>(urow[x]), 0, 255);
            }
            return 0;
        };

        for (int y = 0; y < mh; ++y) {
            for (int x = 0; x < mw; ++x) {
                const int lbl = read_label(y, x);
                if (lbl <= 0 || lbl >= 256) continue;
                auto& s = stats[static_cast<size_t>(lbl)];
                if (x < s.min_x) s.min_x = x;
                if (x > s.max_x) s.max_x = x;
                if (y < s.min_y) s.min_y = y;
                if (y > s.max_y) s.max_y = y;
                ++s.count;
                s.sum_x += static_cast<double>(x);
                s.sum_y += static_cast<double>(y);
                if (in->has_af && x >= af_x0 && x <= af_x1 && y >= af_y0 && y <= af_y1) {
                    ++s.af_hits;
                }
                if (x == af_px && y == af_py) center_af_label = lbl;
            }
        }
        CVPixelBufferUnlockBaseAddress(mask, kCVPixelBufferLock_ReadOnly);

        const int min_pixels = std::max(16, (mw * mh) / 500);
        int chosen = 0;
        if (in->has_af) {
            // 1) Exact AF pixel hit (if instance isn't a tiny speck)
            if (center_af_label > 0 && stats[static_cast<size_t>(center_af_label)].count >= min_pixels) {
                chosen = center_af_label;
            }
            // 2) Highest overlap inside AF box
            if (chosen == 0) {
                int best_hits = 0;
                for (int lbl = 1; lbl < 256; ++lbl) {
                    const auto& s = stats[static_cast<size_t>(lbl)];
                    if (s.count >= min_pixels && s.af_hits > best_hits) {
                        best_hits = s.af_hits;
                        chosen = lbl;
                    }
                }
            }
            // 3) Nearest non-speck instance to AF point
            if (chosen == 0) {
                double best_score = -1e18;
                for (int lbl = 1; lbl < 256; ++lbl) {
                    const auto& s = stats[static_cast<size_t>(lbl)];
                    if (s.count < min_pixels) continue;
                    const double cx = (s.sum_x / s.count) / mw;
                    const double cy = (s.sum_y / s.count) / mh;
                    const double d2 = (cx - ax) * (cx - ax) + (cy - ay) * (cy - ay);
                    const double area = static_cast<double>(s.count) / static_cast<double>(mw * mh);
                    const double sc = std::sqrt(area) * std::exp(-d2 * 8.0);
                    if (sc > best_score) {
                        best_score = sc;
                        chosen = lbl;
                    }
                }
            }
        } else {
            // No AF metadata: pick most prominent foreground instance (area weighted by center proximity)
            double best_score = -1e18;
            for (int lbl = 1; lbl < 256; ++lbl) {
                const auto& s = stats[static_cast<size_t>(lbl)];
                if (s.count < min_pixels) continue;
                const double cx = (s.sum_x / s.count) / mw;
                const double cy = (s.sum_y / s.count) / mh;
                const double d2 = (cx - 0.5) * (cx - 0.5) + (cy - 0.5) * (cy - 0.5);
                const double area = static_cast<double>(s.count) / static_cast<double>(mw * mh);
                const double sc = std::sqrt(area) * (0.35 + 0.65 * std::exp(-d2 * 4.5));
                if (sc > best_score) {
                    best_score = sc;
                    chosen = lbl;
                }
            }
        }

        if (chosen <= 0) return false;
        const auto& s = stats[static_cast<size_t>(chosen)];
        out->box_x = static_cast<float>(s.min_x) / static_cast<float>(mw);
        out->box_y = static_cast<float>(s.min_y) / static_cast<float>(mh);
        out->box_w = static_cast<float>(s.max_x - s.min_x + 1) / static_cast<float>(mw);
        out->box_h = static_cast<float>(s.max_y - s.min_y + 1) / static_cast<float>(mh);
        out->confidence = std::clamp(static_cast<float>(obs.confidence), 0.75f, 1.0f);
        out->valid = 1;
        std::snprintf(out->backend_name, sizeof(out->backend_name), "apple_vision_instance_mask");
        return true;
    }
    return false;
}

struct CandRect {
    float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
    float conf = 0.0f;
    float priority = 1.0f;
    const char* tag = "apple_vision_saliency";
};

static bool run_vision_legacy_batch(
    CGImageRef cgImg,
    const NijinAutoFrameInput* in,
    NijinAutoFrameOutput* out
) {
    if (@available(macOS 10.15, *)) {
        VNDetectFaceRectanglesRequest* rFace = [[VNDetectFaceRectanglesRequest alloc] init];
        VNDetectHumanRectanglesRequest* rHuman = [[VNDetectHumanRectanglesRequest alloc] init];
        VNRecognizeAnimalsRequest* rAnimal = [[VNRecognizeAnimalsRequest alloc] init];
        VNGenerateObjectnessBasedSaliencyImageRequest* rSal = [[VNGenerateObjectnessBasedSaliencyImageRequest alloc] init];

        NSError* err = nil;
        VNImageRequestHandler* handler = [[VNImageRequestHandler alloc] initWithCGImage:cgImg orientation:kCGImagePropertyOrientationUp options:@{}];
        if (![handler performRequests:@[rFace, rHuman, rAnimal, rSal] error:&err]) return false;

        std::vector<CandRect> cands;
        auto push_bb = [&](CGRect bb, float conf, float prio, const char* tag) {
            if (bb.size.width <= 0.01 || bb.size.height <= 0.01) return;
            // Vision uses bottom-left normalized origin -> convert to top-left upright normalized coords
            const float x = static_cast<float>(bb.origin.x);
            const float y = static_cast<float>(1.0 - (bb.origin.y + bb.size.height));
            const float w = static_cast<float>(bb.size.width);
            const float h = static_cast<float>(bb.size.height);
            cands.push_back({x, y, w, h, conf, prio, tag});
        };

        for (VNDetectedObjectObservation* o in rFace.results) {
            push_bb(o.boundingBox, static_cast<float>(o.confidence), 1.35f, "apple_vision_face");
        }
        for (VNDetectedObjectObservation* o in rHuman.results) {
            push_bb(o.boundingBox, static_cast<float>(o.confidence), 1.25f, "apple_vision_human");
        }
        for (VNDetectedObjectObservation* o in rAnimal.results) {
            push_bb(o.boundingBox, static_cast<float>(o.confidence), 1.25f, "apple_vision_animal");
        }
        for (VNSaliencyImageObservation* o in rSal.results) {
            for (VNRectangleObservation* r in o.salientObjects) {
                push_bb(r.boundingBox, static_cast<float>(o.confidence), 1.0f, "apple_vision_saliency");
            }
        }
        if (cands.empty()) return false;

        const float ax = in->has_af ? std::clamp(in->af_x, 0.0f, 1.0f) : 0.5f;
        const float ay = in->has_af ? std::clamp(in->af_y, 0.0f, 1.0f) : 0.5f;

        size_t best_i = 0;
        double best_sc = -1e18;
        for (size_t i = 0; i < cands.size(); ++i) {
            const auto& c = cands[i];
            const bool contains = (ax >= c.x && ax <= c.x + c.w && ay >= c.y && ay <= c.y + c.h);
            const double cx = c.x + 0.5 * c.w;
            const double cy = c.y + 0.5 * c.h;
            const double d2 = (cx - ax) * (cx - ax) + (cy - ay) * (cy - ay);
            const double area = std::sqrt(std::max(1e-4, double(c.w) * double(c.h)));
            const double sc = double(c.priority) * (contains ? 2.5 : 1.0) * std::exp(-d2 * (in->has_af ? 7.0 : 3.5)) * (0.4 + 0.6 * area);
            if (sc > best_sc) {
                best_sc = sc;
                best_i = i;
            }
        }

        const auto& b = cands[best_i];
        out->box_x = b.x;
        out->box_y = b.y;
        out->box_w = b.w;
        out->box_h = b.h;
        out->confidence = std::clamp(b.conf, 0.40f, 1.0f);
        out->valid = 1;
        std::snprintf(out->backend_name, sizeof(out->backend_name), "%s", b.tag);
        return true;
    }
    return false;
}

} // namespace

extern "C" int heraw_autoframe_vision_detect_rgb8(
    const NijinAutoFrameInput* in,
    NijinAutoFrameOutput* out
) {
    if (!in || !out || !in->rgb8 || in->width < 16 || in->height < 16) return 0;
    out->abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
    out->struct_size = sizeof(NijinAutoFrameOutput);
    out->valid = 0;

    @autoreleasepool {
        std::vector<uint8_t> rgba_buf;
        CGImageRef cgImg = create_cgimage_from_rgb8(in->rgb8, in->width, in->height, in->stride_bytes, rgba_buf);
        if (!cgImg) return 0;
        bool ok = run_vision_instance_mask_14(cgImg, in, out);
        if (!ok) {
            ok = run_vision_legacy_batch(cgImg, in, out);
        }
        CGImageRelease(cgImg);
        return ok ? 1 : 0;
    }
}
