// tests/mock_autoframe_plugin.c -- Minimal Tier-2 plugin ABI test shared library (0 B NN weights).
#include <stdint.h>
#include <stdio.h>

#define NIJIN_AUTOFRAME_ABI_VERSION 1u

typedef struct NijinAutoFrameInput {
    uint32_t abi_version;
    uint32_t struct_size;
    const uint8_t* rgb8;
    int32_t width;
    int32_t height;
    int32_t stride_bytes;
    float af_x;
    float af_y;
    float af_w;
    float af_h;
    uint8_t has_af;
    uint8_t has_af_box;
    uint8_t reserved[2];
} NijinAutoFrameInput;

typedef struct NijinAutoFrameOutput {
    uint32_t abi_version;
    uint32_t struct_size;
    float box_x;
    float box_y;
    float box_w;
    float box_h;
    float confidence;
    int32_t valid;
    char backend_name[64];
} NijinAutoFrameOutput;

#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
int nijin_autoframe_detect_v1(const NijinAutoFrameInput* in, NijinAutoFrameOutput* out) {
    if (!in || !out || in->abi_version != NIJIN_AUTOFRAME_ABI_VERSION || !in->rgb8 || in->width < 16 || in->height < 16) {
        return 0;
    }
    const float cx = in->has_af ? in->af_x : 0.5f;
    const float cy = in->has_af ? in->af_y : 0.5f;
    const float bw = 0.24f;
    const float bh = 0.28f;
    out->abi_version = NIJIN_AUTOFRAME_ABI_VERSION;
    out->struct_size = (uint32_t)sizeof(NijinAutoFrameOutput);
    out->box_x = cx - 0.5f * bw;
    out->box_y = cy - 0.5f * bh;
    out->box_w = bw;
    out->box_h = bh;
    out->confidence = 0.93f;
    out->valid = 1;
    snprintf(out->backend_name, sizeof(out->backend_name), "mock_ncnn_yolo11n_u2netp");
    return 1;
}
