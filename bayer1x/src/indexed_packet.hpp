#pragma once
#include "nijinWVDC.h"
#include "direct_metrics.hpp"
#include <memory>

namespace direct_io {
class Packet;

struct BandReq {
    Packet* packet = nullptr;
    int x = 0, y = 0, w = 0, h = 0;
    uint16_t* dst = nullptr;
    int next_y = -1;
    size_t carry_bytes = 0;
};

void decode_batch(const BandReq* reqs, size_t n, int threads);

// Bound to one open file description. All offsets and retained coefficients belong to this instance.
class Packet {
    struct Impl;
    std::unique_ptr<Impl> p;
    friend void decode_batch(const BandReq* reqs, size_t n, int threads);
public:
    nijinwvdc::TicoRawInfo header;
    Packet(int fd,size_t offset,const uint8_t* stream,size_t bytes);
    ~Packet();
    int extra_rows(int end_y,int next_y,int limit,int width,size_t budget) const;
    void band(int x,int y,int w,int h,uint16_t* dst,int next_y,size_t carry_bytes,int threads);
};
} // namespace direct_io
