#pragma once
#include "indexed_packet.hpp"
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace edge::streamraw {
inline bool nef_input=false;
inline size_t burst_inputs=1;
inline int decode_threads=2;
struct Mapped {
    void* area = nullptr;
    size_t bytes = 0;
#ifdef _WIN32
    HANDLE mapping = nullptr;
    Mapped(int fd,size_t n):bytes(n) {
        HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        require(h != INVALID_HANDLE_VALUE, "cannot access Nikon input handle");
        mapping = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        require(mapping != nullptr, "cannot map Nikon input");
        area = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes);
        if (!area) { CloseHandle(mapping); mapping = nullptr; }
        require(area != nullptr, "cannot view Nikon input"); ++direct_io::stats.maps;
    }
    ~Mapped(){
        if (area) UnmapViewOfFile(area);
        if (mapping) CloseHandle(mapping);
    }
#else
    Mapped(int fd,size_t n):area(mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0)),bytes(n) {
        require(area!=MAP_FAILED,"cannot map Nikon input"); ++direct_io::stats.maps;
    }
    ~Mapped(){munmap(area,bytes);}
#endif
    Mapped(const Mapped&)=delete;
};
struct Pull;
struct Patch {
    const Pull* owner=nullptr;
    int y=0,h=0;
    std::vector<uint16_t> raw;
};
inline Patch& thread_patch() {
    thread_local Patch p;
    return p;
}
struct Pull {
    std::unique_ptr<direct_io::Packet> packet;
    Meta meta;
    int left=0,top=0;
    // Across ALL inputs: 48 MiB for both horizontal transform coefficients and normalized ADC rows.
    size_t allowance=(48u<<20)/std::max<size_t>(1,burst_inputs);
    std::unique_ptr<Sample[]> adc;
    size_t adc_size=0;
    int adc_y=0,adc_h=0;
    explicit Pull(FILE* f) {
        using namespace nijinwvdc;
#ifdef _WIN32
        int fd=_fileno(f);struct __stat64 st{};
        require(fd>=0&&!_fstat64(fd,&st)&&st.st_size>0,"cannot size Nikon input");
#else
        int fd=fileno(f);struct stat st{};
        require(fd>=0&&!fstat(fd,&st)&&st.st_size>0,"cannot size Nikon input");
#endif
        Mapped map(fd,size_t(st.st_size));
        MediaReader reader;std::string err;NevFrameMeta m;
        require(reader.open_memory(static_cast<const uint8_t*>(map.area),map.bytes,err),err);
        require(reader.codec_family()==CodecFamily::TicoRaw&&reader.frame_count()==1,"expected one Nikon HE/HE* frame");
        require(reader.read_frame_packet(0,m,nullptr,err),err);
        const size_t off=m.codestream_offset,bytes=m.codestream_size;
        require(bytes>0&&off<=map.bytes&&bytes<=map.bytes-off,"bad NEF codestream extent");
        packet=std::make_unique<direct_io::Packet>(fd,off,static_cast<const uint8_t*>(map.area)+off,bytes);
        const auto& h=packet->header;
        left=m.has_crop?m.crop[0]:0;top=m.has_crop?m.crop[1]:0;
        meta.w=m.has_crop?m.crop[2]:h.width;meta.h=m.has_crop?m.crop[3]:h.height;
        require(meta.w>=4&&meta.h>=4&&left+meta.w<=h.width&&top+meta.h<=h.height&&
                uint64_t(meta.w)*meta.h*6+4096<UINT32_MAX,"invalid NEF active area");
        DngWriteOptions tag;build_dng_options_from_clip_and_frame(reader.clip_info(),m,h,true,0,tag);
        // Same value as the WVDC session's probe_codestream_dims (validated R0 in_bitdepth is 8..16).
        if(!m.has_black&&h.offset_16>0&&h.out_bitdepth>=h.in_bitdepth) {
            auto black=h.offset_16>>(h.out_bitdepth-h.in_bitdepth);
            if(black)std::fill(std::begin(tag.black),std::end(tag.black),black);
        }
        meta.orient=tag.orientation;meta.exposure={m.exposure_time_s,m.fnumber,double(m.iso)};
        std::array<int,3> count{};
        for(int i=0;i<4;i++){
            meta.color[i]=m.cfa_pattern[((top+(i>>1))&1)*2+((left+(i&1))&1)];
            meta.black[i]=tag.black[i];meta.white[i]=tag.white;
            require(meta.color[i]>=0&&meta.color[i]<3&&meta.white[i]>meta.black[i],"invalid Nikon CFA calibration");
            ++count[meta.color[i]];
        }
        require(count==std::array<int,3>{1,2,1}&&((meta.color[0]==1)==(meta.color[3]==1)),"invalid Nikon Bayer phase");
    }
    ~Pull(){
        if(thread_patch().owner==this)thread_patch().owner=nullptr;
        direct_io::stats.resize_carry(adc_size,0);
    }
    void reserve_adc(size_t bytes){
        if(bytes==adc_size)return;
        adc.reset(); direct_io::stats.resize_carry(adc_size,0); adc_size=0;
        if(bytes){adc=std::make_unique_for_overwrite<Sample[]>(bytes/sizeof(Sample));
            adc_size=bytes;direct_io::stats.resize_carry(0,bytes);}
    }
    int extra_rows(int x,int y,int w,int h,int next_y) const {
        return !x&&w==meta.w&&next_y>=y&&next_y<=y+h
            ?packet->extra_rows(top+y+h,top+next_y,top+meta.h,w,allowance):0;
    }
    void rect(int x,int y,int w,int h,Sample* dst,const std::array<const Sample*,4>& lut,Times& t,int next_y) {
        const auto ts=Clock::now();
        const bool is_patch=w<=80&&h<=80&&meta.w>160;
        const bool stripe=x==0&&w==meta.w;
        const bool keep=stripe&&next_y>=y&&next_y<=y+h;
        size_t save=keep?size_t(y+h-next_y)*w*sizeof(Sample):0;
        if(save>allowance)save=0;
        int prefix=0;
        if(stripe&&y>=adc_y&&y<adc_y+adc_h){
            prefix=std::min(h,adc_y+adc_h-y);
            std::memcpy(dst,adc.get()+size_t(y-adc_y)*w,size_t(prefix)*w*sizeof(Sample));
            direct_io::stats.halo+=prefix;
        }
        // Invalidate before touching shared scratch; no half-decoded patch or stale donor can be published.
        Patch& tp = thread_patch();
        const bool hit=is_patch&&tp.owner==this&&tp.y==y&&tp.h==h;
        tp.owner=nullptr;adc_h=0;
        if(save<adc_size)reserve_adc(save);
        const int rw=is_patch?meta.w:w,rx=is_patch?0:x;
        uint16_t* raw=reinterpret_cast<uint16_t*>(dst)+size_t(prefix)*w;
        if(is_patch){tp.raw.resize(size_t(rw)*h);raw=tp.raw.data();}
        if(prefix<h&&!hit){
            const int next=next_y>=0?top+(save?y+h:next_y):-1;
            packet->band(left+rx,top+y+prefix,rw,h-prefix,raw,next,allowance-save,decode_threads);
        } else if(hit)++direct_io::stats.patches;
        if(is_patch){tp.owner=this;tp.y=y;tp.h=h;}
        auto convert = [&](int j0, int j1) {
            for (int j = j0; j < j1; j++) {
                const uint16_t *s = raw + size_t(j - prefix) * rw + (x - rx);
                Sample *d = dst + size_t(j) * w;
                const int q = phase(x, y + j);
                const auto *a = lut[q];
                const auto *b = lut[q ^ 1];
                int i = 0;
                for (; i + 1 < w; i += 2) { d[i] = a[s[i]]; d[i + 1] = b[s[i + 1]]; }
                if (i < w) d[i] = a[s[i]];
            }
        };
        const int conv_rows = h - prefix;
        if (decode_threads >= 2 && conv_rows >= 8 && size_t(conv_rows) * size_t(w) >= 65536u) {
            edge_fast::pool().parallel_blocks(conv_rows, decode_threads,
                                              [&](int b, int e, int) { convert(prefix + b, prefix + e); });
        } else {
            convert(prefix, h);
        }
        reserve_adc(save);
        if(save){std::memcpy(adc.get(),dst+size_t(next_y-y)*w,save);adc_y=next_y;adc_h=y+h-next_y;}
        t.input+=ms(ts);
    }

    struct BatchReq {
        Pull* pull = nullptr;
        int x = 0, y = 0, w = 0, h = 0;
        Sample* dst = nullptr;
        std::array<const Sample*, 4> lut{};
        int next_y = -1;
    };

    static void rect_batch(const BatchReq* reqs, size_t n, Times& t) {
        if (n == 0u) return;
        if (n == 1u || decode_threads <= 2) {
            for (size_t i = 0; i < n; ++i) {
                const auto& r = reqs[i];
                r.pull->rect(r.x, r.y, r.w, r.h, r.dst, r.lut, t, r.next_y);
            }
            return;
        }
        const auto ts = Clock::now();
        struct MetaSlot {
            int prefix = 0;
            size_t save = 0;
            uint16_t* raw = nullptr;
        };
        std::vector<MetaSlot> slots(n);
        std::vector<direct_io::BandReq> band_reqs;
        band_reqs.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& r = reqs[i];
            auto& pl = *r.pull;
            const bool stripe = (r.x == 0 && r.w == pl.meta.w);
            const bool keep = stripe && r.next_y >= r.y && r.next_y <= r.y + r.h;
            size_t save = keep ? size_t(r.y + r.h - r.next_y) * size_t(r.w) * sizeof(Sample) : 0;
            if (save > pl.allowance) save = 0;
            int prefix = 0;
            if (stripe && r.y >= pl.adc_y && r.y < pl.adc_y + pl.adc_h) {
                prefix = std::min(r.h, pl.adc_y + pl.adc_h - r.y);
                std::memcpy(r.dst, pl.adc.get() + size_t(r.y - pl.adc_y) * size_t(r.w),
                            size_t(prefix) * size_t(r.w) * sizeof(Sample));
                direct_io::stats.halo += uint64_t(prefix);
            }
            if (thread_patch().owner == &pl) thread_patch().owner = nullptr;
            pl.adc_h = 0;
            if (save < pl.adc_size) pl.reserve_adc(save);
            uint16_t* raw = reinterpret_cast<uint16_t*>(r.dst) + size_t(prefix) * size_t(r.w);
            slots[i] = MetaSlot{prefix, save, raw};
            if (prefix < r.h) {
                const int next = r.next_y >= 0 ? pl.top + (save ? r.y + r.h : r.next_y) : -1;
                band_reqs.push_back(direct_io::BandReq{
                    pl.packet.get(),
                    pl.left + r.x,
                    pl.top + r.y + prefix,
                    r.w,
                    r.h - prefix,
                    raw,
                    next,
                    pl.allowance - save,
                });
            }
        }
        if (!band_reqs.empty()) {
            direct_io::decode_batch(band_reqs.data(), band_reqs.size(), decode_threads);
        }
        // Parallel LUT convert across all rows of all batch frames in one pool dispatch.
        std::vector<int> row_off(n + 1, 0);
        for (size_t i = 0; i < n; ++i) {
            row_off[i + 1] = row_off[i] + std::max(0, reqs[i].h - slots[i].prefix);
        }
        const int total_rows = row_off[n];
        auto convert_rows = [&](int rb, int re) {
            size_t si = 0;
            while (si + 1 < n && row_off[si + 1] <= rb) ++si;
            for (int ridx = rb; ridx < re; ++ridx) {
                while (si + 1 < n && ridx >= row_off[si + 1]) ++si;
                const auto& r = reqs[si];
                const auto& sl = slots[si];
                const int loc = ridx - row_off[si];
                const int j = sl.prefix + loc;
                const uint16_t* s = sl.raw + size_t(loc) * size_t(r.w);
                Sample* d = r.dst + size_t(j) * size_t(r.w);
                const int q = phase(r.x, r.y + j);
                const auto* a = r.lut[q];
                const auto* b = r.lut[q ^ 1];
                int i = 0;
                for (; i + 1 < r.w; i += 2) { d[i] = a[s[i]]; d[i + 1] = b[s[i + 1]]; }
                if (i < r.w) d[i] = a[s[i]];
            }
        };
        if (total_rows >= 8) {
            edge_fast::pool().parallel_blocks(total_rows, decode_threads,
                                              [&](int b, int e, int) { convert_rows(b, e); });
        } else if (total_rows > 0) {
            convert_rows(0, total_rows);
        }
        for (size_t i = 0; i < n; ++i) {
            const auto& r = reqs[i];
            auto& pl = *r.pull;
            const size_t save = slots[i].save;
            pl.reserve_adc(save);
            if (save) {
                std::memcpy(pl.adc.get(), r.dst + size_t(r.next_y - r.y) * size_t(r.w), save);
                pl.adc_y = r.next_y;
                pl.adc_h = r.y + r.h - r.next_y;
            }
        }
        t.input += ms(ts);
    }
};
inline bool is_nef(const char* path){
    std::string p(path);if(p.size()<4)return false;auto e=p.substr(p.size()-4);
    for(auto& c:e)if(c>='A'&&c<='Z')c=char(c+('a'-'A'));
    return e==".nef";
}
} // namespace edge::streamraw
