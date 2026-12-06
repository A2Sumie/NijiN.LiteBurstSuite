#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#endif
// Included in the WVDC translation unit so entropy, inverse transform and NLT are the original kernels.
namespace direct_io {
using namespace nijinwvdc;
struct Packet::Impl {
    const int fd;const size_t offset;
    ParsedR0Header hdr{};
    CodecGeometry geom{};
    std::vector<PrecinctSpan> spans;
    std::vector<uint8_t> seen;
    std::unique_ptr<int32_t[]> tail;
    int tail_s0=0,tail_s1=0;
    size_t tail_bytes=0;
    Impl(int f,size_t off):fd(f),offset(off){}
    ~Impl(){stats.resize_carry(tail_bytes,0);}
    int first(int slice) const {return std::min(geom.n_prec,slice*geom.precs_per_slice);}
    int slice_begin(int y) const {
        return std::max(0,((std::max(0,(y>>1)-2))>>1)-2)/geom.precs_per_slice;
    }
    int slice_end(int end_y) const {
        const int end_q=std::min(geom.full_h/2,(end_y+1)>>1);
        return std::min(geom.n_prec-1,((end_q+2)>>1)+2)/geom.precs_per_slice+1;
    }
    void reserve(size_t n){
        if(n==tail_bytes)return;
        tail.reset();stats.resize_carry(tail_bytes,0);tail_bytes=0;
        if(n){tail=std::make_unique_for_overwrite<int32_t[]>(n/sizeof(int32_t));tail_bytes=n;stats.resize_carry(0,n);}
    }
    void read_exact(uint8_t* dst,size_t pos,size_t n) const {
        while(n){
#ifdef _WIN32
            HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
            if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("invalid NEF handle");
            const uint64_t off64 = uint64_t(offset) + uint64_t(pos);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off64 & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(off64 >> 32);
            const DWORD want = static_cast<DWORD>(std::min<size_t>(n, 0x40000000u));
            DWORD got = 0;
            if (!ReadFile(h, dst, want, &got, &ov) || got == 0)
                throw std::runtime_error("short or failed NEF precinct window read");
            dst+=got;pos+=size_t(got);n-=size_t(got);++stats.reads;stats.bytes+=size_t(got);
#else
            const ssize_t got=pread(fd,dst,n,off_t(offset+pos));
            if(got<0&&errno==EINTR)continue;
            if(got<=0)throw std::runtime_error("short or failed NEF precinct window read");
            dst+=got;pos+=size_t(got);n-=size_t(got);++stats.reads;stats.bytes+=size_t(got);
#endif
        }
    }
};

Packet::Packet(int fd,size_t offset,const uint8_t* data,size_t len):p(new Impl(fd,offset)){
    auto start=Clock::now();std::string err;
    if(!parse_r0_header(data,len,p->hdr,err))throw std::runtime_error(err);
    auto& geom=p->geom;geom.init(p->hdr);
    fill_info_from_parsed(p->hdr,geom,header);
    p->spans.resize(geom.n_prec);p->seen.resize(geom.n_slices);
    const auto& hdr=p->hdr;auto& prec_spans=p->spans;
#include "packet_index.inc"
    ++stats.scans;stats.headers+=geom.n_prec;stats.scan_ms+=elapsed(start);
}
Packet::~Packet()=default;

int Packet::extra_rows(int end_y,int next_y,int limit,int width,size_t budget) const {
    // If a cut straddles two slices, a few finished ADC rows can be cheaper than carrying
    // BOTH coefficient slices. Move only the decode cut; fusion keeps the original stripe.
    const size_t row_bytes=size_t(width)*sizeof(uint16_t);
    const size_t prec_bytes=size_t(p->geom.w_pix)*8*sizeof(int32_t);
    const int stop=std::min(limit,end_y+4*p->geom.precs_per_slice);
    for(int e=end_y;e<stop;e++){
        const size_t adc_bytes=size_t(e-next_y)*row_bytes;
        if(adc_bytes>budget)break;
        const int overlap=p->first(p->slice_end(e))-p->first(p->slice_begin(e));
        if(size_t(overlap)<=(budget-adc_bytes)/prec_bytes)return e-end_y;
    }
    return 0;
}

namespace {
struct BatchSlot {
    std::vector<uint8_t> in0, in1;
    std::vector<int32_t> planes;
    BakedNltCache nlt_cache;
};

struct BandArena {
    detail::WorkerPool pool;
    std::vector<uint8_t> input;
    std::vector<int32_t> planes;
    std::vector<SliceWorkBuf> workers;
    BakedNltCache nlt_cache;
    std::vector<BatchSlot> batch_slots;
};

// The ROI decoder's high/low planes use the original vertical boundary decisions but compact
// storage indices (origin, pitch in precincts). This copy covers six LH spans and the two Yh spans.
inline void copy_coeff(int32_t* dst,int drow,int dpitch,const int32_t* src,int srow,int spitch,int n,int w){
    for(int c=0;c<7;c++){
        int scale=c==6?2:1;
        size_t d=size_t(c)*dpitch+scale*drow, s=size_t(c)*spitch+scale*srow;
        std::memcpy(dst+d*w,src+s*w,size_t(scale)*n*w*sizeof(int32_t));
    }
}

#include "vertical_band.inc"

inline BandArena& thread_band_arena() {
    static thread_local BandArena caller_arena;
    return caller_arena;
}
} // namespace

void Packet::band(int x,int y,int w,int h,uint16_t* dst,int next_y,size_t budget,int threads){
    const auto& geom=p->geom;const auto& hdr=p->hdr;auto& prec_spans=p->spans;
    if(x<0||y<0||w<=0||h<=0||x>geom.full_w-w||y>geom.full_h-h||!dst)
        throw std::runtime_error("requested Nikon band exceeds coded sensor bounds");
    // Fusion sizes stripes from ACTIVE width. A narrow sensor crop still needs coded-width
    // entropy/IDWT rows. Tile that case internally; unchanged destination stride and CFA phase.
    const size_t prec_bytes=size_t(geom.w_pix)*8*sizeof(int32_t);
    const int normal_precs=int((32u<<20)/prec_bytes)-2*geom.precs_per_slice-8;
    const int max_h=4*std::max(geom.precs_per_slice,normal_precs);
    if(h>max_h){
        for(int row=0;row<h;row+=max_h){
            const int count=std::min(max_h,h-row);
            band(x,y+row,w,count,dst+size_t(row)*w,row+count<h?y+row+count:next_y,budget,threads);
        }
        return;
    }
    const detail::CropRect cr{true,uint32_t(x),uint32_t(y),uint32_t(w),uint32_t(h)};
    const int w_pix=geom.w_pix;
    const int s_beg=p->slice_begin(y),s_end=p->slice_end(y+h);
    const int origin=p->first(s_beg),end=p->first(s_end),pitch=end-origin;
    const size_t plane_elems=size_t(w_pix)*2*pitch;
    auto& arena=thread_band_arena();
    arena.planes.resize(4*plane_elems);int32_t* base=arena.planes.data();
    int32_t* v_lh_planes[3]={base,base+plane_elems,base+2*plane_elems};
    int32_t* plane_yh=base+3*plane_elems;

    const int hit0=std::max(p->tail_s0,s_beg),hit1=std::min(p->tail_s1,s_end);
    // Invalidate the old range before any fallible I/O, stage or cache resize.
    const int old0=p->first(p->tail_s0),old1=p->first(p->tail_s1);
    p->tail_s0=p->tail_s1=0;
    if(hit0<hit1){
        const int hp=p->first(hit0),hn=p->first(hit1)-hp;
        copy_coeff(base,hp-origin,pitch,p->tail.get(),hp-old0,old1-old0,hn,w_pix);
        stats.hits+=hit1-hit0;
    }
    // The miss ranges are disjoint. Normally the retained overlap is a prefix; arbitrary seeks
    // and partial overlaps are also covered (including a fully cached ROI).
    const int m0_end=hit0<hit1?hit0:s_end;
    const int m1_begin=hit0<hit1?hit1:s_end;
    if(arena.workers.size()<size_t(threads))arena.workers.resize(threads);
    detail::PoolLease pool(threads,&arena.pool);
    auto decode=[&](int s0,int s1) {
        if(s1<=s0)return;
        const int pb=p->first(s0),pe=p->first(s1);
        const size_t pos=prec_spans[pb].offset;
        const size_t bytes=prec_spans[pe-1].offset+prec_spans[pe-1].total_bytes-pos;
        auto t=Clock::now();arena.input.resize(bytes);
        p->read_exact(arena.input.data(),pos,bytes);stats.io_ms+=elapsed(t);
        std::atomic<bool> corrupt{false};t=Clock::now();
        pool.parallel_chunks(s1-s0,1u,threads,[&](size_t a,size_t b,int k){
            auto& ww=arena.workers[k];ww.ensure_stage1(geom);
            for(size_t i=a;i<b;i++){
                if(corrupt.load(std::memory_order_relaxed))return;
                if(!decode_single_slice_entropy_and_hdwt(arena.input.data(),hdr,geom,prec_spans,
                    s0+int(i),ww,v_lh_planes,plane_yh,origin,pitch,pos)){
                    corrupt.store(true,std::memory_order_relaxed);return;
                }
            }
        });
        if(corrupt.load())throw std::runtime_error("Corrupt TicoRAW packet entropy data");
        stats.entropy_ms+=elapsed(t);
        for(int s=s0;s<s1;s++)decoded(p->seen,s);
    };
    decode(s_beg,m0_end);decode(m1_begin,s_end);
    ++stats.calls;stats.rows+=h;auto inv=Clock::now();
    arena.nlt_cache.prepare(hdr);
    const uint16_t* const baked_lut=hdr.gamma_enabled?arena.nlt_cache.lut.data():nullptr;
    const int lut_max_idx=hdr.gamma_enabled?arena.nlt_cache.lut_max_idx:0;
    const int active_quad_h=geom.full_h/2;
    const int q_beg=int(cr.y>>1);
    const int q_end=int(std::min<uint32_t>(uint32_t(active_quad_h),(cr.y+cr.h+1u)>>1));
    const int n_out_quads=std::max(0,q_end-q_beg);
    const size_t strip_min_rows=(threads>2)?16u:32u;
    pool.parallel_strips(size_t(n_out_quads),strip_min_rows,threads,[&](size_t r0_rel,size_t r1_rel,int worker_idx){
        run_vertical_strip(q_beg+int(r0_rel),q_beg+int(r1_rel),arena.workers[size_t(worker_idx)],
                           v_lh_planes,plane_yh,dst,size_t(w),hdr,geom,cr,baked_lut,lut_max_idx,origin,pitch);
    });
    stats.inverse_ms+=elapsed(inv);

    // Keep only a suffix the next planned call can actually touch. Drop complete slices
    // from the front when the caller's shared burst allowance is too small.
    int keep=next_y>=y&&next_y<geom.full_h?std::clamp(p->slice_begin(next_y),s_beg,s_end):s_end;
    const size_t per_prec=size_t(w_pix)*8*sizeof(int32_t);
    while(keep<s_end&&size_t(end-p->first(keep))>budget/per_prec)++keep;
    const int kp=p->first(keep),kn=end-kp;
    p->reserve(size_t(kn)*per_prec);
    if(kn){
        copy_coeff(p->tail.get(),0,kn,base,kp-origin,pitch,kn,w_pix);
        p->tail_s0=keep;p->tail_s1=s_end;
    }
}

void decode_batch(const BandReq* reqs, size_t n, int threads) {
    if (n == 0u) return;
    if (n == 1u || threads <= 2) {
        for (size_t i = 0; i < n; ++i) {
            const auto& r = reqs[i];
            r.packet->band(r.x, r.y, r.w, r.h, r.dst, r.next_y, r.carry_bytes, threads);
        }
        return;
    }
    // Validate bounds, distinct packets, and single-tile height; fall back if any needs sub-tiling.
    bool can_batch = true;
    for (size_t i = 0; i < n; ++i) {
        const auto& r = reqs[i];
        if (!r.packet || !r.dst) throw std::runtime_error("invalid Nikon batch request");
        const auto& geom = r.packet->p->geom;
        if (r.x < 0 || r.y < 0 || r.w <= 0 || r.h <= 0 || r.x > geom.full_w - r.w || r.y > geom.full_h - r.h)
            throw std::runtime_error("requested Nikon band exceeds coded sensor bounds");
        const size_t prec_bytes = size_t(geom.w_pix) * 8 * sizeof(int32_t);
        const int normal_precs = int((32u << 20) / prec_bytes) - 2 * geom.precs_per_slice - 8;
        const int max_h = 4 * std::max(geom.precs_per_slice, normal_precs);
        if (r.h > max_h) { can_batch = false; break; }
        for (size_t j = 0; j < i; ++j) {
            if (reqs[j].packet == r.packet) { can_batch = false; break; }
        }
        if (!can_batch) break;
    }
    if (!can_batch) {
        for (size_t i = 0; i < n; ++i) {
            const auto& r = reqs[i];
            r.packet->band(r.x, r.y, r.w, r.h, r.dst, r.next_y, r.carry_bytes, threads);
        }
        return;
    }

    auto& arena = thread_band_arena();
    if (arena.batch_slots.size() < n) arena.batch_slots.resize(n);
    if (arena.workers.size() < size_t(threads)) arena.workers.resize(size_t(threads));

    struct SlotState {
        int s_beg = 0, s_end = 0, origin = 0, end = 0, pitch = 0;
        int32_t* v_lh_planes[3] = {nullptr, nullptr, nullptr};
        int32_t* plane_yh = nullptr;
        detail::CropRect cr{};
        const uint16_t* baked_lut = nullptr;
        int lut_max_idx = 0;
    };
    struct SliceTask {
        size_t slot = 0;
        int slice = 0;
        const uint8_t* input = nullptr;
        size_t base_pos = 0;
    };
    struct VertTask {
        size_t slot = 0;
        int r0 = 0, r1 = 0;
    };

    std::vector<SlotState> states(n);
    std::vector<SliceTask> tasks;
    tasks.reserve(n * 10u);

    auto t_io = Clock::now();
    for (size_t i = 0; i < n; ++i) {
        const auto& r = reqs[i];
        auto& impl = *r.packet->p;
        const auto& geom = impl.geom;
        const int w_pix = geom.w_pix;
        auto& st = states[i];
        auto& slot = arena.batch_slots[i];

        st.cr = detail::CropRect{true, uint32_t(r.x), uint32_t(r.y), uint32_t(r.w), uint32_t(r.h)};
        st.s_beg = impl.slice_begin(r.y);
        st.s_end = impl.slice_end(r.y + r.h);
        st.origin = impl.first(st.s_beg);
        st.end = impl.first(st.s_end);
        st.pitch = st.end - st.origin;
        const size_t plane_elems = size_t(w_pix) * 2 * st.pitch;
        slot.planes.resize(4 * plane_elems);
        int32_t* base = slot.planes.data();
        st.v_lh_planes[0] = base;
        st.v_lh_planes[1] = base + plane_elems;
        st.v_lh_planes[2] = base + 2 * plane_elems;
        st.plane_yh = base + 3 * plane_elems;

        const int hit0 = std::max(impl.tail_s0, st.s_beg);
        const int hit1 = std::min(impl.tail_s1, st.s_end);
        const int old0 = impl.first(impl.tail_s0), old1 = impl.first(impl.tail_s1);
        impl.tail_s0 = impl.tail_s1 = 0;
        if (hit0 < hit1) {
            const int hp = impl.first(hit0), hn = impl.first(hit1) - hp;
            copy_coeff(base, hp - st.origin, st.pitch, impl.tail.get(), hp - old0, old1 - old0, hn, w_pix);
            stats.hits += uint64_t(hit1 - hit0);
        }

        const int m0_end = hit0 < hit1 ? hit0 : st.s_end;
        const int m1_begin = hit0 < hit1 ? hit1 : st.s_end;
        auto queue_range = [&](int s0, int s1, std::vector<uint8_t>& buf) {
            if (s1 <= s0) return;
            const int pb = impl.first(s0), pe = impl.first(s1);
            const size_t pos = impl.spans[pb].offset;
            const size_t bytes = impl.spans[pe - 1].offset + impl.spans[pe - 1].total_bytes - pos;
            buf.resize(bytes);
            impl.read_exact(buf.data(), pos, bytes);
            for (int s = s0; s < s1; ++s) {
                tasks.push_back(SliceTask{i, s, buf.data(), pos});
            }
        };
        queue_range(st.s_beg, m0_end, slot.in0);
        queue_range(m1_begin, st.s_end, slot.in1);
    }
    stats.io_ms += elapsed(t_io);

    detail::PoolLease pool(threads, &arena.pool);
    if (!tasks.empty()) {
        std::atomic<bool> corrupt{false};
        auto t_ent = Clock::now();
        pool.parallel_chunks(tasks.size(), 1u, threads, [&](size_t a, size_t b, int k) {
            auto& ww = arena.workers[size_t(k)];
            for (size_t idx = a; idx < b; ++idx) {
                if (corrupt.load(std::memory_order_relaxed)) return;
                const auto& tk = tasks[idx];
                auto& impl = *reqs[tk.slot].packet->p;
                auto& st = states[tk.slot];
                ww.ensure_stage1(impl.geom);
                if (!decode_single_slice_entropy_and_hdwt(
                        tk.input, impl.hdr, impl.geom, impl.spans,
                        tk.slice, ww, st.v_lh_planes, st.plane_yh,
                        st.origin, st.pitch, tk.base_pos)) {
                    corrupt.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (corrupt.load()) throw std::runtime_error("Corrupt TicoRAW packet entropy data");
        stats.entropy_ms += elapsed(t_ent);
        for (const auto& tk : tasks) {
            decoded(reqs[tk.slot].packet->p->seen, tk.slice);
        }
    }

    auto t_inv = Clock::now();
    std::vector<VertTask> vstrips;
    vstrips.reserve(n * 8u);
    for (size_t i = 0; i < n; ++i) {
        const auto& r = reqs[i];
        auto& impl = *r.packet->p;
        auto& st = states[i];
        auto& slot = arena.batch_slots[i];
        ++stats.calls;
        stats.rows += uint64_t(r.h);
        slot.nlt_cache.prepare(impl.hdr);
        st.baked_lut = impl.hdr.gamma_enabled ? slot.nlt_cache.lut.data() : nullptr;
        st.lut_max_idx = impl.hdr.gamma_enabled ? slot.nlt_cache.lut_max_idx : 0;
        const int active_quad_h = impl.geom.full_h / 2;
        const int q_beg = int(st.cr.y >> 1);
        const int q_end = int(std::min<uint32_t>(uint32_t(active_quad_h), (st.cr.y + st.cr.h + 1u) >> 1));
        const int n_out_quads = std::max(0, q_end - q_beg);
        if (n_out_quads <= 0) continue;
        const int min_rows = 32;
        const int chunks = std::max(1, std::min(n_out_quads / min_rows, std::max(1, (threads * 2) / int(n) + 1)));
        for (int c = 0; c < chunks; ++c) {
            const int r0 = q_beg + (c * n_out_quads) / chunks;
            const int r1 = q_beg + ((c + 1) * n_out_quads) / chunks;
            if (r0 < r1) vstrips.push_back(VertTask{i, r0, r1});
        }
    }
    if (!vstrips.empty()) {
        pool.parallel_chunks(vstrips.size(), 1u, threads, [&](size_t a, size_t b, int worker_idx) {
            auto& ww = arena.workers[size_t(worker_idx)];
            for (size_t idx = a; idx < b; ++idx) {
                const auto& vt = vstrips[idx];
                const auto& r = reqs[vt.slot];
                const auto& impl = *r.packet->p;
                const auto& st = states[vt.slot];
                run_vertical_strip(vt.r0, vt.r1, ww, st.v_lh_planes, st.plane_yh,
                                   r.dst, size_t(r.w), impl.hdr, impl.geom, st.cr,
                                   st.baked_lut, st.lut_max_idx, st.origin, st.pitch);
            }
        });
    }
    stats.inverse_ms += elapsed(t_inv);

    for (size_t i = 0; i < n; ++i) {
        const auto& r = reqs[i];
        auto& impl = *r.packet->p;
        const auto& st = states[i];
        const int w_pix = impl.geom.w_pix;
        int keep = r.next_y >= r.y && r.next_y < impl.geom.full_h
                       ? std::clamp(impl.slice_begin(r.next_y), st.s_beg, st.s_end)
                       : st.s_end;
        const size_t per_prec = size_t(w_pix) * 8 * sizeof(int32_t);
        while (keep < st.s_end && size_t(st.end - impl.first(keep)) > r.carry_bytes / per_prec) ++keep;
        const int kp = impl.first(keep), kn = st.end - kp;
        impl.reserve(size_t(kn) * per_prec);
        if (kn) {
            copy_coeff(impl.tail.get(), 0, kn, arena.batch_slots[i].planes.data(),
                       kp - st.origin, st.pitch, kn, w_pix);
            impl.tail_s0 = keep;
            impl.tail_s1 = st.s_end;
        }
    }
}
} // namespace direct_io
