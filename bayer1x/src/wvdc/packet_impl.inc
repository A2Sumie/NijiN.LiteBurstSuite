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
            const ssize_t got=pread(fd,dst,n,off_t(offset+pos));
            if(got<0&&errno==EINTR)continue;
            if(got<=0)throw std::runtime_error("short or failed NEF precinct window read");
            dst+=got;pos+=size_t(got);n-=size_t(got);++stats.reads;stats.bytes+=size_t(got);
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
struct BandArena {
    detail::WorkerPool pool;
    std::vector<uint8_t> input;
    std::vector<int32_t> planes;
    std::vector<SliceWorkBuf> workers;
    BakedNltCache nlt_cache;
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
    const auto* crop=&cr;constexpr bool has_crop=true;const size_t dst_stride_u16=w;
    const int w_pix=geom.w_pix,h_pix=geom.h_pix,n_prec=geom.n_prec;
    const int s_beg=p->slice_begin(y),s_end=p->slice_end(y+h);
    const int origin=p->first(s_beg),end=p->first(s_end),pitch=end-origin;
    const size_t plane_elems=size_t(w_pix)*2*pitch;
    static thread_local BandArena caller_arena;
    auto& arena=caller_arena; // worker lambdas capture THIS caller's workspace by reference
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
#include "vertical_band.inc"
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
} // namespace direct_io
