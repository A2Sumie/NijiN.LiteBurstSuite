#include <cfloat>
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#endif
#pragma once
#include <limits>
#include "nj_native_colour.hpp"

namespace nj_noise {
// Preserve chromatic structure independently observed in both halves. Estimate the unsupported
// broad-band component in camera opponents; the update preserves linear luminance at each site.
inline void domain(float* dst,int H,int W,const uint8_t (&cfa)[6][6],const std::vector<std::vector<float>>& raw,
                   int y0,int x0,int y1,int x1,int top,int left,int bottom,int right,double strength){
    using namespace nj_col;
    if(!dst || top<0 || left<0 || bottom>H || right>W || raw.size()<4)return;
    int h=bottom-top,w=right-left;size_t n=size_t(h)*w;
    std::vector<uint8_t> ch(n);P dR(n),dB(n),amp(n),base(n);
    std::array<P,2> halves{P(n),P(n)};double sum=0,sqe=0;
    const int nf=std::min<int>(12,raw.size());int count[2]{};
    for(int iy=0;iy<h;iy++)for(int ix=0;ix<w;ix++){
        size_t p=size_t(iy)*w+ix,i=size_t(iy+top)*W+left+ix;
        ch[p]=cfa[(iy+top)%6][(left+ix)%6];double g=dst[3*i+1];
        dR[p]=float(dst[3*i]-g);dB[p]=float(dst[3*i+2]-g);base[p]=float(g);sum+=std::abs(g);
        for(int f=0;f<nf;f++){
            int sel=int(std::lround(double(f)*(raw.size()-1)/(nf-1)));
            halves[f&1][p]+=raw[sel][i];
        }
    }
    for(int f=0;f<nf;f++)++count[f&1];
    for(size_t i=0;i<n;i++){
        halves[0][i]/=count[0];halves[1][i]/=count[1];
        double v=halves[0][i]-halves[1][i];amp[i]=float(v*v);sqe+=v*v;
    }
    const double avg=std::max(1e-7,sum/n);
    if(sqe/n<1e-8*avg*avg)return;
    const RGB norm=coverage(ch,h,w,2.5);std::array<std::array<P,2>,2> hp,scene;
    for(int k=0;k<2;k++){
        RGB z=planes(halves[k],ch,norm,h,w,2.5);
        for(int c=0;c<2;c++){
            P a(n);for(size_t i=0;i<n;i++)a[i]=z[2*c][i]-z[1][i];
            P sm=smooth(a,h,w,12);
            scene[k][c]=smooth(a,h,w,5.);
            for(size_t i=0;i<n;i++)a[i]-=sm[i];
            hp[k][c]=std::move(a);
        }
    }
    P cov(n),pow(n),signal(n);
    const P l=smooth(base,h,w,2.5),lwide=smooth(l,h,w,12);
    for(size_t i=0;i<n;i++){
        double cross=0,e=0;for(int c=0;c<2;c++){double a=hp[0][c][i],b=hp[1][c][i];cross+=a*b;e+=a*a+b*b;}
        cov[i]=float(cross);pow[i]=float(e);double d=l[i]-lwide[i];signal[i]=float(d*d);
    }
    cov=smooth(cov,h,w,6);pow=smooth(pow,h,w,6);signal=smooth(signal,h,w,5);amp=smooth(amp,h,w,5);
    P rr=smooth(dR,h,w,15),bb=smooth(dB,h,w,15);
    const P near_r=smooth(dR,h,w,1.4),near_b=smooth(dB,h,w,1.4);
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
        size_t p=size_t(y-top)*w+x-left,i=size_t(y)*W+x;
        const double floor=1e-14*avg*avg;
        // Split noise estimate is measured on input, so all thresholds scale with exposure.
        double corr=2*cov[p]/(pow[p]+floor);
        double flat=ramp((.50-signal[p]/(amp[p]+floor))/.30);
        double low_snr=ramp((std::sqrt(amp[p])/(std::abs(l[p])+.04*avg+1e-9)-.025)/.05);
        // A weak opponent boundary changes the means on the same side, in the
        // same chromatic direction, in each disjoint exposure group. Exclude its
        // influence radius before any long convolution is applied.
        double edge=0;
        for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++)if(j||k){
            // Compare across the radius of the full broad convolution. Locations beyond
            // either side can still shift a platform mean without a sharp central gradient.
            size_t s=size_t(mirror(y-top+36*j,h))*w+mirror(x-left+36*k,w);double dot=0;
            for(int c=0;c<2;c++){
                const double a=scene[0][c][p]-scene[0][c][s],b=scene[1][c][p]-scene[1][c][s];
                dot+=a*b-.5*(a-b)*(a-b);
            }
            edge=std::max(edge,dot);
        }
        const double threshold=.040*std::max(.10*avg,std::abs(double(l[p])))+.15*std::sqrt(amp[p])+1e-12;
        double protect=ramp((std::sqrt(edge)/threshold-1.)/.75);
        double alpha=.90*ramp(strength/.70)*ramp((.67-corr)/.50)*flat*low_snr*(1-protect);
        // Shrink only the opponent band measured above. Native weave/edge harmonics
        // above this band are not represented by the split-half estimate.
        double dr=alpha*(rr[p]-near_r[p]),db=alpha*(bb[p]-near_b[p]),dg=-.25*(dr+db);
        dst[3*i]+=float(dg+dr);dst[3*i+1]+=float(dg);dst[3*i+2]+=float(dg+db);
    }
}
// Read immutable base halos by scanning a band at a time.
inline void refine(float* rgb,int H,int W,const uint8_t (&cfa)[6][6],const std::vector<std::vector<float>>& raw,
                   int oy,int ox,double strength,int core_y0=0,int core_x0=0,int core_y1=-1,int core_x1=-1,int n_threads=1){
    if(!rgb||raw.size()<4||H<12||W<12)return;
    for(const auto& f:raw)if(f.size()!=size_t(H)*W)return;
    const int cy0=std::max(0,core_y0),cx0=std::max(0,core_x0);
    const int cy1=(core_y1<0)?H:std::min(H,core_y1),cx1=(core_x1<0)?W:std::min(W,core_x1);
    if(cy0>=cy1||cx0>=cx1)return;
    const int block=256,halo=64;
    std::vector<std::pair<int,int>> ys,xs;
    for(int y0=0;y0<H;){
        int y1=std::min(H,y0+block-((y0+oy)%block));
        if(y1>cy0&&y0<cy1)ys.emplace_back(y0,y1);
        y0=y1;
    }
    for(int x0=0;x0<W;){
        int x1=std::min(W,x0+block-((x0+ox)%block));
        if(x1>cx0&&x0<cx1)xs.emplace_back(x0,x1);
        x0=x1;
    }
    if(ys.empty()||xs.empty())return;
    const int snap_y0=std::max(0,ys.front().first-halo),snap_y1=std::min(H,ys.back().second+halo);
    const int snap_x0=std::max(0,xs.front().first-halo),snap_x1=std::min(W,xs.back().second+halo);
    const int snap_h=snap_y1-snap_y0,snap_w=snap_x1-snap_x0;
    std::vector<float> snap(size_t(snap_h)*snap_w*3);
    for(int r=0;r<snap_h;++r)
        std::copy_n(rgb+(size_t(snap_y0+r)*W+snap_x0)*3,size_t(snap_w)*3,snap.data()+size_t(r)*snap_w*3);
    struct TileSpec{int y0,y1,x0,x1;};
    std::vector<TileSpec> tiles;tiles.reserve(ys.size()*xs.size());
    for(const auto& yp:ys)for(const auto& xp:xs)tiles.push_back({yp.first,yp.second,xp.first,xp.second});
    const int nf=std::min<int>(12,raw.size());
    std::atomic<size_t> next_tile{0};
    auto worker=[&](){
        std::vector<float> tmp;
        std::vector<std::vector<float>> fs(nf);
        while(true){
            const size_t ti=next_tile.fetch_add(1,std::memory_order_relaxed);
            if(ti>=tiles.size())break;
            const auto& tl=tiles[ti];
            const int y0=tl.y0,y1=tl.y1,x0=tl.x0,x1=tl.x1;
            const int sy=std::max(0,y0-halo),ey=std::min(H,y1+halo);
            const int sx=std::max(0,x0-halo),ex=std::min(W,x1+halo);
            const int h=ey-sy,w=ex-sx;const size_t n=size_t(h)*w;
            double absum=0,dsum=0;int nsites=0;
            for(int y=sy+1;y<ey;y+=7)for(int x=sx+1;x<ex;x+=7){
                size_t i=size_t(y)*W+x;double v=raw.front()[i];absum+=std::abs(v);double dd=v-raw.back()[i];dsum+=dd*dd;++nsites;
            }
            if(nsites>4 && std::sqrt(dsum/nsites)>.024*absum/nsites){
                tmp.resize(3*n);uint8_t cf[6][6];for(int y=0;y<6;y++)for(int x=0;x<6;x++)cf[y][x]=cfa[(y+sy)%6][(x+sx)%6];
                for(int k=0;k<nf;k++){
                    const int f=int(std::lround(double(k)*(raw.size()-1)/(nf-1)));
                    fs[k].resize(n);
                    for(int y=0;y<h;y++)std::copy_n(raw[f].data()+size_t(y+sy)*W+sx,w,fs[k].data()+size_t(y)*w);
                }
                for(int y=0;y<h;y++)
                    std::copy_n(snap.data()+(size_t(y+sy-snap_y0)*snap_w+(sx-snap_x0))*3,size_t(w)*3,tmp.data()+size_t(y)*w*3);
                domain(tmp.data(),h,w,cf,fs,y0-sy,x0-sx,y1-sy,x1-sx,0,0,h,w,strength);
                const int wy0=std::max(y0,cy0),wy1=std::min(y1,cy1);
                const int wx0=std::max(x0,cx0),wx1=std::min(x1,cx1);
                for(int y=wy0;y<wy1;y++)
                    std::copy_n(tmp.data()+(size_t(y-sy)*w+wx0-sx)*3,size_t(wx1-wx0)*3,rgb+(size_t(y)*W+wx0)*3);
            }
        }
    };
    const int eff_nt=std::min<int>(std::max(1,n_threads),int(tiles.size()));
    if(eff_nt<=1){worker();}
    else{
        std::vector<hqp::Thread> pool;pool.reserve(eff_nt-1);
        for(int t=1;t<eff_nt;++t)pool.emplace_back(worker);
        worker();
        for(auto& th:pool)th.join();
    }
}

namespace detail_flow {
using P = std::vector<float>;
using F = std::vector<P>;
using Pair = std::array<P, 2>;

struct Estimate {
    double v = 0.0;
    double var = 0.0;
    bool valid = false;
};

struct Footprint {
    int dy = 0;
    int dx = 0;
};

using Taps = std::array<std::array<std::vector<Footprint>, 3>, 36>;

struct HalfFold {
    Pair q;
    P g, var, vg, mass;
    explicit HalfFold(size_t n) : q{P(n, 0.f), P(n, 0.f)}, g(n, 0.f), var(n, 0.f), vg(n, 0.f), mass(n, 0.f) {}
};

struct FoldPrepared{
    P g,weight,sloc,ev,eg;std::array<P,5> den;std::array<P,4> den2,km;
    bool present=false,any=false;
};
struct FoldBank { HalfFold a{0},b{0}; FoldPrepared ready; };
inline Estimate measured(
    const P& src, int H, int W, double y, double x, int colour,
    const Taps& taps, const std::vector<float>& gauss, int rad,
    double readvar, double shot, double sat
) noexcept {
    if (!std::isfinite(x + y) || x < 0.0 || y < 0.0 || x > double(W - 1) || y > double(H - 1)) return {};
    const int cy = int(std::floor(y + 0.5));
    const int cx = int(std::floor(x + 0.5));
    const int phase = (cy % 6) * 6 + (cx % 6);
    const double sy = y - double(cy);
    const double sx = x - double(cx);
    const int nk = 2 * rad + 1;
    const float* ky = gauss.data() + std::clamp(int(std::lround((sy + 0.5) * 64.0)), 0, 64) * nk + rad;
    const float* kx = gauss.data() + std::clamp(int(std::lround((sx + 0.5) * 64.0)), 0, 64) * nk + rad;
    double sw = 0.0, xx = 0.0, xy = 0.0, yy = 0.0, mx = 0.0, my = 0.0, sv = 0.0, xv = 0.0, yv = 0.0;
    for (const auto& d : taps[size_t(phase)][size_t(colour)]) {
        const int r = cy + d.dy;
        const int c = cx + d.dx;
        if (unsigned(r) >= unsigned(H) || unsigned(c) >= unsigned(W)) continue;
        const double v = src[size_t(r) * size_t(W) + size_t(c)];
        if (!std::isfinite(v) || v >= sat) continue;
        const double k = double(ky[d.dy]) * double(kx[d.dx]);
        const double u = double(d.dx) - sx;
        const double t = double(d.dy) - sy;
        sw += k;
        mx += k * u;
        my += k * t;
        sv += k * v;
        xx += k * u * u;
        xy += k * u * t;
        yy += k * t * t;
        xv += k * u * v;
        yv += k * t * v;
    }
    if (!(sw > 0.0)) return {};
    mx /= sw;
    my /= sw;
    sv /= sw;
    xx = xx / sw - mx * mx;
    xy = xy / sw - mx * my;
    yy = yy / sw - my * my;
    xv = xv / sw - mx * sv;
    yv = yv / sw - my * sv;
    const double det = xx * yy - xy * xy;
    if (!(det > double(std::numeric_limits<float>::epsilon()) * (xx + yy) * (xx + yy))) return {};
    const double gx = (yy * xv - xy * yv) / det;
    const double gy = (xx * yv - xy * xv) / det;
    const double v = sv - gx * mx - gy * my;
    const double lever = (yy * mx * mx - 2.0 * xy * mx * my + xx * my * my) / det;
    const double variance = std::max(1e-18, readvar + shot * std::max(0.0, sv)) * (1.0 + lever) / sw;
    return {v, variance, true};
}

template <typename ParallelFn>
inline void run_rows(int rows, int nt, ParallelFn&& fn) {
    if (rows <= 0) return;
    const int eff_nt = std::max(1, std::min(nt, rows / 8));
    if (eff_nt <= 1) {
        fn(0, rows);
        return;
    }
    const int block=std::max(1,rows/(eff_nt*12));
    std::atomic<int> next{0};
    auto worker=[&]{for(int r;(r=next.fetch_add(block,std::memory_order_relaxed))<rows;)fn(r,std::min(rows,r+block));};
    std::vector<hqp::Joining> pool;pool.reserve(eff_nt-1);
    for(int t=1;t<eff_nt;++t)pool.emplace_back(worker);
    worker();
}
extern "C" bool resident_band_gauss(const float*,float*,int,int,const float*,int);
inline void smooth_flat_into(const float* src,float* dst,int h,int w,double s,nj_col::WorkerWorkspace& ws,int nt) {
    if(h<=0||w<=0)return;
    const int r=int(std::ceil(3*s));
    ws.kd.resize(size_t(2*r+1));double sum=0;
    for(int j=-r;j<=r;++j)sum+=ws.kd[size_t(j+r)]=std::exp(-.5*j*j/(s*s));
    ws.kf.resize(size_t(r+1));
    for(int d=0;d<=r;++d)ws.kf[size_t(d)]=float(ws.kd[size_t(r+d)]/sum);
    
    if(nt>=1 && resident_band_gauss(src,dst,h,w,ws.kf.data(),r))return;
    ws.tmp.resize(size_t(h)*size_t(w));
    const float* __restrict kfp=ws.kf.data();
    const float z0=kfp[0];
    run_rows(h,nt,[&](int lo,int hi){
    std::vector<float> row(size_t(w+2*r));
    for(int y=lo;y<hi;y++){
        const size_t base=size_t(y)*size_t(w);
        const float* src_row=src+base;
        float* rowp=row.data();
        for(int i=0;i<r;i++)rowp[size_t(i)]=src_row[size_t(nj_col::mirror(i-r,w))];
        std::copy_n(src_row,size_t(w),rowp+r);
        for(int i=0;i<r;i++)rowp[size_t(r+w+i)]=src_row[size_t(nj_col::mirror(w+i,w))];
        float* __restrict out_row=ws.tmp.data()+base;
        int x=0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        for(;x+16<=w;x+=16){
            const float* c0=rowp+(r+x);
            float32x4_t a0=vmulq_n_f32(vld1q_f32(c0),z0);
            float32x4_t a1=vmulq_n_f32(vld1q_f32(c0+4),z0);
            float32x4_t a2=vmulq_n_f32(vld1q_f32(c0+8),z0);
            float32x4_t a3=vmulq_n_f32(vld1q_f32(c0+12),z0);
            for(int d=1;d<=r;d++){
                const float zd=kfp[d];
                const float* rm=c0-d;
                const float* rp=c0+d;
                a0=vfmaq_n_f32(a0,vaddq_f32(vld1q_f32(rm),vld1q_f32(rp)),zd);
                a1=vfmaq_n_f32(a1,vaddq_f32(vld1q_f32(rm+4),vld1q_f32(rp+4)),zd);
                a2=vfmaq_n_f32(a2,vaddq_f32(vld1q_f32(rm+8),vld1q_f32(rp+8)),zd);
                a3=vfmaq_n_f32(a3,vaddq_f32(vld1q_f32(rm+12),vld1q_f32(rp+12)),zd);
            }
            vst1q_f32(out_row+x,a0);
            vst1q_f32(out_row+x+4,a1);
            vst1q_f32(out_row+x+8,a2);
            vst1q_f32(out_row+x+12,a3);
        }
        for(;x+4<=w;x+=4){
            const float* c0=rowp+(r+x);
            float32x4_t a0=vmulq_n_f32(vld1q_f32(c0),z0);
            for(int d=1;d<=r;d++){
                a0=vfmaq_n_f32(a0,vaddq_f32(vld1q_f32(c0-d),vld1q_f32(c0+d)),kfp[d]);
            }
            vst1q_f32(out_row+x,a0);
        }
#else
        for(;x+16<=w;x+=16){
            const float* c0=rowp+(r+x);
            float a[16];
            for(int k=0;k<16;++k)a[k]=z0*c0[k];
            for(int d=1;d<=r;++d){
                const float zd=kfp[d];
                const float* rm=c0-d;
                const float* rp=c0+d;
                for(int k=0;k<16;++k)a[k]+=zd*(rm[k]+rp[k]);
            }
            std::copy_n(a,16,out_row+x);
        }
#endif
        for(;x<w;x++){
            float acc=z0*rowp[r+x];
            for(int d=1;d<=r;d++)acc+=kfp[d]*(rowp[r+x-d]+rowp[r+x+d]);
            out_row[x]=acc;
        }
    }
    });
    const float* __restrict tmpp=ws.tmp.data();
    run_rows(h,nt,[&](int lo,int hi){
    std::vector<const float*> pm_rows(size_t(r+1)),pp_rows(size_t(r+1));
    for(int y=lo;y<hi;y++){
        const float* p0=tmpp+size_t(y)*size_t(w);
        for(int d=1;d<=r;d++){
            pm_rows[size_t(d)]=tmpp+size_t(nj_col::mirror(y-d,h))*size_t(w);
            pp_rows[size_t(d)]=tmpp+size_t(nj_col::mirror(y+d,h))*size_t(w);
        }
        float* __restrict out_row=dst+size_t(y)*size_t(w);
        int x=0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        for(;x+16<=w;x+=16){
            float32x4_t a0=vmulq_n_f32(vld1q_f32(p0+x),z0);
            float32x4_t a1=vmulq_n_f32(vld1q_f32(p0+x+4),z0);
            float32x4_t a2=vmulq_n_f32(vld1q_f32(p0+x+8),z0);
            float32x4_t a3=vmulq_n_f32(vld1q_f32(p0+x+12),z0);
            for(int d=1;d<=r;d++){
                const float zd=kfp[d];
                const float* pm=pm_rows[size_t(d)]+x;
                const float* pp=pp_rows[size_t(d)]+x;
                a0=vfmaq_n_f32(a0,vaddq_f32(vld1q_f32(pm),vld1q_f32(pp)),zd);
                a1=vfmaq_n_f32(a1,vaddq_f32(vld1q_f32(pm+4),vld1q_f32(pp+4)),zd);
                a2=vfmaq_n_f32(a2,vaddq_f32(vld1q_f32(pm+8),vld1q_f32(pp+8)),zd);
                a3=vfmaq_n_f32(a3,vaddq_f32(vld1q_f32(pm+12),vld1q_f32(pp+12)),zd);
            }
            vst1q_f32(out_row+x,a0);
            vst1q_f32(out_row+x+4,a1);
            vst1q_f32(out_row+x+8,a2);
            vst1q_f32(out_row+x+12,a3);
        }
        for(;x+4<=w;x+=4){
            float32x4_t a0=vmulq_n_f32(vld1q_f32(p0+x),z0);
            for(int d=1;d<=r;d++){
                a0=vfmaq_n_f32(a0,vaddq_f32(vld1q_f32(pm_rows[size_t(d)]+x),vld1q_f32(pp_rows[size_t(d)]+x)),kfp[d]);
            }
            vst1q_f32(out_row+x,a0);
        }
#else
        for(;x+16<=w;x+=16){
            float a[16];
            for(int k=0;k<16;++k)a[k]=z0*p0[x+k];
            for(int d=1;d<=r;++d){
                const float zd=kfp[d];
                const float* pm=pm_rows[size_t(d)]+x;
                const float* pp=pp_rows[size_t(d)]+x;
                for(int k=0;k<16;++k)a[k]+=zd*(pm[k]+pp[k]);
            }
            std::copy_n(a,16,out_row+x);
        }
#endif
        for(;x<w;x++){
            float acc=z0*p0[x];
            for(int d=1;d<=r;d++)acc+=kfp[d]*(pm_rows[size_t(d)][x]+pp_rows[size_t(d)][x]);
            out_row[x]=acc;
        }
    }
    });
}
inline P flat_smooth(const P& in,int h,int w,double s,nj_col::WorkerWorkspace& ws,int nt) {
    P out(in.size());smooth_flat_into(in.data(),out.data(),h,w,s,ws,nt);return out;
}

inline P wblur(const P& src, const P& w, const P& den, int h, int w_px, double sig, nj_col::WorkerWorkspace& ws,int nt) {
    if (sig <= 1e-6) return src;
    P prod(src.size());
    for (size_t i = 0; i < src.size(); ++i) prod[i] = src[i] * w[i];
    P out = flat_smooth(prod, h, w_px, sig, ws, nt);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = (den[i] > 1e-8f) ? (out[i] / den[i]) : 0.0f;
    }
    return out;
}

struct UnitMap{
    static constexpr int X=32,Y=8;
    int nr,nc;std::vector<int> pref;
    UnitMap(const P& w,int h,int width):nr((h+Y-1)/Y),nc((width+X-1)/X),pref(size_t(nr+1)*(nc+1),0){
        for(int y=0;y<nr;++y)for(int x=0;x<nc;++x){
            uint32_t diff=0;for(int i=y*Y;i<std::min(h,(y+1)*Y);++i){
                const auto* p=w.data()+size_t(i)*width;
                for(int j=x*X;j<std::min(width,(x+1)*X);++j)diff|=std::bit_cast<uint32_t>(p[j])^0x3f800000u;
            }
            const size_t b=size_t(y)*(nc+1)+x;pref[b+nc+2]=(diff!=0)+pref[b+1]+pref[b+nc+1]-pref[b];
        }
    }
    bool flat(int ya,int xa,int yb,int xb)const{
        const int y=std::max(0,ya)/Y,x=std::max(0,xa)/X;
        const int ey=std::min(nr,(yb+Y-1)/Y),ex=std::min(nc,(xb+X-1)/X);const int w=nc+1;
        return pref[size_t(ey)*w+ex]+pref[size_t(y)*w+x]==pref[size_t(ey)*w+x]+pref[size_t(y)*w+ex];
    }
    P smooth(const P& w,int h,int width,double sigma,nj_col::WorkerWorkspace& ws,int nt){
        const int r=int(std::ceil(3*sigma));
        // The reference compiles the final 1–3 scalar columns separately from
        // its explicit NEON FMA loop. Retain that entire path for mixed widths.
        if((width&3)||h<2*r+1||width<2*r+1||2*pref.back()>nr*nc)return flat_smooth(w,h,width,sigma,ws,nt);
        std::vector<double> raw(2*r+1);double sum=0.;
        for(int k=-r;k<=r;k++)sum+=raw[r+k]=std::exp(-.5*k*k/(sigma*sigma));
        P ker(r+1);for(int k=0;k<=r;k++)ker[k]=float(raw[r+k]/sum);
        auto constant=[&](float in){float a=ker[0]*in;for(int d=1;d<=r;++d)a=std::fma(ker[d],in+in,a);return a;};
        float a0=constant(1.f),b0=constant(a0);P out(w.size(),b0);
        if(!pref.back())return out;
        P mid(w.size(),a0);
        run_rows(h,nt,[&](int lo,int hi){for(int y=lo;y<hi;y++){
            const float* row=w.data()+size_t(y)*width;float* to=mid.data()+size_t(y)*width;
            for(int l=0;l<width;l+=X){
                const int end=std::min(width,l+X);if(flat(y,l-r,y+1,end+r))continue;
                for(int x=l;x<end;++x){float a=ker[0]*row[x];
                    if(x>=r&&x+r<width){for(int d=1;d<=r;d++)a=std::fma(ker[d],row[x-d]+row[x+d],a);}
                    else for(int d=1;d<=r;d++)a=std::fma(ker[d],row[nj_col::mirror(x-d,width)]+row[nj_col::mirror(x+d,width)],a);
                    to[x]=a;
                }
            }
        }});
        run_rows(h,nt,[&](int lo,int hi){
            std::vector<const float*> left(r+1),right(r+1);
            for(int y=lo;y<hi;y++){const float* row=mid.data()+size_t(y)*width;float* to=out.data()+size_t(y)*width;
                for(int d=1;d<=r;d++){left[d]=mid.data()+size_t(nj_col::mirror(y-d,h))*width;right[d]=mid.data()+size_t(nj_col::mirror(y+d,h))*width;}
                for(int l=0;l<width;l+=X){const int end=std::min(width,l+X);
                    if(flat(y-r,l-r,y+r+1,end+r))continue;
                    for(int x=l;x<end;x++){
                        float a=ker[0]*row[x];for(int d=1;d<=r;d++)a=std::fma(ker[d],left[d][x]+right[d][x],a);
                        to[x]=a;
                    }
                }
            }
        });return out;
    }
};

struct RegressionGeometry {
    struct Coef { int offset; double k,ku,kt; };
    double sy=2.,sx=2.,sw=0.,mx=0.,my=0.,xx=0.,xy=0.,yy=0.,det=0.,lever=0.;
    bool ready=false;
    std::vector<Coef> coef;
};
inline Estimate measured_cached(const P& src,int H,int W,double y,double x,int colour,
    const Taps& taps,const std::vector<float>& gauss,int rad,double readvar,double shot,double sat,
    RegressionGeometry* cache) {
    auto orig=[&]{return measured(src,H,W,y,x,colour,taps,gauss,rad,readvar,shot,sat);};
    if(!(x>=double(rad+1) && y>=double(rad+1) && x<double(W-rad-1) && y<double(H-rad-1)))return orig();
    const int cy=int(std::floor(y+.5)),cx=int(std::floor(x+.5)),ph=(cy%6)*6+cx%6;
    const double sy=y-double(cy),sx=x-double(cx);
    auto& p=cache[ph*3+colour];
    if(sx!=p.sx || sy!=p.sy){p.sx=sx;p.sy=sy;p.ready=false;return orig();}
    if(!p.ready){
        const int nk=2*rad+1;
        const float* ky=gauss.data()+std::clamp(int(std::lround((sy+.5)*64.)),0,64)*nk+rad;
        const float* kx=gauss.data()+std::clamp(int(std::lround((sx+.5)*64.)),0,64)*nk+rad;
        double sw=0.,xx=0.,xy=0.,yy=0.,mx=0.,my=0.;
        p.coef.clear();p.coef.reserve(taps[ph][colour].size());
        for(const auto& d:taps[ph][colour]){
            const double k=double(ky[d.dy])*double(kx[d.dx]);
            const double u=double(d.dx)-sx,t=double(d.dy)-sy;
            p.coef.push_back({d.dy*W+d.dx,k,k*u,k*t});
            sw+=k;mx+=k*u;my+=k*t;xx+=k*u*u;xy+=k*u*t;yy+=k*t*t;
        }
        if(!(sw>0.))return orig();
        mx/=sw;my/=sw;xx=xx/sw-mx*mx;xy=xy/sw-mx*my;yy=yy/sw-my*my;
        p.sw=sw;p.mx=mx;p.my=my;p.xx=xx;p.xy=xy;p.yy=yy;p.det=xx*yy-xy*xy;
        if(!(p.det>double(std::numeric_limits<float>::epsilon())*(xx+yy)*(xx+yy)))return orig();
        p.lever=(yy*mx*mx-2.*xy*mx*my+xx*my*my)/p.det;
        p.ready=true;
    }
    const float* row=src.data()+size_t(cy)*W+cx;
    double sv=0.,xv=0.,yv=0.;
    for(const auto& tap:p.coef){
        const double v=row[tap.offset];
        if(!std::isfinite(v) || v>=sat)return orig();
        sv+=tap.k*v;xv+=tap.ku*v;yv+=tap.kt*v;
    }
    sv/=p.sw;xv=xv/p.sw-p.mx*sv;yv=yv/p.sw-p.my*sv;
    const double gx=(p.yy*xv-p.xy*yv)/p.det,gy=(p.xx*yv-p.xy*xv)/p.det;
    const double value=sv-gx*p.mx-gy*p.my;
    return {value,std::max(1e-18,readvar+shot*std::max(0.,sv))*(1.+p.lever)/p.sw,true};
}

// Eight distinct sensor positions in the same ordered CFA footprint. Accumulation
// proceeds through the original taps; each FP64 lane represents one output site.
inline void hq40_fold8(const float* src,int width,int cy,int cx,const RegressionGeometry& p,
                       double rv,double shot,double sat,Estimate* output,uint8_t* enabled) {
    double sums[8]{},xs[8]{},ys[8]{};uint32_t ok[8]{1,1,1,1,1,1,1,1};
    const float* center=src+size_t(cy)*width+cx;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    float64x2_t sv[4]{},xv[4]{},yv[4]{};uint32x4_t ok0=vdupq_n_u32(~0u),ok1=ok0;
    for(const auto& t:p.coef){
        const float* s=center+t.offset;
        const float32x4_t v0=vld2q_f32(s).val[0],v1=vld2q_f32(s+8).val[0];
        // The saturation bound used here originated as a float, and NaNs must
        // return to the reference's per-tap finite check.
        ok0=vandq_u32(ok0,vandq_u32(vcltq_f32(v0,vdupq_n_f32(float(sat))),vcgeq_f32(v0,vdupq_n_f32(-FLT_MAX))));
        ok1=vandq_u32(ok1,vandq_u32(vcltq_f32(v1,vdupq_n_f32(float(sat))),vcgeq_f32(v1,vdupq_n_f32(-FLT_MAX))));
        float64x2_t vs[]={vcvt_f64_f32(vget_low_f32(v0)),vcvt_high_f64_f32(v0),vcvt_f64_f32(vget_low_f32(v1)),vcvt_high_f64_f32(v1)};
        for(int j=0;j<4;++j){sv[j]=vfmaq_n_f64(sv[j],vs[j],t.k);xv[j]=vfmaq_n_f64(xv[j],vs[j],t.ku);yv[j]=vfmaq_n_f64(yv[j],vs[j],t.kt);}
    }
    vst1q_u32(ok,ok0);vst1q_u32(ok+4,ok1);
    for(int j=0;j<4;j++){vst1q_f64(sums+2*j,sv[j]);vst1q_f64(xs+2*j,xv[j]);vst1q_f64(ys+2*j,yv[j]);}
#else
    const float sat_f=float(sat);
    for(const auto& t:p.coef){
        const float* s=center+t.offset;
        for(int j=0;j<8;++j){
            const float vf=s[2*j];
            if(!(vf<sat_f && vf>=-FLT_MAX)) ok[j]=0;
            const double v=double(vf);
            sums[j]+=t.k*v; xs[j]+=t.ku*v; ys[j]+=t.kt*v;
        }
    }
#endif
    for(int j=0;j<8;j++){
        enabled[j*3]=!!ok[j];if(!ok[j])continue;
        double a=sums[j]/p.sw,xx=xs[j]/p.sw-p.mx*a,yy=ys[j]/p.sw-p.my*a;
        const double gx=(p.yy*xx-p.xy*yy)/p.det,gy=(p.xx*yy-p.xy*xx)/p.det;
        const double value=a-gx*p.mx-gy*p.my;
        output[j*3]={value,std::max(1e-18,rv+shot*std::max(0.,a))*(1.+p.lever)/p.sw,true};
    }
}

inline void quant_fold4(const P& src,int h,int w,const double* xx,const double* yy,const Taps& taps,int colour,const std::vector<double>& coeff,
                        double rv,double shot,double sat,Estimate* out,uint8_t* enabled){
    int cy=0,cx=0,id=-1;double sx[4],sy[4];
    for(int i=0;i<4;i++){
        if(!(xx[i]>=7.&&xx[i]<w-7.&&yy[i]>=7.&&yy[i]<h-7.))return;
        int x=int(std::floor(xx[i]+.5)),y=int(std::floor(yy[i]+.5));sx[i]=xx[i]-x;sy[i]=yy[i]-y;
        int qx=int(std::lround((sx[i]+.5)*64.)),qy=int(std::lround((sy[i]+.5)*64.));
        if(i==0){cx=x;cy=y;id=qy*65+qx;}else if(x!=cx+2*i||y!=cy||id!=qy*65+qx)return;
    }
    const auto& plan=taps[(cy%6)*6+cx%6][colour];
    const double* kernel=coeff.data()+size_t(id)*169;const float* p=src.data()+size_t(cy)*w+cx;
    double mass=0.;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    using V=float64x2_t;V dx[2]={vld1q_f64(sx),vld1q_f64(sx+2)},dy[2]={vld1q_f64(sy),vld1q_f64(sy+2)};
    V mx[2]{},my[2]{},ax[2]{},xy[2]{},ay[2]{},sv[2]{},xv[2]{},yv[2]{};
    uint32x4_t valid=vdupq_n_u32(~0u);
    for(const auto& d:plan){
        const double k=kernel[(d.dy+6)*13+d.dx+6];
        const float32x4_t input=vld2q_f32(p+d.dy*w+d.dx).val[0];
        valid&=vcltq_f32(input,vdupq_n_f32(float(sat)))&vcgeq_f32(input,vdupq_n_f32(-FLT_MAX));
        V values[2]={vcvt_f64_f32(vget_low_f32(input)),vcvt_high_f64_f32(input)};
        for(int j=0;j<2;j++){const V u=vdupq_n_f64(d.dx)-dx[j],t=vdupq_n_f64(d.dy)-dy[j],ku=k*u,kt=k*t,obs=values[j];
            mx[j]=vfmaq_n_f64(mx[j],u,k);my[j]=vfmaq_n_f64(my[j],t,k);ax[j]=vfmaq_f64(ax[j],ku,u);xy[j]=vfmaq_f64(xy[j],ku,t);ay[j]=vfmaq_f64(ay[j],kt,t);
            sv[j]=vfmaq_n_f64(sv[j],obs,k);xv[j]=vfmaq_f64(xv[j],ku,obs);yv[j]=vfmaq_f64(yv[j],kt,obs);}
        mass+=k;
    }
    for(int i=0;i<4;i++){if(!valid[i])continue;int j=i/2,l=i&1;double x=mx[j][l]/mass,y=my[j][l]/mass,v=sv[j][l]/mass;
        double a=ax[j][l]/mass-x*x,b=xy[j][l]/mass-x*y,c=ay[j][l]/mass-y*y;
        double px=xv[j][l]/mass-x*v,py=yv[j][l]/mass-y*v,det=a*c-b*b;
        if(!(det>double(std::numeric_limits<float>::epsilon())*(a+c)*(a+c)))continue;
        const double gx=(c*px-b*py)/det,gy=(a*py-b*px)/det,lv=(c*x*x-2.*b*x*y+a*y*y)/det;
        out[3*i]={v-gx*x-gy*y,std::max(1e-18,rv+shot*std::max(0.,v))*(1.+lv)/mass,true};enabled[3*i]=1;
    }
#else
    double mx[4]{},my[4]{},ax[4]{},xy[4]{},ay[4]{},sv[4]{},xv[4]{},yv[4]{};
    uint32_t valid[4]{1,1,1,1};
    const float sat_f=float(sat);
    for(const auto& d:plan){
        const double k=kernel[(d.dy+6)*13+d.dx+6];
        const float* s=p+d.dy*w+d.dx;
        for(int i=0;i<4;i++){
            const float vf=s[2*i];
            if(!(vf<sat_f && vf>=-FLT_MAX)) valid[i]=0;
            const double u=double(d.dx)-sx[i],t=double(d.dy)-sy[i],ku=k*u,kt=k*t,obs=double(vf);
            mx[i]+=k*u;my[i]+=k*t;ax[i]+=ku*u;xy[i]+=ku*t;ay[i]+=kt*t;
            sv[i]+=k*obs;xv[i]+=ku*obs;yv[i]+=kt*obs;
        }
        mass+=k;
    }
    for(int i=0;i<4;i++){if(!valid[i])continue;double x=mx[i]/mass,y=my[i]/mass,v=sv[i]/mass;
        double a=ax[i]/mass-x*x,b=xy[i]/mass-x*y,c=ay[i]/mass-y*y;
        double px=xv[i]/mass-x*v,py=yv[i]/mass-y*v,det=a*c-b*b;
        if(!(det>double(std::numeric_limits<float>::epsilon())*(a+c)*(a+c)))continue;
        const double gx=(c*px-b*py)/det,gy=(a*py-b*px)/det,lv=(c*x*x-2.*b*x*y+a*y*y)/det;
        out[3*i]={v-gx*x-gy*y,std::max(1e-18,rv+shot*std::max(0.,v))*(1.+lv)/mass,true};enabled[3*i]=1;
    }
#endif
}

} // namespace detail_flow

// Flow-aligned 3-scale debiased pair-conservative chroma exchange on native 1x bands.
// Uses shared 6x6 CFA local-linear MLS observations warped onto disjoint folds A and B,
// unnormalized fold exposure mass M_i, chi-square warp reliability C_i, finite-window SE
// debiasing across dyadic half-grid scales {1.5, 3.5, 7.5} half-px, and doubly-stochastic
// symmetric pair flux exchange (exact zero sum on half-grid + pointwise luma conservation).
inline void refine_flow(
    float* rgb, int H, int W, const uint8_t (&cf)[6][6],
    const std::vector<std::vector<float>>& raw,
    const std::vector<std::vector<float>>& fy,
    const std::vector<std::vector<float>>& fx,
    const std::vector<std::vector<float>>& mw,
    const std::vector<uint8_t>& duplicate,
    const float* sat,
    double rv, double shot,
    const float wb[3], const float lca[4], const std::vector<float>& ois,
    int band_y, double opt_y, double opt_x, double inv_rad,
    int core0, int core1, int nt, float strength,detail_flow::FoldBank* make=nullptr,detail_flow::FoldBank* made=nullptr
) {
    using namespace detail_flow;
    const int h = H / 2, w = W / 2;
    const size_t n = size_t(h) * size_t(w);
    if ((!rgb && !make) || h < 4 || w < 4 || strength <= 0.0f) return;

    std::vector<int> fs;
    fs.reserve(raw.size());
    for (size_t f = 0; f < raw.size(); ++f) {
        if (f > 0 && f < duplicate.size() && duplicate[f]) continue;
        if (raw[f].size() != size_t(H) * size_t(W)) continue;
        if (f > 0 && (f >= fy.size() || f >= fx.size() || f >= mw.size() ||
                      fy[f].size() != n || fx[f].size() != n || mw[f].size() != n)) continue;
        fs.push_back(int(f));
    }
    if (fs.size() < 4) return;

    int count[3] = {};
    for (const auto& row : cf) {
        for (uint8_t c : row) {
            if (c > 2u) return;
            ++count[c];
        }
    }
    const int min_cnt = std::min({count[0], count[1], count[2]});
    if (min_cnt < 1) return;

    const double sig = 6.0 / std::sqrt(double(min_cnt));
    const double sig0_h = 0.5 * sig;
    const double sig0_h2 = sig0_h * sig0_h;
    const int rad = int(std::ceil(3.0 * sig));
    const int nk = 2 * rad + 1;
    std::vector<float> gauss(size_t(65 * nk));
    for (int f = 0; f <= 64; ++f) {
        for (int a = -rad; a <= rad; ++a) {
            const double dx = double(a) - (double(f) / 64.0 - 0.5);
            gauss[size_t(f * nk + rad + a)] = float(std::exp(-0.5 * dx * dx / (sig * sig)));
        }
    }

    Taps taps;
    const int by6 = ((band_y % 6) + 6) % 6;
    for (int y = 0; y < 6; ++y) {
        for (int x = 0; x < 6; ++x) {
            for (int dy = -rad; dy <= rad; ++dy) {
                for (int dx = -rad; dx <= rad; ++dx) {
                    const int yy = ((y + dy + by6) % 6 + 6) % 6;
                    const int xx = ((x + dx) % 6 + 6) % 6;
                    taps[size_t(y * 6 + x)][cf[yy][xx]].push_back({dy, dx});
                }
            }
        }
    }

    const double wb_s[3] = {
        std::max(1e-6, double(wb ? wb[0] : 1.0f)),
        std::max(1e-6, double(wb ? wb[1] : 1.0f)),
        std::max(1e-6, double(wb ? wb[2] : 1.0f))
    };
    const double lca_s[4] = {
        lca ? double(lca[0]) : 0.0, lca ? double(lca[1]) : 0.0,
        lca ? double(lca[2]) : 0.0, lca ? double(lca[3]) : 0.0
    };

    HalfFold A=made?std::move(made->a):HalfFold(n),B=made?std::move(made->b):HalfFold(n);
    if(!made){
    bool regular=std::all_of(lca_s,lca_s+4,[](double a){return a==0.;}) &&
                 std::all_of(ois.begin(),ois.end(),[](float a){return a==0.;});
    for(int iy=0;iy<6;iy++)for(int ix=0;ix<6;ix++)regular=regular && cf[iy][ix]==cf[iy&1][ix&1];
    std::array<RegressionGeometry,108> fixed;
    const int seed=(rad+3)&~1,phase=((seed+1)%6)*6+(seed+1)%6;
    if(H<=seed+rad+3||W<=seed+rad+3)regular=false;
    if(regular)for(int ch=0;ch<3;ch++){
        for(int k=0;k<2;k++)(void)measured_cached(raw[fs[0]],H,W,seed+.5,seed+.5,ch,taps,gauss,rad,rv,shot,1.,fixed.data());
        regular=regular && fixed[phase*3+ch].ready;
    }
    bool packet_bayer=(rad==6);
    for(int y=0;y<6;y++)for(int x=0;x<6;x++)packet_bayer&=cf[y][x]==cf[y&1][x&1];
    // Gaussian weights depend only on two 1/64-bin indices. Keep the
    // continuous offsets as FP64 operands inside the original regression.
    std::vector<double> qkernel;
    if(packet_bayer && !regular){
        qkernel.resize(size_t(65)*65*169);
        for(int iy=0;iy<65;iy++)for(int ix=0;ix<65;ix++)for(int y=0;y<13;y++)for(int x=0;x<13;x++)
            qkernel[((iy*65+ix)*13+y)*13+x]=double(gauss[iy*13+y])*double(gauss[ix*13+x]);
    }
    run_rows(h, nt, [&](int y0, int y1) {
        std::vector<RegressionGeometry> ge(fs.size()*108);
        std::vector<Estimate> packet(fs.size()*24);std::vector<uint8_t> valid(fs.size()*24);
        for (int r = y0; r < y1; ++r) {
            for (int c = 0; c < w; ++c) {
                const size_t i = size_t(r) * size_t(w) + size_t(c);
                if(!(c&7)){
                    std::fill(valid.begin(),valid.end(),0);
                    if(regular&&2*r+1-rad>=0&&2*r+1+rad<H&&2*c+1-rad>=0&&2*c+16+rad<W){
                        for(size_t k=0;k<fs.size();k++){
                            const int f=fs[k];bool fixed_flow=true;
                            if(f)for(int j=0;j<8;j++)if(fy[f][i+j]!=0.f||fx[f][i+j]!=0.f){fixed_flow=false;break;}
                            if(!fixed_flow)continue;
                            for(int ch=0;ch<3;ch++)hq40_fold8(raw[f].data(),W,2*r+1,2*c+1,
                                fixed[phase*3+ch],rv,shot,sat?double(sat[f]):1.,packet.data()+k*24+ch,valid.data()+k*24+ch);
                        }
                    }
                }
                if(!qkernel.empty() && (c&3)==0 && c+4<=w){
                    for(size_t k=0;k<fs.size();k++){
                        const int f=fs[k];double dxs[3][4],dys[3][4];
                        for(int l=0;l<4;l++){
                            const double y=2.*double(r)+.5,x=2.*double(c+l)+.5,oy=y-opt_y,ox=x-opt_x;
                            const double radius=(oy*oy+ox*ox)*inv_rad*inv_rad;
                            const double dy=f?2.*double(fy[f][i+l]):0.,dx=f?2.*double(fx[f][i+l]):0.;
                            for(int ch=0;ch<3;ch++){
                                double yy=y+dy,xx=x+dx;
                                if(ch!=1){int b=ch==2?1:0;double lca_v=lca_s[2*b]+lca_s[2*b+1]*radius;
                                    yy+=lca_v*oy;xx+=lca_v*ox;
                                    if(ois.size()>=size_t(f+1)*4){yy+=double(ois[4*f+2*b]);xx+=double(ois[4*f+2*b+1]);}}
                                dxs[ch][l]=xx;dys[ch][l]=yy;
                            }
                        }
                        for(int ch=0;ch<3;ch++)quant_fold4(raw[f],H,W,dxs[ch],dys[ch],taps,ch,qkernel,rv,shot,sat?double(sat[f]):1.,
                            packet.data()+k*24+(c&7)*3+ch,valid.data()+k*24+(c&7)*3+ch);
                    }
                }
                const double y = 2.0 * double(r) + 0.5;
                const double x = 2.0 * double(c) + 0.5;
                const double oy = y - opt_y;
                const double ox = x - opt_x;
                const double r2 = (oy * oy + ox * ox) * inv_rad * inv_rad;
                double sw[2] = {}, s[2][3] = {}, sv[2] = {}, sg[2] = {}, mass[2] = {};
                for (size_t k = 0; k < fs.size(); ++k) {
                    const int f = fs[k];
                    const int g = int(((k + 1u) >> 1u) & 1u);
                    const double supp = (f == 0) ? 1.0 : std::clamp(double(mw[size_t(f)][i]), 0.0, 1.0);
                    if (!(supp > 0.0)) continue;
                    const double dy = (f == 0) ? 0.0 : 2.0 * double(fy[size_t(f)][i]);
                    const double dx = (f == 0) ? 0.0 : 2.0 * double(fx[size_t(f)][i]);
                    if (!std::isfinite(dy + dx)) continue;

                    double ev[3] = {}, v[3] = {};
                    bool good = true;
                    const double sat_f = sat ? double(sat[f]) : 1.0;
                    for (int ch = 0; ch < 3; ++ch) {
                        double sy = y + dy;
                        double sx = x + dx;
                        if (ch != 1) {
                            const int b = (ch == 2) ? 1 : 0;
                            const double k_lca = lca_s[2 * b] + lca_s[2 * b + 1] * r2;
                            sy += k_lca * oy;
                            sx += k_lca * ox;
                            if (ois.size() >= size_t(f + 1) * 4u) {
                                sy += double(ois[size_t(f) * 4u + size_t(b * 2)]);
                                sx += double(ois[size_t(f) * 4u + size_t(b * 2 + 1)]);
                            }
                        }
                        const size_t ix=k*24+(c&7)*3+ch;
                        const auto z = valid[ix]?packet[ix]:measured_cached(raw[size_t(f)], H, W, sy, sx, ch, taps, gauss, rad, rv, shot, sat_f,ge.data()+k*108);
                        if (!z.valid) {
                            good = false;
                            break;
                        }
                        v[ch] = wb_s[ch] * z.v;
                        ev[ch] = wb_s[ch] * wb_s[ch] * z.var;
                    }
                    if (!good) continue;
                    const double tr = ev[0] + 2.0 * ev[1] + ev[2];
                    const double wt = supp / std::max(1e-18, tr);
                    s[g][0] += wt * (v[0] - v[1]);
                    s[g][1] += wt * (v[2] - v[1]);
                    s[g][2] += wt * v[1];
                    sw[g] += wt;
                    sv[g] += wt * wt * tr;
                    sg[g] += wt * wt * ev[1];
                    mass[g] += supp;
                }
                if (sw[0] > 0.0 && sw[1] > 0.0) {
                    for (int g = 0; g < 2; ++g) {
                        auto& Fg = g ? B : A;
                        Fg.q[0][i] = float(s[g][0] / sw[g]);
                        Fg.q[1][i] = float(s[g][1] / sw[g]);
                        Fg.g[i] = float(s[g][2] / sw[g]);
                        Fg.var[i] = float(sv[g] / (sw[g] * sw[g]));
                        Fg.vg[i] = float(sg[g] / (sw[g] * sw[g]));
                        Fg.mass[i] = float(mass[g]);
                    }
                }
            }
        }
    });

    }
    if(make){
        auto &p=make->ready;nj_col::WorkerWorkspace ws;
        p.g.resize(n);p.weight.resize(n);P ev(n),eg(n);
        for(size_t i=0;i<n;i++){
            const double mass=std::min(double(A.mass[i]),double(B.mass[i]));
            const double wi=p.weight[i]=float(std::clamp(mass,0.,1.));
            p.g[i]=float(nj_col::ramp((mass-.15)/.85));p.any|=p.g[i]>0.f;
            if(!(wi>0.))continue;
            double dg=double(A.g[i])-double(B.g[i]);
            ev[i]=float(.25*wi*(double(A.var[i])+double(B.var[i])));
            eg[i]=float(wi*dg*dg/std::max(1e-18,double(A.vg[i])+double(B.vg[i])));
        }
        if(p.any){
            UnitMap support(p.weight,h,w);
            double local_sig=.5*std::sqrt(sig*15.);
            p.sloc=support.smooth(p.weight,h,w,local_sig,ws,nt);
            p.ev=flat_smooth(ev,h,w,local_sig,ws,nt);p.eg=flat_smooth(eg,h,w,local_sig,ws,nt);
            constexpr std::array<double,5> radius={0.,1.5,3.5,7.5,16.};
            for(int l=0;l<4;l++){
                const double pre=radius[l],r=radius[l+1],ta=sig0_h2+pre*pre,tb=sig0_h2+r*r;
                const double kap=sig0_h2*((tb-ta)*(tb-ta))/(ta*tb*(ta+tb));
                p.den[l+1]=support.smooth(p.weight,h,w,r,ws,nt);
                p.den2[l]=support.smooth(p.weight,h,w,2.*r,ws,nt);
                for(size_t i=0;i<n;i++)ev[i]=float(.25*kap*(double(A.var[i])+double(B.var[i])));
                p.km[l]=wblur(ev,p.weight,p.den2[l],h,w,2.*r,ws,nt);
            }
        }
        p.present=true;make->a=std::move(A);make->b=std::move(B);return;
    }
    const bool pf=made&&made->ready.present;
    Pair base{P(n, 0.f), P(n, 0.f)};
    P base_g(n, 0.f);
    run_rows(h, nt, [&](int y0, int y1) {
        for (int r = y0; r < y1; ++r) {
            for (int c = 0; c < w; ++c) {
                const size_t i = size_t(r) * size_t(w) + size_t(c);
                double v0[3] = {};
                for (int j = 0; j < 2; ++j) {
                    for (int k = 0; k < 2; ++k) {
                        const float* p = rgb + 3u * (size_t(2 * r + j) * size_t(W) + size_t(2 * c + k));
                        for (int ch = 0; ch < 3; ++ch) v0[ch] += 0.25 * wb_s[ch] * double(p[ch]);
                    }
                }
                base[0][i] = float(v0[0] - v0[1]);
                base[1][i] = float(v0[2] - v0[1]);
                base_g[i] = float(v0[1]);

            }
        }
    });
    nj_col::WorkerWorkspace ws;
    P g_supp=pf?std::move(made->ready.g):P(n),w_s=pf?std::move(made->ready.weight):P(n);
    bool any_supp=pf && made->ready.any;
    if(!pf)for(size_t i=0;i<n;++i){
        const double m_i = std::min(double(A.mass[i]), double(B.mass[i]));
        w_s[i] = float(std::clamp(m_i, 0.0, 1.0));
        const float gs = float(nj_col::ramp((m_i - 0.15) / 0.85));
        g_supp[i] = gs;
        if (gs > 0.0f) any_supp = true;
    }
    if (!any_supp) return;

    Pair u{P(n, 0.f), P(n, 0.f)};
    if (any_supp) {
        {
            double gsum = 0.0;
            size_t gcnt = 0;
            for (size_t i = 0; i < n; i += 4) {
                if (base_g[i] > 0.0f) {
                    gsum += double(base_g[i]);
                    ++gcnt;
                }
            }
            const float glo = float(std::max(1e-4, 0.30 * (gcnt ? (gsum / double(gcnt)) : 0.01)));
            std::vector<float> rr, rb;
            rr.reserve(n / 16 + 1);
            rb.reserve(n / 16 + 1);
            for (size_t i = 0; i < n; i += 16) {
                if (w_s[i] > 0.2f && base_g[i] >= glo && base_g[i] <= 0.75f) {
                    rr.push_back(base[0][i] / base_g[i]);
                    rb.push_back(base[1][i] / base_g[i]);
                }
            }
            if (rr.size() >= 32) {
                std::nth_element(rr.begin(), rr.begin() + rr.size() / 2, rr.end());
                std::nth_element(rb.begin(), rb.begin() + rb.size() / 2, rb.end());
                const float kr = std::clamp(rr[rr.size() / 2], -0.35f, 0.35f);
                const float kb = std::clamp(rb[rb.size() / 2], -0.35f, 0.35f);
                for (size_t i = 0; i < n; ++i) {
                    base[0][i] -= kr * base_g[i];
                    base[1][i] -= kb * base_g[i];
                    A.q[0][i] -= kr * A.g[i];
                    A.q[1][i] -= kb * A.g[i];
                    B.q[0][i] -= kr * B.g[i];
                    B.q[1][i] -= kb * B.g[i];
                }
            }
        }

        constexpr std::array<double, 5> kPreSig = {0.0, 1.5, 3.5, 7.5, 16.0};
        std::array<Pair, 5> LA, LB;
        std::array<P, 5> den_pre;
        LA[0] = A.q;
        LB[0] = B.q;
        for (size_t lv = 1; lv < 5; ++lv) {
            const P& den_lv = den_pre[lv] = pf?std::move(made->ready.den[lv]):flat_smooth(w_s, h, w, kPreSig[lv], ws, nt);
            for (int c = 0; c < 2; ++c) {
                LA[lv][size_t(c)] = wblur(A.q[size_t(c)], w_s, den_lv, h, w, kPreSig[lv], ws, nt);
                LB[lv][size_t(c)] = wblur(B.q[size_t(c)], w_s, den_lv, h, w, kPreSig[lv], ws, nt);
            }
        }

        // Chi-square warp reliability C_i over high-passed [sig, 15px] opponent + green split residuals.
        const double local_sig = 0.5 * std::sqrt(sig * 15.0);
        P e_d_opp(n,0.f),e_v_opp(pf?0:n),e_chi_g(pf?0:n);
        for (size_t i = 0; i < n; ++i) {
            const double wi = w_s[i];
            if (!(wi > 0.0)) continue;
            double diff_o = 0.0;
            for (int c = 0; c < 2; ++c) {
                const double ha = double(LA[0][size_t(c)][i]) - double(LA[3][size_t(c)][i]);
                const double hb = double(LB[0][size_t(c)][i]) - double(LB[3][size_t(c)][i]);
                diff_o += (ha - hb) * (ha - hb);
            }
            const double dg = double(A.g[i]) - double(B.g[i]);
            e_d_opp[i] = float(0.25 * wi * diff_o);
            if(pf)continue;
            e_v_opp[i] = float(0.25 * wi * (double(A.var[i]) + double(B.var[i])));
            e_chi_g[i] = float(wi * dg * dg / std::max(1e-18, double(A.vg[i]) + double(B.vg[i])));
        }
        const P sloc = pf?std::move(made->ready.sloc):flat_smooth(w_s, h, w, local_sig, ws, nt);
        e_d_opp = flat_smooth(e_d_opp, h, w, local_sig, ws, nt);
        e_v_opp = pf?std::move(made->ready.ev):flat_smooth(e_v_opp, h, w, local_sig, ws, nt);
        e_chi_g = pf?std::move(made->ready.eg):flat_smooth(e_chi_g, h, w, local_sig, ws, nt);

        P cred(n, 0.f);
        for (size_t i = 0; i < n; ++i) {
            if (e_d_opp[i] > 0.0f && e_v_opp[i] > 0.0f && sloc[i] > 1e-6f) {
                const double r_opp = std::min(1.0, double(e_v_opp[i]) / std::max(1e-18, double(e_d_opp[i])));
                const double r_grn = std::min(1.0, double(sloc[i]) / std::max(1e-18, double(e_chi_g[i])));
                cred[i] = float(r_opp * r_grn);
            }
        }

        const double gamma_max = 0.92 * nj_col::ramp(double(strength) / 0.70);
        const double near_h = 0.50;
        const P fine0 = flat_smooth(base[0], h, w, near_h, ws, nt);
        const P fine1 = flat_smooth(base[1], h, w, near_h, ws, nt);
        std::vector<double> cur0(n), cur1(n), nxt0(n), nxt1(n);
        for (size_t i = 0; i < n; ++i) {
            cur0[i] = double(fine0[i]);
            cur1[i] = double(fine1[i]);
        }

        constexpr std::array<double, 4> kRadii = {1.5, 3.5, 7.5, 16.0};
        constexpr std::array<int, 4> kStrides = {1, 2, 4, 8};

        struct EdgeTap {
            int dy = 0;
            int dx = 0;
            double w = 0.0;
            double v_scale = 0.0;
        };

        P p_raw(n), d_raw(n), k_raw(pf?0:n), gamma_l(n, 0.f), gamma_lv0(n, 0.f);
        for (int lv = 0; lv < 4; ++lv) {
            const double r_lv = kRadii[size_t(lv)];
            const double pre_lv = kPreSig[size_t(lv)];
            const double tau_a2 = sig0_h2 + pre_lv * pre_lv;
            const double tau_b2 = sig0_h2 + r_lv * r_lv;
            const double kappa_band = sig0_h2 * ((tau_b2 - tau_a2) * (tau_b2 - tau_a2)) /
                                      (tau_a2 * tau_b2 * (tau_a2 + tau_b2));
            for (size_t i = 0; i < n; ++i) {
                const double da0 = double(LA[size_t(lv)][0][i]) - double(LA[size_t(lv + 1)][0][i]);
                const double da1 = double(LA[size_t(lv)][1][i]) - double(LA[size_t(lv + 1)][1][i]);
                const double db0 = double(LB[size_t(lv)][0][i]) - double(LB[size_t(lv + 1)][0][i]);
                const double db1 = double(LB[size_t(lv)][1][i]) - double(LB[size_t(lv + 1)][1][i]);
                p_raw[i] = float(da0 * db0 + da1 * db1);
                d_raw[i] = float(0.25 * ((da0 - db0) * (da0 - db0) + (da1 - db1) * (da1 - db1)));
                if(!pf)k_raw[i] = float(0.25 * kappa_band * (double(A.var[i]) + double(B.var[i])));
            }
            const double win_sig_s = r_lv;
            const double win_sig_n = 2.0 * r_lv;
            const P& den_s = den_pre[lv+1];
            const P den_n = pf?std::move(made->ready.den2[lv]):flat_smooth(w_s, h, w, win_sig_n, ws, nt);
            const P P_m = wblur(p_raw, w_s, den_s, h, w, win_sig_s, ws, nt);
            const P D_m = wblur(d_raw, w_s, den_n, h, w, win_sig_n, ws, nt);
            const P K_m = pf?std::move(made->ready.km[lv]):wblur(k_raw, w_s, den_n, h, w, win_sig_n, ws, nt);

            const double n_ind_base = 1.0 + (2.0 * win_sig_s * win_sig_s) / tau_a2;
            const double n_ind_cap = std::max(1.0, double(h) * double(w) / (6.283185307179586 * tau_a2));
            bool any_gamma = false;
            for (size_t i = 0; i < n; ++i) {
                const double gs = double(g_supp[i]);
                const double ci = double(cred[i]);
                if (!(gs > 0.0 && ci > 0.0)) {
                    gamma_l[i] = 0.0f;
                    continue;
                }
                const double n_ind = std::max(1.0, std::min(n_ind_cap, n_ind_base * std::clamp(double(den_s[i]), 0.1, 1.0)));
                const double n_null = std::max(double(D_m[i]), double(K_m[i]));
                const double se_h0 = std::sqrt(2.0 / n_ind) * n_null;
                const double s_net = std::max(0.0, double(P_m[i]) - 1.25 * se_h0);
                const double n_eff = std::min(double(D_m[i]), 1.25 * double(K_m[i]));
                const double snr_taper = nj_col::ramp((4.0 - s_net / std::max(1e-18, n_eff)) / 3.2);
                const float g_val = float(gamma_max * gs * ci * snr_taper * (n_eff / (s_net + n_eff + 1e-18)));
                gamma_l[i] = g_val;
                if (g_val > 0.0f) any_gamma = true;
            }
            if (lv == 0) gamma_lv0 = gamma_l;
            if (!any_gamma) continue;

            const int stride = kStrides[size_t(lv)];
            std::vector<EdgeTap> edges;
            edges.reserve(44);
            double w_sum = 0.0;
            for (int py = -3; py <= 3; ++py) {
                for (int px = -3; px <= 3; ++px) {
                    const int d2_lat = py * py + px * px;
                    if (d2_lat < 1 || d2_lat > 13) continue;
                    const int dy = stride * py;
                    const int dx = stride * px;
                    const double d2 = double(dy * dy + dx * dx);
                    const double wt = std::exp(-0.5 * d2 / (r_lv * r_lv));
                    const double v_sc = (sig0_h2 / tau_a2) * (1.0 - std::exp(-d2 / (4.0 * tau_a2)));
                    edges.push_back({dy, dx, wt, v_sc});
                    w_sum += wt;
                }
            }
            for (auto& e : edges) e.w /= w_sum;

            const float* __restrict ta0 = LA[size_t(lv)][0].data();
            const float* __restrict ta1 = LA[size_t(lv)][1].data();
            const float* __restrict tb0 = LB[size_t(lv)][0].data();
            const float* __restrict tb1 = LB[size_t(lv)][1].data();
            const float* __restrict ga = A.g.data();
            const float* __restrict gb = B.g.data();
            const float* __restrict va = A.var.data();
            const float* __restrict vb = B.var.data();
            const float* __restrict vga = A.vg.data();
            const float* __restrict vgb = B.vg.data();
            const float* __restrict gm = gamma_l.data();

            run_rows(h, nt, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    for (int x = 0; x < w; ++x) {
                        constexpr int batch=16;
                        if(y>=3*stride && y+3*stride<h && x>=3*stride && x+batch+3*stride<=w){
                            double dr[batch]{},db[batch]{},gi[batch],c0i[batch],c1i[batch];
                            const size_t start=size_t(y)*w+x;
                            for(int lane=0;lane<batch;++lane){
                                gi[lane]=double(gm[start+lane]);c0i[lane]=cur0[start+lane];c1i[lane]=cur1[start+lane];
                            }
                            for(const auto& e:edges) {
                                const size_t neighbor=size_t(y+e.dy)*w+x+e.dx;
                                for(int lane=0;lane<batch;++lane){
                                    const size_t i=start+lane,j=neighbor+lane;
                                    const double gj=double(gm[j]);
                                    if(!(gi[lane]>0.) || !(gj>0.))continue;
                                    const double v_ij = e.v_scale * (double(va[i]) + double(va[j]) + double(vb[i]) + double(vb[j]));
                            if (!(v_ij > 0.0)) continue;
                            const double c_ij = double(ta0[i] - ta0[j]) * double(tb0[i] - tb0[j]) +
                                                double(ta1[i] - ta1[j]) * double(tb1[i] - tb1[j]);
                            const double vg_ij = e.v_scale * (double(vga[i]) + double(vga[j]) + double(vgb[i]) + double(vgb[j]));
                            const double g_ij = double(ga[i] - ga[j]) * double(gb[i] - gb[j]);
                            const double step_e = std::max(0.0, c_ij - 0.80 * v_ij) +
                                                  0.50 * std::max(0.0, g_ij - 2.5 * vg_ij);
                            const double s_ij = v_ij / (v_ij + step_e);
                            const double mob = (2.0 * gi[lane] * gj) / (gi[lane] + gj);
                            const double k_ij = e.w * mob * s_ij;
                            dr[lane] += k_ij * (cur0[j] - c0i[lane]);
                            db[lane] += k_ij * (cur1[j] - c1i[lane]);
                                }
                            }
                            for(int lane=0;lane<batch;++lane){
                                nxt0[start+lane]=(gi[lane]>0.)?c0i[lane]+dr[lane]:c0i[lane];
                                nxt1[start+lane]=(gi[lane]>0.)?c1i[lane]+db[lane]:c1i[lane];
                            }
                            x+=batch-1;continue;
                        }
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        const double gi = double(gm[i]);
                        if (!(gi > 0.0)) {
                            nxt0[i] = cur0[i];
                            nxt1[i] = cur1[i];
                            continue;
                        }
                        double dr = 0.0, db = 0.0;
                        const double c0i = cur0[i], c1i = cur1[i];
                        for (const auto& e : edges) {
                            const int yy = y + e.dy;
                            const int xx = x + e.dx;
                            if (unsigned(yy) >= unsigned(h) || unsigned(xx) >= unsigned(w)) continue;
                            const size_t j = size_t(yy) * size_t(w) + size_t(xx);
                            const double gj = double(gm[j]);
                            if (!(gj > 0.0)) continue;
                            const double v_ij = e.v_scale * (double(va[i]) + double(va[j]) + double(vb[i]) + double(vb[j]));
                            if (!(v_ij > 0.0)) continue;
                            const double c_ij = double(ta0[i] - ta0[j]) * double(tb0[i] - tb0[j]) +
                                                double(ta1[i] - ta1[j]) * double(tb1[i] - tb1[j]);
                            const double vg_ij = e.v_scale * (double(vga[i]) + double(vga[j]) + double(vgb[i]) + double(vgb[j]));
                            const double g_ij = double(ga[i] - ga[j]) * double(gb[i] - gb[j]);
                            const double step_e = std::max(0.0, c_ij - 0.80 * v_ij) +
                                                  0.50 * std::max(0.0, g_ij - 2.5 * vg_ij);
                            const double s_ij = v_ij / (v_ij + step_e);
                            const double mob = (2.0 * gi * gj) / (gi + gj);
                            const double k_ij = e.w * mob * s_ij;
                            dr += k_ij * (cur0[j] - c0i);
                            db += k_ij * (cur1[j] - c1i);
                        }
                        nxt0[i] = c0i + dr;
                        nxt1[i] = c1i + db;
                    }
                }
            });
            cur0.swap(nxt0);
            cur1.swap(nxt1);
        }

        for (size_t i = 0; i < n; ++i) {
            const double df0 = 0.85 * double(gamma_lv0[i]) * (double(base[0][i]) - double(fine0[i]));
            const double df1 = 0.85 * double(gamma_lv0[i]) * (double(base[1][i]) - double(fine1[i]));
            u[0][i] = float(cur0[i] - double(fine0[i]) - df0);
            u[1][i] = float(cur1[i] - double(fine1[i]) - df1);
        }
    }

    const int cy0 = std::clamp(core0, 0, H);
    const int cy1 = std::clamp(core1, cy0, H);
    const double dg_den = 2.0 + wb_s[1] / wb_s[0] + wb_s[1] / wb_s[2];
    run_rows(cy1 - cy0, nt, [&](int dy0, int dy1) {
        for (int y = cy0 + dy0; y < cy0 + dy1; ++y) {
            const double hy = (double(y) - 0.5) * 0.5;
            for (int x = 0; x < W; ++x) {
                const double hx = (double(x) - 0.5) * 0.5;
                const double dr = nj_col::bil(u[0], h, w, hx, hy);
                const double db = nj_col::bil(u[1], h, w, hx, hy);
                if (dr == 0.0 && db == 0.0) continue;
                const double dg = -(dr / wb_s[0] + db / wb_s[2]) / dg_den;
                const double dd0 = (dr + wb_s[1] * dg) / wb_s[0];
                const double dd2 = (db + wb_s[1] * dg) / wb_s[2];
                float* px = rgb + 3u * (size_t(y) * size_t(W) + size_t(x));
                const float r0 = px[0], g0 = px[1], b0 = px[2];
                const float r1 = r0 + float(dd0);
                const float b1 = b0 + float(dd2);
                const float g1 = float(double(g0) - 0.5 * ((double(r1) - double(r0)) + (double(b1) - double(b0))));
                px[0] = r1;
                px[1] = g1;
                px[2] = b1;
            }
        }
    });
}
} // namespace nj_noise
