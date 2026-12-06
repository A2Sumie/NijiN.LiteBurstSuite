#pragma once
#include "sub100_task_qos.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <utility>
#include <vector>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#include "heraw_xtrans_refine.hpp"

namespace nj_col {
using P=std::vector<float>;
using RGB=std::array<P,3>;
using Shift=std::array<double,2>;
// A continuous, oblique sub-lattice stroke can enter a pixel along one lattice
// edge and leave along a diagonal. Require evidence on both sides of the centre.
inline bool ridge_witness(const float* plane,int h,int w,int y,int x,float center,float background,float sigma,float sat_ceil=.985f){
    if(y<1||x<1||y+1>=h||x+1>=w||center>=sat_ceil)return false;
    const double d=center-background;
    if(!(d>0))return false;
    std::array<int,8> vx{},vy{};int n=0;
    const double cut=std::max(2.4*double(sigma),.32*d);
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)if(i||j){
        if(plane[size_t(y+j)*w+x+i]-background<=cut)continue;
        for(int k=0;k<n;k++){
            int prod=i*vx[k]+j*vy[k];
            if(prod<0 && 4*prod*prod>=(i*i+j*j)*(vx[k]*vx[k]+vy[k]*vy[k]))return true;
        }
        vx[n]=i;vy[n]=j;++n;
    }
    return false;
}
inline double ramp(double x) { return std::clamp(x,0.,1.); }
inline int mirror(int k,int n) { if(n<2)return 0; while(k<0||k>=n) k=k<0?-k:2*n-2-k; return k; }
inline int cfa_period(const uint8_t* cf) noexcept {
    for(int y=0;y<6;y++)for(int x=0;x<6;x++)if(cf[y*6+x]!=cf[(y&1)*6+(x&1)])return 6;
    return 2;
}
inline double cfa_sigma_scale(const uint8_t* cf) noexcept {
    int cnt[3]={0,0,0};
    for(int i=0;i<36;++i)if(cf[i]<3u)++cnt[cf[i]];
    const int mc=std::min({cnt[0],cnt[1],cnt[2]});
    return mc>=1 ? (6./(2.*std::sqrt(double(mc)))) : 1.;
}

// Native texture certificate. A translation or optical attenuation of a
// carrier changes its phase/amplitude but preserves its normalized spatial
// autocovariance. Test *four measured sublattices*, including the two greens.
// The Laplacians remove lighting gradients. These eight lag pairs have no
// common input tap, so white shot/read noise contributes zero in expectation.
struct TextureWitness1x {
    struct View { const float *raw=nullptr,*fy=nullptr,*fx=nullptr; };
    std::array<View,4> views{};
    int h=0,w=0,n=0;
    int period=2,xt_gr0=0,xt_gc0=0;

    TextureWitness1x(int H,int W,const uint8_t (&cf)[6][6],const std::vector<P>& frames,
                     const std::vector<P>& fy,const std::vector<P>& fx,const std::vector<uint8_t>* dup)
        : h(H),w(W),period(cfa_period(&cf[0][0])) {
        if(period==2){
            if(H<28||W<28)return;
        }else if(period==6){
            if(!heraw_xtrans_refine::find_stride3_green_block(cf,xt_gr0,xt_gc0))return;
            if(H<41+xt_gr0||W<41+xt_gc0)return;
        }else{
            return;
        }
        const size_t half=size_t(H/2)*(W/2);
        for(size_t f=0;f<frames.size()&&n<int(views.size());++f){
            if((f&&dup&&f<dup->size()&&(*dup)[f])||frames[f].size()!=size_t(H)*W)continue;
            auto& v=views[n++];v.raw=frames[f].data();
            if(f&&f<fy.size()&&f<fx.size()&&fy[f].size()==half&&fx[f].size()==half){
                v.fy=fy[f].data();v.fx=fx[f].data();
            }
        }
    }
    float shutter(const View& v,int y,int x) const noexcept {
        if(period==6){
            return heraw_xtrans_refine::eval_xtrans_texture_shutter(
                v.raw,v.fy,v.fx,h,w,xt_gr0,xt_gc0,y,x);
        }
        if(v.fy){
            const size_t t=size_t(std::clamp(y/2,0,h/2-1))*(w/2)+std::clamp(x/2,0,w/2-1);
            const float yy=y+2.f*v.fy[t],xx=x+2.f*v.fx[t];
            if(!(yy>=0&&yy<h&&xx>=0&&xx<w))return 0.f;
            y=int(yy+.5f);x=int(xx+.5f);
        }
        const int y0=std::clamp((y-14)&~1,0,h-28), x0=std::clamp((x-14)&~1,0,w-28);
        constexpr int dy[]={0,3,2,1,2,-2,-2,-1},dx[]={3,0,1,2,2,2,1,2};
        float k[4][8]{},q=1.f;
        for(int ph=0;ph<4;++ph){
            float ac[12][12];
            for(int r=0;r<12;++r){
                const float* p=v.raw+size_t(y0+2*r+2+(ph>>1))*w+x0+2+(ph&1);
                for(int c=0;c<12;++c,p+=2)ac[r][c]=p[0]-.25f*(p[-2]+p[2]+p[-2*w]+p[2*w]);
            }
            float en=0.f;
            for(int r=3;r<9;++r)for(int c=3;c<9;++c){
                const float a=ac[r][c];en+=a*a;
                for(int j=0;j<8;++j)k[ph][j]+=a*ac[r+dy[j]][c+dx[j]];
            }
            float m=0.f;for(float z:k[ph])m+=z*z;
            const float amp=std::sqrt(m);
            if(!(amp>0.f))return 0.f;
            // RHS is in standard errors of a null lag estimate (36 pairs).
            q=std::min(q,std::clamp(6.f*amp/(std::sqrt(8.f)*en+1e-24f)-1.f,0.f,1.f));
            if(q==0.f)return 0.f;
            for(float& z:k[ph])z/=amp;
            for(int f=0;f<ph;++f){
                float dot=0.f;for(int j=0;j<8;++j)dot+=k[ph][j]*k[f][j];
                // Shared lag power must exceed the mismatched component.
                const float common=std::max(0.f,dot)*std::max(0.f,dot);
                q=std::min(q,std::clamp(common/std::max(1e-6f,1.f-common)-1.f,0.f,1.f));
                if(q==0.f)return 0.f;
            }
        }
        return q;
    }
    float at(int y,int x) const noexcept {
        if(n<2)return 0.f;
        float a=0.f,b=0.f;
        for(int j=0;j<n;++j){
            const float q=shutter(views[j],y,x);
            if(q>a){b=a;a=q;}else b=std::max(b,q);
            if(b>=1.f)break;
        }
        return b; // Two physical shutters, no counting CFA phases as exposures.
    }
};
struct WorkerWorkspace {
    std::vector<double> kd;
    std::vector<float> kf, row, acc, tmp, p_plane;
    std::vector<int> mx;
    struct CovEntry {
        int phy = -1, phx = -1, h = 0, w = 0;
        double s = 0.0;
        std::shared_ptr<const RGB> cov;
    };
    std::vector<CovEntry> cov_cache;
};
inline void smooth_into(const float* src,float* dst,int h,int w,double s,WorkerWorkspace& ws) {
    if(h<=0||w<=0)return;
    const int r=int(std::ceil(3*s));
    ws.kd.resize(size_t(2*r+1));double sum=0;
    for(int j=-r;j<=r;++j)sum+=ws.kd[size_t(j+r)]=std::exp(-.5*j*j/(s*s));
    ws.kf.resize(size_t(r+1));
    for(int d=0;d<=r;++d)ws.kf[size_t(d)]=float(ws.kd[size_t(r+d)]/sum);
    ws.row.resize(size_t(w+2*r));
    ws.tmp.resize(size_t(h)*size_t(w));
    const float* __restrict kfp=ws.kf.data();
    const float z0=kfp[0];
    for(int y=0;y<h;y++){
        const size_t base=size_t(y)*size_t(w);
        const float* src_row=src+base;
        float* rowp=ws.row.data();
        for(int i=0;i<r;i++)rowp[size_t(i)]=src_row[size_t(mirror(i-r,w))];
        std::copy_n(src_row,size_t(w),rowp+r);
        for(int i=0;i<r;i++)rowp[size_t(r+w+i)]=src_row[size_t(mirror(w+i,w))];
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
    const float* __restrict tmpp=ws.tmp.data();
    std::vector<const float*> pm_rows(size_t(r+1)),pp_rows(size_t(r+1));
    for(int y=0;y<h;y++){
        const float* p0=tmpp+size_t(y)*size_t(w);
        for(int d=1;d<=r;d++){
            pm_rows[size_t(d)]=tmpp+size_t(mirror(y-d,h))*size_t(w);
            pp_rows[size_t(d)]=tmpp+size_t(mirror(y+d,h))*size_t(w);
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
}
inline P smooth(const P& v,int h,int w,double s,WorkerWorkspace& ws) {
    P out(v.size());
    smooth_into(v.data(),out.data(),h,w,s,ws);
    return out;
}
inline P smooth(const P& v,int h,int w,double s) {
    WorkerWorkspace ws;
    return smooth(v,h,w,s,ws);
}
inline double bil(const P& a,int h,int w,double x,double y) {
    x=std::clamp(x,0.,double(w-1));y=std::clamp(y,0.,double(h-1));
    const int i=int(x),j=int(y),ii=std::min(w-1,i+1),jj=std::min(h-1,j+1);double fx=x-i,fy=y-j;
    return (1-fy)*((1-fx)*a[j*w+i]+fx*a[j*w+ii])+fy*((1-fx)*a[jj*w+i]+fx*a[jj*w+ii]);
}
inline std::array<double,4> cubic(double t) {
    const double t2=t*t,t3=t*t2;
    return {-.5*t+t2-.5*t3,1-2.5*t2+1.5*t3,.5*t+2*t2-1.5*t3,-.5*t2+.5*t3};
}
// Skip the colour carrier fit where same-site curvature looks like noise and the
// low-pass R-G and B-G fields are constant. Work on sparse RAW sites, prior to
// copying/applying the multiframe model; exposure scaling cancels in every test.
inline bool quiet_opponents(const P& anchor,int W,int h,int w,int top,int left,const uint8_t* cf,
                            int oy,int ox,double mean){
    if(h<40||w<40)return false;
    int per=2;for(int y=0;y<6;y++)for(int x=0;x<6;x++)if(cf[y*6+x]!=cf[(y&1)*6+(x&1)])per=6;
    P cur;cur.reserve(size_t(h)*w/4);double peak=0;
    for(int y=per;y<h-per;y+=3)for(int x=per;x<w-per;x+=3){
        size_t i=size_t(y+top)*W+x+left;
        double z=2.*anchor[i],dx=std::abs(z-anchor[i-per]-anchor[i+per]),dy=std::abs(z-anchor[i-size_t(per)*W]-anchor[i+size_t(per)*W]);
        cur.push_back(float(dx));cur.push_back(float(dy));peak=std::max({peak,dx,dy});
        if(peak>.25*mean)return false;
    }
    if(cur.size()<100 || peak>.25*mean)return false;
    auto quant=[](P& a,double q){size_t i=size_t(q*(a.size()-1));std::nth_element(a.begin(),a.begin()+i,a.end());return double(a[i]);};
    double mid=std::max(quant(cur,.50),1e-5*mean),tail=quant(cur,.995);
    if(tail>.10*mean || tail>4.5*mid || quant(cur,.999)>5.5*mid)return false;
    constexpr std::array<double,9> g{.1353352832366127,.3246524673583497,.6065306597126334,.8824969025845955,1.,
        .8824969025845955,.6065306597126334,.3246524673583497,.1353352832366127};
    P dr,db;dr.reserve(size_t(h)*w/20);db.reserve(dr.capacity());
    for(int y=7;y<h-7;y+=5)for(int x=7;x<w-7;x+=5){
        double sums[3]{},counts[3]{};
        for(int j=-4;j<=4;j++)for(int k=-4;k<=4;k++){
            int Y=y+top+j,X=x+left+k;int c=cf[((Y+oy)%6)*6+(X+ox)%6];
            double z=g[j+4]*g[k+4];sums[c]+=z*anchor[size_t(Y)*W+X];counts[c]+=z;
        }
        for(int i=0;i<3;i++)sums[i]/=std::max(1e-9,counts[i]);
        dr.push_back(float(sums[0]-sums[1]));db.push_back(float(sums[2]-sums[1]));
    }
    if(dr.size()<32)return false;
    for(P* d:{&dr,&db}){
        auto it=std::minmax_element(d->begin(),d->end());
        if((*it.second-*it.first)>.055*mean)return false;
        double lo=quant(*d,.01),hi=quant(*d,.99);
        if(hi-lo>.025*mean)return false;
    }
    return true;
}
inline double sample(const P& v,int h,int w,double x,double y) {
    const int i=int(std::floor(x)),j=int(std::floor(y));const auto wx=cubic(x-i),wy=cubic(y-j);double a=0;
    for(int n=0;n<4;n++){int yy=mirror(j+n-1,h);for(int m=0;m<4;m++)a+=v[size_t(yy)*w+mirror(i+m-1,w)]*wx[m]*wy[n];}
    return a;
}
// A single shutter has no temporal noise residual.  A blind shot fit can count
// fabric or lettering as shot noise.  On disjoint same-phase triplets, scene
// curvature moves |N(curvature, sigma)| *out* of the lower tail: that tail
// gives an upper limit on noise even when many triplets contain detail.
inline double single_shutter_variance_bound(const P& a,int h,int w,int period,
                                            double read_var,double shot,double mean) {
    const double model=std::max(0.,read_var+shot*mean);
    if(model<=0.)return model;
    P abs_z;
    for(int y=period;y<h-period;y+=3*period+1){
        for(int x=period;x<w-period;x+=3*period+1){
            const int i=y*w+x;
            const int d=(((y/(3*period+1))+(x/(3*period+1)))&1)?period:w*period;
            const double l=a[i-d],v=a[i],r=a[i+d];
            if(!(std::min({l,v,r})>0. && std::max({l,v,r})<.95))continue;
            // Var(v-(l+r)/2) = s(v) + (s(l)+s(r))/4, where s(I)=read+shot*I.
            const double var=1.5*read_var+shot*(v+.25*(l+r));
            if(var>0.)abs_z.push_back(float(std::abs(v-.5*(l+r))/std::sqrt(var)));
        }
    }
    if(abs_z.size()<96)return model;
    const size_t q=abs_z.size()/4;
    std::nth_element(abs_z.begin(),abs_z.begin()+q,abs_z.end());
    // Gaussian |z| Q25=.3186. Back off by three binomial standard errors
    // on the finite count before rejecting the fitted variance.
    const double p=.25-3.*std::sqrt(.25*.75/abs_z.size());
    const double lower=std::sqrt(1.5707963267948966)*p; // conservative half-normal quantile
    const double ratio=std::min(1.,double(abs_z[q])/lower);
    return model*ratio*ratio;
}
inline void gradients(const P& v,int h,int w,P& gx,P& gy) {
    gx.resize(v.size());gy.resize(v.size());
    for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
        const int a=mirror(y-1,h)*w,b=y*w,c=mirror(y+1,h)*w,l=mirror(x-1,w),r=mirror(x+1,w);
        gx[b+x]=.125f*((v[a+r]-v[a+l])+2*(v[b+r]-v[b+l])+(v[c+r]-v[c+l]));
        gy[b+x]=.125f*((v[c+l]-v[a+l])+2*(v[c+x]-v[a+x])+(v[c+r]-v[a+r]));
    }
}
inline bool step(double a,double b,double c,double rx,double ry,Shift& out) {
    const double tr=a+c,reg=1e-6*tr+1e-20;
    const double det=(a+reg)*(c+reg)-b*b;
    if(!(det>1e-24))return false;
    const double dx=std::clamp(((c+reg)*rx-b*ry)/det,-.55,.55);
    const double dy=std::clamp(((a+reg)*ry-b*rx)/det,-.55,.55);
    out[0]=std::clamp(out[0]+dx,-5.,5.);out[1]=std::clamp(out[1]+dy,-5.,5.);
    return dx*dx+dy*dy>.0001;
}
struct Frame {
    P raw;
    P mw;
    Shift init_shift{0.,0.};
};
inline bool extract_warped_tile_frame(
    Frame& dst_frame,
    const P& anc_raw,
    const P& src_raw,
    int H_band, int W_band,
    const P* fy_f, const P* fx_f, const P* mw_f,
    int win_y0, int win_x0, int h_win, int w_win,
    int core_y0_rel, int core_x0_rel, int core_y1_rel, int core_x1_rel,
    int period
) {
    const size_t n = size_t(h_win) * size_t(w_win);
    dst_frame.raw.resize(n);
    auto fill_unshifted = [&]() noexcept {
        dst_frame.mw.clear();
        dst_frame.init_shift = {0., 0.};
        for (int y = 0; y < h_win; ++y) {
            std::copy_n(src_raw.data() + size_t(win_y0 + y) * size_t(W_band) + size_t(win_x0),
                        w_win, dst_frame.raw.data() + size_t(y) * size_t(w_win));
        }
        return true;
    };
    const int Hh = H_band / 2, Wh = W_band / 2;
    const size_t nh = size_t(Hh) * size_t(Wh);
    if (!fy_f || !fx_f || !mw_f || fy_f->size() != nh || fx_f->size() != nh || mw_f->size() != nh || Hh < 1 || Wh < 1) {
        return fill_unshifted();
    }
    auto fill_unshifted_with_mw = [&](double ref_dx, double ref_dy) {
        dst_frame.init_shift = {ref_dx, ref_dy};
        dst_frame.mw.resize(n);
        for (int y = 0; y < h_win; ++y) {
            const int ay = win_y0 + y;
            std::copy_n(src_raw.data() + size_t(ay) * size_t(W_band) + size_t(win_x0),
                        w_win, dst_frame.raw.data() + size_t(y) * size_t(w_win));
            const int ay_anc = std::clamp(int(std::lround(double(ay) - ref_dy)), 0, H_band - 1);
            const int rh = std::clamp(ay_anc / 2, 0, Hh - 1);
            for (int x = 0; x < w_win; ++x) {
                const int ax = win_x0 + x;
                const int ax_anc = std::clamp(int(std::lround(double(ax) - ref_dx)), 0, W_band - 1);
                const int ch_x = std::clamp(ax_anc / 2, 0, Wh - 1);
                const size_t hi = size_t(rh) * size_t(Wh) + size_t(ch_x);
                const double dev = std::hypot(2.0 * double((*fx_f)[hi]) - ref_dx,
                                              2.0 * double((*fy_f)[hi]) - ref_dy);
                const float w_cons = std::isfinite(dev) ? float(ramp((3.5 - dev) / 1.5)) : 0.0f;
                dst_frame.mw[size_t(y) * size_t(w_win) + size_t(x)] = (*mw_f)[hi] * w_cons;
            }
        }
        return true;
    };
    std::vector<float> dys, dxs, dys_all, dxs_all;
    const int cy0 = std::clamp(core_y0_rel, 0, h_win);
    const int cy1 = std::clamp(core_y1_rel, cy0, h_win);
    const int cx0 = std::clamp(core_x0_rel, 0, w_win);
    const int cx1 = std::clamp(core_x1_rel, cx0, w_win);
    size_t total_pts = 0;
    const size_t cap_pts = size_t((cy1 - cy0 + 1) / 2 + 1) * size_t((cx1 - cx0 + 1) / 2 + 1);
    dys.reserve(cap_pts);
    dxs.reserve(cap_pts);
    dys_all.reserve(cap_pts);
    dxs_all.reserve(cap_pts);
    for (int y = cy0; y < cy1; y += 2) {
        const int ay = win_y0 + y;
        const int rh = std::clamp(ay / 2, 0, Hh - 1);
        for (int x = cx0; x < cx1; x += 2) {
            const int ax = win_x0 + x;
            const int ch_x = std::clamp(ax / 2, 0, Wh - 1);
            const size_t hi = size_t(rh) * size_t(Wh) + size_t(ch_x);
            ++total_pts;
            const float m = (*mw_f)[hi];
            const float dy = 2.0f * (*fy_f)[hi];
            const float dx = 2.0f * (*fx_f)[hi];
            if (!std::isfinite(dy + dx)) continue;
            dys_all.push_back(dy);
            dxs_all.push_back(dx);
            if (m < 0.50f) continue;
            const float sy = float(ay) + dy, sx = float(ax) + dx;
            if (sy >= 0.0f && sy <= float(H_band - 1) && sx >= 0.0f && sx <= float(W_band - 1)) {
                dys.push_back(dy);
                dxs.push_back(dx);
            }
        }
    }
    if (total_pts == 0 || dys_all.empty()) {
        return fill_unshifted();
    }
    if (dys.size() * 100 < total_pts * 20 || dys.size() < 4) {
        std::vector<float> mag_all(dys_all.size());
        for (size_t k = 0; k < dys_all.size(); ++k) mag_all[k] = std::hypot(dys_all[k], dxs_all[k]);
        const size_t q80 = (mag_all.size() * 4) / 5;
        std::nth_element(mag_all.begin(), mag_all.begin() + std::ptrdiff_t(q80), mag_all.end());
        if (double(mag_all[q80]) <= 3.5) {
            return fill_unshifted();
        }
        return false;
    }
    const size_t mid = dys.size() / 2;
    std::nth_element(dys.begin(), dys.begin() + std::ptrdiff_t(mid), dys.end());
    std::nth_element(dxs.begin(), dxs.begin() + std::ptrdiff_t(mid), dxs.end());
    const double med_dy = double(dys[mid]);
    const double med_dx = double(dxs[mid]);
    if (std::hypot(med_dy, med_dx) <= 3.5) {
        return fill_unshifted_with_mw(med_dx, med_dy);
    }
    const int idy = period * int(std::lround(med_dy / double(period)));
    const int idx = period * int(std::lround(med_dx / double(period)));
    const double res_dx = std::clamp(med_dx - double(idx), -4.5, 4.5);
    const double res_dy = std::clamp(med_dy - double(idy), -4.5, 4.5);
    auto clamp_same_phase = [](int coord, int lim, int per) noexcept -> int {
        if (lim <= per) return std::clamp(coord, 0, std::max(0, lim - 1));
        if (coord < 0) {
            const int rem = ((coord % per) + per) % per;
            return std::min(lim - 1, rem);
        }
        if (coord >= lim) {
            const int rem = coord % per;
            int hi = ((lim - 1 - rem) / per) * per + rem;
            while (hi >= lim) hi -= per;
            return std::max(0, hi);
        }
        return coord;
    };
    if (anc_raw.size() == n && h_win > 2 * period + 4 && w_win > 2 * period + 4) {
        double err_zero = 0.0, err_warp = 0.0;
        size_t n_cmp = 0;
        for (int y = period + 2; y < h_win - period - 2; y += 2) {
            const int ay = win_y0 + y;
            for (int x = period + 2; x < w_win - period - 2; x += 2) {
                const int ax = win_x0 + x;
                const int wy = ay + idy, wx = ax + idx;
                if (unsigned(wy) >= unsigned(H_band) || unsigned(wx) >= unsigned(W_band)) continue;
                const double av = double(anc_raw[size_t(y) * size_t(w_win) + size_t(x)]);
                double best_z = 1e30, best_w = 1e30;
                for (int oy_p = -period; oy_p <= period; oy_p += period) {
                    const int z_y = clamp_same_phase(ay + oy_p, H_band, period);
                    const int w_y = clamp_same_phase(wy + oy_p, H_band, period);
                    for (int ox_p = -period; ox_p <= period; ox_p += period) {
                        const int z_x = clamp_same_phase(ax + ox_p, W_band, period);
                        const int w_x = clamp_same_phase(wx + ox_p, W_band, period);
                        best_z = std::min(best_z, std::abs(double(src_raw[size_t(z_y) * size_t(W_band) + size_t(z_x)]) - av));
                        best_w = std::min(best_w, std::abs(double(src_raw[size_t(w_y) * size_t(W_band) + size_t(w_x)]) - av));
                    }
                }
                err_zero += best_z;
                err_warp += best_w;
                ++n_cmp;
            }
        }
        if (n_cmp >= 16 && err_zero < 0.90 * err_warp) {
            return fill_unshifted_with_mw(0.0, 0.0);
        }
    }
    dst_frame.init_shift = {res_dx, res_dy};
    dst_frame.mw.resize(n);
    for (int y = 0; y < h_win; ++y) {
        const int ay = win_y0 + y;
        const int sy = ay + idy;
        const int sy_c = clamp_same_phase(sy, H_band, period);
        const int ay_anc = std::clamp(int(std::lround(double(ay) - res_dy)), 0, H_band - 1);
        const int rh = std::clamp(ay_anc / 2, 0, Hh - 1);
        for (int x = 0; x < w_win; ++x) {
            const int ax = win_x0 + x;
            const int sx = ax + idx;
            const int sx_c = clamp_same_phase(sx, W_band, period);
            const size_t i = size_t(y) * size_t(w_win) + size_t(x);
            dst_frame.raw[i] = src_raw[size_t(sy_c) * size_t(W_band) + size_t(sx_c)];
            if (unsigned(sy) >= unsigned(H_band) || unsigned(sx) >= unsigned(W_band)) {
                dst_frame.mw[i] = 0.0f;
            } else {
                const int ax_anc = std::clamp(int(std::lround(double(ax) - res_dx)), 0, W_band - 1);
                const int ch_x = std::clamp(ax_anc / 2, 0, Wh - 1);
                const size_t hi = size_t(rh) * size_t(Wh) + size_t(ch_x);
                const double f_dy = 2.0 * double((*fy_f)[hi]);
                const double f_dx = 2.0 * double((*fx_f)[hi]);
                const double dev = std::hypot(f_dx - med_dx, f_dy - med_dy);
                const float w_cons = std::isfinite(dev) ? float(ramp((3.5 - dev) / 1.5)) : 0.0f;
                dst_frame.mw[i] = (*mw_f)[hi] * w_cons;
            }
        }
    }
    return true;
}
inline std::vector<Shift> coarse_flow(const std::vector<Frame>& frames,int h,int w,double mean,WorkerWorkspace& ws) {
    std::vector<Shift> shifts(frames.size(),{0.,0.});
    for(size_t f=1;f<frames.size();++f)shifts[f]=frames[f].init_shift;
    P vv(frames[0].raw.size()),gx,gy,a(frames[0].raw.size()),var0(frames[0].raw.size()),m(frames[0].raw.size()),var(frames[0].raw.size());
    for(double s:{5.,3.,2.}){
        smooth_into(frames[0].raw.data(),a.data(),h,w,s,ws);
        for(size_t i=0;i<a.size();++i){double v=frames[0].raw[i]-a[i];vv[i]=float(v*v);}
        smooth_into(vv.data(),var0.data(),h,w,s*1.3,ws);
        for(size_t f=1;f<frames.size();++f){
            smooth_into(frames[f].raw.data(),m.data(),h,w,s,ws);gradients(m,h,w,gx,gy);
            for(size_t i=0;i<m.size();++i){double v=frames[f].raw[i]-m[i];vv[i]=float(v*v);}
            smooth_into(vv.data(),var.data(),h,w,s*1.3,ws);Shift& d=shifts[f];
            const bool has_mw=!frames[f].mw.empty();
            for(int rep=0;rep<7;++rep){
                double xx=0,xy=0,yy=0,ex=0,ey=0;
                for(int y=8;y<h-8;y+=3)for(int x=8;x<w-8;x+=3){
                    int i=y*w+x;double sx=x+d[0],sy=y+d[1];
                    if(has_mw && bil(frames[f].mw,h,w,sx,sy)<.50)continue;
                    double v=bil(m,h,w,sx,sy),er=a[i]-v;
                    double vx=bil(gx,h,w,sx,sy),vy=bil(gy,h,w,sx,sy);
                    double sd=std::sqrt(std::max(0.,double(var0[i]+var[i])))+.006*mean+1e-10;
                    double scale=.1*sd+.0004*mean+1e-12;
                    double wt=1/(sd*sd*std::sqrt(1+er*er/(scale*scale)));
                    xx+=wt*vx*vx;xy+=wt*vx*vy;yy+=wt*vy*vy;ex+=wt*er*vx;ey+=wt*er*vy;
                }
                if(!step(xx,xy,yy,ex,ey,d))break;
            }
        }
    }return shifts;
}
inline std::vector<Shift> coarse_flow(const std::vector<Frame>& frames,int h,int w,double mean) {
    WorkerWorkspace ws;return coarse_flow(frames,h,w,mean,ws);
}
inline RGB planes(const P& raw,const std::vector<uint8_t>& ch,const RGB& norm,int h,int w,double s,WorkerWorkspace& ws,bool squares=false) {
    RGB ret; ws.p_plane.resize(raw.size());
    for(int c=0;c<3;c++){
        std::fill(ws.p_plane.begin(),ws.p_plane.end(),0.f);
        for(size_t i=0;i<raw.size();i++)if(ch[i]==c)ws.p_plane[i]=squares?raw[i]*raw[i]:raw[i];
        ret[c].resize(raw.size());
        smooth_into(ws.p_plane.data(),ret[c].data(),h,w,s,ws);
        for(size_t i=0;i<raw.size();i++)ret[c][i]/=std::max(1e-6f,norm[c][i]);
    }return ret;
}
inline RGB planes(const P& raw,const std::vector<uint8_t>& ch,const RGB& norm,int h,int w,double s,bool squares=false) {
    WorkerWorkspace ws;return planes(raw,ch,norm,h,w,s,ws,squares);
}
inline std::shared_ptr<const RGB> coverage_cached(const std::vector<uint8_t>& ch,int phy,int phx,int h,int w,double s,WorkerWorkspace& ws) {
    for(const auto& e:ws.cov_cache){
        if(e.phy==phy&&e.phx==phx&&e.h==h&&e.w==w&&std::abs(e.s-s)<1e-12)return e.cov;
    }
    RGB ret;ws.p_plane.resize(ch.size());
    for(int c=0;c<3;c++){
        for(size_t i=0;i<ch.size();i++)ws.p_plane[i]=float(ch[i]==c);
        ret[c].resize(ch.size());
        smooth_into(ws.p_plane.data(),ret[c].data(),h,w,s,ws);
    }
    auto ptr=std::make_shared<const RGB>(std::move(ret));
    if(ws.cov_cache.size()>=48)ws.cov_cache.clear();
    ws.cov_cache.push_back({phy,phx,h,w,s,ptr});
    return ptr;
}
inline RGB coverage(const std::vector<uint8_t>& ch,int h,int w,double s) {
    WorkerWorkspace ws;RGB ret;for(int c=0;c<3;c++){P p(ch.size());for(size_t i=0;i<p.size();i++)p[i]=ch[i]==c;ret[c]=smooth(p,h,w,s,ws);}
    return ret;
}
inline std::vector<Shift> colour_flow(const std::vector<Frame>& frames,const std::vector<uint8_t>& ch,int phy,int phx,int h,int w,double mean,WorkerWorkspace& ws,double cfa_sc=1.) {
    const double s_cf=.9*cfa_sc;
    const auto norm=coverage_cached(ch,phy,phx,h,w,s_cf,ws);
    const RGB ap=planes(frames[0].raw,ch,*norm,h,w,s_cf,ws);
    std::vector<Shift> shifts(frames.size(),{0.,0.});
    for(size_t f=1;f<frames.size();++f)shifts[f]=frames[f].init_shift;
    RGB m{P(ch.size()),P(ch.size()),P(ch.size())},gx,gy;
    std::array<RGB,3> ref;
    int si=0;for(double s:{2.2,1.,.55}){
        for(int c=0;c<3;c++)ref[si][c]=smooth(ap[c],h,w,s,ws);
        ++si;
    }
    for(size_t f=1;f<frames.size();++f){
        RGB mp=planes(frames[f].raw,ch,*norm,h,w,s_cf,ws);
        const bool has_mw=!frames[f].mw.empty();
        si=0;for(double s:{2.2,1.,.55}){
            const auto& a=ref[si++];for(int c=0;c<3;c++){smooth_into(mp[c].data(),m[c].data(),h,w,s,ws);gradients(m[c],h,w,gx[c],gy[c]);}
            Shift& d=shifts[f];
            for(int it=0;it<6;it++){
                double xx=0,xy=0,yy=0,ex=0,ey=0;
                for(int y=8;y<h-8;y+=2)for(int x=8;x<w-8;x+=2){
                    double u=x+d[0],v=y+d[1];
                    if(has_mw && bil(frames[f].mw,h,w,u,v)<.50)continue;
                    for(int c=0;c<3;c++){
                        double er=a[c][y*w+x]-bil(m[c],h,w,u,v);
                        double dx=bil(gx[c],h,w,u,v),dy=bil(gy[c],h,w,u,v),s0=.045*mean+1e-9;
                        double ww=(c==1?1.:.12)/std::sqrt(1+er*er/(s0*s0));
                        xx+=ww*dx*dx;xy+=ww*dx*dy;yy+=ww*dy*dy;ex+=ww*er*dx;ey+=ww*er*dy;
                    }
                }
                if(!step(xx,xy,yy,ex,ey,d))break;
            }
        }
    }return shifts;
}
inline std::vector<Shift> colour_flow(const std::vector<Frame>& frames,const std::vector<uint8_t>& ch,int h,int w,double mean) {
    WorkerWorkspace ws;return colour_flow(frames,ch,-1,-1,h,w,mean,ws);
}
inline void filter_registered_frames(
    std::vector<Frame>& frames,const std::vector<uint8_t>& ch,int phy,int phx,int h,int w,
    double mean,double var,WorkerWorkspace& ws,double cfa_sc=1.,std::vector<Shift>* kept=nullptr
) {
    if(frames.size()<=1||h<=16||w<=16)return;
    const double s_w=4.5*cfa_sc;
    const auto cmask=coverage_cached(ch,phy,phx,h,w,s_w,ws);
    const RGB anchor_wide=planes(frames[0].raw,ch,*cmask,h,w,s_w,ws);
    const auto prelim=coarse_flow(frames,h,w,mean,ws);
    const int interior=std::max(1,(h-16)*(w-16));
    const double noise_sd=std::sqrt(std::max(0.,var));
    if(kept){kept->clear();kept->push_back(prelim[0]);}
    size_t dst_f=1;
    for(size_t f=1;f<frames.size();++f){
        const RGB other_wide=planes(frames[f].raw,ch,*cmask,h,w,s_w,ws);
        const double dx=prelim[f][0],dy=prelim[f][1];
        const bool has_mw=!frames[f].mw.empty();
        int bad=0,tested=0;
        for(int y=8;y<h-8;++y){
            for(int x=8;x<w-8;++x){
                if(has_mw && bil(frames[f].mw,h,w,x+dx,y+dy)<.50)continue;
                ++tested;
                const int i=y*w+x;
                const double tol=.065*std::max(.12*mean,std::abs(double(anchor_wide[1][i])))+2.5*noise_sd+1e-9;
                auto err=[&](int ox,int oy){const double u=x+dx+ox,v=y+dy+oy;double e=0.;
                    for(int c=0;c<3;c++)e=std::max(e,std::abs(bil(other_wide[c],h,w,u,v)-double(anchor_wide[c][i])));
                    return e;};
                double best=std::min(1e30,err(0,0));
                if(best>tol)for(int oy=-1;oy<=1 && best>tol;++oy)for(int ox=-1;ox<=1 && best>tol;++ox){
                    if(ox||oy)best=std::min(best,err(ox,oy));
                }
                if(best>tol)++bad;
            }
            const int rest=(h-9-y)*(w-16);
            if(tested>=interior/4 && double(bad+rest)/double(std::max(1,tested+rest))<=.35)break;
            if(tested+rest<interior/4 || double(bad)/double(std::max(1,tested+rest))>.35)break;
        }
        if(tested>=interior/4 && double(bad)/double(std::max(1,tested))<=.35){
            if(dst_f!=f)frames[dst_f]=std::move(frames[f]);
            if(kept)kept->push_back(prelim[f]);
            ++dst_f;
        }
    }
    frames.resize(dst_f);
}
inline double sob(const P& a,int w,int i,bool hor) {
    return hor ? .125*((a[i-w+1]-a[i-w-1])+2*(a[i+1]-a[i-1])+(a[i+w+1]-a[i+w-1])) :
                 .125*((a[i+w-1]-a[i-w-1])+2*(a[i+w]-a[i-w])+(a[i+w+1]-a[i-w+1]));
}
struct Axes { P xx,yy,conf; };
inline Axes axes(const RGB& ref,int h,int w,double mean,WorkerWorkspace& ws) {
    const size_t n=ref[0].size();P xx(n),yy(n),xy(n),scale(n);
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        const int i=y*w+x;double gx=sob(ref[1],w,i,true),gy=sob(ref[1],w,i,false);
        xx[i]=float(.0225*gx*gx);yy[i]=float(.0225*gy*gy);xy[i]=float(.0225*gx*gy);
        for(int c:{0,2}){const double a=sob(ref[c],w,i,true)-gx,b=sob(ref[c],w,i,false)-gy;xx[i]+=float(a*a);yy[i]+=float(b*b);xy[i]+=float(a*b);}
    }
    xx=smooth(xx,h,w,2.1,ws);yy=smooth(yy,h,w,2.1,ws);xy=smooth(xy,h,w,2.1,ws);smooth_into(ref[1].data(),scale.data(),h,w,2.,ws);
    Axes out{P(n),P(n),P(n)};
    for(size_t i=0;i<n;i++){
        const double df=double(xx[i])-double(yy[i]),two_xy=2.*double(xy[i]);
        const double tr=double(xx[i])+double(yy[i]),d=std::sqrt(df*df+two_xy*two_xy);
        const float cf_v=float(ramp((d/(tr+1e-16)-.35)/.45)*ramp((std::sqrt(d)/std::max(.03*mean+1e-9,double(scale[i]))-.009)/.045));
        out.conf[i]=cf_v;
        if(cf_v>=.01f){
            const double ang=.5*std::atan2(two_xy,df);
            out.xx[i]=float(std::cos(ang));out.yy[i]=float(std::sin(ang));
        }else{
            out.xx[i]=1.f;out.yy[i]=0.f;
        }
    }return out;
}
inline Axes axes(const RGB& ref,int h,int w,double mean) {
    WorkerWorkspace ws;return axes(ref,h,w,mean,ws);
}
inline float fast_expf_neg(float x) noexcept {
    if(x<-16.f)return 0.f;
    if(x>0.f)x=0.f;
    constexpr float kInvLn2=1.4426950408889634f;
    constexpr float kLn2Hi=0.693145751953125f;
    constexpr float kLn2Lo=1.428606765330187e-06f;
    const int n=int(x*kInvLn2-.5f);
    const float nf=float(n);
    const float r=(x-nf*kLn2Hi)-nf*kLn2Lo;
    const float p=1.f+r*(1.f+r*(.5f+r*(.16666667f+r*(.041666668f+r*(.008333334f+r*.001388889f)))));
    const uint32_t bits=uint32_t(127+n)<<23;
    float scale=1.f;
    std::memcpy(&scale,&bits,sizeof(float));
    return p*scale;
}
inline void line_at(const std::vector<Frame>& frames,const std::vector<Shift>& shift,const std::vector<uint8_t>& ch,
                    const Axes& ax,const RGB& ref,int h,int w,int x,int y,double* rgb){
    const int i=y*w+x;for(int c=0;c<3;c++)rgb[c]=ref[c][i];
    if(ax.conf[i]<.01f)return;
    double t[3][8]{};
    const float cs=ax.xx[i],sn=ax.yy[i];
    constexpr float kNegHalfInvS2 = float(-0.5 / (0.57 * 0.57));
    constexpr float kNegHalfInvV2 = float(-0.5 / (1.6 * 1.6));
    for(size_t f=0;f<frames.size();++f){
        const double dx=shift[f][0],dy=shift[f][1];
        const int ix=int(dx>=0.?dx+.5:dx-.5),iy=int(dy>=0.?dy+.5:dy-.5);
        const float ox=float(double(ix)-dx),oy=float(double(iy)-dy);
        const float* __restrict fraw=frames[f].raw.data();
        const float* __restrict fmw=(f>0&&!frames[f].mw.empty())?frames[f].mw.data():nullptr;
        const int x_base=x+ix;
        const int k_lo=std::max(-3,-x_base),k_hi=std::min(3,w-1-x_base);
        if(k_lo>k_hi)continue;
        for(int j=-3;j<=3;j++){
            const int yy=y+iy+j;if(yy<0||yy>=h)continue;
            const float b=float(j)+oy;
            const size_t row_off=size_t(yy)*w;
            for(int k=k_lo;k<=k_hi;k++){
                const int xx=x_base+k;
                const size_t idx=row_off+size_t(xx);
                if(fmw&&fmw[idx]<.50f)continue;
                const float a=float(k)+ox,s_f=a*cs+b*sn,v_f=-a*sn+b*cs;
                double wt=double(fast_expf_neg(s_f*s_f*kNegHalfInvS2+v_f*v_f*kNegHalfInvV2));
                if(wt<=0.)continue;
                const double obs=fraw[idx],s=double(s_f);
                double* z=t[ch[idx]];for(int m=0;m<5;m++){z[m]+=wt;if(m<3)z[m+5]+=wt*obs;wt*=s;}
            }
        }
    }
    for(int c=0;c<3;c++){
        const auto* s=t[c];double a11=s[2]+.003*s[0],a22=s[4]+.009*s[0];
        double v0=a11*a22-s[3]*s[3],v1=s[2]*s[3]-s[1]*a22,v2=s[1]*s[3]-s[2]*a11;
        double det=s[0]*v0+s[1]*v1+s[2]*v2;
        if(det<=1e-15||s[0]<=1e-6)continue;
        double val=(v0*s[5]+v1*s[6]+v2*s[7])/det;
        double q=ramp((det/(s[0]*s[0]*s[0])-.0006)/.004)*ax.conf[i];rgb[c]+=q*(val-rgb[c]);
    }
}
// A local low-dimensional chromatic model. Opposed fine signals are inferred from measured CFA and
// reprojected to other exposures. Flat, censored, moving and multi-component patches retain the base.
inline bool patch_frames(
    float* dst_win, int win_h, int win_w, int win_y0, int win_x0,
    const float* snap, int snap_y0, int snap_x0, int snap_w,
    int H_band, int W_band,
    const std::vector<std::vector<float>>& raw,
    const std::vector<int>& f_idx,
    const std::vector<P>* fy_all, const std::vector<P>* fx_all, const std::vector<P>* mw_all,
    const uint8_t* cf, int oy, int ox,
    int y0, int x0, int y1, int x1,
    double variance, double shot, WorkerWorkspace& ws,
    int wy0 = -1, int wx0 = -1, int wy1 = -1, int wx1 = -1
){
    const int halo=22, top=std::max(0,y0-halo),left=std::max(0,x0-halo);
    const int h=std::min(win_h,y1+halo)-top,w=std::min(win_w,x1+halo)-left;const size_t n=size_t(h)*w;
    if(h<9||w<9||f_idx.empty())return false;
    const int oy0=(wy0>=0)?std::max(top,wy0):y0, ox0=(wx0>=0)?std::max(left,wx0):x0;
    const int oy1=(wy1>=0)?std::min(top+h,wy1):y1, ox1=(wx1>=0)?std::min(left+w,wx1):x1;
    const int abs_top=win_y0+top,abs_left=win_x0+left;
    const int phy=((top+oy)%6+6)%6,phx=((left+ox)%6+6)%6;
    const double cfa_sc=cfa_sigma_scale(cf);
    const int per=cfa_period(cf);
    const auto& anchor=raw[size_t(f_idx[0])];
    RGB ref{P(n),P(n),P(n)};std::vector<uint8_t> ch(n);
    Frame anc_frame;anc_frame.raw.resize(n);
    double mag=0,energy=0;
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        const size_t p_band=size_t(abs_top+y)*size_t(W_band)+size_t(abs_left+x);
        const size_t i=size_t(y)*w+x;
        ch[i]=cf[((y+phy)%6)*6+(x+phx)%6];
        const float av=anchor[p_band];
        anc_frame.raw[i]=av;
        mag+=std::abs(av);
        if(snap){
            const float* sp=snap+(size_t(abs_top+y-snap_y0)*size_t(snap_w)+size_t(abs_left+x-snap_x0))*3u;
            for(int c=0;c<3;c++)ref[c][i]=sp[c];
        }else{
            const size_t p_win=size_t(y+top)*size_t(win_w)+size_t(x+left);
            for(int c=0;c<3;c++)ref[c][i]=dst_win[3*p_win+c];
        }
        if(x>2&&y>2){double v=double(av)-double(anchor[p_band-2]);energy+=v*v;}
    }
    const double mean=std::max(1e-8,mag/n);
    const double model_var=std::max(0.,variance+shot*mean);
    double var=model_var;
    double true_var_ratio=1.0;
    // Smooth/low-SNR data retain pipeline denoising. Two-sample difference E[(X_1 - X_2)^2] = 2 * var.
    if(f_idx.size()==1 && model_var>0.){
        const double vb=single_shutter_variance_bound(anc_frame.raw,h,w,per,variance,shot,mean);
        true_var_ratio=std::clamp(vb/model_var,0.0,1.0);
        if(energy/n<2.25*var)var=vb;
    }
    if(energy/n<std::max(.000035*mean*mean,2.25*var))return false;
    const int q_oy = ((oy - win_y0) % 6 + 6) % 6, q_ox = ((ox - win_x0) % 6 + 6) % 6;
    if(quiet_opponents(anchor,W_band,h,w,abs_top,abs_left,cf,q_oy,q_ox,mean))return false;
    const int nf_init=static_cast<int>(f_idx.size());
    std::vector<Frame> frames;
    frames.reserve(size_t(nf_init));
    frames.push_back(std::move(anc_frame));
    const int core_yr0=std::max(0,y0-top),core_yr1=std::min(h,y1-top);
    const int core_xr0=std::max(0,x0-left),core_xr1=std::min(w,x1-left);
    for(int f=1;f<nf_init;f++){
        const size_t fi=size_t(f_idx[size_t(f)]);
        const P* p_fy=(fy_all&&fi<fy_all->size())?&(*fy_all)[fi]:nullptr;
        const P* p_fx=(fx_all&&fi<fx_all->size())?&(*fx_all)[fi]:nullptr;
        const P* p_mw=(mw_all&&fi<mw_all->size())?&(*mw_all)[fi]:nullptr;
        Frame cf_m;
        if(extract_warped_tile_frame(cf_m,frames[0].raw,raw[fi],H_band,W_band,p_fy,p_fx,p_mw,
                                     abs_top,abs_left,h,w,core_yr0,core_xr0,core_yr1,core_xr1,per)){
            frames.push_back(std::move(cf_m));
        }
    }
    std::vector<Shift> shifts;
    filter_registered_frames(frames,ch,phy,phx,h,w,mean,var,ws,cfa_sc,&shifts);
    const int nf=static_cast<int>(frames.size());
    if(nf_init>1 && nf<2)return false;
    // Broad, repeatable chromatic variance relative to the native high-pass distinguishes
    // real boundaries/texture from an otherwise flat noisy burst. The ratio is gain invariant.
    const double s_low=2.4*cfa_sc,s_den=2.3*cfa_sc,s_wide=6.*cfa_sc,s_sig=4.5*cfa_sc;
    const RGB low=planes(frames[0].raw,ch,*coverage_cached(ch,phy,phx,h,w,s_low,ws),h,w,s_low,ws);
    P hp(n);for(size_t i=0;i<n;i++)hp[i]=frames[0].raw[i]-low[ch[i]][i];
    P hn(n);for(size_t i=0;i<n;i++)hn[i]=hp[i]*hp[i];hn=smooth(hn,h,w,3.,ws);
    const P lumin=smooth(frames[0].raw,h,w,2.2,ws),ll=smooth(lumin,h,w,7.,ws);
    P mid(n);for(size_t i=0;i<n;i++){double z=lumin[i]-ll[i];mid[i]=float(z*z);}
    mid=smooth(mid,h,w,3.,ws);
    double midtot=0,hptot=0;for(size_t i=0;i<n;i++){midtot+=mid[i];hptot+=hp[i]*hp[i];}
    P cre(n);
    for(int c:{0,2}){P d(n);for(size_t i=0;i<n;i++)d[i]=low[c][i]-low[1][i];
        P bg=smooth(d,h,w,5.,ws);for(size_t i=0;i<n;i++){d[i]-=bg[i];cre[i]+=d[i]*d[i];}}
    cre=smooth(cre,h,w,2.,ws);
    size_t resolved=0;for(size_t i=0;i<n;i++)if(cre[i]+mid[i]>.23*(hn[i]+1e-11*mean*mean))resolved++;
    const double mass=double(resolved)/double(n);
    if(mass<.0025)return false;
    // A broad coherent low-frequency landmark should anchor the latent-carrier fit. An
    // isoluminant boundary can have strong opponent structure but no intensity landmark.
    if(shifts.empty())shifts=coarse_flow(frames,h,w,mean,ws);
    auto cshift=colour_flow(frames,ch,phy,phx,h,w,mean,ws,cfa_sc);
    if(midtot<.11*hptot)shifts=cshift;
    const auto density=coverage_cached(ch,phy,phx,h,w,s_den,ws);auto mu=planes(frames[0].raw,ch,*density,h,w,s_den,ws);
    // Distinguish a moving foreground from a translated static colour edge. Two or more
    // disagreeing exposures after low-pass colour registration veto prior transfer locally.
    P motion(n,0);
    if(nf>=3){
        // At sub-lattice scale even a stationary narrow coloured line has strongly
        // phase-dependent amplitude. Confirm motion at an independently resolved scale.
        const auto cmask=coverage_cached(ch,phy,phx,h,w,s_wide,ws);const RGB anchor_wide=planes(frames[0].raw,ch,*cmask,h,w,s_wide,ws);
        P broad(n,0);int sampled=0;const int partners=std::min(4,nf-1);
        for(int j=1;j<=partners;j++){
            int fi=int(std::lround(double(j)*(nf-1)/partners));
            RGB other=planes(frames[fi].raw,ch,*density,h,w,s_den,ws), wide=planes(frames[fi].raw,ch,*cmask,h,w,s_wide,ws);++sampled;
            double dx=shifts[fi][0],dy=shifts[fi][1];
            const bool has_mw=!frames[fi].mw.empty();
            for(int y=0;y<h;y++)for(int x=0;x<w;x++){
                int i=y*w+x;
                if(has_mw && bil(frames[fi].mw,h,w,x+dx,y+dy)<.50){
                    motion[i]+=1.f;
                    continue;
                }
                double r=1e30,rz=1e30;
                for(int oy_s=-1;oy_s<=1;oy_s++)for(int ox_s=-1;ox_s<=1;ox_s++){
                    double u=x+dx+ox_s,v=y+dy+oy_s,er[3];for(int c=0;c<3;c++)er[c]=bil(other[c],h,w,u,v)-mu[c][i];
                    double e=std::max({std::abs(er[0]-er[1]),std::abs(er[2]-er[1]),.65*std::abs(er[1])});
                    r=std::min(r,e);
                    for(int c=0;c<3;c++)er[c]=bil(wide[c],h,w,u,v)-anchor_wide[c][i];
                    rz=std::min(rz,std::max({std::abs(er[0]-er[1]),std::abs(er[2]-er[1]),.65*std::abs(er[1])}));
                }
                double tol=.018*std::max(.12*mean,std::abs(double(mu[1][i])))+.12*std::sqrt(var)+1e-9;
                motion[i]+=float(ramp((r/tol-1.15)/1.5));
                broad[i]+=float(rz/(std::max(.12*mean,std::abs(double(anchor_wide[1][i])))+1e-9));
            }
        }
        for(auto& z:motion)z=float(ramp((z/std::max(1,sampled)-.22)/.25));
        P halo_m=smooth(motion,h,w,3.,ws);
        size_t positive=0;for(int y=8;y<h-8;y++)for(int x=8;x<w-8;x++)if(broad[size_t(y)*w+x]/sampled>.034)++positive;
        double fraction=double(positive)/std::max(1,(h-16)*(w-16));
        // Failure across most of the patch is a global registration/photometry
        // defect, not affirmative evidence for a local independently moving object.
        double evident=ramp((fraction-.0008)/.002)*ramp((.50-fraction)/.22);
        for(size_t i=0;i<n;i++)motion[i]=float(evident*ramp(std::max(double(motion[i]),(double(halo_m[i])-.016)/.12)));
    }
    if(nf>=2){
        bool any_comp_mw=false;
        for(int f=1;f<nf;++f)if(!frames[f].mw.empty()){any_comp_mw=true;break;}
        if(any_comp_mw){
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                double max_mw=0.;
                for(int f=1;f<nf;++f){
                    const double mwf=frames[f].mw.empty()?1.:bil(frames[f].mw,h,w,x+shifts[f][0],y+shifts[f][1]);
                    max_mw=std::max(max_mw,mwf);
                }
                motion[size_t(y)*w+x]=std::max(motion[size_t(y)*w+x],float(ramp((.55-max_mw)/.30)));
            }
        }
    }
    P resid(n);for(size_t i=0;i<n;i++)resid[i]=frames[0].raw[i]-mu[ch[i]][i];
    auto sig=planes(resid,ch,*coverage_cached(ch,phy,phx,h,w,s_sig,ws),h,w,s_sig,ws,true);P u(n),avg(n),intensity(n);
    P noise_order;noise_order.reserve(n/4);
    for(size_t i=0;i<n;i++){
        for(int c=0;c<3;c++)sig[c][i]=std::sqrt(std::max(1e-18f,sig[c][i]));
        avg[i]=(sig[0][i]+sig[1][i]+sig[2][i])/3;
        u[i]=resid[i]/(sig[ch[i]][i]+float(.0001*mean));intensity[i]=std::max(float(mean*.04),std::abs(mu[1][i]));
        int y=int(i/size_t(w)),x=int(i%size_t(w));
        if(y>=6&&y<h-6&&x>=6&&x<w-6&&!(y&1)&&!(x&1)){
            if(nf==1){
                double zmin=1e30;
                for(int c=0;c<3;c++){
                    const double sd_c=std::sqrt(std::max(0.,true_var_ratio*(variance+shot*std::max(0.,double(mu[c][i])))));
                    zmin=std::min(zmin,double(sig[c][i])/(sd_c+1e-6*mean));
                }
                noise_order.push_back(float(zmin));
            }else{
                noise_order.push_back(std::min(sig[0][i],std::min(sig[1][i],sig[2][i])));
            }
        }
    }
    if(noise_order.empty())return false;
    auto quant=[&](double p){size_t i=size_t((noise_order.size()-1)*p);
        std::nth_element(noise_order.begin(),noise_order.begin()+i,noise_order.end());return double(noise_order[i]);};
    const double bg=std::max(1e-9*mean,quant(.18)), bright=quant(.80),spread=bright/bg;
    const double textured=ramp((spread*spread-3.4)/2.0);
    // Coherent local colour structure in a flat field is absent; quantile dispersion also
    // separates textured/structure-bearing areas from uniformly varying shot-noise amplitudes.
    if(spread<1.38 && midtot<.11*hptot && mass<.32){
        double strongest=0,total=0;for(size_t i=0;i<n;i++){
            double ratio=(cre[i]+mid[i])/(hn[i]+1e-10*mean*mean);
            strongest=std::max(strongest,ratio);total+=ratio;
        }
        if(strongest<1.05||total/n<.014)return false;
    }
    P cost[4],sgR(n),sgB(n);
    for(int j=0;j<4;j++){
        const double sr=(j&2)?-1.:1., sb=(j&1)?-1.:1.;const double sign[3]={sr,1.,sb};
        P t(n),v(n),xx(n),xy(n),yy(n),err(n,0);
        for(size_t i=0;i<n;i++)t[i]=u[i]*float(sign[ch[i]]);
        P lp=smooth(t,h,w,.68,ws);
        for(size_t i=0;i<n;i++){float d=t[i]-lp[i];v[i]=d*d;}
        v=smooth(v,h,w,3.,ws);
        P gx,gy;gradients(t,h,w,gx,gy);
        for(size_t i=0;i<n;i++){xx[i]=gx[i]*gx[i];yy[i]=gy[i]*gy[i];xy[i]=gx[i]*gy[i];}
        xx=smooth(xx,h,w,3,ws);yy=smooth(yy,h,w,3,ws);xy=smooth(xy,h,w,3,ws);
        if(nf>1){
            RGB pred{P(n),P(n),P(n)};
            for(int c=0;c<3;c++)for(size_t i=0;i<n;i++)pred[c][i]=float(mu[c][i]+sig[c][i]*sign[c]*t[i]);
            P diff(n);
            for(int f=1;f<nf;f++){
                const auto dx=shifts[f][0],dy=shifts[f][1];
                const float* __restrict fmw=frames[f].mw.empty()?nullptr:frames[f].mw.data();
                std::vector<std::array<int,4>> ix_m(static_cast<size_t>(w)),iy_m(static_cast<size_t>(h));
                std::vector<std::array<float,4>> wx_f(static_cast<size_t>(w)),wy_f(static_cast<size_t>(h));
                for(int x=0;x<w;++x){
                    const double ux=x-dx;const int i0=int(std::floor(ux));const auto wxd=cubic(ux-i0);
                    for(int m=0;m<4;++m){ix_m[size_t(x)][m]=mirror(i0+m-1,w);wx_f[size_t(x)][m]=float(wxd[m]);}
                }
                for(int y=0;y<h;++y){
                    const double uy=y-dy;const int j0=int(std::floor(uy));const auto wyd=cubic(uy-j0);
                    for(int m=0;m<4;++m){iy_m[size_t(y)][m]=mirror(j0+m-1,h)*w;wy_f[size_t(y)][m]=float(wyd[m]);}
                }
                const float cap_d=float(.75*mean),inv_nf=1.f/float(nf-1);
                for(int y=0;y<h;y++){
                    const auto& roffs=iy_m[size_t(y)];const auto& wyv=wy_f[size_t(y)];
                    for(int x=0;x<w;x++){
                        const int i=y*w+x;
                        if(fmw&&fmw[i]<.50f){diff[i]=0.f;continue;}
                        const float* pr=pred[ch[i]].data();
                        const auto& xoffs=ix_m[size_t(x)];const auto& wxv=wx_f[size_t(x)];
                        float acc_s=0.f;
                        for(int n0=0;n0<4;++n0){
                            const float* pr_r=pr+roffs[n0];
                            acc_s+=wyv[n0]*(pr_r[xoffs[0]]*wxv[0]+pr_r[xoffs[1]]*wxv[1]+pr_r[xoffs[2]]*wxv[2]+pr_r[xoffs[3]]*wxv[3]);
                        }
                        diff[i]=std::min(cap_d,std::abs(acc_s-frames[f].raw[i]));
                    }
                }
                for(int y=0;y<h;y++){
                    const double uy=std::clamp(y+dy,0.,double(h-1));const int j0=int(uy),j1=std::min(h-1,j0+1);
                    const float fy_b=float(uy-j0),fy_a=1.f-fy_b;
                    const float* d0=diff.data()+size_t(j0)*w,*d1=diff.data()+size_t(j1)*w;
                    for(int x=0;x<w;x++){
                        const double ux=std::clamp(x+dx,0.,double(w-1));const int i0=int(ux),i1=std::min(w-1,i0+1);
                        const float fx_b=float(ux-i0),fx_a=1.f-fx_b;
                        err[y*w+x]+=(fy_a*(fx_a*d0[i0]+fx_b*d0[i1])+fy_b*(fx_a*d1[i0]+fx_b*d1[i1]))*inv_nf;
                    }
                }
            }err=smooth(err,h,w,4.,ws);
        }
        cost[j].resize(n);for(size_t i=0;i<n;i++){
            double an=std::hypot(xx[i]-yy[i],2*xy[i])/(xx[i]+yy[i]+1e-12);
            cost[j][i]=float(.25*err[i]+avg[i]*(.20*(1-an)+std::sqrt(std::max(0.f,v[i]))));
        }
    }
    // Estimate sign posterior smoothly; a marginalised multiple of zero can be uncertain.
    for(size_t i=0;i<n;i++){
        int b=0;for(int k=1;k<4;k++)if(cost[k][i]<cost[b][i])b=k;
        sgR[i]=(b&2)?-1.f:1.f;sgB[i]=(b&1)?-1.f:1.f;
    }
    // The CFA phase carrying the observed detail must also be averaged out in sign boundaries.
    P ps[4];for(int k=0;k<4;k++){
        P z(n);for(size_t i=0;i<n;i++)z[i]=((sgR[i]<0?2:0)+(sgB[i]<0?1:0)==k);
        ps[k]=smooth(z,h,w,1.3,ws);
    }
    double fractions[4]={};double infom=0;
    for(size_t i=0;i<n;i++){
        const double iw=avg[i]/std::max(1e-12,mean);
        infom+=iw;for(int k=0;k<4;k++)fractions[k]+=iw*ps[k][i];
    }
    int dominant=int(std::max_element(fractions,fractions+4)-fractions);
    double coherent=ramp((fractions[dominant]/std::max(1e-12,infom)-.38)/.24);
    Axes ax=axes(ref,h,w,mean,ws);
    P colour_only(n,0);
    if(nf>=2){
        // A co-polar R/B stroke above a quiet green background is independent
        // of the green carrier. A green-anchored rank update biases its ink density;
        // preserve measured R/G/B sites while allowing tangent-quadratic recovery at missing R/B sites.
        bool any_co_cand=false;
        for(size_t i=0;i<n;i++){
            if(double(sig[1][i])<.48*(double(std::max(sig[0][i],sig[2][i]))+1e-12)){any_co_cand=true;break;}
        }
        if(any_co_cand){
            P r(n),b(n),rr(n),bb(n),rb(n);
            for(size_t i=0;i<n;i++){r[i]=mu[0][i]-mu[1][i];b[i]=mu[2][i]-mu[1][i];}
            auto mr=smooth(r,h,w,6.,ws),mb=smooth(b,h,w,6.,ws);
            for(size_t i=0;i<n;i++){r[i]-=mr[i];b[i]-=mb[i];rr[i]=r[i]*r[i];bb[i]=b[i]*b[i];rb[i]=r[i]*b[i];}
            rr=smooth(rr,h,w,3.,ws);bb=smooth(bb,h,w,3.,ws);rb=smooth(rb,h,w,3.,ws);
            for(size_t i=0;i<n;i++){
                const double cm=std::max(sig[0][i],sig[2][i]),rel=sig[1][i]/(cm+1e-12);
                const double corr=rb[i]/std::sqrt(1e-20+double(rr[i])*bb[i]);
                colour_only[i]=float(ramp((.48-rel)/.10)*ramp((corr-.15)/.45));
            }
        }
    }
    for(int Y=oy0;Y<oy1;Y++)for(int X=ox0;X<ox1;X++){
        int y=Y-top,x=X-left,i=y*w+x;const auto jp=(size_t(Y)*size_t(win_w)+size_t(X))*3u;
        if(y<3||x<3||y>=h-3||x>=w-3)continue;
        double qr=0;for(auto &p:ps)qr=std::max(qr,double(p[i]));
        const double sig_min=std::min(sig[0][i],std::min(sig[1][i],sig[2][i]));
        double sn=sig_min/intensity[i];
        double snr_rank=1.0,snr_edge=1.0;
        if(nf==1){
            double zmin=1e30,zmax=0.0;
            bool has_noise=false;
            for(int c=0;c<3;c++){
                const double sd_c=std::sqrt(std::max(0.,true_var_ratio*(variance+shot*std::max(0.,double(mu[c][i])))));
                if(sd_c>1e-9){
                    has_noise=true;
                    const double zc=double(sig[c][i])/sd_c;
                    zmin=std::min(zmin,zc);
                    zmax=std::max(zmax,zc);
                }
            }
            if(has_noise){
                // On s_sig=4.5 averaged noise, max pure-noise zmin <= 1.04, zmax <= 1.27;
                // true resolved single-frame micro-detail sits >= 1.85 / >= 3.5.
                snr_rank=ramp((zmin-1.18)/0.45);
                snr_edge=ramp((zmax-1.35)/0.55);
            }
        }
        // Confidence in *high-frequency* texture, not in isolated boundaries. A line edge
        // has weak sign consistency away from its core and is reconstructed by the normal fit.
        double wt=snr_rank*textured*std::max(coherent,ramp((qr-.7)/.25))*ramp((qr-.47)/.31)*ramp((sn-.003)/.008);
        if((ax.conf[i]<.01f || snr_edge<=0.) && wt<=0.)continue;
        double out[3];line_at(frames,cshift,ch,ax,ref,h,w,x,y,out);
        if(wt>0){
            double rank[3]={mu[0][i],mu[1][i],mu[2][i]};for(int k=0;k<4;k++){
                const double sign[3]={(k&2)?-1.:1.,1.,(k&1)?-1.:1.};
                for(int c=0;c<3;c++)rank[c]+=ps[k][i]*u[i]*sign[ch[i]]*sign[c]*sig[c][i];
            }
            for(int c=0;c<3;c++)out[c]+=wt*(rank[c]-out[c]);
        }
        double opp_out[2]={out[0]-out[1],out[2]-out[1]};
        for(int bi=0;bi<2;++bi){
            const int c=bi?2:0;
            double o_lo=double(ref[c][i])-double(ref[1][i]),o_hi=o_lo;
            const double mu_o=double(mu[c][i])-double(mu[1][i]);
            o_lo=std::min(o_lo,mu_o);o_hi=std::max(o_hi,mu_o);
            for(int dj=-2;dj<=2;++dj)for(int dk=-2;dk<=2;++dk){
                const size_t ni=size_t(y+dj)*size_t(w)+size_t(x+dk);
                if(std::abs(dj)<=1&&std::abs(dk)<=1){
                    const double ro=double(ref[c][ni])-double(ref[1][ni]);
                    o_lo=std::min(o_lo,ro);o_hi=std::max(o_hi,ro);
                }
                for(int f=0;f<nf;++f){
                    const int fy_i=int(std::lround(double(y+dj)+cshift[size_t(f)][1]));
                    const int fx_i=int(std::lround(double(x+dk)+cshift[size_t(f)][0]));
                    if(unsigned(fy_i)>=unsigned(h)||unsigned(fx_i)>=unsigned(w))continue;
                    const size_t fi=size_t(fy_i)*size_t(w)+size_t(fx_i);
                    if(ch[fi]!=uint8_t(c))continue;
                    if(f>0&&!frames[size_t(f)].mw.empty()&&frames[size_t(f)].mw[fi]<.50f)continue;
                    const double gx_a=double(fx_i)-cshift[size_t(f)][0];
                    const double gy_a=double(fy_i)-cshift[size_t(f)][1];
                    const double g_co=bil(ref[1],h,w,gx_a,gy_a);
                    const double mo=double(frames[size_t(f)].raw[fi])-g_co;
                    o_lo=std::min(o_lo,mo);o_hi=std::max(o_hi,mo);
                }
            }
            opp_out[bi]=std::clamp(opp_out[bi],o_lo,o_hi);
        }
        // Transfer only opponent changes; baseline owns the calibrated luminance/contrast/optics.
        const double dg=-.25*((opp_out[0]-(ref[0][i]-ref[1][i]))+(opp_out[1]-(ref[2][i]-ref[1][i])));
        const double green=ref[1][i]+dg;
        const double w_apply=snr_edge*(1.-motion[i])*(1.-colour_only[i]);
        dst_win[jp+0]=float(ref[0][i]+w_apply*(green+opp_out[0]-ref[0][i]));
        dst_win[jp+1]=float(ref[1][i]+w_apply*(green-ref[1][i]));
        dst_win[jp+2]=float(ref[2][i]+w_apply*(green+opp_out[1]-ref[2][i]));
    }
    // Fit the scalar update to actual sampled sensor residuals, independently on the
    // anchor and the other frames. Veto strong over-correction only when both agree.
    if(nf>=2){
        RGB delta{P(n),P(n),P(n)};
        for(int Y=oy0;Y<oy1;Y++)for(int X=ox0;X<ox1;X++){
            size_t i=size_t(Y-top)*w+X-left,j=(size_t(Y)*size_t(win_w)+size_t(X))*3u;
            for(int c=0;c<3;c++)delta[c][i]=dst_win[j+c]-ref[c][i];
        }
        double num[2]{},den[2]{};int count[2]{};
        for(int f=0;f<nf;f++){
            int group=(f!=0);double dx=shifts[f][0],dy=shifts[f][1];
            const float* __restrict fmw=(f>0&&!frames[f].mw.empty())?frames[f].mw.data():nullptr;
            for(int Y=y0+5;Y<y1-5;Y++)for(int X=x0+5+((Y*5)%7);X<x1-5;X+=7){
                int x=X-left,y=Y-top,i=y*w+x,c=ch[i];
                if(fmw&&fmw[i]<.50f)continue;
                double u_x=x-dx,v_y=y-dy,d=sample(delta[c],h,w,u_x,v_y);
                double residual=frames[f].raw[i]-sample(ref[c],h,w,u_x,v_y);
                num[group]+=d*residual;den[group]+=d*d;++count[group];
            }
        }
        if(count[0]>=16 && count[1]>=16 &&
           den[0]>1e-10*mean*mean*count[0] && den[1]>1e-10*mean*mean*count[1]){
            const double anchor_step=num[0]/den[0],other_step=num[1]/den[1];
            double upper=std::max(anchor_step,other_step);
            double a=std::min(ramp((upper-.18)/.09),1.-ramp((.30-anchor_step)/.10)*ramp((.55-other_step)/.12));
            if(nf>=4&&textured>0.)a=std::min(a,ramp((other_step-.02)/.10));
            if(a<1)for(int Y=oy0;Y<oy1;Y++)for(int X=ox0;X<ox1;X++){
                size_t i=size_t(Y-top)*w+X-left,j=(size_t(Y)*size_t(win_w)+size_t(X))*3u;
                for(int c=0;c<3;c++)dst_win[j+c]=float(ref[c][i]+a*delta[c][i]);
            }
        }
    }
    return true;
}
inline void patch(float* dst,int H,int W,const std::vector<std::vector<float>>& raw,const uint8_t* cf,int oy,int ox,
                  int y0,int x0,int y1,int x1,double variance,double shot,WorkerWorkspace& ws){
    const int nf_init=std::min<int>(9,raw.size());
    std::vector<int> f_idx(static_cast<size_t>(nf_init));
    for(int f=0;f<nf_init;++f)f_idx[size_t(f)]=nf_init==1?0:int(std::lround(double(f)*(raw.size()-1)/(nf_init-1)));
    (void)patch_frames(dst,H,W,0,0,nullptr,0,0,0,H,W,raw,f_idx,nullptr,nullptr,nullptr,cf,oy,ox,y0,x0,y1,x1,variance,shot,ws);
}
inline void refine_flow(
    float* rgb,int H,int W,const uint8_t (&cf)[6][6],
    const std::vector<std::vector<float>>& raw,
    const std::vector<P>* fy,const std::vector<P>* fx,const std::vector<P>* mw,
    const std::vector<uint8_t>* duplicate,
    double variance,double gain,int origin_y=0,int origin_x=0,
    int core_y0=0,int core_x0=0,int core_y1=-1,int core_x1=-1,int n_threads=1
){
    if(!rgb||H<12||W<12||raw.empty())return;
    std::vector<int> uniq;uniq.reserve(raw.size());
    for(size_t f=0;f<raw.size();++f){
        if(f>0&&duplicate&&f<duplicate->size()&&(*duplicate)[f])continue;
        if(raw[f].size()!=size_t(H)*W)return;
        uniq.push_back(int(f));
    }
    if(uniq.empty())return;
    const int cy0=std::max(0,core_y0),cx0=std::max(0,core_x0);
    const int cy1=(core_y1<0)?H:std::min(H,core_y1),cx1=(core_x1<0)?W:std::min(W,core_x1);
    if(cy0>=cy1||cx0>=cx1)return;
    const int block=256,halo=24,feather_max=16;
    std::vector<int> y_bounds{0},x_bounds{0};
    for(int y0=0;y0<H;){
        const int y1=std::min(H,y0+block-((origin_y+y0)%block));
        y_bounds.push_back(y1);
        y0=y1;
    }
    for(int x0=0;x0<W;){
        const int x1=std::min(W,x0+block-((origin_x+x0)%block));
        x_bounds.push_back(x1);
        x0=x1;
    }
    const size_t ny_tiles=y_bounds.size()-1,nx_tiles=x_bounds.size()-1;
    std::vector<int> fy_half(y_bounds.size(),0),fx_half(x_bounds.size(),0);
    for(size_t k=1;k<ny_tiles;++k){
        const int b=y_bounds[k];
        fy_half[k]=std::min({feather_max,(b-y_bounds[k-1])/2,(y_bounds[k+1]-b)/2,std::max(0,b-4),std::max(0,H-4-b)});
    }
    for(size_t k=1;k<nx_tiles;++k){
        const int b=x_bounds[k];
        fx_half[k]=std::min({feather_max,(b-x_bounds[k-1])/2,(x_bounds[k+1]-b)/2,std::max(0,b-4),std::max(0,W-4-b)});
    }
    struct TileSpec{int y0,y1,x0,x1,fl_y,fr_y,fl_x,fr_x;};
    std::array<std::vector<TileSpec>,4> parity_tiles;
    int min_y0=H,max_y1=0,min_x0=W,max_x1=0;
    size_t total_tiles=0;
    for(size_t ky=0;ky<ny_tiles;++ky){
        const int y0=y_bounds[ky],y1=y_bounds[ky+1],fl_y=fy_half[ky],fr_y=fy_half[ky+1];
        if(y1+fr_y<=cy0||y0-fl_y>=cy1)continue;
        for(size_t kx=0;kx<nx_tiles;++kx){
            const int x0=x_bounds[kx],x1=x_bounds[kx+1],fl_x=fx_half[kx],fr_x=fx_half[kx+1];
            if(x1+fr_x<=cx0||x0-fl_x>=cx1)continue;
            const size_t p=((ky&1u)<<1u)|(kx&1u);
            parity_tiles[p].push_back({y0,y1,x0,x1,fl_y,fr_y,fl_x,fr_x});
            min_y0=std::min(min_y0,y0);max_y1=std::max(max_y1,y1);
            min_x0=std::min(min_x0,x0);max_x1=std::max(max_x1,x1);
            ++total_tiles;
        }
    }
    if(total_tiles==0)return;
    const int snap_y0=std::max(0,min_y0-halo),snap_y1=std::min(H,max_y1+halo);
    const int snap_x0=std::max(0,min_x0-halo),snap_x1=std::min(W,max_x1+halo);
    const int snap_h=snap_y1-snap_y0,snap_w=snap_x1-snap_x0;
    std::vector<float> snap(size_t(snap_h)*snap_w*3);
    for(int r=0;r<snap_h;++r)
        std::copy_n(rgb+(size_t(snap_y0+r)*W+snap_x0)*3,size_t(snap_w)*3,snap.data()+size_t(r)*snap_w*3);
    const int nf=std::min<int>(9,int(uniq.size()));
    std::vector<int> f_idx(static_cast<size_t>(nf));
    for(int n=0;n<nf;++n){
        const int sel=nf==1?0:int(std::lround(double(n)*(uniq.size()-1)/(nf-1)));
        f_idx[size_t(n)]=uniq[size_t(sel)];
    }
    auto tile_w1d=[](int u,int a,int b,int fl,int fr) noexcept -> float {
        constexpr double kPi=3.14159265358979323846;
        if(fl>0 && u<a+fl){
            const double t=(double(u-(a-fl))+0.5)/double(2*fl);
            return float(0.5-0.5*std::cos(kPi*std::clamp(t,0.0,1.0)));
        }
        if(fr>0 && u>=b-fr){
            const double t=(double(u-(b-fr))+0.5)/double(2*fr);
            return float(0.5+0.5*std::cos(kPi*std::clamp(t,0.0,1.0)));
        }
        return 1.0f;
    };
    // 4-color checkerboard passes guarantee exact C^1 raised-cosine partition of unity across all
    // 256x256 boundaries with zero extra RAM and zero data races across threads.
    for(size_t par=0;par<4;++par){
        const auto& tiles=parity_tiles[par];
        if(tiles.empty())continue;
        std::atomic<size_t> next_tile{0};
        auto worker=[&](){
            WorkerWorkspace ws;
            std::vector<float> win;
            while(true){
                const size_t ti=next_tile.fetch_add(1,std::memory_order_relaxed);
                if(ti>=tiles.size())break;
                const auto& tl=tiles[ti];
                const int y0=tl.y0,y1=tl.y1,x0=tl.x0,x1=tl.x1;
                const int ey0=y0-tl.fl_y,ey1=y1+tl.fr_y,ex0=x0-tl.fl_x,ex1=x1+tl.fr_x;
                const int sy0=std::max(0,y0-halo),sy1=std::min(H,y1+halo);
                const int sx0=std::max(0,x0-halo),sx1=std::min(W,x1+halo);
                const int h=sy1-sy0,w=sx1-sx0;
                win.resize(size_t(h)*w*3);
                for(int y=0;y<h;y++)
                    std::copy_n(snap.data()+(size_t(y+sy0-snap_y0)*snap_w+(sx0-snap_x0))*3,size_t(w)*3,win.data()+size_t(y)*w*3);
                const bool modified=patch_frames(
                    win.data(),h,w,sy0,sx0,snap.data(),snap_y0,snap_x0,snap_w,H,W,
                    raw,f_idx,fy,fx,mw,&cf[0][0],origin_y+sy0,origin_x+sx0,
                    y0-sy0,x0-sx0,y1-sy0,x1-sx0,variance,gain,ws,
                    ey0-sy0,ex0-sx0,ey1-sy0,ex1-sx0);
                if(!modified)continue;
                const int wy0=std::max(ey0,cy0),wy1=std::min(ey1,cy1);
                const int wx0=std::max(ex0,cx0),wx1=std::min(ex1,cx1);
                for(int y=wy0;y<wy1;y++){
                    const float wy_v=tile_w1d(y,y0,y1,tl.fl_y,tl.fr_y);
                    const float* wrow=win.data()+(size_t(y-sy0)*w+(wx0-sx0))*3;
                    const float* srow=snap.data()+(size_t(y-snap_y0)*snap_w+(wx0-snap_x0))*3;
                    float* drow=rgb+(size_t(y)*W+wx0)*3;
                    if(wy_v>=0.999999f && tl.fl_x==0 && tl.fr_x==0){
                        std::copy_n(wrow,size_t(wx1-wx0)*3,drow);
                        continue;
                    }
                    for(int x=wx0;x<wx1;x++){
                        const float wt=wy_v*tile_w1d(x,x0,x1,tl.fl_x,tl.fr_x);
                        const size_t o=size_t(x-wx0)*3;
                        if(wt>=0.999999f){
                            drow[o+0]=wrow[o+0];drow[o+1]=wrow[o+1];drow[o+2]=wrow[o+2];
                        }else if(wt>0.0f){
                            drow[o+0]+=wt*(wrow[o+0]-srow[o+0]);
                            drow[o+1]+=wt*(wrow[o+1]-srow[o+1]);
                            drow[o+2]+=wt*(wrow[o+2]-srow[o+2]);
                        }
                    }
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
}
inline void refine(float* rgb,int H,int W,const uint8_t (&cf)[6][6],const std::vector<std::vector<float>>& raw,
                   double variance,double gain,int origin_y=0,int origin_x=0,
                   int core_y0=0,int core_x0=0,int core_y1=-1,int core_x1=-1,int n_threads=1){
    refine_flow(rgb,H,W,cf,raw,nullptr,nullptr,nullptr,nullptr,variance,gain,origin_y,origin_x,core_y0,core_x0,core_y1,core_x1,n_threads);
}
} // namespace nj_col
