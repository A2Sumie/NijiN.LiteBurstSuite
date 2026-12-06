R"PACKED_METAL(

#include <metal_stdlib>
using namespace metal;
// Full IEEE operation order from the frozen -O3 build. Explicit fma only for
// its scalar remainder horizontally, and in every vertical tap.
#pragma clang fp contract(off)
constant int WG=128;
constant int MR=100;
struct Sizes {int h,w,ws,hs,yin,nh,yout,no; int r0,r1,r2,reserved;};
inline int reflect_mf(int p,int n){if(p>=0 && p<n)return p;int t=p%(2*n);if(t<0)t+=2*n;return t<n?t:2*n-1-t;}
kernel void mf_h(device const float2* src [[buffer(0)]],device float2* tmp [[buffer(1)]],
                 constant float* kw [[buffer(2)]],constant Sizes& a [[buffer(3)]],
                 ushort lid [[thread_index_in_threadgroup]],uint2 group [[threadgroup_position_in_grid]]){
    const int x0=int(group.x)*WG, y=int(group.y), r=a.r2;
    threadgroup float2 cache[WG*2+2*MR];
    threadgroup atomic_uint nz;
    if(lid==0)atomic_store_explicit(&nz,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint anyb=0;int cnt=WG*2+2*r;
    for(int i=int(lid);i<cnt;i+=WG){
        int x=reflect_mf(x0*2+i-r,a.w);
        float2 v=src[y*a.w+x];cache[i]=v;anyb|=as_type<uint>(v.x)|as_type<uint>(v.y);
    }
    if(simd_any(anyb!=0u) && simd_is_first())atomic_store_explicit(&nz,1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int xs=x0+int(lid);if(xs>=a.ws)return;
    const int at=y*a.ws+xs,span=a.nh*a.ws;
    if(!atomic_load_explicit(&nz,memory_order_relaxed)){tmp[at]=0;tmp[span+at]=0;tmp[2*span+at]=0;return;}
    const int pos=int(lid)*2+r,x=xs*2;float2 v=cache[pos];
    for(int g=0;g<3;++g){
        int rg=g==0?a.r0:(g==1?a.r1:a.r2);constant float* w=kw+g*201;
        float2 acc;
        if(x>=rg && x+rg<a.w){
            acc=v*w[rg];int rounded=rg&~3;
            for(int k=1;k<=rounded;++k){float2 sum=cache[pos-k]+cache[pos+k];float2 product=sum*w[rg+k];acc=acc+product;}
            for(int k=rounded+1;k<=rg;++k)acc=fma(cache[pos-k]+cache[pos+k],w[rg+k],acc);
        }else{
            acc=float2(0.);for(int k=-rg;k<=rg;++k)acc=fma(cache[pos+k],w[rg+k],acc);
        }
        tmp[g*span+at]=acc;
    }
}
kernel void mf_v(device const float2* t [[buffer(0)]],device float* resp [[buffer(1)]],
                 device float* mass [[buffer(2)]],constant float* kw [[buffer(3)]],constant Sizes& a [[buffer(4)]],
                 uint2 p [[thread_position_in_grid]]){
    int x=int(p.x),yo=int(p.y);if(x>=a.ws || yo>=a.no)return;
    int y=(a.yout+yo)*2,at=(y-a.yin)*a.ws+x,span=a.nh*a.ws;
    float v[3];
    for(int g=0;g<3;++g){
        int r=g==0?a.r0:(g==1?a.r1:a.r2);constant float* w=kw+201*g;device const float2* s=t+g*span;
        float2 z=s[at]*w[r];
        if(y>=r && y+r<a.h){
            for(int k=1;k<=r;++k)z=fma(s[at-k*a.ws]+s[at+k*a.ws],w[r+k],z);
        }else{
            for(int k=1;k<=r;++k){int m=reflect_mf(y-k,a.h)-a.yin,n=reflect_mf(y+k,a.h)-a.yin;
                z=fma(s[m*a.ws+x]+s[n*a.ws+x],w[r+k],z);}
        }
        v[g]=precise::divide(z.x,max(1.e-5f,z.y));if(!g)mass[yo*a.ws+x]=z.y;
    }
    resp[yo*a.ws+x]=fma(0.6f,v[2],fma(-1.6f,v[1],v[0]));
}
kernel void mf_gh(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],
                  constant float* k [[buffer(2)]],constant Sizes& a [[buffer(3)]],device const float* edge [[buffer(4)]],
                  uint2 q [[thread_position_in_grid]]){
    int i=int(q.x),y=int(q.y),c=a.reserved,x=i/c,ch=i%c,r=a.r0;
    if(i>=a.w*c || y>=a.nh)return;
    if(x<r || x+r>=a.w){
        int j=x<r?x:r+x-(a.w-r);
        dst[y*a.w*c+i]=edge[(y*2*r+j)*c+ch];return;
    }
    device const float* p=src+y*a.w*c+i;
    float v=k[r]*p[0];
    int z=r&~(c==1?3:7);
    for(int j=1;j<=z;++j)v=v+k[r+j]*(p[-j*c]+p[j*c]);
    for(int j=z+1;j<=r;++j)v=fma(k[r+j],p[-j*c]+p[j*c],v);
    dst[y*a.w*c+i]=v;
}
kernel void mf_gh_fast(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],
                       constant float* k [[buffer(2)]],constant Sizes& a [[buffer(3)]],
                       uint2 q [[thread_position_in_grid]]){
    int i=int(q.x),y=int(q.y),c=a.reserved,x=i/c,ch=i%c,r=a.r0,sw=a.w*c;
    if(i>=sw || y>=a.nh)return;
    device const float* row=src+y*sw;
    float v;
    if(x>=r && x+r<a.w){
        device const float* p=row+i;
        v=k[r]*p[0];
        for(int j=1;j<=r;++j)v=fma(k[r+j],p[-j*c]+p[j*c],v);
    }else{
        v=0.f;
        for(int j=-r;j<=r;++j)v=fma(k[r+j],row[reflect_mf(x+j,a.w)*c+ch],v);
    }
    dst[y*sw+i]=v;
}
kernel void mf_gv(device const float* inp [[buffer(0)]],device float* dst [[buffer(1)]],
                  constant float* k [[buffer(2)]],constant Sizes& a [[buffer(3)]],uint2 q [[thread_position_in_grid]]){
    int i=int(q.x),yo=int(q.y),y=a.yout+yo,c=a.reserved,r=a.r0,sw=a.w*c;
    if(i>=sw||yo>=a.no)return;
    const int at=(y-a.yin)*sw+i;float v=k[r]*inp[at];
    if(y>=r && y+r<a.h){for(int j=1;j<=r;++j)v=fma(k[r+j],inp[at-j*sw]+inp[at+j*sw],v);}
    else{for(int j=1;j<=r;++j){int m=reflect_mf(y-j,a.h)-a.yin,n=reflect_mf(y+j,a.h)-a.yin;
        v=fma(k[r+j],inp[m*sw+i]+inp[n*sw+i],v);}}
    dst[yo*sw+i]=v;
}
struct Rank {uint w,h,mx,my,plane,shift,mask,p0,p1,dual;};
kernel void mf_hist(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],
                    device uint* block [[buffer(2)]],constant Rank& z [[buffer(3)]],
                    uint th [[thread_index_in_threadgroup]],uint g [[threadgroup_position_in_grid]]){
    threadgroup atomic_uint counts[512];
    atomic_store_explicit(&counts[th],0u,memory_order_relaxed);
    atomic_store_explicit(&counts[th+256],0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint iw=z.w-2*z.mx,ih=z.h-2*z.my;
    for(uint j=g*4096+th;j<min((g+1)*4096,iw*ih);j+=256){
        uint row=j/iw,ix=(row+z.my)*z.w+(j-row*iw)+z.mx;
        uint u=as_type<uint>(z.plane?a[ix]:.5f*(a[ix]+b[ix]));
        uint code=u&z.mask,bin=(u>>z.shift)&255u;
        if(code==z.p0)atomic_fetch_add_explicit(&counts[bin],1u,memory_order_relaxed);
        else if(z.dual && code==z.p1)atomic_fetch_add_explicit(&counts[256+bin],1u,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    block[g*512+th]=atomic_load_explicit(&counts[th],memory_order_relaxed);
    block[g*512+256+th]=atomic_load_explicit(&counts[256+th],memory_order_relaxed);
}
kernel void mf_reduce(device const uint* block [[buffer(0)]],device uint* out [[buffer(1)]],constant uint& ng [[buffer(2)]],
                      uint th [[thread_index_in_threadgroup]],uint bin [[threadgroup_position_in_grid]]){
    threadgroup uint v[256];uint n=0;
    for(uint k=th;k<ng;k+=256)n+=block[k*512+bin];
    v[th]=n;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=128;d;d>>=1){if(th<d)v[th]+=v[th+d];threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(th==0)out[bin]=v[0];
}
struct Score {uint n,ki;float mt,sd;};
kernel void mf_half(device const float* r0 [[buffer(0)]],device const float* r1 [[buffer(1)]],
                    device const float* m0 [[buffer(2)]],device const float* m1 [[buffer(3)]],
                    device float* inv [[buffer(4)]],device float* hw [[buffer(5)]],constant Score& z [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(i>=z.n)return;
    float floor=.12f*z.mt;
    float a=.5f*z.mt*(precise::divide(1.f,max(floor,m0[i]))+precise::divide(1.f,max(floor,m1[i])));
    inv[i]=a;
    float raw=.5f*(r0[i]-r1[i]);float q=precise::divide(raw,precise::sqrt(a));hw[i]=q*q;
}
// For the scalar variance field, the ordered horizontal boundary is a double
// dot of float32 inputs (up to 177 terms). M1 lacks FP64. Boundary strips
// are supplied by host, which performs the exact reference FP64 operations.
kernel void mf_score(device const float* r0 [[buffer(0)]],device const float* r1 [[buffer(1)]],
                     device const float* m0 [[buffer(2)]],device const float* m1 [[buffer(3)]],
                     device const float* inv [[buffer(4)]],device const float* vs [[buffer(5)]],
                     device float* power [[buffer(6)]],device float* nulls [[buffer(7)]],
                     device float* sign [[buffer(8)]],device uchar* kind [[buffer(9)]],constant Score& z [[buffer(10)]],uint i [[thread_position_in_grid]]){
    if(i>=z.n)return;
    if(min(m0[i],m1[i])<.15f*z.mt)return;
    float avg=.5f*(r0[i]+r1[i]),hf=.5f*(r0[i]-r1[i]);
    float v=fma(fma(.58f*z.sd,z.sd,.42f*vs[i]),inv[i],1.e-12f);
    float sv=precise::divide(1.f,precise::sqrt(v));
    float sc=fabs(avg)*sv;
    sc=precise::divide(sc,precise::sqrt(fma(max(0.f,precise::divide(hf*hf,v)-4.f),.20f,1.f)));
    float ns=fabs(hf)*sv;if(ns>nulls[i])nulls[i]=ns;
    if(sc>power[i]){power[i]=sc;kind[i]=uchar(z.ki);sign[i]=avg>=0.f?1.f:-1.f;}
}
// Twice-precision dot. Error-free product and two-sum; only the low-word
// accumulation is rounded. Certify the final FLOAT bin, else list it for the
// exact original FP64 host loop.
struct Sum {float hi,lo,qabs,ab;};
inline void acc_dot(thread Sum& a,float k,float x){
    float p=k*x,pe=fma(k,x,-p),h=a.hi+p;
    float e=fabs(a.hi)>=fabs(p)?(a.hi-h)+p:(p-h)+a.hi;
    float el=e+pe;
    a.lo=a.lo+el;a.qabs=a.qabs+(fabs(e)+fabs(pe)+fabs(a.lo));a.ab=a.ab+fabs(p);a.hi=h;
}
inline bool certified(Sum a, int n, uint anyb, thread float& v) {
    if(!anyb){v=0.f;return true;}
    v=a.hi+a.lo;
    float low=fabs(a.hi)>=fabs(a.lo)?(a.hi-v)+a.lo:(a.lo-v)+a.hi;
    uint u=as_type<uint>(fabs(v));
    if(u<0x02000000u||u>=0x7f7fffffu||!isfinite(a.qabs)||!isfinite(a.ab))return false;
    float step=min(as_type<float>(u+1)-fabs(v),fabs(v)-as_type<float>(u-1));
    // 4 unit-roundoffs upper-bound the two low additions and their bound's
    // own positive sum; the CPU bound allows four FP64 roundings per term.
    float e=a.qabs*0x1p-22f+a.ab*(float(n)*0x1p-50f)+float(n)*0x1p-120f;
    return fabs(low)+e < .5f*step;
}
struct Poly {int h,w,c,r,yin,nh,yout,no,capacity;};
inline void save_ambiguous(uint i,device atomic_uint* n,device uint* list,int cap){
    uint at=atomic_fetch_add_explicit(n,1u,memory_order_relaxed);if(at<uint(cap))list[at]=i;
}
kernel void mf_polyh(device const float* src [[buffer(0)]],device float* tg [[buffer(1)]],device float* td [[buffer(2)]],
                     constant float* kw [[buffer(3)]],constant Poly& q [[buffer(4)]],device atomic_uint* count [[buffer(5)]],
                     device uint* idx [[buffer(6)]],uint2 t [[thread_position_in_grid]]){
    int i=int(t.x),y=int(t.y),stride=q.w*q.c;if(i>=stride||y>=q.nh)return;
    int x=i/q.c,c=i%q.c;const int j=y*stride+i;Sum a{},b{};uint nz=0;
    for(int k=-q.r;k<=q.r;++k){
        float v=src[y*stride+reflect_mf(x+k,q.w)*q.c+c];nz|=as_type<uint>(v);
        acc_dot(a,kw[k+q.r],v);acc_dot(b,kw[201+k+q.r],v);
    }
    float u,v;bool p=certified(a,4*q.r+3,nz,u),s=certified(b,4*q.r+3,nz,v);tg[j]=u;td[j]=v;
    if(!(p&&s))save_ambiguous(j,count,idx,q.capacity);
}
kernel void mf_polyv(device const float* tg [[buffer(0)]],device const float* td [[buffer(1)]],device float* dst [[buffer(2)]],
                     constant float* kw [[buffer(3)]],constant Poly& q [[buffer(4)]],device atomic_uint* count [[buffer(5)]],
                     device uint* idx [[buffer(6)]],uint2 t [[thread_position_in_grid]]){
    int i=int(t.x),yo=int(t.y),y=q.yout+yo,stride=q.c*q.w;if(i>=stride||yo>=q.no)return;
    Sum a{};uint nz=0;
    for(int k=-q.r;k<=q.r;++k){
        int u=(reflect_mf(y+k,q.h)-q.yin)*stride+i;float m=td[u],v=tg[u];nz|=as_type<uint>(m)|as_type<uint>(v);
        acc_dot(a,kw[k+q.r],m);acc_dot(a,-kw[201+k+q.r],v);
    }
    float val;bool ok=certified(a,8*q.r+5,nz,val);dst[yo*stride+i]=val;
    if(!ok)save_ambiguous(yo*stride+i,count,idx,q.capacity);
}
// Pure-GPU strict IEEE TwoSum (~44-bit precision, fp contract off, fastMathEnabled=NO).
// Exploits even kernel symmetry in interior without CPU repair stalls.
struct DSum { float hi, lo; };
inline void acc_ts(thread DSum& a, float k, float x) {
    float p = k * x, pe = fma(k, x, -p);
    float h = a.hi + p;
    float e = (fabs(a.hi) >= fabs(p)) ? ((a.hi - h) + p) : ((p - h) + a.hi);
    a.hi = h;
    a.lo = a.lo + (e + pe);
}
inline void acc_sym(thread DSum& a, float k, float x0, float x1) {
    float s = x0 + x1;
    float se = (fabs(x0) >= fabs(x1)) ? ((x0 - s) + x1) : ((x1 - s) + x0);
    float p = k * s, pe = fma(k, s, -p);
    float h = a.hi + p;
    float e = (fabs(a.hi) >= fabs(p)) ? ((a.hi - h) + p) : ((p - h) + a.hi);
    a.hi = h;
    a.lo = a.lo + (e + pe + k * se);
}
kernel void mf_polyh_fast(device const float* src [[buffer(0)]],device float* tg [[buffer(1)]],
                          device float* td [[buffer(2)]],constant float* kw [[buffer(3)]],
                          constant Poly& q [[buffer(4)]],uint2 t [[thread_position_in_grid]]){
    int i=int(t.x),y=int(t.y),stride=q.w*q.c;if(i>=stride||y>=q.nh)return;
    int x=i/q.c,c=i%q.c,r=q.r;const int j=y*stride+i;
    DSum a{0.f,0.f},b{0.f,0.f};
    if(x>=r&&x+r<q.w){
        device const float* p=src+j;
        float v0=p[0];
        acc_ts(a,kw[r],v0);acc_ts(b,kw[201+r],v0);
        for(int k=1;k<=r;++k){
            float vm=p[-k*q.c],vp=p[k*q.c];
            acc_sym(a,kw[r+k],vm,vp);
            acc_sym(b,kw[201+r+k],vm,vp);
        }
    }else{
        device const float* row=src+y*stride;
        for(int k=-r;k<=r;++k){
            float v=row[reflect_mf(x+k,q.w)*q.c+c];
            acc_ts(a,kw[r+k],v);acc_ts(b,kw[201+r+k],v);
        }
    }
    tg[j]=a.hi+a.lo;
    td[j]=b.hi+b.lo;
}
kernel void mf_polyv_fast(device const float* tg [[buffer(0)]],device const float* td [[buffer(1)]],
                          device float* dst [[buffer(2)]],constant float* kw [[buffer(3)]],
                          constant Poly& q [[buffer(4)]],uint2 t [[thread_position_in_grid]]){
    int i=int(t.x),yo=int(t.y),y=q.yout+yo,stride=q.c*q.w,r=q.r;if(i>=stride||yo>=q.no)return;
    DSum a{0.f,0.f};
    const int c_off=(y-q.yin)*stride+i;
    acc_ts(a,kw[r],td[c_off]);
    acc_ts(a,-kw[201+r],tg[c_off]);
    if(y>=r&&y+r<q.h){
        for(int k=1;k<=r;++k){
            int um=c_off-k*stride,up=c_off+k*stride;
            acc_sym(a,kw[r+k],td[um],td[up]);
            acc_sym(a,-kw[201+r+k],tg[um],tg[up]);
        }
    }else{
        for(int k=1;k<=r;++k){
            int um=(reflect_mf(y-k,q.h)-q.yin)*stride+i;
            int up=(reflect_mf(y+k,q.h)-q.yin)*stride+i;
            acc_sym(a,kw[r+k],td[um],td[up]);
            acc_sym(a,-kw[201+r+k],tg[um],tg[up]);
        }
    }
    dst[yo*stride+i]=a.hi+a.lo;
}

)PACKED_METAL"
