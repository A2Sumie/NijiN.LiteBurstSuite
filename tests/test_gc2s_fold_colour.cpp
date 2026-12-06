#include "../heraw_gpu_backend.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(bool b, const char* s) { if (!b) throw std::runtime_error(s); }

int main() {
    using namespace heraw_gc2s;
    for (uint32_t k=0;k<=0xffffu;++k) {
        const int exponent=(k>>10)&31, frac=k&1023;
        const float f=f16_bits_to_f32(uint16_t(k));
        if(exponent<31) {
            const float val=exponent ? std::ldexp(float(1024+frac),exponent-25) : std::ldexp(float(frac),-24);
            check(f==(k&0x8000 ? -val:val) && std::signbit(f)==bool(k&0x8000),"binary16 finite widening");
        } else {
            uint32_t raw; std::memcpy(&raw,&f,4);
            check(raw==((k&0x8000u)<<16 | 0x7f800000u | uint32_t(frac)<<13),"binary16 pilot sentinel");
        }
    }
    constexpr int n=32, c=n/2;
    std::vector<float> g(n*n,.01f);
    std::vector<uint32_t> a(n*n), b(n*n);
    for(int y=0;y<n;++y) for(int x=0;x<n;++x) {
        const float blue=std::abs(x-c)<=1 ? .03125f : 0.0f;
        a[y*n+x]=b[y*n+x]=pack_f16x2(0.0f,blue);
    }
    float r=0,blue=0;
    gc2s_restore_paired(c,c,n,n,a.data(),b.data(),g.data(),0,0,r,blue);
    check(r==0 && std::fabs(blue-.03125f)<1e-7f,"pure blue line with two exact observations");
    for(auto& v:b) v=pack_f16x2(0,0);
    blue=0; gc2s_restore_paired(c,c,n,n,a.data(),b.data(),g.data(),0,0,r,blue);
    check(blue==0 && r==0,"a single-fold transient is not a repeatable line");
    std::fill(a.begin(),a.end(),pack_f16x2(.03125f,-.015625f));
    b=a; r=-.02f; blue=.012f;
    gc2s_restore_paired(c,c,n,n,a.data(),b.data(),g.data(),0,0,r,blue);
    check(r==-.02f && blue==.012f,"constant chroma has no spatial detail to restore");
    for(auto& v:b) v=0x7fff7fff;
    blue=.024f; gc2s_restore_paired(c,c,n,n,a.data(),b.data(),g.data(),0,0,r,blue);
    check(blue==.024f,"missing second fold preserves the five-level estimate");

    heraw_gpu::Stage45GpuJob ref;
    uint8_t other[6][6]{};
    for(int py=0;py<2;++py) for(int px=0;px<2;++px) {
        for(int y=0;y<6;++y) for(int x=0;x<6;++x) other[y][x]=ref.cfa6x6[(py+y)%6][(px+x)%6];
        check(heraw_gpu::is_periodic_bayer_cfa(other),"Bayer phase is translation invariant");
    }
    other[4][4]=(other[4][4]+1)%3;
    check(!heraw_gpu::is_periodic_bayer_cfa(other),"nonperiodic sensor table");

    auto edge=[](int h,int w,bool rotated) {
        std::vector<float> z(h*w);
        for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
            const int u=rotated?y:x,v=rotated?w-1-x:y;
            z[y*w+x]=.1f+.038f*std::sin(.43f*u+.03f*v)+.006f*std::sin(.27f*v);
        }
        heraw_gpu::Stage45GpuJob j; j.H1=h; j.W1=w; j.g0_ha_1x=z.data(); j.global_mean_g=.1;
        heraw_gpu::ensure_v3_global_chroma_stats(j); return j.global_edge_p80_den;
    };
    float e=edge(86,128,false), t=edge(128,86,true);
    check(e>0 && std::fabs(e-t)<1e-6f,"orientation-dependent global GC2S edge scale");
    std::printf("GC2S_PHYSICS_PASS edge90=(%.8f,%.8f)\n",e,t);
}
