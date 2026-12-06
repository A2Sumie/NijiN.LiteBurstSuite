#pragma once
#if defined(__aarch64__)
#include <arm_neon.h>
namespace exact_colour {
using I=int32x4_t;
static inline I raw4(const int16_t* row,int x,int phase){return vmovl_s16(vld2_s16(row+x).val[phase]);}
static inline I green4(const int* row,int x,int p){return vld2q_s32(row+x).val[p];}
template<int shift> static inline I divzero(I v){
    const I sign=vshrq_n_s32(v,31);
    return vshrq_n_s32(vaddq_s32(v,vandq_s32(sign,vdupq_n_s32((1<<shift)-1))),shift);
}
static inline I floor4(const edge::Noise& noise,int c,I v){
    int x[4],f[4];vst1q_s32(x,v);
    for(int i=0;i<4;++i)f[i]=std::max(4,int(2*noise.at(c,x[i])));
    return vld1q_s32(f);
}
static inline I mix4(I a,I b,I ga,I gb){
    // Exactly the scalar float operations, including the left associativity of a*t*t.
    auto t=vdivq_f32(vcvtq_f32_s32(gb),vcvtq_f32_s32(vaddq_s32(ga,gb)));
    auto u=vsubq_f32(vdupq_n_f32(1.f),t);
    auto sum=vaddq_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(a),t),t),
                       vmulq_f32(vmulq_f32(vcvtq_f32_s32(b),u),u));
    return vcvtq_s32_f32(vrndiq_f32(vdivq_f32(sum,vaddq_f32(vmulq_f32(t,t),vmulq_f32(u,u)))));
}
static inline void gblock(int* out,int x,int k,int c,const int16_t* r,const int16_t* p,const int16_t* n,
                          const int16_t* pp,const int16_t* nn,const edge::Noise& noise){
    I v=raw4(r,x,k),l=raw4(r,x-1,k),rt=raw4(r,x+1,k),u=raw4(p,x,k),d=raw4(n,x,k);
    I ch=vsubq_s32(vsubq_s32(vaddq_s32(v,v),raw4(r,x-2,k)),raw4(r,x+2,k));
    I cv=vsubq_s32(vsubq_s32(vaddq_s32(v,v),raw4(pp,x,k)),raw4(nn,x,k));
    I floor=floor4(noise,c,v);
    I span=vshrq_n_s32(vaddq_s32(floor,vsubq_s32(vmaxq_s32(vmaxq_s32(l,rt),vmaxq_s32(u,d)),
                                     vminq_s32(vminq_s32(l,rt),vminq_s32(u,d)))),1);
    const auto dir=[&](I a,I b,I z){return vaddq_s32(divzero<1>(vaddq_s32(a,b)),
        vmaxq_s32(vnegq_s32(span),vminq_s32(span,divzero<2>(z))));};
    I gh=vaddq_s32(floor,vaddq_s32(vabdq_s32(l,rt),vabsq_s32(ch)));
    I gv=vaddq_s32(floor,vaddq_s32(vabdq_s32(u,d),vabsq_s32(cv)));
    int32x4x2_t pair;pair.val[k]=mix4(dir(l,rt,ch),dir(u,d,cv),gh,gv);pair.val[1-k]=raw4(r,x,1-k);
    vst2q_s32(out+x,pair);
}
static inline uint16x4_t encode(I v){
    // [0,30000] * 65535 / 30000 rounded = (v*4369+1000)/2000.
    // ceil(2^39/2000) overshoots by < 1/2000 over this entire numerator range.
    const uint32_t inv=274877907u;
    auto z=vreinterpretq_u32_s32(vmaxq_s32(vdupq_n_s32(0),vminq_s32(v,vdupq_n_s32(30000))));
    auto a=vmlaq_n_u32(vdupq_n_u32(1000),z,4369);
    auto h=vcombine_u32(vshrn_n_u64(vmull_n_u32(vget_low_u32(a),inv),32),vshrn_n_u64(vmull_n_u32(vget_high_u32(a),inv),32));
    return vmovn_u32(vshrq_n_u32(h,7));
}
static inline void rgbblock(uint16_t* dest,int x,int k,int c,const int16_t* r,const int16_t* p,const int16_t* n,
                            const int* gp,const int* gc,const int* gn,const edge::Noise& noise){
    const int j=1-k;I all[2][3];
    const I g=green4(gc,x,k),gj=green4(gc,x,j);all[k][1]=g;all[j][1]=gj;
    const I lu=raw4(p,x-1,k),ld=raw4(n,x-1,k),ru=raw4(p,x+1,k),rd=raw4(n,x+1,k);
    const I glu=green4(gp,x-1,k),gld=green4(gn,x-1,k),gru=green4(gp,x+1,k),grd=green4(gn,x+1,k);
    const I a=vaddq_s32(vsubq_s32(lu,glu),vsubq_s32(rd,grd)), b=vaddq_s32(vsubq_s32(ru,gru),vsubq_s32(ld,gld));
    const I f=floor4(noise,2-c,g);
    const I ga=vaddq_s32(f,vaddq_s32(vabdq_s32(lu,rd),vabdq_s32(glu,grd)));
    const I gb=vaddq_s32(f,vaddq_s32(vabdq_s32(ru,ld),vabdq_s32(gru,gld)));
    all[k][c]=raw4(r,x,k);all[k][2-c]=vaddq_s32(g,mix4(divzero<1>(a),divzero<1>(b),ga,gb));
    const I hor=vaddq_s32(vsubq_s32(raw4(r,x-1,j),green4(gc,x-1,j)),vsubq_s32(raw4(r,x+1,j),green4(gc,x+1,j)));
    const I vert=vaddq_s32(vsubq_s32(raw4(p,x,j),green4(gp,x,j)),vsubq_s32(raw4(n,x,j),green4(gn,x,j)));
    all[j][c]=vaddq_s32(gj,divzero<1>(hor));all[j][2-c]=vaddq_s32(gj,divzero<1>(vert));
    uint16x8x3_t packed;
    for(int ch=0;ch<3;++ch){
        const auto z=vzip_u16(encode(all[0][ch]),encode(all[1][ch]));
        packed.val[ch]=vcombine_u16(z.val[0],z.val[1]);
    }
    vst3q_u16(dest+size_t(x)*3,packed);
}
}
#endif
