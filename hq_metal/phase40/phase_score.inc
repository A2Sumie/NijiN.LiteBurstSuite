R"LOCKED(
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

)LOCKED"
