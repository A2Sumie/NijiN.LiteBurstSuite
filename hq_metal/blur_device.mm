#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unistd.h>

namespace {
NSString* const program=@R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct D{uint h,w,r,cut;};
inline int refl(int x,int n){if(uint(x)<uint(n))return x;if(x<0)return -x;return 2*(n-1)-x;}
inline bool outside(float x,uint cut){uint u=as_type<uint>(x)&0x7fffffffu;return u!=0u&&(u<cut||u>0x58000000u);}
kernel void sx(device const float* inp [[buffer(0)]],device float* dst [[buffer(1)]],constant float* k [[buffer(2)]],
               constant D& z [[buffer(3)]],device atomic_uint &bad [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
    constexpr int X=128,Y=4,R=96;threadgroup float cache[Y][X+2*R];
    const int r=int(z.r),gx=int(group.x)*X,gy=int(group.y)*Y;bool danger=false;
    for(int at=t;at<Y*(X+2*r);at+=128){
        int y=at/(X+2*r),p=at-y*(X+2*r),x=gx+p-r;
        if(x>=int(z.w)+r)x=int(z.w)-1;int ri=refl(x,int(z.w));
        float a=inp[min(gy+y,int(z.h)-1)*z.w+uint(ri)];danger|=outside(a,z.cut);cache[y][p]=a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int y=0;y<Y;y++)if(gy+y<int(z.h)&&gx+int(t)<int(z.w)){
        int i=int(t)+r;float a=cache[y][i]*k[0];
        for(int d=1;d<=r;d++)a=fma(k[d],cache[y][i-d]+cache[y][i+d],a);
        danger|=outside(a,z.cut);dst[(gy+y)*z.w+uint(gx)+t]=a;
    }
    if(simd_any(danger)&&simd_is_first())atomic_store_explicit(&bad,1u,memory_order_relaxed);
}
kernel void sy(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],constant float* k [[buffer(2)]],
               constant D& z [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
    constexpr int X=16,Y=64,R=96;threadgroup float cache[(Y+2*R)*X];
    int r=int(z.r),gx=int(group.x)*X,gy=int(group.y)*Y,x=gx+int(t&15);
    for(int at=int(t);at<(Y+2*r)*X;at+=128){
        int yy=gy+at/X-r;if(yy>=int(z.h)+r)yy=int(z.h)-1;
        cache[at]=src[refl(yy,int(z.h))*z.w+uint(min(gx+(at%X),int(z.w)-1))];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int sub=int(t)/X;sub<Y;sub+=8){int y=gy+sub;if(y>=int(z.h)||x>=int(z.w))continue;
        int i=(sub+r)*X+(int(t)&15);float a=cache[i]*k[0];
        for(int d=1;d<=r;d++)a=fma(k[d],cache[i-d*X]+cache[i+d*X],a);
        dst[y*z.w+uint(x)]=a;
    }
}
)MSL";
struct Machine{
    id<MTLDevice> gpu=nil;id<MTLComputePipelineState> h=nil,v=nil;
    Machine(){if(@available(macOS 15.0,*)){
        gpu=MTLCreateSystemDefaultDevice();if(!gpu||gpu.maxThreadgroupMemoryLength<16384)return;
        MTLCompileOptions* opts=[MTLCompileOptions new];opts.mathMode=MTLMathModeSafe;opts.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError* error=nil;auto lib=[gpu newLibraryWithSource:program options:opts error:&error];if(!lib)return;
        h=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sx"] error:&error];
        v=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sy"] error:&error];
    }}
};
struct State{id<MTLCommandQueue> q=nil;id<MTLBuffer> tmp=nil,bad=nil;};
}
extern "C" bool resident_band_gauss(const float* input,float* output,int h,int w,const float* k,int r){
    if(r<5||r>96||(w&3)||h<=2*r||w<=2*r||input==output||size_t(h)*w<262144||size_t(h)*w>INT32_MAX)return false;
    int emin=0;for(int j=0;j<=r;j++){if(!(k[j]>0.f&&k[j]<=1.f))return false;emin=std::min(emin,std::ilogb(k[j]));}
    // Normal x and k carry bits down to exponent e-23. Products must remain
    // multiples of 2^-126 even after cancellation in either FMA pass.
    int exp=-80-emin;if(exp< -125||exp>0)return false;
    const uint32_t d[]={uint32_t(h),uint32_t(w),uint32_t(r),uint32_t(exp+127)<<23};
    @autoreleasepool{
        static Machine dev;if(!dev.h||!dev.v)return false;
        const size_t n=size_t(h)*w*4;static thread_local State s;
        if(!s.q)s.q=[dev.gpu newCommandQueue];
        if(!s.bad)s.bad=[dev.gpu newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if(!s.tmp||s.tmp.length<n)s.tmp=[dev.gpu newBufferWithLength:n options:MTLResourceStorageModePrivate];
        if(!s.q||!s.tmp||!s.bad)return false;
        const size_t page=getpagesize();auto mapper=[&](void* a,size_t& o){
            const auto p=reinterpret_cast<uintptr_t>(a);o=p%page;
            return [dev.gpu newBufferWithBytesNoCopy:reinterpret_cast<void*>(p-o) length:((n+o+page-1)/page)*page options:MTLResourceStorageModeShared deallocator:nil];};
        size_t so=0,oo=0;id<MTLBuffer> src=mapper((void*)input,so),dst=mapper(output,oo);if(!src||!dst)return false;
        *static_cast<uint32_t*>(s.bad.contents)=0;auto cb=[s.q commandBuffer];if(!cb)return false;
        for(int j=0;j<2;++j){auto e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:j?dev.v:dev.h];[e setBuffer:j?s.tmp:src offset:j?0:so atIndex:0];[e setBuffer:j?dst:s.tmp offset:j?oo:0 atIndex:1];
            [e setBytes:k length:4*(r+1) atIndex:2];[e setBytes:d length:sizeof(d) atIndex:3];if(!j)[e setBuffer:s.bad offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((w+(j?15:127))/(j?16:128),(h+(j?63:3))/(j?64:4),1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];
        }
        [cb commit];[cb waitUntilCompleted];
        return cb.status==MTLCommandBufferStatusCompleted && !*static_cast<uint32_t*>(s.bad.contents);
    }
}
