#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace {
using Buf=id<MTLBuffer>;
static NSString* const source=@R"NAT(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P{uint h,w,r;};
inline int reflect(int x,int n){if(uint(x)<uint(n))return x;int m=x%(2*n);if(m<0)m+=2*n;return m<n?m:2*n-1-m;}
inline bool unsafe(uint u){u&=0x7fffffffu;return u!=0&&(u<0x1f000000u||u>0x53800000u);}
kernel void nh(device const float* a [[buffer(0)]],device float* o [[buffer(1)]],constant P& p [[buffer(2)]],constant float* k [[buffer(3)]],
               device atomic_uint& flag [[buffer(4)]],constant uint& mask [[buffer(5)]],uint2 t [[thread_position_in_grid]]){
    uint sw=p.w*3;if(t.y>=p.h||t.x>=sw)return;uint i=t.y*sw+t.x;int x=int(t.x/3),c=int(t.x%3),r=int(p.r);float s=0.f;
    // Slot 2 and 3 of the reliability convolution are squares. Their taps
    // and values are nonnegative, so the horizontal and vertical sums cannot
    // cancel. A (nonzero) operand >=2^-110 times k>=2^-15 is normal in FP32.
    const bool nonneg=(p.r==13&&mask!=1)||(p.r==10&&mask==1);
    uint raw=as_type<uint>(a[i]),bits=raw&0x7fffffffu;
    bool bad=nonneg?(bits&&(raw>=0x80000000u||bits<0x08800000u||bits>0x53800000u)):unsafe(raw);
    if(x>=r&&x+r<int(p.w)){
        s=k[r]*a[i];for(int j=1;j<=r;++j){float v=a[i+3*j]+a[i-3*j];s=(j<=8)?s+k[r+j]*v:fma(k[r+j],v,s);}
    }else{for(int j=-r;j<=r;++j)s=fma(k[r+j],a[t.y*sw+3*reflect(x+j,p.w)+c],s);}
    raw=as_type<uint>(s);bits=raw&0x7fffffffu;
    bool hbad=nonneg?(bits&&(raw>=0x80000000u||bits<0x08800000u||bits>0x53800000u)):unsafe(raw);
    if(bad||hbad)atomic_fetch_or_explicit(&flag,mask,memory_order_relaxed);o[i]=s;
}
kernel void nv(device const float* a [[buffer(0)]],device float* o [[buffer(1)]],constant P& p [[buffer(2)]],constant float* k [[buffer(3)]],
               uint2 t [[thread_position_in_grid]]){
    uint sw=p.w*3;if(t.y>=p.h||t.x>=sw)return;uint i=t.y*sw+t.x;int y=t.y,r=p.r;float s=k[r]*a[i];
    if(y>=r&&y+r<int(p.h))for(int j=1;j<=r;++j)s=fma(k[r+j],a[i-j*sw]+a[i+j*sw],s);
    else for(int j=1;j<=r;++j)s=fma(k[r+j],a[uint(reflect(y-j,p.h))*sw+t.x]+a[uint(reflect(y+j,p.h))*sw+t.x],s);
    o[i]=s;
}
)NAT";
struct Device{id<MTLDevice> d=nil;id<MTLComputePipelineState> h=nil,v=nil;
    Device(){if(@available(macOS 15.0,*)){d=MTLCreateSystemDefaultDevice();auto opt=[MTLCompileOptions new];opt.mathMode=MTLMathModeSafe;
        opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;NSError* e=nil;
        auto lib=[d newLibraryWithSource:source options:opt error:&e];if(!lib){std::fprintf(stderr,"[NativeM5] %s\n",e.localizedDescription.UTF8String);return;}
        h=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nh"] error:&e];v=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nv"] error:&e];}}
};
struct View{Buf b=nil;size_t pos=0;};
struct Pool{Buf tmp=nil,flag=nil;id<MTLCommandQueue> queue=nil;};
}
extern "C" bool nat_m5_blurs(const float*const* src,float*const* dst,int count,int h,int w,int r,const float* k){
    if(w<2*r+4||h<1||(r!=10&&r!=13))return false;
    @autoreleasepool{
        static Device dev;if(!dev.h||!dev.v)return false;
        // A product has quantum >=2^-88 * 2^-38 >= 2^-126.
        for(int j=0;j<=2*r;++j)if(!(std::abs(k[j])>=0x1p-15f&&std::abs(k[j])<=1.f))return false;
        static thread_local Pool p;const size_t n=size_t(h)*w*3,sz=n*4;const size_t page=getpagesize();
        auto map=[&](const void* v){auto a=uintptr_t(v),z=a%page;return View{[dev.d newBufferWithBytesNoCopy:(void*)(a-z)
                length:(z+sz+page-1)/page*page options:MTLResourceStorageModeShared deallocator:nil],z};};
        if(!p.queue)p.queue=[dev.d newCommandQueue];if(!p.tmp||p.tmp.length<sz)p.tmp=[dev.d newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        if(!p.flag)p.flag=[dev.d newBufferWithLength:4 options:MTLResourceStorageModeShared];if(!p.queue||!p.tmp||!p.flag)return false;
        *(uint32_t*)p.flag.contents=0;auto cb=[p.queue commandBuffer];if(!cb)return false;
        unsigned param[]={unsigned(h),unsigned(w),unsigned(r)};
        for(int f=0;f<count;++f){
            auto a=map(src[f]),o=map(dst[f]);if(!a.b||!o.b)return false;unsigned mask=1u<<f;
            auto e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:dev.h];
            [e setBuffer:a.b offset:a.pos atIndex:0];[e setBuffer:p.tmp offset:0 atIndex:1];[e setBytes:param length:12 atIndex:2];
            [e setBytes:k length:4*(2*r+1) atIndex:3];[e setBuffer:p.flag offset:0 atIndex:4];[e setBytes:&mask length:4 atIndex:5];
            [e dispatchThreads:MTLSizeMake(3*w,h,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
            e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:dev.v];[e setBuffer:p.tmp offset:0 atIndex:0];
            [e setBuffer:o.b offset:o.pos atIndex:1];[e setBytes:param length:12 atIndex:2];[e setBytes:k length:4*(2*r+1) atIndex:3];
            [e dispatchThreads:MTLSizeMake(3*w,h,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
        }
        [cb commit];[cb waitUntilCompleted];auto bad=*(uint32_t*)p.flag.contents;
        if(std::getenv("NS_TRACE"))std::fprintf(stderr,"[NativeM5] r=%d status=%u bad=%u\n",r,unsigned(cb.status),bad);
        return cb.status==MTLCommandBufferStatusCompleted&&!bad;
    }
}
