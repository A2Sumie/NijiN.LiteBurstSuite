#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

static NSString *const kernel=@R"MSL(
#include <metal_stdlib>
using namespace metal;
struct P {uint hq,wq,step,rad;};
inline int refl(int x,int n){if(uint(x)<uint(n))return x;if(n==1)return 0;int k=x%(2*n-2);if(k<0)k+=2*n-2;return k<n?k:2*n-2-k;}
inline bool invalid(float v){uint u=as_type<uint>(v)&0x7fffffff;return u!=0 && (u<0x1f000000u || u>0x52800000u);}
kernel void hp(device const float* z [[buffer(0)]],device float2* d [[buffer(1)]],
               constant float* k [[buffer(2)]],constant P& p [[buffer(3)]],device atomic_uint& bad [[buffer(4)]],uint2 q [[thread_position_in_grid]]){
    int w=int(p.wq/p.step),x=int(q.x/3),c=int(q.x%3),r=int(p.rad),xq=x*p.step,y=q.y;if(x>=w||uint(y)>=p.hq)return;
    device const float* s=z+uint(y)*p.wq*3+c;float a=0,b=0;constant float* kt=k+2*r+1;
    if(xq>=r&&xq+r<int(p.wq)){
        a=k[r]*s[3*xq];for(int j=1;j<=r;j++){
            float u=s[3*(xq-j)],v=s[3*(xq+j)];
            a=fma(k[r+j],v+u,a);b=fma(kt[r+j],v-u,b);
        }
    }else{
        for(int j=-r;j<=r;j++){float v=s[3*refl(xq+j,int(p.wq))];a=fma(k[r+j],v,a);b=fma(kt[r+j],v,b);}
    }
    if(invalid(a)||invalid(b))atomic_store_explicit(&bad,1u,memory_order_relaxed);
    d[(q.y*uint(w))*3+q.x]=float2(a,b);
}
kernel void vp(device const float2* s [[buffer(0)]],device packed_float3* d [[buffer(1)]],
               constant float* k [[buffer(2)]],constant P& p [[buffer(3)]],uint2 q [[thread_position_in_grid]]){
    uint n=3*p.wq/p.step,yq=q.y*p.step;if(q.x>=n||yq>=p.hq)return;
    int r=int(p.rad);constant float* kt=k+2*r+1;float2 c=s[yq*n+q.x];float a=k[r]*c.x,b=k[r]*c.y,e=0;
    for(int j=1;j<=r;j++){
        const float2 l=s[refl(int(yq)-j,int(p.hq))*n+q.x],h=s[refl(int(yq)+j,int(p.hq))*n+q.x];
        a=fma(k[r+j],h.x+l.x,a);b=fma(k[r+j],h.y+l.y,b);e=fma(kt[r+j],h.x-l.x,e);
    }
    d[q.y*n+q.x]=packed_float3(a,b,e);
}
)MSL";

struct HqRHSDevice{
    id<MTLDevice> gpu;
    id<MTLComputePipelineState> h,v;
    HqRHSDevice(){
        if(@available(macOS 15.0,*)){
            gpu=MTLCreateSystemDefaultDevice();if(!gpu)return;
            MTLCompileOptions *opt=[MTLCompileOptions new];opt.mathMode=MTLMathModeSafe;opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
            NSError* err=nil;id<MTLLibrary> lib=[gpu newLibraryWithSource:kernel options:opt error:&err];if(!lib)return;
            id<MTLFunction> hf=[lib newFunctionWithName:@"hp"],vf=[lib newFunctionWithName:@"vp"];
            h=[gpu newComputePipelineStateWithFunction:hf error:&err];v=[gpu newComputePipelineStateWithFunction:vf error:&err];
        }
    }
};
struct HqRHSBuffers{
    id<MTLCommandQueue> queue;
    id<MTLBuffer> input,hor,output,bad;
};
extern "C" bool hq40_rhs_gpu(const float* src,float* dst,int hq,int wq,int step,int rad,const float* kg,const float* kt){
    if(hq<=0||wq<=0||hq%step||wq%step||rad<1||rad>15||size_t(hq)*wq<(1u<<15))return false;
    @autoreleasepool {
        static HqRHSDevice dev;if(!dev.h||!dev.v)return false;
        const int taps=2*rad+1;float coeff[62];
        for(int j=0;j<taps;j++){coeff[j]=kg[j];coeff[taps+j]=kt[j];}
        for(int j=0;j<2*taps;j++)if(!std::isfinite(coeff[j])||(coeff[j]&&std::abs(coeff[j])<0x1p-12f)||std::abs(coeff[j])>2.f)return false;
        const size_t n=size_t(hq)*wq*3;
        // Values with exponent >= -65 have ULP >= 2^-88. The kernel coefficients'
        // ULP >= 2^-35 ensures every exact product/sum is a multiple of 2^-123.
        uint32_t bad=0;for(size_t i=0;i<n;i++){uint32_t u;std::memcpy(&u,src+i,4);u&=0x7fffffffu;bad|=(u!=0&&(u<0x1f000000u||u>0x52800000u));}
        if(bad)return false;
        static thread_local HqRHSBuffers b;
        if(!b.queue)b.queue=[dev.gpu newCommandQueue];
        auto ensure=[&](id<MTLBuffer> __strong& buf,size_t bytes){if(!buf||buf.length<bytes)buf=[dev.gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];};
        ensure(b.input,4*n);ensure(b.hor,8*n/step);ensure(b.output,12*n/(step*step));ensure(b.bad,4);
        if(!b.queue||!b.input||!b.hor||!b.output||!b.bad)return false;
        std::memcpy(b.input.contents,src,4*n);*static_cast<uint32_t*>(b.bad.contents)=0;
        auto cb=[b.queue commandBuffer];if(!cb)return false;uint32_t p[]={uint32_t(hq),uint32_t(wq),uint32_t(step),uint32_t(rad)};
        for(int axis=0;axis<2;axis++){
            auto e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:axis?dev.v:dev.h];[e setBuffer:axis?b.hor:b.input offset:0 atIndex:0];[e setBuffer:axis?b.output:b.hor offset:0 atIndex:1];
            [e setBytes:coeff length:8*taps atIndex:2];[e setBytes:p length:sizeof(p) atIndex:3];if(!axis)[e setBuffer:b.bad offset:0 atIndex:4];
            [e dispatchThreads:MTLSizeMake(3*wq/step,axis?hq/step:hq,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
        }
        [cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||*static_cast<uint32_t*>(b.bad.contents))return false;
        std::memcpy(dst,b.output.contents,12*n/(step*step));return true;
    }
}
