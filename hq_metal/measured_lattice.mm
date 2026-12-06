#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unistd.h>

namespace {
constexpr int B=128;
NSString *const str=@R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct Cell{uint x;float m,z;};struct D{uint h,w,y,ny,sy,nh;};
int rf(int v,int n){if(uint(v)<uint(n))return v;return v<0?-v:2*(n-1)-v;}
bool unsafe(float x){uint a=as_type<uint>(x)&0x7fffffffu;return a!=0u&&(a<0x20000000u||a>0x58000000u);}
kernel void first(device const Cell* src [[buffer(0)]],device const ulong* of [[buffer(1)]],device float* tmp [[buffer(2)]],
                 constant float* k [[buffer(3)]],constant D& d [[buffer(4)]],device atomic_uint& bad [[buffer(5)]],
                 uint2 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_threadgroup]]){
    constexpr int W=128,R=11,K=23;threadgroup float2 z[4*W+2*R];threadgroup uint ends[2];
    int w=d.w,wq=4*w,x0=int(g.x)*W,start=4*x0-R,count=4*(min(W,w-x0)-1)+2*R+1,y=d.sy+g.y;
    for(int j=int(l);j<count;j+=W)z[j]=float2(0.f);
    if(l<2){uint a=uint(of[y]),b=uint(of[y+1]),key=uint(clamp(l?start+count:start,0,wq));
        while(a<b){uint m=a+(b-a)/2;if(src[m].x<key)a=m+1;else b=m;}ends[l]=a;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool err=false;
    for(uint i=ends[0]+l;i<ends[1];i+=W){Cell s=src[i];z[int(s.x)-start]=float2(s.m,s.z);err|=unsafe(s.m)||unsafe(s.z);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(start<0||start+count>wq){for(int j=int(l);j<count;j+=W){int x=start+j;if(x<0||x>=wq)z[j]=z[rf(x,wq)-start];}
        threadgroup_barrier(mem_flags::mem_threadgroup);}
    int x=x0+int(l);
    if(x<w){
        float2 a=0,b=0;float c=0;
        if(ends[0]<ends[1])for(int j=0;j<K;j++){float2 u=z[int(4*l)+j];a=fma(u,k[j],a);b=fma(u,k[K+j],b);c=fma(u.x,k[2*K+j],c);}
        err|=unsafe(a.x)||unsafe(a.y)||unsafe(b.x)||unsafe(b.y)||unsafe(c);
        uint i=g.y*d.w+x,s=d.nh*d.w;tmp[i]=a.x;tmp[i+s]=b.x;tmp[i+2*s]=c;tmp[i+3*s]=a.y;tmp[i+4*s]=b.y;
    }
    if(simd_any(err)&&simd_is_first())atomic_store_explicit(&bad,1u,memory_order_relaxed);
}
kernel void second(device const float* tmp [[buffer(0)]],device float* out [[buffer(1)]],constant float* k [[buffer(2)]],
                   constant D& d [[buffer(3)]],uint2 p [[thread_position_in_grid]]){
    if(p.x>=d.w||p.y>=d.ny)return;int yq=4*(int(p.y)+int(d.y));uint step=d.nh*d.w;
    float s=0,mx=0,my=0,vx=0,vy=0,xy=0,v=0,zx=0,zy=0;
    for(int j=0;j<23;j++){
        uint pos=(rf(yq+j-11,int(d.h)*4)-int(d.sy))*d.w+p.x;float a=tmp[pos],b=tmp[pos+step],c=tmp[pos+2*step],g=tmp[pos+3*step],t=tmp[pos+4*step];
        float kg=k[j],kt=k[23+j],ku=k[46+j];s=fma(kg,a,s);mx=fma(kg,b,mx);my=fma(kt,a,my);vx=fma(kg,c,vx);vy=fma(ku,a,vy);xy=fma(kt,b,xy);
        v=fma(kg,g,v);zx=fma(kg,t,zx);zy=fma(kt,g,zy);
    }
    uint i=p.y*d.w+p.x,n=d.ny*d.w;out[i]=s;out[i+n]=mx;out[i+2*n]=my;out[i+3*n]=vx;out[i+4*n]=vy;
    out[i+5*n]=xy;out[i+6*n]=v;out[i+7*n]=zx;out[i+8*n]=zy;
}
)MSL";
struct Device{id<MTLDevice> d=nil;id<MTLComputePipelineState> a=nil,b=nil;
    Device(){if(@available(macOS 15.0,*)){d=MTLCreateSystemDefaultDevice();if(!d)return;NSError* e=nil;auto opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;auto lib=[d newLibraryWithSource:str options:opt error:&e];
        if(!lib)return;a=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"first"] error:&e];b=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"second"] error:&e];
    }}
};
struct Buffers{id<MTLCommandQueue> q=nil;id<MTLBuffer> tmp=nil,out=nil,flag=nil;};
}
extern "C" bool photon_lattice_band(const void* cells,const size_t* of,int h,int w,const float* kg,const float* kt,const float* ku,float reg,int ch,float* out){
    if(!cells||!of||h<24||w<24||size_t(h)*w>INT32_MAX/16||!of[4*h]||of[4*h]>UINT32_MAX)return false;
    float k[69];std::copy_n(kg,23,k);std::copy_n(kt,23,k+23);std::copy_n(ku,23,k+46);
    for(float z:k)if(!std::isfinite(z)||(z&&std::abs(z)<0x1p-12f)||std::abs(z)>4)return false;
    @autoreleasepool{
        static Device dev;if(!dev.a||!dev.b)return false;static thread_local Buffers b;
        auto wrap=[&](const void* v,size_t sz,size_t& off){
            size_t p=reinterpret_cast<size_t>(v),page=getpagesize();off=p%page;
            return [dev.d newBufferWithBytesNoCopy:reinterpret_cast<void*>(p-off) length:(sz+off+page-1)/page*page options:MTLResourceStorageModeShared deallocator:nil];};
        auto alloc=[&](id<MTLBuffer> __strong& obj,size_t n,bool shared){if(!obj||obj.length<n)obj=[dev.d newBufferWithLength:n options:shared?MTLResourceStorageModeShared:MTLResourceStorageModePrivate];};
        if(!b.q)b.q=[dev.d newCommandQueue];if(!b.q)return false;
        int band=std::min(h,std::max(8,std::min(256,int((96*1024*1024ULL)/(80*size_t(w))))));
        alloc(b.tmp,size_t(4*band+22)*w*20,false);alloc(b.out,size_t(band)*w*36,true);alloc(b.flag,4,true);if(!b.tmp||!b.out||!b.flag)return false;
        size_t cv=0,ov=0;auto src=wrap(cells,of[4*h]*12,cv),ofs=wrap(of,(4*size_t(h)+1)*sizeof(size_t),ov);if(!src||!ofs)return false;
        for(int y=0;y<h;y+=band)@autoreleasepool{
            int n=std::min(band,h-y),sy=std::max(0,4*y-11),nh=std::min(h*4,4*(y+n-1)+12)-sy;
            uint32_t p[]={uint32_t(h),uint32_t(w),uint32_t(y),uint32_t(n),uint32_t(sy),uint32_t(nh)};
            *static_cast<uint32_t*>(b.flag.contents)=0;auto cb=[b.q commandBuffer];if(!cb)return false;
            auto e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:dev.a];[e setBuffer:src offset:cv atIndex:0];[e setBuffer:ofs offset:ov atIndex:1];[e setBuffer:b.tmp offset:0 atIndex:2];
            [e setBytes:k length:sizeof(k) atIndex:3];[e setBytes:p length:sizeof(p) atIndex:4];[e setBuffer:b.flag offset:0 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((w+B-1)/B,nh,1) threadsPerThreadgroup:MTLSizeMake(B,1,1)];[e endEncoding];
            e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:dev.b];[e setBuffer:b.tmp offset:0 atIndex:0];[e setBuffer:b.out offset:0 atIndex:1];
            [e setBytes:k length:sizeof(k) atIndex:2];[e setBytes:p length:sizeof(p) atIndex:3];
            [e dispatchThreads:MTLSizeMake(w,n,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted||*static_cast<uint32_t*>(b.flag.contents))return false;
            const size_t len=size_t(n)*w;const float* z=static_cast<const float*>(b.out.contents);
            for(size_t i=0;i<len;i+=4){auto get=[&](int v){const float* p=z+v*len+i;if(i+4<=len)return vld1q_f32(p);
                    float a[4]{};std::copy_n(p,len-i,a);return vld1q_f32(a);};
                const auto s=get(0),den=vmaxnmq_f32(s,vdupq_n_f32(1.e-8f)),mean=get(6)/den;
                const auto mx=get(1)/den,my=get(2)/den,cx=vfmsq_f32(get(7)/den,mean,mx),cy=vfmsq_f32(get(8)/den,mean,my);
                const auto vx=vfmsq_f32(get(3)/den,mx,mx)+reg,vy=vfmsq_f32(get(4)/den,my,my)+reg,xy=vfmsq_f32(get(5)/den,mx,my);
                const auto det=vmaxnmq_f32(vdupq_n_f32(1.e-10f),vfmaq_f32(-(xy*xy),vx,vy));
                const auto b0=vfmaq_f32(-(xy*cy),vy,cx),b1=vfmaq_f32(-(xy*cx),vx,cy);
                const auto v=vbslq_f32(vcleq_f32(s,vdupq_n_f32(.025f)),mean,mean-vfmaq_f32(my*b1,mx,b0)/det);
                for(size_t j=0;j<std::min<size_t>(4,len-i);j++)out[(size_t(y)*w+i+j)*3+ch]=v[j];
            }
        }
        return true;
    }
}
