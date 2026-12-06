#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
namespace {
using Buf=id<MTLBuffer>;using Pipe=id<MTLComputePipelineState>;
static NSString* const msl=@R"METAL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct D{int h,w,hs,ws,r,y0,nh,yo,no;};
inline int ref(int x,int n){if(uint(x)<uint(n))return x;int t=x%(n*2);if(t<0)t+=2*n;return t<n?t:2*n-1-t;}
inline bool outside(float v,uint lo){uint u=as_type<uint>(v)&0x7fffffffu;return u&&(u<lo||u>0x5a800000u);}
kernel void cross6(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],device float* dst [[buffer(2)]],
                   constant D& t [[buffer(3)]],device atomic_uint& bad [[buffer(4)]],uint2 pos [[thread_position_in_grid]]){
    int x=int(pos.x),j=int(pos.y),y=t.y0+j,w=t.w;if(x>=w||j>=t.nh)return;
    int ix=y*w+x,e=y*w+min(w-1,x+1),l=y*w+max(0,x-1),u=max(0,y-1)*w+x,d=min(t.h-1,y+1)*w+x;
    float sy=y>0&&y+1<t.h?.5f:1.f,sx=x>0&&x+1<w?.5f:1.f;
    float3 ax,ay,bx,by;bool fail=false;
    for(int c=0;c<3;c++){fail|=outside(a[ix*3+c],0x2b800000u)||outside(b[ix*3+c],0x2b800000u);
        ax[c]=sx*(a[e*3+c]-a[l*3+c]);ay[c]=sy*(a[d*3+c]-a[u*3+c]);
        bx[c]=sx*(b[e*3+c]-b[l*3+c]);by[c]=sy*(b[d*3+c]-b[u*3+c]);
        fail|=outside(ax[c],0x2c000000u)||outside(ay[c],0x2c000000u)||outside(bx[c],0x2c000000u)||outside(by[c],0x2c000000u);}
    int k=0;for(int c=0;c<3;c++)for(int z=c;z<3;z++,k++){
        float v=.5f*fma(bx[c],ax[z],fma(by[c],ay[z],fma(ay[c],by[z],ax[c]*bx[z])));
        fail|=outside(v,0x23800000u);dst[(j*w+x)*6+k]=v;
    }
    if(fail)atomic_store_explicit(&bad,1u,memory_order_relaxed);
}
kernel void thin6h(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],constant float* k [[buffer(2)]],
                   constant D& t [[buffer(3)]],device atomic_uint& bad [[buffer(4)]],uint2 pos [[thread_position_in_grid]]){
    int i=pos.x,y=pos.y;if(i>=t.ws*6||y>=t.nh)return;int x=i/6*3,c=i%6,r=t.r;device const float* row=src+y*t.w*6;
    float v=0.f;if(x>=r&&x+r<t.w){int a=6*x+c;v=k[r]*row[a];
        for(int j=1;j<=r;++j)v=fma(k[r+j],row[a-6*j]+row[a+6*j],v);
    }else for(int j=-r;j<=r;++j)v=fma(k[r+j],row[6*ref(x+j,t.w)+c],v);
    if(outside(v,0x23800000u))atomic_store_explicit(&bad,1u,memory_order_relaxed);
    dst[y*t.ws*6+i]=v;
}
kernel void thin6v(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],constant float* k [[buffer(2)]],
                   constant D& t [[buffer(3)]],uint2 p [[thread_position_in_grid]]){
    int i=p.x,j=p.y,st=t.ws*6;if(i>=st||j>=t.no)return;int y=(t.yo+j)*3,r=t.r;float v=k[r]*src[(y-t.y0)*st+i];
    for(int d=1;d<=r;++d)v=fma(k[r+d],src[(ref(y-d,t.h)-t.y0)*st+i]+src[(ref(y+d,t.h)-t.y0)*st+i],v);
    dst[(j+t.yo)*st+i]=v;
}
)METAL";
struct Device{id<MTLDevice> gpu=nil;Pipe c=nil,h=nil,v=nil;
    Device(){if(@available(macOS 15.0,*)){gpu=MTLCreateSystemDefaultDevice();if(!gpu)return;
        auto o=[MTLCompileOptions new];o.mathMode=MTLMathModeSafe;o.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError* err=nil;auto lib=[gpu newLibraryWithSource:msl options:o error:&err];if(!lib){std::fprintf(stderr,"[PkChart] %s\n",err.localizedDescription.UTF8String);return;}
        auto pipe=[&](NSString* n){return [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&err];};
        c=pipe(@"cross6");h=pipe(@"thin6h");v=pipe(@"thin6v");}}
};
struct View{Buf b=nil;size_t o=0;};
struct Pool{Buf co=nil,thin=nil,bad=nil;id<MTLCommandQueue> q=nil;};
}
extern "C" bool pk_cross_chart(const float* a,const float* b,float* out,int h,int w,int r,const float* k){
    if(r<1||r>96||w<=2*r||h<=2*r||size_t(h)*w<8192||size_t(h)*w>size_t(INT32_MAX)/3||
       std::getenv("MF_NO_GPU")||std::getenv("MF_NO_TENSOR"))return false;
    for(int i=0;i<2*r+1;++i)if(!(k[i]>=0x1p-21f&&k[i]<=1.f))return false;
    @autoreleasepool{
        static Device d;if(!d.c||!d.v||!d.h)return false;
        static thread_local Pool pool;auto& s=pool;if(!s.q)s.q=[d.gpu newCommandQueue];if(!s.q)return false;
        auto borrow=[&](const void* v,size_t n){size_t z=reinterpret_cast<size_t>(v),pg=getpagesize(),off=z%pg;
            return View{[d.gpu newBufferWithBytesNoCopy:reinterpret_cast<void*>(z-off) length:(n+off+pg-1)/pg*pg options:MTLResourceStorageModeShared deallocator:nil],off};};
        auto alloc=[&](Buf __strong& p,size_t n){if(!p||p.length<n)p=[d.gpu newBufferWithLength:n options:MTLResourceStorageModePrivate];return bool(p);};
        int hs=(h+2)/3,ws=(w+2)/3,chunk=std::min(hs,std::max(12,int((96u<<20)/(size_t(24)*w*3))));
        int nr=std::min(h,3*chunk+2*r);if(size_t(nr)*w>size_t(INT32_MAX)/6)return false;
        View aa=borrow(a,size_t(h)*w*12),bb=borrow(b,size_t(h)*w*12),oo=borrow(out,size_t(hs)*ws*24);
        if(!s.bad)s.bad=[d.gpu newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if(!aa.b||!bb.b||!oo.b||!s.bad||!alloc(s.co,size_t(nr)*w*24)||!alloc(s.thin,size_t(nr)*ws*24))return false;
        *static_cast<uint32_t*>(s.bad.contents)=0;auto cb=[s.q commandBuffer];if(!cb)return false;
        for(int yo=0;yo<hs;yo+=chunk){int no=std::min(chunk,hs-yo),y0=std::max(0,3*yo-r),nh=std::min(h,3*(yo+no-1)+r+1)-y0;
            int p[]={h,w,hs,ws,r,y0,nh,yo,no};auto submit=[](id<MTLComputeCommandEncoder> e,int x,int y){
                [e dispatchThreads:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];};
            auto e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:d.c];[e setBuffer:aa.b offset:aa.o atIndex:0];
            [e setBuffer:bb.b offset:bb.o atIndex:1];[e setBuffer:s.co offset:0 atIndex:2];[e setBytes:p length:sizeof(p) atIndex:3];
            [e setBuffer:s.bad offset:0 atIndex:4];submit(e,w,nh);
            e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:d.h];[e setBuffer:s.co offset:0 atIndex:0];
            [e setBuffer:s.thin offset:0 atIndex:1];[e setBytes:k length:(2*r+1)*4 atIndex:2];[e setBytes:p length:sizeof(p) atIndex:3];[e setBuffer:s.bad offset:0 atIndex:4];submit(e,ws*6,nh);
            e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:d.v];[e setBuffer:s.thin offset:0 atIndex:0];
            [e setBuffer:oo.b offset:oo.o atIndex:1];[e setBytes:k length:(2*r+1)*4 atIndex:2];[e setBytes:p length:sizeof(p) atIndex:3];submit(e,ws*6,no);
        }
        [cb commit];[cb waitUntilCompleted];bool ok=cb.status==MTLCommandBufferStatusCompleted&&!*static_cast<uint32_t*>(s.bad.contents);
        if(std::getenv("PK_TRACE"))std::fprintf(stderr,"[PkChart] r=%d used=%d gpu=%.7f\n",r,ok,cb.GPUEndTime-cb.GPUStartTime);
        return ok;
    }
}
