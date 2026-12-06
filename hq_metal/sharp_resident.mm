#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace {
static NSString *const source=@
#include "frozen-kernels.inc"
#include "resident.metal.inc"
;
using Buf=id<MTLBuffer>;using Pipe=id<MTLComputePipelineState>;
struct Device {
    id<MTLDevice> d=nil;Pipe scan=nil,gh=nil,gv=nil,uh=nil,rv=nil,rh=nil,vh=nil;
    Device(){
        if(@available(macOS 15.0,*)){
            d=MTLCreateSystemDefaultDevice();if(!d)return;
            MTLCompileOptions* o=[MTLCompileOptions new];o.mathMode=MTLMathModeSafe;o.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
            NSError* err=nil;auto lib=[d newLibraryWithSource:source options:o error:&err];
            if(!lib){std::fprintf(stderr,"[RsSharp] %s\n",err.localizedDescription.UTF8String);return;}
            auto get=[&](NSString* n){return [d newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&err];};
            scan=get(@"rs_scan");gh=get(@"dense_h");gv=get(@"dense_v");uh=get(@"rs_uph");rv=get(@"rs_residual");rh=get(@"hp");vh=get(@"vp");
        }
    }
    bool ok() const{return scan&&gh&&gv&&uh&&rv&&rh&&vh;}
};
static Device& dev(){static Device d;return d;}
struct View {Buf buf=nil;size_t o=0;};
struct Context {
    id<MTLCommandQueue> queue=nil;
    View mass[3],signal[3];
    Buf mid=nil,output=nil,res=nil,up=nil,flag=nil;
    uint32_t p[4]{};float cf[96]{},lw[32]{};
    size_t native=0,nq=0;int taps=0;
    View borrow(const void* ptr,size_t len){
        size_t page=getpagesize(),x=reinterpret_cast<size_t>(ptr),off=x%page,bytes=(len+off+page-1)/page*page;
        return {[dev().d newBufferWithBytesNoCopy:reinterpret_cast<void*>(x-off) length:bytes options:MTLResourceStorageModeShared deallocator:nil],off};
    }
    bool alloc(Buf __strong& b,size_t n,bool shared){
        if(!b||b.length<n)b=[dev().d newBufferWithLength:n options:shared?MTLResourceStorageModeShared:MTLResourceStorageModePrivate];
        return bool(b);
    }
    bool finish(id<MTLCommandBuffer> cb,const char* op){
        [cb commit];[cb waitUntilCompleted];
        const bool ok=cb.status==MTLCommandBufferStatusCompleted&&!*static_cast<uint32_t*>(flag.contents);
        if(std::getenv("RS_SHARP_TRACE"))std::fprintf(stderr,"[RsSharp] %s status=%u range=%u gpu=%.6f\n",op,unsigned(cb.status),*static_cast<uint32_t*>(flag.contents),cb.GPUEndTime-cb.GPUStartTime);
        return ok;
    }
    void release(){for(int f=0;f<3;++f){mass[f]={};signal[f]={};}}
};
static thread_local Context work;
using Enc=id<MTLComputeCommandEncoder>;
inline void set(Enc e,View v,int i){[e setBuffer:v.buf offset:v.o atIndex:i];}
inline void run(Enc e,unsigned x,unsigned y){[e dispatchThreads:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];}
}
extern "C" void* rs_m5_open(int hq,int wq,int step,int r,const float*const m[3],const float*const z[3],const float* kg,
                           const float* kt,const float* ku,const float* lw,const float** out){
    if(step!=4||r<1||r>15||hq<8||wq<8||hq%4||wq%4)return nullptr;
    @autoreleasepool{
        auto& d=dev();if(!d.ok())return nullptr;
        auto& w=work;w.release();w.taps=2*r+1;w.p[0]=hq;w.p[1]=wq;w.p[2]=4;w.p[3]=r;
        for(int j=0;j<w.taps;++j){w.cf[j]=kg[j];w.cf[w.taps+j]=kt[j];w.cf[w.taps*2+j]=ku[j];}
        for(int j=0;j<3*w.taps;++j)if(!std::isfinite(w.cf[j])||(w.cf[j]&&std::abs(w.cf[j])<0x1p-12f)||std::abs(w.cf[j])>8.f)return nullptr;
        std::memcpy(w.lw,lw,sizeof(w.lw));for(float t:w.lw)if(!std::isfinite(t)||(t&&std::abs(t)<0x1p-12f)||std::abs(t)>2.f)return nullptr;
        w.nq=size_t(wq)*hq*3;w.native=w.nq/16;
        if(!w.queue)w.queue=[d.d newCommandQueue];
        for(int f=0;f<3;++f){w.mass[f]=w.borrow(m[f],4*w.nq);w.signal[f]=w.borrow(z[f],4*w.nq);
            if(!w.mass[f].buf||!w.signal[f].buf){w.release();return nullptr;}}
        if(!w.queue||!w.alloc(w.mid,20*w.nq/4,false)||!w.alloc(w.output,36*w.native*3,true)||!w.alloc(w.res,4*w.nq,false)||
           !w.alloc(w.up,4*w.nq/4,false)||!w.alloc(w.flag,4,true)){w.release();return nullptr;}
        auto cb=[w.queue commandBuffer];if(!cb){w.release();return nullptr;}
        *static_cast<uint32_t*>(w.flag.contents)=0;
        for(int f=0;f<3;++f){
            Enc e=[cb computeCommandEncoder];if(!e){w.release();return nullptr;}[e setComputePipelineState:d.scan];set(e,w.mass[f],0);set(e,w.signal[f],1);
            [e setBytes:w.p length:16 atIndex:2];[e setBuffer:w.flag offset:0 atIndex:3];
            [e dispatchThreads:MTLSizeMake(w.nq,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
            e=[cb computeCommandEncoder];if(!e){w.release();return nullptr;}[e setComputePipelineState:d.gh];set(e,w.mass[f],0);set(e,w.signal[f],1);
            [e setBuffer:w.mid offset:0 atIndex:2];[e setBytes:w.cf length:12*w.taps atIndex:3];[e setBytes:w.p length:16 atIndex:4];
            [e setBuffer:w.flag offset:0 atIndex:5];run(e,3*(wq/4),hq);
            e=[cb computeCommandEncoder];if(!e){w.release();return nullptr;}[e setComputePipelineState:d.gv];[e setBuffer:w.mid offset:0 atIndex:0];
            [e setBuffer:w.output offset:36*w.native*f atIndex:1];[e setBytes:w.cf length:12*w.taps atIndex:3];[e setBytes:w.p length:16 atIndex:4];run(e,3*(wq/4),hq/4);
        }
        if(!w.finish(cb,"geometry")){w.release();return nullptr;}*out=static_cast<const float*>(w.output.contents);return &w;
    }
}
extern "C" bool rs_m5_dirs(void* hand,const float* a,const float* b,const float* sharp,const float** out){
    @autoreleasepool{
        auto& w=*static_cast<Context*>(hand);auto& d=dev();const float* rr[]={a,b,sharp};
        const unsigned hq=w.p[0],wq=w.p[1],stride=wq*3,sw=wq/4*3;
        auto cb=[w.queue commandBuffer];if(!cb)return false;*static_cast<uint32_t*>(w.flag.contents)=0;
        for(int f=0;f<3;++f){
            View in=w.borrow(rr[f],4*w.native);if(!in.buf)return false;
            Enc e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:d.uh];set(e,in,0);[e setBuffer:w.up offset:0 atIndex:1];
            [e setBytes:w.lw length:sizeof(w.lw) atIndex:2];[e setBytes:w.p length:16 atIndex:3];[e setBuffer:w.flag offset:0 atIndex:4];run(e,stride,hq/4);
            e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:d.rv];set(e,w.mass[f],0);set(e,w.signal[f],1);
            [e setBuffer:w.up offset:0 atIndex:2];[e setBuffer:w.res offset:0 atIndex:3];[e setBytes:w.lw length:sizeof(w.lw) atIndex:4];
            [e setBytes:w.p length:16 atIndex:5];[e setBuffer:w.flag offset:0 atIndex:6];run(e,stride,hq);
            e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:d.rh];[e setBuffer:w.res offset:0 atIndex:0];[e setBuffer:w.mid offset:0 atIndex:1];
            [e setBytes:w.cf length:8*w.taps atIndex:2];[e setBytes:w.p length:16 atIndex:3];[e setBuffer:w.flag offset:0 atIndex:4];run(e,sw,hq);
            e=[cb computeCommandEncoder];if(!e)return false;[e setComputePipelineState:d.vh];[e setBuffer:w.mid offset:0 atIndex:0];
            [e setBuffer:w.output offset:12*w.native*f atIndex:1];[e setBytes:w.cf length:8*w.taps atIndex:2];[e setBytes:w.p length:16 atIndex:3];run(e,sw,hq/4);
        }
        if(!w.finish(cb,"directions"))return false;*out=static_cast<const float*>(w.output.contents);return true;
    }
}
extern "C" void rs_m5_close(void* hand){static_cast<Context*>(hand)->release();}
