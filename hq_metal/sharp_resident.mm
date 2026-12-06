#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unistd.h>

namespace {
static NSString *const source=@
#include "frozen-kernels.inc"
#include "resident.metal.inc"
;
using Buf=id<MTLBuffer>;using Pipe=id<MTLComputePipelineState>;
struct Device {
    id<MTLDevice> d=nil;Pipe scan=nil,gh=nil,gv=nil,uh=nil,rv=nil,rh=nil,vh=nil;
    Pipe dh_f=nil,dv_g=nil,uh_f=nil,rv_f=nil,hp_f=nil,vp_s=nil;
    Pipe mom_p=nil,bh=nil,bv=nil,bh2=nil,bv2=nil,bh3=nil,bv3=nil,nd_p=nil,upd_s=nil,upd_d=nil;
    Device(){
        if(@available(macOS 15.0,*)){
            d=MTLCreateSystemDefaultDevice();if(!d)return;
            MTLCompileOptions* o=[MTLCompileOptions new];o.mathMode=MTLMathModeSafe;o.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
            NSError* err=nil;auto lib=[d newLibraryWithSource:source options:o error:&err];
            if(!lib){std::fprintf(stderr,"[RsSharp] %s\n",err.localizedDescription.UTF8String);return;}
            auto get=[&](NSString* n){return [d newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&err];};
            scan=get(@"rs_scan");gh=get(@"dense_h");gv=get(@"dense_v");uh=get(@"rs_uph");rv=get(@"rs_residual");rh=get(@"hp");vh=get(@"vp");
            dh_f=get(@"dense_h_fast");dv_g=get(@"dense_v_geom");uh_f=get(@"rs_uph_fast");rv_f=get(@"rs_residual_fast");
            hp_f=get(@"hp_fast");vp_s=get(@"vp_solve");mom_p=get(@"rs_moments_prep");bh=get(@"rs_blur_h");bv=get(@"rs_blur_v");
            bh2=get(@"rs_blur2_h");bv2=get(@"rs_blur2_v");bh3=get(@"rs_blur3_h");bv3=get(@"rs_blur3_v");
            nd_p=get(@"rs_node_prep");upd_s=get(@"rs_update_sharp");upd_d=get(@"rs_update_dview");
        }
    }
    bool ok() const{return scan&&gh&&gv&&uh&&rv&&rh&&vh;}
    bool ok_fused() const{return dh_f&&dv_g&&uh_f&&rv_f&&hp_f&&vp_s&&mom_p&&bh2&&bv2&&bh3&&bv3&&nd_p&&upd_s&&upd_d;}
};
static Device& dev(){static Device d;return d;}
struct View {Buf buf=nil;size_t o=0;};
struct Context {
    id<MTLCommandQueue> queue=nil;
    View mass[3],signal[3];
    Buf mid=nil,output=nil,res=nil,up=nil,flag=nil,geom=nil,nat=nil;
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

namespace {
struct GpuSlotPool {
    static constexpr int kSlots = 2;
    Context slots[kSlots];
    bool busy[kSlots]{};
    std::mutex mu;
    std::condition_variable cv;
    int acquire() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]{ for (int i = 0; i < kSlots; ++i) if (!busy[i]) return true; return false; });
        for (int i = 0; i < kSlots; ++i) if (!busy[i]) { busy[i] = true; return i; }
        return 0;
    }
    void release(int idx) {
        { std::lock_guard<std::mutex> lk(mu); slots[idx].release(); busy[idx] = false; }
        cv.notify_one();
    }
};
static GpuSlotPool& gpu_pool() { static GpuSlotPool p; return p; }
}
extern "C" bool rs_m5_step2_fused(
    int hq,int wq,int r,
    const float*const m[3],const float*const z[3],
    const float* kg,const float* kt,const float* ku,const float* lw,
    float reg,float inv_indep_area,
    int r_rep,const float* k_rep,int r_ac,const float* k_ac,
    const float* shape_conf,float* sharp
){
    if(r<1||r>15||r_rep<1||r_rep>20||r_ac<1||r_ac>20||hq<8||wq<8||(hq&3)||(wq&3)||std::getenv("RS_SHARP_EXACT"))return false;
    @autoreleasepool{
        auto& d=dev();if(!d.ok_fused())return false;
        const int slot_id = gpu_pool().acquire();
        struct SlotGuard { int id; ~SlotGuard(){ gpu_pool().release(id); } } guard{slot_id};
        auto& w = gpu_pool().slots[slot_id];
        const unsigned ho=unsigned(hq/4),wo=unsigned(wq/4),sw=wo*3u,stride=unsigned(wq)*3u;
        w.taps=2*r+1;w.p[0]=unsigned(hq);w.p[1]=unsigned(wq);w.p[2]=4u;w.p[3]=unsigned(r);
        for(int j=0;j<w.taps;++j){w.cf[j]=kg[j];w.cf[w.taps+j]=kt[j];w.cf[w.taps*2+j]=ku[j];}
        std::memcpy(w.lw,lw,sizeof(w.lw));
        w.nq=size_t(wq)*size_t(hq)*3u;w.native=w.nq/16u;
        const size_t nat_bytes=w.native*4u,nat_stride=(nat_bytes+255u)&~size_t(255u);
        const size_t geom_stride=(w.native*32u+255u)&~size_t(255u);
        if(!w.queue)w.queue=[d.d newCommandQueue];
        for(int f=0;f<3;++f){
            w.mass[f]=w.borrow(m[f],4*w.nq);w.signal[f]=w.borrow(z[f],4*w.nq);
            if(!w.mass[f].buf||!w.signal[f].buf)return false;
        }
        View sconf=w.borrow(shape_conf,nat_bytes),shv=w.borrow(sharp,nat_bytes);
        if(!sconf.buf||!shv.buf||!w.queue||
           !w.alloc(w.mid,20*w.nq/4,false)||!w.alloc(w.res,4*w.nq,false)||!w.alloc(w.up,4*w.nq/4,false)||
           !w.alloc(w.geom,geom_stride*3u,false)||!w.alloc(w.nat,nat_stride*14u,false)){
            return false;
        }
        auto off=[&](int slot)->size_t{return size_t(slot)*nat_stride;};
        // Slots: 0=dview0 1=dview1 2=dir0 3=dir1 4=inc 5=b0 6=b1 7=b2 8=s0 9=s1 10=s2 11..13=btmp0..2
        auto cb=[w.queue commandBuffer];if(!cb)return false;
        struct S2Const{float reg,inv_indep_area;uint32_t n,write_dview;};
        const uint32_t no3_u=uint32_t(w.native);
        auto run1d=[&](Enc e,uint32_t n){[e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];};
        auto encode_blur2=[&](int s0,int s1,int d0,int d1,int rad,const float* ker)->bool{
            uint32_t bp[4]={ho,wo,uint32_t(rad),0u};
            const size_t kbytes=size_t(2*rad+1)*4u;
            Enc e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.bh2];[e setBuffer:w.nat offset:off(s0) atIndex:0];[e setBuffer:w.nat offset:off(s1) atIndex:1];
            [e setBuffer:w.nat offset:off(11) atIndex:2];[e setBuffer:w.nat offset:off(12) atIndex:3];
            [e setBytes:ker length:kbytes atIndex:4];[e setBytes:bp length:sizeof(bp) atIndex:5];run(e,sw,ho);
            e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.bv2];[e setBuffer:w.nat offset:off(11) atIndex:0];[e setBuffer:w.nat offset:off(12) atIndex:1];
            [e setBuffer:w.nat offset:off(d0) atIndex:2];[e setBuffer:w.nat offset:off(d1) atIndex:3];
            [e setBytes:ker length:kbytes atIndex:4];[e setBytes:bp length:sizeof(bp) atIndex:5];run(e,sw,ho);
            return true;
        };
        auto encode_blur3=[&](int s0,int s1,int s2,int d0,int d1,int d2,int rad,const float* ker)->bool{
            uint32_t bp[4]={ho,wo,uint32_t(rad),0u};
            const size_t kbytes=size_t(2*rad+1)*4u;
            Enc e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.bh3];[e setBuffer:w.nat offset:off(s0) atIndex:0];[e setBuffer:w.nat offset:off(s1) atIndex:1];[e setBuffer:w.nat offset:off(s2) atIndex:2];
            [e setBuffer:w.nat offset:off(11) atIndex:3];[e setBuffer:w.nat offset:off(12) atIndex:4];[e setBuffer:w.nat offset:off(13) atIndex:5];
            [e setBytes:ker length:kbytes atIndex:6];[e setBytes:bp length:sizeof(bp) atIndex:7];run(e,sw,ho);
            e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.bv3];[e setBuffer:w.nat offset:off(11) atIndex:0];[e setBuffer:w.nat offset:off(12) atIndex:1];[e setBuffer:w.nat offset:off(13) atIndex:2];
            [e setBuffer:w.nat offset:off(d0) atIndex:3];[e setBuffer:w.nat offset:off(d1) atIndex:4];[e setBuffer:w.nat offset:off(d2) atIndex:5];
            [e setBytes:ker length:kbytes atIndex:6];[e setBytes:bp length:sizeof(bp) atIndex:7];run(e,sw,ho);
            return true;
        };
        // 1. Geometry + initial dview0/dview1 for folds 0, 1, 2
        for(int f=0;f<3;++f){
            Enc e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.dh_f];set(e,w.mass[f],0);set(e,w.signal[f],1);
            [e setBuffer:w.mid offset:0 atIndex:2];[e setBytes:w.cf length:12*w.taps atIndex:3];
            [e setBytes:w.p length:16 atIndex:4];run(e,sw,unsigned(hq));
            S2Const sc{reg,inv_indep_area,no3_u,f<2?1u:0u};
            e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.dv_g];[e setBuffer:w.mid offset:0 atIndex:0];
            [e setBuffer:w.geom offset:size_t(f)*geom_stride atIndex:1];
            [e setBuffer:w.nat offset:off(f<2?f:0) atIndex:2];
            [e setBytes:w.cf length:12*w.taps atIndex:3];[e setBytes:w.p length:16 atIndex:4];
            [e setBytes:&sc length:sizeof(sc) atIndex:5];run(e,sw,ho);
        }
        // 2. Two iterations of AC residual backprojection, 100% GPU-resident
        for(int iter=0;iter<2;++iter){
            for(int f=0;f<3;++f){
                Enc e=[cb computeCommandEncoder];if(!e)return false;
                [e setComputePipelineState:d.uh_f];
                if(f<2)[e setBuffer:w.nat offset:off(f) atIndex:0];
                else set(e,shv,0);
                [e setBuffer:w.up offset:0 atIndex:1];[e setBytes:w.lw length:sizeof(w.lw) atIndex:2];
                [e setBytes:w.p length:16 atIndex:3];run(e,stride,ho);
                e=[cb computeCommandEncoder];if(!e)return false;
                [e setComputePipelineState:d.rv_f];set(e,w.mass[f],0);set(e,w.signal[f],1);
                [e setBuffer:w.up offset:0 atIndex:2];[e setBuffer:w.res offset:0 atIndex:3];
                [e setBytes:w.lw length:sizeof(w.lw) atIndex:4];[e setBytes:w.p length:16 atIndex:5];run(e,stride,unsigned(hq));
                e=[cb computeCommandEncoder];if(!e)return false;
                [e setComputePipelineState:d.hp_f];[e setBuffer:w.res offset:0 atIndex:0];
                [e setBuffer:w.mid offset:0 atIndex:1];[e setBytes:w.cf length:8*w.taps atIndex:2];
                [e setBytes:w.p length:16 atIndex:3];run(e,sw,unsigned(hq));
                e=[cb computeCommandEncoder];if(!e)return false;
                [e setComputePipelineState:d.vp_s];[e setBuffer:w.mid offset:0 atIndex:0];
                [e setBuffer:w.geom offset:size_t(f)*geom_stride atIndex:1];
                [e setBuffer:w.nat offset:off(2+f) atIndex:2];
                [e setBytes:w.cf length:8*w.taps atIndex:3];[e setBytes:w.p length:16 atIndex:4];run(e,sw,ho);
            }
            Enc e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.mom_p];[e setBuffer:w.nat offset:off(2) atIndex:0];
            [e setBuffer:w.nat offset:off(3) atIndex:1];[e setBuffer:w.nat offset:off(5) atIndex:2];
            [e setBuffer:w.nat offset:off(6) atIndex:3];[e setBuffer:w.nat offset:off(7) atIndex:4];
            [e setBytes:&no3_u length:4 atIndex:5];run1d(e,no3_u);
            if(!encode_blur3(5,6,7,8,9,10,r_rep,k_rep))return false;
            S2Const sc{reg,inv_indep_area,no3_u,0u};
            e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.nd_p];[e setBuffer:w.nat offset:off(8) atIndex:0];
            [e setBuffer:w.nat offset:off(9) atIndex:1];[e setBuffer:w.nat offset:off(10) atIndex:2];
            set(e,sconf,3);[e setBuffer:w.nat offset:off(4) atIndex:4];
            [e setBuffer:w.nat offset:off(5) atIndex:5];[e setBuffer:w.nat offset:off(6) atIndex:6];
            [e setBytes:&sc length:sizeof(sc) atIndex:7];run1d(e,no3_u);
            if(!encode_blur2(5,6,8,9,r_ac,k_ac))return false;
            e=[cb computeCommandEncoder];if(!e)return false;
            [e setComputePipelineState:d.upd_s];set(e,shv,0);[e setBuffer:w.nat offset:off(5) atIndex:1];
            [e setBuffer:w.nat offset:off(4) atIndex:2];[e setBuffer:w.nat offset:off(8) atIndex:3];
            [e setBuffer:w.nat offset:off(9) atIndex:4];[e setBytes:&no3_u length:4 atIndex:5];run1d(e,no3_u);
            if(iter==0){
                if(!encode_blur2(2,3,8,9,r_ac,k_ac))return false;
                e=[cb computeCommandEncoder];if(!e)return false;
                [e setComputePipelineState:d.upd_d];[e setBuffer:w.nat offset:off(0) atIndex:0];
                [e setBuffer:w.nat offset:off(1) atIndex:1];[e setBuffer:w.nat offset:off(2) atIndex:2];
                [e setBuffer:w.nat offset:off(3) atIndex:3];[e setBuffer:w.nat offset:off(8) atIndex:4];
                [e setBuffer:w.nat offset:off(9) atIndex:5];[e setBytes:&no3_u length:4 atIndex:6];run1d(e,no3_u);
            }
        }
        [cb commit];[cb waitUntilCompleted];
        const bool ok=(cb.status==MTLCommandBufferStatusCompleted);
        if(std::getenv("RS_SHARP_TRACE"))std::fprintf(stderr,"[RsSharp] fused slot=%d status=%u gpu=%.6f\n",slot_id,unsigned(cb.status),cb.GPUEndTime-cb.GPUStartTime);
        return ok;
    }
}
