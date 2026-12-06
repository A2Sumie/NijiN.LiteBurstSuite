#include <arm_neon.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <unistd.h>
extern "C" bool niji_mf_gauss(const float*,float*,int,int,int,int,const float*);
namespace {
constexpr const char* src=
#ifdef PHASE_ORDERED_SCORE
"#define PHASE_ORDERED_SCORE 1\n"
#endif
#include "native.metal.inc"
#include "repair.metal.inc"
#include "rank.metal.inc"
#include "phase_score.inc"
#ifdef PHASE_LEAN
#include "compact_score.metal.inc"
#endif
;
struct Params {int w,h,s,px,py,cw,ch,first,rows,yo,no,r0,r1,r2;};
struct Rank {uint32_t w,h,mx,my,plane,shift,mask,p0,p1,dual;};
struct Score{uint32_t n,ki;float mt,sd;};
struct State{
    id<MTLDevice> dev=nil;id<MTLCommandQueue> queue=nil;id<MTLComputePipelineState> horiz=nil,vert=nil,hist=nil,reduce=nil,half=nil,score=nil;
#ifdef PHASE_LEAN
    id<MTLComputePipelineState> inplace=nil,gh=nil,vs=nil,mixh=nil,mixv=nil,sample40=nil,bracket40=nil;
#endif
    std::mutex mu; bool tried=false;
    bool ready(){return queue&&horiz&&vert&&hist&&reduce&&half&&score
#ifdef PHASE_LEAN
                       &&inplace&&gh&&vs&&mixh&&mixv&&mixh.threadExecutionWidth==32
#endif
        ;}
    bool init(){
        if(tried)return ready();
        tried=true;dev=MTLCreateSystemDefaultDevice();if(!dev)return false;queue=[dev newCommandQueue];
        MTLCompileOptions* opt=[[MTLCompileOptions alloc]init];opt.fastMathEnabled=NO;opt.languageVersion=MTLLanguageVersion3_1;
        NSError* err=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opt error:&err];
        if(!lib){std::fprintf(stderr,"[PhaseHQ] compiler: %s\n",err.localizedDescription.UTF8String);return false;}
        auto pipe=[&](NSString* name){return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];};
        horiz=pipe(@"phase_h");vert=pipe(@"phase_v");hist=pipe(@"mf_hist");reduce=pipe(@"mf_reduce");half=pipe(@"mf_half");score=pipe(@"mf_score");
#ifdef PHASE_LEAN
        inplace=pipe(@"phase_half");gh=pipe(@"phase_gh");vs=pipe(@"phase_scores");mixh=pipe(@"mix_h");mixv=pipe(@"mix_v");sample40=pipe(@"sample40");bracket40=pipe(@"bracket40");
#endif
        return ready();
    }
};State st;
struct View{id<MTLBuffer> a=nil;size_t off=0;};
View allocate(size_t n,bool shared){if(n>st.dev.maxBufferLength)return {};return{[st.dev newBufferWithLength:n options:shared?MTLResourceStorageModeShared:MTLResourceStorageModePrivate],0};}
View borrow(const void* p,size_t n){size_t page=getpagesize(),start=uintptr_t(p),offset=start%page,sz=(offset+n+page-1)/page*page;
    if(sz>st.dev.maxBufferLength)return {};return{[st.dev newBufferWithBytesNoCopy:(void*)(start-offset) length:sz options:MTLResourceStorageModeShared deallocator:nil],offset};}
void bind(id<MTLComputeCommandEncoder> e,View v,int at,size_t o=0){[e setBuffer:v.a offset:v.off+o atIndex:at];}
bool done(id<MTLCommandBuffer> cb,const char* op){[cb commit];[cb waitUntilCompleted];if(cb.status==MTLCommandBufferStatusCompleted)return true;
    std::fprintf(stderr,"[PhaseHQ] fallback command=%s %s\n",op,cb.error.localizedDescription.UTF8String);return false;}
bool rank_stage(View A,View B,int h,int w,bool root,View work,View out,float& median){
    Rank r{unsigned(w),unsigned(h),w>56?24u:0u,h>56?24u:0u,unsigned(root),0,0,0,0,0};
    uint32_t n=(r.w-2*r.mx)*(r.h-2*r.my),ng=(n+4095)/4096,rank[2]{(n-1)/2,n/2},pf[2]{};
    for(int pass=0;pass<4;++pass)@autoreleasepool{
        r.p0=pf[0];r.p1=pf[1];r.dual=pf[0]!=pf[1];r.shift=24-8*pass;
        auto cb=[st.queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:st.hist];
        bind(e,A,0);bind(e,B,1);bind(e,work,2);[e setBytes:&r length:sizeof(r) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(ng,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        e=[cb computeCommandEncoder];[e setComputePipelineState:st.reduce];bind(e,work,0);bind(e,out,1);[e setBytes:&ng length:sizeof(ng) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(r.dual?512:256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        if(!done(cb,"rank"))return false;auto counts=(uint32_t*)out.a.contents;
        for(int j=0;j<2;++j){uint32_t* b=counts+(r.dual?256*j:0);unsigned k=0;for(;k<256;++k){if(rank[j]<b[k])break;rank[j]-=b[k];}
            if(k==256)return false;pf[j]|=uint32_t(k)<<r.shift;}
        r.mask|=uint32_t(255)<<r.shift;
    }
    float lo=std::bit_cast<float>(pf[0]),hi=std::bit_cast<float>(pf[1]);
    if(root){lo=std::sqrt(lo);hi=std::sqrt(hi);}median=n&1?hi:.5f*(lo+hi);return std::isfinite(median);
}
bool run_filter(View source,View tmp,View resp,View mass,int h,int w,int phase,const int* rs,const float* const* weights,int chunk,id<MTLCommandBuffer> cb){
    if(!source.a||!tmp.a||!resp.a||!mass.a)return false;
    int step=phase>>8,px=(phase&255)%step,py=(phase&255)/step,cw=(4*w-1-px)/step+1,ch=(4*h-1-py)/step+1,W=2*w,H=2*h;
    std::array<float,603> kw{};for(int i=0;i<3;++i)std::memcpy(kw.data()+201*i,weights[i],(2*rs[i]+1)*4);
    for(int yo=0;yo<H;yo+=chunk){
        int no=std::min(chunk,H-yo),lo=std::max(0,2*yo-rs[2]),hi=std::min(4*h-1,2*(yo+no-1)+rs[2]);
        int i0=lo<=py?0:(lo-py+step-1)/step,i1=hi<py?0:std::min(ch,(hi-py)/step+1);int rows=i1-i0;
        if(rows<=0)return false;Params p{w,h,step,px,py,cw,ch,i0,rows,yo,no,rs[0],rs[1],rs[2]};
        auto e=[cb computeCommandEncoder];[e setComputePipelineState:st.horiz];bind(e,source,0,size_t(i0)*cw*8);bind(e,tmp,1);
        [e setBytes:kw.data() length:sizeof(kw) atIndex:2];[e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreads:MTLSizeMake(W,rows,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
        e=[cb computeCommandEncoder];[e setComputePipelineState:st.vert];bind(e,tmp,0);bind(e,resp,1,size_t(yo)*W*4);bind(e,mass,2,size_t(yo)*W*4);
        [e setBytes:kw.data() length:sizeof(kw) atIndex:3];[e setBytes:&p length:sizeof(p) atIndex:4];
        [e dispatchThreads:MTLSizeMake(W,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
    }return true;
}
#ifdef PHASE_LEAN
#include "lean_host.inc"
#include "rank_host.inc"
#include "repair_host.inc"
#endif
}

extern "C" bool niji_mf_mixed_search(const float* a,const float* b,int h,int w,const int phase[2],const float*const k[9],
                                const int r[9],const float* vk,int vr,float* pw,float* nu,float* sg,uint8_t* kd,const void* ex0,size_t num0,const void* ex1,size_t num1){
    if(h<24||w<24||r[8]>100||vr>100||std::getenv("MF_NO_GPU")||std::getenv("MF_NO_PHASE")||std::getenv("MF_NO_LOOP")){
        std::fprintf(stderr,"[PhaseHQ] dense recovery: explicit CPU/device policy or dimensions\n");return false;}
    @autoreleasepool{
        std::lock_guard<std::mutex> l(st.mu);if(!st.init()){std::fprintf(stderr,"[PhaseHQ] dense recovery: device initialization\n");return false;}
        const int W=2*w,H=2*h;const size_t n=size_t(W)*H,nb=n*4;
        View input[2],power=borrow(pw,nb),nulls=borrow(nu,nb),sign=borrow(sg,nb),kind=borrow(kd,n);
        size_t inputBytes=0;int minStep=8;
        for(int f=0;f<2;++f){int step=phase[f]>>8;if(step!=4&&step!=8)return false;minStep=std::min(minStep,step);
            int px=(phase[f]&255)%step,py=(phase[f]&255)/step;
            size_t sz=size_t((4*w-1-px)/step+1)*((4*h-1-py)/step+1)*8;inputBytes+=sz;input[f]=borrow(f?b:a,sz);}
        int maxrows=std::max(64,int((96u<<20)/(size_t(W)*24)));
        int chunk=std::clamp((maxrows*minStep-2*r[8]-minStep)/2,32,H);
        size_t cap=size_t((2*chunk+2*r[8]+minStep-1)/minStep+2)*W*24;
        MixPart mix[2];
        if(!mix[0].init(ex0,num0,h,w,phase[0],r)||!mix[1].init(ex1,num1,h,w,phase[1],r))return false;
        if(num0||num1)cap=std::max(cap,size_t(64+2*r[8])*32*24);
        const size_t histogramBytes=((n+4095)/4096)*512*4;
#ifdef PHASE_LEAN
        if(W<=2*vr||!vr||std::getenv("MF_NO_GAUSS"))return false;
        cap=std::max(cap,size_t(2*vr+1)*W*4);
        size_t edgeBytes=size_t(H)*2*vr*4;
        View tmp=allocate(cap,false),resp[2]{allocate(nb,false),allocate(nb,false)},mass[2]{allocate(nb,false),allocate(nb,true)};
        View hh=allocate(histogramBytes,false),ho=allocate(2048,true),edge=allocate(edgeBytes,true);
        const size_t privBytes=cap+3*nb+histogramBytes,shBytes=nb+2048+edgeBytes,devBytes=st.dev.currentAllocatedSize;
        if(!input[0].a||!input[1].a||!tmp.a||!resp[0].a||!resp[1].a||!mass[0].a||!mass[1].a||!hh.a||!ho.a||!edge.a||
#else
        View tmp=allocate(cap,false),resp[2]{allocate(nb,false),allocate(nb,false)},mass[2]{allocate(nb,false),allocate(nb,false)};
        View inv=allocate(nb,false),hw=allocate(nb,true),vs=allocate(nb,true),hh=allocate(histogramBytes,false),ho=allocate(2048,true);
        const size_t privBytes=cap+5*nb+histogramBytes, shBytes=2*nb+2048,devBytes=st.dev.currentAllocatedSize;
        if(!input[0].a||!input[1].a||!tmp.a||!resp[0].a||!resp[1].a||!mass[0].a||!mass[1].a||!inv.a||!hw.a||!vs.a||!hh.a||!ho.a||
#endif
           !power.a||!nulls.a||!sign.a||!kind.a){
            std::fprintf(stderr,"[PhaseHQ] dense recovery: allocation private=%zu shared=%zu allocated=%zu recommended=%llu max=%llu\n",
                         privBytes,shBytes,devBytes,(unsigned long long)st.dev.recommendedMaxWorkingSetSize,(unsigned long long)st.dev.maxBufferLength);return false;}
        double seconds=0.;Select40 chooser;
        auto rank40=[&](View a,View b,bool root,float& v){return
            (st.sample40 && st.bracket40 && st.bracket40.threadExecutionWidth==32 && chooser.run(a,b,H,W,root,v)) ||
            rank_stage(a,b,H,W,root,hh,ho,v);};
        for(int si=0;si<3;++si)@autoreleasepool{
            auto cb=[st.queue commandBuffer];for(int f=0;f<2;++f){
                if(!run_filter(input[f],tmp,resp[f],mass[f],h,w,phase[f],r+3*si,k+3*si,chunk,cb)||
                   !mix[f].run(input[f],tmp,cap,resp[f],mass[f],h,w,phase[f],si,k+3*si,cb))return false;}
            if(!done(cb,"phase FIR"))return false;seconds+=cb.GPUEndTime-cb.GPUStartTime;
            float m,s;if(!rank40(mass[0],mass[1],false,m))return false;
            Score p{uint32_t(n),uint32_t(si),std::max(m,1e-4f),0.f};
#ifdef PHASE_LEAN
            cb=[st.queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:st.inplace];
            bind(e,resp[0],0);bind(e,resp[1],1);bind(e,mass[0],2);bind(e,mass[1],3);[e setBytes:&p length:sizeof(p) atIndex:4];
            [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];if(!done(cb,"in-place half"))return false;
            if(!rank40(mass[1],mass[1],true,s))return false;p.sd=s/.67449f;
            if(!score_strips(resp,mass,tmp,cap,edge,H,W,vk,vr,power,nulls,sign,kind,p))return false;
#else
            cb=[st.queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:st.half];
            bind(e,resp[0],0);bind(e,resp[1],1);bind(e,mass[0],2);bind(e,mass[1],3);bind(e,inv,4);bind(e,hw,5);
            [e setBytes:&p length:sizeof(p) atIndex:6];[e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];if(!done(cb,"half"))return false;
            if(!rank_stage(hw,hw,H,W,true,hh,ho,s))return false;p.sd=s/.67449f;
            if(!niji_mf_gauss((float*)hw.a.contents,(float*)vs.a.contents,H,W,1,vr,vk)){std::fprintf(stderr,"[PhaseHQ] dense recovery: variance filter\n");return false;}
            cb=[st.queue commandBuffer];e=[cb computeCommandEncoder];[e setComputePipelineState:st.score];
            bind(e,resp[0],0);bind(e,resp[1],1);bind(e,mass[0],2);bind(e,mass[1],3);bind(e,inv,4);bind(e,vs,5);
            bind(e,power,6);bind(e,nulls,7);bind(e,sign,8);bind(e,kind,9);[e setBytes:&p length:sizeof(p) atIndex:10];
            [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];if(!done(cb,"score"))return false;
#endif
        }
        std::fprintf(stderr,"[MfMixed] exceptions=%zu,%zu repairTiles=%zu,%zu,%zu/%zu,%zu,%zu page_bytes=%zu resident=1\n",num0,num1,
            mix[0].count[0],mix[0].count[1],mix[0].count[2],mix[1].count[0],mix[1].count[1],mix[1].count[2],mix[0].bytes+mix[1].bytes);
        std::fprintf(stderr,"[PhaseHQ] resident=1 active=%dx%d taps=%d,%d rm=%zu private=%zu shared=%zu allocated=%zu recommended=%llu max=%llu FIR_gpu=%.6f\n",
                     w,h,phase[0]>>8,phase[1]>>8,inputBytes,privBytes,shBytes,devBytes,(unsigned long long)st.dev.recommendedMaxWorkingSetSize,
                     (unsigned long long)st.dev.maxBufferLength,seconds);
        return true;
    }
}

extern "C" bool niji_mf_phase_test_fir(const float* in,int h,int w,int phase,const float*const k[3],const int r[3],float* resp,float* mass){
    @autoreleasepool{std::lock_guard<std::mutex> lock(st.mu);if(!st.init())return false;
        int step=phase>>8,px=(phase&255)%step,py=(phase&255)/step;size_t n=size_t(w)*h*4;
        size_t sz=size_t((4*w-1-px)/step+1)*((4*h-1-py)/step+1)*8;const int no=std::min(17,2*h);
        auto t=allocate(size_t((2*no+2*r[2]+step-1)/step+2)*2*w*24,false);auto cb=[st.queue commandBuffer];
        return run_filter(borrow(in,sz),t,borrow(resp,n*4),borrow(mass,n*4),h,w,phase,r,k,no,cb)&&done(cb,"test FIR");
    }
}
extern "C" bool niji_mf_phase_search(const float* a,const float* b,int h,int w,const int phase[2],const float*const k[9],
                                const int r[9],const float* vk,int vr,float* pw,float* nu,float* sg,uint8_t* kd){
        return niji_mf_mixed_search(a,b,h,w,phase,k,r,vk,vr,pw,nu,sg,kd,nullptr,0,nullptr,0);
    }
