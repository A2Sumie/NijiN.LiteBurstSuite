#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>
#include <thread>
#include <unistd.h>

namespace {
constexpr const char* msrc=
#include "qrows.inc"
;
struct State {
    id<MTLDevice> dev=nil; id<MTLCommandQueue> queue=nil;
    id<MTLComputePipelineState> ph=nil,pv=nil,gh=nil,gv=nil,hist=nil,reduce=nil,half=nil,score=nil,polyh=nil,polyv=nil,lh=nil,lv=nil,scatter=nil,tangent=nil,th6=nil,tv6=nil,sample40=nil,bracket40=nil; std::mutex mu;bool tried=false;
    id<MTLBuffer> tmp=nil;size_t n_tmp=0;
    bool setup(){
        if(tried)return ph&&pv;tried=true;dev=MTLCreateSystemDefaultDevice();if(!dev)return false;
        queue=[dev newCommandQueue];MTLCompileOptions* opts=[[MTLCompileOptions alloc]init];opts.fastMathEnabled=NO;
        opts.languageVersion=MTLLanguageVersion3_1;
#ifdef MF_SPARSE
        opts.preprocessorMacros=@{@"MF_USE_SPARSE":@1};
#endif
        NSError* err=nil;auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:msrc] options:opts error:&err];
        if(!lib){std::fprintf(stderr,"[MfGpu] metal compile %s\n",err.localizedDescription.UTF8String);return false;}
        ph=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_h"] error:&err];
        pv=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_v"] error:&err];
        gh=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_gh"] error:&err];
        gv=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_gv"] error:&err];
        hist=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_hist"] error:&err];
        reduce=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_reduce"] error:&err];
        half=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_half"] error:&err];
        score=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_score"] error:&err];
        polyh=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_polyh"] error:&err];
        polyv=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mf_polyv"] error:&err];
        sample40=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sample40"] error:&err];
        bracket40=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bracket40"] error:&err];
        if(!ph||!pv){std::fprintf(stderr,"[MfGpu] pipeline %s\n",err.localizedDescription.UTF8String);return false;}
        std::fprintf(stderr,"[MfGpu] device=%s maxBuffer=%llu strict-math; reference-ordered Q4 wavefields\n",
            dev.name.UTF8String,(unsigned long long)dev.maxBufferLength);return true;
    }
};
State state;
struct View { id<MTLBuffer> buf=nil;size_t offset=0; };
#ifdef MF_POOL
struct Mapped {uintptr_t first,last;View view;};
struct Mappings {std::vector<Mapped> ranges;Mappings* parent;};
static thread_local Mappings* mapping=nullptr;
#endif
View wrap(void* addr,size_t len){
    size_t page=getpagesize(),p=reinterpret_cast<size_t>(addr),o=p%page,sz=(len+o+page-1)/page*page;
#ifdef MF_POOL
    if(mapping)for(const auto& r:mapping->ranges)if(p>=r.first && p+len<=r.last){return {r.view.buf,r.view.offset+p-r.first};}
#endif
    if(sz>state.dev.maxBufferLength)return {};
    return {[state.dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(p-o) length:sz
                    options:MTLResourceStorageModeShared deallocator:nil],o};
}

struct Sizes {int h,w,ws,hs,yin,nh,yout,no;int r0,r1,r2,reserved;};
}
#ifdef MF_POOL
extern "C" void* niji_mf_mapping_begin(){
    auto* m=new Mappings{{},mapping};mapping=m;return m;
}
extern "C" void niji_mf_mapping_add(void* handle,const void* p,size_t n){
    if(!p||!n||std::getenv("MF_NO_GPU"))return;
    @autoreleasepool{ auto* m=(Mappings*)handle;std::lock_guard<std::mutex> l(state.mu);if(!state.setup())return;
        auto v=wrap((void*)p,n);if(v.buf)m->ranges.push_back({uintptr_t(p),uintptr_t(p)+n,v});}
}
extern "C" void niji_mf_mapping_end(void* handle){auto* m=(Mappings*)handle;mapping=m->parent;delete m;}
#endif

extern "C" bool niji_mf_gauss(const float*,float*,int,int,int,int,const float*);
namespace {
struct Rank {uint32_t w,h,mx,my,plane,shift,mask,p0,p1,dual;};
struct Score {uint32_t n,ki;float mt,sd;};
struct GArr { id<MTLBuffer> buf=nil; size_t off=0; };
GArr borrow(void* x,size_t n) {auto b=wrap(x,n);return {b.buf,b.offset};}
GArr storage(size_t n,bool host=false){return {[state.dev newBufferWithLength:n options:host?MTLResourceStorageModeShared:MTLResourceStorageModePrivate],0};}
#ifdef MF_POOL
GArr slot(int i,size_t n,bool host) {
    static GArr saved[8];static size_t sizes[8]{};
    if(n>sizes[i]){auto a=storage(n,host);if(!a.buf)return {};saved[i]=a;sizes[i]=n;}return saved[i];
}
#endif
void bind(id<MTLComputeCommandEncoder> e,const GArr& a,int i,size_t off=0){[e setBuffer:a.buf offset:a.off+off atIndex:i];}
bool complete(id<MTLCommandBuffer> b) {
    [b commit];[b waitUntilCompleted];if(b.status==MTLCommandBufferStatusCompleted)return true;
    std::fprintf(stderr,"[MfGpu] failure %s\n",b.error.localizedDescription.UTF8String);return false;
}
bool select_rank(const GArr& A,const GArr& B,int H,int W,bool root,const GArr& work,const GArr& out,float& median){
    Rank r{uint32_t(W),uint32_t(H),W>56?24u:0u,H>56?24u:0u,uint32_t(root),0,0,0,0,0};
    uint32_t n=(r.w-2*r.mx)*(r.h-2*r.my),ng=(n+4095)/4096;uint32_t order[2]{(n-1)/2,n/2},pf[2]{};
    for(int pass=0;pass<4;++pass) @autoreleasepool{
        r.p0=pf[0];r.p1=pf[1];r.dual=(pf[0]!=pf[1]);r.shift=24-8*pass;
        auto b=[state.queue commandBuffer];auto e=[b computeCommandEncoder];[e setComputePipelineState:state.hist];
        bind(e,A,0);bind(e,B,1);bind(e,work,2);[e setBytes:&r length:sizeof(r) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(ng,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        e=[b computeCommandEncoder];[e setComputePipelineState:state.reduce];bind(e,work,0);bind(e,out,1);[e setBytes:&ng length:sizeof(ng) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(r.dual?512:256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        if(!complete(b))return false;
        const uint32_t* bins=(const uint32_t*)out.buf.contents;
        for(int j=0;j<2;++j){const uint32_t* v=bins+(r.dual?256*j:0);
            unsigned k=0;for(;k<256;++k){if(order[j]<v[k])break;order[j]-=v[k];}
            if(k>=256)return false;pf[j]|=uint32_t(k)<<r.shift;
        }r.mask|=uint32_t(255)<<r.shift;
    }
    float a=std::bit_cast<float>(pf[0]),bb=std::bit_cast<float>(pf[1]);
    if(root){a=std::sqrt(a);bb=std::sqrt(bb);}
    median=n&1?bb:.5f*(a+bb);return std::isfinite(median);
}
}

namespace {
struct Probe40{uint32_t w,h,mx,my,root,iw,n,ns,lo,hi,cap;};
struct Select40 {
    GArr samples,mid,counts,number;
    bool run(GArr a,GArr b,int h,int w,bool root,float& median){
        Probe40 p{unsigned(w),unsigned(h),w>56?24u:0u,h>56?24u:0u,unsigned(root),0,0,0,0,0,0};
        p.iw=p.w-2*p.mx;p.n=p.iw*(p.h-2*p.my);if(p.n<65536u)return false;
        p.ns=std::min(p.n,8192u);p.cap=std::max(p.n/20,8192u);const unsigned ng=(p.n+4095)/4096;
        if(!samples.buf){samples=storage(size_t(p.ns)*4,true);mid=storage(size_t(p.cap)*4,true);
            counts=storage(size_t(ng)*16,true);number=storage(4,true);}
        if(!samples.buf||!mid.buf||!counts.buf||!number.buf)return false;
        auto cb=[state.queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:state.sample40];
        bind(e,a,0);bind(e,b,1);bind(e,samples,2);[e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreads:MTLSizeMake(p.ns,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        if(!complete(cb))return false;
        auto* ss=(uint32_t*)samples.buf.contents;std::sort(ss,ss+p.ns);
        const unsigned delta=p.ns/96;
        p.lo=ss[p.ns/2-delta];p.hi=ss[p.ns/2+delta];*(uint32_t*)number.buf.contents=0;
        cb=[state.queue commandBuffer];e=[cb computeCommandEncoder];[e setComputePipelineState:state.bracket40];
        bind(e,a,0);bind(e,b,1);bind(e,counts,2);bind(e,mid,3);bind(e,number,4);[e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(ng,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        if(!complete(cb))return false;
        uint32_t total[4]{};const auto* q=(const uint32_t*)counts.buf.contents;
        for(unsigned i=0;i<ng;++i)for(int j=0;j<4;++j)total[j]+=q[4*i+j];
        // For equal pivots use the interior's first comparison only. Membership
        // below/by/above is still a complete partition of every observation.
        if(p.lo==p.hi)total[3]=0;
        const unsigned floor=total[0],lo_end=floor+total[1],mid_end=lo_end+total[2],hi_end=mid_end+total[3];
        unsigned r0=(p.n-1)/2,r1=p.n/2;
        if(r0<floor||r1>=hi_end||((r1>=lo_end&&r0<mid_end)&&total[2]>p.cap))return false;
        auto* vals=(uint32_t*)mid.buf.contents;
        auto key=[&](unsigned i){if(i<lo_end)return p.lo;if(i>=mid_end)return p.hi;
            unsigned j=i-lo_end;std::nth_element(vals,vals+j,vals+total[2]);return vals[j];};
        unsigned hi=key(r1),lo=hi;
        if(r1!=r0){
            if(r0>=lo_end&&r1<mid_end)lo=*std::max_element(vals,vals+(r1-lo_end));
            else lo=key(r0);
        }
        float x=std::bit_cast<float>(lo),y=std::bit_cast<float>(hi);if(root){x=std::sqrt(x);y=std::sqrt(y);}
        median=p.n&1?y:.5f*(x+y);
        return std::isfinite(median);
    }
};
}
// Entire per-channel Q4 sufficient-statistics pipeline, CPU still decides
// exact thresholds, null maxima and accepted events using the ordered maps.
static bool search_core(const float* a,const float* b,const void*const* cells,const size_t*const* of,int h,int w,const float* const weights[9],
                                    const int radius[9],const float* vk,int vr,
                                    float* pwr,float* nulls,float* sign,uint8_t* kind) {
    if(std::getenv("MF_NO_GPU") || std::getenv("MF_NO_LOOP")||h<48||w<48||vr>100)return false;
    @autoreleasepool{
        std::unique_lock<std::mutex> lock(state.mu);if(!state.setup()||!state.hist||!state.half||!state.score)return false;
        const int H=(h+1)/2,W=(w+1)/2;
        const size_t n=size_t(H)*W,nb=n*4,raw=size_t(h)*w*8;
        GArr src[2],corr[2],rows[2];GArr resp[]={storage(nb),storage(nb)},mass[]={storage(nb),storage(nb)};
        if(!cells){src[0]=borrow((void*)a,raw);src[1]=borrow((void*)b,raw);}
        else{for(int f=0;f<2;++f){
            size_t m=of[f][h];if(m>UINT32_MAX)return false;
            corr[f]=m?borrow((void*)cells[f],m*12):storage(16);rows[f]=borrow((void*)of[f],(size_t(h)+1)*sizeof(size_t));
            if(!corr[f].buf||!rows[f].buf)return false;

        }}
        GArr power=borrow(pwr,nb),null=borrow(nulls,nb),sg=borrow(sign,nb),what=borrow(kind,n);
        GArr inv=storage(nb),hw=storage(nb,true),var=storage(nb,true);
        GArr hh=storage(((n+4095)/4096)*512*4),ho=storage(512*4,true);
        if((!cells&&(!src[0].buf||!src[1].buf))||!resp[0].buf||!resp[1].buf||!mass[0].buf||!mass[1].buf
            ||!power.buf||!null.buf||!sg.buf||!what.buf||!inv.buf||!hw.buf||!var.buf||!hh.buf||!ho.buf)return false;
        double tg=0.;const auto start=std::chrono::steady_clock::now();
        const size_t span=size_t(W)*4;
        const int chunk=std::min(H,std::max(64,int(size_t(256)*1024*1024/(span*12))));
        Select40 chooser;
        for(int si=0;si<3;++si) @autoreleasepool{
            const int* gs=radius+3*si;std::array<float,3*201> kw{};
            for(int k=0;k<3;++k)std::memcpy(kw.data()+k*201,weights[3*si+k],size_t(2*gs[k]+1)*4);
            auto stage=[state.queue commandBuffer];
            const size_t cap=size_t(std::min(h,2*chunk+2*gs[2]+2))*span*6;
            if(cap>state.n_tmp){auto q=[state.dev newBufferWithLength:cap options:MTLResourceStorageModePrivate];if(!q)return false;state.tmp=q;state.n_tmp=cap;}
            for(int j=0;j<2;++j)for(int yo=0;yo<H;yo+=chunk){
                int no=std::min(chunk,H-yo),yin=std::max(0,yo*2-gs[2]),end=std::min(h,(yo+no-1)*2+gs[2]+1);
                Sizes z{h,w,W,H,yin,end-yin,yo,no,gs[0],gs[1],gs[2],0};
                auto e=[stage computeCommandEncoder];[e setComputePipelineState:state.ph];
                bind(e,corr[j],0);bind(e,rows[j],4);[e setBuffer:state.tmp offset:0 atIndex:1];
                [e setBytes:kw.data() length:sizeof(kw) atIndex:2];[e setBytes:&z length:sizeof(z) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((W+127)/128,z.nh,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];
                e=[stage computeCommandEncoder];[e setComputePipelineState:state.pv];[e setBuffer:state.tmp offset:0 atIndex:0];
                bind(e,resp[j],1,size_t(yo)*span);bind(e,mass[j],2,size_t(yo)*span);
                [e setBytes:kw.data() length:sizeof(kw) atIndex:3];[e setBytes:&z length:sizeof(z) atIndex:4];
                [e dispatchThreads:MTLSizeMake(W,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
            }
            if(!complete(stage))return false;tg+=stage.GPUEndTime-stage.GPUStartTime;
            float m=0.,s=0.;if(!(state.sample40&&state.bracket40&&state.bracket40.threadExecutionWidth==32&&chooser.run(mass[0],mass[1],H,W,false,m))&&!select_rank(mass[0],mass[1],H,W,false,hh,ho,m))return false;
            Score z{uint32_t(n),uint32_t(si),std::max(m,1e-4f),0.f};
            stage=[state.queue commandBuffer];auto e=[stage computeCommandEncoder];[e setComputePipelineState:state.half];
            bind(e,resp[0],0);bind(e,resp[1],1);bind(e,mass[0],2);bind(e,mass[1],3);bind(e,inv,4);bind(e,hw,5);[e setBytes:&z length:sizeof(z) atIndex:6];
            [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];if(!complete(stage))return false;
            if(!(state.sample40&&state.bracket40&&state.bracket40.threadExecutionWidth==32&&chooser.run(hw,hw,H,W,true,s))&&!select_rank(hw,hw,H,W,true,hh,ho,s))return false; z.sd=s/.67449f;
            lock.unlock();const bool blur=niji_mf_gauss((float*)hw.buf.contents,(float*)var.buf.contents,H,W,1,vr,vk);lock.lock();if(!blur)return false;
            stage=[state.queue commandBuffer];e=[stage computeCommandEncoder];[e setComputePipelineState:state.score];
            bind(e,resp[0],0);bind(e,resp[1],1);bind(e,mass[0],2);bind(e,mass[1],3);bind(e,inv,4);bind(e,var,5);
            bind(e,power,6);bind(e,null,7);bind(e,sg,8);bind(e,what,9);[e setBytes:&z length:sizeof(z) atIndex:10];
            [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];if(!complete(stage))return false;
        }
        if(std::getenv("MANIFOLD_TIMES"))std::fprintf(stderr,"[MfGpu] SearchLoop %dx%d resident S+A %.6f q4-gpu=%.6f\n",w,h,
            std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),tg);
        return true;
    }
}
extern "C" bool photon_qrows_search(const void* ca,const size_t* oa,const void* cb,const size_t* ob,int h,int w,const float*const weights[9],const int r[9],const float* vk,int vr,
                                      float* p,float* n,float* s,uint8_t* k){
    const void* c[]{ca,cb};const size_t* o[]{oa,ob};return search_core(nullptr,nullptr,c,o,h,w,weights,r,vk,vr,p,n,s,k);
}
