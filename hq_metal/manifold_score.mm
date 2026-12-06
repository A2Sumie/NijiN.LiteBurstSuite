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
#include "packed.metal.inc"
;
struct State {
    id<MTLDevice> dev=nil; id<MTLCommandQueue> queue=nil;
    id<MTLComputePipelineState> ph=nil,pv=nil,gh=nil,gv=nil,hist=nil,reduce=nil,half=nil,score=nil,polyh=nil,polyv=nil; std::mutex mu;bool tried=false;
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
extern "C" bool niji_mf_gauss(const float* src,float* dest,int h,int w,int c,int r,const float* ker){
    if((c!=1&&c!=3)||h<=0||w<=2*r||r>100||r==0||size_t(h)*w<4096||std::getenv("MF_NO_GPU")||std::getenv("MF_NO_GAUSS"))return false;
    @autoreleasepool{
        std::lock_guard<std::mutex> lock(state.mu);if(!state.setup()||!state.gh||!state.gv)return false;
        const size_t stride=size_t(w)*c;int chunk=std::min(h,std::max(128,int(size_t(96)*1024*1024/(stride*4))));
        auto reflect=[w](int x){if(x<0)return -x-1;if(x>=w)return 2*w-1-x;return x;};
        for(int yo=0;yo<h;yo+=chunk) @autoreleasepool{
            const int no=std::min(chunk,h-yo),yin=std::max(0,yo-r),end=std::min(h,yo+no+r),nh=end-yin;
            const size_t mem=size_t(nh)*stride*4;
            if(mem>state.n_tmp){auto tmp=[state.dev newBufferWithLength:mem options:MTLResourceStorageModePrivate];if(!tmp)return false;state.tmp=tmp;state.n_tmp=mem;}
            Sizes a{h,w,w,h,yin,nh,yo,no,r,0,0,c};
            auto sv=wrap((void*)(src+size_t(yin)*stride),mem),dv=wrap(dest+size_t(yo)*stride,size_t(no)*stride*4);
            auto edge=[state.dev newBufferWithLength:size_t(2*r)*nh*c*4 options:MTLResourceStorageModeShared];
            if(!sv.buf||!dv.buf||!edge)return false;
            float* ed=(float*)edge.contents;
            auto block=[&](int lo,int hi){for(int yy=lo;yy<hi;++yy){const float* row=src+size_t(yy+yin)*stride;
                for(int xx=0;xx<2*r;++xx){const int x=xx<r?xx:w-2*r+xx;
                    double v[3]{};
                    for(int j=-r;j<=r;++j){const double k=ker[j+r];const int ax=reflect(x+j);
                        for(int ch=0;ch<c;++ch)v[ch]+=k*double(row[size_t(ax)*c+ch]);}
                    for(int ch=0;ch<c;++ch)ed[(size_t(yy)*2*r+xx)*c+ch]=float(v[ch]);}
            }};
            int nt=std::min(10,std::max(1,nh/32));std::vector<std::thread> th;
            for(int t=1;t<nt;++t)th.emplace_back(block,nh*t/nt,nh*(t+1)/nt);block(0,nh/nt);for(auto& t:th)t.join();
            auto b=[state.queue commandBuffer];auto e=[b computeCommandEncoder];
            [e setComputePipelineState:state.gh];[e setBuffer:sv.buf offset:sv.offset atIndex:0];[e setBuffer:state.tmp offset:0 atIndex:1];
            [e setBytes:ker length:(2*r+1)*4 atIndex:2];[e setBytes:&a length:sizeof(a) atIndex:3];[e setBuffer:edge offset:0 atIndex:4];
            [e dispatchThreads:MTLSizeMake(stride,nh,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];e=[b computeCommandEncoder];
            [e setComputePipelineState:state.gv];[e setBuffer:state.tmp offset:0 atIndex:0];[e setBuffer:dv.buf offset:dv.offset atIndex:1];
            [e setBytes:ker length:(2*r+1)*4 atIndex:2];[e setBytes:&a length:sizeof(a) atIndex:3];
            [e dispatchThreads:MTLSizeMake(stride,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
            [b commit];[b waitUntilCompleted];if(b.status!=MTLCommandBufferStatusCompleted)return false;
        }
        return true;
    }
}
extern "C" bool niji_mf_q4(const float* src,int h,int w,const float* const k[3],const int rad[3],float* resp,float* mass) {
    if(h<8 || w<8 || rad[2]>100 || rad[0]>rad[1] || rad[1]>rad[2] || std::getenv("MF_NO_GPU"))return false;
    @autoreleasepool{
        std::lock_guard<std::mutex> lock(state.mu);
        if(!state.setup())return false;
        int ws=(w+1)/2,hs=(h+1)/2;
        const size_t span=size_t(ws)*sizeof(float);
        int chunk=std::min(hs,std::max(64,int(96*1024*1024/(span*12))));
        std::array<float,3*201> kw{};
        for(int i=0;i<3;++i)std::memcpy(kw.data()+i*201,k[i],size_t(2*rad[i]+1)*sizeof(float));
        double gpu=0.;int dispatch=0;
        for(int yo=0;yo<hs;yo+=chunk) @autoreleasepool {
            int no=std::min(chunk,hs-yo),yin=std::max(0,yo*2-rad[2]),end=std::min(h,(yo+no-1)*2+rad[2]+1);
            Sizes a{h,w,ws,hs,yin,end-yin,yo,no,rad[0],rad[1],rad[2],0};
            const size_t want=size_t(a.nh)*span*6;
            if(want>state.n_tmp){auto b=[state.dev newBufferWithLength:want options:MTLResourceStorageModePrivate];if(!b)return false;state.tmp=b;state.n_tmp=want;}
            auto sv=wrap((void*)(src+size_t(yin)*w*2),size_t(a.nh)*w*2*sizeof(float));
            auto rv=wrap(resp+size_t(yo)*ws,no*span),mv=wrap(mass+size_t(yo)*ws,no*span);
            if(!sv.buf||!rv.buf||!mv.buf){std::fprintf(stderr,"[MfGpu] range mapping failed\n");return false;}
            auto b=[state.queue commandBuffer];
            auto x=[b computeCommandEncoder];[x setComputePipelineState:state.ph];
            [x setBuffer:sv.buf offset:sv.offset atIndex:0];[x setBuffer:state.tmp offset:0 atIndex:1];
            [x setBytes:kw.data() length:sizeof(kw) atIndex:2];[x setBytes:&a length:sizeof(a) atIndex:3];
            [x dispatchThreadgroups:MTLSizeMake((ws+127)/128,a.nh,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[x endEncoding];
            x=[b computeCommandEncoder];[x setComputePipelineState:state.pv];[x setBuffer:state.tmp offset:0 atIndex:0];
            [x setBuffer:rv.buf offset:rv.offset atIndex:1];[x setBuffer:mv.buf offset:mv.offset atIndex:2];
            [x setBytes:kw.data() length:sizeof(kw) atIndex:3];[x setBytes:&a length:sizeof(a) atIndex:4];
            [x dispatchThreads:MTLSizeMake(ws,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[x endEncoding];
            [b commit];[b waitUntilCompleted];
            if(b.status!=MTLCommandBufferStatusCompleted){std::fprintf(stderr,"[MfGpu] GPU command %s\n",b.error.localizedDescription.UTF8String);return false;}
            gpu+=b.GPUEndTime-b.GPUStartTime;++dispatch;
        }
        if(std::getenv("MANIFOLD_TIMES"))std::fprintf(stderr,"[MfGpu] Q4 %dx%d r=%d groups=%d GPU=%.6f\n",w,h,rad[2],dispatch,gpu);
        return true;
    }
}
#include "score_host.inc"
#include "poly_host.inc"

