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
        GArr src[2],corr[2],rows[2];uint32_t maxrow[2]{};GArr resp[]={storage(nb),storage(nb)},mass[]={storage(nb),storage(nb)};
        if(!cells){src[0]=borrow((void*)a,raw);src[1]=borrow((void*)b,raw);}
        else{for(int f=0;f<2;++f){
            size_t m=of[f][h];if(m>UINT32_MAX)return false;
            corr[f]=m?borrow((void*)cells[f],m*12):storage(16);rows[f]=borrow((void*)of[f],(size_t(h)+1)*sizeof(size_t));
            return false;
            for(int y=0;y<h;++y)maxrow[f]=std::max(maxrow[f],uint32_t(of[f][y+1]-of[f][y]));
        }}
        GArr power=borrow(pwr,nb),null=borrow(nulls,nb),sg=borrow(sign,nb),what=borrow(kind,n);
        GArr inv=storage(nb),hw=storage(nb,true),var=storage(nb,true);
        GArr hh=storage(((n+4095)/4096)*512*4),ho=storage(512*4,true);
        if((!cells&&(!src[0].buf||!src[1].buf))||!resp[0].buf||!resp[1].buf||!mass[0].buf||!mass[1].buf
            ||!power.buf||!null.buf||!sg.buf||!what.buf||!inv.buf||!hw.buf||!var.buf||!hh.buf||!ho.buf)return false;
        double tg=0.;const auto start=std::chrono::steady_clock::now();
        const size_t span=size_t(W)*4;
        const int chunk=std::min(H,std::max(64,int(size_t(256)*1024*1024/(span*12))));
        GArr tile;if(cells){tile=storage(size_t(std::min(h,chunk*2+2*radius[8]+2))*w*8);if(!tile.buf)return false;}
        for(int si=0;si<3;++si) @autoreleasepool{
            const int* gs=radius+3*si;std::array<float,3*201> kw{};
            for(int k=0;k<3;++k)std::memcpy(kw.data()+k*201,weights[3*si+k],size_t(2*gs[k]+1)*4);
            auto stage=[state.queue commandBuffer];
            const size_t cap=size_t(std::min(h,2*chunk+2*gs[2]+2))*span*6;
            if(cap>state.n_tmp){auto q=[state.dev newBufferWithLength:cap options:MTLResourceStorageModePrivate];if(!q)return false;state.tmp=q;state.n_tmp=cap;}
            for(int j=0;j<2;++j)for(int yo=0;yo<H;yo+=chunk){
                int no=std::min(chunk,H-yo),yin=std::max(0,yo*2-gs[2]),end=std::min(h,(yo+no-1)*2+gs[2]+1);
                Sizes z{h,w,W,H,yin,end-yin,yo,no,gs[0],gs[1],gs[2],0};
                if(cells){
                    auto bl=[stage blitCommandEncoder];[bl fillBuffer:tile.buf range:NSMakeRange(0,size_t(z.nh)*w*8) value:0];[bl endEncoding];
                    if(maxrow[j]){
                        auto fill=[stage computeCommandEncoder];(void)fill;bind(fill,corr[j],0);bind(fill,rows[j],1);bind(fill,tile,2);
                        [fill setBytes:&z length:sizeof(z) atIndex:3];[fill dispatchThreads:MTLSizeMake(maxrow[j],z.nh,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[fill endEncoding];
                    }
                }
                auto e=[stage computeCommandEncoder];[e setComputePipelineState:state.ph];if(cells)bind(e,tile,0);else bind(e,src[j],0,size_t(yin)*w*8);[e setBuffer:state.tmp offset:0 atIndex:1];
                [e setBytes:kw.data() length:sizeof(kw) atIndex:2];[e setBytes:&z length:sizeof(z) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((W+127)/128,z.nh,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];
                e=[stage computeCommandEncoder];[e setComputePipelineState:state.pv];[e setBuffer:state.tmp offset:0 atIndex:0];
                bind(e,resp[j],1,size_t(yo)*span);bind(e,mass[j],2,size_t(yo)*span);
                [e setBytes:kw.data() length:sizeof(kw) atIndex:3];[e setBytes:&z length:sizeof(z) atIndex:4];
                [e dispatchThreads:MTLSizeMake(W,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
            }
            if(!complete(stage))return false;tg+=stage.GPUEndTime-stage.GPUStartTime;
            float m=0.,s=0.;if(!select_rank(mass[0],mass[1],H,W,false,hh,ho,m))return false;
            Score z{uint32_t(n),uint32_t(si),std::max(m,1e-4f),0.f};
            stage=[state.queue commandBuffer];auto e=[stage computeCommandEncoder];[e setComputePipelineState:state.half];
            bind(e,resp[0],0);bind(e,resp[1],1);bind(e,mass[0],2);bind(e,mass[1],3);bind(e,inv,4);bind(e,hw,5);[e setBytes:&z length:sizeof(z) atIndex:6];
            [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];if(!complete(stage))return false;
            if(!select_rank(hw,hw,H,W,true,hh,ho,s))return false; z.sd=s/.67449f;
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
extern "C" bool niji_mf_search_loop(const float* a,const float* b,int h,int w,const float*const weights[9],const int r[9],const float* vk,int vr,
                                    float* p,float* n,float* s,uint8_t* k){
    return search_core(a,b,nullptr,nullptr,h,w,weights,r,vk,vr,p,n,s,k);
}
