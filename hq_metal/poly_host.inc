struct Poly {int h,w,c,r,yin,nh,yout,no,capacity;};
extern "C" bool niji_mf_poly(const float* src,float* dst,int h,int w,int c,int r,const float* g,const float* q,const float* gm){
    if(!src||!dst||src==dst||(c!=1&&c!=3)||r<1||r>100||h<=0||w<=2*r||size_t(h)*w<4096||std::getenv("MF_NO_GPU")||std::getenv("MF_NO_POLY"))return false;
    @autoreleasepool{
        std::lock_guard<std::mutex> lock(state.mu);if(!state.setup()||!state.polyh_fast||!state.polyv_fast)return false;
        const size_t sw=size_t(w)*c;
        const int chunk=std::min(h,std::max(96,int(size_t(96)*1024*1024/(sw*8))));
        const size_t maxb=size_t(std::min(h,chunk+2*r))*sw*4;
        if(maxb>state.n_poly){
            auto tg=[state.dev newBufferWithLength:maxb options:MTLResourceStorageModePrivate];
            auto td=[state.dev newBufferWithLength:maxb options:MTLResourceStorageModePrivate];
            if(!tg||!td)return false;
            state.poly_tg=tg;state.poly_td=td;state.n_poly=maxb;
        }
        const size_t full_bytes=size_t(h)*sw*4;
        GArr s=borrow((void*)src,full_bytes),d=borrow(dst,full_bytes);
        if(!s.buf||!d.buf)return false;
        std::array<float,402> kw_h{},kw_v{};
        std::memcpy(kw_h.data(),g,(2*r+1)*4);std::memcpy(kw_h.data()+201,gm,(2*r+1)*4);
        std::memcpy(kw_v.data(),g,(2*r+1)*4);std::memcpy(kw_v.data()+201,q,(2*r+1)*4);
        auto cb=[state.queue commandBuffer];if(!cb)return false;
        for(int yo=0;yo<h;yo+=chunk){
            const int no=std::min(chunk,h-yo),yin=std::max(0,yo-r),end=std::min(h,yo+no+r),nh=end-yin;
            Poly p{h,w,c,r,yin,nh,yo,no,0};
            auto e=[cb computeCommandEncoder];[e setComputePipelineState:state.polyh_fast];
            [e setBuffer:s.buf offset:s.off+size_t(yin)*sw*4 atIndex:0];
            [e setBuffer:state.poly_tg offset:0 atIndex:1];[e setBuffer:state.poly_td offset:0 atIndex:2];
            [e setBytes:kw_h.data() length:sizeof(kw_h) atIndex:3];[e setBytes:&p length:sizeof(p) atIndex:4];
            [e dispatchThreads:MTLSizeMake(sw,nh,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
            e=[cb computeCommandEncoder];[e setComputePipelineState:state.polyv_fast];
            [e setBuffer:state.poly_tg offset:0 atIndex:0];[e setBuffer:state.poly_td offset:0 atIndex:1];
            [e setBuffer:d.buf offset:d.off+size_t(yo)*sw*4 atIndex:2];
            [e setBytes:kw_v.data() length:sizeof(kw_v) atIndex:3];[e setBytes:&p length:sizeof(p) atIndex:4];
            [e dispatchThreads:MTLSizeMake(sw,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
        }
        if(!complete(cb))return false;
        if(std::getenv("MANIFOLD_TIMES"))std::fprintf(stderr,"[MfGpu] poly_fast r=%d GPU=%.6f\n",r,cb.GPUEndTime-cb.GPUStartTime);
        return true;
    }
}
