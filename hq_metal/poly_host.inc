struct Poly {int h,w,c,r,yin,nh,yout,no,capacity;};
extern "C" bool niji_mf_poly(const float* src,float* dst,int h,int w,int c,int r,const float* g,const float* q,const float* gm){
    if(!src||!dst||src==dst||(c!=1&&c!=3)||r<1||r>100||h<=0||w<=2*r||size_t(h)*w<4096||std::getenv("MF_NO_GPU")||std::getenv("MF_NO_POLY"))return false;
    @autoreleasepool{
        std::lock_guard<std::mutex> lock(state.mu);if(!state.setup()||!state.polyh||!state.polyv)return false;
        const size_t sw=size_t(w)*c;
        const int chunk=std::min(h,std::max(96,int(size_t(96)*1024*1024/(sw*8))));
        const int capacity=std::clamp<int>((size_t(chunk+2*r)*sw)/8,2048,4194304);
        const size_t maxb=size_t(std::min(h,chunk+2*r))*sw*4;
#ifdef MF_POOL
        GArr tg=slot(0,maxb,true),td=slot(1,maxb,true),idx=slot(2,size_t(capacity)*4,true),count=slot(3,4,true);
#else
        GArr tg=storage(maxb,true),td=storage(maxb,true),count=storage(4,true),idx=storage(size_t(capacity)*4,true);
#endif
        if(!tg.buf||!td.buf||!count.buf||!idx.buf)return false;
        const auto reflect=[](int x,int n){if(x>=0 && x<n)return x;int u=x%(2*n);if(u<0)u+=2*n;return u<n?u:2*n-1-u;};
        size_t repair_h=0,repair_v=0,pixels=0;double elapsed_gpu=0;
        for(int yo=0;yo<h;yo+=chunk)@autoreleasepool{
            const int no=std::min(chunk,h-yo),yin=std::max(0,yo-r),end=std::min(h,yo+no+r),nh=end-yin;
            Poly p{h,w,c,r,yin,nh,yo,no,capacity};
            GArr s=borrow((void*)(src+yin*sw),size_t(nh)*sw*4),d=borrow(dst+yo*sw,size_t(no)*sw*4);
            if(!s.buf||!d.buf)return false;
            std::array<float,402> kw{};std::memcpy(kw.data(),g,(2*r+1)*4);std::memcpy(kw.data()+201,gm,(2*r+1)*4);
            uint32_t* nn=(uint32_t*)count.buf.contents;const uint32_t* bad=(uint32_t*)idx.buf.contents;*nn=0;
            auto cb=[state.queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:state.polyh];
            bind(e,s,0);bind(e,tg,1);bind(e,td,2);[e setBytes:kw.data() length:sizeof(kw) atIndex:3];
            [e setBytes:&p length:sizeof(p) atIndex:4];bind(e,count,5);bind(e,idx,6);
            [e dispatchThreads:MTLSizeMake(sw,nh,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];if(!complete(cb))return false;
            if(*nn>uint32_t(capacity))return false;
            elapsed_gpu+=cb.GPUEndTime-cb.GPUStartTime;
            auto* gh=(float*)tg.buf.contents;auto* dh=(float*)td.buf.contents;
            repair_h+=*nn;
            for(uint32_t j=0;j<*nn;++j){
                const size_t i=bad[j], y=i/sw, xx=i%sw, x=xx/c, ch=xx%c;
                const float* row=src+(y+yin)*sw;double ag=0.,ad=0.;
                if(int(x)>=r && int(x)+r<w){
                    ag=double(g[r])*double(row[xx]);ad=double(gm[r])*double(row[xx]);
                    for(int k=1;k<=r;++k){const double sum=double(row[xx-k*c])+double(row[xx+k*c]);
                        ag+=double(g[r+k])*sum;ad+=double(gm[r+k])*sum;}
                }else{
                    for(int k=-r;k<=r;++k){const double v=row[size_t(reflect(int(x)+k,w))*c+ch];ag+=g[r+k]*v;ad+=gm[r+k]*v;}
                }
                gh[i]=float(ag);dh[i]=float(ad);
            }
            *nn=0;std::memcpy(kw.data()+201,q,(2*r+1)*4);
            cb=[state.queue commandBuffer];e=[cb computeCommandEncoder];[e setComputePipelineState:state.polyv];
            bind(e,tg,0);bind(e,td,1);bind(e,d,2);[e setBytes:kw.data() length:sizeof(kw) atIndex:3];
            [e setBytes:&p length:sizeof(p) atIndex:4];bind(e,count,5);bind(e,idx,6);
            [e dispatchThreads:MTLSizeMake(sw,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];if(!complete(cb))return false;
            if(*nn>uint32_t(capacity))return false;repair_v+=*nn;elapsed_gpu+=cb.GPUEndTime-cb.GPUStartTime;
            for(uint32_t j=0;j<*nn;++j){
                const size_t i=bad[j],yo0=i/sw,xx=i%sw;int y=int(yo0)+yo;size_t ci=size_t(y-yin)*sw+xx;
                double v=double(g[r])*double(dh[ci])-double(q[r])*double(gh[ci]);
                for(int k=1;k<=r;++k){size_t m=size_t(reflect(y-k,h)-yin)*sw+xx,plus=size_t(reflect(y+k,h)-yin)*sw+xx;
                    v+=double(g[r+k])*(double(dh[m])+double(dh[plus]))-double(q[r+k])*(double(gh[m])+double(gh[plus]));}
                dst[size_t(y)*sw+xx]=float(v);
            }
            pixels+=size_t(no)*sw;
        }
        if(std::getenv("MANIFOLD_TIMES"))std::fprintf(stderr,"[MfGpu] poly r=%d repair=%zu+%zu/%zu GPU=%.6f\n",r,repair_h,repair_v,pixels,elapsed_gpu);
        return true;
    }
}
