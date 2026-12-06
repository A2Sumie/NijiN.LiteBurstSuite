// Only the two horizontal Gaussian boundaries use the reference FP64 dot.
// All output rows have disjoint ownership; the per-output reduction is serial.
struct VStrip {int w,h,r,first,rows,yo,no;};
bool score_strips(View* resp,View* mass,View tmp,size_t cap,View edge,int h,int w,const float* k,int r,
                  View power,View nulls,View sign,View kind,const Score& p){
    if(!r||w<=2*r||cap/sizeof(float)/w<=size_t(2*r))return false;
    const int stride=2*r;const float* half2=(const float*)mass[1].a.contents;float* ed=(float*)edge.a.contents;
    auto block=[&](int l,int u){
        std::vector<float> ext(size_t(4*r));
        for(int y=l;y<u;++y){
            const float* row=half2+size_t(y)*w;
            for(int side=0;side<2;++side){
                const int start=side?w-r:0;
                for(int j=-r;j<2*r;++j){int x=start+j;if(x<0)x=-x-1;else if(x>=w)x=2*w-1-x;ext[r+j]=row[x];}
                float* o=ed+size_t(y)*stride+side*r;
                int j=0;
                for(;j+8<=r;j+=8){
                    float64x2_t acc[4]{};
                    for(int i=0;i<2*r+1;++i){float32x4_t x=vld1q_f32(ext.data()+j+i),v=vld1q_f32(ext.data()+j+i+4);
                        double w0=k[i];acc[0]=vfmaq_n_f64(acc[0],vcvt_f64_f32(vget_low_f32(x)),w0);
                        acc[1]=vfmaq_n_f64(acc[1],vcvt_high_f64_f32(x),w0);
                        acc[2]=vfmaq_n_f64(acc[2],vcvt_f64_f32(vget_low_f32(v)),w0);
                        acc[3]=vfmaq_n_f64(acc[3],vcvt_high_f64_f32(v),w0);}
                    vst1q_f32(o+j,vcombine_f32(vcvt_f32_f64(acc[0]),vcvt_f32_f64(acc[1])));
                    vst1q_f32(o+j+4,vcombine_f32(vcvt_f32_f64(acc[2]),vcvt_f32_f64(acc[3])));
                }
                for(;j<r;++j){double s=0.;for(int i=0;i<2*r+1;++i)s=std::fma(double(k[i]),double(ext[j+i]),s);o[j]=float(s);}
            }
        }
    };
    int nt=std::min(10,std::max(1,h/32));std::vector<std::thread> th;
    for(int t=1;t<nt;++t)th.emplace_back(block,h*t/nt,h*(t+1)/nt);block(0,h/nt);for(auto& z:th)z.join();
    const int chunk=std::min(h,int(cap/sizeof(float)/w)-2*r);
    auto cb=[st.queue commandBuffer];for(int yo=0;yo<h;yo+=chunk){
        int no=std::min(h-yo,chunk),first=std::max(0,yo-r),rows=std::min(h,yo+no+r)-first;
        VStrip z{w,h,r,first,rows,yo,no};
        auto e=[cb computeCommandEncoder];[e setComputePipelineState:st.gh];bind(e,mass[1],0);bind(e,tmp,1);
        [e setBytes:k length:(2*r+1)*4 atIndex:2];[e setBytes:&z length:sizeof(z) atIndex:3];bind(e,edge,4);
        [e dispatchThreads:MTLSizeMake(w,rows,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
        e=[cb computeCommandEncoder];[e setComputePipelineState:st.vs];bind(e,tmp,0);bind(e,resp[0],1);bind(e,resp[1],2);bind(e,mass[0],3);
        bind(e,power,4);bind(e,nulls,5);bind(e,sign,6);bind(e,kind,7);[e setBytes:k length:(2*r+1)*4 atIndex:8];
        [e setBytes:&z length:sizeof(z) atIndex:9];[e setBytes:&p length:sizeof(p) atIndex:10];
        [e dispatchThreads:MTLSizeMake(w,no,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
    }
    return done(cb,"streamed variance and score");
}
