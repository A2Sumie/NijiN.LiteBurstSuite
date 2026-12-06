struct Probe40{uint32_t w,h,mx,my,root,iw,n,ns,lo,hi,cap;};
struct Select40 {
    View samples,mid,counts,number;
    bool run(View a,View b,int h,int w,bool root,float& median){
        Probe40 p{unsigned(w),unsigned(h),w>56?24u:0u,h>56?24u:0u,unsigned(root),0,0,0,0,0,0};
        p.iw=p.w-2*p.mx;p.n=p.iw*(p.h-2*p.my);if(p.n<65536u)return false;
        p.ns=std::min(p.n,8192u);p.cap=std::max(p.n/20,8192u);const unsigned ng=(p.n+4095)/4096;
        if(!samples.a){samples=allocate(size_t(p.ns)*4,true);mid=allocate(size_t(p.cap)*4,true);
            counts=allocate(size_t(ng)*16,true);number=allocate(4,true);}
        if(!samples.a||!mid.a||!counts.a||!number.a)return false;
        auto cb=[st.queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:st.sample40];
        bind(e,a,0);bind(e,b,1);bind(e,samples,2);[e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreads:MTLSizeMake(p.ns,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        if(!done(cb,"rank proposals"))return false;
        auto* ss=(uint32_t*)samples.a.contents;std::sort(ss,ss+p.ns);
        const unsigned delta=p.ns/96;
        p.lo=ss[p.ns/2-delta];p.hi=ss[p.ns/2+delta];*(uint32_t*)number.a.contents=0;
        cb=[st.queue commandBuffer];e=[cb computeCommandEncoder];[e setComputePipelineState:st.bracket40];
        bind(e,a,0);bind(e,b,1);bind(e,counts,2);bind(e,mid,3);bind(e,number,4);[e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(ng,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
        if(!done(cb,"rank census"))return false;
        uint32_t total[4]{};const auto* q=(const uint32_t*)counts.a.contents;
        for(unsigned i=0;i<ng;++i)for(int j=0;j<4;++j)total[j]+=q[4*i+j];
        // For equal pivots use the interior's first comparison only. Membership
        // below/by/above is still a complete partition of every observation.
        if(p.lo==p.hi)total[3]=0;
        const unsigned floor=total[0],lo_end=floor+total[1],mid_end=lo_end+total[2],hi_end=mid_end+total[3];
        unsigned r0=(p.n-1)/2,r1=p.n/2;
        if(r0<floor||r1>=hi_end||((r1>=lo_end&&r0<mid_end)&&total[2]>p.cap))return false;
        auto* vals=(uint32_t*)mid.a.contents;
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
