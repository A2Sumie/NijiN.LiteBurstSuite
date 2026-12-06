R"MSL(
// All data read by a float kernel is range-certified before the final
// command is accepted. A float with exponent >=-39 has ULP >=2^-62; a
// difference of products is then aligned to >=2^-124, above FTZ.
inline bool rs_bad39(float x){uint u=as_type<uint>(x)&0x7fffffffu;return u!=0&&(u<0x2c000000u||u>0x49800000u);}
kernel void rs_scan(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],
                    constant P& p [[buffer(2)]],device atomic_uint& flag [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i<3*p.hq*p.wq&&(a[i]<0.f||rs_bad39(a[i])||rs_bad39(b[i])))atomic_store_explicit(&flag,1u,memory_order_relaxed);
}
kernel void rs_uph(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],constant float* k [[buffer(2)]],
                   constant P& p [[buffer(3)]],device atomic_uint& bad [[buffer(4)]],uint2 t [[thread_position_in_grid]]){
    int xq=t.x/3,c=t.x%3,x=xq/4,ph=xq&3,w=p.wq/4,y=t.y;if(uint(xq)>=p.wq||y>=int(p.hq/4))return;
    const device float* row=src+y*w*3;float sum=0.f;
    if(!ph){sum=row[x*3+c];if(rs_bad39(sum))atomic_store_explicit(&bad,1u,memory_order_relaxed);}
    else for(int j=0;j<8;++j)sum=fma(k[ph*8+j],row[3*mirror(x+j-3,w)+c],sum);
    if(rs_bad39(sum))atomic_store_explicit(&bad,1u,memory_order_relaxed);
    dst[t.y*p.wq*3+t.x]=sum;
}
kernel void rs_residual(device const float* w [[buffer(0)]],device const float* z [[buffer(1)]],device const float* h [[buffer(2)]],
                        device float* d [[buffer(3)]],constant float* k [[buffer(4)]],constant P& p [[buffer(5)]],
                        device atomic_uint& bad [[buffer(6)]],uint2 t [[thread_position_in_grid]]){
    uint stride=p.wq*3;if(t.x>=stride||t.y>=p.hq)return;
    uint i=t.y*stride+t.x;float mass=w[i];if(!(mass>0.f)){d[i]=0.f;return;}
    int ph=t.y&3,y=t.y/4;float v=0.f;
    if(!ph)v=h[y*stride+t.x];else{
        constant float* wt=k+8*ph;
        float vals[8];for(int j=0;j<8;++j)vals[j]=h[uint(mirror(y+j-3,p.hq/4))*stride+t.x];
        v=fma(wt[0],vals[0],wt[1]*vals[1]);
        for(int j=2;j<8;++j)v=fma(wt[j],vals[j],v);
    }
    float res=fma(-mass,v,z[i]);if(rs_bad39(v)||unsafe(res))atomic_store_explicit(&bad,1u,memory_order_relaxed);
    d[i]=res;
}
struct FFG8 { float4 a, b; };
struct S2Const { float reg, inv_indep_area; uint n, write_dview; };
inline int reflect_s2(int x,int n){if(uint(x)<uint(n))return x;int m=x%(2*n);if(m<0)m+=2*n;return m<n?m:2*n-1-m;}

kernel void dense_h_fast(device const float* m [[buffer(0)]],device const float* z [[buffer(1)]],device H* dst [[buffer(2)]],
                         constant float* ker [[buffer(3)]],constant P& p [[buffer(4)]],uint2 q [[thread_position_in_grid]]){
    int w=int(p.wq/p.step),x=int(q.x/3u),c=int(q.x%3u),y=int(q.y);if(x>=w||uint(y)>=p.hq)return;
    uint row=uint(y)*p.wq*3u+uint(c);int r=int(p.rad),xi=x*int(p.step);
    constant float* kg=ker+r;constant float* kt=kg+2*r+1;constant float* ku=kt+2*r+1;
    H a={0,0,0,0,0};
    if(xi>=r&&xi+r<int(p.wq)){
        a.m=kg[0]*m[row+uint(3*xi)];a.z=kg[0]*z[row+uint(3*xi)];
        for(int k=1;k<=r;k++){
            uint mi=row+uint((xi-k)*3),pi=row+uint((xi+k)*3);
            float lo=m[mi],hi=m[pi],zl=z[mi],zh=z[pi],ms=hi+lo;
            a.m=fma(kg[k],ms,a.m);a.z=fma(kg[k],zh+zl,a.z);
            a.mt=fma(kt[k],hi-lo,a.mt);a.mu=fma(ku[k],ms,a.mu);a.zt=fma(kt[k],zh-zl,a.zt);
        }
    }else for(int k=-r;k<=r;k++){
        uint idx=row+uint(3*mirror(xi+k,int(p.wq)));float mv=m[idx],zv=z[idx];
        a.m=fma(kg[k],mv,a.m);a.z=fma(kg[k],zv,a.z);a.mt=fma(kt[k],mv,a.mt);a.mu=fma(ku[k],mv,a.mu);a.zt=fma(kt[k],zv,a.zt);
    }
    dst[q.y*uint(w)*3u+q.x]=a;
}
kernel void dense_v_geom(device const H* s [[buffer(0)]],device FFG8* geom_dst [[buffer(1)]],device float* dview_dst [[buffer(2)]],
                         constant float* ker [[buffer(3)]],constant P& p [[buffer(4)]],constant S2Const& sc [[buffer(5)]],
                         uint2 q [[thread_position_in_grid]]){
    uint n=3u*p.wq/p.step,yy=q.y*p.step;if(q.x>=n||yy>=p.hq)return;
    int r=int(p.rad);constant float* kg=ker+r;constant float* kt=kg+2*r+1;constant float* ku=kt+2*r+1;
    H c=s[yy*n+q.x];O a={kg[0]*c.m,kg[0]*c.z,kg[0]*c.mt,0,kg[0]*c.zt,0,kg[0]*c.mu,0,0};
    for(int k=1;k<=r;k++){
        H lo=s[uint(mirror(int(yy)-k,int(p.hq)))*n+q.x],hi=s[uint(mirror(int(yy)+k,int(p.hq)))*n+q.x];float ms=hi.m+lo.m;
        a.m=fma(kg[k],ms,a.m);a.z=fma(kg[k],hi.z+lo.z,a.z);a.mx=fma(kg[k],hi.mt+lo.mt,a.mx);a.my=fma(kt[k],hi.m-lo.m,a.my);
        a.tx=fma(kg[k],hi.zt+lo.zt,a.tx);a.ty=fma(kt[k],hi.z-lo.z,a.ty);a.xx=fma(kg[k],hi.mu+lo.mu,a.xx);a.yy=fma(ku[k],ms,a.yy);a.xy=fma(kt[k],hi.mt-lo.mt,a.xy);
    }
    const uint idx=q.y*n+q.x;
    const float id=1.f/max(1e-8f,a.m),av=a.z*id;
    if(a.m>0.025f){
        const float mx=a.mx*id,my=a.my*id;
        const float vx=a.xx*id-mx*mx+sc.reg,vy=a.yy*id-my*my+sc.reg,xy=a.xy*id-mx*my;
        const float det=max(1e-10f,vx*vy-xy*xy);
        geom_dst[idx]={float4(id,mx,my,det),float4(vx,vy,xy,0.f)};
        if(sc.write_dview){
            const float cx=a.tx*id-av*mx,cy=a.ty*id-av*my;
            dview_dst[idx]=av-(mx*(vy*cx-xy*cy)+my*(vx*cy-xy*cx))/det;
        }
    }else{
        geom_dst[idx]={float4(id,0.f,0.f,0.f),float4(0.f)};
        if(sc.write_dview)dview_dst[idx]=av;
    }
}
kernel void rs_uph_fast(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],constant float* k [[buffer(2)]],
                        constant P& p [[buffer(3)]],uint2 t [[thread_position_in_grid]]){
    int xq=int(t.x/3u),c=int(t.x%3u),x=xq/4,ph=xq&3,w=int(p.wq/4u),y=int(t.y);if(uint(xq)>=p.wq||y>=int(p.hq/4u))return;
    const device float* row=src+uint(y)*uint(w)*3u;float sum=0.f;
    if(!ph)sum=row[uint(x)*3u+uint(c)];
    else for(int j=0;j<8;++j)sum=fma(k[ph*8+j],row[uint(3*mirror(x+j-3,w)+c)],sum);
    dst[t.y*p.wq*3u+t.x]=sum;
}
kernel void rs_residual_fast(device const float* w [[buffer(0)]],device const float* z [[buffer(1)]],device const float* h [[buffer(2)]],
                             device float* d [[buffer(3)]],constant float* k [[buffer(4)]],constant P& p [[buffer(5)]],
                             uint2 t [[thread_position_in_grid]]){
    uint stride=p.wq*3u;if(t.x>=stride||t.y>=p.hq)return;
    uint i=t.y*stride+t.x;float mass=w[i];if(!(mass>0.f)){d[i]=0.f;return;}
    int ph=int(t.y&3u),y=int(t.y/4u);float v=0.f;
    if(!ph)v=h[uint(y)*stride+t.x];else{
        constant float* wt=k+8*ph;
        float vals[8];for(int j=0;j<8;++j)vals[j]=h[uint(mirror(y+j-3,int(p.hq/4u)))*stride+t.x];
        v=fma(wt[0],vals[0],wt[1]*vals[1]);
        for(int j=2;j<8;++j)v=fma(wt[j],vals[j],v);
    }
    d[i]=fma(-mass,v,z[i]);
}
kernel void hp_fast(device const float* z [[buffer(0)]],device float2* d [[buffer(1)]],
                    constant float* k [[buffer(2)]],constant P& p [[buffer(3)]],uint2 q [[thread_position_in_grid]]){
    int w=int(p.wq/p.step),x=int(q.x/3u),c=int(q.x%3u),r=int(p.rad),xq=x*int(p.step),y=int(q.y);if(x>=w||uint(y)>=p.hq)return;
    device const float* s=z+uint(y)*p.wq*3u+uint(c);float a=0,b=0;constant float* kt=k+2*r+1;
    if(xq>=r&&xq+r<int(p.wq)){
        a=k[r]*s[uint(3*xq)];for(int j=1;j<=r;j++){
            float u=s[uint(3*(xq-j))],v=s[uint(3*(xq+j))];
            a=fma(k[r+j],v+u,a);b=fma(kt[r+j],v-u,b);
        }
    }else{
        for(int j=-r;j<=r;j++){float v=s[uint(3*mirror(xq+j,int(p.wq)))];a=fma(k[r+j],v,a);b=fma(kt[r+j],v,b);}
    }
    d[(q.y*uint(w))*3u+q.x]=float2(a,b);
}
kernel void vp_solve(device const float2* s [[buffer(0)]],device const FFG8* geom [[buffer(1)]],device float* dst [[buffer(2)]],
                     constant float* k [[buffer(3)]],constant P& p [[buffer(4)]],uint2 q [[thread_position_in_grid]]){
    uint n=3u*p.wq/p.step,yq=q.y*p.step;if(q.x>=n||yq>=p.hq)return;
    int r=int(p.rad);constant float* kt=k+2*r+1;float2 c=s[yq*n+q.x];float a=k[r]*c.x,b=k[r]*c.y,e=0;
    for(int j=1;j<=r;j++){
        const float2 l=s[uint(mirror(int(yq)-j,int(p.hq)))*n+q.x],h=s[uint(mirror(int(yq)+j,int(p.hq)))*n+q.x];
        a=fma(k[r+j],h.x+l.x,a);b=fma(k[r+j],h.y+l.y,b);e=fma(kt[r+j],h.x-l.x,e);
    }
    const uint idx=q.y*n+q.x;const FFG8 g=geom[idx];const float id=g.a.x,av=a*id;
    if(g.a.w>0.f){
        const float cx=b*id-av*g.a.y,cy=e*id-av*g.a.z;
        dst[idx]=av-(g.a.y*(g.b.y*cx-g.b.z*cy)+g.a.z*(g.b.x*cy-g.b.z*cx))/g.a.w;
    }else dst[idx]=av;
}
kernel void rs_moments_prep(device const float* d0 [[buffer(0)]],device const float* d1 [[buffer(1)]],
                            device float* prod [[buffer(2)]],device float* diff2 [[buffer(3)]],device float* prod2 [[buffer(4)]],
                            constant uint& n [[buffer(5)]],uint i [[thread_position_in_grid]]){
    if(i>=n)return;
    const float a=d0[i],b=d1[i],pr=a*b,df=a-b;
    prod[i]=pr;diff2[i]=df*df;prod2[i]=pr*pr;
}
kernel void rs_blur_h(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],
                      constant float* k [[buffer(2)]],constant uint4& p [[buffer(3)]],uint2 t [[thread_position_in_grid]]){
    const uint ho=p.x,wo=p.y,r=p.z,sw=wo*3u;if(t.y>=ho||t.x>=sw)return;
    const uint i=t.y*sw+t.x;const int x=int(t.x/3u),c=int(t.x%3u),ri=int(r);
    float s=0.f;
    if(x>=ri&&x+ri<int(wo)){
        s=k[ri]*src[i];for(int j=1;j<=ri;++j)s=fma(k[ri+j],src[i+uint(3*j)]+src[i-uint(3*j)],s);
    }else{
        const uint row=t.y*sw;
        for(int j=-ri;j<=ri;++j)s=fma(k[ri+j],src[row+uint(reflect_s2(x+j,int(wo)))*3u+uint(c)],s);
    }
    dst[i]=s;
}
kernel void rs_blur_v(device const float* src [[buffer(0)]],device float* dst [[buffer(1)]],
                      constant float* k [[buffer(2)]],constant uint4& p [[buffer(3)]],uint2 t [[thread_position_in_grid]]){
    const uint ho=p.x,wo=p.y,r=p.z,sw=wo*3u;if(t.y>=ho||t.x>=sw)return;
    const uint i=t.y*sw+t.x;const int y=int(t.y),ri=int(r);
    float s=k[ri]*src[i];
    if(y>=ri&&y+ri<int(ho)){
        for(int j=1;j<=ri;++j)s=fma(k[ri+j],src[i-uint(j)*sw]+src[i+uint(j)*sw],s);
    }else{
        for(int j=1;j<=ri;++j){
            const uint ym=uint(reflect_s2(y-j,int(ho))),yp=uint(reflect_s2(y+j,int(ho)));
            s=fma(k[ri+j],src[ym*sw+t.x]+src[yp*sw+t.x],s);
        }
    }
    dst[i]=s;
}
kernel void rs_blur2_h(device const float* s0 [[buffer(0)]],device const float* s1 [[buffer(1)]],
                       device float* d0 [[buffer(2)]],device float* d1 [[buffer(3)]],
                       constant float* k [[buffer(4)]],constant uint4& p [[buffer(5)]],uint2 t [[thread_position_in_grid]]){
    const uint ho=p.x,wo=p.y,r=p.z,sw=wo*3u;if(t.y>=ho||t.x>=sw)return;
    const uint i=t.y*sw+t.x;const int x=int(t.x/3u),c=int(t.x%3u),ri=int(r);
    float a0=0.f,a1=0.f;
    if(x>=ri&&x+ri<int(wo)){
        const float k0=k[ri];a0=k0*s0[i];a1=k0*s1[i];
        for(int j=1;j<=ri;++j){
            const float kj=k[ri+j];const uint jm=i-uint(3*j),jp=i+uint(3*j);
            a0=fma(kj,s0[jp]+s0[jm],a0);a1=fma(kj,s1[jp]+s1[jm],a1);
        }
    }else{
        const uint row=t.y*sw;
        for(int j=-ri;j<=ri;++j){
            const float kj=k[ri+j];const uint ix=row+uint(reflect_s2(x+j,int(wo)))*3u+uint(c);
            a0=fma(kj,s0[ix],a0);a1=fma(kj,s1[ix],a1);
        }
    }
    d0[i]=a0;d1[i]=a1;
}
kernel void rs_blur2_v(device const float* s0 [[buffer(0)]],device const float* s1 [[buffer(1)]],
                       device float* d0 [[buffer(2)]],device float* d1 [[buffer(3)]],
                       constant float* k [[buffer(4)]],constant uint4& p [[buffer(5)]],uint2 t [[thread_position_in_grid]]){
    const uint ho=p.x,wo=p.y,r=p.z,sw=wo*3u;if(t.y>=ho||t.x>=sw)return;
    const uint i=t.y*sw+t.x;const int y=int(t.y),ri=int(r);
    const float k0=k[ri];float a0=k0*s0[i],a1=k0*s1[i];
    if(y>=ri&&y+ri<int(ho)){
        for(int j=1;j<=ri;++j){
            const float kj=k[ri+j];const uint jm=i-uint(j)*sw,jp=i+uint(j)*sw;
            a0=fma(kj,s0[jm]+s0[jp],a0);a1=fma(kj,s1[jm]+s1[jp],a1);
        }
    }else{
        for(int j=1;j<=ri;++j){
            const float kj=k[ri+j];
            const uint im=uint(reflect_s2(y-j,int(ho)))*sw+t.x,ip=uint(reflect_s2(y+j,int(ho)))*sw+t.x;
            a0=fma(kj,s0[im]+s0[ip],a0);a1=fma(kj,s1[im]+s1[ip],a1);
        }
    }
    d0[i]=a0;d1[i]=a1;
}
kernel void rs_blur3_h(device const float* s0 [[buffer(0)]],device const float* s1 [[buffer(1)]],device const float* s2 [[buffer(2)]],
                       device float* d0 [[buffer(3)]],device float* d1 [[buffer(4)]],device float* d2 [[buffer(5)]],
                       constant float* k [[buffer(6)]],constant uint4& p [[buffer(7)]],uint2 t [[thread_position_in_grid]]){
    const uint ho=p.x,wo=p.y,r=p.z,sw=wo*3u;if(t.y>=ho||t.x>=sw)return;
    const uint i=t.y*sw+t.x;const int x=int(t.x/3u),c=int(t.x%3u),ri=int(r);
    float a0=0.f,a1=0.f,a2=0.f;
    if(x>=ri&&x+ri<int(wo)){
        const float k0=k[ri];a0=k0*s0[i];a1=k0*s1[i];a2=k0*s2[i];
        for(int j=1;j<=ri;++j){
            const float kj=k[ri+j];const uint jm=i-uint(3*j),jp=i+uint(3*j);
            a0=fma(kj,s0[jp]+s0[jm],a0);a1=fma(kj,s1[jp]+s1[jm],a1);a2=fma(kj,s2[jp]+s2[jm],a2);
        }
    }else{
        const uint row=t.y*sw;
        for(int j=-ri;j<=ri;++j){
            const float kj=k[ri+j];const uint ix=row+uint(reflect_s2(x+j,int(wo)))*3u+uint(c);
            a0=fma(kj,s0[ix],a0);a1=fma(kj,s1[ix],a1);a2=fma(kj,s2[ix],a2);
        }
    }
    d0[i]=a0;d1[i]=a1;d2[i]=a2;
}
kernel void rs_blur3_v(device const float* s0 [[buffer(0)]],device const float* s1 [[buffer(1)]],device const float* s2 [[buffer(2)]],
                       device float* d0 [[buffer(3)]],device float* d1 [[buffer(4)]],device float* d2 [[buffer(5)]],
                       constant float* k [[buffer(6)]],constant uint4& p [[buffer(7)]],uint2 t [[thread_position_in_grid]]){
    const uint ho=p.x,wo=p.y,r=p.z,sw=wo*3u;if(t.y>=ho||t.x>=sw)return;
    const uint i=t.y*sw+t.x;const int y=int(t.y),ri=int(r);
    const float k0=k[ri];float a0=k0*s0[i],a1=k0*s1[i],a2=k0*s2[i];
    if(y>=ri&&y+ri<int(ho)){
        for(int j=1;j<=ri;++j){
            const float kj=k[ri+j];const uint jm=i-uint(j)*sw,jp=i+uint(j)*sw;
            a0=fma(kj,s0[jm]+s0[jp],a0);a1=fma(kj,s1[jm]+s1[jp],a1);a2=fma(kj,s2[jm]+s2[jp],a2);
        }
    }else{
        for(int j=1;j<=ri;++j){
            const float kj=k[ri+j];
            const uint im=uint(reflect_s2(y-j,int(ho)))*sw+t.x,ip=uint(reflect_s2(y+j,int(ho)))*sw+t.x;
            a0=fma(kj,s0[im]+s0[ip],a0);a1=fma(kj,s1[im]+s1[ip],a1);a2=fma(kj,s2[im]+s2[ip],a2);
        }
    }
    d0[i]=a0;d1[i]=a1;d2[i]=a2;
}
kernel void rs_node_prep(device const float* sign_s [[buffer(0)]],device const float* noise_s [[buffer(1)]],
                         device const float* prod2_s [[buffer(2)]],device const float* shape_conf [[buffer(3)]],
                         device const float* inc [[buffer(4)]],device float* node [[buffer(5)]],device float* ninc [[buffer(6)]],
                         constant S2Const& sc [[buffer(7)]],uint i [[thread_position_in_grid]]){
    if(i>=sc.n)return;
    const float sg=sign_s[i],nz=0.25f*noise_s[i];
    const float vp=max(1e-24f,fma(-sg,sg,prod2_s[i]));
    const float err=sqrt(vp*sc.inv_indep_area);
    const float sig=max(0.f,sg-err);
    const float rep=sig/(sig+nz+1e-12f);
    const float nd=sqrt(rep)*sqrt(max(0.f,1.f-shape_conf[i]));
    node[i]=nd;ninc[i]=nd*inc[i];
}
kernel void rs_update_sharp(device float* sharp [[buffer(0)]],device const float* node [[buffer(1)]],
                            device const float* inc [[buffer(2)]],device const float* node_avg [[buffer(3)]],
                            device const float* ninc_avg [[buffer(4)]],constant uint& n [[buffer(5)]],
                            uint i [[thread_position_in_grid]]){
    if(i>=n)return;
    sharp[i]+=node[i]*(inc[i]*node_avg[i]-ninc_avg[i]);
}
kernel void rs_update_dview(device float* d0 [[buffer(0)]],device float* d1 [[buffer(1)]],
                            device const float* dir0 [[buffer(2)]],device const float* dir1 [[buffer(3)]],
                            device const float* avg0 [[buffer(4)]],device const float* avg1 [[buffer(5)]],
                            constant uint& n [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(i>=n)return;
    d0[i]+=dir0[i]-avg0[i];
    d1[i]+=dir1[i]-avg1[i];
}
)MSL"
