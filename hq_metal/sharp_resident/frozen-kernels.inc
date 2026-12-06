R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P{uint hq,wq,step,rad;};
struct H{float m,z,mt,mu,zt;};
struct O{float m,z,mx,my,tx,ty,xx,yy,xy;};
inline int mirror(int i,int n){if(uint(i)<uint(n))return i;int k=i%(2*n-2);if(k<0)k+=2*n-2;return k<n?k:2*n-2-k;}
inline bool unsafe(float x){uint u=as_type<uint>(x)&0x7fffffffu;return u!=0&&(u<0x1f000000u||u>0x52800000u);}
kernel void dense_h(device const float* m [[buffer(0)]],device const float* z [[buffer(1)]],device H* dst [[buffer(2)]],
                    constant float* ker [[buffer(3)]],constant P& p [[buffer(4)]],device atomic_uint& bad [[buffer(5)]],uint2 q [[thread_position_in_grid]]){
    int w=p.wq/p.step,x=q.x/3,c=q.x%3,y=q.y;if(x>=w||uint(y)>=p.hq)return;
    uint row=uint(y)*p.wq*3+c;int r=int(p.rad),xi=x*p.step;constant float* kg=ker+r;constant float* kt=kg+2*r+1;constant float* ku=kt+2*r+1;
    H a={0,0,0,0,0};
    if(xi>=r&&xi+r<int(p.wq)){
        a.m=kg[0]*m[row+3*xi];a.z=kg[0]*z[row+3*xi];
        for(int k=1;k<=r;k++){
            uint mi=row+(xi-k)*3,pi=row+(xi+k)*3;
            float lo=m[mi],hi=m[pi],zl=z[mi],zh=z[pi],ms=hi+lo;
            a.m=fma(kg[k],ms,a.m);a.z=fma(kg[k],zh+zl,a.z);
            a.mt=fma(kt[k],hi-lo,a.mt);a.mu=fma(ku[k],ms,a.mu);a.zt=fma(kt[k],zh-zl,a.zt);
        }
    }else for(int k=-r;k<=r;k++){
        uint idx=row+3*mirror(xi+k,int(p.wq));float mv=m[idx],zv=z[idx];
        a.m=fma(kg[k],mv,a.m);a.z=fma(kg[k],zv,a.z);a.mt=fma(kt[k],mv,a.mt);a.mu=fma(ku[k],mv,a.mu);a.zt=fma(kt[k],zv,a.zt);
    }
    if(unsafe(a.m)||unsafe(a.z)||unsafe(a.mu)||unsafe(a.mt)||unsafe(a.zt))atomic_store_explicit(&bad,1u,memory_order_relaxed);
    dst[q.y*uint(w)*3+q.x]=a;
}
kernel void dense_v(device const H* s [[buffer(0)]],device O* dst [[buffer(1)]],
                    constant float* ker [[buffer(3)]],constant P& p [[buffer(4)]],uint2 q [[thread_position_in_grid]]){
    uint n=3*p.wq/p.step,yy=q.y*p.step;if(q.x>=n||yy>=p.hq)return;
    int r=int(p.rad);constant float* kg=ker+r;constant float* kt=kg+2*r+1;constant float* ku=kt+2*r+1;
    H c=s[yy*n+q.x];O a={kg[0]*c.m,kg[0]*c.z,kg[0]*c.mt,0,kg[0]*c.zt,0,kg[0]*c.mu,0,0};
    for(int k=1;k<=r;k++){
        H lo=s[mirror(int(yy)-k,int(p.hq))*n+q.x],hi=s[mirror(int(yy)+k,int(p.hq))*n+q.x];float ms=hi.m+lo.m;
        a.m=fma(kg[k],ms,a.m);a.z=fma(kg[k],hi.z+lo.z,a.z);a.mx=fma(kg[k],hi.mt+lo.mt,a.mx);a.my=fma(kt[k],hi.m-lo.m,a.my);
        a.tx=fma(kg[k],hi.zt+lo.zt,a.tx);a.ty=fma(kt[k],hi.z-lo.z,a.ty);a.xx=fma(kg[k],hi.mu+lo.mu,a.xx);a.yy=fma(ku[k],ms,a.yy);a.xy=fma(kt[k],hi.mt-lo.mt,a.xy);
    }
    dst[q.y*n+q.x]=a;
}

inline bool invalid(float v){uint u=as_type<uint>(v)&0x7fffffff;return u!=0 && (u<0x1f000000u || u>0x52800000u);}
kernel void hp(device const float* z [[buffer(0)]],device float2* d [[buffer(1)]],
               constant float* k [[buffer(2)]],constant P& p [[buffer(3)]],device atomic_uint& bad [[buffer(4)]],uint2 q [[thread_position_in_grid]]){
    int w=int(p.wq/p.step),x=int(q.x/3),c=int(q.x%3),r=int(p.rad),xq=x*p.step,y=q.y;if(x>=w||uint(y)>=p.hq)return;
    device const float* s=z+uint(y)*p.wq*3+c;float a=0,b=0;constant float* kt=k+2*r+1;
    if(xq>=r&&xq+r<int(p.wq)){
        a=k[r]*s[3*xq];for(int j=1;j<=r;j++){
            float u=s[3*(xq-j)],v=s[3*(xq+j)];
            a=fma(k[r+j],v+u,a);b=fma(kt[r+j],v-u,b);
        }
    }else{
        for(int j=-r;j<=r;j++){float v=s[3*mirror(xq+j,int(p.wq))];a=fma(k[r+j],v,a);b=fma(kt[r+j],v,b);}
    }
    if(invalid(a)||invalid(b))atomic_store_explicit(&bad,1u,memory_order_relaxed);
    d[(q.y*uint(w))*3+q.x]=float2(a,b);
}
kernel void vp(device const float2* s [[buffer(0)]],device packed_float3* d [[buffer(1)]],
               constant float* k [[buffer(2)]],constant P& p [[buffer(3)]],uint2 q [[thread_position_in_grid]]){
    uint n=3*p.wq/p.step,yq=q.y*p.step;if(q.x>=n||yq>=p.hq)return;
    int r=int(p.rad);constant float* kt=k+2*r+1;float2 c=s[yq*n+q.x];float a=k[r]*c.x,b=k[r]*c.y,e=0;
    for(int j=1;j<=r;j++){
        const float2 l=s[mirror(int(yq)-j,int(p.hq))*n+q.x],h=s[mirror(int(yq)+j,int(p.hq))*n+q.x];
        a=fma(k[r+j],h.x+l.x,a);b=fma(k[r+j],h.y+l.y,b);e=fma(kt[r+j],h.x-l.x,e);
    }
    d[q.y*n+q.x]=packed_float3(a,b,e);
}
)MSL"
