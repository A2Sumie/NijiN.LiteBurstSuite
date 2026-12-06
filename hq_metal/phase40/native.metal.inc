R"PHASE(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct Phase {int w,h,s,px,py,cw,ch,first,rows,yo,no,r0,r1,r2;};
inline int refl(int a,int n){if(a>=0 && a<n)return a;int t=a%(2*n);if(t<0)t+=2*n;return t<n?t:2*n-1-t;}
inline float2 canonical(float2 a) {
    uint2 u=as_type<uint2>(a);return as_type<float2>(select(u,uint2(0),u==uint2(0x80000000u)));
}
inline float2 hget(device const float2* row,int x,constant Phase& a){
    return ((x-a.px)&(a.s-1))==0?row[x/a.s]:float2(0.f);
}
kernel void phase_h(device const float2* src [[buffer(0)]],device float2* tmp [[buffer(1)]],constant float* kw [[buffer(2)]],
                    constant Phase& a [[buffer(3)]], uint2 id [[thread_position_in_grid]]){
    const int xo=int(id.x),cy=int(id.y),ow=2*a.w,w=4*a.w,x=xo*2,step=a.s;
    if(xo>=ow||cy>=a.rows)return;
    const device float2* row=src+cy*a.cw;
    int kL=(x-a.px)&(step-1),kR=(a.px-x)&(step-1);kL=kL?kL:step;kR=kR?kR:step;
    const int stride=a.rows*ow;
    for(int g=0;g<3;++g){
        const int r=g==0?a.r0:(g==1?a.r1:a.r2);constant float* wgt=kw+201*g;float2 z;
        if(x>=r&&x+r<w){
            z=wgt[r]*hget(row,x,a);int l=kL,p=kR,previous=0;
            // Distances visited in the same ascending order as the dense pair sum.
            for(int k=min(l,p);k<=r;k=min(l,p)){
                if(k>previous+1)z=canonical(z);
                float2 v1=l==k?row[(x-k)/step]:float2(0.f),v2=p==k?row[(x+k)/step]:float2(0.f);
                float2 v=v1+v2;float q=wgt[r+k];
                z=k<=(r&~3)?z+v*q:fma(v,q,z);
                if(l==k)l+=step;if(p==k)p+=step;previous=k;
            }
            if(previous<r)z=canonical(z);
        }else{
            z=float2(0.f);
            for(int k=-r;k<=r;++k)z=fma(hget(row,refl(x+k,w),a),wgt[r+k],z);
        }
        tmp[g*stride+cy*ow+xo]=z;
    }
}
inline float2 vget(device const float2* t,int y,int x,constant Phase& a){
    return ((y-a.py)&(a.s-1))==0?t[(y/a.s-a.first)*(2*a.w)+x]:float2(0.f);
}
kernel void phase_v(device const float2* tmp [[buffer(0)]],device float* resp [[buffer(1)]],device float* mass [[buffer(2)]],
                    constant float* kw [[buffer(3)]],constant Phase& a [[buffer(4)]],uint2 id [[thread_position_in_grid]]){
    const int xo=int(id.x),yo=int(id.y),ow=2*a.w,h=4*a.h,y=(a.yo+yo)*2,step=a.s;
    if(xo>=ow||yo>=a.no)return;
    const int stride=a.rows*ow;
    int kL=(y-a.py)&(step-1),kR=(a.py-y)&(step-1);kL=kL?kL:step;kR=kR?kR:step;
    float v[3];
    for(int g=0;g<3;++g){
        const int r=g==0?a.r0:(g==1?a.r1:a.r2);constant float* wgt=kw+201*g;device const float2* t=tmp+g*stride;
        float2 z=vget(t,y,xo,a)*wgt[r];
        if(y>=r&&y+r<h){
            int l=kL,p=kR,previous=0;
            for(int k=min(l,p);k<=r;k=min(l,p)){
                if(k>previous+1)z=canonical(z);
                float2 m=l==k?t[((y-k)/step-a.first)*ow+xo]:float2(0.f);
                float2 n=p==k?t[((y+k)/step-a.first)*ow+xo]:float2(0.f);
                z=fma(m+n,wgt[r+k],z);if(l==k)l+=step;if(p==k)p+=step;previous=k;
            }
            if(previous<r)z=canonical(z);
        }else{
            for(int k=1;k<=r;++k)z=fma(vget(t,refl(y-k,h),xo,a)+vget(t,refl(y+k,h),xo,a),wgt[r+k],z);
        }
        v[g]=precise::divide(z.x,max(1e-5f,z.y));if(g==0)mass[yo*ow+xo]=z.y;
    }
    resp[yo*ow+xo]=fma(.6f,v[2],fma(-1.6f,v[1],v[0]));
}
)PHASE"
