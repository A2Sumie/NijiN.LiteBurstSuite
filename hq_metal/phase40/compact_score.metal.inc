R"LEAN(
struct VStrip {int w,h,r,first,rows,yo,no;};
// After the mass median, four arrays have their last old-value reads in this
// invocation. Preserve the boolean mass gate in the sign of the positive inv.
kernel void phase_half(device float* r0 [[buffer(0)]],device float* r1 [[buffer(1)]],
                       device float* m0 [[buffer(2)]],device float* m1 [[buffer(3)]],
                       constant Score& z [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(i>=z.n)return;
    const float mass0=m0[i],mass1=m1[i],resp0=r0[i],resp1=r1[i],floor=.12f*z.mt;
    const float a=.5f*z.mt*(precise::divide(1.f,max(floor,mass0))+precise::divide(1.f,max(floor,mass1)));
    const float raw=.5f*(resp0-resp1),avg=.5f*(resp0+resp1),q=precise::divide(raw,precise::sqrt(a));
    m0[i]=min(mass0,mass1)<.15f*z.mt?-a:a;m1[i]=q*q;r0[i]=avg;r1[i]=raw;
}
kernel void phase_gh(device const float* half2 [[buffer(0)]],device float* tmp [[buffer(1)]],
                     constant float* k [[buffer(2)]],constant VStrip& z [[buffer(3)]],device const float* edges [[buffer(4)]],
                     uint2 p [[thread_position_in_grid]]){
    int x=int(p.x),j=int(p.y),r=z.r,w=z.w,y=z.first+j;
    if(x>=w||j>=z.rows)return;
    if(x<r||x+r>=w){int e=x<r?x:r+x-(w-r);tmp[j*w+x]=edges[y*2*r+e];return;}
    const device float* s=half2+y*w+x;float v=k[r]*s[0];int m=r&~3;
    for(int d=1;d<=m;++d)v=v+k[r+d]*(s[-d]+s[d]);
    for(int d=m+1;d<=r;++d)v=fma(k[r+d],s[-d]+s[d],v);
    tmp[j*w+x]=v;
}
kernel void phase_scores(device const float* tmp [[buffer(0)]],device const float* avg0 [[buffer(1)]],
                         device const float* hf0 [[buffer(2)]],device const float* inv0 [[buffer(3)]],
                         device float* power [[buffer(4)]],device float* nulls [[buffer(5)]],
                         device float* sign [[buffer(6)]],device uchar* kind [[buffer(7)]],
                         constant float* k [[buffer(8)]],constant VStrip& t [[buffer(9)]],constant Score& z [[buffer(10)]],
                         uint2 id [[thread_position_in_grid]]){
    int x=int(id.x),yo=int(id.y),w=t.w,h=t.h,r=t.r;
    if(x>=w||yo>=t.no)return;
    const int y=t.yo+yo,i=y*w+x,at=(y-t.first)*w+x;float inv=inv0[i];
    if(as_type<uint>(inv)&0x80000000u)return;
    float vs=k[r]*tmp[at];
    if(y>=r&&y+r<h){for(int d=1;d<=r;++d)vs=fma(k[r+d],tmp[at-d*w]+tmp[at+d*w],vs);}
    else for(int d=1;d<=r;++d){int a=refl(y-d,h)-t.first,b=refl(y+d,h)-t.first;
        vs=fma(k[r+d],tmp[a*w+x]+tmp[b*w+x],vs);}
    float avg=avg0[i],hf=hf0[i];
#ifdef PHASE_ORDERED_SCORE
    float v=fma(fma(.58f*z.sd,z.sd,.42f*vs),inv,1.e-12f);
#else
    float v=fma(fma(.42f,vs,(.58f*z.sd)*z.sd),inv,1.e-12f);
#endif
    float sv=precise::divide(1.f,precise::sqrt(v));float sc=fabs(avg)*sv;
    sc=precise::divide(sc,precise::sqrt(fma(max(0.f,precise::divide(hf*hf,v)-4.f),.20f,1.f)));
    float ns=fabs(hf)*sv;if(ns>nulls[i])nulls[i]=ns;
    if(sc>power[i]){power[i]=sc;kind[i]=uchar(z.ki);sign[i]=avg>=0.f?1.f:-1.f;}
}
)LEAN"
