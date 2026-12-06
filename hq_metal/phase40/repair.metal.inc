R"MIX(
struct Repair {int w,h,step,px,py,cw,cols,first,r0,r1,r2,rows;};
// Each descriptor owns a disjoint 32x32 block of the global 2x output.
// The dense scratch lives for one descriptor batch, including vertical halos.
kernel void mix_h(device const float2* regular [[buffer(0)]],device const uint* dir [[buffer(1)]],
                  device const float2* extra [[buffer(2)]],device const uint2* ids [[buffer(3)]],device float2* tmp [[buffer(4)]],
                  constant float* k [[buffer(5)]],constant Repair& a [[buffer(6)]],
                  uint th [[thread_index_in_threadgroup]],uint2 gr [[threadgroup_position_in_grid]]){
    const uint b=gr.x,ly=gr.y;const uint2 base=ids[a.first+b];int r=a.r2,W=4*a.w,H=4*a.h;
    const int x0=int(base.x)*64,y=refl(int(base.y)*64+int(ly)-r,H),x=x0+2*int(th);
    threadgroup float2 row[64+200];uint nz=0;
    for(int i=int(th);i<64+2*r;i+=32){
        int xx=refl(x0-r+i,W);float2 val=0.f;
        if(((xx-a.px)&(a.step-1))==0&&((y-a.py)&(a.step-1))==0)val=regular[(y/a.step)*a.cw+xx/a.step];
        else{uint ix=dir[(y>>5)*a.cols+(xx>>5)];if(ix)val=extra[(ix-1)*1024+((y&31)*32)+(xx&31)];}
        row[i]=val;nz|=as_type<uint>(val.x)|as_type<uint>(val.y);
    }
    bool nonzero=simd_any(nz!=0u);threadgroup_barrier(mem_flags::mem_threadgroup);
    int at=(int(b)*3*a.rows+int(ly))*32+int(th),span=a.rows*32,pos=2*int(th)+r;
    if(!nonzero||x>=W){tmp[at]=0.f;tmp[at+span]=0.f;tmp[at+2*span]=0.f;return;}
    for(int g=0;g<3;++g){int rg=g==0?a.r0:(g==1?a.r1:a.r2);constant float* kw=k+201*g;float2 z;
        if(x>=rg&&x+rg<W){
            z=row[pos]*kw[rg];int n=rg&~3;
            for(int j=1;j<=n;++j){float2 prod=(row[pos-j]+row[pos+j])*kw[rg+j];z=z+prod;}
            for(int j=n+1;j<=rg;++j)z=fma(row[pos-j]+row[pos+j],kw[rg+j],z);
        }else{z=0.f;for(int j=-rg;j<=rg;++j)z=fma(row[pos+j],kw[rg+j],z);}
        tmp[at+g*span]=z;
    }
}
kernel void mix_v(device const float2* tmp [[buffer(0)]],device float* resp [[buffer(1)]],device float* mass [[buffer(2)]],
                  device const uint2* ids [[buffer(3)]],constant float* k [[buffer(4)]],constant Repair& a [[buffer(5)]],
                  uint3 id [[thread_position_in_grid]]){
    int x=int(id.x),y=int(id.y),b=int(id.z),span=a.rows*32;uint2 base=ids[a.first+b];
    int ox=int(base.x)*32+x,oy=int(base.y)*32+y;if(ox>=2*a.w||oy>=2*a.h)return;
    int pix=oy*(2*a.w)+ox,at=(b*3*a.rows+2*y+a.r2)*32+x;float v[3];
    for(int g=0;g<3;++g){int r=g==0?a.r0:(g==1?a.r1:a.r2);constant float* kw=k+g*201;
        const device float2* s=tmp+at+g*span;float2 z=s[0]*kw[r];
        for(int j=1;j<=r;++j)z=fma(s[-j*32]+s[j*32],kw[r+j],z);
        v[g]=precise::divide(z.x,max(1.e-5f,z.y));if(!g)mass[pix]=z.y;
    }
    resp[pix]=fma(.6f,v[2],fma(-1.6f,v[1],v[0]));
}
)MIX"
