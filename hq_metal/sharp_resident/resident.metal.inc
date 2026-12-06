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
)MSL"
