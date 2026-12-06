R"RANK40(
// Bracket estimates only propose bit keys. Exact population counts (including
// ties) determine whether every requested order statistic lies in the bracket.
struct Probe40{uint w,h,mx,my,root,iw,n,ns,lo,hi,cap;};
inline uint word40(device const float* a,device const float* b,constant Probe40& p,uint j){
    uint y=j/p.iw,i=(y+p.my)*p.w+(j-y*p.iw)+p.mx;
    return as_type<uint>(p.root?a[i]:.5f*(a[i]+b[i]));
}
kernel void sample40(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],device uint* dst [[buffer(2)]],
                     constant Probe40& p [[buffer(3)]],uint j [[thread_position_in_grid]]){
    if(j>=p.ns)return;
    uint low=uint((ulong(j)*p.n)/p.ns),hi=uint((ulong(j+1)*p.n)/p.ns);
    uint h=(j^0xb5297a4du)*0x68e31da5u;h=(h^(h>>17))*0x1b56c4e9u;h^=h>>16;
    dst[j]=word40(a,b,p,low+h%(hi-low));
}
kernel void bracket40(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],device uint4* stats [[buffer(2)]],
                      device uint* mid [[buffer(3)]],device atomic_uint* count [[buffer(4)]],constant Probe40& p [[buffer(5)]],
                      uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
    uint4 tally=0;threadgroup uint4 parts[8];
    for(uint k=0;k<16;++k){
        uint j=g*4096+k*256+t;
        uint u=j<p.n?word40(a,b,p,j):0u;
        bool sel=j<p.n&&u>p.lo&&u<p.hi;
        if(j<p.n){tally.x+=uint(u<p.lo);tally.y+=uint(u==p.lo);tally.z+=uint(sel);tally.w+=uint(u==p.hi);}
        uint num=simd_sum(uint(sel));
        if(num){uint idx=simd_prefix_exclusive_sum(uint(sel));uint pos=0;
            if(simd_is_first())pos=atomic_fetch_add_explicit(count,num,memory_order_relaxed);
            pos=simd_broadcast_first(pos)+idx;if(sel&&pos<p.cap)mid[pos]=u;
        }
    }
    tally=simd_sum(tally);
    if(simd_is_first())parts[t/32]=tally;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t==0){uint4 z=0;for(int i=0;i<8;++i)z+=parts[i];stats[g]=z;}
}
)RANK40"
