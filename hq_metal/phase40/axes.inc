struct MfException {int x,y;float residual,mass;};
static_assert(sizeof(MfException)==16);
inline bool mf_native_axes(const RawRbSubgridBank& bank,int ch,int (&axis)[2],size_t (&expected)[2],int threads){
    if(!bank.packed || (ch!=0 && ch!=2))return false;
    bool all=true;
    for(int f=0;f<2;++f){
        const auto& list=bank.rb_rows[f][ch/2];
        if(list.offsets.size()!=size_t(bank.Hq)+1)return false;
        int nt=std::max(1,std::min(threads,bank.Hq/8));
        struct alignas(64) Votes{size_t mod8[64]{};};std::vector<Votes> v(nt);
        detail::parallel_rows(nt,nt,[&](int a,int b){for(int t=a;t<b;++t){
            for(int y=t*bank.Hq/nt;y<(t+1)*bank.Hq/nt;++y){
                size_t* bin=v[t].mod8+8*(y&7);
                for(size_t i=list.offsets[y];i<list.offsets[y+1];++i){const auto& c=list.cells[i];
                    if(c.mass>0.f&&std::isfinite(c.mass)&&std::isfinite(c.signal))++bin[c.x&7];}
            }}},1);
        size_t h8[64]{},h4[16]{},n=0;for(auto& row:v)for(int i=0;i<64;++i)h8[i]+=row.mod8[i];
        for(int i=0;i<64;++i){n+=h8[i];h4[((i>>3)&3)*4+(i&3)]+=h8[i];}
        int p8=int(std::max_element(h8,h8+64)-h8),p4=int(std::max_element(h4,h4+16)-h4);
        size_t e8=n-h8[p8],e4=n-h4[p4],out=size_t(bank.Hq/2)*(bank.Wq/2);
        // Bound local dense-halo work by the complete output domain. Source
        // radius <=100 Q4; a dirty output tile adds at most 31 pixels per side.
        constexpr size_t envelope=(100+2*31+1)*(100+2*31+1);
        size_t limit=(out+envelope-1)/envelope;
        axis[f]=-1;expected[f]=0;
        if(n&&e8==0)axis[f]=(8<<8)|p8;
        else if(e4==0)axis[f]=(4<<8)|p4;
        else if(e8<=limit){axis[f]=(8<<8)|p8;expected[f]=e8;}
        else if(e4<=limit){axis[f]=(4<<8)|p4;expected[f]=e4;}
        if(n!=list.cells.size()||axis[f]<0)all=false;
        std::fprintf(stderr,"[MfLanding] c=%d fold=%d occupied=%zu native=%zu modal8=%d extra8=%zu modal4=%d extra4=%zu axis=%d repair=%zu\n",
                     ch,f,n,h4[0],p8,e8,p4,e4,axis[f],expected[f]);
    }
    return all;
}
// One actual optical site, keeping the horizontal FLOAT round before the
// vertical stage. Both phases and both reflect101 boundaries follow the guide.
inline float mf_exception_guide(const float* a,int h,int w,int yq,int xq){
    int x=xq>>2,y=yq>>2,px=xq&3,py=yq&3;const auto& lp=detail::lanczos4_q4();
    auto horizontal=[&](int yy){const float* row=a+size_t(yy)*w;if(!px)return row[x];
        float s=0.f;for(int k=0;k<8;++k)s+=lp.w[px][k]*row[detail::idx_reflect101(x+k-3,w)];return s;};
    if(!py)return horizontal(y);
    float s=0.f;for(int k=0;k<8;++k)s+=lp.w[py][k]*horizontal(detail::idx_reflect101(y+k-3,h));return s;
}
