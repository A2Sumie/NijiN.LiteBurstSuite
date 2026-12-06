struct Exception {int x,y;float res,m;};
struct Tile {uint32_t x,y;};
struct Repair {int w,h,step,px,py,cw,cols,first,r0,r1,r2,rows;};
struct MixPart{
    View directory{},values{},ids[3]{};size_t count[3]{},bytes=0,length=0;int cols=0;const int* radii=nullptr;
    bool init(const void* ptr,size_t n,int h,int w,int axis,const int* r){
        length=n;radii=r;if(!n)return true;
        const auto* e=static_cast<const Exception*>(ptr);const int qh=4*h,qw=4*w,W=w*2,H=h*2;
        cols=(qw+31)/32;int drows=(qh+31)/32,step=axis>>8,px=(axis&255)%step,py=(axis&255)/step;
        directory=allocate(size_t(cols)*drows*4,true);if(!directory.a)return false;
        auto* table=(uint32_t*)directory.a.contents;std::fill_n(table,size_t(cols)*drows,0u);uint32_t sections=0;
        for(size_t i=0;i<n;++i){int x=e[i].x,y=e[i].y;
            if(x<0||x>=qw||y<0||y>=qh||((x%step==px)&&(y%step==py)))return false;
            auto& id=table[size_t(y>>5)*cols+(x>>5)];if(!id)id=++sections;}
        values=allocate(size_t(sections)*1024*8,true);if(!values.a)return false;
        auto* val=(float*)values.a.contents;std::fill_n(val,size_t(sections)*1024*2,0.f);
        for(size_t i=0;i<n;++i){int x=e[i].x,y=e[i].y;uint32_t page=table[size_t(y>>5)*cols+(x>>5)]-1;
            size_t pos=(size_t(page)*1024+(y&31)*32+(x&31))*2;val[pos]=e[i].res;val[pos+1]=e[i].m;}
        bytes=size_t(cols)*drows*4+size_t(sections)*8192;
        int tx=(W+31)/32,ty=(H+31)/32;
        for(int si=0;si<3;++si){int radius=r[si*3+2];std::vector<uint8_t> used(size_t(tx)*ty,0);
            for(size_t i=0;i<n;++i){int x=e[i].x,y=e[i].y;
                // A reflected preimage never lies closer than the source
                // itself to an in-bounds centre. Clip this complete envelope.
                int x0=((std::max(0,x-radius)+1)/2)/32,x1=(std::min(W-1,(x+radius)/2))/32;
                int y0=((std::max(0,y-radius)+1)/2)/32,y1=(std::min(H-1,(y+radius)/2))/32;
                for(int yy=y0;yy<=y1;++yy)for(int xx=x0;xx<=x1;++xx)used[size_t(yy)*tx+xx]=1;
            }
            std::vector<Tile> tiles;for(int y=0;y<ty;++y)for(int x=0;x<tx;++x)if(used[size_t(y)*tx+x])tiles.push_back({uint32_t(x),uint32_t(y)});
            count[si]=tiles.size();if(tiles.empty())continue;
            size_t sz=tiles.size()*sizeof(Tile);ids[si]=allocate(sz,true);if(!ids[si].a)return false;
            std::memcpy(ids[si].a.contents,tiles.data(),sz);bytes+=sz;
        }
        return true;
    }
    bool run(View source,View scratch,size_t capacity,View response,View mass,int h,int w,int axis,int si,const float*const* weights,id<MTLCommandBuffer> cb)const{
        if(!count[si])return true;int step=axis>>8,px=(axis&255)%step,py=(axis&255)/step;
        const int* r=radii+si*3;int rows=64+2*r[2];size_t per=size_t(rows)*32*24,limit=capacity/per;
        if(!limit)return false;std::array<float,603> kw{};for(int j=0;j<3;++j)std::memcpy(kw.data()+201*j,weights[j],(2*r[j]+1)*4);
        for(size_t first=0;first<count[si];first+=limit){
            size_t no=std::min(limit,count[si]-first);Repair p{w,h,step,px,py,(4*w-1-px)/step+1,cols,int(first),r[0],r[1],r[2],rows};
            auto e=[cb computeCommandEncoder];[e setComputePipelineState:st.mixh];bind(e,source,0);bind(e,directory,1);bind(e,values,2);bind(e,ids[si],3);bind(e,scratch,4);
            [e setBytes:kw.data() length:sizeof(kw) atIndex:5];[e setBytes:&p length:sizeof(p) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(no,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[e endEncoding];
            e=[cb computeCommandEncoder];[e setComputePipelineState:st.mixv];bind(e,scratch,0);bind(e,response,1);bind(e,mass,2);bind(e,ids[si],3);
            [e setBytes:kw.data() length:sizeof(kw) atIndex:4];[e setBytes:&p length:sizeof(p) atIndex:5];
            [e dispatchThreads:MTLSizeMake(32,32,no) threadsPerThreadgroup:MTLSizeMake(32,4,1)];[e endEncoding];
        }
        return true;
    }
};
